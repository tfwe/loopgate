"""Single-launch persistent Triton kernel for the 8,352-parameter looped transformer.

Designed for consumer Blackwell (`sm_120`, RTX 5070 Ti):
- 128 KB SRAM/SM, 99 KB max SMEM/CTA, 48 MB L2, extended `mma.sync`.
- Uses only standard Triton ops (never `tcgen05`, `TMEM`, `wgmma`, Gluon MMAv5,
  or cross-CTA spin-barriers).
- Executes all `R` shared-block iterations inside a single `@triton.jit` kernel
  launch with `grid=(B,)`, keeping hidden states resident on-chip and using FP32
  softmax with TF32 matmuls (`tf32x3` on `W2` and optional embed/out), exact
  discrete outputs, and `CH_VAL` drift `< 1e-3`.

Forward semantics (matching `src/runner.py` exactly):
    h = x @ W_embed.T                      (identity by default)
    for _ in range(num_steps):
        h = h + Attn(h)                    (2 heads, d_head=8, direct attn_scale)
        h = h + W2 @ ReLU(W1 @ h + b1)     (d_model=40, d_ff=32, no norm)
    y = h @ W_out.T                        (identity by default)
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from src.runner import LoopedTransformerWeights

D_MODEL: int = 40
N_HEADS: int = 2
D_HEAD: int = 8
D_ATTN: int = N_HEADS * D_HEAD  # 16
D_FF: int = 32
MAX_NODES: int = 128

BLOCK_D: int = 64
BLOCK_ATTN: int = 16
BLOCK_FF: int = 32
MAX_SMEM_BYTES_SM120: int = 99 * 1024

_LOG2_E: float = 1.4426950408889634
_WEIGHT_CACHE_MAXSIZE: int = 8


@dataclass(frozen=True)
class PreparedTritonWeights:
    """Contiguous CUDA FP32 weights pre-validated for single-launch Triton execution."""

    w_embed: torch.Tensor
    w_q: torch.Tensor
    w_k: torch.Tensor
    w_v: torch.Tensor
    w_o: torch.Tensor
    w1: torch.Tensor
    b1: torch.Tensor | None
    w2: torch.Tensor
    w_out: torch.Tensor
    attn_scale: float
    apply_embed_out: bool
    device: torch.device


@dataclass
class _CacheEntry:
    source_weights: LoopedTransformerWeights[Any]
    tensor_versions: tuple[int | None, ...]
    prepared: PreparedTritonWeights


_WEIGHT_CACHE: OrderedDict[tuple[int, str], _CacheEntry] = OrderedDict()


def _tensor_versions(weights: LoopedTransformerWeights[Any]) -> tuple[int | None, ...]:
    versions: list[int | None] = []
    for t in weights.iter_tensors():
        if isinstance(t, torch.Tensor):
            versions.append(int(t._version))
        else:
            versions.append(None)
    return tuple(versions)


def _is_identity_matrix(arr: np.ndarray | torch.Tensor, size: int) -> bool:
    if isinstance(arr, torch.Tensor):
        if tuple(arr.shape) != (size, size):
            return False
        eye = torch.eye(size, dtype=torch.float32, device=arr.device)
        return bool(torch.equal(arr.detach().to(torch.float32), eye))
    np_arr = np.asarray(arr, dtype=np.float32)
    if np_arr.shape != (size, size):
        return False
    return bool(np.array_equal(np_arr, np.eye(size, dtype=np.float32)))


def _to_contiguous_cuda_f32(
    arr: np.ndarray | torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.detach().to(device=device, dtype=torch.float32).contiguous()
    return torch.as_tensor(np.asarray(arr, dtype=np.float32), dtype=torch.float32, device=device).contiguous()


def prepare_triton_weights(
    weights: LoopedTransformerWeights[Any] | PreparedTritonWeights,
    device: torch.device | str = "cuda",
) -> PreparedTritonWeights:
    """Validate and convert `LoopedTransformerWeights` into contiguous CUDA FP32 tensors."""
    target_device = torch.device(device)
    if target_device.type != "cuda":
        raise ValueError(f"Triton persistent kernel requires a CUDA device, got {target_device}")

    if isinstance(weights, PreparedTritonWeights):
        if weights.device == target_device:
            return weights
        return PreparedTritonWeights(
            w_embed=weights.w_embed.to(device=target_device).contiguous(),
            w_q=weights.w_q.to(device=target_device).contiguous(),
            w_k=weights.w_k.to(device=target_device).contiguous(),
            w_v=weights.w_v.to(device=target_device).contiguous(),
            w_o=weights.w_o.to(device=target_device).contiguous(),
            w1=weights.w1.to(device=target_device).contiguous(),
            b1=None if weights.b1 is None else weights.b1.to(device=target_device).contiguous(),
            w2=weights.w2.to(device=target_device).contiguous(),
            w_out=weights.w_out.to(device=target_device).contiguous(),
            attn_scale=weights.attn_scale,
            apply_embed_out=weights.apply_embed_out,
            device=target_device,
        )

    cache_key = (id(weights), str(target_device))
    cached = _WEIGHT_CACHE.get(cache_key)
    if cached is not None and cached.source_weights is weights:
        if cached.tensor_versions == _tensor_versions(weights):
            _WEIGHT_CACHE.move_to_end(cache_key)
            return cached.prepared

    if weights.n_heads != N_HEADS:
        raise ValueError(f"Persistent kernel expects n_heads={N_HEADS}, got {weights.n_heads}")
    if tuple(weights.w_embed.shape) != (D_MODEL, D_MODEL):
        raise ValueError(f"Expected w_embed shape {(D_MODEL, D_MODEL)}, got {tuple(weights.w_embed.shape)}")
    if tuple(weights.w_q.shape) != (D_ATTN, D_MODEL):
        raise ValueError(f"Expected w_q shape {(D_ATTN, D_MODEL)}, got {tuple(weights.w_q.shape)}")
    if tuple(weights.w_k.shape) != (D_ATTN, D_MODEL):
        raise ValueError(f"Expected w_k shape {(D_ATTN, D_MODEL)}, got {tuple(weights.w_k.shape)}")
    if tuple(weights.w_v.shape) != (D_ATTN, D_MODEL):
        raise ValueError(f"Expected w_v shape {(D_ATTN, D_MODEL)}, got {tuple(weights.w_v.shape)}")
    if tuple(weights.w_o.shape) != (D_MODEL, D_ATTN):
        raise ValueError(f"Expected w_o shape {(D_MODEL, D_ATTN)}, got {tuple(weights.w_o.shape)}")
    if tuple(weights.w1.shape) != (D_FF, D_MODEL):
        raise ValueError(f"Expected w1 shape {(D_FF, D_MODEL)}, got {tuple(weights.w1.shape)}")
    if tuple(weights.w2.shape) != (D_MODEL, D_FF):
        raise ValueError(f"Expected w2 shape {(D_MODEL, D_FF)}, got {tuple(weights.w2.shape)}")
    if tuple(weights.w_out.shape) != (D_MODEL, D_MODEL):
        raise ValueError(f"Expected w_out shape {(D_MODEL, D_MODEL)}, got {tuple(weights.w_out.shape)}")
    if weights.b1 is not None and tuple(weights.b1.shape) != (D_FF,):
        raise ValueError(f"Expected b1 shape {(D_FF,)}, got {tuple(weights.b1.shape)}")

    unsupported_biases = (
        ("b_embed", weights.b_embed),
        ("b_q", weights.b_q),
        ("b_k", weights.b_k),
        ("b_v", weights.b_v),
        ("b_o", weights.b_o),
        ("b2", weights.b2),
        ("b_out", weights.b_out),
    )
    for name, bias in unsupported_biases:
        if bias is not None:
            raise ValueError(f"Persistent kernel expects {name}=None")

    apply_embed_out = not (
        _is_identity_matrix(weights.w_embed, D_MODEL)
        and _is_identity_matrix(weights.w_out, D_MODEL)
    )
    attn_scale = (
        float(weights.attn_scale)
        if weights.attn_scale is not None
        else 1.0 / math.sqrt(D_HEAD)
    )

    prepared = PreparedTritonWeights(
        w_embed=_to_contiguous_cuda_f32(weights.w_embed, target_device),
        w_q=_to_contiguous_cuda_f32(weights.w_q, target_device),
        w_k=_to_contiguous_cuda_f32(weights.w_k, target_device),
        w_v=_to_contiguous_cuda_f32(weights.w_v, target_device),
        w_o=_to_contiguous_cuda_f32(weights.w_o, target_device),
        w1=_to_contiguous_cuda_f32(weights.w1, target_device),
        b1=None if weights.b1 is None else _to_contiguous_cuda_f32(weights.b1, target_device),
        w2=_to_contiguous_cuda_f32(weights.w2, target_device),
        w_out=_to_contiguous_cuda_f32(weights.w_out, target_device),
        attn_scale=attn_scale,
        apply_embed_out=apply_embed_out,
        device=target_device,
    )

    _WEIGHT_CACHE[cache_key] = _CacheEntry(
        source_weights=weights,
        tensor_versions=_tensor_versions(weights),
        prepared=prepared,
    )
    if len(_WEIGHT_CACHE) > _WEIGHT_CACHE_MAXSIZE:
        _WEIGHT_CACHE.popitem(last=False)
    return prepared


def _select_block_n(n: int) -> tuple[int, int]:
    """Select power-of-two `BLOCK_N` (>= 16, <= 128) and `num_warps` for sequence length `n`."""
    if n <= 16:
        return 16, 4
    if n <= 32:
        return 32, 4
    if n <= 64:
        return 64, 4
    return 128, 8


@triton.jit
def _persistent_looped_transformer_kernel(
    H_in_ptr,
    H_out_ptr,
    W_embed_ptr,
    W_q_ptr,
    W_k_ptr,
    W_v_ptr,
    W_o_ptr,
    W1_ptr,
    b1_ptr,
    W2_ptr,
    W_out_ptr,
    stride_b,
    stride_n,
    stride_d,
    N,
    num_steps,
    attn_scale_log2,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_ATTN: tl.constexpr,
    BLOCK_FF: tl.constexpr,
    D_MODEL_C: tl.constexpr,
    D_HEAD_C: tl.constexpr,
    HAS_B1: tl.constexpr,
    APPLY_EMBED_OUT: tl.constexpr,
):
    """Execute all `num_steps` looped transformer blocks for one batch item in one CTA."""
    pid_b = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    offs_a = tl.arange(0, BLOCK_ATTN)
    offs_f = tl.arange(0, BLOCK_FF)

    n_mask = offs_n < N
    d_mask = offs_d < D_MODEL_C

    h_in_ptrs = (
        H_in_ptr
        + pid_b * stride_b
        + offs_n[:, None] * stride_n
        + offs_d[None, :] * stride_d
    )
    h = tl.load(h_in_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    if APPLY_EMBED_OUT:
        w_emb_t = tl.load(
            W_embed_ptr + offs_d[None, :] * D_MODEL_C + offs_d[:, None],
            mask=d_mask[None, :] & d_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        h = tl.dot(h, w_emb_t, input_precision="tf32x3")

    head0_mask = offs_a[None, :] < D_HEAD_C
    head1_mask = offs_a[None, :] >= D_HEAD_C
    k_valid = offs_n[None, :] < N

    for _ in range(num_steps):
        # Load Q, K, V projection weights (stored as (16, 40), loaded transposed as (64, 16)).
        wq_t = tl.load(
            W_q_ptr + offs_a[None, :] * D_MODEL_C + offs_d[:, None],
            mask=d_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        wk_t = tl.load(
            W_k_ptr + offs_a[None, :] * D_MODEL_C + offs_d[:, None],
            mask=d_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        wv_t = tl.load(
            W_v_ptr + offs_a[None, :] * D_MODEL_C + offs_d[:, None],
            mask=d_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        q = tl.dot(h, wq_t, input_precision="tf32")
        k = tl.dot(h, wk_t, input_precision="tf32")
        v = tl.dot(h, wv_t, input_precision="tf32")

        # Head 0: TF32 QK^T * attn_scale + numerically stable FP32 softmax.
        q0 = tl.where(head0_mask, q, 0.0)
        k0 = tl.where(head0_mask, k, 0.0)
        v0 = tl.where(head0_mask, v, 0.0)
        s0 = tl.dot(q0, tl.trans(k0), input_precision="tf32") * attn_scale_log2
        s0 = tl.where(k_valid, s0, float("-inf"))
        s0_max = tl.max(s0, axis=1)
        p0 = tl.math.exp2(s0 - s0_max[:, None])
        p0 = p0 / tl.sum(p0, axis=1)[:, None]
        ctx0 = tl.dot(p0, v0, input_precision="tf32")

        # Head 1: TF32 QK^T * attn_scale + numerically stable FP32 softmax.
        q1 = tl.where(head1_mask, q, 0.0)
        k1 = tl.where(head1_mask, k, 0.0)
        v1 = tl.where(head1_mask, v, 0.0)
        s1 = tl.dot(q1, tl.trans(k1), input_precision="tf32") * attn_scale_log2
        s1 = tl.where(k_valid, s1, float("-inf"))
        s1_max = tl.max(s1, axis=1)
        p1 = tl.math.exp2(s1 - s1_max[:, None])
        p1 = p1 / tl.sum(p1, axis=1)[:, None]
        ctx1 = tl.dot(p1, v1, input_precision="tf32")

        # Concatenate head outputs [ctx0_cols0..7, ctx1_cols8..15] and project via W_o.
        ctx = ctx0 + ctx1
        wo_t = tl.load(
            W_o_ptr + offs_d[None, :] * BLOCK_ATTN + offs_a[:, None],
            mask=d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        h = h + tl.dot(ctx, wo_t, input_precision="tf32")

        # ReLU FFN residual block: h = h + W2 @ ReLU(W1 @ h + b1).
        # W2 uses tf32x3 (full IEEE FP32 mantissa on Tensor Cores) so ReLU pair
        # differences preserve exact discrete outputs (CH_VAL drift < 1e-3).
        w1_t = tl.load(
            W1_ptr + offs_f[None, :] * D_MODEL_C + offs_d[:, None],
            mask=d_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        ff_pre = tl.dot(h, w1_t, input_precision="tf32")
        if HAS_B1:
            b1 = tl.load(b1_ptr + offs_f).to(tl.float32)
            ff_pre = ff_pre + b1[None, :]
        ff_act = tl.maximum(ff_pre, 0.0)

        w2_t = tl.load(
            W2_ptr + offs_d[None, :] * BLOCK_FF + offs_f[:, None],
            mask=d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        h = h + tl.dot(ff_act, w2_t, input_precision="tf32x3")

    if APPLY_EMBED_OUT:
        w_out_t = tl.load(
            W_out_ptr + offs_d[None, :] * D_MODEL_C + offs_d[:, None],
            mask=d_mask[None, :] & d_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        h = tl.dot(h, w_out_t, input_precision="tf32x3")

    h_out_ptrs = (
        H_out_ptr
        + pid_b * stride_b
        + offs_n[:, None] * stride_n
        + offs_d[None, :] * stride_d
    )
    tl.store(h_out_ptrs, h, mask=n_mask[:, None] & d_mask[None, :])


def run_triton_persistent(
    h0: torch.Tensor | np.ndarray,
    weights: LoopedTransformerWeights[Any] | PreparedTritonWeights,
    num_steps: int,
    *,
    device: torch.device | str | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run `num_steps` looped transformer iterations in one persistent Triton kernel launch.

    Args:
        h0: Input state of shape `(N, 40)` or `(B, N, 40)` with `1 <= N <= 128`.
        weights: `LoopedTransformerWeights` or `PreparedTritonWeights`.
        num_steps: Number of shared-block iterations `R >= 0` (typically `R >= 1`).
        device: Target CUDA device (defaults to `h0.device` if CUDA, else `"cuda"`).
        out: Optional pre-allocated contiguous CUDA FP32 output tensor matching `h0.shape`.

    Returns:
        CUDA float32 tensor of shape `(N, 40)` or `(B, N, 40)` matching `h0.ndim`.
    """
    if num_steps < 0:
        raise ValueError(f"num_steps must be >= 0, got {num_steps}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run the Triton persistent kernel")

    if device is not None:
        target_device = torch.device(device)
    elif isinstance(h0, torch.Tensor) and h0.is_cuda:
        target_device = h0.device
    elif isinstance(weights, PreparedTritonWeights):
        target_device = weights.device
    else:
        target_device = torch.device("cuda")

    if isinstance(h0, torch.Tensor):
        if h0.device == target_device and h0.dtype == torch.float32 and h0.is_contiguous():
            h_tensor = h0
        else:
            h_tensor = h0.to(device=target_device, dtype=torch.float32).contiguous()
    else:
        h_tensor = torch.as_tensor(np.asarray(h0, dtype=np.float32), dtype=torch.float32, device=target_device).contiguous()

    unbatched = h_tensor.ndim == 2
    if unbatched:
        h_3d = h_tensor.unsqueeze(0)
    elif h_tensor.ndim == 3:
        h_3d = h_tensor
    else:
        raise ValueError(f"h0 must be 2D (N, {D_MODEL}) or 3D (B, N, {D_MODEL}), got shape {tuple(h_tensor.shape)}")

    batch_size, seq_len, d_in = h_3d.shape
    if d_in != D_MODEL:
        raise ValueError(f"h0 last dim {d_in} != {D_MODEL}")
    if not (1 <= seq_len <= MAX_NODES):
        raise ValueError(f"Sequence length N={seq_len} out of supported range [1, {MAX_NODES}]")
    if batch_size < 1:
        raise ValueError(f"Batch size must be >= 1, got {batch_size}")

    pw = prepare_triton_weights(weights, device=target_device)

    if out is not None:
        expected_shape = (seq_len, D_MODEL) if unbatched else (batch_size, seq_len, D_MODEL)
        if tuple(out.shape) != expected_shape or out.dtype != torch.float32 or out.device != target_device or not out.is_contiguous():
            raise ValueError(
                f"out must be contiguous float32 on {target_device} with shape {expected_shape}, "
                f"got shape={tuple(out.shape)} dtype={out.dtype} device={out.device}"
            )
        out_3d = out.unsqueeze(0) if unbatched else out
    else:
        out_3d = torch.empty_like(h_3d)

    block_n, num_warps = _select_block_n(seq_len)
    has_b1 = pw.b1 is not None
    b1_ptr = pw.b1 if has_b1 else pw.w1

    _persistent_looped_transformer_kernel[(batch_size,)](
        h_3d,
        out_3d,
        pw.w_embed,
        pw.w_q,
        pw.w_k,
        pw.w_v,
        pw.w_o,
        pw.w1,
        b1_ptr,
        pw.w2,
        pw.w_out,
        h_3d.stride(0),
        h_3d.stride(1),
        h_3d.stride(2),
        seq_len,
        int(num_steps),
        pw.attn_scale * _LOG2_E,
        BLOCK_N=block_n,
        BLOCK_D=BLOCK_D,
        BLOCK_ATTN=BLOCK_ATTN,
        BLOCK_FF=BLOCK_FF,
        D_MODEL_C=D_MODEL,
        D_HEAD_C=D_HEAD,
        HAS_B1=has_b1,
        APPLY_EMBED_OUT=pw.apply_embed_out,
        num_warps=num_warps,
        num_stages=1,
    )

    return out_3d.squeeze(0) if unbatched else out_3d


def inspect_kernel_resources(
    seq_len: int,
    *,
    num_steps: int = 32,
    apply_embed_out: bool = False,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compile and inspect SMEM, register count, spills, and PTX guardrails for `seq_len`."""
    if not (1 <= seq_len <= MAX_NODES):
        raise ValueError(f"seq_len must be in [1, {MAX_NODES}], got {seq_len}")
    target_device = torch.device(device)
    block_n, num_warps = _select_block_n(seq_len)

    dummy_h = torch.zeros((1, seq_len, D_MODEL), dtype=torch.float32, device=target_device)
    dummy_out = torch.empty_like(dummy_h)
    dummy_eye = torch.eye(D_MODEL, dtype=torch.float32, device=target_device)
    dummy_q = torch.zeros((D_ATTN, D_MODEL), dtype=torch.float32, device=target_device)
    dummy_o = torch.zeros((D_MODEL, D_ATTN), dtype=torch.float32, device=target_device)
    dummy_w1 = torch.zeros((D_FF, D_MODEL), dtype=torch.float32, device=target_device)
    dummy_b1 = torch.zeros((D_FF,), dtype=torch.float32, device=target_device)
    dummy_w2 = torch.zeros((D_MODEL, D_FF), dtype=torch.float32, device=target_device)

    compiled = _persistent_looped_transformer_kernel[(1,)](
        dummy_h,
        dummy_out,
        dummy_eye,
        dummy_q,
        dummy_q,
        dummy_q,
        dummy_o,
        dummy_w1,
        dummy_b1,
        dummy_w2,
        dummy_eye,
        dummy_h.stride(0),
        dummy_h.stride(1),
        dummy_h.stride(2),
        seq_len,
        int(num_steps),
        10.0 * _LOG2_E,
        BLOCK_N=block_n,
        BLOCK_D=BLOCK_D,
        BLOCK_ATTN=BLOCK_ATTN,
        BLOCK_FF=BLOCK_FF,
        D_MODEL_C=D_MODEL,
        D_HEAD_C=D_HEAD,
        HAS_B1=True,
        APPLY_EMBED_OUT=apply_embed_out,
        num_warps=num_warps,
        num_stages=1,
    )
    torch.cuda.synchronize(target_device)
    ptx = str(compiled.asm.get("ptx", ""))
    ptx_lower = ptx.lower()
    forbidden_ptx = [tok for tok in ("tcgen05", "wgmma", "tmem") if tok in ptx_lower]
    return {
        "seq_len": seq_len,
        "block_n": block_n,
        "num_warps": num_warps,
        "shared_bytes": int(compiled.metadata.shared),
        "smem_limit_bytes": MAX_SMEM_BYTES_SM120,
        "n_regs": int(compiled.n_regs),
        "n_spills": int(compiled.n_spills),
        "forbidden_ptx": forbidden_ptx,
    }
