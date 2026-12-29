"""Strictly task-agnostic looped transformer runner.

Architecture:
    h_0 = embed(x)
    for t in range(num_steps):
        h = h + Attn(h)
        h = h + W2 @ ReLU(W1 @ h + b1) + b2
    y = readout(h_R)

No LayerNorm or RMSNorm is used anywhere. Supports a NumPy float64 reference
implementation and a PyTorch implementation in float32, bfloat16, and float16
with optional FP32 QK^T and softmax accumulation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Generic, TypeVar

import numpy as np
import torch

ArrayT = TypeVar("ArrayT", np.ndarray, torch.Tensor)


@dataclass(frozen=True)
class LoopedTransformerWeights(Generic[ArrayT]):
    """Weight container for a shared-block looped transformer.

    Linear projection matrices follow the (out_features, in_features) convention
    so that a projection of row-vectors `u` of shape (..., in_features) is
    computed as `u @ W.T + b`.
    """

    n_heads: int
    w_embed: ArrayT
    w_q: ArrayT
    w_k: ArrayT
    w_v: ArrayT
    w_o: ArrayT
    w1: ArrayT
    w2: ArrayT
    w_out: ArrayT
    b_embed: ArrayT | None = None
    b_q: ArrayT | None = None
    b_k: ArrayT | None = None
    b_v: ArrayT | None = None
    b_o: ArrayT | None = None
    b1: ArrayT | None = None
    b2: ArrayT | None = None
    b_out: ArrayT | None = None
    attn_scale: float | None = None

    def iter_tensors(self) -> tuple[ArrayT, ...]:
        """Return all non-None parameter arrays/tensors in a fixed order."""
        fields = (
            self.w_embed,
            self.b_embed,
            self.w_q,
            self.b_q,
            self.w_k,
            self.b_k,
            self.w_v,
            self.b_v,
            self.w_o,
            self.b_o,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
            self.w_out,
            self.b_out,
        )
        return tuple(t for t in fields if t is not None)

    def to_numpy(self, dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64) -> LoopedTransformerWeights[np.ndarray]:
        """Convert all parameters to NumPy arrays of the requested dtype."""

        def _conv(x: ArrayT | None) -> np.ndarray | None:
            if x is None:
                return None
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().to(torch.float64).numpy().astype(dtype, copy=False)
            return np.asarray(x, dtype=dtype)

        return LoopedTransformerWeights(
            n_heads=self.n_heads,
            w_embed=_conv(self.w_embed),  # type: ignore[arg-type]
            b_embed=_conv(self.b_embed),
            w_q=_conv(self.w_q),  # type: ignore[arg-type]
            b_q=_conv(self.b_q),
            w_k=_conv(self.w_k),  # type: ignore[arg-type]
            b_k=_conv(self.b_k),
            w_v=_conv(self.w_v),  # type: ignore[arg-type]
            b_v=_conv(self.b_v),
            w_o=_conv(self.w_o),  # type: ignore[arg-type]
            b_o=_conv(self.b_o),
            w1=_conv(self.w1),  # type: ignore[arg-type]
            b1=_conv(self.b1),
            w2=_conv(self.w2),  # type: ignore[arg-type]
            b2=_conv(self.b2),
            w_out=_conv(self.w_out),  # type: ignore[arg-type]
            b_out=_conv(self.b_out),
            attn_scale=self.attn_scale,
        )

    def to_torch(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> LoopedTransformerWeights[torch.Tensor]:
        """Convert all parameters to PyTorch tensors of the requested dtype/device."""

        def _conv(x: ArrayT | None) -> torch.Tensor | None:
            if x is None:
                return None
            if isinstance(x, torch.Tensor):
                return x.detach().to(device=device, dtype=dtype)
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

        return LoopedTransformerWeights(
            n_heads=self.n_heads,
            w_embed=_conv(self.w_embed),  # type: ignore[arg-type]
            b_embed=_conv(self.b_embed),
            w_q=_conv(self.w_q),  # type: ignore[arg-type]
            b_q=_conv(self.b_q),
            w_k=_conv(self.w_k),  # type: ignore[arg-type]
            b_k=_conv(self.b_k),
            w_v=_conv(self.w_v),  # type: ignore[arg-type]
            b_v=_conv(self.b_v),
            w_o=_conv(self.w_o),  # type: ignore[arg-type]
            b_o=_conv(self.b_o),
            w1=_conv(self.w1),  # type: ignore[arg-type]
            b1=_conv(self.b1),
            w2=_conv(self.w2),  # type: ignore[arg-type]
            b2=_conv(self.b2),
            w_out=_conv(self.w_out),  # type: ignore[arg-type]
            b_out=_conv(self.b_out),
            attn_scale=self.attn_scale,
        )


def count_parameters(weights: LoopedTransformerWeights[Any]) -> int:
    """Count all parameter entries in `weights`, including zeros."""
    total = 0
    for tensor in weights.iter_tensors():
        if isinstance(tensor, torch.Tensor):
            total += int(tensor.numel())
        else:
            total += int(np.asarray(tensor).size)
    return total


def _validate_weights(weights: LoopedTransformerWeights[Any]) -> tuple[int, int, int, int, int, int]:
    """Validate parameter shapes and return (d_in, d_model, d_attn, d_head, d_ff, d_out)."""
    if weights.n_heads <= 0:
        raise ValueError(f"n_heads must be positive, got {weights.n_heads}")

    d_model, d_in = weights.w_embed.shape
    d_attn, d_model_q = weights.w_q.shape
    if d_model_q != d_model:
        raise ValueError(f"w_q input dim {d_model_q} != d_model {d_model}")
    if d_attn % weights.n_heads != 0:
        raise ValueError(f"d_attn {d_attn} must be divisible by n_heads {weights.n_heads}")
    d_head = d_attn // weights.n_heads

    if weights.w_k.shape != (d_attn, d_model):
        raise ValueError(f"w_k shape {weights.w_k.shape} != {(d_attn, d_model)}")
    if weights.w_v.shape != (d_attn, d_model):
        raise ValueError(f"w_v shape {weights.w_v.shape} != {(d_attn, d_model)}")
    if weights.w_o.shape != (d_model, d_attn):
        raise ValueError(f"w_o shape {weights.w_o.shape} != {(d_model, d_attn)}")

    d_ff, d_model_ff = weights.w1.shape
    if d_model_ff != d_model:
        raise ValueError(f"w1 input dim {d_model_ff} != d_model {d_model}")
    if weights.w2.shape != (d_model, d_ff):
        raise ValueError(f"w2 shape {weights.w2.shape} != {(d_model, d_ff)}")

    d_out, d_model_out = weights.w_out.shape
    if d_model_out != d_model:
        raise ValueError(f"w_out input dim {d_model_out} != d_model {d_model}")

    bias_checks = (
        ("b_embed", weights.b_embed, (d_model,)),
        ("b_q", weights.b_q, (d_attn,)),
        ("b_k", weights.b_k, (d_attn,)),
        ("b_v", weights.b_v, (d_attn,)),
        ("b_o", weights.b_o, (d_model,)),
        ("b1", weights.b1, (d_ff,)),
        ("b2", weights.b2, (d_model,)),
        ("b_out", weights.b_out, (d_out,)),
    )
    for name, bias, expected_shape in bias_checks:
        if bias is not None and tuple(bias.shape) != expected_shape:
            raise ValueError(f"{name} shape {tuple(bias.shape)} != {expected_shape}")

    return d_in, d_model, d_attn, d_head, d_ff, d_out


def _linear_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    y = x @ weight.T
    if bias is not None:
        y = y + bias
    return y


def _softmax_np(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)


def run_numpy(
    x: np.ndarray,
    weights: LoopedTransformerWeights[Any],
    num_steps: int,
    *,
    attn_mask: np.ndarray | None = None,
    return_trace: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run the looped transformer in NumPy float64 reference precision.

    Args:
        x: Input array of shape (N, d_in) or (B, N, d_in).
        weights: Shared looped transformer weights.
        num_steps: Number of identical shared block iterations R >= 0.
        attn_mask: Optional additive mask broadcastable to (B, n_heads, N, N).
        return_trace: If True, also return stacked hidden states for t=0..R.

    Returns:
        Output array y of shape (N, d_out) or (B, N, d_out), or (y, trace)
        where trace has shape (R + 1, N, d_model) or (R + 1, B, N, d_model).
    """
    if num_steps < 0:
        raise ValueError(f"num_steps must be >= 0, got {num_steps}")

    w = weights.to_numpy(np.float64)
    d_in, d_model, d_attn, d_head, _, _ = _validate_weights(w)

    x_arr = np.asarray(x, dtype=np.float64)
    unbatched = x_arr.ndim == 2
    if unbatched:
        x_arr = x_arr[None, :, :]
    elif x_arr.ndim != 3:
        raise ValueError(f"x must be 2D or 3D, got shape {x_arr.shape}")

    if x_arr.shape[-1] != d_in:
        raise ValueError(f"x last dim {x_arr.shape[-1]} != d_in {d_in}")

    batch_size, seq_len, _ = x_arr.shape
    scale = w.attn_scale if w.attn_scale is not None else 1.0 / math.sqrt(d_head)
    mask_arr = None if attn_mask is None else np.asarray(attn_mask, dtype=np.float64)

    h = _linear_np(x_arr, w.w_embed, w.b_embed)
    trace: list[np.ndarray] | None = [h.copy()] if return_trace else None

    for _ in range(num_steps):
        q = _linear_np(h, w.w_q, w.b_q).reshape(batch_size, seq_len, w.n_heads, d_head).transpose(0, 2, 1, 3)
        k = _linear_np(h, w.w_k, w.b_k).reshape(batch_size, seq_len, w.n_heads, d_head).transpose(0, 2, 1, 3)
        v = _linear_np(h, w.w_v, w.b_v).reshape(batch_size, seq_len, w.n_heads, d_head).transpose(0, 2, 1, 3)

        scores = (q @ k.transpose(0, 1, 3, 2)) * scale
        if mask_arr is not None:
            scores = scores + mask_arr
        probs = _softmax_np(scores)
        ctx = (probs @ v).transpose(0, 2, 1, 3).reshape(batch_size, seq_len, d_attn)
        h = h + _linear_np(ctx, w.w_o, w.b_o)

        ff_hidden = np.maximum(_linear_np(h, w.w1, w.b1), 0.0)
        h = h + _linear_np(ff_hidden, w.w2, w.b2)

        if trace is not None:
            trace.append(h.copy())

    y = _linear_np(h, w.w_out, w.b_out)
    if unbatched:
        y = y[0]
        if trace is not None:
            return y, np.stack([state[0] for state in trace], axis=0)
        return y

    if trace is not None:
        return y, np.stack(trace, axis=0)
    return y


def _linear_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return torch.nn.functional.linear(x, weight, bias)


def _prepare_attn_mask(
    attn_mask: torch.Tensor | np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert an additive attention mask to `dtype`, clamping finite fp16 bounds to avoid overflow."""
    if dtype == torch.float16:
        mask_f32 = (
            attn_mask.to(device=device, dtype=torch.float32)
            if isinstance(attn_mask, torch.Tensor)
            else torch.as_tensor(np.asarray(attn_mask), dtype=torch.float32, device=device)
        )
        finfo = torch.finfo(torch.float16)
        mask_clamped = torch.where(
            torch.isfinite(mask_f32),
            mask_f32.clamp(min=finfo.min / 2.0, max=finfo.max / 2.0),
            mask_f32,
        )
        return mask_clamped.to(dtype=torch.float16)
    if isinstance(attn_mask, torch.Tensor):
        return attn_mask.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(attn_mask), dtype=dtype, device=device)


def run_torch(
    x: torch.Tensor | np.ndarray,
    weights: LoopedTransformerWeights[Any],
    num_steps: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    fp32_attn_accum: bool = False,
    attn_mask: torch.Tensor | np.ndarray | None = None,
    return_trace: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run the looped transformer in PyTorch (float32, bfloat16, or float16).

    Args:
        x: Input tensor/array of shape (N, d_in) or (B, N, d_in).
        weights: Shared looped transformer weights.
        num_steps: Number of identical shared block iterations R >= 0.
        dtype: Execution dtype (torch.float32, torch.bfloat16, torch.float16).
        device: Target torch device (defaults to input tensor device or CPU).
        fp32_attn_accum: If True, compute QK^T and softmax in float32 even when
            running in float16 or bfloat16.
        attn_mask: Optional additive mask broadcastable to (B, n_heads, N, N).
        return_trace: If True, also return stacked hidden states for t=0..R.

    Returns:
        Output tensor y of shape (N, d_out) or (B, N, d_out), or (y, trace)
        where trace has shape (R + 1, N, d_model) or (R + 1, B, N, d_model).
    """
    if num_steps < 0:
        raise ValueError(f"num_steps must be >= 0, got {num_steps}")
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported dtype {dtype}; expected float32, bfloat16, or float16")

    if device is None and isinstance(x, torch.Tensor):
        target_device = x.device
    else:
        target_device = torch.device(device) if device is not None else torch.device("cpu")

    w = weights.to_torch(dtype=dtype, device=target_device)
    d_in, d_model, d_attn, d_head, _, _ = _validate_weights(w)

    x_tensor = (
        x.to(device=target_device, dtype=dtype)
        if isinstance(x, torch.Tensor)
        else torch.as_tensor(np.asarray(x), dtype=dtype, device=target_device)
    )
    unbatched = x_tensor.ndim == 2
    if unbatched:
        x_tensor = x_tensor.unsqueeze(0)
    elif x_tensor.ndim != 3:
        raise ValueError(f"x must be 2D or 3D, got shape {tuple(x_tensor.shape)}")

    if x_tensor.shape[-1] != d_in:
        raise ValueError(f"x last dim {x_tensor.shape[-1]} != d_in {d_in}")

    batch_size, seq_len, _ = x_tensor.shape
    scale = w.attn_scale if w.attn_scale is not None else 1.0 / math.sqrt(d_head)

    use_fp32_attn = fp32_attn_accum and dtype in (torch.float16, torch.bfloat16)
    mask_dtype = torch.float32 if use_fp32_attn else dtype
    if attn_mask is None:
        mask_tensor = None
    else:
        mask_tensor = _prepare_attn_mask(attn_mask, device=target_device, dtype=mask_dtype)

    h = _linear_torch(x_tensor, w.w_embed, w.b_embed)
    trace: list[torch.Tensor] | None = [h.clone()] if return_trace else None

    for _ in range(num_steps):
        q = _linear_torch(h, w.w_q, w.b_q).reshape(batch_size, seq_len, w.n_heads, d_head).transpose(1, 2)
        k = _linear_torch(h, w.w_k, w.b_k).reshape(batch_size, seq_len, w.n_heads, d_head).transpose(1, 2)
        v = _linear_torch(h, w.w_v, w.b_v).reshape(batch_size, seq_len, w.n_heads, d_head).transpose(1, 2)

        if use_fp32_attn:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            if mask_tensor is not None:
                scores = scores + mask_tensor
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v.float()).to(dtype)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if mask_tensor is not None:
                scores = scores + mask_tensor
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v)

        ctx = ctx.transpose(1, 2).reshape(batch_size, seq_len, d_attn)
        h = h + _linear_torch(ctx, w.w_o, w.b_o)

        ff_hidden = torch.relu(_linear_torch(h, w.w1, w.b1))
        h = h + _linear_torch(ff_hidden, w.w2, w.b2)

        if trace is not None:
            trace.append(h.clone())

    y = _linear_torch(h, w.w_out, w.b_out)
    if unbatched:
        y = y.squeeze(0)
        if trace is not None:
            return y, torch.stack([state.squeeze(0) for state in trace], dim=0)
        return y

    if trace is not None:
        return y, torch.stack(trace, dim=0)
    return y
