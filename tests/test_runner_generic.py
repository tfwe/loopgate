"""Unit and AST purity tests for the task-agnostic looped transformer runner."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from src.runner import (
    LoopedTransformerWeights,
    count_parameters,
    run_numpy,
    run_torch,
)

RUNNER_PATH = Path(__file__).resolve().parent.parent / "src" / "runner.py"

ALLOWED_TOP_LEVEL_IMPORTS = frozenset({"__future__", "dataclasses", "math", "typing", "numpy", "torch"})

FORBIDDEN_DOMAIN_TERMS = frozenset(
    {
        "circuit",
        "gate",
        "logic",
        "adder",
        "alu",
        "dff",
        "flipflop",
        "latch",
        "wire",
        "fanin",
        "fanout",
        "clock",
        "nand",
        "nor",
        "xor",
        "shift_register",
        "truth_table",
        "oracle",
        "sim_oracle",
        "boolean",
        "ripple",
    }
)

FORBIDDEN_NORM_TERMS = frozenset({"layernorm", "rmsnorm", "layer_norm", "rms_norm"})


def _tokenize_identifier(text: str) -> set[str]:
    # Split snake_case and camelCase into lowercase tokens.
    parts = re.findall(r"[A-Za-z][a-z0-9]*|[A-Z]+(?=[A-Z][a-z]|\b)", text)
    tokens = {p.lower() for p in parts}
    tokens.add(text.lower())
    return tokens


def _make_synthetic_weights(
    seed: int = 42,
    *,
    d_in: int = 6,
    d_model: int = 16,
    n_heads: int = 4,
    d_head: int = 4,
    d_ff: int = 24,
    d_out: int = 5,
    with_biases: bool = True,
    scale: float = 0.15,
    attn_scale: float | None = None,
) -> LoopedTransformerWeights[np.ndarray]:
    rng = np.random.default_rng(seed)
    d_attn = n_heads * d_head

    def _mat(rows: int, cols: int) -> np.ndarray:
        return rng.normal(0.0, scale, size=(rows, cols)).astype(np.float64)

    def _vec(size: int) -> np.ndarray | None:
        if not with_biases:
            return None
        return rng.normal(0.0, scale * 0.5, size=(size,)).astype(np.float64)

    return LoopedTransformerWeights(
        n_heads=n_heads,
        w_embed=_mat(d_model, d_in),
        b_embed=_vec(d_model),
        w_q=_mat(d_attn, d_model),
        b_q=_vec(d_attn),
        w_k=_mat(d_attn, d_model),
        b_k=_vec(d_attn),
        w_v=_mat(d_attn, d_model),
        b_v=_vec(d_attn),
        w_o=_mat(d_model, d_attn),
        b_o=_vec(d_model),
        w1=_mat(d_ff, d_model),
        b1=_vec(d_ff),
        w2=_mat(d_model, d_ff),
        b2=_vec(d_model),
        w_out=_mat(d_out, d_model),
        b_out=_vec(d_out),
        attn_scale=attn_scale,
    )


def test_runner_ast_purity() -> None:
    """Enforce zero domain/circuit/logic imports, identifiers, or LayerNorm/RMSNorm in src/runner.py."""
    source = RUNNER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(RUNNER_PATH))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in ALLOWED_TOP_LEVEL_IMPORTS, f"Disallowed import in runner.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports are disallowed in runner.py"
            assert node.module is not None
            top = node.module.split(".")[0]
            assert top in ALLOWED_TOP_LEVEL_IMPORTS, f"Disallowed from-import in runner.py: {node.module}"

        # Inspect all identifiers (variables, functions, classes, args, attributes, aliases).
        identifiers: list[str] = []
        if isinstance(node, ast.Name):
            identifiers.append(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            identifiers.append(node.name)
        elif isinstance(node, ast.arg):
            identifiers.append(node.arg)
        elif isinstance(node, ast.Attribute):
            identifiers.append(node.attr)
        elif isinstance(node, ast.alias):
            identifiers.append(node.name)
            if node.asname:
                identifiers.append(node.asname)

        for ident in identifiers:
            tokens = _tokenize_identifier(ident)
            bad_domain = tokens & FORBIDDEN_DOMAIN_TERMS
            assert not bad_domain, f"Forbidden domain identifier {ident!r} matched {bad_domain}"
            bad_norm = tokens & FORBIDDEN_NORM_TERMS
            assert not bad_norm, f"Forbidden norm identifier {ident!r} matched {bad_norm}"

        # Also ensure no string literals or docstrings smuggle domain terms.
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            words = set(re.findall(r"[A-Za-z0-9_]+", node.value.lower()))
            bad_words = words & FORBIDDEN_DOMAIN_TERMS
            assert not bad_words, f"Forbidden domain term {bad_words} in string literal: {node.value!r}"


def test_count_parameters_includes_zeros() -> None:
    """count_parameters must count every entry, including zeros, for NumPy and PyTorch."""
    weights = _make_synthetic_weights(
        d_in=4, d_model=8, n_heads=2, d_head=4, d_ff=12, d_out=3, with_biases=True
    )
    zero_weights = LoopedTransformerWeights(
        n_heads=weights.n_heads,
        w_embed=np.zeros_like(weights.w_embed),
        b_embed=np.zeros_like(weights.b_embed),  # type: ignore[arg-type]
        w_q=np.zeros_like(weights.w_q),
        b_q=np.zeros_like(weights.b_q),  # type: ignore[arg-type]
        w_k=np.zeros_like(weights.w_k),
        b_k=np.zeros_like(weights.b_k),  # type: ignore[arg-type]
        w_v=np.zeros_like(weights.w_v),
        b_v=np.zeros_like(weights.b_v),  # type: ignore[arg-type]
        w_o=np.zeros_like(weights.w_o),
        b_o=np.zeros_like(weights.b_o),  # type: ignore[arg-type]
        w1=np.zeros_like(weights.w1),
        b1=np.zeros_like(weights.b1),  # type: ignore[arg-type]
        w2=np.zeros_like(weights.w2),
        b2=np.zeros_like(weights.b2),  # type: ignore[arg-type]
        w_out=np.zeros_like(weights.w_out),
        b_out=np.zeros_like(weights.b_out),  # type: ignore[arg-type]
    )

    expected = (
        8 * 4 + 8  # embed
        + 4 * (8 * 8 + 8)  # q, k, v, o
        + 12 * 8 + 12  # w1, b1
        + 8 * 12 + 8  # w2, b2
        + 3 * 8 + 3  # out
    )
    assert count_parameters(weights) == expected
    assert count_parameters(zero_weights) == expected
    assert count_parameters(zero_weights.to_torch(torch.float32)) == expected

    no_bias_weights = _make_synthetic_weights(
        d_in=4, d_model=8, n_heads=2, d_head=4, d_ff=12, d_out=3, with_biases=False
    )
    expected_no_bias = 8 * 4 + 4 * (8 * 8) + 12 * 8 + 8 * 12 + 3 * 8
    assert count_parameters(no_bias_weights) == expected_no_bias


@pytest.mark.parametrize("with_biases", [True, False])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("num_steps", [0, 1, 4, 8])
def test_numpy_vs_torch_fp32_parity(with_biases: bool, batched: bool, num_steps: int) -> None:
    """PyTorch float32 must closely match the NumPy float64 reference across loop counts."""
    rng = np.random.default_rng(123 + num_steps)
    weights = _make_synthetic_weights(seed=7, with_biases=with_biases, scale=0.12)
    shape = (2, 10, 6) if batched else (10, 6)
    x = rng.normal(0.0, 0.5, size=shape).astype(np.float64)

    y_np = run_numpy(x, weights, num_steps=num_steps)
    y_pt = run_torch(x, weights, num_steps=num_steps, dtype=torch.float32)

    assert isinstance(y_np, np.ndarray)
    assert isinstance(y_pt, torch.Tensor)
    assert y_pt.dtype == torch.float32
    assert tuple(y_pt.shape) == y_np.shape
    np.testing.assert_allclose(y_pt.detach().cpu().numpy(), y_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.bfloat16, 2.5e-2),
        (torch.float16, 5e-3),
    ],
)
@pytest.mark.parametrize("fp32_attn_accum", [False, True])
def test_numpy_vs_torch_low_precision_parity(dtype: torch.dtype, atol: float, fp32_attn_accum: bool) -> None:
    """PyTorch BF16 and FP16 match NumPy float64 within expected low-precision tolerances."""
    rng = np.random.default_rng(99)
    weights = _make_synthetic_weights(seed=19, scale=0.1)
    x = rng.normal(0.0, 0.5, size=(2, 8, 6)).astype(np.float64)

    y_np = run_numpy(x, weights, num_steps=4)
    y_pt = run_torch(x, weights, num_steps=4, dtype=dtype, fp32_attn_accum=fp32_attn_accum)

    assert isinstance(y_np, np.ndarray)
    assert isinstance(y_pt, torch.Tensor)
    assert y_pt.dtype == dtype
    assert torch.isfinite(y_pt).all()
    np.testing.assert_allclose(y_pt.float().cpu().numpy(), y_np, rtol=5e-2, atol=atol)


def test_fp32_attn_accum_prevents_fp16_qk_overflow() -> None:
    """Optional FP32 QK^T + softmax accumulation prevents FP16 overflow on large attention logits."""
    d_in = 4
    d_model = 4
    weights = LoopedTransformerWeights(
        n_heads=1,
        w_embed=np.eye(d_model, d_in, dtype=np.float64),
        w_q=np.eye(d_model, dtype=np.float64) * 300.0,
        w_k=np.eye(d_model, dtype=np.float64) * 300.0,
        w_v=np.eye(d_model, dtype=np.float64),
        w_o=np.eye(d_model, dtype=np.float64),
        w1=np.zeros((4, d_model), dtype=np.float64),
        w2=np.zeros((d_model, 4), dtype=np.float64),
        w_out=np.eye(d_model, dtype=np.float64),
    )
    x = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    y_np = run_numpy(x, weights, num_steps=1)
    y_fp16_accum = run_torch(x, weights, num_steps=1, dtype=torch.float16, fp32_attn_accum=True)
    y_fp16_raw = run_torch(x, weights, num_steps=1, dtype=torch.float16, fp32_attn_accum=False)

    assert isinstance(y_np, np.ndarray)
    assert isinstance(y_fp16_accum, torch.Tensor)
    assert isinstance(y_fp16_raw, torch.Tensor)
    assert not torch.isfinite(y_fp16_raw).all()
    assert torch.isfinite(y_fp16_accum).all()
    np.testing.assert_allclose(y_fp16_accum.float().cpu().numpy(), y_np, rtol=1e-3, atol=1e-3)


def test_return_trace_captures_all_steps() -> None:
    """return_trace=True captures hidden states for t=0..R matching intermediate runs."""
    rng = np.random.default_rng(2025)
    weights = _make_synthetic_weights(seed=31, d_in=6, d_model=16, n_heads=4, d_head=4, d_ff=24, d_out=5)
    x = rng.normal(0.0, 0.4, size=(7, 6)).astype(np.float64)
    num_steps = 5

    y_np, trace_np = run_numpy(x, weights, num_steps=num_steps, return_trace=True)
    y_pt, trace_pt = run_torch(x, weights, num_steps=num_steps, dtype=torch.float32, return_trace=True)

    assert trace_np.shape == (num_steps + 1, 7, 16)
    assert tuple(trace_pt.shape) == (num_steps + 1, 7, 16)
    np.testing.assert_allclose(trace_pt.detach().cpu().numpy(), trace_np, rtol=1e-5, atol=1e-5)

    # Verify trace[0] is the embedded state before any block iterations.
    expected_h0 = x @ weights.w_embed.T + weights.b_embed
    np.testing.assert_allclose(trace_np[0], expected_h0, rtol=1e-12, atol=1e-12)

    # Verify trace[t] matches running exactly t steps and readout(trace[R]) == y.
    for t in range(num_steps + 1):
        y_t, trace_t = run_numpy(x, weights, num_steps=t, return_trace=True)
        np.testing.assert_allclose(trace_t[-1], trace_np[t], rtol=1e-12, atol=1e-12)
        expected_yt = trace_np[t] @ weights.w_out.T + weights.b_out
        np.testing.assert_allclose(y_t, expected_yt, rtol=1e-12, atol=1e-12)

    np.testing.assert_allclose(y_pt.detach().cpu().numpy(), y_np, rtol=1e-5, atol=1e-5)


def test_attn_mask_parity() -> None:
    """Additive attention masks produce identical results in NumPy and PyTorch."""
    rng = np.random.default_rng(77)
    weights = _make_synthetic_weights(seed=11, scale=0.1)
    x = rng.normal(0.0, 0.5, size=(6, 6)).astype(np.float64)
    causal_mask = np.triu(np.full((6, 6), -1e9, dtype=np.float64), k=1)

    y_np = run_numpy(x, weights, num_steps=3, attn_mask=causal_mask)
    y_pt = run_torch(x, weights, num_steps=3, dtype=torch.float32, attn_mask=causal_mask)

    assert isinstance(y_np, np.ndarray)
    assert isinstance(y_pt, torch.Tensor)
    np.testing.assert_allclose(y_pt.detach().cpu().numpy(), y_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("fp32_attn_accum", [False, True])
def test_attn_mask_fp16_large_negative_no_nan(fp32_attn_accum: bool) -> None:
    """Large finite negative additive masks (e.g. -1e9) do not overflow to -inf/NaN in float16."""
    rng = np.random.default_rng(78)
    weights = _make_synthetic_weights(seed=13, scale=0.1)
    x = rng.normal(0.0, 0.5, size=(6, 6)).astype(np.float64)

    causal_mask = np.triu(np.full((6, 6), -1e9, dtype=np.float64), k=1)
    y_np_causal = run_numpy(x, weights, num_steps=3, attn_mask=causal_mask)
    y_pt_causal = run_torch(
        x,
        weights,
        num_steps=3,
        dtype=torch.float16,
        fp32_attn_accum=fp32_attn_accum,
        attn_mask=causal_mask,
    )
    assert isinstance(y_pt_causal, torch.Tensor)
    assert y_pt_causal.dtype == torch.float16
    assert torch.isfinite(y_pt_causal).all()
    np.testing.assert_allclose(y_pt_causal.float().cpu().numpy(), y_np_causal, rtol=5e-2, atol=5e-3)

    # A fully-masked row with a finite -1e9 floor must remain finite instead of producing NaN.
    full_row_mask = causal_mask.copy()
    full_row_mask[0, :] = -1e9
    y_np_full = run_numpy(x, weights, num_steps=2, attn_mask=full_row_mask)
    y_pt_full = run_torch(
        x,
        weights,
        num_steps=2,
        dtype=torch.float16,
        fp32_attn_accum=fp32_attn_accum,
        attn_mask=full_row_mask,
    )
    assert isinstance(y_pt_full, torch.Tensor)
    assert y_pt_full.dtype == torch.float16
    assert torch.isfinite(y_pt_full).all()
    np.testing.assert_allclose(y_pt_full.float().cpu().numpy(), y_np_full, rtol=5e-2, atol=5e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float32, 1e-4),
        (torch.bfloat16, 2.5e-2),
        (torch.float16, 5e-3),
    ],
)
def test_cuda_parity(dtype: torch.dtype, atol: float) -> None:
    """Verify CUDA execution matches NumPy float64 reference across FP32/BF16/FP16."""
    rng = np.random.default_rng(555)
    weights = _make_synthetic_weights(seed=42, scale=0.1)
    x = rng.normal(0.0, 0.5, size=(2, 8, 6)).astype(np.float64)

    y_np = run_numpy(x, weights, num_steps=4)
    y_cuda = run_torch(x, weights, num_steps=4, dtype=dtype, device="cuda", fp32_attn_accum=True)

    assert isinstance(y_np, np.ndarray)
    assert isinstance(y_cuda, torch.Tensor)
    assert y_cuda.is_cuda
    assert y_cuda.dtype == dtype
    np.testing.assert_allclose(y_cuda.float().cpu().numpy(), y_np, rtol=5e-2, atol=atol)
