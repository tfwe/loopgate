"""Empirical precision and Gaussian weight-noise collapse sweep for loopgate Phase 3.

Evaluates:
  1. Numerical precision sweep across fp64, fp32, bf16 (with and without
     fp32_attn_accum), and fp16 (with and without fp32_attn_accum).
  2. Weight-noise robustness sweep for both additive (`W + N(0, sigma^2)`) and
     multiplicative (`W * (1 + N(0, sigma^2))`) Gaussian perturbations across
     `sigma in [0.0, 0.1]`.

Benchmarked across:
  - 4-bit ALU (64 stratified cases across ADD/AND/OR/XOR)
  - 8-bit ripple-carry adder (10 corner + 54 random cases)
  - 24 seeded fuzzed combinational DAGs (4 input vectors each = 96 evaluations)

Runnable as:
    python -m scripts.bench_precision_noise
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from src.circuit_encode import CH_VAL, decode_nodes_array, encode_circuit
from src.runner import LoopedTransformerWeights, count_parameters, run_numpy, run_torch
from src.sim_oracle import (
    Circuit,
    build_4bit_alu,
    build_8bit_adder,
    evaluate_combinational_reference,
    fuzz_circuit,
)
from src.write_weights import DEFAULT_ARTIFACTS_DIR, build_weights

OUTPUT_PATH: Path = DEFAULT_ARTIFACTS_DIR / "noise_sweep.json"

NOISE_SIGMAS: tuple[float, ...] = (
    0.0,
    0.001,
    0.002,
    0.005,
    0.01,
    0.015,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
)
NOISE_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)

PRECISION_CONFIGS: tuple[dict[str, Any], ...] = (
    {"label": "fp64", "backend": "numpy", "dtype": "float64", "fp32_attn_accum": False},
    {"label": "fp32", "backend": "torch", "dtype": "float32", "fp32_attn_accum": False},
    {"label": "bf16_fp32_attn", "backend": "torch", "dtype": "bfloat16", "fp32_attn_accum": True},
    {"label": "bf16_native_attn", "backend": "torch", "dtype": "bfloat16", "fp32_attn_accum": False},
    {"label": "fp16_fp32_attn", "backend": "torch", "dtype": "float16", "fp32_attn_accum": True},
    {"label": "fp16_native_attn", "backend": "torch", "dtype": "float16", "fp32_attn_accum": False},
)

_TORCH_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


@dataclass(frozen=True)
class BatchedSuite:
    name: str
    circuits: tuple[Circuit, ...]
    batches_h0: tuple[np.ndarray, ...]  # Each (B, N, 40) float32
    expected_nodes: tuple[np.ndarray, ...]  # Each (B, N) int8
    output_indices: tuple[tuple[int, ...], ...]
    depths: tuple[int, ...]

    @property
    def total_cases(self) -> int:
        return sum(int(b.shape[0]) for b in self.batches_h0)


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width)]


def _build_alu_suite() -> BatchedSuite:
    alu = build_4bit_alu()
    rng = random.Random(202601)
    h_list: list[np.ndarray] = []
    exp_list: list[list[int]] = []
    for op in range(4):
        op_bits = _int_to_bits(op, 2)
        for _ in range(16):
            a = rng.randrange(16)
            b = rng.randrange(16)
            inputs = _int_to_bits(a, 4) + _int_to_bits(b, 4) + op_bits
            h_list.append(encode_circuit(alu, inputs, clk_pulse=0, dtype=np.float32))
            exp_list.append(evaluate_combinational_reference(alu, inputs))
    return BatchedSuite(
        name="alu_4bit",
        circuits=(alu,),
        batches_h0=(np.stack(h_list, axis=0),),
        expected_nodes=(np.asarray(exp_list, dtype=np.int8),),
        output_indices=(tuple(alu.output_ids),),
        depths=(alu.combinational_depth(),),
    )


def _build_adder8_suite() -> BatchedSuite:
    adder8 = build_8bit_adder()
    corner_cases = [
        (0, 0, 0),
        (0, 0, 1),
        (255, 0, 1),
        (0, 255, 1),
        (255, 255, 0),
        (255, 255, 1),
        (0xAA, 0x55, 0),
        (0xAA, 0x55, 1),
        (0x0F, 0xF0, 1),
        (128, 128, 0),
    ]
    rng = random.Random(202602)
    cases = corner_cases + [
        (rng.randrange(256), rng.randrange(256), rng.randrange(2)) for _ in range(54)
    ]
    h_list: list[np.ndarray] = []
    exp_list: list[list[int]] = []
    for a, b, cin in cases:
        inputs = _int_to_bits(a, 8) + _int_to_bits(b, 8) + [cin]
        h_list.append(encode_circuit(adder8, inputs, clk_pulse=0, dtype=np.float32))
        exp_list.append(evaluate_combinational_reference(adder8, inputs))
    return BatchedSuite(
        name="adder_8bit",
        circuits=(adder8,),
        batches_h0=(np.stack(h_list, axis=0),),
        expected_nodes=(np.asarray(exp_list, dtype=np.int8),),
        output_indices=(tuple(adder8.output_ids),),
        depths=(adder8.combinational_depth(),),
    )


def _build_fuzzed_dags_suite() -> BatchedSuite:
    rng = random.Random(202603)
    circuits: list[Circuit] = []
    batches_h0: list[np.ndarray] = []
    expected_nodes: list[np.ndarray] = []
    output_indices: list[tuple[int, ...]] = []
    depths: list[int] = []

    for seed in range(24):
        num_inputs = rng.randint(3, 6)
        num_gates = rng.randint(14, 32)
        num_outputs = rng.randint(3, 6)
        circuit = fuzz_circuit(
            seed + 1000,
            num_inputs=num_inputs,
            num_gates=num_gates,
            num_dffs=0,
            num_outputs=num_outputs,
        )
        h_list: list[np.ndarray] = []
        exp_list: list[list[int]] = []
        for _ in range(4):
            inputs = [rng.randint(0, 1) for _ in range(num_inputs)]
            h_list.append(encode_circuit(circuit, inputs, clk_pulse=0, dtype=np.float32))
            exp_list.append(evaluate_combinational_reference(circuit, inputs))
        circuits.append(circuit)
        batches_h0.append(np.stack(h_list, axis=0))
        expected_nodes.append(np.asarray(exp_list, dtype=np.int8))
        output_indices.append(tuple(circuit.output_ids))
        depths.append(max(circuit.combinational_depth(), 1))

    return BatchedSuite(
        name="fuzzed_dags",
        circuits=tuple(circuits),
        batches_h0=tuple(batches_h0),
        expected_nodes=tuple(expected_nodes),
        output_indices=tuple(output_indices),
        depths=tuple(depths),
    )


def _perturb_weights(
    weights: LoopedTransformerWeights[np.ndarray],
    *,
    mode: str,
    sigma: float,
    seed: int,
) -> LoopedTransformerWeights[np.ndarray]:
    if sigma == 0.0:
        return weights
    rng = np.random.default_rng(seed)

    def _apply(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        if mode == "additive":
            return (arr + noise).astype(np.float32, copy=False)
        if mode == "multiplicative":
            return (arr * (1.0 + noise)).astype(np.float32, copy=False)
        raise ValueError(f"Unknown noise mode {mode!r}")

    return LoopedTransformerWeights(
        n_heads=weights.n_heads,
        w_embed=_apply(weights.w_embed),  # type: ignore[arg-type]
        b_embed=_apply(weights.b_embed),
        w_q=_apply(weights.w_q),  # type: ignore[arg-type]
        b_q=_apply(weights.b_q),
        w_k=_apply(weights.w_k),  # type: ignore[arg-type]
        b_k=_apply(weights.b_k),
        w_v=_apply(weights.w_v),  # type: ignore[arg-type]
        b_v=_apply(weights.b_v),
        w_o=_apply(weights.w_o),  # type: ignore[arg-type]
        b_o=_apply(weights.b_o),
        w1=_apply(weights.w1),  # type: ignore[arg-type]
        b1=_apply(weights.b1),
        w2=_apply(weights.w2),  # type: ignore[arg-type]
        b2=_apply(weights.b2),
        w_out=_apply(weights.w_out),  # type: ignore[arg-type]
        b_out=_apply(weights.b_out),
        attn_scale=weights.attn_scale,
    )


def _evaluate_suite(
    suite: BatchedSuite,
    weights: LoopedTransformerWeights[np.ndarray],
    *,
    backend: str,
    dtype_name: str,
    fp32_attn_accum: bool,
    device: torch.device,
) -> dict[str, Any]:
    total_cases = 0
    finite_cases = 0
    output_exact_cases = 0
    all_nodes_exact_cases = 0
    total_output_bits = 0
    correct_output_bits = 0
    total_node_bits = 0
    correct_node_bits = 0
    max_val_errs: list[float] = []

    with torch.no_grad():
        for h0_batch, exp_nodes, out_ids, depth in zip(
            suite.batches_h0,
            suite.expected_nodes,
            suite.output_indices,
            suite.depths,
        ):
            if backend == "numpy":
                y = run_numpy(h0_batch, weights, num_steps=depth)
                y_np = np.asarray(y, dtype=np.float64)
            else:
                torch_dtype = _TORCH_DTYPE_MAP[dtype_name]
                y_t = run_torch(
                    h0_batch,
                    weights,
                    num_steps=depth,
                    dtype=torch_dtype,
                    device=device,
                    fp32_attn_accum=fp32_attn_accum,
                )
                y_np = y_t.detach().cpu().to(torch.float32).numpy()

            batch_size = int(h0_batch.shape[0])
            total_cases += batch_size

            finite_mask = np.all(np.isfinite(y_np), axis=(1, 2))
            finite_cases += int(np.sum(finite_mask))

            pred_nodes = decode_nodes_array(y_np)
            out_idx = np.asarray(out_ids, dtype=np.int64)

            pred_out = pred_nodes[:, out_idx]
            exp_out = exp_nodes[:, out_idx]

            # Non-finite rows are strictly counted as incorrect.
            valid_row = finite_mask[:, None]
            out_bit_matches = (pred_out == exp_out) & valid_row
            node_bit_matches = (pred_nodes == exp_nodes) & valid_row

            correct_output_bits += int(np.sum(out_bit_matches))
            total_output_bits += int(exp_out.size)
            correct_node_bits += int(np.sum(node_bit_matches))
            total_node_bits += int(exp_nodes.size)

            output_exact_cases += int(np.sum(np.all(out_bit_matches, axis=1)))
            all_nodes_exact_cases += int(np.sum(np.all(node_bit_matches, axis=1)))

            if np.any(finite_mask):
                val_errs = np.max(
                    np.abs(y_np[finite_mask, :, CH_VAL] - exp_nodes[finite_mask].astype(np.float64)),
                    axis=1,
                )
                max_val_errs.extend(float(v) for v in val_errs.tolist())

    return {
        "total_cases": total_cases,
        "finite_rate": round(finite_cases / total_cases, 6),
        "output_exact_acc": round(output_exact_cases / total_cases, 6),
        "all_nodes_exact_acc": round(all_nodes_exact_cases / total_cases, 6),
        "output_bit_acc": round(correct_output_bits / total_output_bits, 6),
        "node_bit_acc": round(correct_node_bits / total_node_bits, 6),
        "mean_max_val_err": round(float(np.mean(max_val_errs)), 6) if max_val_errs else None,
        "worst_max_val_err": round(float(np.max(max_val_errs)), 6) if max_val_errs else None,
    }


def _summarize_collapse(entries: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(entries, key=lambda row: float(row["sigma"]))
    max_sigma_100: float | None = None
    prefix_100 = True
    first_below_99: float | None = None
    first_below_50: float | None = None
    for row in ordered:
        sigma = float(row["sigma"])
        acc = float(row["output_exact_acc"])
        if prefix_100:
            if acc >= 1.0:
                max_sigma_100 = sigma
            else:
                prefix_100 = False
        if first_below_99 is None and acc < 0.99:
            first_below_99 = sigma
        if first_below_50 is None and acc < 0.50:
            first_below_50 = sigma
    return {
        "max_sigma_100pct_output_exact": max_sigma_100,
        "first_sigma_below_99pct": first_below_99,
        "first_sigma_below_50pct": first_below_50,
    }


def run_precision_noise_sweep(output_path: Path = OUTPUT_PATH) -> dict[str, Any]:
    """Run dtype precision sweep and additive/multiplicative weight-noise collapse sweep."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = build_weights()
    suites = (
        _build_alu_suite(),
        _build_adder8_suite(),
        _build_fuzzed_dags_suite(),
    )

    # 1. Precision sweep
    precision_results: dict[str, list[dict[str, Any]]] = {}
    print(f"=== Precision Sweep (device={device}) ===")
    print(f"{'Suite':12s} {'Config':18s} | {'OutExact':>9s} {'NodeExact':>9s} {'OutBit':>8s} {'Finite':>7s} {'WorstValErr':>11s}")
    print("-" * 82)
    for suite in suites:
        suite_rows: list[dict[str, Any]] = []
        for cfg in PRECISION_CONFIGS:
            metrics = _evaluate_suite(
                suite,
                weights,
                backend=cfg["backend"],
                dtype_name=cfg["dtype"],
                fp32_attn_accum=bool(cfg["fp32_attn_accum"]),
                device=device,
            )
            row = {
                "config": cfg["label"],
                "dtype": cfg["dtype"],
                "fp32_attn_accum": bool(cfg["fp32_attn_accum"]),
                **metrics,
            }
            suite_rows.append(row)
            worst_str = f"{metrics['worst_max_val_err']:.2e}" if metrics["worst_max_val_err"] is not None else "NaN"
            print(
                f"{suite.name:12s} {cfg['label']:18s} | "
                f"{metrics['output_exact_acc']:9.4f} {metrics['all_nodes_exact_acc']:9.4f} "
                f"{metrics['output_bit_acc']:8.4f} {metrics['finite_rate']:7.4f} {worst_str:>11s}"
            )
        precision_results[suite.name] = suite_rows

    # 2. Weight noise sweep (FP32)
    noise_results: dict[str, dict[str, list[dict[str, Any]]]] = {"additive": {}, "multiplicative": {}}
    collapse_summary: dict[str, dict[str, dict[str, Any]]] = {"additive": {}, "multiplicative": {}}

    for mode in ("additive", "multiplicative"):
        print(f"\n=== Weight Noise Sweep: {mode.upper()} (FP32, {len(NOISE_SEEDS)} seeds/sigma) ===")
        print(f"{'Suite':12s} {'Sigma':>7s} | {'OutExact':>9s} {'NodeExact':>9s} {'OutBit':>8s} {'NodeBit':>8s} {'Finite':>7s}")
        print("-" * 74)
        for suite in suites:
            entries: list[dict[str, Any]] = []
            for sigma in NOISE_SIGMAS:
                seeds = (NOISE_SEEDS[0],) if sigma == 0.0 else NOISE_SEEDS
                per_seed: list[dict[str, Any]] = []
                for seed in seeds:
                    noisy_w = _perturb_weights(weights, mode=mode, sigma=sigma, seed=seed)
                    per_seed.append(
                        _evaluate_suite(
                            suite,
                            noisy_w,
                            backend="torch",
                            dtype_name="float32",
                            fp32_attn_accum=False,
                            device=device,
                        )
                    )
                out_exact_vals = [r["output_exact_acc"] for r in per_seed]
                node_exact_vals = [r["all_nodes_exact_acc"] for r in per_seed]
                out_bit_vals = [r["output_bit_acc"] for r in per_seed]
                node_bit_vals = [r["node_bit_acc"] for r in per_seed]
                finite_vals = [r["finite_rate"] for r in per_seed]
                err_vals = [r["mean_max_val_err"] for r in per_seed if r["mean_max_val_err"] is not None]

                entry = {
                    "sigma": sigma,
                    "num_seeds": len(seeds),
                    "output_exact_acc": round(float(np.mean(out_exact_vals)), 6),
                    "output_exact_std": round(float(np.std(out_exact_vals)), 6),
                    "all_nodes_exact_acc": round(float(np.mean(node_exact_vals)), 6),
                    "output_bit_acc": round(float(np.mean(out_bit_vals)), 6),
                    "node_bit_acc": round(float(np.mean(node_bit_vals)), 6),
                    "finite_rate": round(float(np.mean(finite_vals)), 6),
                    "mean_max_val_err": round(float(np.mean(err_vals)), 6) if err_vals else None,
                }
                entries.append(entry)
                print(
                    f"{suite.name:12s} {sigma:7.3f} | "
                    f"{entry['output_exact_acc']:9.4f} {entry['all_nodes_exact_acc']:9.4f} "
                    f"{entry['output_bit_acc']:8.4f} {entry['node_bit_acc']:8.4f} {entry['finite_rate']:7.4f}"
                )
            noise_results[mode][suite.name] = entries
            collapse_summary[mode][suite.name] = _summarize_collapse(entries)

    payload = {
        "format_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_param_count": count_parameters(weights),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "suites": {
            suite.name: {
                "num_circuits": len(suite.circuits),
                "total_cases": suite.total_cases,
                "max_depth": max(suite.depths),
            }
            for suite in suites
        },
        "sigmas": list(NOISE_SIGMAS),
        "noise_seeds": list(NOISE_SEEDS),
        "precision_sweep": precision_results,
        "noise_sweep": noise_results,
        "collapse_summary": collapse_summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote precision & noise sweep results to {output_path}")
    return payload


def main() -> None:
    run_precision_noise_sweep()


if __name__ == "__main__":
    main()
