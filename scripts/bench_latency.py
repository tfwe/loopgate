"""Honest 5-tier GPU latency benchmark ladder for loopgate.

Benchmarks five execution tiers on CUDA with identical weights, inputs,
and forward semantics (`src/runner.py`):
  1. PyTorch eager (strict FP32)
  2. torch.compile(mode="default") (strict FP32)
  3. torch.compile(mode="default") + CUDA Graphs (strict FP32)
  4. torch.compile(mode="default") + CUDA Graphs (TF32 matmuls enabled)
  5. Persistent single-launch Triton kernel (FP32 softmax + TF32 matmuls)

Runnable as:
    python -m scripts.bench_latency
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import triton
from torch.profiler import ProfilerActivity, profile

from src.circuit_encode import (
    CH_VAL,
    D_ATTN,
    D_HEAD,
    MAX_NODES,
    N_HEADS,
    decode_nodes,
    encode_circuit,
)
from src.runner import LoopedTransformerWeights, count_parameters, run_torch
from src.sim_oracle import (
    Circuit,
    CircuitBuilder,
    build_4bit_adder,
    build_4bit_alu,
    build_8bit_adder,
)
from src.triton_persistent import (
    inspect_kernel_resources,
    prepare_triton_weights,
    run_triton_persistent,
)
from src.write_weights import DEFAULT_ARTIFACTS_DIR, build_weights

LOOP_COUNTS: tuple[int, ...] = (16, 32, 64, 128)
OUTPUT_PATH: Path = DEFAULT_ARTIFACTS_DIR / "benchmark_results.json"


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width)]


def _make_128_node_circuit() -> Circuit:
    """Construct a deterministic, non-degenerate 128-node DAG exercising all 7-bit addresses."""
    b = CircuitBuilder()
    rng = random.Random(128)
    ids = [b.add_input(f"i{k}") for k in range(8)]
    for k in range(8, MAX_NODES):
        fa = rng.randrange(k)
        fb = rng.randrange(k)
        op = k % 6
        if op == 0:
            nid = b.add_not(fa, name=f"g{k}")
        elif op == 1:
            nid = b.add_and(fa, fb, name=f"g{k}")
        elif op == 2:
            nid = b.add_or(fa, fb, name=f"g{k}")
        elif op == 3:
            nid = b.add_nand(fa, fb, name=f"g{k}")
        elif op == 4:
            nid = b.add_nor(fa, fb, name=f"g{k}")
        else:
            nid = b.add_xor(fa, fb, name=f"g{k}")
        ids.append(nid)
    return b.build(output_ids=ids[-4:], name="circuit_128node")


def _build_benchmark_circuits() -> list[tuple[str, Circuit, list[int]]]:
    return [
        (
            "adder_4bit",
            build_4bit_adder(),
            _int_to_bits(15, 4) + _int_to_bits(1, 4) + [0],
        ),
        (
            "adder_8bit",
            build_8bit_adder(),
            _int_to_bits(0xAA, 8) + _int_to_bits(0x55, 8) + [1],
        ),
        (
            "alu_4bit",
            build_4bit_alu(),
            _int_to_bits(11, 4) + _int_to_bits(6, 4) + _int_to_bits(0, 2),
        ),
        (
            "circuit_128node",
            _make_128_node_circuit(),
            [1, 0, 1, 1, 0, 0, 1, 0],
        ),
    ]


def _make_eager_runner(
    w_gpu: LoopedTransformerWeights[torch.Tensor],
    num_steps: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create a pure-CUDA FP32 forward callable matching `src/runner.py` with zero transfer overhead."""
    w_q = w_gpu.w_q
    w_k = w_gpu.w_k
    w_v = w_gpu.w_v
    w_o = w_gpu.w_o
    w1 = w_gpu.w1
    b1 = w_gpu.b1
    w2 = w_gpu.w2
    scale = float(w_gpu.attn_scale if w_gpu.attn_scale is not None else 1.0 / (D_HEAD**0.5))

    def _forward(h0: torch.Tensor) -> torch.Tensor:
        seq_len = h0.shape[0]
        h = h0
        for _ in range(num_steps):
            q = F.linear(h, w_q).reshape(seq_len, N_HEADS, D_HEAD).transpose(0, 1)
            k = F.linear(h, w_k).reshape(seq_len, N_HEADS, D_HEAD).transpose(0, 1)
            v = F.linear(h, w_v).reshape(seq_len, N_HEADS, D_HEAD).transpose(0, 1)

            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v).transpose(0, 1).reshape(seq_len, D_ATTN)
            h = h + F.linear(ctx, w_o)

            ff_hidden = torch.relu(F.linear(h, w1, b1))
            h = h + F.linear(ff_hidden, w2)
        return h

    return _forward


def _count_cuda_kernels(fn: Callable[[], Any]) -> int:
    """Count CUDA kernel launches recorded by `torch.profiler` for one warmed-up call."""
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(
        int(evt.count)
        for evt in prof.events()
        if evt.device_type == torch.autograd.DeviceType.CUDA and evt.device_time_total > 0
    )


def _measure_tier(
    fn: Callable[[], Any],
    *,
    warmup_iters: int = 25,
    event_iters: int = 100,
    do_bench_warmup_ms: int = 50,
    do_bench_rep_ms: int = 200,
) -> dict[str, float]:
    """Measure GPU latency using both `triton.testing.do_bench` and `torch.cuda.Event`."""
    with torch.no_grad():
        for _ in range(warmup_iters):
            fn()
        torch.cuda.synchronize()

        do_bench_median_ms = float(
            triton.testing.do_bench(
                fn,
                warmup=do_bench_warmup_ms,
                rep=do_bench_rep_ms,
                return_mode="median",
            )
        )

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(event_iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(event_iters)]
        for i in range(event_iters):
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()

    samples = np.asarray([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=np.float64)
    return {
        "do_bench_median_ms": round(do_bench_median_ms, 5),
        "event_mean_ms": round(float(np.mean(samples)), 5),
        "event_p50_ms": round(float(np.percentile(samples, 50)), 5),
        "event_p95_ms": round(float(np.percentile(samples, 95)), 5),
        "event_p99_ms": round(float(np.percentile(samples, 99)), 5),
        "event_min_ms": round(float(np.min(samples)), 5),
        "event_max_ms": round(float(np.max(samples)), 5),
    }


def _verify_parity(
    name: str,
    tier: str,
    out: torch.Tensor,
    ref: torch.Tensor,
) -> dict[str, Any]:
    max_abs_diff = float((out - ref).abs().max().item())
    val_max_abs_diff = float((out[:, CH_VAL] - ref[:, CH_VAL]).abs().max().item())
    discrete_match = decode_nodes(out) == decode_nodes(ref)
    if not discrete_match or val_max_abs_diff >= 1e-3:
        raise RuntimeError(
            f"Parity failure for {name} [{tier}]: discrete_match={discrete_match}, "
            f"val_max_abs_diff={val_max_abs_diff:.3e}"
        )
    return {
        "discrete_match": discrete_match,
        "max_abs_diff": float(f"{max_abs_diff:.3e}"),
        "val_max_abs_diff": float(f"{val_max_abs_diff:.3e}"),
    }


@contextmanager
def _matmul_precision(tf32: bool) -> Iterator[None]:
    """Temporarily set PyTorch FP32 matmul precision (TF32 on vs strict IEEE FP32)."""
    prev_precision = torch.get_float32_matmul_precision()
    prev_allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = tf32
        yield
    finally:
        torch.set_float32_matmul_precision(prev_precision)
        torch.backends.cuda.matmul.allow_tf32 = prev_allow_tf32


def run_benchmark_suite(output_path: Path = OUTPUT_PATH) -> dict[str, Any]:
    """Execute the full 5-tier latency ladder and save results to JSON."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for scripts.bench_latency")

    device = torch.device("cuda")
    weights = build_weights()
    w_gpu = weights.to_torch(dtype=torch.float32, device=device)
    pw = prepare_triton_weights(weights, device=device)

    props = torch.cuda.get_device_properties(device)
    circuits = _build_benchmark_circuits()

    resource_summary: dict[str, Any] = {}
    verified_kernel_launches: dict[str, int] = {}
    for label, circuit, inputs in circuits:
        resource_summary[label] = inspect_kernel_resources(
            circuit.num_nodes, num_steps=32, apply_embed_out=False, device=device
        )
        h0_probe = encode_circuit(
            circuit, inputs, clk_pulse=0, dtype=torch.float32, as_torch=True, device=device
        )
        out_probe = torch.empty_like(h0_probe)
        with torch.no_grad():
            run_triton_persistent(h0_probe, pw, num_steps=32, out=out_probe)
            torch.cuda.synchronize()
        launches = _count_cuda_kernels(
            lambda h0_p=h0_probe, out_p=out_probe: run_triton_persistent(
                h0_p, pw, num_steps=32, out=out_p
            )
        )
        if launches != 1:
            raise RuntimeError(
                f"Expected 1 CUDA kernel launch for Triton on {label} (R=32), got {launches}"
            )
        verified_kernel_launches[label] = launches

    rows: list[dict[str, Any]] = []
    print(
        f"Benchmarking loopgate ({count_parameters(weights)} params) on "
        f"{props.name} (sm_{props.major}{props.minor}, PyTorch {torch.__version__}, Triton {triton.__version__})"
    )
    print(
        f"{'Circuit':16s} {'N':>4s} {'R':>4s} | {'Eager(ms)':>10s} {'Compile(ms)':>11s} "
        f"{'GraphFP32(ms)':>13s} {'GraphTF32(ms)':>13s} {'Triton(ms)':>10s} | "
        f"{'vs GrpFP32':>10s} {'vs GrpTF32':>10s}"
    )
    print("-" * 120)

    for label, circuit, inputs in circuits:
        h0 = encode_circuit(circuit, inputs, clk_pulse=0, dtype=torch.float32, as_torch=True, device=device)

        for num_steps in LOOP_COUNTS:
            with _matmul_precision(False):
                with torch.no_grad():
                    ref = run_torch(h0, weights, num_steps=num_steps, dtype=torch.float32, device=device)
                    torch.cuda.synchronize()

                # Reset Dynamo cache per (circuit, R) so every config compiles cleanly without falling back.
                torch._dynamo.reset()

                # Tier 1: PyTorch eager (strict FP32)
                eager_fn = _make_eager_runner(w_gpu, num_steps)
                with torch.no_grad():
                    y_eager = eager_fn(h0)
                    torch.cuda.synchronize()
                parity_eager = _verify_parity(f"{label}/R={num_steps}", "pytorch_eager", y_eager, ref)
                t_eager = _measure_tier(lambda: eager_fn(h0))

                # Tier 2: torch.compile(mode="default") (strict FP32)
                compiled_fn = torch.compile(_make_eager_runner(w_gpu, num_steps), mode="default")
                with torch.no_grad():
                    # Warm up compilation before checking parity or timing.
                    for _ in range(5):
                        y_compiled = compiled_fn(h0)
                    torch.cuda.synchronize()
                parity_compiled = _verify_parity(
                    f"{label}/R={num_steps}", "torch_compile_default", y_compiled, ref
                )
                t_compiled = _measure_tier(lambda: compiled_fn(h0))

                # Tier 3: torch.compile(mode="default") + CUDA Graphs (strict FP32)
                static_in = h0.clone()
                static_out = torch.empty_like(h0)
                capture_stream = torch.cuda.Stream(device=device)
                capture_stream.wait_stream(torch.cuda.current_stream(device=device))
                with torch.no_grad(), torch.cuda.stream(capture_stream):
                    for _ in range(3):
                        static_out.copy_(compiled_fn(static_in))
                torch.cuda.current_stream(device=device).wait_stream(capture_stream)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(graph):
                    static_out.copy_(compiled_fn(static_in))
                torch.cuda.synchronize()

                graph.replay()
                torch.cuda.synchronize()
                parity_graph = _verify_parity(
                    f"{label}/R={num_steps}", "torch_compile_cudagraph", static_out, ref
                )
                t_graph = _measure_tier(graph.replay)

            # Tier 4: torch.compile(mode="default") + CUDA Graphs (TF32 matmuls enabled)
            with _matmul_precision(True):
                torch._dynamo.reset()
                compiled_tf32_fn = torch.compile(_make_eager_runner(w_gpu, num_steps), mode="default")
                with torch.no_grad():
                    for _ in range(5):
                        _ = compiled_tf32_fn(h0)
                    torch.cuda.synchronize()

                static_in_tf32 = h0.clone()
                static_out_tf32 = torch.empty_like(h0)
                capture_stream_tf32 = torch.cuda.Stream(device=device)
                capture_stream_tf32.wait_stream(torch.cuda.current_stream(device=device))
                with torch.no_grad(), torch.cuda.stream(capture_stream_tf32):
                    for _ in range(3):
                        static_out_tf32.copy_(compiled_tf32_fn(static_in_tf32))
                torch.cuda.current_stream(device=device).wait_stream(capture_stream_tf32)
                torch.cuda.synchronize()

                graph_tf32 = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(graph_tf32):
                    static_out_tf32.copy_(compiled_tf32_fn(static_in_tf32))
                torch.cuda.synchronize()

                graph_tf32.replay()
                torch.cuda.synchronize()
                parity_graph_tf32 = _verify_parity(
                    f"{label}/R={num_steps}", "torch_compile_cudagraph_tf32", static_out_tf32, ref
                )
                t_graph_tf32 = _measure_tier(graph_tf32.replay)

            # Tier 5: Persistent single-launch Triton kernel (FP32 softmax + TF32 matmuls)
            triton_out = torch.empty_like(h0)
            with torch.no_grad():
                run_triton_persistent(h0, pw, num_steps=num_steps, out=triton_out)
                torch.cuda.synchronize()
            parity_triton = _verify_parity(
                f"{label}/R={num_steps}", "triton_persistent", triton_out, ref
            )
            t_triton = _measure_tier(lambda: run_triton_persistent(h0, pw, num_steps=num_steps, out=triton_out))
            triton_kernel_launches = verified_kernel_launches[label]

            speedup_vs_eager = t_eager["do_bench_median_ms"] / t_triton["do_bench_median_ms"]
            speedup_vs_compile = t_compiled["do_bench_median_ms"] / t_triton["do_bench_median_ms"]
            speedup_vs_graph = t_graph["do_bench_median_ms"] / t_triton["do_bench_median_ms"]
            speedup_vs_graph_tf32 = t_graph_tf32["do_bench_median_ms"] / t_triton["do_bench_median_ms"]

            print(
                f"{label:16s} {circuit.num_nodes:4d} {num_steps:4d} | "
                f"{t_eager['do_bench_median_ms']:10.4f} {t_compiled['do_bench_median_ms']:11.4f} "
                f"{t_graph['do_bench_median_ms']:13.4f} {t_graph_tf32['do_bench_median_ms']:13.4f} "
                f"{t_triton['do_bench_median_ms']:10.4f} | "
                f"{speedup_vs_graph:9.2f}x {speedup_vs_graph_tf32:9.2f}x"
            )

            rows.append(
                {
                    "circuit": label,
                    "num_nodes": circuit.num_nodes,
                    "combinational_depth": circuit.combinational_depth(),
                    "num_steps": num_steps,
                    "tiers": {
                        "pytorch_eager": {**t_eager, "parity": parity_eager},
                        "torch_compile_default": {**t_compiled, "parity": parity_compiled},
                        "torch_compile_cudagraph": {**t_graph, "parity": parity_graph},
                        "torch_compile_cudagraph_tf32": {**t_graph_tf32, "parity": parity_graph_tf32},
                        "triton_persistent": {
                            **t_triton,
                            "kernel_launches": triton_kernel_launches,
                            "parity": parity_triton,
                        },
                    },
                    "speedup_triton_vs_eager": round(speedup_vs_eager, 3),
                    "speedup_triton_vs_compile": round(speedup_vs_compile, 3),
                    "speedup_triton_vs_cudagraph": round(speedup_vs_graph, 3),
                    "speedup_triton_vs_cudagraph_tf32": round(speedup_vs_graph_tf32, 3),
                }
            )

    payload = {
        "format_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_param_count": count_parameters(weights),
        "hardware": {
            "gpu_name": props.name,
            "compute_capability": f"sm_{props.major}{props.minor}",
            "multiprocessor_count": int(props.multi_processor_count),
            "total_memory_mib": round(props.total_memory / (1024 * 1024), 1),
        },
        "software": {
            "pytorch_version": torch.__version__,
            "triton_version": triton.__version__,
            "cuda_version": torch.version.cuda,
        },
        "methodology": {
            "dtype": "float32",
            "batch_size": 1,
            "tf32_matched_baseline": True,
            "warmup_iters": 25,
            "event_iters": 100,
            "do_bench_warmup_ms": 50,
            "do_bench_rep_ms": 200,
            "notes": (
                "All tiers use pre-resident CUDA FP32 weights and inputs, excluding compile and "
                "host-to-device copy overhead. torch._dynamo.reset() is called per (circuit, R) "
                "to prevent cache-limit fallback. Tiers 1-3 run strict IEEE FP32; Tier 4 enables "
                "TF32 matmuls (torch.set_float32_matmul_precision('high'), allow_tf32=True) to "
                "match Triton's TF32 dot precision."
            ),
            "caveats": {
                "batch_size_1_single_cta": (
                    f"Single-circuit (B=1) persistent Triton launches grid=(1,), occupying 1 of "
                    f"{int(props.multi_processor_count)} SMs to minimize single-circuit latency; "
                    "grid=(B,) scales across SMs for batched execution."
                ),
                "tf32_comparison": (
                    "Triton persistent kernel uses TF32 matmuls (tf32x3 on W2 and optional embed/out) "
                    "with FP32 softmax. Compare primarily against torch_compile_cudagraph_tf32 for "
                    "like-for-like precision; strict FP32 baselines are reported alongside."
                ),
                "register_spills": {
                    "spills_by_circuit": {k: int(v["n_spills"]) for k, v in resource_summary.items()},
                    "note": (
                        "BLOCK_N=64/128 hits the 255-register ceiling with minor local-memory spills "
                        "while staying well below the 99 KB sm_120 SMEM limit."
                    ),
                },
            },
        },
        "triton_kernel_resources": resource_summary,
        "results": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote benchmark results to {output_path}")
    return payload


def main() -> None:
    run_benchmark_suite()


if __name__ == "__main__":
    main()
