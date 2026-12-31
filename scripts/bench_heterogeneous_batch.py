"""Heterogeneous multi-circuit batching benchmark across all RTX 5070 Ti SMs.

Demonstrates a capability unique to universal fixed-weight circuit interpreters:
packing up to B = 4,096 *distinct* circuit topologies (combinational + clocked)
into a single (B, N, 40) tensor and evaluating all R loop steps across all 70 SMs
in one persistent Triton kernel launch (grid=(B,)).

Compares three TF32-matched CUDA tiers (pre-resident GPU tensors, no H2D copies):
  1. PyTorch eager batched (TF32 enabled)
  2. torch.compile(mode="default") + CUDA Graphs batched (TF32 enabled)
  3. Persistent single-launch Triton kernel (FP32 softmax + TF32 matmuls)

Runnable as:
    python -m scripts.bench_heterogeneous_batch
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
import triton

from src.circuit_encode import (
    CH_VAL,
    D_ATTN,
    D_HEAD,
    N_HEADS,
    decode_nodes_array,
    pack_heterogeneous_batch,
)
from src.runner import LoopedTransformerWeights, count_parameters, run_torch
from src.sim_oracle import (
    Circuit,
    build_4bit_adder,
    build_4bit_alu,
    build_8bit_adder,
    build_8bit_fibonacci,
    build_rule110,
    evaluate_combinational_reference,
    fuzz_circuit,
)
from src.triton_persistent import prepare_triton_weights, run_triton_persistent
from src.write_weights import DEFAULT_ARTIFACTS_DIR, build_weights

OUTPUT_PATH: Path = DEFAULT_ARTIFACTS_DIR / "batch_benchmark_results.json"

SWEEP_CONFIGS: tuple[tuple[int, int, tuple[int, ...]], ...] = (
    (64, 16, (1, 16, 70, 256, 1024, 4096)),
    (128, 16, (1, 16, 70, 256, 1024, 4096)),
    (64, 32, (1, 70, 1024, 4096)),
)


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width)]


def _build_heterogeneous_pool(
    pad_to: int,
    max_batch: int = 4096,
) -> list[tuple[Circuit, list[int], dict[int, int] | None]]:
    """Build `max_batch` distinct circuit topologies fitting inside `pad_to` nodes."""
    items: list[tuple[Circuit, list[int], dict[int, int] | None]] = []
    if pad_to == 64:
        rng = random.Random(1000)
        items.append((build_4bit_adder(), _int_to_bits(15, 4) + _int_to_bits(1, 4) + [0], None))
        items.append((build_8bit_adder(), _int_to_bits(0xAA, 8) + _int_to_bits(0x55, 8) + [1], None))
        items.append((build_8bit_fibonacci(), [], {8: 1}))
        for b in range(len(items), max_batch):
            n_in = rng.randint(4, 8)
            n_gates = rng.randint(20, 48)
            circ = fuzz_circuit(
                seed=1000 + b,
                num_inputs=n_in,
                num_gates=n_gates,
                num_dffs=0,
                num_outputs=4,
            )
            inputs = [rng.randint(0, 1) for _ in range(n_in)]
            items.append((circ, inputs, None))
    elif pad_to == 128:
        rng = random.Random(20000)
        items.append((build_4bit_adder(), _int_to_bits(15, 4) + _int_to_bits(1, 4) + [0], None))
        items.append((build_8bit_adder(), _int_to_bits(0xAA, 8) + _int_to_bits(0x55, 8) + [1], None))
        items.append((build_4bit_alu(), _int_to_bits(11, 4) + _int_to_bits(6, 4) + [0, 0], None))
        items.append((build_8bit_fibonacci(), [], {8: 1}))
        items.append((build_rule110(24, periodic=True), [], {23: 1}))
        for b in range(len(items), max_batch):
            n_in = rng.randint(6, 8)
            n_gates = rng.randint(50, 108)
            circ = fuzz_circuit(
                seed=20000 + b,
                num_inputs=n_in,
                num_gates=n_gates,
                num_dffs=0,
                num_outputs=4,
            )
            inputs = [rng.randint(0, 1) for _ in range(n_in)]
            items.append((circ, inputs, None))
    else:
        raise ValueError(f"Unsupported pad_to={pad_to}")

    assert len(items) == max_batch
    assert all(entry[0].num_nodes <= pad_to for entry in items)
    return items


def _make_batched_eager_runner(
    w_gpu: LoopedTransformerWeights[torch.Tensor],
    num_steps: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    w_q = w_gpu.w_q
    w_k = w_gpu.w_k
    w_v = w_gpu.w_v
    w_o = w_gpu.w_o
    w1 = w_gpu.w1
    b1 = w_gpu.b1
    w2 = w_gpu.w2
    scale = float(w_gpu.attn_scale if w_gpu.attn_scale is not None else 1.0 / (D_HEAD**0.5))

    def _forward(h0: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = h0.shape
        h = h0
        for _ in range(num_steps):
            q = F.linear(h, w_q).reshape(bsz, seq_len, N_HEADS, D_HEAD).transpose(1, 2)
            k = F.linear(h, w_k).reshape(bsz, seq_len, N_HEADS, D_HEAD).transpose(1, 2)
            v = F.linear(h, w_v).reshape(bsz, seq_len, N_HEADS, D_HEAD).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, D_ATTN)
            h = h + F.linear(ctx, w_o)
            ff_hidden = torch.relu(F.linear(h, w1, b1))
            h = h + F.linear(ff_hidden, w2)
        return h

    return _forward


@contextmanager
def _matmul_precision(tf32: bool) -> Iterator[None]:
    prev_precision = torch.get_float32_matmul_precision()
    prev_allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = tf32
        yield
    finally:
        torch.set_float32_matmul_precision(prev_precision)
        torch.backends.cuda.matmul.allow_tf32 = prev_allow_tf32


def _count_cuda_kernels(fn: Callable[[], Any]) -> int:
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(
        int(evt.count)
        for evt in prof.events()
        if evt.device_type == torch.autograd.DeviceType.CUDA and evt.device_time_total > 0
    )


def _measure_median_ms(
    fn: Callable[[], Any],
    *,
    warmup_iters: int = 10,
    do_bench_warmup_ms: int = 50,
    do_bench_rep_ms: int = 200,
) -> float:
    with torch.no_grad():
        for _ in range(warmup_iters):
            fn()
        torch.cuda.synchronize()
        return float(
            triton.testing.do_bench(
                fn,
                warmup=do_bench_warmup_ms,
                rep=do_bench_rep_ms,
                return_mode="median",
            )
        )


def _verify_batch_parity(
    out: torch.Tensor,
    ref: torch.Tensor,
    items: list[tuple[Circuit, list[int], dict[int, int] | None]],
    num_steps: int,
    *,
    tier: str,
    check_oracle: bool = False,
) -> tuple[int, float]:
    out_bits = decode_nodes_array(out)
    ref_bits = decode_nodes_array(ref)
    row_matches = np.all(out_bits == ref_bits, axis=1)
    exact_circuits = int(np.sum(row_matches))
    val_max_abs_diff = float((out[..., CH_VAL] - ref[..., CH_VAL]).abs().max().item())

    if exact_circuits != len(items) or val_max_abs_diff >= 1e-3:
        bad_idx = int(np.argmax(~row_matches)) if exact_circuits != len(items) else -1
        raise RuntimeError(
            f"Parity failure [{tier}]: exact={exact_circuits}/{len(items)}, "
            f"first_bad={bad_idx}, val_max_abs_diff={val_max_abs_diff:.3e}"
        )

    if check_oracle:
        # Check every pure combinational slot whose depth <= num_steps against the ground-truth oracle.
        for b, (circ, inputs, dff_state) in enumerate(items):
            if dff_state is None and len(circ.dff_ids) == 0 and num_steps >= circ.combinational_depth():
                expected = evaluate_combinational_reference(circ, inputs)
                got = out_bits[b, : circ.num_nodes].tolist()
                if got != expected:
                    raise RuntimeError(f"Oracle mismatch [{tier}] at slot {b} ({circ.name})")

    return exact_circuits, val_max_abs_diff


def run_batch_benchmark(output_path: Path = OUTPUT_PATH) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for scripts.bench_heterogeneous_batch")

    device = torch.device("cuda")
    weights = build_weights()
    w_gpu = weights.to_torch(dtype=torch.float32, device=device)
    pw = prepare_triton_weights(weights, device=device)
    props = torch.cuda.get_device_properties(device)

    print(
        f"Heterogeneous batch benchmark ({count_parameters(weights)} params) on "
        f"{props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)"
    )
    print(
        f"{'pad':>4s} {'R':>3s} {'B':>5s} | {'EagerTF32':>10s} {'GraphTF32':>10s} "
        f"{'Triton':>10s} | {'us/circ':>8s} {'circ/sec':>12s} {'vs Grp':>7s} {'Exact':>9s} {'Launches':>8s}"
    )
    print("-" * 108)

    pools: dict[int, list[tuple[Circuit, list[int], dict[int, int] | None]]] = {
        64: _build_heterogeneous_pool(64, max_batch=4096),
        128: _build_heterogeneous_pool(128, max_batch=4096),
    }

    # Verify single CUDA kernel launch for every (pad_to, R, B) cell BEFORE creating
    # any CUDA Graphs (avoids CUPTI dropping events after repeated graph capture/teardown).
    verified_launches: dict[str, int] = {}
    for pad_to, num_steps, batch_sizes in SWEEP_CONFIGS:
        pool = pools[pad_to]
        for bsz in batch_sizes:
            h_probe = pack_heterogeneous_batch(
                pool[:bsz],
                pad_to=pad_to,
                clk_pulse=0,
                dtype=torch.float32,
                as_torch=True,
                device=device,
            )
            out_probe = torch.empty_like(h_probe)
            with torch.no_grad():
                run_triton_persistent(h_probe, pw, num_steps=num_steps, out=out_probe)
                torch.cuda.synchronize()
            launches = _count_cuda_kernels(
                lambda h_p=h_probe, o_p=out_probe, r=num_steps: run_triton_persistent(
                    h_p, pw, num_steps=r, out=o_p
                )
            )
            if launches != 1:
                raise RuntimeError(
                    f"Expected 1 Triton launch at N={pad_to}, R={num_steps}, B={bsz}, got {launches}"
                )
            verified_launches[f"N{pad_to}_R{num_steps}_B{bsz}"] = launches
            del h_probe, out_probe
    torch.cuda.empty_cache()

    rows: list[dict[str, Any]] = []

    for pad_to, num_steps, batch_sizes in SWEEP_CONFIGS:
        pool = pools[pad_to]
        for bsz in batch_sizes:
            subset = pool[:bsz]
            unique_topologies = len({entry[0].name for entry in subset})
            total_active_nodes = sum(entry[0].num_nodes for entry in subset)

            h0 = pack_heterogeneous_batch(
                subset,
                pad_to=pad_to,
                clk_pulse=0,
                dtype=torch.float32,
                as_torch=True,
                device=device,
            )

            # Strict FP32 reference for exact parity validation (chunked at large B to stay light on VRAM).
            ref_chunks: list[torch.Tensor] = []
            with _matmul_precision(False), torch.no_grad():
                chunk_size = 512
                for start in range(0, bsz, chunk_size):
                    ref_chunks.append(
                        run_torch(
                            h0[start : start + chunk_size],
                            weights,
                            num_steps=num_steps,
                            dtype=torch.float32,
                            device=device,
                        )
                    )
                ref = torch.cat(ref_chunks, dim=0)
                torch.cuda.synchronize()
            del ref_chunks

            # Tier 1: PyTorch eager batched (TF32)
            with _matmul_precision(True), torch.no_grad():
                eager_fn = _make_batched_eager_runner(w_gpu, num_steps)
                y_eager = eager_fn(h0)
                torch.cuda.synchronize()
                _verify_batch_parity(
                    y_eager, ref, subset, num_steps, tier=f"eager_tf32/N={pad_to}/R={num_steps}/B={bsz}"
                )
                del y_eager
                eager_ms = _measure_median_ms(lambda: eager_fn(h0))

                # Tier 2: torch.compile + CUDA Graphs batched (TF32)
                torch._dynamo.reset()
                compiled_fn = torch.compile(_make_batched_eager_runner(w_gpu, num_steps), mode="default")
                for _ in range(3):
                    _ = compiled_fn(h0)
                torch.cuda.synchronize()

                static_in = h0.clone()
                static_out = torch.empty_like(h0)
                capture_stream = torch.cuda.Stream(device=device)
                capture_stream.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        static_out.copy_(compiled_fn(static_in))
                torch.cuda.current_stream(device=device).wait_stream(capture_stream)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out.copy_(compiled_fn(static_in))
                torch.cuda.synchronize()

                graph.replay()
                torch.cuda.synchronize()
                _verify_batch_parity(
                    static_out, ref, subset, num_steps, tier=f"graph_tf32/N={pad_to}/R={num_steps}/B={bsz}"
                )
                graph_ms = _measure_median_ms(graph.replay)

                del graph, static_in, static_out, capture_stream, compiled_fn

                chunk_size_graph = 1024
                if bsz > chunk_size_graph and bsz % chunk_size_graph == 0:
                    torch._dynamo.reset()
                    compiled_chunk_fn = torch.compile(_make_batched_eager_runner(w_gpu, num_steps), mode="default")
                    for _ in range(3):
                        _ = compiled_chunk_fn(h0[:chunk_size_graph])
                    torch.cuda.synchronize()
                    static_in_c = h0.clone()
                    static_out_c = torch.empty_like(h0)
                    c_stream = torch.cuda.Stream(device=device)
                    c_stream.wait_stream(torch.cuda.current_stream(device=device))
                    with torch.cuda.stream(c_stream):
                        for _ in range(2):
                            for start in range(0, bsz, chunk_size_graph):
                                static_out_c[start : start + chunk_size_graph].copy_(compiled_chunk_fn(static_in_c[start : start + chunk_size_graph]))
                    torch.cuda.current_stream(device=device).wait_stream(c_stream)
                    torch.cuda.synchronize()
                    c_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(c_graph):
                        for start in range(0, bsz, chunk_size_graph):
                            static_out_c[start : start + chunk_size_graph].copy_(compiled_chunk_fn(static_in_c[start : start + chunk_size_graph]))
                    torch.cuda.synchronize()
                    c_graph.replay()
                    torch.cuda.synchronize()
                    _verify_batch_parity(static_out_c, ref, subset, num_steps, tier=f"graph_tf32_chunk1024/N={pad_to}/R={num_steps}/B={bsz}")
                    graph_chunked_ms = _measure_median_ms(c_graph.replay)
                    del c_graph, static_in_c, static_out_c, c_stream, compiled_chunk_fn
                else:
                    graph_chunked_ms = graph_ms

                del eager_fn

            # Tier 3: Persistent single-launch Triton kernel grid=(B,)
            triton_out = torch.empty_like(h0)
            with torch.no_grad():
                run_triton_persistent(h0, pw, num_steps=num_steps, out=triton_out)
                torch.cuda.synchronize()
                exact_circuits, val_max_abs_diff = _verify_batch_parity(
                    triton_out,
                    ref,
                    subset,
                    num_steps,
                    tier=f"triton/N={pad_to}/R={num_steps}/B={bsz}",
                    check_oracle=(bsz in (1, 70, 4096)),
                )
                triton_ms = _measure_median_ms(
                    lambda: run_triton_persistent(h0, pw, num_steps=num_steps, out=triton_out)
                )
                launches = verified_launches[f"N{pad_to}_R{num_steps}_B{bsz}"]

            del triton_out, ref, h0
            gc.collect()
            torch.cuda.empty_cache()

            per_circuit_us = (triton_ms * 1000.0) / bsz
            circuits_per_sec = bsz / (triton_ms / 1000.0)
            gate_steps_per_sec = (total_active_nodes * num_steps) / (triton_ms / 1000.0)
            speedup_vs_eager = eager_ms / triton_ms
            speedup_vs_graph = graph_ms / triton_ms
            speedup_vs_graph_chunked = graph_chunked_ms / triton_ms

            print(
                f"{pad_to:4d} {num_steps:3d} {bsz:5d} | "
                f"{eager_ms:8.4f}ms {graph_ms:8.4f}ms {triton_ms:8.4f}ms | "
                f"{per_circuit_us:8.3f} {circuits_per_sec:12,.0f} {speedup_vs_graph:6.2f}x "
                f"{exact_circuits:4d}/{bsz:<4d} {launches:8d}"
            )

            rows.append(
                {
                    "pad_to": pad_to,
                    "num_steps": num_steps,
                    "batch_size": bsz,
                    "unique_topologies": unique_topologies,
                    "total_active_nodes": total_active_nodes,
                    "tiers": {
                        "pytorch_eager_tf32": {"batch_latency_ms": round(eager_ms, 5)},
                        "torch_compile_cudagraph_tf32": {"batch_latency_ms": round(graph_ms, 5)},
                        "torch_compile_cudagraph_tf32_chunk1024": {"batch_latency_ms": round(graph_chunked_ms, 5)},
                        "triton_persistent": {
                            "batch_latency_ms": round(triton_ms, 5),
                            "kernel_launches": launches,
                        },
                    },
                    "per_circuit_us": round(per_circuit_us, 4),
                    "circuits_per_sec": round(circuits_per_sec, 1),
                    "gate_steps_per_sec": round(gate_steps_per_sec, 1),
                    "speedup_triton_vs_eager_tf32": round(speedup_vs_eager, 3),
                    "speedup_triton_vs_cudagraph_tf32": round(speedup_vs_graph, 3),
                    "speedup_triton_vs_cudagraph_tf32_chunk1024": round(speedup_vs_graph_chunked, 3),
                    "exact_circuits": exact_circuits,
                    "val_max_abs_diff": float(f"{val_max_abs_diff:.3e}"),
                }
            )

    payload: dict[str, Any] = {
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
            "tf32_matched": True,
            "heterogeneous_circuits": True,
            "do_bench_warmup_ms": 50,
            "do_bench_rep_ms": 200,
            "notes": (
                "Each batch item b in [0, B) is a distinct digital logic circuit padded with "
                "unique-address CONST0 tokens to pad_to. All three tiers run TF32 matmuls on "
                "pre-resident CUDA tensors with identical weights (8,352 params, unchanged)."
            ),
        },
        "verified_kernel_launches": verified_launches,
        "results": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {output_path}")
    return payload


def main() -> None:
    run_batch_benchmark()


if __name__ == "__main__":
    main()
