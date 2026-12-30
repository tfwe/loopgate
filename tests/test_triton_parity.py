"""Parity, single-kernel-launch, SMEM guardrail, and sub-1ms tests for Triton persistent kernel."""

from __future__ import annotations

import json
import random

import numpy as np
import os
import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from src.circuit_encode import (
    CH_VAL,
    MAX_NODES,
    decode_nodes,
    decode_nodes_array,
    decode_outputs,
    encode_circuit,
    pack_heterogeneous_batch,
    set_circuit_inputs,
    set_clk_pulse,
)
from src.runner import run_numpy, run_torch
from src.sim_oracle import (
    Circuit,
    CircuitBuilder,
    CircuitSimulator,
    build_4bit_adder,
    build_4bit_alu,
    build_4bit_shift_register,
    build_8bit_adder,
    build_8bit_fibonacci,
    build_rule110,
    evaluate_combinational_reference,
    fuzz_circuit,
)
pytest.importorskip("triton", reason="triton not installed (optional [gpu] extra)")

from src.triton_persistent import (
    MAX_SMEM_BYTES_SM120,
    inspect_kernel_resources,
    prepare_triton_weights,
    run_triton_persistent,
)
from src.write_weights import DEFAULT_ARTIFACTS_DIR, build_weights

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device required for Triton persistent kernel tests",
)


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width)]


def _make_128_node_circuit() -> Circuit:
    """Construct a deterministic 128-node circuit exercising all 7-bit addresses."""
    b = CircuitBuilder()
    ids = [b.add_input(f"i{k}") for k in range(8)]
    for k in range(8, MAX_NODES):
        fa = (k * 7 + 3) % k
        fb = (k * 13 + 5) % k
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
    return b.build(output_ids=ids[-4:], name="max_128_node_circuit")


def test_triton_matches_golden_trace_and_runner() -> None:
    """Exact discrete match and <1e-3 val drift vs runner & artifacts/golden_trace.json."""
    trace_path = DEFAULT_ARTIFACTS_DIR / "golden_trace.json"
    assert trace_path.is_file()
    golden = json.loads(trace_path.read_text(encoding="utf-8"))

    weights = build_weights()
    pw = prepare_triton_weights(weights, device="cuda")

    # Combinational golden traces: 4-bit adder and 4-bit ALU.
    for key, builder in (("adder_4bit", build_4bit_adder), ("alu_4bit", build_4bit_alu)):
        circuit = builder()
        for case in golden["circuits"][key]["cases"]:
            h0_np = encode_circuit(circuit, case["inputs"], clk_pulse=0, dtype=np.float32)
            h0_cuda = torch.as_tensor(h0_np, dtype=torch.float32, device="cuda")
            steps = int(case["num_steps"])

            y_triton = run_triton_persistent(h0_cuda, pw, num_steps=steps)
            y_torch = run_torch(h0_cuda, weights, num_steps=steps, dtype=torch.float32, device="cuda")
            y_np = run_numpy(h0_np, weights, num_steps=steps)

            assert y_triton.shape == (circuit.num_nodes, 40)
            assert torch.isfinite(y_triton).all()

            assert decode_outputs(y_triton, circuit) == case["expected_outputs"]
            assert decode_nodes(y_triton) == case["steps"][-1]["node_vals"]
            assert decode_nodes(y_triton) == decode_nodes(y_torch)

            val_diff_torch = float((y_triton[:, CH_VAL] - y_torch[:, CH_VAL]).abs().max().item())
            val_diff_np = float(np.max(np.abs(y_triton[:, CH_VAL].cpu().numpy() - y_np[:, CH_VAL])))
            assert val_diff_torch < 1e-3, f"{key}/{case['label']} val_diff_torch={val_diff_torch}"
            assert val_diff_np < 1e-3, f"{key}/{case['label']} val_diff_np={val_diff_np}"

    # Multi-cycle 4-bit shift register golden trace.
    sr = build_4bit_shift_register()
    sr_case = golden["circuits"]["shift_register_4bit"]["cases"][0]
    sim = CircuitSimulator(sr)
    sim.reset()
    h_triton = encode_circuit(sr, [0], clk_pulse=0, dtype=torch.float32, as_torch=True, device="cuda")
    h_ref = h_triton.clone()

    for cycle in sr_case["cycles"]:
        bit = int(cycle["serial_in"])
        sim.set_inputs([bit])
        h_triton = set_clk_pulse(set_circuit_inputs(h_triton, sr, [bit]), 0)
        h_ref = set_clk_pulse(set_circuit_inputs(h_ref, sr, [bit]), 0)

        oracle_settle = sim.tick()
        h_triton = run_triton_persistent(h_triton, pw, num_steps=1)
        h_ref = run_torch(h_ref, weights, num_steps=1, dtype=torch.float32, device="cuda")
        assert decode_nodes(h_triton) == oracle_settle == cycle["steps"][1]["node_vals"]

        oracle_capture = sim.clock_step()
        h_triton = run_triton_persistent(set_clk_pulse(h_triton, 1), pw, num_steps=1)
        h_ref = run_torch(set_clk_pulse(h_ref, 1), weights, num_steps=1, dtype=torch.float32, device="cuda")
        assert decode_nodes(h_triton) == oracle_capture == cycle["steps"][2]["node_vals"]
        assert decode_outputs(h_triton, sr) == cycle["expected_outputs"]

        val_diff = float((h_triton[:, CH_VAL] - h_ref[:, CH_VAL]).abs().max().item())
        assert val_diff < 1e-3
        h_triton = set_clk_pulse(h_triton, 0)
        h_ref = set_clk_pulse(h_ref, 0)


def test_triton_4bit_adder_8bit_adder_4bit_alu_and_128node_parity() -> None:
    """Verify single-circuit parity across 4-bit adder, 4-bit ALU, 8-bit adder, and 128-node circuit."""
    weights = build_weights()
    pw = prepare_triton_weights(weights, device="cuda")

    cases: list[tuple[Circuit, list[int]]] = [
        (build_4bit_adder(), _int_to_bits(15, 4) + _int_to_bits(1, 4) + [0]),
        (build_4bit_adder(), _int_to_bits(9, 4) + _int_to_bits(13, 4) + [1]),
        *[
            (build_4bit_alu(), _int_to_bits(13, 4) + _int_to_bits(6, 4) + _int_to_bits(op, 2))
            for op in range(4)
        ],
        (build_8bit_adder(), _int_to_bits(255, 8) + _int_to_bits(0, 8) + [1]),
        (build_8bit_adder(), _int_to_bits(0xAB, 8) + _int_to_bits(0x55, 8) + [1]),
        (_make_128_node_circuit(), [1, 0, 1, 1, 0, 0, 1, 0]),
    ]

    for circuit, inputs in cases:
        depth = circuit.combinational_depth()
        expected_nodes = evaluate_combinational_reference(circuit, inputs)
        h0 = encode_circuit(circuit, inputs, clk_pulse=0, dtype=torch.float32, as_torch=True, device="cuda")

        y_triton = run_triton_persistent(h0, pw, num_steps=depth)
        y_torch = run_torch(h0, weights, num_steps=depth, dtype=torch.float32, device="cuda")

        assert y_triton.shape == (circuit.num_nodes, 40)
        assert decode_nodes(y_triton) == expected_nodes
        assert decode_nodes(y_triton) == decode_nodes(y_torch)
        val_diff = float((y_triton[:, CH_VAL] - y_torch[:, CH_VAL]).abs().max().item())
        assert val_diff < 1e-3, f"{circuit.name}: val_diff={val_diff}"


def test_triton_batched_b16_parity() -> None:
    """Verify batched (B=16, N, 40) execution across 4-bit adder, 4-bit ALU, and 8-bit adder."""
    weights = build_weights()
    pw = prepare_triton_weights(weights, device="cuda")
    rng = random.Random(2026)

    for circuit in (build_4bit_adder(), build_4bit_alu(), build_8bit_adder()):
        depth = circuit.combinational_depth()
        n_in = len(circuit.input_ids)
        h_list: list[np.ndarray] = []
        exp_list: list[list[int]] = []
        for _ in range(16):
            inputs = [rng.randint(0, 1) for _ in range(n_in)]
            h_list.append(encode_circuit(circuit, inputs, clk_pulse=0, dtype=np.float32))
            exp_list.append(evaluate_combinational_reference(circuit, inputs))

        batch_cuda = torch.as_tensor(np.stack(h_list, axis=0), dtype=torch.float32, device="cuda")
        assert batch_cuda.shape == (16, circuit.num_nodes, 40)

        y_triton = run_triton_persistent(batch_cuda, pw, num_steps=depth)
        y_torch = run_torch(batch_cuda, weights, num_steps=depth, dtype=torch.float32, device="cuda")

        assert y_triton.shape == batch_cuda.shape
        np.testing.assert_array_equal(decode_nodes_array(y_triton), np.asarray(exp_list, dtype=np.int8))
        np.testing.assert_array_equal(decode_nodes_array(y_triton), decode_nodes_array(y_torch))

        val_diff = float((y_triton[..., CH_VAL] - y_torch[..., CH_VAL]).abs().max().item())
        assert val_diff < 1e-3, f"batched {circuit.name}: val_diff={val_diff}"


def test_triton_multicycle_shift_register_extended() -> None:
    """Verify 12-cycle sequential shift register with clk_pulse=0 hold and clk_pulse=1 capture."""
    weights = build_weights()
    pw = prepare_triton_weights(weights, device="cuda")
    sr = build_4bit_shift_register()
    sim = CircuitSimulator(sr)
    sim.reset()

    h = encode_circuit(sr, [0], clk_pulse=0, dtype=torch.float32, as_torch=True, device="cuda")
    h_ref = h.clone()

    # Holding clk_pulse=0 for 5 steps with serial_in=1 must NOT shift DFFs.
    sim.set_inputs([1])
    for _ in range(5):
        sim.tick()
    h = run_triton_persistent(set_clk_pulse(set_circuit_inputs(h, sr, [1]), 0), pw, num_steps=5)
    h_ref = run_torch(set_clk_pulse(set_circuit_inputs(h_ref, sr, [1]), 0), weights, num_steps=5, dtype=torch.float32, device="cuda")
    assert decode_outputs(h, sr) == [0, 0, 0, 0]
    assert decode_nodes(h) == sim.state
    assert float((h[:, CH_VAL] - h_ref[:, CH_VAL]).abs().max().item()) < 1e-3

    bit_stream = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0]
    expected_reg = [0, 0, 0, 0]
    for bit in bit_stream:
        sim.set_inputs([bit])
        sim.propagate()
        h = run_triton_persistent(set_clk_pulse(set_circuit_inputs(h, sr, [bit]), 0), pw, num_steps=2)
        h_ref = run_torch(set_clk_pulse(set_circuit_inputs(h_ref, sr, [bit]), 0), weights, num_steps=2, dtype=torch.float32, device="cuda")
        assert decode_outputs(h, sr) == expected_reg

        sim.clock_step()
        h = run_triton_persistent(set_clk_pulse(h, 1), pw, num_steps=1)
        h_ref = run_torch(set_clk_pulse(h_ref, 1), weights, num_steps=1, dtype=torch.float32, device="cuda")
        h = set_clk_pulse(h, 0)
        h_ref = set_clk_pulse(h_ref, 0)

        expected_reg = [bit, expected_reg[0], expected_reg[1], expected_reg[2]]
        assert decode_outputs(h, sr) == expected_reg
        assert decode_nodes(h) == sim.state
        assert float((h[:, CH_VAL] - h_ref[:, CH_VAL]).abs().max().item()) < 1e-3


def test_triton_single_kernel_launch_r32() -> None:
    """Verify torch.profiler records exactly 1 CUDA kernel launch for R=32 loops."""
    weights = build_weights()
    alu = build_4bit_alu()
    h0 = encode_circuit(
        alu,
        _int_to_bits(11, 4) + _int_to_bits(6, 4) + _int_to_bits(0, 2),
        clk_pulse=0,
        dtype=torch.float32,
        as_torch=True,
        device="cuda",
    )

    # Warm up once to compile Triton kernel and populate weight cache.
    _ = run_triton_persistent(h0, weights, num_steps=32)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        y = run_triton_persistent(h0, weights, num_steps=32)
        torch.cuda.synchronize()

    assert torch.isfinite(y).all()
    cuda_kernel_events = [
        evt
        for evt in prof.events()
        if evt.device_type == torch.autograd.DeviceType.CUDA and evt.device_time_total > 0
    ]
    total_launches = sum(int(evt.count) for evt in cuda_kernel_events)
    assert total_launches == 1, (
        f"Expected exactly 1 CUDA kernel launch for R=32, got {total_launches}: "
        f"{[(e.name, e.count) for e in cuda_kernel_events]}"
    )


def test_triton_sm120_resource_guardrails() -> None:
    """Verify SMEM < 99 KB and zero tcgen05/wgmma/tmem PTX across all BLOCK_N tiers."""
    for seq_len in (5, 29, 57, 70, 128):
        info = inspect_kernel_resources(seq_len, num_steps=32, apply_embed_out=False)
        assert info["shared_bytes"] < MAX_SMEM_BYTES_SM120, (
            f"seq_len={seq_len} SMEM {info['shared_bytes']} >= {MAX_SMEM_BYTES_SM120}"
        )
        assert info["forbidden_ptx"] == [], f"Forbidden PTX tokens found: {info['forbidden_ptx']}"


@pytest.mark.skipif(
    os.environ.get("LOOPGATE_RUN_PERF_TESTS") != "1",
    reason="Hardware-dependent RTX 5070 Ti latency check; set LOOPGATE_RUN_PERF_TESTS=1 to run",
)
def test_triton_sub_1ms_p95_latency() -> None:
    """Verify warmed-up p95 latency < 1.0 ms on RTX 5070 Ti across canonical circuits at R=32."""
    weights = build_weights()
    pw = prepare_triton_weights(weights, device="cuda")

    bench_circuits = [
        (build_4bit_adder(), _int_to_bits(15, 4) + _int_to_bits(1, 4) + [0]),
        (build_8bit_adder(), _int_to_bits(0xAA, 8) + _int_to_bits(0x55, 8) + [1]),
        (build_4bit_alu(), _int_to_bits(11, 4) + _int_to_bits(6, 4) + _int_to_bits(0, 2)),
        (_make_128_node_circuit(), [1, 0, 1, 1, 0, 0, 1, 0]),
    ]

    num_warmup = 30
    num_iters = 200

    for circuit, inputs in bench_circuits:
        h0 = encode_circuit(circuit, inputs, clk_pulse=0, dtype=torch.float32, as_torch=True, device="cuda")
        out = torch.empty_like(h0)

        for _ in range(num_warmup):
            run_triton_persistent(h0, pw, num_steps=32, out=out)
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]
        for i in range(num_iters):
            starts[i].record()
            run_triton_persistent(h0, pw, num_steps=32, out=out)
            ends[i].record()
        torch.cuda.synchronize()

        latencies_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
        p95_ms = float(np.percentile(latencies_ms, 95))
        assert p95_ms < 1.0, f"{circuit.name} (N={circuit.num_nodes}, R=32) p95={p95_ms:.4f} ms >= 1.0 ms"


def test_triton_rule110_28_generations() -> None:
    """Verify 24-cell Turing-complete Rule 110 matches oracle across 28 generations in Triton."""
    weights = build_weights()
    pw = prepare_triton_weights(weights, device="cuda")
    r110 = build_rule110(24, periodic=True)
    settle = r110.combinational_depth()

    sim = CircuitSimulator(r110)
    sim.reset(dff_state={23: 1})
    h = encode_circuit(r110, [], clk_pulse=0, dff_state={23: 1}, dtype=torch.float32, as_torch=True, device="cuda")
    h_ref = h.clone()

    for gen in range(1, 29):
        for _ in range(settle):
            sim.tick()
        h = run_triton_persistent(set_clk_pulse(h, 0), pw, num_steps=settle)
        h_ref = run_torch(set_clk_pulse(h_ref, 0), weights, num_steps=settle, dtype=torch.float32, device="cuda")

        sim.clock_step()
        h = run_triton_persistent(set_clk_pulse(h, 1), pw, num_steps=1)
        h_ref = run_torch(set_clk_pulse(h_ref, 1), weights, num_steps=1, dtype=torch.float32, device="cuda")

        h = set_clk_pulse(h, 0)
        h_ref = set_clk_pulse(h_ref, 0)
        assert decode_outputs(h, r110) == sim.get_outputs(), f"Rule 110 gen {gen} mismatch"
        assert float((h[:, CH_VAL] - h_ref[:, CH_VAL]).abs().max().item()) < 1e-3


def test_triton_8bit_fibonacci_sequence() -> None:
    """Verify 8-bit Fibonacci state machine produces [0, 1, 1, 2, ..., 233] in Triton."""
    weights = build_weights()
    pw = prepare_triton_weights(weights, device="cuda")
    fib = build_8bit_fibonacci()
    settle = fib.combinational_depth()

    h = encode_circuit(fib, [], clk_pulse=0, dff_state={8: 1}, dtype=torch.float32, as_torch=True, device="cuda")
    h_ref = h.clone()

    def _a_val(state: torch.Tensor) -> int:
        bits = decode_outputs(state, fib)[:8]
        return sum(b << i for i, b in enumerate(bits))

    got = [_a_val(h)]
    for _ in range(13):
        h = run_triton_persistent(set_clk_pulse(h, 0), pw, num_steps=settle)
        h_ref = run_torch(set_clk_pulse(h_ref, 0), weights, num_steps=settle, dtype=torch.float32, device="cuda")
        h = run_triton_persistent(set_clk_pulse(h, 1), pw, num_steps=1)
        h_ref = run_torch(set_clk_pulse(h_ref, 1), weights, num_steps=1, dtype=torch.float32, device="cuda")
        h = set_clk_pulse(h, 0)
        h_ref = set_clk_pulse(h_ref, 0)
        got.append(_a_val(h))
        assert float((h[:, CH_VAL] - h_ref[:, CH_VAL]).abs().max().item()) < 1e-3

    assert got == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]


def test_triton_heterogeneous_b256_single_launch() -> None:
    """Run 256 distinct circuit topologies (incl. Rule 110, Fib, ALU, adders, DAGs) in 1 launch."""
    weights = build_weights()
    pw = prepare_triton_weights(weights, device="cuda")
    rng = random.Random(20261230)

    items: list[tuple[Circuit, list[int], dict[int, int] | None]] = [
        (build_4bit_adder(), _int_to_bits(15, 4) + _int_to_bits(1, 4) + [0], None),
        (build_8bit_adder(), _int_to_bits(0xAA, 8) + _int_to_bits(0x55, 8) + [1], None),
        (build_4bit_alu(), _int_to_bits(11, 4) + _int_to_bits(6, 4) + [0, 0], None),
        (build_8bit_fibonacci(), [], {8: 1}),
        (build_rule110(24, periodic=True), [], {23: 1}),
    ]
    for idx in range(251):
        n_in = rng.randint(4, 8)
        n_gates = rng.randint(24, 96)
        circ = fuzz_circuit(seed=5000 + idx, num_inputs=n_in, num_gates=n_gates, num_dffs=0, num_outputs=4)
        inputs = [rng.randint(0, 1) for _ in range(n_in)]
        items.append((circ, inputs, None))

    batch = pack_heterogeneous_batch(items, pad_to=128, clk_pulse=0, dtype=torch.float32, as_torch=True, device="cuda")
    assert batch.shape == (256, 128, 40)

    num_steps = 17
    out_buf = torch.empty_like(batch)
    run_triton_persistent(batch, pw, num_steps=num_steps, out=out_buf)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run_triton_persistent(batch, pw, num_steps=num_steps, out=out_buf)
        torch.cuda.synchronize()

    total_launches = sum(
        int(evt.count)
        for evt in prof.events()
        if evt.device_type == torch.autograd.DeviceType.CUDA and evt.device_time_total > 0
    )
    assert total_launches == 1

    ref = run_torch(batch, weights, num_steps=num_steps, dtype=torch.float32, device="cuda")
    out_bits = decode_nodes_array(out_buf)
    ref_bits = decode_nodes_array(ref)
    np.testing.assert_array_equal(out_bits, ref_bits)
    assert float((out_buf[..., CH_VAL] - ref[..., CH_VAL]).abs().max().item()) < 1e-3

    # Verify oracle match on every pure combinational slot whose depth <= num_steps.
    for b, (circ, inputs, dff_state) in enumerate(items):
        if dff_state is None and len(circ.dff_ids) == 0 and num_steps >= circ.combinational_depth():
            expected = evaluate_combinational_reference(circ, inputs)
            assert out_bits[b, : circ.num_nodes].tolist() == expected
