"""End-to-end accuracy, idempotence, and precision parity tests for loopgate Phase 2."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch

from src.circuit_encode import (
    decode_nodes,
    decode_nodes_array,
    decode_outputs,
    encode_circuit,
    set_circuit_inputs,
    set_clk_pulse,
)
from src.runner import run_numpy, run_torch
from src.sim_oracle import (
    CircuitSimulator,
    build_4bit_adder,
    build_4bit_alu,
    build_4bit_shift_register,
    build_8bit_adder,
    evaluate_combinational_reference,
    fuzz_circuit,
)
from src.write_weights import DEFAULT_ARTIFACTS_DIR, build_weights


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width)]


def _bits_to_int(bits: list[int] | np.ndarray) -> int:
    out = 0
    for i, bit in enumerate(bits):
        out |= (int(bit) & 1) << i
    return out


def test_4bit_adder_all_512_cases() -> None:
    """100% exact match vs oracle on all 2^9 = 512 4-bit ripple-carry adder cases."""
    weights = build_weights()
    adder = build_4bit_adder()
    depth = adder.combinational_depth()

    h_list: list[np.ndarray] = []
    expected_nodes: list[list[int]] = []
    expected_arith: list[tuple[int, int]] = []

    for a in range(16):
        for b in range(16):
            for cin in (0, 1):
                inputs = _int_to_bits(a, 4) + _int_to_bits(b, 4) + [cin]
                h_list.append(encode_circuit(adder, inputs, clk_pulse=0, dtype=np.float32))
                expected_nodes.append(evaluate_combinational_reference(adder, inputs))
                total = a + b + cin
                expected_arith.append((total & 0xF, (total >> 4) & 1))

    batch = np.stack(h_list, axis=0)
    assert batch.shape == (512, adder.num_nodes, 40)

    y_pt = run_torch(batch, weights, num_steps=depth, dtype=torch.float32)
    y_np = run_numpy(batch, weights, num_steps=depth)

    decoded_pt = decode_nodes_array(y_pt)
    decoded_np = decode_nodes_array(y_np)
    expected_arr = np.asarray(expected_nodes, dtype=np.int8)

    np.testing.assert_array_equal(decoded_pt, expected_arr)
    np.testing.assert_array_equal(decoded_np, expected_arr)

    for idx, (exp_sum, exp_cout) in enumerate(expected_arith):
        outs = [int(decoded_pt[idx, oid]) for oid in adder.output_ids]
        assert _bits_to_int(outs[:4]) == exp_sum
        assert outs[4] == exp_cout


def test_8bit_adder_corner_and_120_random_cases() -> None:
    """100% exact match vs oracle on 10 corner + 120 random 8-bit adder cases."""
    weights = build_weights()
    adder = build_8bit_adder()
    depth = adder.combinational_depth()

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
    rng = random.Random(2026)
    random_cases = [(rng.randrange(256), rng.randrange(256), rng.randrange(2)) for _ in range(120)]
    all_cases = corner_cases + random_cases

    h_list: list[np.ndarray] = []
    expected_nodes: list[list[int]] = []
    for a, b, cin in all_cases:
        inputs = _int_to_bits(a, 8) + _int_to_bits(b, 8) + [cin]
        h_list.append(encode_circuit(adder, inputs, clk_pulse=0, dtype=np.float32))
        expected_nodes.append(evaluate_combinational_reference(adder, inputs))

    batch = np.stack(h_list, axis=0)
    assert batch.shape == (130, adder.num_nodes, 40)

    y_pt = run_torch(batch, weights, num_steps=depth, dtype=torch.float32)
    y_np = run_numpy(batch, weights, num_steps=depth)
    decoded_pt = decode_nodes_array(y_pt)
    decoded_np = decode_nodes_array(y_np)
    expected_arr = np.asarray(expected_nodes, dtype=np.int8)

    np.testing.assert_array_equal(decoded_pt, expected_arr)
    np.testing.assert_array_equal(decoded_np, expected_arr)

    for idx, (a, b, cin) in enumerate(all_cases):
        total = a + b + cin
        outs = [int(decoded_pt[idx, oid]) for oid in adder.output_ids]
        assert _bits_to_int(outs[:8]) == (total & 0xFF)
        assert outs[8] == ((total >> 8) & 1)


def test_4bit_alu_all_ops_exhaustive_1024_cases() -> None:
    """100% exact match vs oracle on all 1024 4-bit ALU cases (ADD/AND/OR/XOR)."""
    weights = build_weights()
    alu = build_4bit_alu()
    depth = alu.combinational_depth()

    h_list: list[np.ndarray] = []
    expected_nodes: list[list[int]] = []
    expected_outs: list[tuple[int, int]] = []

    for op in range(4):
        op_bits = _int_to_bits(op, 2)
        for a in range(16):
            for b in range(16):
                inputs = _int_to_bits(a, 4) + _int_to_bits(b, 4) + op_bits
                h_list.append(encode_circuit(alu, inputs, clk_pulse=0, dtype=np.float32))
                expected_nodes.append(evaluate_combinational_reference(alu, inputs))
                if op == 0:
                    expected_outs.append(((a + b) & 0xF, ((a + b) >> 4) & 1))
                elif op == 1:
                    expected_outs.append((a & b, 0))
                elif op == 2:
                    expected_outs.append((a | b, 0))
                else:
                    expected_outs.append((a ^ b, 0))

    batch = np.stack(h_list, axis=0)
    assert batch.shape == (1024, alu.num_nodes, 40)

    y_pt = run_torch(batch, weights, num_steps=depth, dtype=torch.float32)
    decoded_pt = decode_nodes_array(y_pt)
    expected_arr = np.asarray(expected_nodes, dtype=np.int8)
    np.testing.assert_array_equal(decoded_pt, expected_arr)

    # Stratified NumPy float64 reference cross-check across all 4 opcodes.
    sample_indices = [0, 17, 130, 255, 256, 300, 511, 512, 600, 767, 768, 900, 1023]
    y_np_sample = run_numpy(batch[sample_indices], weights, num_steps=depth)
    np.testing.assert_array_equal(decode_nodes_array(y_np_sample), expected_arr[sample_indices])

    for idx, (exp_res, exp_cout) in enumerate(expected_outs):
        outs = [int(decoded_pt[idx, oid]) for oid in alu.output_ids]
        assert _bits_to_int(outs[:4]) == exp_res
        assert outs[4] == exp_cout


def test_4bit_shift_register_multicycle() -> None:
    """Verify explicit clk_pulse gating and 12-cycle shift register parity with oracle."""
    weights = build_weights()
    sr = build_4bit_shift_register()
    sim = CircuitSimulator(sr)

    h = encode_circuit(sr, [0], clk_pulse=0, dtype=np.float32)
    assert decode_outputs(h, sr) == [0, 0, 0, 0]

    # Holding clk_pulse=0 with serial_in=1 for 5 loops must not shift DFFs.
    sim.set_inputs([1])
    h = set_circuit_inputs(h, sr, [1])
    h = set_clk_pulse(h, 0)
    for _ in range(5):
        sim.tick()
    h = run_numpy(h, weights, num_steps=5)
    assert decode_outputs(h, sr) == [0, 0, 0, 0]
    assert decode_nodes(h) == sim.state

    bit_stream = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0]
    expected_reg = [0, 0, 0, 0]

    for bit in bit_stream:
        sim.set_inputs([bit])
        h = set_circuit_inputs(h, sr, [bit])
        h = set_clk_pulse(h, 0)

        sim.propagate()
        h = run_numpy(h, weights, num_steps=2)
        assert decode_outputs(h, sr) == expected_reg

        sim.clock_step()
        h = run_numpy(set_clk_pulse(h, 1), weights, num_steps=1)
        h = set_clk_pulse(h, 0)

        expected_reg = [bit, expected_reg[0], expected_reg[1], expected_reg[2]]
        assert decode_outputs(h, sr) == expected_reg
        assert decode_nodes(h) == sim.state


def test_fuzzed_sequential_circuits_multicycle() -> None:
    """Verify 10 randomized sequential circuits with DFF feedback over 5 clock cycles each."""
    weights = build_weights()
    rng = random.Random(31415)

    for seed in range(200, 210):
        num_inputs = rng.randint(2, 5)
        num_gates = rng.randint(8, 24)
        num_dffs = rng.randint(1, 4)
        circuit = fuzz_circuit(
            seed,
            num_inputs=num_inputs,
            num_gates=num_gates,
            num_dffs=num_dffs,
            num_outputs=min(4, num_dffs + 1),
        )
        depth = max(circuit.combinational_depth(), 1)
        sim = CircuitSimulator(circuit)
        sim.reset()

        h = encode_circuit(circuit, [0] * num_inputs, clk_pulse=0, dtype=np.float32)
        for _cycle in range(5):
            inputs = [rng.randint(0, 1) for _ in range(num_inputs)]
            sim.set_inputs(inputs)
            sim.propagate()

            h = set_circuit_inputs(h, circuit, inputs)
            h = set_clk_pulse(h, 0)
            h = run_numpy(h, weights, num_steps=depth)
            assert decode_nodes(h) == sim.state, f"Settle mismatch on seq seed={seed}"

            sim.clock_step()
            h = run_numpy(set_clk_pulse(h, 1), weights, num_steps=1)
            h = set_clk_pulse(h, 0)
            assert [decode_nodes(h)[did] for did in circuit.dff_ids] == [
                sim.state[did] for did in circuit.dff_ids
            ], f"DFF capture mismatch on seq seed={seed}"


def test_120_fuzzed_dag_circuits() -> None:
    """100% exact match on all nodes across 120 randomized combinational DAG circuits."""
    weights = build_weights()
    rng = random.Random(1337)

    for seed in range(120):
        num_inputs = rng.randint(2, 6)
        num_gates = rng.randint(8, 36)
        num_outputs = rng.randint(1, 6)
        circuit = fuzz_circuit(
            seed,
            num_inputs=num_inputs,
            num_gates=num_gates,
            num_dffs=0,
            num_outputs=num_outputs,
        )
        depth = max(circuit.combinational_depth(), 1)
        inputs = [rng.randint(0, 1) for _ in range(num_inputs)]

        ref_state = evaluate_combinational_reference(circuit, inputs)
        h0 = encode_circuit(circuit, inputs, clk_pulse=0, dtype=np.float32)
        y_pt = run_torch(h0, weights, num_steps=depth, dtype=torch.float32)

        assert decode_nodes(y_pt) == ref_state, f"Mismatch on DAG seed={seed}"


def test_fixed_point_idempotence_R_2R_4R() -> None:
    """Running R, 2R, and 4R steps must yield identical states within < 1e-6."""
    weights = build_weights()
    test_cases = [
        (build_4bit_adder(), _int_to_bits(13, 4) + _int_to_bits(9, 4) + [1]),
        (build_8bit_adder(), _int_to_bits(0xAB, 8) + _int_to_bits(0x55, 8) + [1]),
        *[
            (build_4bit_alu(), _int_to_bits(14, 4) + _int_to_bits(7, 4) + _int_to_bits(op, 2))
            for op in range(4)
        ],
        (build_4bit_shift_register(), [1]),
    ]
    rng = random.Random(9001)
    for seed in range(10):
        c = fuzz_circuit(seed, num_inputs=4, num_gates=20, num_dffs=0, num_outputs=4)
        test_cases.append((c, [rng.randint(0, 1) for _ in range(4)]))

    for circuit, inputs in test_cases:
        r = max(circuit.combinational_depth(), 1)
        h0 = encode_circuit(circuit, inputs, clk_pulse=0, dtype=np.float32)

        h_r = run_numpy(h0, weights, num_steps=r)
        h_2r = run_numpy(h0, weights, num_steps=2 * r)
        h_4r = run_numpy(h0, weights, num_steps=4 * r)

        assert decode_nodes(h_r) == decode_nodes(h_2r) == decode_nodes(h_4r)
        assert float(np.max(np.abs(h_2r - h_r))) < 1e-6
        assert float(np.max(np.abs(h_4r - h_r))) < 1e-6


@pytest.mark.parametrize(
    ("dtype", "fp32_attn_accum"),
    [
        (torch.float32, False),
        (torch.bfloat16, True),
        (torch.bfloat16, False),
        (torch.float16, True),
        (torch.float16, False),
    ],
)
def test_precision_parity_fp32_bf16_fp16(
    dtype: torch.dtype,
    fp32_attn_accum: bool,
) -> None:
    """Verify exact decoded match in FP32, BF16, and FP16 against NumPy reference and oracle."""
    weights = build_weights()

    # 4-bit adder (sample of 64 cases)
    adder4 = build_4bit_adder()
    rng = random.Random(42)
    h4_list = []
    exp4 = []
    for _ in range(64):
        inputs = [rng.randint(0, 1) for _ in range(9)]
        h4_list.append(encode_circuit(adder4, inputs, clk_pulse=0, dtype=np.float32))
        exp4.append(evaluate_combinational_reference(adder4, inputs))
    b4 = np.stack(h4_list, axis=0)
    y4 = run_torch(b4, weights, num_steps=adder4.combinational_depth(), dtype=dtype, fp32_attn_accum=fp32_attn_accum)
    assert torch.isfinite(y4).all()
    np.testing.assert_array_equal(decode_nodes_array(y4), np.asarray(exp4, dtype=np.int8))

    # 8-bit adder (32 cases)
    adder8 = build_8bit_adder()
    h8_list = []
    exp8 = []
    for _ in range(32):
        inputs = [rng.randint(0, 1) for _ in range(17)]
        h8_list.append(encode_circuit(adder8, inputs, clk_pulse=0, dtype=np.float32))
        exp8.append(evaluate_combinational_reference(adder8, inputs))
    b8 = np.stack(h8_list, axis=0)
    y8 = run_torch(b8, weights, num_steps=adder8.combinational_depth(), dtype=dtype, fp32_attn_accum=fp32_attn_accum)
    assert torch.isfinite(y8).all()
    np.testing.assert_array_equal(decode_nodes_array(y8), np.asarray(exp8, dtype=np.int8))

    # 4-bit ALU (all 4 opcodes)
    alu = build_4bit_alu()
    ha_list = []
    exp_a = []
    for op in range(4):
        for _ in range(16):
            inputs = [rng.randint(0, 1) for _ in range(8)] + _int_to_bits(op, 2)
            ha_list.append(encode_circuit(alu, inputs, clk_pulse=0, dtype=np.float32))
            exp_a.append(evaluate_combinational_reference(alu, inputs))
    ba = np.stack(ha_list, axis=0)
    ya = run_torch(ba, weights, num_steps=alu.combinational_depth(), dtype=dtype, fp32_attn_accum=fp32_attn_accum)
    assert torch.isfinite(ya).all()
    np.testing.assert_array_equal(decode_nodes_array(ya), np.asarray(exp_a, dtype=np.int8))

    # Multi-cycle 4-bit shift register
    sr = build_4bit_shift_register()
    sim = CircuitSimulator(sr)
    h_sr = encode_circuit(sr, [0], clk_pulse=0, dtype=dtype, as_torch=True)
    for bit in [1, 0, 1, 1, 0, 1]:
        sim.set_inputs([bit])
        sim.propagate()
        h_sr = set_clk_pulse(set_circuit_inputs(h_sr, sr, [bit]), 0)
        h_sr = run_torch(h_sr, weights, num_steps=1, dtype=dtype, fp32_attn_accum=fp32_attn_accum)
        assert decode_nodes(h_sr) == sim.state

        sim.clock_step()
        h_sr = run_torch(set_clk_pulse(h_sr, 1), weights, num_steps=1, dtype=dtype, fp32_attn_accum=fp32_attn_accum)
        h_sr = set_clk_pulse(h_sr, 0)
        assert decode_nodes(h_sr) == sim.state

    # 10 fuzzed DAG circuits
    for seed in range(10):
        c = fuzz_circuit(seed, num_inputs=4, num_gates=20, num_dffs=0, num_outputs=4)
        inputs = [rng.randint(0, 1) for _ in range(4)]
        h_c = encode_circuit(c, inputs, clk_pulse=0, dtype=np.float32)
        y_c = run_torch(h_c, weights, num_steps=c.combinational_depth(), dtype=dtype, fp32_attn_accum=fp32_attn_accum)
        assert torch.isfinite(y_c).all()
        assert decode_nodes(y_c) == evaluate_combinational_reference(c, inputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cuda_circuit_parity(dtype: torch.dtype) -> None:
    """Verify exact CUDA execution matches oracle across FP32/BF16/FP16."""
    weights = build_weights()
    alu = build_4bit_alu()
    rng = random.Random(777)

    h_list = []
    exp_list = []
    for op in range(4):
        for _ in range(16):
            inputs = [rng.randint(0, 1) for _ in range(8)] + _int_to_bits(op, 2)
            h_list.append(encode_circuit(alu, inputs, clk_pulse=0, dtype=np.float32))
            exp_list.append(evaluate_combinational_reference(alu, inputs))

    batch = np.stack(h_list, axis=0)
    y_cuda = run_torch(
        batch,
        weights,
        num_steps=alu.combinational_depth(),
        dtype=dtype,
        device="cuda",
        fp32_attn_accum=True,
    )
    assert y_cuda.is_cuda
    assert torch.isfinite(y_cuda).all()
    np.testing.assert_array_equal(decode_nodes_array(y_cuda), np.asarray(exp_list, dtype=np.int8))


def test_golden_trace_matches_runner_and_oracle() -> None:
    """Verify exported artifacts/golden_trace.json matches live run_numpy and CircuitSimulator."""
    trace_path = DEFAULT_ARTIFACTS_DIR / "golden_trace.json"
    assert trace_path.is_file()
    data = json.loads(trace_path.read_text(encoding="utf-8"))

    weights = build_weights()
    assert data["model_param_count"] == 8_352
    assert set(data["circuits"].keys()) == {
        "adder_4bit",
        "alu_4bit",
        "shift_register_4bit",
        "rule110_24",
        "fibonacci_8bit",
    }

    # Combinational golden traces
    for key, builder in (("adder_4bit", build_4bit_adder), ("alu_4bit", build_4bit_alu)):
        circuit = builder()
        for case in data["circuits"][key]["cases"]:
            h0 = encode_circuit(circuit, case["inputs"], clk_pulse=0, dtype=np.float32)
            _, trace = run_numpy(h0, weights, num_steps=case["num_steps"], return_trace=True)
            sim = CircuitSimulator(circuit)
            sim.reset(case["inputs"])
            oracle_steps = [list(sim.state)] + [sim.tick() for _ in range(case["num_steps"])]

            assert len(case["steps"]) == case["num_steps"] + 1
            for t, step in enumerate(case["steps"]):
                assert step["node_vals"] == decode_nodes(trace[t])
                assert step["node_vals"] == oracle_steps[t]
                assert step["max_abs_scratch"] < 1e-4

            assert case["decoded_outputs"] == case["expected_outputs"] == sim.get_outputs()

    # Sequential shift register golden trace
    sr = build_4bit_shift_register()
    sr_case = data["circuits"]["shift_register_4bit"]["cases"][0]
    sim = CircuitSimulator(sr)
    sim.reset()
    h = encode_circuit(sr, [0], clk_pulse=0, dtype=np.float32)

    for cycle in sr_case["cycles"]:
        bit = cycle["serial_in"]
        sim.set_inputs([bit])
        h = set_clk_pulse(set_circuit_inputs(h, sr, [bit]), 0)
        assert cycle["steps"][0]["node_vals"] == decode_nodes(h)

        oracle_settle = sim.tick()
        h = run_numpy(h, weights, num_steps=1)
        assert cycle["steps"][1]["node_vals"] == decode_nodes(h) == oracle_settle

        oracle_capture = sim.clock_step()
        h = run_numpy(set_clk_pulse(h, 1), weights, num_steps=1)
        assert cycle["steps"][2]["node_vals"] == decode_nodes(h) == oracle_capture
        assert cycle["decoded_outputs"] == cycle["expected_outputs"] == sim.get_outputs()
        h = set_clk_pulse(h, 0)
