"""Analytic weight compiler and artifact exporter for loopgate Phase 2.

Constructs exact <20K-parameter single-block looped transformer weights with
zero gradient training, zero autograd, zero curve fitting, and zero randomness.

Runnable as:
    python -m src.write_weights
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.circuit_encode import (
    ADDR_BITS,
    ATTN_SCALE,
    CHANNEL_MAP,
    CH_CLK_PULSE,
    CH_SCRATCH_A,
    CH_SCRATCH_B,
    CH_VAL,
    D_ATTN,
    D_FF,
    D_HEAD,
    D_IN,
    D_MODEL,
    D_OUT,
    FANIN_A_ID_SLICE,
    FANIN_B_ID_SLICE,
    GATE_TYPE_TO_CH,
    MAX_NODES,
    N_HEADS,
    SELF_ID_SLICE,
    decode_nodes,
    decode_outputs,
    encode_circuit,
    set_circuit_inputs,
    set_clk_pulse,
)
from src.runner import LoopedTransformerWeights, count_parameters, run_numpy
from src.sim_oracle import (
    Circuit,
    CircuitSimulator,
    GateType,
    build_4bit_adder,
    build_4bit_alu,
    build_4bit_shift_register,
    build_8bit_fibonacci,
    build_rule110,
)

PARAM_BUDGET = 20_000
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts"

TENSOR_NAMES: tuple[str, ...] = (
    "w_embed",
    "w_q",
    "w_k",
    "w_v",
    "w_o",
    "w1",
    "b1",
    "w2",
    "w_out",
)

FFN_NEURON_SPEC: tuple[dict[str, Any], ...] = (
    {"indices": [0, 1], "role": "wipe_scratch_a"},
    {"indices": [2, 3], "role": "wipe_scratch_b"},
    {"indices": [4, 5], "role": "clear_val"},
    {"indices": [6, 7], "role": "gate_INPUT", "sign": 1},
    {"indices": [8, 9], "role": "gate_CONST1", "sign": 1},
    {"indices": [10, 11], "role": "gate_NOT", "sign": 1},
    {"indices": [12, 13], "role": "gate_AND", "sign": 1},
    {"indices": [14, 15], "role": "gate_OR", "sign": 1},
    {"indices": [16, 17], "role": "gate_NAND", "sign": 1},
    {"indices": [18, 19], "role": "gate_NOR", "sign": 1},
    {"indices": [20, 21], "role": "gate_XOR_or", "sign": 1},
    {"indices": [22, 23], "role": "gate_XOR_and", "sign": -1},
    {"indices": [24, 25], "role": "gate_DFF_hold", "sign": 1},
    {"indices": [26, 27], "role": "gate_DFF_capture", "sign": 1},
    {"indices": [28, 31], "role": "pad"},
)


def _set_tau_pair(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    idx: int,
    coeffs: dict[int, float],
    bias: float,
    sign: float,
) -> None:
    """Program a pair of ReLU neurons implementing `sign * (ReLU(z) - ReLU(z - 1))` into `CH_VAL`."""
    for ch, weight in coeffs.items():
        w1[idx, ch] = np.float32(weight)
        w1[idx + 1, ch] = np.float32(weight)
    b1[idx] = np.float32(bias)
    b1[idx + 1] = np.float32(bias - 1.0)
    w2[CH_VAL, idx] = np.float32(sign)
    w2[CH_VAL, idx + 1] = np.float32(-sign)


def build_weights() -> LoopedTransformerWeights[np.ndarray]:
    """Analytically construct the exact FP32 weights for the circuit simulator transformer."""
    w_embed = np.eye(D_MODEL, D_IN, dtype=np.float32)
    w_out = np.eye(D_OUT, D_MODEL, dtype=np.float32)

    w_q = np.zeros((D_ATTN, D_MODEL), dtype=np.float32)
    w_k = np.zeros((D_ATTN, D_MODEL), dtype=np.float32)
    w_v = np.zeros((D_ATTN, D_MODEL), dtype=np.float32)
    w_o = np.zeros((D_MODEL, D_ATTN), dtype=np.float32)

    # Head 0 (indices 0..7): query fanin_a_id against self_id, copy val -> scratch_a.
    w_q[0:ADDR_BITS, FANIN_A_ID_SLICE] = np.eye(ADDR_BITS, dtype=np.float32)
    w_k[0:ADDR_BITS, SELF_ID_SLICE] = np.eye(ADDR_BITS, dtype=np.float32)
    w_v[0, CH_VAL] = np.float32(1.0)
    w_o[CH_SCRATCH_A, 0] = np.float32(1.0)

    # Head 1 (indices 8..15): query fanin_b_id against self_id, copy val -> scratch_b.
    h2 = D_HEAD
    w_q[h2 : h2 + ADDR_BITS, FANIN_B_ID_SLICE] = np.eye(ADDR_BITS, dtype=np.float32)
    w_k[h2 : h2 + ADDR_BITS, SELF_ID_SLICE] = np.eye(ADDR_BITS, dtype=np.float32)
    w_v[h2, CH_VAL] = np.float32(1.0)
    w_o[CH_SCRATCH_B, h2] = np.float32(1.0)

    w1 = np.zeros((D_FF, D_MODEL), dtype=np.float32)
    b1 = np.zeros((D_FF,), dtype=np.float32)
    w2 = np.zeros((D_MODEL, D_FF), dtype=np.float32)

    # Wipe scratch_a (neurons 0, 1): -ReLU(s) + ReLU(-s) = -s.
    w1[0, CH_SCRATCH_A] = np.float32(1.0)
    w1[1, CH_SCRATCH_A] = np.float32(-1.0)
    w2[CH_SCRATCH_A, 0] = np.float32(-1.0)
    w2[CH_SCRATCH_A, 1] = np.float32(1.0)

    # Wipe scratch_b (neurons 2, 3).
    w1[2, CH_SCRATCH_B] = np.float32(1.0)
    w1[3, CH_SCRATCH_B] = np.float32(-1.0)
    w2[CH_SCRATCH_B, 2] = np.float32(-1.0)
    w2[CH_SCRATCH_B, 3] = np.float32(1.0)

    # Clear old val (neurons 4, 5) so active gate pairs write freshly snapped output.
    # CONST0 therefore requires no gate neurons.
    w1[4, CH_VAL] = np.float32(1.0)
    w1[5, CH_VAL] = np.float32(-1.0)
    w2[CH_VAL, 4] = np.float32(-1.0)
    w2[CH_VAL, 5] = np.float32(1.0)

    # Gate truth tables via tau(z) = ReLU(z) - ReLU(z - 1) with >= +/-1.5 margin on z.
    _set_tau_pair(
        w1, b1, w2, 6,
        {CH_VAL: 4.0, GATE_TYPE_TO_CH[GateType.INPUT]: 8.0},
        bias=-9.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 8,
        {GATE_TYPE_TO_CH[GateType.CONST1]: 4.0},
        bias=-1.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 10,
        {CH_SCRATCH_A: -4.0, GATE_TYPE_TO_CH[GateType.NOT]: 8.0},
        bias=-5.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 12,
        {CH_SCRATCH_A: 4.0, CH_SCRATCH_B: 4.0, GATE_TYPE_TO_CH[GateType.AND]: 8.0},
        bias=-13.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 14,
        {CH_SCRATCH_A: 4.0, CH_SCRATCH_B: 4.0, GATE_TYPE_TO_CH[GateType.OR]: 12.0},
        bias=-13.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 16,
        {CH_SCRATCH_A: -4.0, CH_SCRATCH_B: -4.0, GATE_TYPE_TO_CH[GateType.NAND]: 12.0},
        bias=-5.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 18,
        {CH_SCRATCH_A: -4.0, CH_SCRATCH_B: -4.0, GATE_TYPE_TO_CH[GateType.NOR]: 8.0},
        bias=-5.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 20,
        {CH_SCRATCH_A: 4.0, CH_SCRATCH_B: 4.0, GATE_TYPE_TO_CH[GateType.XOR]: 12.0},
        bias=-13.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 22,
        {CH_SCRATCH_A: 4.0, CH_SCRATCH_B: 4.0, GATE_TYPE_TO_CH[GateType.XOR]: 8.0},
        bias=-13.5, sign=-1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 24,
        {CH_VAL: 4.0, CH_CLK_PULSE: -4.0, GATE_TYPE_TO_CH[GateType.DFF]: 8.0},
        bias=-9.5, sign=1.0,
    )
    _set_tau_pair(
        w1, b1, w2, 26,
        {CH_SCRATCH_A: 4.0, CH_CLK_PULSE: 4.0, GATE_TYPE_TO_CH[GateType.DFF]: 8.0},
        bias=-13.5, sign=1.0,
    )

    weights = LoopedTransformerWeights(
        n_heads=N_HEADS,
        w_embed=w_embed,
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        w_o=w_o,
        w1=w1,
        b1=b1,
        w2=w2,
        w_out=w_out,
        attn_scale=ATTN_SCALE,
    )
    total = count_parameters(weights)
    if total >= PARAM_BUDGET:
        raise ValueError(f"Parameter count {total} exceeds budget < {PARAM_BUDGET}")
    return weights


def _weights_to_named_arrays(weights: LoopedTransformerWeights[np.ndarray]) -> dict[str, np.ndarray]:
    tensors = weights.iter_tensors()
    if len(tensors) != len(TENSOR_NAMES):
        raise ValueError(f"Expected {len(TENSOR_NAMES)} tensors, got {len(tensors)}")
    return {name: np.ascontiguousarray(arr, dtype="<f4") for name, arr in zip(TENSOR_NAMES, tensors)}


def load_weights_npz(path: Path | str) -> LoopedTransformerWeights[np.ndarray]:
    """Load exported weights from `weights.npz`."""
    npz_path = Path(path)
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name], dtype=np.float32) for name in TENSOR_NAMES}
        attn_scale = float(np.asarray(data["attn_scale"]).item()) if "attn_scale" in data else ATTN_SCALE
        n_heads = int(np.asarray(data["n_heads"]).item()) if "n_heads" in data else N_HEADS
    return LoopedTransformerWeights(
        n_heads=n_heads,
        w_embed=arrays["w_embed"],
        w_q=arrays["w_q"],
        w_k=arrays["w_k"],
        w_v=arrays["w_v"],
        w_o=arrays["w_o"],
        w1=arrays["w1"],
        b1=arrays["b1"],
        w2=arrays["w2"],
        w_out=arrays["w_out"],
        attn_scale=attn_scale,
    )


def load_weights_bin(
    bin_path: Path | str,
    meta_path: Path | str,
) -> LoopedTransformerWeights[np.ndarray]:
    """Load exported raw little-endian FP32 weights using `model_meta.json`."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    raw = np.fromfile(Path(bin_path), dtype="<f4")
    if raw.size != meta["param_count"]:
        raise ValueError(f"weights.bin float count {raw.size} != meta param_count {meta['param_count']}")

    arrays: dict[str, np.ndarray] = {}
    for entry in meta["tensors"]:
        name = entry["name"]
        offset = int(entry["float_offset"])
        numel = int(entry["numel"])
        shape = tuple(int(d) for d in entry["shape"])
        arrays[name] = raw[offset : offset + numel].reshape(shape).astype(np.float32, copy=True)

    return LoopedTransformerWeights(
        n_heads=int(meta["dims"]["n_heads"]),
        w_embed=arrays["w_embed"],
        w_q=arrays["w_q"],
        w_k=arrays["w_k"],
        w_v=arrays["w_v"],
        w_o=arrays["w_o"],
        w1=arrays["w1"],
        b1=arrays["b1"],
        w2=arrays["w2"],
        w_out=arrays["w_out"],
        attn_scale=float(meta["attn_scale"]),
    )


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width)]


def _serialize_circuit_meta(circuit: Circuit) -> dict[str, Any]:
    return {
        "name": circuit.name,
        "num_nodes": circuit.num_nodes,
        "input_ids": list(circuit.input_ids),
        "output_ids": list(circuit.output_ids),
        "dff_ids": list(circuit.dff_ids),
        "combinational_depth": circuit.combinational_depth(),
        "nodes": [
            {
                "id": n.id,
                "name": n.name,
                "gate_type": n.gate_type.value,
                "fanin_a": n.fanin_a,
                "fanin_b": n.fanin_b,
            }
            for n in circuit.nodes
        ],
    }


def _trace_combinational_case(
    weights: LoopedTransformerWeights[np.ndarray],
    circuit: Circuit,
    label: str,
    inputs: list[int],
    meta_inputs: dict[str, Any],
) -> dict[str, Any]:
    depth = circuit.combinational_depth()
    sim = CircuitSimulator(circuit)
    sim.reset(inputs)
    oracle_steps: list[list[int]] = [list(sim.state)]
    for _ in range(depth):
        oracle_steps.append(sim.tick())

    h0 = encode_circuit(circuit, inputs, clk_pulse=0, dtype=np.float32)
    y_np, trace_np = run_numpy(h0, weights, num_steps=depth, return_trace=True)

    decoded_steps = [decode_nodes(trace_np[t]) for t in range(depth + 1)]
    if decoded_steps != oracle_steps:
        raise RuntimeError(f"Golden trace mismatch vs oracle on {circuit.name} ({label})")

    expected_outputs = sim.get_outputs()
    decoded_outputs = decode_outputs(y_np, circuit)
    if decoded_outputs != expected_outputs:
        raise RuntimeError(f"Output mismatch on {circuit.name} ({label})")

    return {
        "label": label,
        "meta": meta_inputs,
        "inputs": list(inputs),
        "num_steps": depth,
        "steps": [
            {
                "t": t,
                "clk_pulse": 0,
                "node_vals": decoded_steps[t],
                "outputs": [decoded_steps[t][oid] for oid in circuit.output_ids],
                "max_abs_scratch": float(
                    max(
                        np.max(np.abs(trace_np[t, :, CH_SCRATCH_A])),
                        np.max(np.abs(trace_np[t, :, CH_SCRATCH_B])),
                    )
                ),
            }
            for t in range(depth + 1)
        ],
        "expected_outputs": expected_outputs,
        "decoded_outputs": decoded_outputs,
    }


def _trace_shift_register(
    weights: LoopedTransformerWeights[np.ndarray],
    circuit: Circuit,
    bit_stream: list[int],
) -> dict[str, Any]:
    sim = CircuitSimulator(circuit)
    sim.reset()
    h = encode_circuit(circuit, [0], clk_pulse=0, dtype=np.float32)

    cycles: list[dict[str, Any]] = []
    for cycle_idx, bit in enumerate(bit_stream):
        sim.set_inputs([bit])
        h = set_circuit_inputs(h, circuit, [bit])
        h = set_clk_pulse(h, 0)

        # Combinational settling step (clk_pulse=0): DFF outputs must hold.
        oracle_settle = sim.tick()
        h, settle_trace = run_numpy(h, weights, num_steps=1, return_trace=True)
        model_settle = decode_nodes(h)
        if model_settle != oracle_settle:
            raise RuntimeError(f"Shift register settle mismatch at cycle {cycle_idx}")

        # Single clock capture tick (clk_pulse=1): DFFs latch fanin_a simultaneously.
        oracle_capture = sim.clock_step()
        h_clk = set_clk_pulse(h, 1)
        h_clk, capture_trace = run_numpy(h_clk, weights, num_steps=1, return_trace=True)
        model_capture = decode_nodes(h_clk)
        if model_capture != oracle_capture:
            raise RuntimeError(f"Shift register capture mismatch at cycle {cycle_idx}")

        h = set_clk_pulse(h_clk, 0)
        expected_outputs = sim.get_outputs()
        decoded_outputs = decode_outputs(h, circuit)
        if decoded_outputs != expected_outputs:
            raise RuntimeError(f"Shift register output mismatch at cycle {cycle_idx}")

        cycles.append(
            {
                "cycle": cycle_idx,
                "serial_in": bit,
                "steps": [
                    {
                        "phase": "settle_start",
                        "clk_pulse": 0,
                        "node_vals": decode_nodes(settle_trace[0]),
                        "outputs": decode_outputs(settle_trace[0], circuit),
                    },
                    {
                        "phase": "settle_end",
                        "clk_pulse": 0,
                        "node_vals": model_settle,
                        "outputs": decode_outputs(settle_trace[1], circuit),
                    },
                    {
                        "phase": "capture",
                        "clk_pulse": 1,
                        "node_vals": model_capture,
                        "outputs": decoded_outputs,
                    },
                ],
                "expected_outputs": expected_outputs,
                "decoded_outputs": decoded_outputs,
            }
        )

    return {
        "label": "serial_stream",
        "bit_stream": list(bit_stream),
        "cycles": cycles,
    }


def _trace_rule110(
    weights: LoopedTransformerWeights[np.ndarray],
    circuit: Circuit,
    *,
    initial_dff_state: dict[int, int],
    generations: int = 28,
) -> dict[str, Any]:
    settle_steps = circuit.combinational_depth()
    sim = CircuitSimulator(circuit)
    sim.reset(dff_state=initial_dff_state)
    h = encode_circuit(circuit, [], clk_pulse=0, dff_state=initial_dff_state, dtype=np.float32)

    rows: list[dict[str, Any]] = [{"gen": 0, "outputs": sim.get_outputs()}]
    for gen in range(1, generations + 1):
        for _ in range(settle_steps):
            oracle_state = sim.tick()
        h = run_numpy(set_clk_pulse(h, 0), weights, num_steps=settle_steps)
        if decode_nodes(h) != oracle_state:
            raise RuntimeError(f"Rule 110 settle mismatch at gen {gen}")

        oracle_cap = sim.clock_step()
        h = run_numpy(set_clk_pulse(h, 1), weights, num_steps=1)
        if decode_nodes(h) != oracle_cap:
            raise RuntimeError(f"Rule 110 capture mismatch at gen {gen}")

        h = set_clk_pulse(h, 0)
        outs = decode_outputs(h, circuit)
        if outs != sim.get_outputs():
            raise RuntimeError(f"Rule 110 output mismatch at gen {gen}")
        rows.append({"gen": gen, "outputs": outs})

    return {
        "label": "classic_seed_right",
        "initial_dff_state": {str(k): int(v) for k, v in initial_dff_state.items()},
        "settle_steps": settle_steps,
        "generations": generations,
        "rows": rows,
    }


def _bits_to_int(bits: list[int]) -> int:
    val = 0
    for i, bit in enumerate(bits):
        val |= (int(bit) & 1) << i
    return val


def _trace_fibonacci(
    weights: LoopedTransformerWeights[np.ndarray],
    circuit: Circuit,
    *,
    initial_dff_state: dict[int, int],
    cycles: int = 13,
) -> dict[str, Any]:
    settle_steps = circuit.combinational_depth()
    sim = CircuitSimulator(circuit)
    sim.reset(dff_state=initial_dff_state)
    h = encode_circuit(circuit, [], clk_pulse=0, dff_state=initial_dff_state, dtype=np.float32)

    init_out = sim.get_outputs()
    rows: list[dict[str, Any]] = [
        {
            "cycle": 0,
            "a_val": _bits_to_int(init_out[:8]),
            "b_val": _bits_to_int(init_out[8:]),
            "outputs": init_out,
        }
    ]
    for cyc in range(1, cycles + 1):
        for _ in range(settle_steps):
            oracle_state = sim.tick()
        h = run_numpy(set_clk_pulse(h, 0), weights, num_steps=settle_steps)
        if decode_nodes(h) != oracle_state:
            raise RuntimeError(f"Fibonacci settle mismatch at cycle {cyc}")

        oracle_cap = sim.clock_step()
        h = run_numpy(set_clk_pulse(h, 1), weights, num_steps=1)
        if decode_nodes(h) != oracle_cap:
            raise RuntimeError(f"Fibonacci capture mismatch at cycle {cyc}")

        h = set_clk_pulse(h, 0)
        outs = decode_outputs(h, circuit)
        if outs != sim.get_outputs():
            raise RuntimeError(f"Fibonacci output mismatch at cycle {cyc}")
        rows.append(
            {
                "cycle": cyc,
                "a_val": _bits_to_int(outs[:8]),
                "b_val": _bits_to_int(outs[8:]),
                "outputs": outs,
            }
        )

    expected_a = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
    got_a = [r["a_val"] for r in rows]
    if got_a != expected_a:
        raise RuntimeError(f"Fibonacci sequence mismatch: got {got_a}, expected {expected_a}")

    return {
        "label": "fib_0_to_233",
        "initial_dff_state": {str(k): int(v) for k, v in initial_dff_state.items()},
        "settle_steps": settle_steps,
        "cycles": cycles,
        "rows": rows,
    }


def build_golden_traces(weights: LoopedTransformerWeights[np.ndarray]) -> dict[str, Any]:
    """Generate verified per-loop golden traces for canonical circuits."""
    adder = build_4bit_adder()
    alu = build_4bit_alu()
    shift_reg = build_4bit_shift_register()
    rule110 = build_rule110(24, periodic=True)
    fibonacci = build_8bit_fibonacci()

    adder_cases = [
        _trace_combinational_case(
            weights,
            adder,
            label="ripple_15_plus_1",
            inputs=_int_to_bits(15, 4) + _int_to_bits(1, 4) + [0],
            meta_inputs={"a": 15, "b": 1, "cin": 0},
        ),
        _trace_combinational_case(
            weights,
            adder,
            label="mixed_11_plus_7_cin1",
            inputs=_int_to_bits(11, 4) + _int_to_bits(7, 4) + [1],
            meta_inputs={"a": 11, "b": 7, "cin": 1},
        ),
    ]

    op_names = ("ADD", "AND", "OR", "XOR")
    alu_cases = [
        _trace_combinational_case(
            weights,
            alu,
            label=f"op_{op_names[op].lower()}_11_6",
            inputs=_int_to_bits(11, 4) + _int_to_bits(6, 4) + _int_to_bits(op, 2),
            meta_inputs={"a": 11, "b": 6, "op": op, "op_name": op_names[op]},
        )
        for op in range(4)
    ]

    sr_trace = _trace_shift_register(weights, shift_reg, [1, 0, 1, 1, 0, 1])
    rule110_trace = _trace_rule110(weights, rule110, initial_dff_state={23: 1}, generations=28)
    fib_trace = _trace_fibonacci(weights, fibonacci, initial_dff_state={8: 1}, cycles=13)

    return {
        "format_version": 1,
        "model_param_count": count_parameters(weights),
        "attn_scale": float(weights.attn_scale if weights.attn_scale is not None else ATTN_SCALE),
        "circuits": {
            "adder_4bit": {
                "circuit": _serialize_circuit_meta(adder),
                "cases": adder_cases,
            },
            "alu_4bit": {
                "circuit": _serialize_circuit_meta(alu),
                "cases": alu_cases,
            },
            "shift_register_4bit": {
                "circuit": _serialize_circuit_meta(shift_reg),
                "cases": [sr_trace],
            },
            "rule110_24": {
                "circuit": _serialize_circuit_meta(rule110),
                "cases": [rule110_trace],
            },
            "fibonacci_8bit": {
                "circuit": _serialize_circuit_meta(fibonacci),
                "cases": [fib_trace],
            },
        },
    }


def export_artifacts(artifacts_dir: Path | str | None = None) -> dict[str, Path]:
    """Export `weights.npz`, `weights.bin`, `model_meta.json`, and `golden_trace.json`."""
    out_dir = Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = build_weights()
    named_arrays = _weights_to_named_arrays(weights)
    param_count = count_parameters(weights)

    # 1. weights.npz
    npz_path = out_dir / "weights.npz"
    np.savez(
        npz_path,
        **named_arrays,
        n_heads=np.asarray(N_HEADS, dtype=np.int32),
        attn_scale=np.asarray(ATTN_SCALE, dtype=np.float32),
    )

    # 2. weights.bin (raw flat little-endian FP32 for WebGPU)
    bin_path = out_dir / "weights.bin"
    flat_chunks: list[np.ndarray] = []
    tensor_entries: list[dict[str, Any]] = []
    float_offset = 0
    for name in TENSOR_NAMES:
        arr = named_arrays[name]
        flat = arr.reshape(-1)
        numel = int(flat.size)
        tensor_entries.append(
            {
                "name": name,
                "shape": [int(d) for d in arr.shape],
                "dtype": "float32",
                "numel": numel,
                "float_offset": float_offset,
                "byte_offset": float_offset * 4,
                "byte_length": numel * 4,
            }
        )
        flat_chunks.append(flat)
        float_offset += numel

    flat_all = np.concatenate(flat_chunks).astype("<f4", copy=False)
    if flat_all.size != param_count:
        raise RuntimeError(f"Flat buffer size {flat_all.size} != param_count {param_count}")
    flat_all.tofile(bin_path)

    # 3. model_meta.json
    meta_path = out_dir / "model_meta.json"
    meta = {
        "format_version": 1,
        "dtype": "float32",
        "endianness": "little",
        "dims": {
            "d_in": D_IN,
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "d_head": D_HEAD,
            "d_attn": D_ATTN,
            "d_ff": D_FF,
            "d_out": D_OUT,
            "addr_bits": ADDR_BITS,
            "max_nodes": MAX_NODES,
        },
        "attn_scale": ATTN_SCALE,
        "param_count": param_count,
        "param_budget": PARAM_BUDGET,
        "byte_size": param_count * 4,
        "is_identity_embed": True,
        "is_identity_out": True,
        "channel_map": CHANNEL_MAP,
        "tensor_order": list(TENSOR_NAMES),
        "tensors": tensor_entries,
        "ffn_neurons": list(FFN_NEURON_SPEC),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # 4. golden_trace.json
    trace_path = out_dir / "golden_trace.json"
    golden = build_golden_traces(weights)
    trace_path.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")

    return {
        "weights_npz": npz_path,
        "weights_bin": bin_path,
        "model_meta": meta_path,
        "golden_trace": trace_path,
    }


def main() -> None:
    paths = export_artifacts()
    weights = build_weights()
    param_count = count_parameters(weights)
    print(f"Exported analytic weights: {param_count} params ({param_count * 4} bytes FP32)")
    for key, path in paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
