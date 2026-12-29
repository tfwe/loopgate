"""Isolated invariant tests for loopgate Phase 2 analytic weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.circuit_encode import (
    CH_CLK_PULSE,
    CH_SCRATCH_A,
    CH_SCRATCH_B,
    CH_VAL,
    D_ATTN,
    D_HEAD,
    FANIN_A_ID_SLICE,
    FANIN_B_ID_SLICE,
    GATE_TYPE_SLICE,
    GATE_TYPE_TO_CH,
    MAX_NODES,
    PAD_SLICE,
    SELF_ID_SLICE,
    encode_circuit,
)
from src.runner import count_parameters, run_numpy, run_torch
from src.sim_oracle import (
    CircuitBuilder,
    GateType,
    build_4bit_adder,
    build_4bit_alu,
    build_4bit_shift_register,
    build_8bit_adder,
)
from src.write_weights import (
    DEFAULT_ARTIFACTS_DIR,
    PARAM_BUDGET,
    build_weights,
    load_weights_bin,
    load_weights_npz,
)


def _make_128_node_circuit():
    """Construct a valid 128-node circuit exercising all 7-bit addresses 0..127."""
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


def test_parameter_budget_and_artifact_layout() -> None:
    """Verify count_parameters < 20,000 (exact 8,352) and bit-identical artifact round-trip."""
    weights = build_weights()
    total_np = count_parameters(weights)
    total_pt = count_parameters(weights.to_torch(torch.float32))
    assert total_np == 8_352
    assert total_pt == 8_352
    assert total_np < PARAM_BUDGET

    npz_path = DEFAULT_ARTIFACTS_DIR / "weights.npz"
    bin_path = DEFAULT_ARTIFACTS_DIR / "weights.bin"
    meta_path = DEFAULT_ARTIFACTS_DIR / "model_meta.json"
    assert npz_path.is_file()
    assert bin_path.is_file()
    assert meta_path.is_file()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["param_count"] == total_np
    assert meta["byte_size"] == total_np * 4
    assert bin_path.stat().st_size == total_np * 4

    w_npz = load_weights_npz(npz_path)
    w_bin = load_weights_bin(bin_path, meta_path)
    assert count_parameters(w_npz) == total_np
    assert count_parameters(w_bin) == total_np
    assert w_npz.attn_scale == pytest.approx(weights.attn_scale)
    assert w_bin.attn_scale == pytest.approx(weights.attn_scale)

    for a, b, c in zip(weights.iter_tensors(), w_npz.iter_tensors(), w_bin.iter_tensors()):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)


@pytest.mark.parametrize(
    ("dtype", "fp32_attn_accum"),
    [
        (torch.float64, False),
        (torch.float32, False),
        (torch.bfloat16, False),
        (torch.bfloat16, True),
        (torch.float16, False),
        (torch.float16, True),
    ],
)
def test_head_attention_exact_target_and_bounded_logits(
    dtype: torch.dtype,
    fp32_attn_accum: bool,
) -> None:
    """Head 1 & Head 2 must select exact fanins with prob > 0.9999 and max |logit| < 100."""
    weights = build_weights()
    circuits = [
        (build_4bit_adder(), [1, 0, 1, 1, 0, 1, 1, 0, 1]),
        (build_4bit_alu(), [1, 1, 0, 1, 0, 1, 1, 0, 0, 1]),
        (build_4bit_shift_register(), [1]),
        (_make_128_node_circuit(), [1, 0, 1, 1, 0, 0, 1, 0]),
    ]

    for circuit, inputs in circuits:
        h_np = encode_circuit(circuit, inputs, clk_pulse=0, dtype=np.float32)
        # Assign distinct node values so scratch_a/b readout is thoroughly verified.
        rng = np.random.default_rng(circuit.num_nodes)
        h_np[:, CH_VAL] = rng.integers(0, 2, size=circuit.num_nodes).astype(np.float32)

        w_t = weights.to_torch(dtype=dtype)
        h = torch.as_tensor(h_np, dtype=dtype)

        q = torch.nn.functional.linear(h, w_t.w_q, w_t.b_q).reshape(circuit.num_nodes, 2, D_HEAD).transpose(0, 1)
        k = torch.nn.functional.linear(h, w_t.w_k, w_t.b_k).reshape(circuit.num_nodes, 2, D_HEAD).transpose(0, 1)
        v = torch.nn.functional.linear(h, w_t.w_v, w_t.b_v).reshape(circuit.num_nodes, 2, D_HEAD).transpose(0, 1)

        scale = float(w_t.attn_scale)
        if fp32_attn_accum and dtype in (torch.float16, torch.bfloat16):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v.float()).to(dtype)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v)

        assert torch.isfinite(scores).all()
        assert torch.isfinite(probs).all()
        max_abs_logit = float(scores.abs().float().max().item())
        assert max_abs_logit < 100.0
        assert max_abs_logit == pytest.approx(70.0, abs=1e-3)

        ctx_flat = ctx.transpose(0, 1).reshape(circuit.num_nodes, D_ATTN)
        delta_h = torch.nn.functional.linear(ctx_flat, w_t.w_o, w_t.b_o).float().numpy()

        probs_f32 = probs.float().numpy()
        for node in circuit.nodes:
            target_a = node.fanin_a if node.fanin_a is not None else node.id
            target_b = node.fanin_b if node.fanin_b is not None else node.id

            assert probs_f32[0, node.id, target_a] > 0.9999
            assert probs_f32[1, node.id, target_b] > 0.9999

            assert abs(delta_h[node.id, CH_SCRATCH_A] - h_np[target_a, CH_VAL]) < 1e-5
            assert abs(delta_h[node.id, CH_SCRATCH_B] - h_np[target_b, CH_VAL]) < 1e-5


@pytest.mark.parametrize(
    ("dtype", "fp32_attn_accum"),
    [
        (torch.float32, False),
        (torch.bfloat16, True),
        (torch.float16, True),
    ],
)
def test_all_10_gate_types_truth_tables(dtype: torch.dtype, fp32_attn_accum: bool) -> None:
    """Verify 1-step truth tables for all 10 GateType variants and invariant channel preservation."""
    weights = build_weights()

    b = CircuitBuilder()
    in0 = b.add_input("a")
    in1 = b.add_input("b")
    c0 = b.add_const0("c0")
    c1 = b.add_const1("c1")
    g_not = b.add_not(in0, "not")
    g_and = b.add_and(in0, in1, "and")
    g_or = b.add_or(in0, in1, "or")
    g_nand = b.add_nand(in0, in1, "nand")
    g_nor = b.add_nor(in0, in1, "nor")
    g_xor = b.add_xor(in0, in1, "xor")
    dff = b.add_dff(in0, "dff")
    circuit = b.build([in0, in1, c0, c1, g_not, g_and, g_or, g_nand, g_nor, g_xor, dff], name="all_gates")

    for va in (0, 1):
        for vb in (0, 1):
            for prev_q in (0, 1):
                for clk in (0, 1):
                    h0 = encode_circuit(
                        circuit,
                        [va, vb],
                        clk_pulse=clk,
                        dff_state={dff: prev_q},
                        dtype=np.float32,
                    )
                    y_np = run_numpy(h0, weights, num_steps=1)
                    y_pt = run_torch(
                        h0,
                        weights,
                        num_steps=1,
                        dtype=dtype,
                        fp32_attn_accum=fp32_attn_accum,
                    )
                    y_pt_np = y_pt.float().cpu().numpy()

                    expected = {
                        in0: va,
                        in1: vb,
                        c0: 0,
                        c1: 1,
                        g_not: 1 - va,
                        g_and: va & vb,
                        g_or: va | vb,
                        g_nand: 1 - (va & vb),
                        g_nor: 1 - (va | vb),
                        g_xor: va ^ vb,
                        dff: va if clk == 1 else prev_q,
                    }

                    for nid, exp_val in expected.items():
                        assert abs(y_np[nid, CH_VAL] - exp_val) < 1e-6
                        assert abs(y_pt_np[nid, CH_VAL] - exp_val) < 1e-5

                    # Invariant channels must have zero drift.
                    for sl in (SELF_ID_SLICE, FANIN_A_ID_SLICE, FANIN_B_ID_SLICE, GATE_TYPE_SLICE, PAD_SLICE):
                        np.testing.assert_array_equal(y_np[:, sl], h0[:, sl])
                        np.testing.assert_array_equal(y_pt_np[:, sl], h0[:, sl])
                    np.testing.assert_array_equal(y_np[:, CH_CLK_PULSE], h0[:, CH_CLK_PULSE])
                    np.testing.assert_array_equal(y_pt_np[:, CH_CLK_PULSE], h0[:, CH_CLK_PULSE])


def test_scratch_channels_wiped_every_step() -> None:
    """scratch_a and scratch_b must be wiped to < 1e-4 after every loop step, even if perturbed."""
    weights = build_weights()
    circuits = [
        (build_4bit_adder(), [1, 1, 1, 1, 1, 0, 0, 0, 0]),
        (build_8bit_adder(), [1] * 8 + [0] * 8 + [1]),
        (build_4bit_alu(), [1, 0, 1, 0, 0, 1, 1, 0, 0, 0]),
        (build_4bit_shift_register(), [1]),
    ]

    for circuit, inputs in circuits:
        h0 = encode_circuit(circuit, inputs, clk_pulse=0, dtype=np.float32)
        # Inject non-zero positive and negative scratch perturbations before loop 1.
        h0[:, CH_SCRATCH_A] = np.linspace(-0.85, 0.73, circuit.num_nodes, dtype=np.float32)
        h0[:, CH_SCRATCH_B] = np.linspace(0.91, -0.42, circuit.num_nodes, dtype=np.float32)

        steps = max(circuit.combinational_depth(), 4)
        _, trace_np = run_numpy(h0, weights, num_steps=steps, return_trace=True)
        _, trace_pt = run_torch(h0, weights, num_steps=steps, dtype=torch.float32, return_trace=True)

        for t in range(1, steps + 1):
            assert float(np.max(np.abs(trace_np[t, :, CH_SCRATCH_A]))) < 1e-4
            assert float(np.max(np.abs(trace_np[t, :, CH_SCRATCH_B]))) < 1e-4
            assert float(trace_pt[t, :, CH_SCRATCH_A].abs().max().item()) < 1e-4
            assert float(trace_pt[t, :, CH_SCRATCH_B].abs().max().item()) < 1e-4


def test_snapping_margin_and_noise_rejection() -> None:
    """Active FFN tau(z) pre-activations have >= +/-1.5 margin and reject input perturbations."""
    weights = build_weights()
    w1, b1, w2 = weights.w1, weights.b1, weights.w2

    def _make_state(gt: GateType, *, val: float = 0.0, sa: float = 0.0, sb: float = 0.0, clk: float = 0.0):
        x = np.zeros(weights.w_embed.shape[0], dtype=np.float64)
        x[GATE_TYPE_TO_CH[gt]] = 1.0
        x[CH_VAL] = val
        x[CH_SCRATCH_A] = sa
        x[CH_SCRATCH_B] = sb
        x[CH_CLK_PULSE] = clk
        return x

    def _ffn_out(x: np.ndarray) -> float:
        hidden = np.maximum(w1.astype(np.float64) @ x + b1.astype(np.float64), 0.0)
        return float((x + w2.astype(np.float64) @ hidden)[CH_VAL])

    # Pair indices for each gate type.
    pair_map: dict[GateType, list[int]] = {
        GateType.INPUT: [6],
        GateType.CONST0: [],
        GateType.CONST1: [8],
        GateType.NOT: [10],
        GateType.AND: [12],
        GateType.OR: [14],
        GateType.NAND: [16],
        GateType.NOR: [18],
        GateType.XOR: [20, 22],
        GateType.DFF: [24, 26],
    }

    cases: list[tuple[GateType, dict[str, float], int, float]] = []
    for v in (0, 1):
        cases.append((GateType.INPUT, {"val": float(v)}, v, 0.30))
    cases.append((GateType.CONST0, {}, 0, 0.0))
    cases.append((GateType.CONST1, {}, 1, 0.0))
    for a in (0, 1):
        cases.append((GateType.NOT, {"sa": float(a)}, 1 - a, 0.30))
    for a in (0, 1):
        for b in (0, 1):
            cases.append((GateType.AND, {"sa": float(a), "sb": float(b)}, a & b, 0.15))
            cases.append((GateType.OR, {"sa": float(a), "sb": float(b)}, a | b, 0.15))
            cases.append((GateType.NAND, {"sa": float(a), "sb": float(b)}, 1 - (a & b), 0.15))
            cases.append((GateType.NOR, {"sa": float(a), "sb": float(b)}, 1 - (a | b), 0.15))
            cases.append((GateType.XOR, {"sa": float(a), "sb": float(b)}, a ^ b, 0.15))
    for v in (0, 1):
        for d in (0, 1):
            for clk in (0, 1):
                exp = d if clk == 1 else v
                cases.append((GateType.DFF, {"val": float(v), "sa": float(d), "clk": float(clk)}, exp, 0.30))

    for gt, kw, exp, noise in cases:
        x = _make_state(gt, **kw)
        assert abs(_ffn_out(x) - exp) < 1e-6

        # Every active tau(z) pair must sit strictly outside [-0.5, 1.5] (actually <= -1.5 or >= 2.5).
        pre = w1.astype(np.float64) @ x + b1.astype(np.float64)
        for pair_idx in pair_map[gt]:
            z = pre[pair_idx]
            assert (z <= -1.5 + 1e-9) or (z >= 2.5 - 1e-9), f"{gt} pair {pair_idx} weak margin z={z}"

        # Perturb all signal inputs and verify exact snapping back to {0.0, 1.0}.
        if noise > 0.0:
            for d_sign in (-1.0, 1.0):
                xp = x.copy()
                if gt == GateType.INPUT:
                    xp[CH_VAL] += d_sign * noise
                elif gt == GateType.NOT:
                    xp[CH_SCRATCH_A] += d_sign * noise
                elif gt == GateType.DFF:
                    xp[CH_VAL] += d_sign * (noise / 2.0)
                    xp[CH_SCRATCH_A] += d_sign * (noise / 2.0)
                else:
                    xp[CH_SCRATCH_A] += d_sign * noise
                    xp[CH_SCRATCH_B] += d_sign * noise
                assert abs(_ffn_out(xp) - exp) < 1e-6, f"Snapping failed for {gt} kw={kw} d={d_sign}"
