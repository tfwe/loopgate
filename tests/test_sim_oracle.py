"""Unit and fuzzer tests for the ground-truth digital logic simulator."""

from __future__ import annotations

import random

import pytest

from src.sim_oracle import (
    Circuit,
    CircuitBuilder,
    CircuitSimulator,
    GateNode,
    GateType,
    build_4bit_adder,
    build_4bit_alu,
    build_4bit_shift_register,
    build_8bit_adder,
    build_8bit_fibonacci,
    build_rule110,
    evaluate_combinational_reference,
    fuzz_circuit,
)


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width)]


def _bits_to_int(bits: list[int]) -> int:
    out = 0
    for i, bit in enumerate(bits):
        out |= (bit & 1) << i
    return out


def test_all_primitive_gates_truth_tables() -> None:
    """Verify exact truth tables for CONST0, CONST1, NOT, AND, OR, NAND, NOR, XOR."""
    b = CircuitBuilder()
    a = b.add_input("a")
    b_in = b.add_input("b")
    c0 = b.add_const0()
    c1 = b.add_const1()
    g_not = b.add_not(a)
    g_and = b.add_and(a, b_in)
    g_or = b.add_or(a, b_in)
    g_nand = b.add_nand(a, b_in)
    g_nor = b.add_nor(a, b_in)
    g_xor = b.add_xor(a, b_in)
    circuit = b.build([c0, c1, g_not, g_and, g_or, g_nand, g_nor, g_xor], name="primitives")

    sim = CircuitSimulator(circuit)
    for va in (0, 1):
        for vb in (0, 1):
            sim.reset([va, vb])
            outs, ticks, converged = sim.propagate()
            assert converged
            assert ticks <= 3
            assert outs == [
                0,
                1,
                1 - va,
                va & vb,
                va | vb,
                1 - (va & vb),
                1 - (va | vb),
                va ^ vb,
            ]


def test_circuit_validation_errors() -> None:
    """Invalid node arity, out-of-range fanins, and combinational cycles are rejected."""
    with pytest.raises(ValueError, match="must have no fanins"):
        Circuit(
            nodes=(GateNode(id=0, gate_type=GateType.INPUT, fanin_a=0),),
            input_ids=(0,),
            output_ids=(0,),
        )

    with pytest.raises(ValueError, match="must have both fanin_a and fanin_b"):
        Circuit(
            nodes=(
                GateNode(id=0, gate_type=GateType.INPUT),
                GateNode(id=1, gate_type=GateType.AND, fanin_a=0),
            ),
            input_ids=(0,),
            output_ids=(1,),
        )

    # Combinational self-cycle should raise in combinational_depth().
    cyclic = Circuit(
        nodes=(GateNode(id=0, gate_type=GateType.NOT, fanin_a=0),),
        input_ids=(),
        output_ids=(0,),
    )
    with pytest.raises(ValueError, match="Combinational cycle"):
        cyclic.combinational_depth()


def test_4bit_adder_exhaustive_512_cases() -> None:
    """Exhaustively verify all 2^9 = 512 input combinations of the 4-bit ripple-carry adder."""
    adder = build_4bit_adder()
    depth = adder.combinational_depth()
    sim = CircuitSimulator(adder)

    checked = 0
    for a in range(16):
        for b in range(16):
            for cin in (0, 1):
                inputs = _int_to_bits(a, 4) + _int_to_bits(b, 4) + [cin]
                sim.reset(inputs)
                outs, ticks, converged = sim.propagate()
                assert converged
                assert ticks <= depth + 1

                expected = a + b + cin
                got_sum = _bits_to_int(outs[:4])
                got_cout = outs[4]
                assert got_sum == (expected & 0xF)
                assert got_cout == ((expected >> 4) & 1)
                checked += 1

    assert checked == 512


def test_8bit_adder_corner_and_random_cases() -> None:
    """Verify the 8-bit ripple-carry adder on full carry-chain corner cases and 200 random vectors."""
    adder = build_8bit_adder()
    depth = adder.combinational_depth()
    sim = CircuitSimulator(adder)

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
    random_cases = [(rng.randrange(256), rng.randrange(256), rng.randrange(2)) for _ in range(200)]

    for a, b, cin in corner_cases + random_cases:
        inputs = _int_to_bits(a, 8) + _int_to_bits(b, 8) + [cin]
        sim.reset(inputs)
        outs, ticks, converged = sim.propagate()
        assert converged
        assert ticks <= depth + 1

        expected = a + b + cin
        assert _bits_to_int(outs[:8]) == (expected & 0xFF)
        assert outs[8] == ((expected >> 8) & 1)


def test_4bit_alu_exhaustive_1024_cases() -> None:
    """Exhaustively verify all 16 * 16 * 4 = 1024 cases of the 4-bit ALU (ADD/AND/OR/XOR)."""
    alu = build_4bit_alu()
    depth = alu.combinational_depth()
    sim = CircuitSimulator(alu)

    checked = 0
    for op in range(4):
        op_bits = _int_to_bits(op, 2)
        for a in range(16):
            for b in range(16):
                inputs = _int_to_bits(a, 4) + _int_to_bits(b, 4) + op_bits
                sim.reset(inputs)
                outs, ticks, converged = sim.propagate()
                assert converged
                assert ticks <= depth + 1

                if op == 0:  # ADD
                    expected_res = (a + b) & 0xF
                    expected_cout = ((a + b) >> 4) & 1
                elif op == 1:  # AND
                    expected_res = a & b
                    expected_cout = 0
                elif op == 2:  # OR
                    expected_res = a | b
                    expected_cout = 0
                else:  # XOR
                    expected_res = a ^ b
                    expected_cout = 0

                assert _bits_to_int(outs[:4]) == expected_res
                assert outs[4] == expected_cout
                checked += 1

    assert checked == 1024


def test_4bit_shift_register_multicycle() -> None:
    """Verify explicit tick() vs clock_step() semantics on a 4-bit DFF shift register."""
    sr = build_4bit_shift_register()
    sim = CircuitSimulator(sr)

    assert sim.get_outputs() == [0, 0, 0, 0]

    # Changing serial_in and calling tick() MUST NOT alter DFF outputs before clock_step().
    sim.set_inputs([1])
    for _ in range(5):
        sim.tick()
    assert sim.get_outputs() == [0, 0, 0, 0]

    bit_stream = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
    expected_reg = [0, 0, 0, 0]

    for bit in bit_stream:
        sim.set_inputs([bit])
        # Propagate combinational logic (no-op for pure DFF chain) and verify state unchanged.
        outs_before, _, converged = sim.propagate()
        assert converged
        assert outs_before == expected_reg

        # Rising clock edge shifts the register by exactly 1 stage.
        sim.clock_step()
        expected_reg = [bit, expected_reg[0], expected_reg[1], expected_reg[2]]
        assert sim.get_outputs() == expected_reg


def test_fuzzer_120_combinational_and_sequential_circuits_converge() -> None:
    """120+ randomized fuzzer circuits (60 DAG + 60 sequential) reach deterministic fixed points."""
    rng = random.Random(1337)

    # 60 pure combinational DAGs
    for seed in range(60):
        num_inputs = rng.randint(2, 6)
        num_gates = rng.randint(8, 32)
        num_outputs = rng.randint(1, 6)
        circuit = fuzz_circuit(
            seed,
            num_inputs=num_inputs,
            num_gates=num_gates,
            num_dffs=0,
            num_outputs=num_outputs,
        )
        depth = circuit.combinational_depth()
        sim = CircuitSimulator(circuit)

        for _ in range(3):
            inputs = [rng.randint(0, 1) for _ in range(num_inputs)]
            sim.reset(inputs)
            outs, ticks, converged = sim.propagate()
            assert converged, f"Combinational fuzzer circuit seed={seed} failed to converge"
            assert ticks <= depth + 1

            ref_state = evaluate_combinational_reference(circuit, inputs)
            ref_outs = [ref_state[oid] for oid in circuit.output_ids]
            assert outs == ref_outs
            assert sim.state == ref_state

    # 60 sequential circuits with DFF feedback loops
    for seed in range(60, 120):
        num_inputs = rng.randint(2, 5)
        num_gates = rng.randint(8, 28)
        num_dffs = rng.randint(1, 5)
        num_outputs = rng.randint(1, 5)
        circuit = fuzz_circuit(
            seed,
            num_inputs=num_inputs,
            num_gates=num_gates,
            num_dffs=num_dffs,
            num_outputs=num_outputs,
        )
        depth = circuit.combinational_depth()
        sim = CircuitSimulator(circuit)
        sim.reset()
        ref_dffs = {did: 0 for did in circuit.dff_ids}

        for _cycle in range(5):
            inputs = [rng.randint(0, 1) for _ in range(num_inputs)]
            sim.set_inputs(inputs)
            outs, ticks, converged = sim.propagate()
            assert converged, f"Sequential fuzzer circuit seed={seed} failed to converge"
            assert ticks <= depth + 1

            ref_state = evaluate_combinational_reference(circuit, inputs, dff_state=ref_dffs)
            ref_outs = [ref_state[oid] for oid in circuit.output_ids]
            assert outs == ref_outs
            assert sim.state == ref_state

            # Advance clock and update reference DFF latches simultaneously.
            next_ref_dffs = {
                did: ref_state[circuit.nodes[did].fanin_a]  # type: ignore[index]
                for did in circuit.dff_ids
            }
            sim.clock_step()
            ref_dffs = next_ref_dffs
            for did, expected_q in ref_dffs.items():
                assert sim.state[did] == expected_q


def test_rule110_truth_table_and_28gen_trace() -> None:
    """Verify exact 8-row Rule 110 truth table (0b01101110) and 24-cell periodic ring."""
    rule110 = build_rule110(24, periodic=True)
    assert rule110.num_nodes == 120
    assert rule110.combinational_depth() == 3
    assert rule110.input_ids == ()
    assert len(rule110.dff_ids) == 24

    # Check all 8 local neighborhood patterns against Wolfram Rule 110.
    truth = {
        (1, 1, 1): 0,
        (1, 1, 0): 1,
        (1, 0, 1): 1,
        (1, 0, 0): 0,
        (0, 1, 1): 1,
        (0, 1, 0): 1,
        (0, 0, 1): 1,
        (0, 0, 0): 0,
    }
    sim = CircuitSimulator(rule110)
    for (left, center, right), expected in truth.items():
        sim.reset(dff_state={0: left, 1: center, 2: right})
        sim.propagate()
        sim.clock_step()
        assert sim.get_outputs()[1] == expected, f"Rule110 {(left, center, right)} != {expected}"

    # Verify 28 generations from classic right-edge seed {23: 1} against direct CA simulation.
    state = [0] * 24
    state[23] = 1
    sim.reset(dff_state={23: 1})
    assert sim.get_outputs() == state
    for gen in range(1, 29):
        nxt = [
            truth[(state[(i - 1) % 24], state[i], state[(i + 1) % 24])]
            for i in range(24)
        ]
        _, _, converged = sim.propagate()
        assert converged
        sim.clock_step()
        state = nxt
        assert sim.get_outputs() == state, f"Rule110 gen {gen} mismatch"

    # Non-periodic boundary check
    r_np = build_rule110(5, periodic=False)
    assert r_np.num_nodes == 26
    assert r_np.combinational_depth() == 3


def test_8bit_fibonacci_sequence_and_reset_dff_state() -> None:
    """Verify 8-bit Fibonacci state machine produces [0, 1, 1, 2, ..., 233] and reset validation."""
    fib = build_8bit_fibonacci()
    assert fib.num_nodes == 50
    assert fib.combinational_depth() == 14
    assert fib.input_ids == ()
    assert len(fib.dff_ids) == 16

    sim = CircuitSimulator(fib)
    with pytest.raises(ValueError, match="not a DFF node"):
        sim.reset(dff_state={49: 1})

    sim.reset(dff_state={8: 1})  # A=0, B=1
    expected_a = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
    got_a = [_bits_to_int(sim.get_outputs()[:8])]
    for _ in range(13):
        _, ticks, converged = sim.propagate()
        assert converged
        assert ticks <= fib.combinational_depth() + 1
        sim.clock_step()
        got_a.append(_bits_to_int(sim.get_outputs()[:8]))
    assert got_a == expected_a
