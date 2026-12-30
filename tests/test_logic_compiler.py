"""Tests for the Python & JS boolean/sequential logic DSL compilers."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from src.circuit_encode import decode_outputs, encode_circuit, set_clk_pulse
from src.logic_compiler import PRESET_DSL_CIRCUITS, LogicCompileError, compile_logic_dsl
from src.runner import run_numpy
from src.sim_oracle import CircuitSimulator
from src.write_weights import DEFAULT_ARTIFACTS_DIR, load_weights_bin

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"


def _bits_to_int(bits: list[int]) -> int:
    val = 0
    for i, b in enumerate(bits):
        val |= (int(b) & 1) << i
    return val


def test_python_compiler_presets_match_transformer_and_oracle() -> None:
    """All 5 DSL presets match both CircuitSimulator oracle and run_numpy exactly."""
    weights = load_weights_bin(
        DEFAULT_ARTIFACTS_DIR / "weights.bin",
        DEFAULT_ARTIFACTS_DIR / "model_meta.json",
    )

    # 1. full_adder (exhaustive 8 cases)
    fa = compile_logic_dsl(PRESET_DSL_CIRCUITS["full_adder"], name="full_adder").circuit
    for a in (0, 1):
        for b in (0, 1):
            for cin in (0, 1):
                h0 = encode_circuit(fa, [a, b, cin], clk_pulse=0, dtype=np.float32)
                y = run_numpy(h0, weights, num_steps=fa.combinational_depth())
                s, cout = decode_outputs(y, fa)
                assert s + 2 * cout == a + b + cin

    # 2. mul_2bit (exhaustive 16 cases)
    mul = compile_logic_dsl(PRESET_DSL_CIRCUITS["mul_2bit"], name="mul_2bit").circuit
    for a in range(4):
        for b in range(4):
            inputs = [a & 1, (a >> 1) & 1, b & 1, (b >> 1) & 1]
            h0 = encode_circuit(mul, inputs, clk_pulse=0, dtype=np.float32)
            y = run_numpy(h0, weights, num_steps=mul.combinational_depth())
            assert _bits_to_int(decode_outputs(y, mul)) == a * b

    # 3. majority_3bit (exhaustive 8 cases)
    maj = compile_logic_dsl(PRESET_DSL_CIRCUITS["majority_3bit"], name="majority_3bit").circuit
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                h0 = encode_circuit(maj, [a, b, c], clk_pulse=0, dtype=np.float32)
                y = run_numpy(h0, weights, num_steps=maj.combinational_depth())
                assert decode_outputs(y, maj) == [1 if (a + b + c) >= 2 else 0]

    # 4. lfsr_4bit (maximal period 15)
    lfsr_c = compile_logic_dsl(PRESET_DSL_CIRCUITS["lfsr_4bit"], name="lfsr_4bit")
    sim = CircuitSimulator(lfsr_c.circuit)
    sim.reset(dff_state=lfsr_c.initial_dff_state)
    h = encode_circuit(lfsr_c.circuit, [], clk_pulse=0, dff_state=lfsr_c.initial_dff_state, dtype=np.float32)
    seen_states = {_bits_to_int(decode_outputs(h, lfsr_c.circuit))}
    settle = max(lfsr_c.circuit.combinational_depth(), 1)
    for _ in range(15):
        for _ in range(settle):
            sim.tick()
        sim.clock_step()
        h = run_numpy(set_clk_pulse(h, 0), weights, num_steps=settle)
        h = run_numpy(set_clk_pulse(h, 1), weights, num_steps=1)
        h = set_clk_pulse(h, 0)
        outs = decode_outputs(h, lfsr_c.circuit)
        assert outs == sim.get_outputs()
        seen_states.add(_bits_to_int(outs))
    assert len(seen_states) == 15
    assert 0 not in seen_states

    # 5. counter_3bit (0..7 wrapping back to 0)
    ctr_c = compile_logic_dsl(PRESET_DSL_CIRCUITS["counter_3bit"], name="counter_3bit")
    sim = CircuitSimulator(ctr_c.circuit)
    sim.reset(dff_state=ctr_c.initial_dff_state)
    h = encode_circuit(ctr_c.circuit, [], clk_pulse=0, dff_state=ctr_c.initial_dff_state, dtype=np.float32)
    settle = max(ctr_c.circuit.combinational_depth(), 1)
    vals = [_bits_to_int(decode_outputs(h, ctr_c.circuit))]
    for _ in range(8):
        for _ in range(settle):
            sim.tick()
        sim.clock_step()
        h = run_numpy(set_clk_pulse(h, 0), weights, num_steps=settle)
        h = run_numpy(set_clk_pulse(h, 1), weights, num_steps=1)
        h = set_clk_pulse(h, 0)
        outs = decode_outputs(h, ctr_c.circuit)
        assert outs == sim.get_outputs()
        vals.append(_bits_to_int(outs))
    assert vals == [0, 1, 2, 3, 4, 5, 6, 7, 0]


def test_python_compiler_precedence_functions_and_errors() -> None:
    """Verify operator precedence, NAND/NOR/XOR functions, and error diagnostics."""
    src = """
    // Precedence: | < ^ < & < ~
    input a, b, c
    y1 = a | b & c
    y2 = NAND(a, b) ^ NOR(b, c)
    y3 = ~a & 1 | 0
    output y1, y2, y3
    """
    compiled = compile_logic_dsl(src, name="prec_test")
    sim = CircuitSimulator(compiled.circuit)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sim.reset([a, b, c])
                outs, _, converged = sim.propagate()
                assert converged
                assert outs == [
                    a | (b & c),
                    (1 - (a & b)) ^ (1 - (b | c)),
                    ((1 - a) & 1) | 0,
                ]

    # Line-numbered syntax error
    with pytest.raises(LogicCompileError, match="Line 2"):
        compile_logic_dsl("input a\ny = unknown_sig")

    # Undefined output
    with pytest.raises(LogicCompileError, match="missing"):
        compile_logic_dsl("input a\ny = ~a\noutput missing")

    # Init on non-DFF
    with pytest.raises(LogicCompileError, match="not a declared DFF"):
        compile_logic_dsl("input a\ny = ~a\ninit y = 1")

    # Exceeds 128-node budget
    lines = ["input a"] + [f"w{i} = ~w{i - 1}" if i > 0 else "w0 = ~a" for i in range(130)]
    with pytest.raises(LogicCompileError, match="limit is 1..128"):
        compile_logic_dsl("\n".join(lines))

    # Combinational self-cycle via duplicate/self reference rejected
    with pytest.raises(LogicCompileError, match="undefined signal"):
        compile_logic_dsl("x = ~x")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_compiler_and_engine_parity_with_python() -> None:
    """Verify web/compiler.js + web/engine.js match Python logic_compiler across all 5 presets."""
    compiler_url = (WEB_DIR / "compiler.js").as_uri()
    engine_url = (WEB_DIR / "engine.js").as_uri()
    artifacts_dir = str(DEFAULT_ARTIFACTS_DIR)

    script = f"""
import fs from 'node:fs';
import path from 'node:path';
import {{ CUSTOM_PRESETS, compileLogicDSL }} from {json.dumps(compiler_url)};
import {{ encodeCircuit, decodeOutputs, parseWeightsBuffer, runJS, setClkPulse }} from {json.dumps(engine_url)};

const artDir = {json.dumps(artifacts_dir)};
const meta = JSON.parse(fs.readFileSync(path.join(artDir, 'model_meta.json'), 'utf8'));
const rawBuf = fs.readFileSync(path.join(artDir, 'weights.bin'));
const weights = parseWeightsBuffer(rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength), meta);

const results = {{}};
for (const preset of CUSTOM_PRESETS) {{
  const compiled = compileLogicDSL(preset.source, {{ name: preset.key }});
  const c = compiled.circuit;
  if (c.dff_ids.length === 0) {{
    const inputs = c.input_ids.map((_, i) => (i % 2 === 0 ? 1 : 0));
    const h0 = encodeCircuit(c, inputs, {{ clkPulse: 0 }});
    const run = runJS(h0, c.num_nodes, weights, Math.max(c.combinational_depth, 1));
    results[preset.key] = {{ num_nodes: c.num_nodes, depth: c.combinational_depth, inputs, outputs: decodeOutputs(run.y, c) }};
  }} else {{
    let h = encodeCircuit(c, [], {{ clkPulse: 0, dffState: compiled.initialDffState }});
    const settle = Math.max(c.combinational_depth, 1);
    const seq = [decodeOutputs(h, c)];
    for (let step = 0; step < 8; step += 1) {{
      h = runJS(setClkPulse(h, c.num_nodes, 0), c.num_nodes, weights, settle).y;
      h = runJS(setClkPulse(h, c.num_nodes, 1), c.num_nodes, weights, 1).y;
      h = setClkPulse(h, c.num_nodes, 0);
      seq.push(decodeOutputs(h, c));
    }}
    results[preset.key] = {{ num_nodes: c.num_nodes, depth: c.combinational_depth, seq }};
  }}
}}
console.log(JSON.stringify(results));
"""
    proc = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node compiler parity failed:\n{proc.stderr}"
    js_results = json.loads(proc.stdout)

    weights = load_weights_bin(
        DEFAULT_ARTIFACTS_DIR / "weights.bin",
        DEFAULT_ARTIFACTS_DIR / "model_meta.json",
    )
    for key, src in PRESET_DSL_CIRCUITS.items():
        py_c = compile_logic_dsl(src, name=key)
        c = py_c.circuit
        js_entry = js_results[key]
        assert js_entry["num_nodes"] == c.num_nodes
        assert js_entry["depth"] == c.combinational_depth()
        if not c.dff_ids:
            h0 = encode_circuit(c, js_entry["inputs"], clk_pulse=0, dtype=np.float32)
            y = run_numpy(h0, weights, num_steps=max(c.combinational_depth(), 1))
            assert js_entry["outputs"] == decode_outputs(y, c)
        else:
            h = encode_circuit(c, [], clk_pulse=0, dff_state=py_c.initial_dff_state, dtype=np.float32)
            settle = max(c.combinational_depth(), 1)
            seq = [decode_outputs(h, c)]
            for _ in range(8):
                h = run_numpy(set_clk_pulse(h, 0), weights, num_steps=settle)
                h = run_numpy(set_clk_pulse(h, 1), weights, num_steps=1)
                h = set_clk_pulse(h, 0)
                seq.append(decode_outputs(h, c))
            assert js_entry["seq"] == seq
