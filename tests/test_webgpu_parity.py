"""Parity, WGSL invariant, and static asset integrity tests for loopgate Phase 4."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np
import pytest

from src.circuit_encode import (
    CH_SCRATCH_A,
    CH_SCRATCH_B,
    decode_nodes,
    encode_circuit,
    set_circuit_inputs,
    set_clk_pulse,
)
from src.runner import run_numpy
from src.sim_oracle import (
    build_4bit_adder,
    build_4bit_alu,
    build_4bit_shift_register,
)
from src.write_weights import DEFAULT_ARTIFACTS_DIR, load_weights_bin

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
WEB_FILES = (
    WEB_DIR / "index.html",
    WEB_DIR / "style.css",
    WEB_DIR / "shader.wgsl",
    WEB_DIR / "engine.js",
    WEB_DIR / "compiler.js",
    WEB_DIR / "main.js",
)

_WGSL_TYPE_LAYOUT: dict[str, tuple[int, int]] = {
    "u32": (4, 4),
    "i32": (4, 4),
    "f32": (4, 4),
    "vec2<f32>": (8, 8),
    "vec2<u32>": (8, 8),
    "vec2<i32>": (8, 8),
    "vec3<f32>": (16, 12),
    "vec3<u32>": (16, 12),
    "vec4<f32>": (16, 16),
    "vec4<u32>": (16, 16),
}


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _strip_wgsl_comments(text: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//.*", "", no_block)


def test_wgsl_shader_invariants() -> None:
    """Validate pure-FP32 WGSL structure, 16-byte uniform alignment, and no hardcoded weights."""
    shader_path = WEB_DIR / "shader.wgsl"
    raw = shader_path.read_bytes()
    assert b"\r" not in raw, "shader.wgsl must use LF line endings"
    source = raw.decode("utf-8")
    code = _strip_wgsl_comments(source)

    # Pure FP32 requirement: never enable optional f16 extension.
    assert re.search(r"\benable\s+f16\b", source, flags=re.IGNORECASE) is None

    # Compute entrypoint and shared memory synchronization.
    assert "@compute" in code
    assert "@workgroup_size" in code
    assert "workgroupBarrier()" in code

    # Dynamic weight loading from weights.bin; zero hardcoded weight/bias literals.
    assert re.search(r"var<storage,\s*read>\s+weights\s*:\s*array<f32>\s*;", code)
    for forbidden_bias in ("-13.5", "-9.5", "-5.5"):
        assert forbidden_bias not in code, f"Hardcoded FFN bias literal {forbidden_bias} found in shader"
    for match in re.finditer(r"array<f32,\s*(\d+)>", code):
        # Allow local scratch buffers; disallow large initialized weight literals.
        pass
    assert re.search(r"array<f32[^>]*>\s*\((?:[^()]*,){16,}", code) is None

    # Uniform control flow: ensure workgroupBarrier() is not inside an `if (active)` or `if (tid <` guard.
    guard_stack: list[tuple[int, bool]] = []
    brace_depth = 0
    for line_no, line in enumerate(code.splitlines(), start=1):
        stripped = line.strip()
        is_tid_guard = bool(re.match(r"if\s*\(\s*(?:active|tid\s*<)", stripped))
        if is_tid_guard:
            guard_stack.append((brace_depth, True))
        if "workgroupBarrier()" in stripped:
            assert not any(flag for _, flag in guard_stack), (
                f"workgroupBarrier() at line {line_no} is nested inside a non-uniform tid/active branch"
            )
        opens = stripped.count("{")
        closes = stripped.count("}")
        brace_depth += opens - closes
        while guard_stack and brace_depth <= guard_stack[-1][0]:
            guard_stack.pop()

    # Required noise + simulated FP16 controls using pure-FP32 pack/unpack builtins.
    assert "pack2x16float" in code
    assert "unpack2x16float" in code

    # Parse `struct Params` and verify 16-byte uniform buffer alignment rules.
    struct_match = re.search(r"struct\s+Params\s*\{([^}]*)\}", code, flags=re.DOTALL)
    assert struct_match is not None, "Missing `struct Params` uniform definition"
    fields: list[tuple[str, str]] = []
    for raw_field in struct_match.group(1).split(","):
        cleaned = raw_field.strip().rstrip(";").strip()
        if not cleaned:
            continue
        f_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_<>]+)$", cleaned)
        assert f_match is not None, f"Unparseable Params field: {cleaned!r}"
        fields.append((f_match.group(1), f_match.group(2)))

    field_names = {name for name, _ in fields}
    for required in ("num_nodes", "attn_scale", "noise_sigma", "fp16_sim"):
        assert required in field_names, f"Missing required Params field {required!r}"

    offset = 0
    max_align = 1
    for name, ftype in fields:
        assert ftype in _WGSL_TYPE_LAYOUT, f"Unsupported WGSL type {ftype!r} on field {name!r}"
        align, size = _WGSL_TYPE_LAYOUT[ftype]
        assert offset % align == 0, (
            f"Params.{name} ({ftype}) at offset {offset} violates alignment {align}"
        )
        offset = _align_up(offset, align) + size
        max_align = max(max_align, align)

    struct_size = _align_up(offset, max_align)
    assert struct_size > 0 and struct_size % 16 == 0, (
        f"Params struct size {struct_size} must be a positive multiple of 16 bytes"
    )
    assert struct_size == 32, f"Expected 32-byte Params uniform struct, got {struct_size}"


    # Verify OFF_* flat float32 weight offsets in shader.wgsl match artifacts/model_meta.json.
    meta = json.loads((DEFAULT_ARTIFACTS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    meta_offsets = {entry["name"]: int(entry["float_offset"]) for entry in meta["tensors"]}
    wgsl_offsets = {
        name: int(val)
        for name, val in re.findall(r"\bconst\s+(OFF_[A-Z0-9_]+)\s*:\s*u32\s*=\s*(\d+)u\s*;", code)
    }
    expected_map = {
        "OFF_W_Q": "w_q",
        "OFF_W_K": "w_k",
        "OFF_W_V": "w_v",
        "OFF_W_O": "w_o",
        "OFF_W1": "w1",
        "OFF_B1": "b1",
        "OFF_W2": "w2",
    }
    assert set(wgsl_offsets.keys()) == set(expected_map.keys()), (
        f"Unexpected WGSL OFF_* constants: {sorted(wgsl_offsets.keys())}"
    )
    for const_name, tensor_name in expected_map.items():
        assert wgsl_offsets[const_name] == meta_offsets[tensor_name], (
            f"WGSL {const_name}={wgsl_offsets[const_name]} != "
            f"model_meta.json {tensor_name}.float_offset={meta_offsets[tensor_name]}"
        )


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_loopgate_engine_device_lost_and_dispatch_fallback() -> None:
    """Verify LoopgateEngine falls back cleanly to js-f32 on device.lost and dispatch errors."""
    engine_url = (WEB_DIR / "engine.js").as_uri()
    artifacts_dir = str(DEFAULT_ARTIFACTS_DIR)
    script = f"""
import fs from 'node:fs';
import path from 'node:path';
import {{ LoopgateEngine, encodeCircuit, decodeOutputs, parseWeightsBuffer }} from {json.dumps(engine_url)};

const artDir = {json.dumps(artifacts_dir)};
const meta = JSON.parse(fs.readFileSync(path.join(artDir, 'model_meta.json'), 'utf8'));
const golden = JSON.parse(fs.readFileSync(path.join(artDir, 'golden_trace.json'), 'utf8'));
const rawBuf = fs.readFileSync(path.join(artDir, 'weights.bin'));
const weights = parseWeightsBuffer(rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength), meta);
const entry = golden.circuits.adder_4bit;
const h0 = encodeCircuit(entry.circuit, entry.cases[0].inputs, {{ clkPulse: 0 }});

// 1. Simulated device.lost resolution
const lostEngine = new LoopgateEngine(weights, '// dummy');
let destroyed = false;
lostEngine.device = {{}};
lostEngine.pipeline = {{}};
lostEngine.weightsBuf = {{ destroy() {{ destroyed = true; }} }};
lostEngine.webgpuAvailable = true;
lostEngine.backend = 'webgpu-f32';
lostEngine._handleDeviceLost('WebGPU device lost (destroyed)');

if (lostEngine.webgpuAvailable !== false || lostEngine.backend !== 'js-f32' || !destroyed) {{
  throw new Error('device.lost handler did not clean up and switch to js-f32');
}}
const afterLost = await lostEngine.runSteps(h0, entry.circuit.num_nodes, entry.cases[0].num_steps);
if (afterLost.backend !== 'js-f32') throw new Error('expected js-f32 backend after device.lost');
if (JSON.stringify(decodeOutputs(afterLost.y, entry.circuit)) !== JSON.stringify(entry.cases[0].expected_outputs)) {{
  throw new Error('incorrect outputs after device.lost fallback');
}}

// 2. Simulated runtime dispatch error fallback
const errEngine = new LoopgateEngine(weights, '// dummy');
let weightsDestroyedOnErr = false;
let tempDestroyedCount = 0;
errEngine.device = {{
  createBuffer() {{
    return {{ destroy() {{ tempDestroyedCount += 1; }} }};
  }},
  queue: {{
    writeBuffer() {{
      throw new Error('GPU validation error');
    }},
  }},
}};
errEngine.pipeline = {{ getBindGroupLayout() {{ return {{}}; }} }};
errEngine.weightsBuf = {{ destroy() {{ weightsDestroyedOnErr = true; }} }};
errEngine.webgpuAvailable = true;
errEngine.backend = 'webgpu-f32';

const prevUsage = globalThis.GPUBufferUsage;
globalThis.GPUBufferUsage = {{ STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, MAP_READ: 8, UNIFORM: 16 }};
let afterErr;
try {{
  afterErr = await errEngine.runSteps(h0, entry.circuit.num_nodes, entry.cases[0].num_steps);
}} finally {{
  if (prevUsage === undefined) delete globalThis.GPUBufferUsage;
  else globalThis.GPUBufferUsage = prevUsage;
}}

if (errEngine.webgpuAvailable !== false || errEngine.backend !== 'js-f32') {{
  throw new Error('dispatch error did not degrade engine to js-f32');
}}
if (!weightsDestroyedOnErr || tempDestroyedCount < 1) {{
  throw new Error('dispatch error did not destroy allocated buffers');
}}
if (afterErr.backend !== 'js-f32') throw new Error('expected js-f32 result on dispatch error');
if (JSON.stringify(decodeOutputs(afterErr.y, entry.circuit)) !== JSON.stringify(entry.cases[0].expected_outputs)) {{
  throw new Error('incorrect outputs after dispatch error fallback');
}}
console.log('OK');
"""
    proc = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node fallback test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip() == "OK"


def _run_node_parity_probe() -> dict[str, Any]:
    engine_url = (WEB_DIR / "engine.js").as_uri()
    artifacts_dir = str(DEFAULT_ARTIFACTS_DIR)
    script = f"""
import fs from 'node:fs';
import path from 'node:path';
import {{
  encodeCircuit,
  setCircuitInputs,
  setClkPulse,
  decodeNodes,
  decodeOutputs,
  maxAbsScratch,
  parseWeightsBuffer,
  runJS,
}} from {json.dumps(engine_url)};

const artDir = {json.dumps(artifacts_dir)};
const meta = JSON.parse(fs.readFileSync(path.join(artDir, 'model_meta.json'), 'utf8'));
const golden = JSON.parse(fs.readFileSync(path.join(artDir, 'golden_trace.json'), 'utf8'));
const rawBuf = fs.readFileSync(path.join(artDir, 'weights.bin'));
const weightsAB = rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength);
const weights = parseWeightsBuffer(weightsAB, meta);

const results = {{ comb: {{}}, shift_register_4bit: [] }};

for (const key of ['adder_4bit', 'alu_4bit']) {{
  const entry = golden.circuits[key];
  const circuit = entry.circuit;
  results.comb[key] = [];
  for (const c of entry.cases) {{
    const h0 = encodeCircuit(circuit, c.inputs, {{ clkPulse: 0 }});
    const run = runJS(h0, circuit.num_nodes, weights, c.num_steps, {{
      noiseSigma: 0.0,
      noiseSeed: 1337,
      fp16Sim: false,
    }});
    results.comb[key].push({{
      label: c.label,
      inputs: c.inputs,
      num_steps: c.num_steps,
      minTauMargin: run.minTauMargin,
      decoded_steps: run.trace.map((h) => decodeNodes(h, circuit.num_nodes)),
      decoded_outputs: decodeOutputs(run.y, circuit),
      max_abs_scratch: Math.max(...run.trace.map((h) => maxAbsScratch(h, circuit.num_nodes))),
      trace_f32: run.trace.map((h) => Array.from(h)),
    }});
  }}
}}

// Shift register multi-cycle settle + capture parity
const srEntry = golden.circuits.shift_register_4bit;
const srCircuit = srEntry.circuit;
const srCase = srEntry.cases[0];
let hSr = encodeCircuit(srCircuit, [0], {{ clkPulse: 0 }});
for (const cyc of srCase.cycles) {{
  hSr = setCircuitInputs(hSr, srCircuit, [cyc.serial_in]);
  hSr = setClkPulse(hSr, srCircuit.num_nodes, 0);
  const settleStart = Array.from(hSr);
  const settleStartBits = decodeNodes(hSr, srCircuit.num_nodes);

  const settleRun = runJS(hSr, srCircuit.num_nodes, weights, 1, {{ noiseSigma: 0.0, fp16Sim: false }});
  hSr = settleRun.trace[1];
  const settleEnd = Array.from(hSr);
  const settleEndBits = decodeNodes(hSr, srCircuit.num_nodes);

  const hClk = setClkPulse(hSr, srCircuit.num_nodes, 1);
  const capRun = runJS(hClk, srCircuit.num_nodes, weights, 1, {{ noiseSigma: 0.0, fp16Sim: false }});
  const captureEnd = Array.from(capRun.trace[1]);
  const captureBits = decodeNodes(capRun.trace[1], srCircuit.num_nodes);
  const captureOuts = decodeOutputs(capRun.y, srCircuit);

  results.shift_register_4bit.push({{
    cycle: cyc.cycle,
    serial_in: cyc.serial_in,
    settle_start_bits: settleStartBits,
    settle_end_bits: settleEndBits,
    capture_bits: captureBits,
    capture_outputs: captureOuts,
    settle_start_f32: settleStart,
    settle_end_f32: settleEnd,
    capture_f32: captureEnd,
    minTauMargin: Math.min(settleRun.minTauMargin, capRun.minTauMargin),
  }});

  hSr = setClkPulse(capRun.trace[1], srCircuit.num_nodes, 0);
}}

// Simulated FP16 parity check on adder_4bit ripple case (sigma = 0)
const adderEntry = golden.circuits.adder_4bit;
const adderCase = adderEntry.cases[0];
const hAdder = encodeCircuit(adderEntry.circuit, adderCase.inputs, {{ clkPulse: 0 }});
const fp16Run = runJS(hAdder, adderEntry.circuit.num_nodes, weights, adderCase.num_steps, {{
  noiseSigma: 0.0,
  noiseSeed: 1337,
  fp16Sim: true,
}});
results.fp16_adder = {{
  all_finite: fp16Run.trace.every((h) => h.every(Number.isFinite)),
  decoded_outputs: decodeOutputs(fp16Run.y, adderEntry.circuit),
  minTauMargin: fp16Run.minTauMargin,
}};

// Deterministic noise degradation check on adder_4bit (sigma = 0.08)
const noisyA = runJS(hAdder, adderEntry.circuit.num_nodes, weights, adderCase.num_steps, {{
  noiseSigma: 0.08,
  noiseSeed: 1337,
  fp16Sim: false,
}});
const noisyB = runJS(hAdder, adderEntry.circuit.num_nodes, weights, adderCase.num_steps, {{
  noiseSigma: 0.08,
  noiseSeed: 1337,
  fp16Sim: false,
}});
results.noise_probe = {{
  min_margin_clean: results.comb.adder_4bit[0].minTauMargin,
  min_margin_noisy: noisyA.minTauMargin,
  deterministic: noisyA.y.every((v, i) => v === noisyB.y[i]),
}};

console.log(JSON.stringify(results));
"""
    proc = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node parity run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_engine_golden_trace_and_runner_parity() -> None:
    """Verify web/engine.js matches golden_trace.json (exact bits) and run_numpy (max_abs_diff < 1e-4)."""
    golden = json.loads((DEFAULT_ARTIFACTS_DIR / "golden_trace.json").read_text(encoding="utf-8"))
    weights = load_weights_bin(
        DEFAULT_ARTIFACTS_DIR / "weights.bin",
        DEFAULT_ARTIFACTS_DIR / "model_meta.json",
    )
    js = _run_node_parity_probe()

    # Combinational circuits: 4-bit adder and 4-bit ALU (all cases, every step)
    for key, builder in (("adder_4bit", build_4bit_adder), ("alu_4bit", build_4bit_alu)):
        circuit = builder()
        golden_cases = golden["circuits"][key]["cases"]
        js_cases = js["comb"][key]
        assert len(js_cases) == len(golden_cases)

        for g_case, j_case in zip(golden_cases, js_cases):
            assert j_case["label"] == g_case["label"]
            assert j_case["decoded_outputs"] == g_case["expected_outputs"]
            assert j_case["max_abs_scratch"] < 1e-4
            assert abs(j_case["minTauMargin"] - 1.5) < 1e-3

            h0 = encode_circuit(circuit, g_case["inputs"], clk_pulse=0, dtype=np.float32)
            _, ref_trace = run_numpy(h0, weights, num_steps=g_case["num_steps"], return_trace=True)

            assert len(j_case["decoded_steps"]) == len(g_case["steps"])
            for t, g_step in enumerate(g_case["steps"]):
                assert j_case["decoded_steps"][t] == g_step["node_vals"]
                js_state = np.asarray(j_case["trace_f32"][t], dtype=np.float64).reshape(
                    circuit.num_nodes, 40
                )
                max_diff = float(np.max(np.abs(js_state - ref_trace[t])))
                assert max_diff < 1e-4, f"{key}/{g_case['label']} t={t} max_abs_diff={max_diff}"

    # Sequential circuit: 4-bit shift register (all 6 cycles x 3 phases)
    sr_circuit = build_4bit_shift_register()
    sr_golden = golden["circuits"]["shift_register_4bit"]["cases"][0]["cycles"]
    sr_js = js["shift_register_4bit"]
    assert len(sr_js) == len(sr_golden)

    h_ref = encode_circuit(sr_circuit, [0], clk_pulse=0, dtype=np.float32)
    for g_cyc, j_cyc in zip(sr_golden, sr_js):
        bit = g_cyc["serial_in"]
        assert j_cyc["cycle"] == g_cyc["cycle"]
        assert abs(j_cyc["minTauMargin"] - 1.5) < 1e-3

        h_ref = set_clk_pulse(set_circuit_inputs(h_ref, sr_circuit, [bit]), 0)
        assert j_cyc["settle_start_bits"] == g_cyc["steps"][0]["node_vals"] == decode_nodes(h_ref)
        diff0 = float(
            np.max(
                np.abs(
                    np.asarray(j_cyc["settle_start_f32"], dtype=np.float64).reshape(sr_circuit.num_nodes, 40)
                    - h_ref
                )
            )
        )
        assert diff0 < 1e-4

        h_ref = run_numpy(h_ref, weights, num_steps=1)
        assert j_cyc["settle_end_bits"] == g_cyc["steps"][1]["node_vals"] == decode_nodes(h_ref)
        diff1 = float(
            np.max(
                np.abs(
                    np.asarray(j_cyc["settle_end_f32"], dtype=np.float64).reshape(sr_circuit.num_nodes, 40)
                    - h_ref
                )
            )
        )
        assert diff1 < 1e-4
        assert float(np.max(np.abs(h_ref[:, [CH_SCRATCH_A, CH_SCRATCH_B]]))) < 1e-4

        h_clk = run_numpy(set_clk_pulse(h_ref, 1), weights, num_steps=1)
        assert j_cyc["capture_bits"] == g_cyc["steps"][2]["node_vals"] == decode_nodes(h_clk)
        assert j_cyc["capture_outputs"] == g_cyc["expected_outputs"]
        diff2 = float(
            np.max(
                np.abs(
                    np.asarray(j_cyc["capture_f32"], dtype=np.float64).reshape(sr_circuit.num_nodes, 40)
                    - h_clk
                )
            )
        )
        assert diff2 < 1e-4
        h_ref = set_clk_pulse(h_clk, 0)

    # Simulated FP16 mode stays finite and exact on clean 4-bit adder
    assert js["fp16_adder"]["all_finite"] is True
    assert js["fp16_adder"]["decoded_outputs"] == golden["circuits"]["adder_4bit"]["cases"][0]["expected_outputs"]

    # Noise injection deterministically degrades snapping margin
    noise_probe = js["noise_probe"]
    assert noise_probe["deterministic"] is True
    assert abs(noise_probe["min_margin_clean"] - 1.5) < 1e-3
    assert noise_probe["min_margin_noisy"] < noise_probe["min_margin_clean"] - 0.1


def test_web_assets_exist_parse_and_resolve() -> None:
    """Ensure all web/ files exist (UTF-8 LF), parse cleanly, and reference valid local paths."""
    for path in WEB_FILES:
        assert path.is_file(), f"Missing web asset: {path}"
        raw = path.read_bytes()
        assert len(raw) > 0, f"Empty web asset: {path}"
        assert b"\r" not in raw, f"CRLF line ending found in {path}"
        raw.decode("utf-8")

    # Syntax-check ES modules with Node.
    for js_file in (WEB_DIR / "engine.js", WEB_DIR / "compiler.js", WEB_DIR / "main.js"):
        if shutil.which("node") is None:
            continue
        proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed for {js_file.name}:\n{proc.stderr}"

    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    # Zero external CDN script or stylesheet tags (zero-backend offline safety).
    assert re.search(r"<script[^>]+src=[\"']https?://", index_html, flags=re.IGNORECASE) is None
    assert re.search(r"<link[^>]+href=[\"']https?://", index_html, flags=re.IGNORECASE) is None

    # Resolve relative href/src attributes in web/index.html.
    for attr, target in re.findall(r"\b(href|src)=[\"']([^\"']+)[\"']", index_html):
        assert not target.startswith(("http://", "https://", "//")), f"External {attr}: {target}"
        resolved = (WEB_DIR / target).resolve()
        assert resolved.is_file(), f"Broken {attr} reference in index.html: {target} -> {resolved}"

    # Verify required UI control hooks exist in index.html.
    for hook in (
        'id="circuit-selector"',
        'id="btn-clock-pulse"',
        'id="step-slider"',
        'id="btn-play"',
        'id="noise-sigma"',
        'id="fp16-toggle"',
        'id="margin-value"',
        'id="mismatch-banner"',
        'id="circuit-svg"',
        'id="tel-params"',
        'id="tel-backend"',
        'id="tel-step"',
        'id="tel-time"',
    ):
        assert hook in index_html, f"Missing UI hook {hook} in web/index.html"

    # Resolve ES module relative imports in web/main.js.
    main_js = (WEB_DIR / "main.js").read_text(encoding="utf-8")
    for imp in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", main_js):
        resolved = (WEB_DIR / imp).resolve()
        assert resolved.is_file(), f"Broken ES import in main.js: {imp} -> {resolved}"

    # Resolve default artifact URLs in web/engine.js.
    engine_js = (WEB_DIR / "engine.js").read_text(encoding="utf-8")
    url_defaults = re.findall(
        r"""(?:weightsUrl|metaUrl|goldenUrl|shaderUrl)\s*=\s*['"]([^'"]+)['"]""",
        engine_js,
    )
    assert len(url_defaults) == 4, f"Expected 4 default artifact URLs, found {url_defaults}"
    for rel_url in url_defaults:
        resolved = (WEB_DIR / rel_url).resolve()
        assert resolved.is_file(), f"Broken artifact URL in engine.js: {rel_url} -> {resolved}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_engine_rule110_and_fibonacci_golden_parity() -> None:
    """Verify web/engine.js matches golden_trace.json for Rule 110 (28 gens) and 8-bit Fibonacci."""
    engine_url = (WEB_DIR / "engine.js").as_uri()
    artifacts_dir = str(DEFAULT_ARTIFACTS_DIR)
    script = f"""
import fs from 'node:fs';
import path from 'node:path';
import {{ encodeCircuit, decodeOutputs, parseWeightsBuffer, runJS, setClkPulse }} from {json.dumps(engine_url)};

const artDir = {json.dumps(artifacts_dir)};
const meta = JSON.parse(fs.readFileSync(path.join(artDir, 'model_meta.json'), 'utf8'));
const golden = JSON.parse(fs.readFileSync(path.join(artDir, 'golden_trace.json'), 'utf8'));
const rawBuf = fs.readFileSync(path.join(artDir, 'weights.bin'));
const weights = parseWeightsBuffer(rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength), meta);

function rollout(key) {{
  const entry = golden.circuits[key];
  const c = entry.circuit;
  const gCase = entry.cases[0];
  const dffState = {{}};
  for (const [k, v] of Object.entries(gCase.initial_dff_state)) {{
    dffState[Number(k)] = v;
  }}
  let h = encodeCircuit(c, [], {{ clkPulse: 0, dffState }});
  const rows = [decodeOutputs(h, c)];
  const total = gCase.generations ?? gCase.cycles;
  for (let i = 0; i < total; i += 1) {{
    h = runJS(setClkPulse(h, c.num_nodes, 0), c.num_nodes, weights, gCase.settle_steps, {{ computeMargins: false }}).y;
    h = runJS(setClkPulse(h, c.num_nodes, 1), c.num_nodes, weights, 1, {{ computeMargins: false }}).y;
    h = setClkPulse(h, c.num_nodes, 0);
    rows.push(decodeOutputs(h, c));
  }}
  return rows;
}}

console.log(JSON.stringify({{
  rule110_24: rollout('rule110_24'),
  fibonacci_8bit: rollout('fibonacci_8bit'),
}}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node clocked parity failed:\n{proc.stderr}"
    got = json.loads(proc.stdout)
    golden = json.loads((DEFAULT_ARTIFACTS_DIR / "golden_trace.json").read_text(encoding="utf-8"))

    for key in ("rule110_24", "fibonacci_8bit"):
        expected_rows = [r["outputs"] for r in golden["circuits"][key]["cases"][0]["rows"]]
        assert got[key] == expected_rows, f"{key} mismatch vs golden_trace.json"


def test_export_static_site_bundle(tmp_path: Path) -> None:
    """Verify scripts/export_static_site.py creates a self-contained static deploy bundle."""
    from scripts.export_static_site import export_static_site

    out = export_static_site(tmp_path / "site", base_url="https://carloflores.com/loopgate/")
    for rel in (
        "index.html",
        "style.css",
        "shader.wgsl",
        "engine.js",
        "compiler.js",
        "main.js",
        "artifacts/weights.bin",
        "artifacts/model_meta.json",
        "artifacts/golden_trace.json",
    ):
        assert (out / rel).is_file(), f"Missing exported file: {rel}"

    html = (out / "index.html").read_text(encoding="utf-8")
    assert 'meta name="loopgate-artifacts-base" content="./artifacts"' in html
    assert "https://carloflores.com/loopgate/" in html
    assert "https://github.com/tfwe/loopgate" in html


def test_js_engine_weight_space_isa_and_surgical_ablation() -> None:
    """Verify WEIGHT_SPACE_ISA covers all 146 looped-block weights and ablation failure modes."""
    import shutil
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available in PATH")

    engine_url = (WEB_DIR / "engine.js").resolve().as_uri()
    weights_path = (DEFAULT_ARTIFACTS_DIR / "weights.bin").resolve()
    meta_path = (DEFAULT_ARTIFACTS_DIR / "model_meta.json").resolve()
    golden_path = (DEFAULT_ARTIFACTS_DIR / "golden_trace.json").resolve()

    script = f"""
import fs from 'node:fs';
import {{
  LoopgateEngine,
  WEIGHT_SPACE_ISA,
  WEIGHT_SPACE_TOTAL_NNZ,
  buildAblatedWeights,
  decodeOutputs,
  encodeCircuit,
  maxAbsScratch,
  parseWeightsBuffer,
  runClockedCycles,
  runJS,
}} from {json.dumps(engine_url)};

const rawBuf = fs.readFileSync({json.dumps(str(weights_path))});
const meta = JSON.parse(fs.readFileSync({json.dumps(str(meta_path))}, 'utf-8'));
const golden = JSON.parse(fs.readFileSync({json.dumps(str(golden_path))}, 'utf-8'));
const ab = rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength);
const baseWeights = parseWeightsBuffer(ab, meta);

// 1. All 16 primitives sum to 146 and zeroing all 16 leaves only 80 I/O identity weights.
const sumCatalogNnz = WEIGHT_SPACE_ISA.reduce((acc, p) => acc + p.nnz, 0);
const allIds = WEIGHT_SPACE_ISA.map((p) => p.id);
const allMuted = buildAblatedWeights(baseWeights, allIds);
let remainingNonzero = 0;
for (let i = 0; i < allMuted.raw.length; i += 1) {{
  if (allMuted.raw[i] !== 0.0) remainingNonzero += 1;
}}

// 2. Verify each primitive's documented nnz equals its actual zeroed weight count.
const perPrimActual = {{}};
for (const p of WEIGHT_SPACE_ISA) {{
  const res = buildAblatedWeights(baseWeights, [p.id]);
  perPrimActual[p.id] = res.ablatedNnz;
}}

// 3. Mute gate_XOR_and on adder_4bit (15 + 15 = 30 -> with XOR->OR, 1+1 bit sum becomes 1 instead of 0).
const adder = golden.circuits.adder_4bit.circuit;
const adderInputs = [1, 1, 1, 1, 1, 1, 1, 1, 0]; // 15 + 15 + cin=0
const hAdder = encodeCircuit(adder, adderInputs, {{ clkPulse: 0 }});
const cleanAdderOut = decodeOutputs(runJS(hAdder, adder.num_nodes, baseWeights, adder.combinational_depth).y, adder);
const xorMutedWeights = buildAblatedWeights(baseWeights, ['gate_XOR_and']);
const xorMutedAdderOut = decodeOutputs(runJS(hAdder, adder.num_nodes, xorMutedWeights, adder.combinational_depth).y, adder);

// 4. Mute wipe_scratch_a on adder_4bit -> residual scratch accumulates (> 1.5).
const scratchMutedWeights = buildAblatedWeights(baseWeights, ['wipe_scratch_a']);
const scratchRes = runJS(hAdder, adder.num_nodes, scratchMutedWeights, adder.combinational_depth);
const scratchPeak = maxAbsScratch(scratchRes.y, adder.num_nodes);

// 5. Mute gate_DFF_hold on fibonacci_8bit via LoopgateEngine.setWeights -> loses state on clk=0.
const fib = golden.circuits.fibonacci_8bit.circuit;
const fibCase = golden.circuits.fibonacci_8bit.cases[0];
const dffState = {{}};
for (const [k, v] of Object.entries(fibCase.initial_dff_state)) dffState[Number(k)] = v;
const hFib = encodeCircuit(fib, [], {{ clkPulse: 0, dffState }});
const engine = await LoopgateEngine.create(baseWeights, '', {{ preferWebGPU: false }});
engine.setWeights(buildAblatedWeights(baseWeights, ['gate_DFF_hold']));
const fibMuted = await runClockedCycles(engine, hFib, fib, 5, {{ settleSteps: fibCase.settle_steps, forceJS: true }});
const fibMutedLast = decodeOutputs(fibMuted.states[fibMuted.states.length - 1], fib);

// 6. Restore weights on engine -> exact parity returns.
engine.setWeights(baseWeights);
const fibRestored = await runClockedCycles(engine, hFib, fib, 5, {{ settleSteps: fibCase.settle_steps, forceJS: true }});
const fibRestoredLast = decodeOutputs(fibRestored.states[fibRestored.states.length - 1], fib);

console.log(JSON.stringify({{
  totalConst: WEIGHT_SPACE_TOTAL_NNZ,
  sumCatalogNnz,
  allMutedAblatedNnz: allMuted.ablatedNnz,
  allMutedActiveNnz: allMuted.activeNnz,
  remainingNonzero,
  perPrimActual,
  cleanAdderOut,
  xorMutedAdderOut,
  scratchPeak,
  fibMutedLast,
  fibRestoredLast,
  fibExpected5: fibCase.rows[5].outputs,
}}));
"""
    proc = subprocess.run(
        [node, "--input-type=module"],
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node ablation test failed:\n{proc.stderr}"
    got = json.loads(proc.stdout)

    assert got["totalConst"] == 146
    assert got["sumCatalogNnz"] == 146
    assert got["allMutedAblatedNnz"] == 146
    assert got["allMutedActiveNnz"] == 0
    assert got["remainingNonzero"] == 80  # 40 in w_embed + 40 in w_out

    expected_per_prim = {
        "head0_fanin_a": 16,
        "head1_fanin_b": 16,
        "wipe_scratch_a": 4,
        "wipe_scratch_b": 4,
        "clear_val": 4,
        "gate_INPUT": 8,
        "gate_CONST1": 6,
        "gate_NOT": 8,
        "gate_AND": 10,
        "gate_OR": 10,
        "gate_NAND": 10,
        "gate_NOR": 10,
        "gate_XOR_or": 10,
        "gate_XOR_and": 10,
        "gate_DFF_hold": 10,
        "gate_DFF_capture": 10,
    }
    assert got["perPrimActual"] == expected_per_prim

    # 15 + 15 = 30 -> [0, 1, 1, 1, 1] (sum0=0, sum1..3=1, cout=1)
    assert got["cleanAdderOut"] == [0, 1, 1, 1, 1]
    # Muting gate_XOR_and turns 1 XOR 1 -> 1 (sum0 flips from 0 to 1)
    assert got["xorMutedAdderOut"][0] == 1
    assert got["xorMutedAdderOut"] != got["cleanAdderOut"]

    # Muting wipe_scratch_a causes residual scratch to accumulate well above 1.0
    assert got["scratchPeak"] > 1.5

    # Muting gate_DFF_hold wipes DFFs during settle ticks (collapses to all zeros)
    assert got["fibMutedLast"] == [0] * len(got["fibExpected5"])
    # Restoring weights recovers exact Fibonacci state at cycle 5
    assert got["fibRestoredLast"] == got["fibExpected5"]

    # Verify HTML & JS include Weight-Space ISA UI hooks
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    for hook in ("isa-list", "ablation-presets", "btn-isa-restore", "isa-active-count", "tour-bar", "btn-share-link", "btn-tour-dismiss", "stage-ablation-banner", "btn-stage-restore"):
        assert hook in html, f"Missing Weight-Space ISA UI hook: {hook}"
