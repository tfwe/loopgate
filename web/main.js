// Interactive single-page visualizer controller for loopgate.
// Plain ES module, zero build step, reads artifacts/weights.bin + model_meta.json
// + golden_trace.json directly from a static HTTP server.

import {
  CH_CLK_PULSE,
  CH_SCRATCH_A,
  CH_SCRATCH_B,
  CH_VAL,
  D_MODEL,
  N_HEADS,
  LoopgateEngine,
  WEIGHT_SPACE_ISA,
  WEIGHT_SPACE_TOTAL_NNZ,
  buildAblatedWeights,
  decodeNodes,
  encodeCircuit,
  extractNodeVals,
  loadArtifacts,
  maxAbsScratch,
  oracleClockStep,
  oracleCombinationalTrace,
  oracleInitState,
  oracleTick,
  runClockedCycles,
  setCircuitInputs,
  setClkPulse,
} from './engine.js';
import { CUSTOM_PRESETS, LogicCompileError, compileLogicDSL } from './compiler.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const OP_NAMES = ['ADD', 'AND', 'OR', 'XOR'];
const CIRCUIT_TITLES = {
  rule110_24: 'Rule 110 (24-cell periodic ring)',
  fibonacci_8bit: '8-bit Fibonacci State Machine (0 → 233)',
  custom: 'Custom Logic Compiler (Same 33.4 KB Weights)',
  adder_4bit: '4-bit Ripple-Carry Adder',
  alu_4bit: '4-bit ALU (ADD / AND / OR / XOR)',
  shift_register_4bit: '4-bit Clocked Shift Register',
};

const CIRCUIT_SUBTITLES = {
  rule110_24: 'Same frozen 33.4 KB weights. Click row 0 cells to flip initial seeds, scrub generations, or drag σ to melt the spacetime diagram.',
  fibonacci_8bit: 'Clocked 8-bit adder + A/B DFF registers executing A←B, B←(A+B) mod 256 on the exact same unmodified transformer.',
  custom: 'Edit boolean or sequential equations below and compile straight into tokens for the same frozen 8,352-weight block.',
  adder_4bit: 'Hover or click any gate node to inspect its 7-bit bipolar address and live attention routing arcs.',
  alu_4bit: 'Hover or click any gate node to inspect its 7-bit bipolar address and live attention routing arcs.',
  shift_register_4bit: 'Use Settle (clk=0) and Clock Pulse (clk=1) to watch all 4 DFFs hold and latch simultaneously.',
};

const R110_GENS = 28;
const R110_CELLS = 24;
const FIB_CYCLES = 13;

function denseEtherSeed() {
  const mask = 0xA6D35B;
  const out = {};
  for (let i = 0; i < R110_CELLS; i += 1) {
    if ((mask >>> i) & 1) out[i] = 1;
  }
  return out;
}

const R110_PRESETS = [
  { key: 'classic', label: 'Classic Seed', seed: () => ({ 23: 1 }) },
  { key: 'twin', label: 'Twin Gliders', seed: () => ({ 11: 1, 23: 1 }) },
  { key: 'ether', label: 'Dense Ether', seed: denseEtherSeed },
  { key: 'clear', label: 'Clear', seed: () => ({}) },
];

const state = {
  artifacts: null,
  engine: null,
  circuitKey: 'rule110_24',
  r110View: 'fractal', // 'fractal' | 'graph'
  r110SeedKey: 'classic',
  r110Seed: { 23: 1 },

  inputs: [],
  noiseSigma: 0.0,
  noiseSeed: 1337,
  fp16Sim: false,
  mutedPrimitives: new Set(),
  ablatedNnz: 0,
  forceJS: false,
  currentStep: 0,
  playing: false,
  playTimer: null,
  hoveredNodeId: null,
  hoveredGen: null,
  selectedNodeId: null,
  selectedGen: null,

  // Active combinational run or clocked timeline
  trace: [],          // Float32Array[] of length T+1
  attnTrace: [],      // Float32Array[] of length T
  stepMargins: [],    // { minMargin, nodeMargins }[] of length T
  oracleTrace: [],    // number[][] of length T+1
  stepMeta: [],       // { label, clk }[] of length T+1
  minTauMargin: 1.5,
  computeMs: 0.0,
  lastBackend: 'init',
  runId: 0,
  sigmaRafPending: false,

  // Shift register action history
  srHistory: [],

  // Custom DSL state
  customPresetKey: CUSTOM_PRESETS[0].key,
  customSource: CUSTOM_PRESETS[0].source,
  customCompiled: null, // { circuit, initialDffState }
  customInputs: [],
  customCycles: 12,
  customError: null,

  layout: null,
};

const dom = {};

function $(id) {
  return document.getElementById(id);
}

function cacheDom() {
  [
    'tel-params', 'tel-backend', 'tel-step', 'tel-time', 'tel-oracle',
    'circuit-meta', 'circuit-selector', 'custom-editor-box', 'custom-preset-row',
    'custom-dsl-input', 'btn-compile-dsl', 'btn-custom-step', 'custom-compile-status',
    'preset-row', 'input-controls',
    'clock-controls', 'btn-clock-pulse', 'btn-settle-tick', 'btn-sr-reset',
    'btn-sr-golden', 'clock-status', 'output-bus',
    'playback-phase', 'step-slider', 'step-slider-val', 'btn-step-reset',
    'btn-step-prev', 'btn-play', 'btn-step-next', 'step-delta', 'step-scratch',
    'noise-reseed', 'noise-seed-val', 'noise-sigma', 'noise-sigma-val',
    'fp16-toggle', 'margin-value', 'margin-bar-fill', 'margin-meter', 'mismatch-banner',
    'tour-bar', 'btn-share-link', 'btn-tour-dismiss',
    'stage-ablation-banner', 'stage-ablation-text', 'btn-stage-restore',
    'isa-active-count', 'btn-isa-restore', 'ablation-presets', 'ablation-note', 'isa-list',
    'stage-circuit-name', 'stage-subtitle', 'view-mode-switch', 'backend-switch',
    'fallback-note', 'fib-tape',
    'circuit-svg', 'layer-clock', 'layer-wires', 'layer-attn', 'layer-nodes',
    'loading-overlay', 'inspector-empty', 'inspector-detail',
    'insp-name', 'insp-type-id', 'insp-addr', 'insp-val', 'insp-scratch',
    'insp-margin', 'insp-attn-top',
  ].forEach((id) => {
    dom[id] = $(id);
  });
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function activeCircuit() {
  if (state.circuitKey === 'custom') {
    return state.customCompiled ? state.customCompiled.circuit : null;
  }
  return state.artifacts.golden.circuits[state.circuitKey].circuit;
}

function activeCases() {
  if (state.circuitKey === 'custom') return [];
  return state.artifacts.golden.circuits[state.circuitKey].cases || [];
}

function bitsToInt(bits) {
  let out = 0;
  for (let i = 0; i < bits.length; i += 1) {
    out |= (bits[i] ? 1 : 0) << i;
  }
  return out;
}

function intToBits(val, width) {
  const bits = new Array(width);
  for (let i = 0; i < width; i += 1) {
    bits[i] = (val >>> i) & 1;
  }
  return bits;
}

function bipolarAddressString(nodeId) {
  const parts = [];
  for (let bit = 0; bit < 7; bit += 1) {
    parts.push(((nodeId >>> bit) & 1) ? '+1' : '-1');
  }
  return `[${parts.join(', ')}]`;
}

// ---------------------------------------------------------------------------
// Deterministic SVG layout engine
// ---------------------------------------------------------------------------

function computeDepths(circuit) {
  const depths = new Map();
  function depthOf(id) {
    if (depths.has(id)) return depths.get(id);
    const node = circuit.nodes[id];
    if (
      node.gate_type === 'INPUT' ||
      node.gate_type === 'CONST0' ||
      node.gate_type === 'CONST1' ||
      node.gate_type === 'DFF'
    ) {
      depths.set(id, 0);
      return 0;
    }
    const deps = [];
    if (node.fanin_a !== null && node.fanin_a !== undefined) deps.push(depthOf(node.fanin_a));
    if (node.fanin_b !== null && node.fanin_b !== undefined) deps.push(depthOf(node.fanin_b));
    const d = 1 + (deps.length ? Math.max(...deps) : 0);
    depths.set(id, d);
    return d;
  }
  for (const n of circuit.nodes) depthOf(n.id);
  return depths;
}

function computeLayout(circuit) {
  const positions = new Map();

  if (circuit.name === 'shift_register_4bit') {
    const viewW = 1040;
    const viewH = 380;
    const nodeW = 122;
    const nodeH = 66;
    const startX = 135;
    const stepX = 192;
    const y = 165;
    circuit.nodes.forEach((node, idx) => {
      positions.set(node.id, { x: startX + idx * stepX, y });
    });
    return { viewW, viewH, nodeW, nodeH, fontSize: 12, subSize: 10.5, positions, isShiftReg: true };
  }

  const depths = computeDepths(circuit);
  const maxDepth = Math.max(...depths.values(), 1);
  const layers = Array.from({ length: maxDepth + 1 }, () => []);
  for (const node of circuit.nodes) {
    layers[depths.get(node.id)].push(node);
  }
  for (const layer of layers) {
    layer.sort((a, b) => a.id - b.id);
  }

  const maxLayerSize = Math.max(...layers.map((l) => l.length), 1);
  const isVeryDense = circuit.num_nodes > 80;
  const isDense = circuit.num_nodes > 40;
  const viewW = isVeryDense ? 1160 : isDense ? 1240 : 1160;
  const viewH = isVeryDense
    ? Math.max(760, maxLayerSize * 23 + 80)
    : isDense
      ? Math.max(620, maxLayerSize * 44 + 90)
      : 540;
  const padX = isVeryDense ? 66 : isDense ? 54 : 68;
  const padY = isVeryDense ? 32 : isDense ? 42 : 52;
  const usableW = viewW - padX * 2;
  const usableH = viewH - padY * 2;

  const nodeW = isVeryDense ? 64 : isDense ? 66 : 78;
  const nodeH = isVeryDense ? 19 : isDense ? 30 : 38;

  for (let d = 0; d <= maxDepth; d += 1) {
    const layer = layers[d];
    const x = maxDepth === 0 ? viewW / 2 : padX + (d / maxDepth) * usableW;
    const count = layer.length;
    for (let i = 0; i < count; i += 1) {
      const frac = count === 1 ? 0.5 : i / (count - 1);
      const y = padY + frac * usableH;
      positions.set(layer[i].id, { x, y });
    }
  }

  return {
    viewW,
    viewH,
    nodeW,
    nodeH,
    fontSize: isVeryDense ? 8.2 : isDense ? 9.5 : 10.5,
    subSize: isVeryDense ? 7.0 : isDense ? 8.2 : 9.2,
    positions,
    isShiftReg: false,
  };
}

// ---------------------------------------------------------------------------
// Color ramp for continuous activation val in [0, 1]
// ---------------------------------------------------------------------------

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a, b, t) {
  return Math.round(a + (b - a) * t);
}

function activationStyle(val, isMismatch) {
  const v = clamp01(val);
  let r;
  let g;
  let b;
  if (v <= 0.5) {
    const t = v / 0.5;
    r = lerp(241, 253, t);
    g = lerp(243, 230, t);
    b = lerp(245, 138, t);
  } else {
    const t = (v - 0.5) / 0.5;
    r = lerp(253, 29, t);
    g = lerp(230, 78, t);
    b = lerp(138, 216, t);
  }
  const fill = `rgb(${r}, ${g}, ${b})`;
  const text = v >= 0.72 ? '#FFFFFF' : '#18181B';
  const sub = v >= 0.72 ? '#DBEAFE' : '#52525B';
  let stroke = v >= 0.72 ? '#1E40AF' : v >= 0.2 && v <= 0.8 ? '#D97706' : '#B6B3AA';
  if (isMismatch) stroke = '#B91C1C';
  return { fill, text, sub, stroke };
}

// ---------------------------------------------------------------------------
// Oracle helpers for clocked machines
// ---------------------------------------------------------------------------

function buildClockedOracleTrace(circuit, inputs, initialDffState, numCycles, settleSteps) {
  let bits = oracleInitState(circuit, inputs, initialDffState);
  const trace = [bits.slice()];
  const effSettle = Math.max(1, settleSteps);
  for (let c = 0; c < numCycles; c += 1) {
    for (let s = 0; s < effSettle; s += 1) {
      bits = oracleTick(circuit, bits);
    }
    bits = oracleClockStep(circuit, bits);
    trace.push(bits.slice());
  }
  return trace;
}

// ---------------------------------------------------------------------------
// Simulation runners
// ---------------------------------------------------------------------------

async function runSimulation() {
  if (!state.artifacts || !state.engine) return;
  const circuit = activeCircuit();
  if (!circuit) return;

  if (state.circuitKey === 'shift_register_4bit') {
    await replayShiftRegister();
    return;
  }

  const runId = ++state.runId;

  if (state.circuitKey === 'rule110_24') {
    const settleSteps = Math.max(circuit.combinational_depth, 1);
    const h0 = encodeCircuit(circuit, [], { clkPulse: 0, dffState: state.r110Seed });
    const oracleTrace = buildClockedOracleTrace(circuit, [], state.r110Seed, R110_GENS, settleSteps);
    const res = await runClockedCycles(state.engine, h0, circuit, R110_GENS, {
      settleSteps,
      noiseSigma: state.noiseSigma,
      noiseSeed: state.noiseSeed,
      fp16Sim: state.fp16Sim,
      forceJS: state.forceJS,
    });
    if (runId !== state.runId) return;

    state.trace = res.states;
    state.attnTrace = res.captureAttn;
    state.stepMargins = res.cycleMargins;
    state.oracleTrace = oracleTrace;
    state.stepMeta = Array.from({ length: R110_GENS + 1 }, (_, g) => ({
      label: g === 0 ? 'initial seed (gen 0)' : `gen ${g} (${settleSteps} settle + clk=1)`,
      clk: g === 0 ? 0 : 1,
    }));
    state.minTauMargin = res.minTauMargin;
    state.computeMs = res.computeMs;
    state.lastBackend = res.backend;
    if (state.currentStep > R110_GENS) state.currentStep = R110_GENS;
    renderAll();
    return;
  }

  if (state.circuitKey === 'fibonacci_8bit') {
    const dffSeed = { 8: 1 };
    const settleSteps = Math.max(circuit.combinational_depth, 1);
    const h0 = encodeCircuit(circuit, [], { clkPulse: 0, dffState: dffSeed });
    const oracleTrace = buildClockedOracleTrace(circuit, [], dffSeed, FIB_CYCLES, settleSteps);
    const res = await runClockedCycles(state.engine, h0, circuit, FIB_CYCLES, {
      settleSteps,
      noiseSigma: state.noiseSigma,
      noiseSeed: state.noiseSeed,
      fp16Sim: state.fp16Sim,
      forceJS: state.forceJS,
    });
    if (runId !== state.runId) return;

    state.trace = res.states;
    state.attnTrace = res.captureAttn;
    state.stepMargins = res.cycleMargins;
    state.oracleTrace = oracleTrace;
    state.stepMeta = Array.from({ length: FIB_CYCLES + 1 }, (_, c) => ({
      label: c === 0 ? 'init A=0, B=1' : `cycle ${c} (${settleSteps} settle + clk=1)`,
      clk: c === 0 ? 0 : 1,
    }));
    state.minTauMargin = res.minTauMargin;
    state.computeMs = res.computeMs;
    state.lastBackend = res.backend;
    if (state.currentStep > FIB_CYCLES) state.currentStep = FIB_CYCLES;
    renderAll();
    return;
  }

  if (state.circuitKey === 'custom') {
    const dffSeed = state.customCompiled.initialDffState || {};
    const isSeq = (circuit.dff_ids || []).length > 0;
    const depth = Math.max(circuit.combinational_depth, 1);
    const h0 = encodeCircuit(circuit, state.customInputs, { clkPulse: 0, dffState: dffSeed });

    if (isSeq) {
      const cycles = Math.max(1, state.customCycles);
      const oracleTrace = buildClockedOracleTrace(circuit, state.customInputs, dffSeed, cycles, depth);
      const res = await runClockedCycles(state.engine, h0, circuit, cycles, {
        settleSteps: depth,
        noiseSigma: state.noiseSigma,
        noiseSeed: state.noiseSeed,
        fp16Sim: state.fp16Sim,
        forceJS: state.forceJS,
      });
      if (runId !== state.runId) return;

      state.trace = res.states;
      state.attnTrace = res.captureAttn;
      state.stepMargins = res.cycleMargins;
      state.oracleTrace = oracleTrace;
      state.stepMeta = Array.from({ length: cycles + 1 }, (_, c) => ({
        label: c === 0 ? 'initial state' : `cycle ${c} (${depth} settle + clk=1)`,
        clk: c === 0 ? 0 : 1,
      }));
      state.minTauMargin = res.minTauMargin;
      state.computeMs = res.computeMs;
      state.lastBackend = res.backend;
      if (state.currentStep > cycles) state.currentStep = cycles;
      renderAll();
      return;
    }

    const oracleTrace = oracleCombinationalTrace(circuit, state.customInputs, depth);
    const res = await state.engine.runSteps(h0, circuit.num_nodes, depth, {
      noiseSigma: state.noiseSigma,
      noiseSeed: state.noiseSeed,
      fp16Sim: state.fp16Sim,
      forceJS: state.forceJS,
    });
    if (runId !== state.runId) return;

    state.trace = res.trace;
    state.attnTrace = res.attnTrace;
    state.stepMargins = res.stepMargins;
    state.oracleTrace = oracleTrace;
    state.stepMeta = Array.from({ length: depth + 1 }, (_, t) => ({
      label: t === 0 ? 'initial input state' : `loop step ${t} (clk=0)`,
      clk: 0,
    }));
    state.minTauMargin = res.minTauMargin;
    state.computeMs = res.computeMs;
    state.lastBackend = res.backend;
    if (state.currentStep > depth) state.currentStep = depth;
    renderAll();
    return;
  }

  // Canonical combinational circuits (adder_4bit, alu_4bit)
  const depth = Math.max(circuit.combinational_depth, 1);
  const h0 = encodeCircuit(circuit, state.inputs, { clkPulse: 0 });
  const oracleTrace = oracleCombinationalTrace(circuit, state.inputs, depth);

  const res = await state.engine.runSteps(h0, circuit.num_nodes, depth, {
    noiseSigma: state.noiseSigma,
    noiseSeed: state.noiseSeed,
    fp16Sim: state.fp16Sim,
    forceJS: state.forceJS,
  });

  if (runId !== state.runId) return;

  state.trace = res.trace;
  state.attnTrace = res.attnTrace;
  state.stepMargins = res.stepMargins;
  state.oracleTrace = oracleTrace;
  state.stepMeta = Array.from({ length: depth + 1 }, (_, t) => ({
    label: t === 0 ? 'initial input state' : `loop step ${t} (clk=0)`,
    clk: 0,
  }));
  state.minTauMargin = res.minTauMargin;
  state.computeMs = res.computeMs;
  state.lastBackend = res.backend;

  if (state.currentStep > depth) state.currentStep = depth;
  renderAll();
}

async function replayShiftRegister() {
  if (!state.artifacts || !state.engine) return;
  const runId = ++state.runId;
  const historySnapshot = state.srHistory.slice();
  const noiseSigma = state.noiseSigma;
  const noiseSeed = state.noiseSeed;
  const fp16Sim = state.fp16Sim;
  const forceJS = state.forceJS;

  const circuit = activeCircuit();
  let h = encodeCircuit(circuit, [state.inputs[0] || 0], { clkPulse: 0 });
  let oracle = oracleInitState(circuit, [state.inputs[0] || 0]);

  const trace = [new Float32Array(h)];
  const attnTrace = [];
  const stepMargins = [];
  const oracleTrace = [oracle.slice()];
  const stepMeta = [{ label: 'reset (clk=0)', clk: 0 }];

  let minMargin = Number.POSITIVE_INFINITY;
  let totalMs = 0.0;
  let backend = state.engine.webgpuAvailable && !forceJS ? 'webgpu-f32' : 'js-f32';

  for (let idx = 0; idx < historySnapshot.length; idx += 1) {
    const action = historySnapshot[idx];
    const clk = action.kind === 'capture' ? 1 : 0;
    h = setCircuitInputs(h, circuit, [action.serialIn]);
    h = setClkPulse(h, circuit.num_nodes, clk);
    oracle[circuit.input_ids[0]] = action.serialIn ? 1 : 0;

    const res = await state.engine.runSteps(h, circuit.num_nodes, 1, {
      noiseSigma,
      noiseSeed,
      fp16Sim,
      forceJS,
    });

    if (runId !== state.runId) return;

    h = setClkPulse(res.trace[1], circuit.num_nodes, 0);
    oracle = action.kind === 'capture' ? oracleClockStep(circuit, oracle) : oracleTick(circuit, oracle);

    trace.push(new Float32Array(res.trace[1]));
    attnTrace.push(res.attnTrace[0]);
    stepMargins.push(res.stepMargins[0]);
    oracleTrace.push(oracle.slice());
    stepMeta.push({
      label: action.kind === 'capture'
        ? `capture #${idx + 1} (in=${action.serialIn}, clk=1)`
        : `settle #${idx + 1} (in=${action.serialIn}, clk=0)`,
      clk,
    });

    if (res.minTauMargin < minMargin) minMargin = res.minTauMargin;
    totalMs += res.computeMs;
    backend = res.backend;
  }

  if (runId !== state.runId) return;

  state.trace = trace;
  state.attnTrace = attnTrace;
  state.stepMargins = stepMargins;
  state.oracleTrace = oracleTrace;
  state.stepMeta = stepMeta;
  state.minTauMargin = Number.isFinite(minMargin) ? minMargin : 1.5;
  state.computeMs = totalMs;
  state.lastBackend = backend;
  state.currentStep = trace.length - 1;
  renderAll();
}

function stopPlayback() {
  state.playing = false;
  if (state.playTimer !== null) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  dom['btn-play'].textContent = 'Play';
}

function togglePlayback() {
  if (state.playing) {
    stopPlayback();
    return;
  }
  const maxStep = Math.max(state.trace.length - 1, 0);
  if (maxStep === 0) return;
  if (state.currentStep >= maxStep) {
    state.currentStep = 0;
  }
  state.playing = true;
  dom['btn-play'].textContent = 'Pause';
  renderAll();
  const intervalMs = state.circuitKey === 'rule110_24' && state.r110View === 'fractal'
    ? 120
    : state.circuitKey === 'fibonacci_8bit'
      ? 260
      : 420;
  state.playTimer = setInterval(() => {
    const end = Math.max(state.trace.length - 1, 0);
    if (state.currentStep >= end) {
      stopPlayback();
      return;
    }
    state.currentStep += 1;
    renderAll();
  }, intervalMs);
}

// ---------------------------------------------------------------------------
// Custom DSL compilation
// ---------------------------------------------------------------------------

function compileCustomSource({ jumpToEnd = true } = {}) {
  const src = dom['custom-dsl-input'].value;
  state.customSource = src;
  try {
    const compiled = compileLogicDSL(src, { name: 'custom_circuit' });
    state.customCompiled = compiled;
    state.customError = null;
    const c = compiled.circuit;
    const isSeq = (c.dff_ids || []).length > 0;
    // Preserve matching input length or initialize sensible defaults.
    if (state.customInputs.length !== c.input_ids.length) {
      state.customInputs = c.input_ids.map((_, i) => (i % 2 === 0 ? 1 : 0));
    }
    state.customCycles = isSeq ? Math.max(state.customCycles || 12, 12) : 0;
    dom['custom-compile-status'].className = 'compile-status mono ok';
    dom['custom-compile-status'].textContent = `${c.num_nodes} / 128 nodes · depth ${c.combinational_depth}`;
    dom['btn-custom-step'].classList.toggle('hidden', !isSeq);
    state.layout = computeLayout(c);
    dom['circuit-svg'].setAttribute('viewBox', `0 0 ${state.layout.viewW} ${state.layout.viewH}`);
    state.currentStep = jumpToEnd ? (isSeq ? state.customCycles : Math.max(c.combinational_depth, 1)) : 0;
    buildInputControlsUI();
    runSimulation();
  } catch (err) {
    const msg = err instanceof LogicCompileError || err instanceof Error ? err.message : String(err);
    state.customError = msg;
    dom['custom-compile-status'].className = 'compile-status mono err';
    dom['custom-compile-status'].textContent = msg;
  }
}

function buildCustomPresetsUI() {
  const row = dom['custom-preset-row'];
  row.innerHTML = '';
  CUSTOM_PRESETS.forEach((preset) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `chip${state.customPresetKey === preset.key ? ' active' : ''}`;
    btn.textContent = preset.label;
    btn.addEventListener('click', () => {
      stopPlayback();
      state.customPresetKey = preset.key;
      state.customInputs = [];
      state.customCycles = 12;
      dom['custom-dsl-input'].value = preset.source;
      buildCustomPresetsUI();
      compileCustomSource({ jumpToEnd: true });
    });
    row.appendChild(btn);
  });
}

// ---------------------------------------------------------------------------
// Circuit switching & presets
// ---------------------------------------------------------------------------

function loadCircuit(circuitKey, { jumpToEnd = false } = {}) {
  stopPlayback();
  state.circuitKey = circuitKey;
  state.hoveredNodeId = null;
  state.hoveredGen = null;
  state.selectedNodeId = null;
  state.selectedGen = null;
  state.srHistory = [];

  dom['custom-editor-box'].classList.toggle('hidden', circuitKey !== 'custom');
  dom['view-mode-switch'].classList.toggle('hidden', circuitKey !== 'rule110_24');
  dom['fib-tape'].classList.toggle('hidden', circuitKey !== 'fibonacci_8bit');

  if (circuitKey === 'custom') {
    dom['custom-dsl-input'].value = state.customSource;
    buildCustomPresetsUI();
    dom['preset-row'].innerHTML = '';
    dom['clock-controls'].classList.add('hidden');
    compileCustomSource({ jumpToEnd: true });
    return;
  }

  const circuit = activeCircuit();
  const cases = activeCases();

  if (circuitKey === 'shift_register_4bit') {
    state.inputs = [1];
    state.srHistory = [
      { kind: 'settle', serialIn: 1 },
      { kind: 'capture', serialIn: 1 },
    ];
    state.currentStep = 2;
  } else if (circuitKey === 'rule110_24') {
    state.inputs = [];
    state.currentStep = jumpToEnd ? R110_GENS : 0;
  } else if (circuitKey === 'fibonacci_8bit') {
    state.inputs = [];
    state.currentStep = jumpToEnd ? FIB_CYCLES : 0;
  } else {
    state.inputs = cases[0].inputs.slice();
    state.currentStep = jumpToEnd ? circuit.combinational_depth : 0;
  }

  state.layout = computeLayout(circuit);
  updateSvgViewBox();
  buildPresetsUI();
  buildInputControlsUI();
  runSimulation();
}

function updateSvgViewBox() {
  if (state.circuitKey === 'rule110_24' && state.r110View === 'fractal') {
    dom['circuit-svg'].setAttribute('viewBox', '0 0 980 560');
  } else if (state.layout) {
    dom['circuit-svg'].setAttribute('viewBox', `0 0 ${state.layout.viewW} ${state.layout.viewH}`);
  }
}

function buildPresetsUI() {
  const row = dom['preset-row'];
  row.innerHTML = '';

  if (state.circuitKey === 'custom') {
    return;
  }

  if (state.circuitKey === 'rule110_24') {
    R110_PRESETS.forEach((p) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `chip${state.r110SeedKey === p.key ? ' active' : ''}`;
      btn.textContent = p.label;
      btn.addEventListener('click', () => {
        stopPlayback();
        state.r110SeedKey = p.key;
        state.r110Seed = p.seed();
        state.currentStep = R110_GENS;
        buildPresetsUI();
        buildInputControlsUI();
        runSimulation();
      });
      row.appendChild(btn);
    });
    return;
  }

  if (state.circuitKey === 'fibonacci_8bit') {
    const note = document.createElement('span');
    note.className = 'muted mono';
    note.style.fontSize = '10.5px';
    note.textContent = 'Seed: A=0, B=1 → F0..F13 = 0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233';
    row.appendChild(note);
    return;
  }

  if (state.circuitKey === 'shift_register_4bit') {
    const note = document.createElement('span');
    note.className = 'muted mono';
    note.style.fontSize = '10.5px';
    note.textContent = 'Golden stream: [1, 0, 1, 1, 0, 1] (settle clk=0, then capture clk=1)';
    row.appendChild(note);
    return;
  }

  const cases = activeCases();
  cases.forEach((c) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chip';
    if (c.meta && c.meta.op_name) {
      btn.textContent = `${c.meta.op_name} ${c.meta.a},${c.meta.b}`;
    } else if (c.meta && c.meta.a !== undefined) {
      btn.textContent = `${c.meta.a}+${c.meta.b}${c.meta.cin ? '+1' : ''}`;
    } else {
      btn.textContent = c.label;
    }
    const isMatch = c.inputs.every((v, i) => v === state.inputs[i]);
    if (isMatch) btn.classList.add('active');
    btn.addEventListener('click', () => {
      stopPlayback();
      state.inputs = c.inputs.slice();
      state.currentStep = activeCircuit().combinational_depth;
      buildPresetsUI();
      buildInputControlsUI();
      runSimulation();
    });
    row.appendChild(btn);
  });
}

function makeBitButton(label, bitVal, onClick) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = `bit-btn${bitVal ? ' on' : ''}`;
  btn.innerHTML = `<span class="bit-name">${label}</span><span class="bit-val">${bitVal ? 1 : 0}</span>`;
  btn.addEventListener('click', onClick);
  return btn;
}

function buildInputControlsUI() {
  const container = dom['input-controls'];
  container.innerHTML = '';

  const isSR = state.circuitKey === 'shift_register_4bit';
  dom['clock-controls'].classList.toggle('hidden', !isSR);

  if (state.circuitKey === 'rule110_24') {
    const grp = document.createElement('div');
    grp.className = 'input-group';
    const activeCount = Object.values(state.r110Seed).filter(Boolean).length;
    grp.innerHTML = `<div class="input-group-label"><strong>Rule 110</strong><span>${activeCount} live seed cell${activeCount === 1 ? '' : 's'}</span></div>`;
    const note = document.createElement('span');
    note.className = 'mono muted';
    note.style.fontSize = '10px';
    note.textContent = 'periodic ring · 24 DFFs · 96 gates';
    grp.appendChild(note);
    container.appendChild(grp);
    return;
  }

  if (state.circuitKey === 'fibonacci_8bit') {
    const circuit = activeCircuit();
    const t = Math.min(Math.max(state.currentStep, 0), Math.max(state.trace.length - 1, 0));
    const hCur = state.trace[t];
    const decoded = hCur ? decodeNodes(hCur, circuit.num_nodes, 0.5) : new Array(circuit.num_nodes).fill(0);
    const aBits = decoded.slice(0, 8);
    const bBits = decoded.slice(8, 16);
    const aVal = bitsToInt(aBits);
    const bVal = bitsToInt(bBits);

    const grpA = document.createElement('div');
    grpA.className = 'input-group';
    grpA.innerHTML = `<div class="input-group-label"><strong>Reg A (F<sub>${t}</sub>)</strong><span>${aVal} (0x${aVal.toString(16).toUpperCase().padStart(2, '0')})</span></div>`;
    const bitsA = document.createElement('span');
    bitsA.className = 'mono';
    bitsA.style.fontSize = '11px';
    bitsA.textContent = aBits.slice().reverse().join('');
    grpA.appendChild(bitsA);
    container.appendChild(grpA);

    const grpB = document.createElement('div');
    grpB.className = 'input-group';
    grpB.innerHTML = `<div class="input-group-label"><strong>Reg B (F<sub>${t + 1}</sub>)</strong><span>${bVal} (0x${bVal.toString(16).toUpperCase().padStart(2, '0')})</span></div>`;
    const bitsB = document.createElement('span');
    bitsB.className = 'mono';
    bitsB.style.fontSize = '11px';
    bitsB.textContent = bBits.slice().reverse().join('');
    grpB.appendChild(bitsB);
    container.appendChild(grpB);
    return;
  }

  if (state.circuitKey === 'custom') {
    const circuit = activeCircuit();
    if (!circuit || circuit.input_ids.length === 0) return;
    const grp = document.createElement('div');
    grp.className = 'input-group';
    grp.style.flexWrap = 'wrap';
    grp.innerHTML = '<div class="input-group-label"><strong>Inputs</strong><span>toggle bits</span></div>';
    const row = document.createElement('div');
    row.className = 'bit-row';
    row.style.flexWrap = 'wrap';
    circuit.input_ids.forEach((nid, idx) => {
      const node = circuit.nodes[nid];
      row.appendChild(
        makeBitButton(node.name, state.customInputs[idx], () => {
          stopPlayback();
          state.customInputs[idx] = state.customInputs[idx] ? 0 : 1;
          const isSeq = (circuit.dff_ids || []).length > 0;
          state.currentStep = isSeq ? state.customCycles : Math.max(circuit.combinational_depth, 1);
          buildInputControlsUI();
          runSimulation();
        })
      );
    });
    grp.appendChild(row);
    container.appendChild(grp);
    return;
  }

  if (state.circuitKey === 'shift_register_4bit') {
    const grp = document.createElement('div');
    grp.className = 'input-group';
    grp.innerHTML = `<div class="input-group-label"><strong>serial_in</strong><span>${state.inputs[0] ? 'HIGH (1)' : 'LOW (0)'}</span></div>`;
    const row = document.createElement('div');
    row.className = 'bit-row';
    row.appendChild(
      makeBitButton('D', state.inputs[0], () => {
        state.inputs[0] = state.inputs[0] ? 0 : 1;
        buildInputControlsUI();
        dom['clock-status'].textContent = `serial_in = ${state.inputs[0]} (ready for settle/clock edge)`;
      })
    );
    grp.appendChild(row);
    container.appendChild(grp);
    return;
  }

  // Operand A & B for 4-bit adder / ALU
  const aBits = state.inputs.slice(0, 4);
  const bBits = state.inputs.slice(4, 8);
  const aDec = bitsToInt(aBits);
  const bDec = bitsToInt(bBits);

  const grpA = document.createElement('div');
  grpA.className = 'input-group';
  grpA.innerHTML = `<div class="input-group-label"><strong>A [3:0]</strong><span>${aDec} (0x${aDec.toString(16).toUpperCase()})</span></div>`;
  const rowA = document.createElement('div');
  rowA.className = 'bit-row';
  for (let i = 3; i >= 0; i -= 1) {
    rowA.appendChild(
      makeBitButton(`a${i}`, state.inputs[i], () => {
        stopPlayback();
        state.inputs[i] = state.inputs[i] ? 0 : 1;
        state.currentStep = activeCircuit().combinational_depth;
        buildPresetsUI();
        buildInputControlsUI();
        runSimulation();
      })
    );
  }
  grpA.appendChild(rowA);
  container.appendChild(grpA);

  const grpB = document.createElement('div');
  grpB.className = 'input-group';
  grpB.innerHTML = `<div class="input-group-label"><strong>B [3:0]</strong><span>${bDec} (0x${bDec.toString(16).toUpperCase()})</span></div>`;
  const rowB = document.createElement('div');
  rowB.className = 'bit-row';
  for (let i = 3; i >= 0; i -= 1) {
    rowB.appendChild(
      makeBitButton(`b${i}`, state.inputs[4 + i], () => {
        stopPlayback();
        state.inputs[4 + i] = state.inputs[4 + i] ? 0 : 1;
        state.currentStep = activeCircuit().combinational_depth;
        buildPresetsUI();
        buildInputControlsUI();
        runSimulation();
      })
    );
  }
  grpB.appendChild(rowB);
  container.appendChild(grpB);

  if (state.circuitKey === 'adder_4bit') {
    const grpC = document.createElement('div');
    grpC.className = 'input-group';
    grpC.innerHTML = `<div class="input-group-label"><strong>Carry In</strong><span>${state.inputs[8] ? 1 : 0}</span></div>`;
    const rowC = document.createElement('div');
    rowC.className = 'bit-row';
    rowC.appendChild(
      makeBitButton('cin', state.inputs[8], () => {
        stopPlayback();
        state.inputs[8] = state.inputs[8] ? 0 : 1;
        state.currentStep = activeCircuit().combinational_depth;
        buildPresetsUI();
        buildInputControlsUI();
        runSimulation();
      })
    );
    grpC.appendChild(rowC);
    container.appendChild(grpC);
  } else {
    const op = state.inputs[8] + 2 * state.inputs[9];
    const grpOp = document.createElement('div');
    grpOp.className = 'input-group';
    grpOp.innerHTML = `<div class="input-group-label"><strong>Opcode</strong><span>${OP_NAMES[op]} (${state.inputs[9]}${state.inputs[8]})</span></div>`;
    const ops = document.createElement('div');
    ops.className = 'op-btns';
    OP_NAMES.forEach((name, idx) => {
      const ob = document.createElement('button');
      ob.type = 'button';
      ob.className = `op-btn${op === idx ? ' active' : ''}`;
      ob.textContent = name;
      ob.addEventListener('click', () => {
        stopPlayback();
        const obits = intToBits(idx, 2);
        state.inputs[8] = obits[0];
        state.inputs[9] = obits[1];
        state.currentStep = activeCircuit().combinational_depth;
        buildPresetsUI();
        buildInputControlsUI();
        runSimulation();
      });
      ops.appendChild(ob);
    });
    grpOp.appendChild(ops);
    container.appendChild(grpOp);
  }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function renderAll() {
  const circuit = activeCircuit();
  if (!state.artifacts || !circuit || state.trace.length === 0) return;

  const maxStep = state.trace.length - 1;
  const t = Math.min(Math.max(state.currentStep, 0), maxStep);
  state.currentStep = t;

  const hCur = state.trace[t];
  const hPrev = t > 0 ? state.trace[t - 1] : null;
  const oracleCur = state.oracleTrace[t] || new Array(circuit.num_nodes).fill(0);
  const decodedCur = decodeNodes(hCur, circuit.num_nodes, 0.5);
  const valsCur = extractNodeVals(hCur, circuit.num_nodes);
  const valsPrev = hPrev ? extractNodeVals(hPrev, circuit.num_nodes) : null;
  const metaCur = state.stepMeta[t] || { label: `step ${t}`, clk: 0 };

  let mismatchCount = 0;
  const mismatched = new Set();
  for (let i = 0; i < circuit.num_nodes; i += 1) {
    if (decodedCur[i] !== oracleCur[i]) {
      mismatchCount += 1;
      mismatched.add(i);
    }
  }

  let transitionCount = 0;
  if (valsPrev) {
    for (let i = 0; i < circuit.num_nodes; i += 1) {
      if (Math.abs(valsCur[i] - valsPrev[i]) > 0.25) transitionCount += 1;
    }
  }

  // Telemetry & headers
  dom['tel-params'].textContent = `${Math.max(0, WEIGHT_SPACE_TOTAL_NNZ - state.ablatedNnz)} / ${WEIGHT_SPACE_TOTAL_NNZ} ISA`;
  const backendBadge = dom['tel-backend'];
  const isGPU = state.lastBackend === 'webgpu-f32';
  backendBadge.textContent = isGPU ? 'WebGPU f32' : 'JS f32';
  backendBadge.classList.toggle('badge-gpu', isGPU);

  if (state.engine && !state.engine.webgpuAvailable) {
    dom['backend-switch'].classList.add('hidden');
    dom['fallback-note'].textContent = `JS f32 fallback: ${state.engine.fallbackReason || 'WebGPU unavailable'}`;
  }

  dom['tel-step'].textContent = `t = ${t} / ${maxStep}`;
  dom['tel-time'].textContent = `${state.computeMs.toFixed(2)} ms`;

  const oracleBadge = dom['tel-oracle'];
  if (mismatchCount === 0) {
    oracleBadge.textContent = 'Exact Match';
    oracleBadge.className = 'tel-value mono badge badge-ok';
  } else {
    oracleBadge.textContent = `${mismatchCount} Mismatch`;
    oracleBadge.className = 'tel-value mono badge badge-err';
  }

  dom['circuit-meta'].textContent = `${circuit.num_nodes} nodes · depth ${circuit.combinational_depth}`;
  dom['stage-circuit-name'].textContent = CIRCUIT_TITLES[state.circuitKey] || circuit.name;
  dom['stage-subtitle'].textContent = CIRCUIT_SUBTITLES[state.circuitKey] || '';
  dom['playback-phase'].textContent = metaCur.label;
  dom['step-slider'].max = String(maxStep);
  dom['step-slider'].value = String(t);
  dom['step-slider-val'].textContent = `${t} / ${maxStep}`;
  dom['btn-step-prev'].disabled = t <= 0;
  dom['btn-step-next'].disabled = t >= maxStep;
  dom['step-delta'].textContent = `${transitionCount} gate${transitionCount === 1 ? '' : 's'}`;
  dom['step-scratch'].textContent = maxAbsScratch(hCur, circuit.num_nodes).toFixed(4);

  if (state.circuitKey === 'shift_register_4bit') {
    dom['clock-status'].textContent = metaCur.clk
      ? 'clk_pulse = 1 (DFFs latched fanin_a)'
      : 'clk_pulse = 0 (DFFs hold state)';
  }

  if (state.circuitKey === 'fibonacci_8bit') {
    buildInputControlsUI();
    renderFibTape(circuit, t);
  }

  dom['circuit-selector'].querySelectorAll('.seg-btn').forEach((btn) => {
    const active = btn.dataset.circuit === state.circuitKey;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });

  if (state.circuitKey === 'rule110_24') {
    dom['view-mode-switch'].querySelectorAll('.mini-seg').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === state.r110View);
    });
  }

  // Noise & tau(z) snapping margin panel
  dom['noise-sigma-val'].textContent = state.noiseSigma.toFixed(3);
  dom['noise-seed-val'].textContent = String(state.noiseSeed);
  const stepMarginObj = t > 0 ? state.stepMargins[t - 1] : state.stepMargins[0];
  const shownMargin = stepMarginObj ? stepMarginObj.minMargin : state.minTauMargin;
  dom['margin-value'].textContent = `${shownMargin >= 0 ? '+' : ''}${shownMargin.toFixed(3)}`;
  const pct = Math.max(0, Math.min(100, ((shownMargin + 1.5) / 3.5) * 100));
  const fill = dom['margin-bar-fill'];
  fill.style.width = `${pct.toFixed(1)}%`;
  fill.style.background = shownMargin <= 0 ? '#B91C1C' : shownMargin < 0.5 ? '#D97706' : '#15803D';
  dom['margin-meter'].setAttribute('aria-valuenow', shownMargin.toFixed(3));

  const banner = dom['mismatch-banner'];
  if (mismatchCount > 0) {
    banner.className = 'mismatch-banner err';
    banner.textContent = `Circuit collapsed: ${mismatchCount} / ${circuit.num_nodes} gates disagree with oracle at t=${t}.`;
  } else if (shownMargin <= 0.15) {
    banner.className = 'mismatch-banner warn';
    banner.textContent = `Inside τ(z) danger band (margin ${shownMargin.toFixed(3)}) — 0 mismatches at t=${t}, collapse imminent.`;
  } else {
    banner.className = 'mismatch-banner ok';
    banner.textContent = `Exact match against digital logic oracle (0 / ${circuit.num_nodes} mismatched gates).`;
  }

  renderOutputBus(circuit, decodedCur, oracleCur);

  updateSvgViewBox();
  if (state.circuitKey === 'rule110_24' && state.r110View === 'fractal') {
    renderRule110Fractal(circuit, t);
  } else {
    renderCircuitSvg(circuit, valsCur, valsPrev, oracleCur, decodedCur, mismatched, metaCur.clk);
  }

  renderInspector(circuit, hCur, valsCur, oracleCur, decodedCur);
}

function renderFibTape(circuit, currentCycle) {
  const tape = dom['fib-tape'];
  tape.innerHTML = '';
  for (let c = 0; c < state.trace.length; c += 1) {
    const bits = decodeNodes(state.trace[c], circuit.num_nodes, 0.5);
    const oBits = state.oracleTrace[c] || [];
    const gotA = bitsToInt(bits.slice(0, 8));
    const expA = bitsToInt(oBits.slice(0, 8));
    const isErr = gotA !== expA;
    const pill = document.createElement('button');
    pill.type = 'button';
    pill.className = `fib-pill${c === currentCycle ? ' active' : ''}${c > currentCycle ? ' future' : ''}${isErr ? ' mismatch' : ''}`;
    pill.innerHTML = `<span class="fib-idx">F${c}</span><span class="fib-val">${isErr ? `${gotA}!${expA}` : gotA}</span>`;
    pill.title = isErr ? `Mismatch: got ${gotA}, expected ${expA}` : `Cycle ${c}: A=${gotA}`;
    pill.addEventListener('click', () => {
      stopPlayback();
      state.currentStep = c;
      renderAll();
    });
    tape.appendChild(pill);
  }
}

function renderOutputBus(circuit, decodedCur, oracleCur) {
  const bus = dom['output-bus'];
  bus.innerHTML = '';

  const head = document.createElement('div');
  head.className = 'output-bus-head';
  const outBits = circuit.output_ids.map((id) => decodedCur[id]);
  const expBits = circuit.output_ids.map((id) => oracleCur[id]);

  let summary = '';
  if (state.circuitKey === 'adder_4bit') {
    const got = bitsToInt(outBits);
    const exp = bitsToInt(expBits);
    summary = `sum=${got} (exp ${exp})`;
  } else if (state.circuitKey === 'alu_4bit') {
    const got = bitsToInt(outBits.slice(0, 4));
    const exp = bitsToInt(expBits.slice(0, 4));
    summary = `res=${got} cout=${outBits[4]} (exp ${exp}, c=${expBits[4]})`;
  } else if (state.circuitKey === 'fibonacci_8bit') {
    summary = `A=${bitsToInt(outBits.slice(0, 8))} B=${bitsToInt(outBits.slice(8, 16))}`;
  } else if (state.circuitKey === 'rule110_24') {
    const live = outBits.filter(Boolean).length;
    summary = `${live}/24 live (gen ${state.currentStep})`;
  } else if (state.circuitKey === 'custom') {
    summary = `dec=${bitsToInt(outBits)} (exp ${bitsToInt(expBits)})`;
  } else {
    summary = `q=[${outBits.join('')}] (exp [${expBits.join('')}])`;
  }

  head.innerHTML = `<strong>Decoded Outputs</strong><span class="mono">${summary}</span>`;
  bus.appendChild(head);

  if (state.circuitKey === 'rule110_24') {
    const strip = document.createElement('div');
    strip.className = 'mono';
    strip.style.fontSize = '10.5px';
    strip.style.letterSpacing = '0.08em';
    strip.textContent = outBits.map((b, i) => (b !== expBits[i] ? '!' : b ? '█' : '·')).join('');
    bus.appendChild(strip);
    return;
  }

  const row = document.createElement('div');
  row.className = 'output-bits';
  circuit.output_ids.forEach((oid, idx) => {
    const node = circuit.nodes[oid];
    const got = outBits[idx];
    const exp = expBits[idx];
    const pill = document.createElement('div');
    pill.className = `out-pill${got ? ' high' : ''}${got !== exp ? ' mismatch' : ''}`;
    pill.style.flex = circuit.output_ids.length > 8 ? '1 0 28px' : '1 0 44px';
    pill.innerHTML = `<span class="out-name">${node.name}</span><span class="out-bit">${got}</span>`;
    row.appendChild(pill);
  });
  bus.appendChild(row);
}

function renderRule110Fractal(circuit, activeGen) {
  const gClock = dom['layer-clock'];
  const gWires = dom['layer-wires'];
  const gAttn = dom['layer-attn'];
  const gNodes = dom['layer-nodes'];
  gClock.innerHTML = '';
  gWires.innerHTML = '';
  gAttn.innerHTML = '';
  gNodes.innerHTML = '';

  const numRows = state.trace.length;
  const cols = R110_CELLS;
  const cellW = 34;
  const cellH = 16.5;
  const gapX = 2;
  const gapY = 1.6;
  const padLeft = 64;
  const padTop = 32;

  // Column headers
  for (let c = 0; c < cols; c += 1) {
    const tx = svgEl('text', {
      x: padLeft + c * (cellW + gapX) + cellW / 2,
      y: padTop - 9,
      'text-anchor': 'middle',
      'font-size': 9.5,
      'font-family': 'ui-monospace, monospace',
      fill: '#71717A',
    });
    tx.textContent = `c${c}`;
    gClock.appendChild(tx);
  }

  // Row hint on right side
  const hint = svgEl('text', {
    x: padLeft + cols * (cellW + gapX) + 8,
    y: padTop + cellH / 2 + 3,
    'font-size': 9.5,
    'font-family': 'ui-monospace, monospace',
    fill: '#1D4ED8',
  });
  hint.textContent = '← seed';
  gClock.appendChild(hint);

  for (let g = 0; g < numRows; g += 1) {
    const hRow = state.trace[g];
    const oracleRow = state.oracleTrace[g] || [];
    const ry = padTop + g * (cellH + gapY);
    const isFuture = g > activeGen;
    const isActive = g === activeGen;

    const rLbl = svgEl('text', {
      x: padLeft - 8,
      y: ry + cellH / 2 + 3,
      'text-anchor': 'end',
      'font-size': isActive ? 10 : 9,
      'font-weight': isActive ? 700 : 400,
      'font-family': 'ui-monospace, monospace',
      fill: isActive ? '#1D4ED8' : '#71717A',
    });
    rLbl.textContent = `g${g}`;
    gClock.appendChild(rLbl);

    if (isActive) {
      gWires.appendChild(svgEl('rect', {
        x: padLeft - 3,
        y: ry - 1.5,
        width: cols * (cellW + gapX) - gapX + 6,
        height: cellH + 3,
        rx: 3,
        fill: 'none',
        stroke: '#1D4ED8',
        'stroke-width': 1.6,
        'stroke-dasharray': '4 2',
      }));
    }

    for (let c = 0; c < cols; c += 1) {
      const val = hRow[c * D_MODEL + CH_VAL];
      const decoded = val >= 0.5 ? 1 : 0;
      const exp = oracleRow[c] || 0;
      const isMismatch = decoded !== exp;
      const style = activationStyle(val, isMismatch);
      const rx = padLeft + c * (cellW + gapX);
      const isSelected = state.selectedGen === g && state.selectedNodeId === c;

      const rect = svgEl('rect', {
        x: rx,
        y: ry,
        width: cellW,
        height: cellH,
        rx: 2.5,
        fill: style.fill,
        stroke: isSelected ? '#18181B' : isMismatch ? '#B91C1C' : style.stroke,
        'stroke-width': isSelected ? 2.0 : isMismatch ? 1.8 : 0.7,
        opacity: isFuture ? 0.24 : 1.0,
        class: `r110-cell${g === 0 ? ' r110-seed-cell' : ''}`,
      });

      rect.addEventListener('mouseenter', () => {
        state.hoveredNodeId = c;
        state.hoveredGen = g;
        renderInspectorForStep(circuit, g);
      });
      rect.addEventListener('mouseleave', () => {
        if (state.hoveredNodeId === c && state.hoveredGen === g) {
          state.hoveredNodeId = null;
          state.hoveredGen = null;
          renderInspectorForStep(circuit, state.selectedGen !== null ? state.selectedGen : activeGen);
        }
      });
      rect.addEventListener('click', () => {
        if (g === 0) {
          stopPlayback();
          const nextSeed = { ...state.r110Seed };
          if (nextSeed[c]) delete nextSeed[c];
          else nextSeed[c] = 1;
          state.r110SeedKey = 'custom';
          state.r110Seed = nextSeed;
          buildPresetsUI();
          buildInputControlsUI();
          runSimulation();
        } else {
          state.selectedNodeId = c;
          state.selectedGen = g;
          state.currentStep = g;
          renderAll();
        }
      });
      gNodes.appendChild(rect);

      if (isMismatch) {
        gNodes.appendChild(svgEl('circle', {
          cx: rx + cellW / 2,
          cy: ry + cellH / 2,
          r: 2.6,
          fill: '#B91C1C',
          opacity: isFuture ? 0.35 : 1.0,
          'pointer-events': 'none',
        }));
      }
    }
  }
}

function renderCircuitSvg(circuit, valsCur, valsPrev, oracleCur, decodedCur, mismatched, clkVal) {
  const { nodeW, nodeH, fontSize, subSize, positions, isShiftReg } = state.layout;
  const gClock = dom['layer-clock'];
  const gWires = dom['layer-wires'];
  const gAttn = dom['layer-attn'];
  const gNodes = dom['layer-nodes'];

  gClock.innerHTML = '';
  gWires.innerHTML = '';
  gAttn.innerHTML = '';
  gNodes.innerHTML = '';

  const focusId = state.hoveredNodeId !== null ? state.hoveredNodeId : state.selectedNodeId;

  if (isShiftReg) {
    const railY = 278;
    const stroke = clkVal ? '#D97706' : '#C8C5BC';
    const dffNodes = circuit.nodes.filter((n) => n.gate_type === 'DFF');
    const firstX = positions.get(dffNodes[0].id).x;
    const lastX = positions.get(dffNodes[dffNodes.length - 1].id).x;

    gClock.appendChild(svgEl('line', {
      x1: 72,
      y1: railY,
      x2: lastX + 20,
      y2: railY,
      stroke,
      'stroke-width': clkVal ? 3 : 1.75,
      'stroke-dasharray': clkVal ? '' : '5 4',
    }));

    gClock.appendChild(svgEl('text', {
      x: 72,
      y: railY + 20,
      fill: clkVal ? '#B45309' : '#71717A',
      'font-size': 11,
      'font-family': 'ui-monospace, monospace',
      'font-weight': 700,
    })).textContent = `clk_pulse = ${clkVal}  ${clkVal ? '▲ CAPTURE EDGE' : '(hold)'}`;

    dffNodes.forEach((n) => {
      const pos = positions.get(n.id);
      gClock.appendChild(svgEl('line', {
        x1: pos.x,
        y1: railY,
        x2: pos.x,
        y2: pos.y + nodeH / 2,
        stroke,
        'stroke-width': clkVal ? 2.5 : 1.3,
      }));
      gClock.appendChild(svgEl('polygon', {
        points: `${pos.x - 6},${pos.y + nodeH / 2} ${pos.x + 6},${pos.y + nodeH / 2} ${pos.x},${pos.y + nodeH / 2 - 9}`,
        fill: clkVal ? '#D97706' : 'none',
        stroke,
        'stroke-width': 1.2,
      }));
    });

    gClock.appendChild(svgEl('circle', { cx: firstX, cy: railY, r: 3.5, fill: stroke }));
  }

  // Structural fan-in wires (skip drawing reverse DFF feedback arcs cleanly unless focused)
  for (const node of circuit.nodes) {
    const target = positions.get(node.id);
    const inputs = [];
    if (node.fanin_a !== null && node.fanin_a !== undefined) inputs.push(node.fanin_a);
    if (node.fanin_b !== null && node.fanin_b !== undefined) inputs.push(node.fanin_b);

    inputs.forEach((srcId) => {
      const src = positions.get(srcId);
      const isFeedback = src.x >= target.x;
      const isFocusedEdge = focusId !== null && (node.id === focusId || srcId === focusId);
      const x1 = src.x + (isFeedback ? 0 : nodeW / 2);
      const y1 = isFeedback ? src.y - nodeH / 2 : src.y;
      const x2 = target.x - (isFeedback ? 0 : nodeW / 2);
      const y2 = isFeedback ? target.y - nodeH / 2 : target.y;
      const d = isFeedback
        ? `M ${x1} ${y1} Q ${(x1 + x2) / 2} ${Math.min(y1, y2) - 42}, ${x2} ${y2}`
        : `M ${x1} ${y1} C ${x1 + Math.max(24, (x2 - x1) * 0.45)} ${y1}, ${x2 - Math.max(24, (x2 - x1) * 0.45)} ${y2}, ${x2} ${y2}`;
      const isHigh = valsCur[srcId] >= 0.5;
      const dim = focusId !== null && !isFocusedEdge;
      gWires.appendChild(svgEl('path', {
        d,
        class: `wire${isHigh ? ' active-high' : ''}${dim ? ' dim' : ''}`,
        'stroke-dasharray': isFeedback ? '3 3' : '',
        'stroke-opacity': isFeedback && !isFocusedEdge ? '0.28' : '',
      }));
    });
  }

  // Live softmax attention arcs on hover / selection
  if (focusId !== null && state.attnTrace.length > 0) {
    const attnIdx = Math.min(Math.max(state.currentStep - 1, 0), state.attnTrace.length - 1);
    const attn = state.attnTrace[attnIdx];
    const n = circuit.num_nodes;
    const dst = positions.get(focusId);

    for (let head = 0; head < N_HEADS; head += 1) {
      const color = head === 0 ? '#C2410C' : '#0F766E';
      const marker = head === 0 ? 'url(#arrow-h1)' : 'url(#arrow-h2)';
      const rowBase = (head * n + focusId) * n;

      for (let j = 0; j < n; j += 1) {
        const w = attn[rowBase + j];
        if (w < 0.015) continue;
        const src = positions.get(j);
        const arcW = Math.max(1.0, Math.min(4.8, 0.8 + w * 3.8));
        const op = Math.max(0.22, Math.min(0.95, 0.18 + w * 0.82));

        let pathD;
        if (j === focusId) {
          const topY = dst.y - nodeH / 2;
          const bump = head === 0 ? 28 : 40;
          pathD = `M ${dst.x - 10} ${topY} C ${dst.x - 24} ${topY - bump}, ${dst.x + 24} ${topY - bump}, ${dst.x + 10} ${topY}`;
        } else {
          const sx = src.x + (src.x <= dst.x ? nodeW / 2 : -nodeW / 2);
          const dx = dst.x - (src.x <= dst.x ? nodeW / 2 : -nodeW / 2);
          const midX = (sx + dx) / 2;
          const curveLift = (head === 0 ? -1 : 1) * (18 + Math.min(42, Math.abs(src.y - dst.y) * 0.14));
          const midY = (src.y + dst.y) / 2 + curveLift;
          pathD = `M ${sx} ${src.y} Q ${midX} ${midY}, ${dx} ${dst.y}`;
        }

        gAttn.appendChild(svgEl('path', {
          d: pathD,
          class: 'attn-arc',
          stroke: color,
          'stroke-width': arcW.toFixed(2),
          'stroke-opacity': op.toFixed(2),
          'stroke-dasharray': w < 0.15 ? '4 3' : '',
          'marker-end': marker,
        }));
      }
    }
  }

  const outSet = new Set(circuit.output_ids);
  const compact = nodeH < 24;
  for (const node of circuit.nodes) {
    const pos = positions.get(node.id);
    const val = valsCur[node.id];
    const isMismatch = mismatched.has(node.id);
    const isPulse = valsPrev !== null && Math.abs(val - valsPrev[node.id]) > 0.25;
    const isFocused = focusId === node.id;
    const style = activationStyle(val, isMismatch);

    const g = svgEl('g', {
      class: `gate-node${isPulse ? ' pulse' : ''}`,
      transform: `translate(${pos.x - nodeW / 2}, ${pos.y - nodeH / 2})`,
      role: 'button',
      tabindex: '0',
      'aria-label': `${node.name} ${node.gate_type} val ${val.toFixed(2)} oracle ${oracleCur[node.id]}`,
    });

    if (isPulse) {
      g.appendChild(svgEl('rect', {
        class: 'gate-pulse',
        x: -2,
        y: -2,
        width: nodeW + 4,
        height: nodeH + 4,
        rx: 7,
        fill: 'none',
        stroke: '#D97706',
        'stroke-width': 2.5,
        'stroke-opacity': 0,
      }));
    }

    g.appendChild(svgEl('rect', {
      class: 'gate-rect',
      x: 0,
      y: 0,
      width: nodeW,
      height: nodeH,
      rx: compact ? 3 : 5,
      fill: style.fill,
      stroke: isFocused ? '#18181B' : style.stroke,
      'stroke-width': isFocused ? 2.6 : isMismatch ? 2.4 : outSet.has(node.id) ? 2.0 : 1.25,
    }));

    if (outSet.has(node.id)) {
      g.appendChild(svgEl('circle', {
        class: 'gate-badge-dot',
        cx: nodeW - 5,
        cy: 5,
        r: compact ? 2.2 : 2.8,
        fill: val >= 0.72 ? '#FFFFFF' : '#1D4ED8',
      }));
    }

    if (isMismatch) {
      g.appendChild(svgEl('circle', {
        class: 'gate-badge-dot',
        cx: 5,
        cy: 5,
        r: compact ? 2.4 : 3.1,
        fill: '#B91C1C',
      }));
    }

    const nameText = svgEl('text', {
      class: 'gate-label',
      x: nodeW / 2,
      y: compact ? nodeH * 0.68 : isShiftReg ? nodeH * 0.42 : nodeH * 0.44,
      'text-anchor': 'middle',
      'font-size': fontSize,
      fill: style.text,
    });
    nameText.textContent = compact ? `${node.name}:${val >= 0.5 ? 1 : 0}` : node.name;
    g.appendChild(nameText);

    if (!compact) {
      const subText = svgEl('text', {
        class: 'gate-sub',
        x: nodeW / 2,
        y: isShiftReg ? nodeH * 0.74 : nodeH * 0.8,
        'text-anchor': 'middle',
        'font-size': subSize,
        fill: style.sub,
      });
      subText.textContent = isShiftReg
        ? `${node.gate_type} · ${val.toFixed(2)}`
        : `${node.gate_type.slice(0, 3)} ${val.toFixed(2)}`;
      g.appendChild(subText);
    }

    g.addEventListener('mouseenter', () => {
      state.hoveredNodeId = node.id;
      renderAll();
    });
    g.addEventListener('mouseleave', () => {
      if (state.hoveredNodeId === node.id) {
        state.hoveredNodeId = null;
        renderAll();
      }
    });
    g.addEventListener('click', () => {
      state.selectedNodeId = state.selectedNodeId === node.id ? null : node.id;
      renderAll();
    });

    gNodes.appendChild(g);
  }
}

function topAttentionTargets(attn, head, nodeId, numNodes, circuit) {
  const rowBase = (head * numNodes + nodeId) * numNodes;
  const pairs = [];
  for (let j = 0; j < numNodes; j += 1) {
    pairs.push({ id: j, w: attn[rowBase + j] });
  }
  pairs.sort((a, b) => b.w - a.w);
  return pairs
    .slice(0, 2)
    .filter((p) => p.w >= 0.01)
    .map((p) => `${circuit.nodes[p.id].name}:${p.w.toFixed(2)}`)
    .join(' ');
}

function renderInspectorForStep(circuit, stepIdx) {
  const s = Math.min(Math.max(stepIdx, 0), state.trace.length - 1);
  const hCur = state.trace[s];
  const oracleCur = state.oracleTrace[s] || new Array(circuit.num_nodes).fill(0);
  const decodedCur = decodeNodes(hCur, circuit.num_nodes, 0.5);
  const valsCur = extractNodeVals(hCur, circuit.num_nodes);
  renderInspector(circuit, hCur, valsCur, oracleCur, decodedCur, s);
}

function renderInspector(circuit, hCur, valsCur, oracleCur, decodedCur, stepOverride = null) {
  const focusId = state.hoveredNodeId !== null ? state.hoveredNodeId : state.selectedNodeId;
  if (focusId === null) {
    dom['inspector-empty'].classList.remove('hidden');
    dom['inspector-detail'].classList.add('hidden');
    return;
  }

  dom['inspector-empty'].classList.add('hidden');
  dom['inspector-detail'].classList.remove('hidden');

  const node = circuit.nodes[focusId];
  const base = focusId * D_MODEL;
  const sa = hCur[base + CH_SCRATCH_A];
  const sb = hCur[base + CH_SCRATCH_B];
  const clk = hCur[base + CH_CLK_PULSE];
  const val = valsCur[focusId];
  const exp = oracleCur[focusId];
  const got = decodedCur[focusId];
  const displayStep = stepOverride !== null ? stepOverride : state.currentStep;

  dom['insp-name'].textContent =
    state.circuitKey === 'rule110_24' && state.r110View === 'fractal'
      ? `${node.name} @ g${displayStep}`
      : node.name;
  dom['insp-type-id'].textContent = `${node.gate_type} · id=${node.id} · clk=${clk.toFixed(0)}`;
  dom['insp-addr'].textContent = bipolarAddressString(node.id);
  dom['insp-val'].textContent = `${val.toFixed(4)} (${got} vs exp ${exp})`;
  dom['insp-val'].style.color = got === exp ? 'var(--ok)' : 'var(--err)';
  dom['insp-scratch'].textContent = `(${sa.toFixed(3)}, ${sb.toFixed(3)})`;

  const marginIdx = displayStep > 0 ? displayStep - 1 : 0;
  const marginObj = state.stepMargins[marginIdx];
  const nodeMargin = marginObj && marginObj.nodeMargins && marginObj.nodeMargins[focusId] !== undefined
    ? marginObj.nodeMargins[focusId]
    : 1.5;
  dom['insp-margin'].textContent = `${nodeMargin >= 0 ? '+' : ''}${nodeMargin.toFixed(3)}`;
  dom['insp-margin'].style.color = nodeMargin <= 0 ? 'var(--err)' : nodeMargin < 0.5 ? 'var(--amber)' : 'var(--ok)';

  if (state.attnTrace.length > 0) {
    const attnIdx = Math.min(marginIdx, state.attnTrace.length - 1);
    const attn = state.attnTrace[attnIdx];
    const h1 = topAttentionTargets(attn, 0, focusId, circuit.num_nodes, circuit) || '—';
    const h2 = topAttentionTargets(attn, 1, focusId, circuit.num_nodes, circuit) || '—';
    dom['insp-attn-top'].innerHTML = `<span style="color:var(--h1-vermilion)">H1</span> ${h1} &nbsp; <span style="color:var(--h2-teal)">H2</span> ${h2}`;
  } else {
    dom['insp-attn-top'].textContent = 'Run 1+ step to inspect attention.';
  }
}

// ---------------------------------------------------------------------------
// Event wiring & boot
// ---------------------------------------------------------------------------


const ISA_GROUP_META = [
  { key: 'attn', label: '1. Dual-Port Pointer Bus (Attention · 32 nnz)' },
  { key: 'erase', label: '2. Residual-Stream Erase (FFN n 0..5 · 12 nnz)' },
  { key: 'alu', label: '3. Parallel ALU & Clocked DFF (FFN n 6..27 · 102 nnz)' },
];

function buildIsaPanelUI() {
  const container = dom['isa-list'];
  if (!container) return;
  container.innerHTML = '';

  for (const grp of ISA_GROUP_META) {
    const heading = document.createElement('div');
    heading.className = 'isa-group-label';
    heading.textContent = grp.label;
    container.appendChild(heading);

    const items = WEIGHT_SPACE_ISA.filter((p) => p.group === grp.key);
    for (const prim of items) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'isa-row';
      btn.dataset.primId = prim.id;
      btn.setAttribute('role', 'listitem');
      btn.setAttribute('aria-pressed', 'false');
      btn.title = prim.failureHint;

      const top = document.createElement('div');
      top.className = 'isa-row-top';

      const name = document.createElement('span');
      name.className = 'isa-name mono';
      name.textContent = prim.label;

      const pills = document.createElement('span');
      pills.className = 'isa-pills mono';

      const loc = document.createElement('span');
      loc.className = 'isa-loc';
      loc.textContent = prim.location;

      const nnz = document.createElement('span');
      nnz.className = 'isa-nnz';
      nnz.textContent = `${prim.nnz}w`;

      pills.append(loc, nnz);
      top.append(name, pills);

      const eq = document.createElement('div');
      eq.className = 'isa-eq mono';
      eq.textContent = prim.equation;

      btn.append(top, eq);
      btn.addEventListener('click', () => {
        if (state.mutedPrimitives.has(prim.id)) {
          state.mutedPrimitives.delete(prim.id);
        } else {
          state.mutedPrimitives.add(prim.id);
        }
        applyAblations();
      });

      container.appendChild(btn);
    }
  }
  syncIsaPanelUI();
}

function syncIsaPanelUI() {
  const mutedCount = state.mutedPrimitives.size;
  const activeNnz = WEIGHT_SPACE_TOTAL_NNZ - state.ablatedNnz;

  if (dom['isa-active-count']) {
    dom['isa-active-count'].textContent = `${activeNnz} / ${WEIGHT_SPACE_TOTAL_NNZ}`;
    dom['isa-active-count'].className =
      mutedCount > 0 ? 'mono badge badge-err' : 'mono badge badge-ok';
  }

  if (dom['tel-params']) {
    dom['tel-params'].textContent = `${activeNnz} / ${WEIGHT_SPACE_TOTAL_NNZ} ISA`;
  }

  if (dom['ablation-note']) {
    if (mutedCount === 0) {
      dom['ablation-note'].className = 'ablation-note';
      dom['ablation-note'].textContent =
        'All 146 looped-block weights active (226 incl. I/O). Click any primitive below to surgically mute it live.';
    } else if (mutedCount === 1) {
      const onlyId = Array.from(state.mutedPrimitives)[0];
      const prim = WEIGHT_SPACE_ISA.find((p) => p.id === onlyId);
      dom['ablation-note'].className = 'ablation-note ablated';
      dom['ablation-note'].textContent = prim
        ? `${prim.label} muted (-${prim.nnz}w): ${prim.failureHint}`
        : `1 primitive muted (-${state.ablatedNnz}w).`;
    } else {
      dom['ablation-note'].className = 'ablation-note ablated';
      dom['ablation-note'].textContent =
        `${mutedCount} primitives muted (-${state.ablatedNnz} nonzero weights zeroed live): ` +
        Array.from(state.mutedPrimitives).join(', ');
    }
  }

  if (dom['stage-ablation-banner'] && dom['stage-ablation-text']) {
    if (mutedCount === 0) {
      dom['stage-ablation-banner'].classList.add('hidden');
      dom['stage-ablation-text'].textContent = '';
    } else {
      dom['stage-ablation-banner'].classList.remove('hidden');
      dom['stage-ablation-text'].textContent = dom['ablation-note']
        ? dom['ablation-note'].textContent
        : `${mutedCount} primitives muted (-${state.ablatedNnz}w).`;
    }
  }

  const mutedKey = Array.from(state.mutedPrimitives).sort().join(',');
  if (dom['ablation-presets']) {
    dom['ablation-presets'].querySelectorAll('.chip[data-ablate]').forEach((chip) => {
      const target = (chip.dataset.ablate || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .sort()
        .join(',');
      chip.classList.toggle('active', target === mutedKey);
    });
  }

  if (dom['isa-list']) {
    dom['isa-list'].querySelectorAll('.isa-row[data-prim-id]').forEach((row) => {
      const isMuted = state.mutedPrimitives.has(row.dataset.primId);
      row.classList.toggle('muted', isMuted);
      row.setAttribute('aria-pressed', isMuted ? 'true' : 'false');
    });
  }
}

function applyAblations() {
  if (!state.artifacts || !state.engine) return;
  if (state.mutedPrimitives.size === 0) {
    state.ablatedNnz = 0;
    state.engine.setWeights(state.artifacts.weights);
  } else {
    const ablated = buildAblatedWeights(state.artifacts.weights, state.mutedPrimitives);
    state.ablatedNnz = ablated.ablatedNnz;
    state.engine.setWeights(ablated);
  }
  syncIsaPanelUI();
  syncUrlHash();
  runSimulation();
}

function bindEvents() {
  if (dom['tour-bar']) {
    dom['tour-bar'].querySelectorAll('.tour-step[data-tour-step]').forEach((btn) => {
      btn.addEventListener('click', () => {
        runTourStep(Number(btn.dataset.tourStep));
      });
    });
  }
  if (dom['btn-stage-restore']) {
    dom['btn-stage-restore'].addEventListener('click', () => {
      state.mutedPrimitives.clear();
      applyAblations();
      setActiveTourButton(1);
    });
  }
  if (dom['btn-share-link']) {
    dom['btn-share-link'].addEventListener('click', () => {
      copyShareLink();
    });
  }
  if (dom['btn-tour-dismiss'] && dom['tour-bar']) {
    dom['btn-tour-dismiss'].addEventListener('click', () => {
      dom['tour-bar'].classList.add('hidden');
    });
  }
  window.addEventListener('hashchange', () => {
    applyHashState();
  });
  dom['circuit-selector'].querySelectorAll('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.circuit;
      const jumpToEnd = target === 'rule110_24' || target === 'fibonacci_8bit' || target === 'custom';
      loadCircuit(target, { jumpToEnd });
    });
  });

  dom['view-mode-switch'].querySelectorAll('.mini-seg').forEach((btn) => {
    btn.addEventListener('click', () => {
      stopPlayback();
      state.r110View = btn.dataset.view;
      state.hoveredNodeId = null;
      state.hoveredGen = null;
      renderAll();
    });
  });

  dom['btn-compile-dsl'].addEventListener('click', () => {
    stopPlayback();
    state.customInputs = [];
    compileCustomSource({ jumpToEnd: true });
  });

  dom['btn-custom-step'].addEventListener('click', () => {
    stopPlayback();
    state.customCycles += 1;
    state.currentStep = state.customCycles;
    runSimulation();
  });

  dom['btn-step-reset'].addEventListener('click', () => {
    stopPlayback();
    state.currentStep = 0;
    renderAll();
  });
  dom['btn-step-prev'].addEventListener('click', () => {
    stopPlayback();
    state.currentStep = Math.max(0, state.currentStep - 1);
    renderAll();
  });
  dom['btn-step-next'].addEventListener('click', () => {
    stopPlayback();
    state.currentStep = Math.min(state.trace.length - 1, state.currentStep + 1);
    renderAll();
  });
  dom['btn-play'].addEventListener('click', togglePlayback);

  dom['step-slider'].addEventListener('input', (e) => {
    stopPlayback();
    state.currentStep = Number(e.target.value);
    renderAll();
  });

  // Shift register controls
  dom['btn-settle-tick'].addEventListener('click', () => {
    stopPlayback();
    state.srHistory.push({ kind: 'settle', serialIn: state.inputs[0] ? 1 : 0 });
    replayShiftRegister();
  });
  dom['btn-clock-pulse'].addEventListener('click', () => {
    stopPlayback();
    const bit = state.inputs[0] ? 1 : 0;
    state.srHistory.push({ kind: 'settle', serialIn: bit });
    state.srHistory.push({ kind: 'capture', serialIn: bit });
    replayShiftRegister();
  });
  dom['btn-sr-reset'].addEventListener('click', () => {
    stopPlayback();
    state.srHistory = [];
    state.currentStep = 0;
    replayShiftRegister();
  });
  dom['btn-sr-golden'].addEventListener('click', () => {
    stopPlayback();
    const stream = state.artifacts.golden.circuits.shift_register_4bit.cases[0].bit_stream;
    state.srHistory = [];
    stream.forEach((bit) => {
      state.srHistory.push({ kind: 'settle', serialIn: bit });
      state.srHistory.push({ kind: 'capture', serialIn: bit });
    });
    state.inputs = [stream[stream.length - 1]];
    buildInputControlsUI();
    replayShiftRegister();
  });

  // Noise & FP16 lab controls (RAF-coalesced slider drags)
  const syncNoiseChips = (sigma) => {
    document.querySelectorAll('.chip[data-sigma]').forEach((chip) => {
      chip.classList.toggle('active', Math.abs(Number(chip.dataset.sigma) - sigma) < 1e-6);
    });
  };

  dom['noise-sigma'].addEventListener('input', (e) => {
    state.noiseSigma = Number(e.target.value);
    syncNoiseChips(state.noiseSigma);
    if (!state.sigmaRafPending) {
      state.sigmaRafPending = true;
      requestAnimationFrame(() => {
        state.sigmaRafPending = false;
        runSimulation();
      });
    }
  });

  document.querySelectorAll('.chip[data-sigma]').forEach((chip) => {
    chip.addEventListener('click', () => {
      state.noiseSigma = Number(chip.dataset.sigma);
      dom['noise-sigma'].value = String(state.noiseSigma);
      syncNoiseChips(state.noiseSigma);
      runSimulation();
    });
  });

  dom['noise-reseed'].addEventListener('click', () => {
    state.noiseSeed = (state.noiseSeed + 7919) >>> 0;
    runSimulation();
  });

  dom['fp16-toggle'].addEventListener('change', (e) => {
    state.fp16Sim = Boolean(e.target.checked);
    runSimulation();
  });

  if (dom['btn-isa-restore']) {
    dom['btn-isa-restore'].addEventListener('click', () => {
      if (state.mutedPrimitives.size === 0) return;
      state.mutedPrimitives.clear();
      applyAblations();
    });
  }

  if (dom['ablation-presets']) {
    dom['ablation-presets'].querySelectorAll('.chip[data-ablate]').forEach((chip) => {
      chip.addEventListener('click', () => {
        const ids = (chip.dataset.ablate || '')
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        state.mutedPrimitives = new Set(ids);
        applyAblations();
      });
    });
  }


  dom['backend-switch'].querySelectorAll('.mini-seg').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.forceJS = btn.dataset.backend === 'js';
      dom['backend-switch'].querySelectorAll('.mini-seg').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
      runSimulation();
    });
  });

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.selectedNodeId !== null) {
      state.selectedNodeId = null;
      state.selectedGen = null;
      renderAll();
    }
  });
}


const VALID_CIRCUIT_KEYS = new Set([
  'rule110_24', 'fibonacci_8bit', 'custom', 'adder_4bit', 'alu_4bit', 'shift_register_4bit',
]);
const VALID_PRIM_IDS = new Set(WEIGHT_SPACE_ISA.map((p) => p.id));

function buildShareHash() {
  const params = new URLSearchParams();
  if (state.circuitKey && state.circuitKey !== 'rule110_24') {
    params.set('circuit', state.circuitKey);
  }
  if (state.mutedPrimitives.size > 0) {
    params.set('ablate', Array.from(state.mutedPrimitives).sort().join(','));
  }
  if (state.noiseSigma > 0) {
    params.set('sigma', state.noiseSigma.toFixed(4).replace(/0+$/, '').replace(/\.$/, ''));
  }
  if (state.circuitKey === 'custom' && dom['custom-dsl-input'] && dom['custom-dsl-input'].value.trim()) {
    params.set('dsl', dom['custom-dsl-input'].value.trim());
  }
  const str = params.toString();
  return str ? `#${str}` : '';
}

function syncUrlHash() {
  try {
    const nextHash = buildShareHash();
    const target = `${window.location.pathname}${window.location.search}${nextHash}`;
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, '', target);
    }
  } catch {
    // Ignore history API restrictions in sandboxed iframes
  }
}

function setActiveTourButton(stepNum) {
  if (!dom['tour-bar']) return;
  dom['tour-bar'].querySelectorAll('.tour-step[data-tour-step]').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.tourStep) === stepNum);
  });
}

function runTourStep(stepNum) {
  setActiveTourButton(stepNum);
  if (stepNum === 1) {
    state.mutedPrimitives.clear();
    state.noiseSigma = 0;
    if (dom['noise-sigma']) dom['noise-sigma'].value = '0';
    if (dom['noise-sigma-val']) dom['noise-sigma-val'].textContent = '0.000';
    if (state.artifacts && state.engine) {
      state.ablatedNnz = 0;
      state.engine.setWeights(state.artifacts.weights);
      syncIsaPanelUI();
    }
    loadCircuit('rule110_24', { jumpToEnd: true });
  } else if (stepNum === 2) {
    state.noiseSigma = 0;
    if (dom['noise-sigma']) dom['noise-sigma'].value = '0';
    if (dom['noise-sigma-val']) dom['noise-sigma-val'].textContent = '0.000';
    if (state.circuitKey !== 'rule110_24') {
      loadCircuit('rule110_24', { jumpToEnd: true });
    }
    state.mutedPrimitives.clear();
    state.mutedPrimitives.add('gate_XOR_and');
    applyAblations();
  } else if (stepNum === 3) {
    state.mutedPrimitives.clear();
    state.noiseSigma = 0;
    if (dom['noise-sigma']) dom['noise-sigma'].value = '0';
    if (dom['noise-sigma-val']) dom['noise-sigma-val'].textContent = '0.000';
    if (state.artifacts && state.engine) {
      state.ablatedNnz = 0;
      state.engine.setWeights(state.artifacts.weights);
      syncIsaPanelUI();
    }
    loadCircuit('custom', { jumpToEnd: true });
  }
  syncUrlHash();
}

function applyHashState() {
  const raw = (window.location.hash || '').replace(/^#/, '');
  if (!raw) {
    loadCircuit('rule110_24', { jumpToEnd: true });
    setActiveTourButton(1);
    return;
  }
  const params = new URLSearchParams(raw);
  const cKey = params.get('circuit');
  const ablateRaw = params.get('ablate') || '';
  const sigmaRaw = params.get('sigma');
  const dslRaw = params.get('dsl');

  // Apply noise sigma if provided
  if (sigmaRaw !== null) {
    const parsed = Number.parseFloat(sigmaRaw);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 0.1) {
      state.noiseSigma = parsed;
      if (dom['noise-sigma']) dom['noise-sigma'].value = String(parsed);
      if (dom['noise-sigma-val']) dom['noise-sigma-val'].textContent = parsed.toFixed(3);
    }
  }

  // Apply ablations if provided
  state.mutedPrimitives.clear();
  for (const tok of ablateRaw.split(',').map((s) => s.trim()).filter(Boolean)) {
    if (VALID_PRIM_IDS.has(tok)) state.mutedPrimitives.add(tok);
  }
  if (state.artifacts && state.engine) {
    if (state.mutedPrimitives.size === 0) {
      state.ablatedNnz = 0;
      state.engine.setWeights(state.artifacts.weights);
    } else {
      const ablated = buildAblatedWeights(state.artifacts.weights, state.mutedPrimitives);
      state.ablatedNnz = ablated.ablatedNnz;
      state.engine.setWeights(ablated);
    }
    syncIsaPanelUI();
  }

  const targetCircuit = cKey && VALID_CIRCUIT_KEYS.has(cKey) ? cKey : 'rule110_24';
  if (targetCircuit === 'custom' && dslRaw && dom['custom-dsl-input']) {
    dom['custom-dsl-input'].value = dslRaw;
  }
  loadCircuit(targetCircuit, { jumpToEnd: true });

  if (targetCircuit === 'custom') {
    setActiveTourButton(3);
  } else if (state.mutedPrimitives.has('gate_XOR_and')) {
    setActiveTourButton(2);
  } else {
    setActiveTourButton(1);
  }
}

async function copyShareLink() {
  syncUrlHash();
  const url = `${window.location.origin}${window.location.pathname}${window.location.search}${buildShareHash()}`;
  const btn = dom['btn-share-link'];
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(url);
    }
  } catch {
    // Fallback: hash is already updated in window.location
  }
  if (btn) {
    const prev = btn.textContent;
    btn.textContent = 'Link Copied!';
    btn.classList.add('copied');
    setTimeout(() => {
      btn.textContent = prev;
      btn.classList.remove('copied');
    }, 1600);
  }
}

function resolveArtifactOpts() {
  const meta = document.querySelector('meta[name="loopgate-artifacts-base"]');
  if (!meta) return undefined;
  const rawBase = (meta.getAttribute('content') || '').trim().replace(/\/+$/, '');
  if (!rawBase) return undefined;
  return {
    weightsUrl: `${rawBase}/weights.bin`,
    metaUrl: `${rawBase}/model_meta.json`,
    goldenUrl: `${rawBase}/golden_trace.json`,
    shaderUrl: './shader.wgsl',
  };
}

async function init() {
  cacheDom();
  buildIsaPanelUI();
  bindEvents();

  try {
    const artifacts = await loadArtifacts(resolveArtifactOpts());
    state.artifacts = artifacts;
    const engine = await LoopgateEngine.create(artifacts.weights, artifacts.shaderCode);
    state.engine = engine;

    if (engine.webgpuAvailable) {
      dom['backend-switch'].classList.remove('hidden');
      dom['fallback-note'].textContent = 'WebGPU compute shader active (pure f32).';
    } else {
      dom['fallback-note'].textContent = `JS f32 fallback: ${engine.fallbackReason || 'WebGPU unavailable'}`;
    }

    dom['loading-overlay'].classList.add('hidden');
    applyHashState();
  } catch (err) {
    dom['loading-overlay'].textContent = `Load error: ${err instanceof Error ? err.message : String(err)}`;
    dom['tel-backend'].textContent = 'Error';
    dom['tel-backend'].className = 'tel-value mono badge badge-err';
    console.error(err);
  }
}

init();
