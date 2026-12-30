// Interactive single-page visualizer controller for loopgate Phase 4.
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
  decodeNodes,
  encodeCircuit,
  extractNodeVals,
  loadArtifacts,
  maxAbsScratch,
  oracleClockStep,
  oracleCombinationalTrace,
  oracleInitState,
  oracleTick,
  setCircuitInputs,
  setClkPulse,
} from './engine.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const OP_NAMES = ['ADD', 'AND', 'OR', 'XOR'];
const CIRCUIT_TITLES = {
  adder_4bit: '4-bit Ripple-Carry Adder',
  alu_4bit: '4-bit ALU (ADD / AND / OR / XOR)',
  shift_register_4bit: '4-bit Clocked Shift Register',
};

const state = {
  artifacts: null,
  engine: null,
  circuitKey: 'adder_4bit',
  inputs: [],
  noiseSigma: 0.0,
  noiseSeed: 1337,
  fp16Sim: false,
  forceJS: false,
  currentStep: 0,
  playing: false,
  playTimer: null,
  hoveredNodeId: null,
  selectedNodeId: null,

  // Active combinational run or sequential shift-register timeline
  trace: [],          // Float32Array[] of length T+1
  attnTrace: [],      // Float32Array[] of length T (for transition t -> t+1)
  stepMargins: [],    // { minMargin, nodeMargins }[] of length T
  oracleTrace: [],    // number[][] of length T+1
  stepMeta: [],       // { label, clk }[] of length T+1
  minTauMargin: 1.5,
  computeMs: 0.0,
  lastBackend: 'init',
  runId: 0,

  // Shift register action history for deterministic replay on noise/fp16 changes
  srHistory: [],      // Array<{ kind: 'settle' | 'capture', serialIn: number }>

  // Precomputed layout for active circuit
  layout: null,
};

const dom = {};

function $(id) {
  return document.getElementById(id);
}

function cacheDom() {
  [
    'tel-params', 'tel-backend', 'tel-step', 'tel-time', 'tel-oracle',
    'circuit-meta', 'circuit-selector', 'preset-row', 'input-controls',
    'clock-controls', 'btn-clock-pulse', 'btn-settle-tick', 'btn-sr-reset',
    'btn-sr-golden', 'clock-status', 'output-bus',
    'playback-phase', 'step-slider', 'step-slider-val', 'btn-step-reset',
    'btn-step-prev', 'btn-play', 'btn-step-next', 'step-delta', 'step-scratch',
    'noise-reseed', 'noise-seed-val', 'noise-sigma', 'noise-sigma-val',
    'fp16-toggle', 'margin-value', 'margin-bar-fill', 'margin-meter', 'mismatch-banner',
    'stage-circuit-name', 'stage-subtitle', 'backend-switch', 'fallback-note',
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
  return state.artifacts.golden.circuits[state.circuitKey].circuit;
}

function activeCases() {
  return state.artifacts.golden.circuits[state.circuitKey].cases;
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

  // Sort nodes inside each layer deterministically by node id for clean ripple/ALU bands.
  for (const layer of layers) {
    layer.sort((a, b) => a.id - b.id);
  }

  const maxLayerSize = Math.max(...layers.map((l) => l.length), 1);
  const isDense = circuit.num_nodes > 40;
  const viewW = isDense ? 1240 : 1160;
  const viewH = isDense ? Math.max(620, maxLayerSize * 46 + 90) : 540;
  const padX = isDense ? 54 : 68;
  const padY = isDense ? 42 : 52;
  const usableW = viewW - padX * 2;
  const usableH = viewH - padY * 2;

  const nodeW = isDense ? 66 : 78;
  const nodeH = isDense ? 30 : 38;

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
    fontSize: isDense ? 9.5 : 10.5,
    subSize: isDense ? 8.2 : 9.2,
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
    // Low slate (#F1F3F5) -> analog drift amber (#FDE68A)
    const t = v / 0.5;
    r = lerp(241, 253, t);
    g = lerp(243, 230, t);
    b = lerp(245, 138, t);
  } else {
    // Analog drift amber (#FDE68A) -> logic HIGH cobalt (#1D4ED8)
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
// Simulation runners (combinational & clocked shift register)
// ---------------------------------------------------------------------------

async function runSimulation() {
  if (!state.artifacts || !state.engine) return;
  const circuit = activeCircuit();

  if (state.circuitKey === 'shift_register_4bit') {
    await replayShiftRegister();
    return;
  }

  const runId = ++state.runId;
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
  state.playTimer = setInterval(() => {
    const end = Math.max(state.trace.length - 1, 0);
    if (state.currentStep >= end) {
      stopPlayback();
      return;
    }
    state.currentStep += 1;
    renderAll();
  }, 450);
}

// ---------------------------------------------------------------------------
// Circuit switching & presets
// ---------------------------------------------------------------------------

function loadCircuit(circuitKey, { jumpToEnd = false } = {}) {
  stopPlayback();
  state.circuitKey = circuitKey;
  state.hoveredNodeId = null;
  state.selectedNodeId = null;
  state.srHistory = [];

  const circuit = activeCircuit();
  const cases = activeCases();

  if (circuitKey === 'shift_register_4bit') {
    state.inputs = [1];
    // Pre-run one settle + one capture tick so the pipeline shows a live wave immediately.
    state.srHistory = [
      { kind: 'settle', serialIn: 1 },
      { kind: 'capture', serialIn: 1 },
    ];
    state.currentStep = 2;
  } else {
    state.inputs = cases[0].inputs.slice();
    state.currentStep = jumpToEnd ? circuit.combinational_depth : 0;
  }

  state.layout = computeLayout(circuit);
  dom['circuit-svg'].setAttribute('viewBox', `0 0 ${state.layout.viewW} ${state.layout.viewH}`);
  buildPresetsUI();
  buildInputControlsUI();
  runSimulation();
}

function buildPresetsUI() {
  const row = dom['preset-row'];
  row.innerHTML = '';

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

  // Operand A (indices 0..3, LSB-first)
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
  if (!state.artifacts || state.trace.length === 0) return;

  const circuit = activeCircuit();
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
  dom['tel-params'].textContent = `${state.artifacts.meta.param_count.toLocaleString()} / ${Math.round(state.artifacts.meta.byte_size / 1024)} KB`;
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

  // Circuit selector active state
  dom['circuit-selector'].querySelectorAll('.seg-btn').forEach((btn) => {
    const active = btn.dataset.circuit === state.circuitKey;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });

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

  // Output bus
  renderOutputBus(circuit, decodedCur, oracleCur);

  // SVG graph
  renderCircuitSvg(circuit, valsCur, valsPrev, oracleCur, decodedCur, mismatched, metaCur.clk);

  // Node inspector
  renderInspector(circuit, hCur, valsCur, oracleCur, decodedCur);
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
  } else {
    summary = `q=[${outBits.join('')}] (exp [${expBits.join('')}])`;
  }

  head.innerHTML = `<strong>Decoded Outputs</strong><span class="mono">${summary}</span>`;
  bus.appendChild(head);

  const row = document.createElement('div');
  row.className = 'output-bits';
  circuit.output_ids.forEach((oid, idx) => {
    const node = circuit.nodes[oid];
    const got = outBits[idx];
    const exp = expBits[idx];
    const pill = document.createElement('div');
    pill.className = `out-pill${got ? ' high' : ''}${got !== exp ? ' mismatch' : ''}`;
    pill.innerHTML = `<span class="out-name">${node.name}</span><span class="out-bit">${got}</span>`;
    row.appendChild(pill);
  });
  bus.appendChild(row);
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

  // Clock rail for shift register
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
      // Small rising-edge clock triangle
      gClock.appendChild(svgEl('polygon', {
        points: `${pos.x - 6},${pos.y + nodeH / 2} ${pos.x + 6},${pos.y + nodeH / 2} ${pos.x},${pos.y + nodeH / 2 - 9}`,
        fill: clkVal ? '#D97706' : 'none',
        stroke,
        'stroke-width': 1.2,
      }));
    });

    // Subtle divider hint
    gClock.appendChild(svgEl('circle', { cx: firstX, cy: railY, r: 3.5, fill: stroke }));
  }

  // Structural fan-in wires
  for (const node of circuit.nodes) {
    const target = positions.get(node.id);
    const inputs = [];
    if (node.fanin_a !== null && node.fanin_a !== undefined) inputs.push(node.fanin_a);
    if (node.fanin_b !== null && node.fanin_b !== undefined) inputs.push(node.fanin_b);

    inputs.forEach((srcId) => {
      const src = positions.get(srcId);
      const x1 = src.x + nodeW / 2;
      const y1 = src.y;
      const x2 = target.x - nodeW / 2;
      const y2 = target.y;
      const dx = Math.max(24, (x2 - x1) * 0.45);
      const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
      const isHigh = valsCur[srcId] >= 0.5;
      const dim = focusId !== null && node.id !== focusId && srcId !== focusId;
      gWires.appendChild(svgEl('path', {
        d,
        class: `wire${isHigh ? ' active-high' : ''}${dim ? ' dim' : ''}`,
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
          // Self-attention loop above node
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

  // Gate nodes
  const outSet = new Set(circuit.output_ids);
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
      rx: 5,
      fill: style.fill,
      stroke: isFocused ? '#18181B' : style.stroke,
      'stroke-width': isFocused ? 2.6 : isMismatch ? 2.4 : outSet.has(node.id) ? 2.0 : 1.25,
    }));

    // Output pin indicator dot
    if (outSet.has(node.id)) {
      g.appendChild(svgEl('circle', {
        class: 'gate-badge-dot',
        cx: nodeW - 6,
        cy: 6,
        r: 2.8,
        fill: val >= 0.72 ? '#FFFFFF' : '#1D4ED8',
      }));
    }

    // Mismatch corner dot
    if (isMismatch) {
      g.appendChild(svgEl('circle', {
        class: 'gate-badge-dot',
        cx: 6,
        cy: 6,
        r: 3.1,
        fill: '#B91C1C',
      }));
    }

    const nameText = svgEl('text', {
      class: 'gate-label',
      x: nodeW / 2,
      y: isShiftReg ? nodeH * 0.42 : nodeH * 0.44,
      'text-anchor': 'middle',
      'font-size': fontSize,
      fill: style.text,
    });
    nameText.textContent = node.name;
    g.appendChild(nameText);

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

function renderInspector(circuit, hCur, valsCur, oracleCur, decodedCur) {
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

  dom['insp-name'].textContent = node.name;
  dom['insp-type-id'].textContent = `${node.gate_type} · id=${node.id} · clk=${clk.toFixed(0)}`;
  dom['insp-addr'].textContent = bipolarAddressString(node.id);
  dom['insp-val'].textContent = `${val.toFixed(4)} (${got} vs exp ${exp})`;
  dom['insp-val'].style.color = got === exp ? 'var(--ok)' : 'var(--err)';
  dom['insp-scratch'].textContent = `(${sa.toFixed(3)}, ${sb.toFixed(3)})`;

  const stepIdx = state.currentStep > 0 ? state.currentStep - 1 : 0;
  const marginObj = state.stepMargins[stepIdx];
  const nodeMargin = marginObj ? marginObj.nodeMargins[focusId] : 1.5;
  dom['insp-margin'].textContent = `${nodeMargin >= 0 ? '+' : ''}${nodeMargin.toFixed(3)}`;
  dom['insp-margin'].style.color = nodeMargin <= 0 ? 'var(--err)' : nodeMargin < 0.5 ? 'var(--amber)' : 'var(--ok)';

  if (state.attnTrace.length > 0) {
    const attnIdx = Math.min(stepIdx, state.attnTrace.length - 1);
    const attn = state.attnTrace[attnIdx];
    const h1 = topAttentionTargets(attn, 0, focusId, circuit.num_nodes, circuit) || '—';
    const h2 = topAttentionTargets(attn, 1, focusId, circuit.num_nodes, circuit) || '—';
    dom['insp-attn-top'].innerHTML = `<span style="color:var(--h1-vermilion)">H1</span> ${h1} &nbsp; <span style="color:var(--h2-teal)">H2</span> ${h2}`;
  } else {
    dom['insp-attn-top'].textContent = 'Run 1+ loop step to inspect attention.';
  }
}

// ---------------------------------------------------------------------------
// Event wiring & boot
// ---------------------------------------------------------------------------

function bindEvents() {
  dom['circuit-selector'].querySelectorAll('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => loadCircuit(btn.dataset.circuit, { jumpToEnd: false }));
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

  // Noise & FP16 lab controls
  const syncNoiseChips = (sigma) => {
    document.querySelectorAll('.chip[data-sigma]').forEach((chip) => {
      chip.classList.toggle('active', Math.abs(Number(chip.dataset.sigma) - sigma) < 1e-6);
    });
  };

  dom['noise-sigma'].addEventListener('input', (e) => {
    state.noiseSigma = Number(e.target.value);
    syncNoiseChips(state.noiseSigma);
    runSimulation();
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

  // Backend toggle (only visible when WebGPU is available)
  dom['backend-switch'].querySelectorAll('.mini-seg').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.forceJS = btn.dataset.backend === 'js';
      dom['backend-switch'].querySelectorAll('.mini-seg').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
      runSimulation();
    });
  });

  // Clear pinned selection with Escape
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.selectedNodeId !== null) {
      state.selectedNodeId = null;
      renderAll();
    }
  });
}

async function init() {
  cacheDom();
  bindEvents();

  try {
    const artifacts = await loadArtifacts();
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
    loadCircuit('adder_4bit', { jumpToEnd: true });
  } catch (err) {
    dom['loading-overlay'].textContent = `Load error: ${err instanceof Error ? err.message : String(err)}`;
    dom['tel-backend'].textContent = 'Error';
    dom['tel-backend'].className = 'tel-value mono badge badge-err';
    console.error(err);
  }
}

init();
