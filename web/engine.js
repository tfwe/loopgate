// Pure ES module runtime for loopgate Phase 4.
// Works identically in browsers (WebGPU + JS fallback) and Node.js (parity tests)
// with zero top-level window/document/navigator accesses.

export const D_IN = 40;
export const D_MODEL = 40;
export const N_HEADS = 2;
export const D_HEAD = 8;
export const D_ATTN = 16;
export const D_FF = 32;
export const D_OUT = 40;
export const ADDR_BITS = 7;
export const MAX_NODES = 128;
export const ATTN_SCALE = 10.0;

export const CH_VAL = 31;
export const CH_SCRATCH_A = 32;
export const CH_SCRATCH_B = 33;
export const CH_CLK_PULSE = 34;

export const GATE_TYPE_ORDER = Object.freeze([
  'INPUT',
  'CONST0',
  'CONST1',
  'NOT',
  'AND',
  'OR',
  'NAND',
  'NOR',
  'XOR',
  'DFF',
]);

export const GATE_TYPE_TO_CH = Object.freeze(
  Object.fromEntries(GATE_TYPE_ORDER.map((gt, idx) => [gt, 21 + idx]))
);

// FFN neuron pairs implementing tau(z) = ReLU(z) - ReLU(z - 1) -> CH_VAL.
export const TAU_PAIR_INDICES = Object.freeze([6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26]);
const IS_TAU_PAIR = new Uint8Array(D_FF);
for (const idx of TAU_PAIR_INDICES) IS_TAU_PAIR[idx] = 1;

// Scratch buffers for exact IEEE-754 float32 <-> binary16 bit conversion.
const _f32Buf = new Float32Array(1);
const _u32Buf = new Uint32Array(_f32Buf.buffer);

/**
 * Round a finite number to IEEE-754 binary16 precision (round-to-nearest-even),
 * matching WGSL unpack2x16float(pack2x16float(vec2(clamp(x, -65504, 65504), 0))).x.
 */
export function quantizeF16(x) {
  let v = Math.fround(x);
  if (Number.isNaN(v)) return Number.NaN;
  if (v > 65504.0) v = 65504.0;
  else if (v < -65504.0) v = -65504.0;

  _f32Buf[0] = v;
  const bits = _u32Buf[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x7fffff;

  let h;
  if (exp === 0xff) {
    h = sign | 0x7c00 | (mant ? 0x0200 : 0);
  } else if (exp > 142) {
    h = sign | 0x7bff;
  } else if (exp < 113) {
    // Subnormal or underflow in binary16.
    if (exp < 102) {
      h = sign;
    } else {
      const m = mant | 0x800000;
      const shift = 113 - exp;
      const half = m >>> (shift + 13);
      const rem = m & ((1 << (shift + 13)) - 1);
      const halfway = 1 << (shift + 12);
      const roundUp = rem > halfway || (rem === halfway && (half & 1) === 1);
      h = sign | (half + (roundUp ? 1 : 0));
    }
  } else {
    const newExp = exp - 112;
    const roundBit = mant & 0x1000;
    const sticky = mant & 0x0fff;
    const truncated = mant >>> 13;
    const roundUp = roundBit !== 0 && (sticky !== 0 || (truncated & 1) === 1);
    const rounded = (newExp << 10) + truncated + (roundUp ? 1 : 0);
    h = sign | (rounded >= 0x7c00 ? 0x7bff : rounded);
  }

  // Decode binary16 back to float32.
  const hSign = (h & 0x8000) << 16;
  const hExp = (h >>> 10) & 0x1f;
  const hMant = h & 0x03ff;

  if (hExp === 0) {
    if (hMant === 0) {
      _u32Buf[0] = hSign;
      return _f32Buf[0];
    }
    let e = -14;
    let m = hMant;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    m &= 0x03ff;
    _u32Buf[0] = hSign | ((e + 127) << 23) | (m << 13);
    return _f32Buf[0];
  }
  if (hExp === 0x1f) {
    _u32Buf[0] = hSign | 0x7f800000 | (hMant << 13);
    return _f32Buf[0];
  }
  _u32Buf[0] = hSign | ((hExp + 112) << 23) | (hMant << 13);
  return _f32Buf[0];
}

function maybeQ16(x, fp16Sim) {
  return fp16Sim ? quantizeF16(x) : Math.fround(x);
}

/**
 * Deterministic 32-bit PCG hash matching web/shader.wgsl exactly.
 */
export function pcgHash(input) {
  const u = input >>> 0;
  const state = (Math.imul(u, 747796405) + 2891336453) >>> 0;
  const shift = ((state >>> 28) + 4) >>> 0;
  const xored = ((state >>> shift) ^ state) >>> 0;
  const word = Math.imul(xored, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

/**
 * Read weight at flat index with optional Box-Muller Gaussian noise and f16 rounding.
 */
export function weightAt(rawWeights, idx, noiseSigma = 0.0, noiseSeed = 1337, fp16Sim = false) {
  let w = Math.fround(rawWeights[idx]);
  if (noiseSigma > 0.0) {
    const seed = noiseSeed >>> 0;
    const h1 = pcgHash(((Math.imul(idx, 2) >>> 0) ^ seed) >>> 0);
    const h2 = pcgHash((((Math.imul(idx, 2) + 1) >>> 0) ^ seed) >>> 0);
    const u1 = Math.max(Math.fround(h1 / 4294967296.0), Math.fround(1e-7));
    const u2 = Math.fround(h2 / 4294967296.0);
    const z = Math.fround(
      Math.fround(Math.sqrt(Math.fround(-2.0 * Math.fround(Math.log(u1))))) *
        Math.fround(Math.cos(Math.fround(6.2831853 * u2)))
    );
    w = Math.fround(w + Math.fround(Math.fround(noiseSigma) * z));
  }
  return maybeQ16(w, fp16Sim);
}

/**
 * Pre-materialize all 8,352 weights once per rollout (bit-exact with weightAt).
 * Avoids repeating PCG/Box-Muller transcendental math across every node and loop step.
 */
export function materializeWeights(
  weights,
  { noiseSigma = 0.0, noiseSeed = 1337, fp16Sim = false } = {}
) {
  const raw = weights.raw;
  const out = new Float32Array(raw.length);
  for (let idx = 0; idx < raw.length; idx += 1) {
    out[idx] = weightAt(raw, idx, noiseSigma, noiseSeed, fp16Sim);
  }
  return out;
}

function buildSparseMatrix(wFlat, offset, rows, cols) {
  const rowLists = new Array(rows);
  for (let r = 0; r < rows; r += 1) {
    const base = offset + r * cols;
    const idxs = [];
    const vals = [];
    for (let c = 0; c < cols; c += 1) {
      const v = wFlat[base + c];
      if (v !== 0.0) {
        idxs.push(c);
        vals.push(v);
      }
    }
    rowLists[r] = { idxs: Int32Array.from(idxs), vals: Float32Array.from(vals) };
  }
  return rowLists;
}

function getCleanSparseCache(weights) {
  if (weights._cleanSparse) return weights._cleanSparse;
  const raw = weights.raw;
  const off = weights.offsets;
  const cache = {
    wq: buildSparseMatrix(raw, off.w_q, D_ATTN, D_MODEL),
    wk: buildSparseMatrix(raw, off.w_k, D_ATTN, D_MODEL),
    wv: buildSparseMatrix(raw, off.w_v, D_ATTN, D_MODEL),
    wo: buildSparseMatrix(raw, off.w_o, D_MODEL, D_ATTN),
    w1: buildSparseMatrix(raw, off.w1, D_FF, D_MODEL),
    w2: buildSparseMatrix(raw, off.w2, D_MODEL, D_FF),
    b1: raw.subarray(off.b1, off.b1 + D_FF),
  };
  weights._cleanSparse = cache;
  return cache;
}

/**
 * Distance from the linear transition ramp (0, 1) of tau(z) = ReLU(z) - ReLU(z - 1).
 * Positive values sit safely in the saturated flat region; <= 0 means active drift.
 */
export function tauBandMargin(z) {
  if (z >= 1.0) return z - 1.0;
  if (z <= 0.0) return -z;
  return -Math.min(z, 1.0 - z);
}

// ---------------------------------------------------------------------------
// Circuit encoding / decoding helpers (matching src/circuit_encode.py)
// ---------------------------------------------------------------------------

export function encodeNodeId(nodeId) {
  if (!Number.isInteger(nodeId) || nodeId < 0 || nodeId >= MAX_NODES) {
    throw new Error(`nodeId out of range [0, ${MAX_NODES}): ${nodeId}`);
  }
  const vec = new Float32Array(ADDR_BITS);
  for (let bit = 0; bit < ADDR_BITS; bit += 1) {
    vec[bit] = ((nodeId >>> bit) & 1) === 1 ? 1.0 : -1.0;
  }
  return vec;
}

export function encodeCircuit(
  circuit,
  inputs,
  { clkPulse = 0, dffState = null, initialVals = null } = {}
) {
  const numNodes = circuit.num_nodes;
  if (numNodes < 1 || numNodes > MAX_NODES) {
    throw new Error(`Circuit must have 1..${MAX_NODES} nodes, got ${numNodes}`);
  }

  const inputMap = new Map();
  if (Array.isArray(inputs)) {
    if (inputs.length !== circuit.input_ids.length) {
      throw new Error(
        `Expected ${circuit.input_ids.length} inputs for ${circuit.name}, got ${inputs.length}`
      );
    }
    circuit.input_ids.forEach((id, idx) => inputMap.set(id, inputs[idx] ? 1.0 : 0.0));
  } else if (inputs && typeof inputs === 'object') {
    for (const id of circuit.input_ids) {
      inputMap.set(id, inputs[id] ? 1.0 : 0.0);
    }
  }

  const dffMap = new Map();
  if (dffState && typeof dffState === 'object') {
    for (const id of circuit.dff_ids || []) {
      dffMap.set(id, dffState[id] ? 1.0 : 0.0);
    }
  }

  const clkVal = clkPulse ? 1.0 : 0.0;
  const h = new Float32Array(numNodes * D_MODEL);

  for (const node of circuit.nodes) {
    const nid = node.id;
    const base = nid * D_MODEL;
    const fa = node.fanin_a !== null && node.fanin_a !== undefined ? node.fanin_a : nid;
    const fb = node.fanin_b !== null && node.fanin_b !== undefined ? node.fanin_b : nid;

    for (let bit = 0; bit < ADDR_BITS; bit += 1) {
      h[base + bit] = ((nid >>> bit) & 1) === 1 ? 1.0 : -1.0;
      h[base + 7 + bit] = ((fa >>> bit) & 1) === 1 ? 1.0 : -1.0;
      h[base + 14 + bit] = ((fb >>> bit) & 1) === 1 ? 1.0 : -1.0;
    }

    const gtCh = GATE_TYPE_TO_CH[node.gate_type];
    if (gtCh === undefined) {
      throw new Error(`Unknown gate_type: ${node.gate_type}`);
    }
    h[base + gtCh] = 1.0;

    if (initialVals !== null && initialVals !== undefined) {
      h[base + CH_VAL] = Math.fround(initialVals[nid]);
    } else if (node.gate_type === 'INPUT') {
      h[base + CH_VAL] = inputMap.get(nid) ?? 0.0;
    } else if (node.gate_type === 'CONST1') {
      h[base + CH_VAL] = 1.0;
    } else if (node.gate_type === 'DFF') {
      h[base + CH_VAL] = dffMap.get(nid) ?? 0.0;
    } else {
      h[base + CH_VAL] = 0.0;
    }

    h[base + CH_SCRATCH_A] = 0.0;
    h[base + CH_SCRATCH_B] = 0.0;
    h[base + CH_CLK_PULSE] = clkVal;
  }

  return h;
}

export function setCircuitInputs(h, circuit, inputs) {
  const out = new Float32Array(h);
  if (Array.isArray(inputs)) {
    if (inputs.length !== circuit.input_ids.length) {
      throw new Error(`Expected ${circuit.input_ids.length} inputs, got ${inputs.length}`);
    }
    circuit.input_ids.forEach((id, idx) => {
      out[id * D_MODEL + CH_VAL] = inputs[idx] ? 1.0 : 0.0;
    });
  } else {
    for (const id of circuit.input_ids) {
      if (Object.prototype.hasOwnProperty.call(inputs, id)) {
        out[id * D_MODEL + CH_VAL] = inputs[id] ? 1.0 : 0.0;
      }
    }
  }
  return out;
}

export function setClkPulse(h, numNodes, clkPulse) {
  const out = new Float32Array(h);
  const v = clkPulse ? 1.0 : 0.0;
  for (let i = 0; i < numNodes; i += 1) {
    out[i * D_MODEL + CH_CLK_PULSE] = v;
  }
  return out;
}

export function extractNodeVals(h, numNodes) {
  const vals = new Array(numNodes);
  for (let i = 0; i < numNodes; i += 1) {
    vals[i] = h[i * D_MODEL + CH_VAL];
  }
  return vals;
}

export function decodeNodes(h, numNodes, threshold = 0.5) {
  const bits = new Array(numNodes);
  for (let i = 0; i < numNodes; i += 1) {
    bits[i] = h[i * D_MODEL + CH_VAL] >= threshold ? 1 : 0;
  }
  return bits;
}

export function decodeOutputs(h, circuit, threshold = 0.5) {
  const bits = decodeNodes(h, circuit.num_nodes, threshold);
  return circuit.output_ids.map((oid) => bits[oid]);
}

export function maxAbsScratch(h, numNodes) {
  let maxVal = 0.0;
  for (let i = 0; i < numNodes; i += 1) {
    const base = i * D_MODEL;
    const sa = Math.abs(h[base + CH_SCRATCH_A]);
    const sb = Math.abs(h[base + CH_SCRATCH_B]);
    if (sa > maxVal) maxVal = sa;
    if (sb > maxVal) maxVal = sb;
  }
  return maxVal;
}

// ---------------------------------------------------------------------------
// Exact digital-logic oracle helpers (matching src/sim_oracle.py)
// ---------------------------------------------------------------------------

function evalGate(gateType, a, b) {
  switch (gateType) {
    case 'NOT':
      return 1 - a;
    case 'AND':
      return a & b;
    case 'OR':
      return a | b;
    case 'NAND':
      return 1 - (a & b);
    case 'NOR':
      return 1 - (a | b);
    case 'XOR':
      return a ^ b;
    default:
      throw new Error(`Unsupported combinational gate: ${gateType}`);
  }
}

export function oracleInitState(circuit, inputs, dffState = null) {
  const bits = new Array(circuit.num_nodes).fill(0);
  for (const node of circuit.nodes) {
    if (node.gate_type === 'CONST1') bits[node.id] = 1;
    else if (node.gate_type === 'DFF' && dffState && dffState[node.id] !== undefined) {
      bits[node.id] = dffState[node.id] ? 1 : 0;
    }
  }
  circuit.input_ids.forEach((id, idx) => {
    bits[id] = inputs[idx] ? 1 : 0;
  });
  return bits;
}

export function oracleTick(circuit, prevBits) {
  const nxt = prevBits.slice();
  for (const node of circuit.nodes) {
    const gt = node.gate_type;
    if (gt === 'INPUT' || gt === 'DFF') nxt[node.id] = prevBits[node.id] ? 1 : 0;
    else if (gt === 'CONST0') nxt[node.id] = 0;
    else if (gt === 'CONST1') nxt[node.id] = 1;
    else if (gt === 'NOT') nxt[node.id] = 1 - (prevBits[node.fanin_a] ? 1 : 0);
    else nxt[node.id] = evalGate(gt, prevBits[node.fanin_a] ? 1 : 0, prevBits[node.fanin_b] ? 1 : 0);
  }
  return nxt;
}

export function oracleClockStep(circuit, prevBits) {
  // On clk_pulse = 1, the transformer evaluates DFF capture AND combinational gates simultaneously.
  const nxt = oracleTick(circuit, prevBits);
  for (const node of circuit.nodes) {
    if (node.gate_type === 'DFF') {
      nxt[node.id] = prevBits[node.fanin_a] ? 1 : 0;
    }
  }
  return nxt;
}

export function oracleCombinationalTrace(circuit, inputs, numSteps) {
  const trace = [];
  let cur = oracleInitState(circuit, inputs);
  trace.push(cur);
  for (let t = 0; t < numSteps; t += 1) {
    cur = oracleTick(circuit, cur);
    trace.push(cur);
  }
  return trace;
}

// ---------------------------------------------------------------------------
// Artifact parsing and loading
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Weight-Space ISA catalog (146 nonzero looped-block weights) & surgical ablation
// ---------------------------------------------------------------------------

export const WEIGHT_SPACE_TOTAL_NNZ = 146;

export const WEIGHT_SPACE_ISA = Object.freeze([
  {
    id: 'head0_fanin_a',
    group: 'attn',
    label: 'head0_fanin_a',
    location: 'Head 0 (0..7)',
    nnz: 16,
    equation: 'Q=fanin_a, K=self_id, V=val -> scratch_a',
    failureHint: 'Head 0 muted: fanin_a pointer bus severed (scratch_a stays 0).',
    kind: 'head',
    headIndex: 0,
  },
  {
    id: 'head1_fanin_b',
    group: 'attn',
    label: 'head1_fanin_b',
    location: 'Head 1 (8..15)',
    nnz: 16,
    equation: 'Q=fanin_b, K=self_id, V=val -> scratch_b',
    failureHint: 'Head 1 muted: fanin_b pointer bus severed (scratch_b stays 0).',
    kind: 'head',
    headIndex: 1,
  },
  {
    id: 'wipe_scratch_a',
    group: 'erase',
    label: 'wipe_scratch_a',
    location: 'FFN n 0..1',
    nnz: 4,
    equation: '-ReLU(s_a) + ReLU(-s_a) = -s_a',
    failureHint: 'Residual scratch_a never resets to 0 — accumulates across steps and saturates gates.',
    kind: 'ffn',
    neurons: [0, 1],
  },
  {
    id: 'wipe_scratch_b',
    group: 'erase',
    label: 'wipe_scratch_b',
    location: 'FFN n 2..3',
    nnz: 4,
    equation: '-ReLU(s_b) + ReLU(-s_b) = -s_b',
    failureHint: 'Residual scratch_b never resets to 0 — accumulates across steps and saturates gates.',
    kind: 'ffn',
    neurons: [2, 3],
  },
  {
    id: 'clear_val',
    group: 'erase',
    label: 'clear_val',
    location: 'FFN n 4..5',
    nnz: 4,
    equation: '-ReLU(val) + ReLU(-val) = -val',
    failureHint: 'Stale val is never erased — outputs accumulate unboundedly instead of overwriting.',
    kind: 'ffn',
    neurons: [4, 5],
  },
  {
    id: 'gate_INPUT',
    group: 'alu',
    label: 'gate_INPUT',
    location: 'FFN n 6..7',
    nnz: 8,
    equation: '+tau(4*val + 8*is_IN - 9.5)',
    failureHint: 'INPUT pins stop holding their driven bit and collapse to 0 after step 1.',
    kind: 'ffn',
    neurons: [6, 7],
  },
  {
    id: 'gate_CONST1',
    group: 'alu',
    label: 'gate_CONST1',
    location: 'FFN n 8..9',
    nnz: 6,
    equation: '+tau(4*is_CONST1 - 1.5)',
    failureHint: 'CONST1 nodes lose their constant 1 drive and drop to 0.',
    kind: 'ffn',
    neurons: [8, 9],
  },
  {
    id: 'gate_NOT',
    group: 'alu',
    label: 'gate_NOT',
    location: 'FFN n 10..11',
    nnz: 8,
    equation: '+tau(-4*s_a + 8*is_NOT - 5.5)',
    failureHint: 'All NOT inverters stop firing and output 0.',
    kind: 'ffn',
    neurons: [10, 11],
  },
  {
    id: 'gate_AND',
    group: 'alu',
    label: 'gate_AND',
    location: 'FFN n 12..13',
    nnz: 10,
    equation: '+tau(4*s_a + 4*s_b + 8*is_AND - 13.5)',
    failureHint: 'All AND gates output 0 (carry chains and product terms break).',
    kind: 'ffn',
    neurons: [12, 13],
  },
  {
    id: 'gate_OR',
    group: 'alu',
    label: 'gate_OR',
    location: 'FFN n 14..15',
    nnz: 10,
    equation: '+tau(4*s_a + 4*s_b + 12*is_OR - 13.5)',
    failureHint: 'All OR gates output 0.',
    kind: 'ffn',
    neurons: [14, 15],
  },
  {
    id: 'gate_NAND',
    group: 'alu',
    label: 'gate_NAND',
    location: 'FFN n 16..17',
    nnz: 10,
    equation: '+tau(-4*s_a - 4*s_b + 12*is_NAND - 5.5)',
    failureHint: 'All NAND gates output 0.',
    kind: 'ffn',
    neurons: [16, 17],
  },
  {
    id: 'gate_NOR',
    group: 'alu',
    label: 'gate_NOR',
    location: 'FFN n 18..19',
    nnz: 10,
    equation: '+tau(-4*s_a - 4*s_b + 8*is_NOR - 5.5)',
    failureHint: 'All NOR gates output 0.',
    kind: 'ffn',
    neurons: [18, 19],
  },
  {
    id: 'gate_XOR_or',
    group: 'alu',
    label: 'gate_XOR_or',
    location: 'FFN n 20..21',
    nnz: 10,
    equation: '+tau(4*s_a + 4*s_b + 12*is_XOR - 13.5)',
    failureHint: 'Positive +OR half of XOR muted: XOR outputs 0 or -1 when a=b=1.',
    kind: 'ffn',
    neurons: [20, 21],
  },
  {
    id: 'gate_XOR_and',
    group: 'alu',
    label: 'gate_XOR_and',
    location: 'FFN n 22..23',
    nnz: 10,
    equation: '-tau(4*s_a + 4*s_b + 8*is_XOR - 13.5)',
    failureHint: 'Negative -AND half muted: every XOR gate degrades into an OR gate (1 XOR 1 -> 1).',
    kind: 'ffn',
    neurons: [22, 23],
  },
  {
    id: 'gate_DFF_hold',
    group: 'alu',
    label: 'gate_DFF_hold',
    location: 'FFN n 24..25',
    nnz: 10,
    equation: '+tau(4*val - 4*clk + 8*is_DFF - 9.5)',
    failureHint: 'DFF hold muted: flip-flops lose their stored state whenever clk = 0.',
    kind: 'ffn',
    neurons: [24, 25],
  },
  {
    id: 'gate_DFF_capture',
    group: 'alu',
    label: 'gate_DFF_capture',
    location: 'FFN n 26..27',
    nnz: 10,
    equation: '+tau(4*s_a + 4*clk + 8*is_DFF - 13.5)',
    failureHint: 'DFF capture muted: flip-flops ignore fanin_a on rising clk = 1 pulses.',
    kind: 'ffn',
    neurons: [26, 27],
  },
]);

const WEIGHT_SPACE_ISA_BY_ID = new Map(WEIGHT_SPACE_ISA.map((item) => [item.id, item]));

/**
 * Return a shallow-cloned weights bundle whose flat FP32 buffer has all weights
 * belonging to `mutedIds` surgically zeroed out. Works identically on WebGPU & JS.
 */
export function buildAblatedWeights(baseWeights, mutedIds = []) {
  const mutedSet = mutedIds instanceof Set ? mutedIds : new Set(mutedIds);
  const raw = new Float32Array(baseWeights.raw);
  const off = baseWeights.offsets;
  let ablatedNnz = 0;

  const zeroIndex = (idx) => {
    if (raw[idx] !== 0.0) {
      ablatedNnz += 1;
      raw[idx] = 0.0;
    }
  };

  for (const id of mutedSet) {
    const prim = WEIGHT_SPACE_ISA_BY_ID.get(id);
    if (!prim) continue;
    if (prim.kind === 'head') {
      const h0 = prim.headIndex * D_HEAD;
      const h1 = h0 + D_HEAD;
      for (let r = h0; r < h1; r += 1) {
        for (let c = 0; c < D_MODEL; c += 1) {
          zeroIndex(off.w_q + r * D_MODEL + c);
          zeroIndex(off.w_k + r * D_MODEL + c);
          zeroIndex(off.w_v + r * D_MODEL + c);
        }
      }
      for (let r = 0; r < D_MODEL; r += 1) {
        for (let c = h0; c < h1; c += 1) {
          zeroIndex(off.w_o + r * D_ATTN + c);
        }
      }
    } else if (prim.kind === 'ffn') {
      for (const n of prim.neurons) {
        for (let c = 0; c < D_MODEL; c += 1) {
          zeroIndex(off.w1 + n * D_MODEL + c);
        }
        zeroIndex(off.b1 + n);
        for (let r = 0; r < D_MODEL; r += 1) {
          zeroIndex(off.w2 + r * D_FF + n);
        }
      }
    }
  }

  const tensors = {};
  for (const entry of baseWeights.meta.tensors) {
    tensors[entry.name] = raw.subarray(entry.float_offset, entry.float_offset + entry.numel);
  }

  return {
    ...baseWeights,
    ...tensors,
    raw,
    _cleanSparse: null,
    ablatedIds: Array.from(mutedSet),
    ablatedNnz,
    activeNnz: WEIGHT_SPACE_TOTAL_NNZ - ablatedNnz,
  };
}

export function parseWeightsBuffer(arrayBuffer, meta) {
  if (arrayBuffer.byteLength !== meta.byte_size) {
    throw new Error(`weights.bin byteLength ${arrayBuffer.byteLength} != meta byte_size ${meta.byte_size}`);
  }
  const raw = new Float32Array(arrayBuffer.slice(0));
  if (raw.length !== meta.param_count) {
    throw new Error(`weights.bin float count ${raw.length} != meta param_count ${meta.param_count}`);
  }

  const tensors = {};
  const offsets = {};
  for (const entry of meta.tensors) {
    offsets[entry.name] = entry.float_offset;
    tensors[entry.name] = raw.subarray(entry.float_offset, entry.float_offset + entry.numel);
  }

  return {
    raw,
    meta,
    offsets,
    paramCount: meta.param_count,
    byteSize: meta.byte_size,
    attnScale: meta.attn_scale,
    ...tensors,
  };
}

export async function loadArtifacts({
  weightsUrl = '../artifacts/weights.bin',
  metaUrl = '../artifacts/model_meta.json',
  goldenUrl = '../artifacts/golden_trace.json',
  shaderUrl = './shader.wgsl',
} = {}) {
  const [weightsRes, metaRes, goldenRes, shaderRes] = await Promise.all([
    fetch(weightsUrl),
    fetch(metaUrl),
    fetch(goldenUrl),
    fetch(shaderUrl),
  ]);

  if (!weightsRes.ok) throw new Error(`Failed to fetch ${weightsUrl}: ${weightsRes.status}`);
  if (!metaRes.ok) throw new Error(`Failed to fetch ${metaUrl}: ${metaRes.status}`);
  if (!goldenRes.ok) throw new Error(`Failed to fetch ${goldenUrl}: ${goldenRes.status}`);
  if (!shaderRes.ok) throw new Error(`Failed to fetch ${shaderUrl}: ${shaderRes.status}`);

  const [weightsBuf, meta, golden, shaderCode] = await Promise.all([
    weightsRes.arrayBuffer(),
    metaRes.json(),
    goldenRes.json(),
    shaderRes.text(),
  ]);

  const weights = parseWeightsBuffer(weightsBuf, meta);
  return { weights, meta, golden, shaderCode };
}

// ---------------------------------------------------------------------------
// Linear helper & tau(z) snapping-margin analyzer
// ---------------------------------------------------------------------------

export function applyLinear(x, numNodes, weight, outDim, inDim) {
  const out = new Float32Array(numNodes * outDim);
  for (let i = 0; i < numNodes; i += 1) {
    const xBase = i * inDim;
    const oBase = i * outDim;
    for (let o = 0; o < outDim; o += 1) {
      let acc = 0.0;
      const wBase = o * inDim;
      for (let k = 0; k < inDim; k += 1) {
        acc = Math.fround(acc + Math.fround(x[xBase + k] * weight[wBase + k]));
      }
      out[oBase + o] = acc;
    }
  }
  return out;
}

/**
 * Compute per-node and worst-case tau(z) snapping margins from a step's input state
 * and softmax attention probabilities. Shared by both WebGPU and JS backends.
 */
export function computeTauMargins(
  hState,
  attnProbs,
  numNodes,
  weights,
  { noiseSigma = 0.0, noiseSeed = 1337, fp16Sim = false, wFlat = null } = {}
) {
  const wf = wFlat || materializeWeights(weights, { noiseSigma, noiseSeed, fp16Sim });
  const offV = weights.offsets.w_v;
  const offO = weights.offsets.w_o;
  const offW1 = weights.offsets.w1;
  const offB1 = weights.offsets.b1;
  const useSparse = noiseSigma === 0.0 && !fp16Sim && !wFlat;
  const sp = useSparse ? getCleanSparseCache(weights) : null;

  // Compute v_all for all nodes: shape (numNodes, D_ATTN)
  const vAll = new Float32Array(numNodes * D_ATTN);
  for (let i = 0; i < numNodes; i += 1) {
    const hBase = i * D_MODEL;
    const vBase = i * D_ATTN;
    if (sp) {
      for (let row = 0; row < D_ATTN; row += 1) {
        const { idxs, vals } = sp.wv[row];
        let acc = 0.0;
        for (let t = 0; t < idxs.length; t += 1) {
          acc = Math.fround(acc + Math.fround(hState[hBase + idxs[t]] * vals[t]));
        }
        vAll[vBase + row] = acc;
      }
    } else if (!fp16Sim) {
      for (let row = 0; row < D_ATTN; row += 1) {
        let acc = 0.0;
        const wBase = offV + row * D_MODEL;
        for (let d = 0; d < D_MODEL; d += 1) {
          acc = Math.fround(acc + Math.fround(hState[hBase + d] * wf[wBase + d]));
        }
        vAll[vBase + row] = acc;
      }
    } else {
      for (let row = 0; row < D_ATTN; row += 1) {
        let acc = 0.0;
        const wBase = offV + row * D_MODEL;
        for (let d = 0; d < D_MODEL; d += 1) {
          const hv = quantizeF16(hState[hBase + d]);
          acc = quantizeF16(acc + quantizeF16(hv * wf[wBase + d]));
        }
        vAll[vBase + row] = acc;
      }
    }
  }

  const nodeMargins = new Array(numNodes);
  const hMid = new Float32Array(D_MODEL);
  const ctx = new Float32Array(D_ATTN);
  let minMargin = Number.POSITIVE_INFINITY;

  for (let i = 0; i < numNodes; i += 1) {
    ctx.fill(0.0);
    for (let head = 0; head < N_HEADS; head += 1) {
      const pBase = (head * numNodes + i) * numNodes;
      const cBase = head * D_HEAD;
      for (let j = 0; j < numNodes; j += 1) {
        const p = attnProbs[pBase + j];
        if (p === 0.0) continue;
        const vBase = j * D_ATTN + cBase;
        if (!fp16Sim) {
          for (let hd = 0; hd < D_HEAD; hd += 1) {
            ctx[cBase + hd] = Math.fround(ctx[cBase + hd] + Math.fround(p * vAll[vBase + hd]));
          }
        } else {
          for (let hd = 0; hd < D_HEAD; hd += 1) {
            ctx[cBase + hd] = quantizeF16(ctx[cBase + hd] + quantizeF16(p * vAll[vBase + hd]));
          }
        }
      }
    }

    const hBase = i * D_MODEL;
    if (sp) {
      for (let d = 0; d < D_MODEL; d += 1) {
        const { idxs, vals } = sp.wo[d];
        let acc = 0.0;
        for (let t = 0; t < idxs.length; t += 1) {
          acc = Math.fround(acc + Math.fround(ctx[idxs[t]] * vals[t]));
        }
        hMid[d] = Math.fround(hState[hBase + d] + acc);
      }
    } else if (!fp16Sim) {
      for (let d = 0; d < D_MODEL; d += 1) {
        let acc = 0.0;
        const oBase = offO + d * D_ATTN;
        for (let c = 0; c < D_ATTN; c += 1) {
          acc = Math.fround(acc + Math.fround(ctx[c] * wf[oBase + c]));
        }
        hMid[d] = Math.fround(hState[hBase + d] + acc);
      }
    } else {
      for (let d = 0; d < D_MODEL; d += 1) {
        let acc = 0.0;
        const oBase = offO + d * D_ATTN;
        for (let c = 0; c < D_ATTN; c += 1) {
          acc = quantizeF16(acc + quantizeF16(ctx[c] * wf[oBase + c]));
        }
        hMid[d] = quantizeF16(quantizeF16(hState[hBase + d]) + acc);
      }
    }

    let nodeMin = Number.POSITIVE_INFINITY;
    for (let tIdx = 0; tIdx < TAU_PAIR_INDICES.length; tIdx += 1) {
      const pairIdx = TAU_PAIR_INDICES[tIdx];
      let z;
      if (sp) {
        z = sp.b1[pairIdx];
        const { idxs, vals } = sp.w1[pairIdx];
        for (let t = 0; t < idxs.length; t += 1) {
          z = Math.fround(z + Math.fround(hMid[idxs[t]] * vals[t]));
        }
      } else if (!fp16Sim) {
        z = wf[offB1 + pairIdx];
        const w1Base = offW1 + pairIdx * D_MODEL;
        for (let d = 0; d < D_MODEL; d += 1) {
          z = Math.fround(z + Math.fround(hMid[d] * wf[w1Base + d]));
        }
      } else {
        z = wf[offB1 + pairIdx];
        const w1Base = offW1 + pairIdx * D_MODEL;
        for (let d = 0; d < D_MODEL; d += 1) {
          z = quantizeF16(z + quantizeF16(hMid[d] * wf[w1Base + d]));
        }
      }
      const margin = tauBandMargin(z);
      if (margin < nodeMin) nodeMin = margin;
    }

    nodeMargins[i] = nodeMin;
    if (nodeMin < minMargin) minMargin = nodeMin;
  }

  return { minMargin, nodeMargins };
}

// ---------------------------------------------------------------------------
// Pure-JS Float32Array reference engine (mirrors web/shader.wgsl exactly)
// ---------------------------------------------------------------------------

export function stepJS(
  hIn,
  numNodes,
  weights,
  {
    attnScale = ATTN_SCALE,
    noiseSigma = 0.0,
    noiseSeed = 1337,
    fp16Sim = false,
    wFlat = null,
    computeMargins = true,
  } = {}
) {
  const wf = wFlat || materializeWeights(weights, { noiseSigma, noiseSeed, fp16Sim });
  const offQ = weights.offsets.w_q;
  const offK = weights.offsets.w_k;
  const offV = weights.offsets.w_v;
  const offO = weights.offsets.w_o;
  const offW1 = weights.offsets.w1;
  const offB1 = weights.offsets.b1;
  const offW2 = weights.offsets.w2;
  const useSparse = noiseSigma === 0.0 && !fp16Sim && !wFlat;
  const sp = useSparse ? getCleanSparseCache(weights) : null;

  const hQ = fp16Sim ? new Float32Array(numNodes * D_MODEL) : hIn;
  if (fp16Sim) {
    for (let i = 0; i < numNodes * D_MODEL; i += 1) {
      hQ[i] = quantizeF16(hIn[i]);
    }
  }

  const qAll = new Float32Array(numNodes * D_ATTN);
  const kAll = new Float32Array(numNodes * D_ATTN);
  const vAll = new Float32Array(numNodes * D_ATTN);
  const attnProbs = new Float32Array(N_HEADS * numNodes * numNodes);
  const ctxAll = new Float32Array(numNodes * D_ATTN);
  const scores = new Float32Array(numNodes);
  const exps = new Float32Array(numNodes);

  const scaleF = fp16Sim ? quantizeF16(attnScale) : Math.fround(attnScale);

  // Project Q, K, V once and compute softmax attention per head.
  for (let head = 0; head < N_HEADS; head += 1) {
    const rowBase = head * D_HEAD;
    for (let i = 0; i < numNodes; i += 1) {
      const hBase = i * D_MODEL;
      const outBase = i * D_ATTN + rowBase;
      if (sp) {
        for (let hd = 0; hd < D_HEAD; hd += 1) {
          const row = rowBase + hd;
          let qAcc = 0.0;
          const qr = sp.wq[row];
          for (let t = 0; t < qr.idxs.length; t += 1) {
            qAcc = Math.fround(qAcc + Math.fround(hQ[hBase + qr.idxs[t]] * qr.vals[t]));
          }
          let kAcc = 0.0;
          const kr = sp.wk[row];
          for (let t = 0; t < kr.idxs.length; t += 1) {
            kAcc = Math.fround(kAcc + Math.fround(hQ[hBase + kr.idxs[t]] * kr.vals[t]));
          }
          let vAcc = 0.0;
          const vr = sp.wv[row];
          for (let t = 0; t < vr.idxs.length; t += 1) {
            vAcc = Math.fround(vAcc + Math.fround(hQ[hBase + vr.idxs[t]] * vr.vals[t]));
          }
          qAll[outBase + hd] = qAcc;
          kAll[outBase + hd] = kAcc;
          vAll[outBase + hd] = vAcc;
        }
      } else if (!fp16Sim) {
        for (let hd = 0; hd < D_HEAD; hd += 1) {
          const row = rowBase + hd;
          let qAcc = 0.0;
          let kAcc = 0.0;
          let vAcc = 0.0;
          const qOff = offQ + row * D_MODEL;
          const kOff = offK + row * D_MODEL;
          const vOff = offV + row * D_MODEL;
          for (let d = 0; d < D_MODEL; d += 1) {
            const hv = hQ[hBase + d];
            qAcc = Math.fround(qAcc + Math.fround(hv * wf[qOff + d]));
            kAcc = Math.fround(kAcc + Math.fround(hv * wf[kOff + d]));
            vAcc = Math.fround(vAcc + Math.fround(hv * wf[vOff + d]));
          }
          qAll[outBase + hd] = qAcc;
          kAll[outBase + hd] = kAcc;
          vAll[outBase + hd] = vAcc;
        }
      } else {
        for (let hd = 0; hd < D_HEAD; hd += 1) {
          const row = rowBase + hd;
          let qAcc = 0.0;
          let kAcc = 0.0;
          let vAcc = 0.0;
          const qOff = offQ + row * D_MODEL;
          const kOff = offK + row * D_MODEL;
          const vOff = offV + row * D_MODEL;
          for (let d = 0; d < D_MODEL; d += 1) {
            const hv = hQ[hBase + d];
            qAcc = quantizeF16(qAcc + quantizeF16(hv * wf[qOff + d]));
            kAcc = quantizeF16(kAcc + quantizeF16(hv * wf[kOff + d]));
            vAcc = quantizeF16(vAcc + quantizeF16(hv * wf[vOff + d]));
          }
          qAll[outBase + hd] = qAcc;
          kAll[outBase + hd] = kAcc;
          vAll[outBase + hd] = vAcc;
        }
      }
    }

    for (let i = 0; i < numNodes; i += 1) {
      const qBase = i * D_ATTN + rowBase;
      let maxScore = -1e30;
      if (!fp16Sim) {
        const q0 = qAll[qBase], q1 = qAll[qBase + 1], q2 = qAll[qBase + 2], q3 = qAll[qBase + 3];
        const q4 = qAll[qBase + 4], q5 = qAll[qBase + 5], q6 = qAll[qBase + 6], q7 = qAll[qBase + 7];
        for (let j = 0; j < numNodes; j += 1) {
          const kBase = j * D_ATTN + rowBase;
          let dot = Math.fround(q0 * kAll[kBase]);
          dot = Math.fround(dot + Math.fround(q1 * kAll[kBase + 1]));
          dot = Math.fround(dot + Math.fround(q2 * kAll[kBase + 2]));
          dot = Math.fround(dot + Math.fround(q3 * kAll[kBase + 3]));
          dot = Math.fround(dot + Math.fround(q4 * kAll[kBase + 4]));
          dot = Math.fround(dot + Math.fround(q5 * kAll[kBase + 5]));
          dot = Math.fround(dot + Math.fround(q6 * kAll[kBase + 6]));
          dot = Math.fround(dot + Math.fround(q7 * kAll[kBase + 7]));
          const s = Math.fround(dot * scaleF);
          scores[j] = s;
          if (s > maxScore) maxScore = s;
        }

        let sumExp = 0.0;
        for (let j = 0; j < numNodes; j += 1) {
          const diff = Math.fround(scores[j] - maxScore);
          const e = diff < -88.0 ? 0.0 : Math.fround(Math.exp(diff));
          exps[j] = e;
          sumExp = Math.fround(sumExp + e);
        }

        const attnRow = (head * numNodes + i) * numNodes;
        const cBase = i * D_ATTN + rowBase;
        for (let j = 0; j < numNodes; j += 1) {
          const p = Math.fround(exps[j] / sumExp);
          attnProbs[attnRow + j] = p;
          if (p === 0.0) continue;
          const vBase = j * D_ATTN + rowBase;
          for (let hd = 0; hd < D_HEAD; hd += 1) {
            ctxAll[cBase + hd] = Math.fround(ctxAll[cBase + hd] + Math.fround(p * vAll[vBase + hd]));
          }
        }
      } else {
        for (let j = 0; j < numNodes; j += 1) {
          const kBase = j * D_ATTN + rowBase;
          let dot = 0.0;
          for (let hd = 0; hd < D_HEAD; hd += 1) {
            dot = quantizeF16(dot + quantizeF16(qAll[qBase + hd] * kAll[kBase + hd]));
          }
          const s = quantizeF16(dot * scaleF);
          scores[j] = s;
          if (s > maxScore) maxScore = s;
        }

        let sumExp = 0.0;
        for (let j = 0; j < numNodes; j += 1) {
          const e = quantizeF16(Math.exp(quantizeF16(scores[j] - maxScore)));
          exps[j] = e;
          sumExp = quantizeF16(sumExp + e);
        }

        const attnRow = (head * numNodes + i) * numNodes;
        const cBase = i * D_ATTN + rowBase;
        for (let j = 0; j < numNodes; j += 1) {
          const p = quantizeF16(exps[j] / sumExp);
          attnProbs[attnRow + j] = p;
          const vBase = j * D_ATTN + rowBase;
          for (let hd = 0; hd < D_HEAD; hd += 1) {
            ctxAll[cBase + hd] = quantizeF16(
              ctxAll[cBase + hd] + quantizeF16(p * vAll[vBase + hd])
            );
          }
        }
      }
    }
  }

  // Residual attention projection, FFN, and residual FFN output + tau(z) margins.
  const hOut = new Float32Array(numNodes * D_MODEL);
  const hMid = new Float32Array(D_MODEL);
  const ffHid = new Float32Array(D_FF);
  const nodeMargins = computeMargins ? new Array(numNodes) : null;
  let minTauMargin = Number.POSITIVE_INFINITY;

  for (let i = 0; i < numNodes; i += 1) {
    const hBase = i * D_MODEL;
    const cBase = i * D_ATTN;
    if (sp) {
      for (let d = 0; d < D_MODEL; d += 1) {
        const { idxs, vals } = sp.wo[d];
        let acc = 0.0;
        for (let t = 0; t < idxs.length; t += 1) {
          acc = Math.fround(acc + Math.fround(ctxAll[cBase + idxs[t]] * vals[t]));
        }
        hMid[d] = Math.fround(hQ[hBase + d] + acc);
      }

      let nodeMin = Number.POSITIVE_INFINITY;
      for (let m = 0; m < D_FF; m += 1) {
        let acc = sp.b1[m];
        const { idxs, vals } = sp.w1[m];
        for (let t = 0; t < idxs.length; t += 1) {
          acc = Math.fround(acc + Math.fround(hMid[idxs[t]] * vals[t]));
        }
        if (computeMargins && IS_TAU_PAIR[m]) {
          const margin = tauBandMargin(acc);
          if (margin < nodeMin) nodeMin = margin;
        }
        ffHid[m] = acc > 0.0 ? acc : 0.0;
      }
      if (computeMargins) {
        nodeMargins[i] = nodeMin;
        if (nodeMin < minTauMargin) minTauMargin = nodeMin;
      }

      for (let d = 0; d < D_MODEL; d += 1) {
        const { idxs, vals } = sp.w2[d];
        let acc = 0.0;
        for (let t = 0; t < idxs.length; t += 1) {
          acc = Math.fround(acc + Math.fround(ffHid[idxs[t]] * vals[t]));
        }
        hOut[hBase + d] = Math.fround(hMid[d] + acc);
      }
    } else if (!fp16Sim) {
      for (let d = 0; d < D_MODEL; d += 1) {
        let acc = 0.0;
        const oOff = offO + d * D_ATTN;
        for (let c = 0; c < D_ATTN; c += 1) {
          acc = Math.fround(acc + Math.fround(ctxAll[cBase + c] * wf[oOff + c]));
        }
        hMid[d] = Math.fround(hQ[hBase + d] + acc);
      }

      let nodeMin = Number.POSITIVE_INFINITY;
      for (let m = 0; m < D_FF; m += 1) {
        let acc = wf[offB1 + m];
        const w1Off = offW1 + m * D_MODEL;
        for (let d = 0; d < D_MODEL; d += 1) {
          acc = Math.fround(acc + Math.fround(hMid[d] * wf[w1Off + d]));
        }
        if (computeMargins && IS_TAU_PAIR[m]) {
          const margin = tauBandMargin(acc);
          if (margin < nodeMin) nodeMin = margin;
        }
        ffHid[m] = acc > 0.0 ? acc : 0.0;
      }
      if (computeMargins) {
        nodeMargins[i] = nodeMin;
        if (nodeMin < minTauMargin) minTauMargin = nodeMin;
      }

      for (let d = 0; d < D_MODEL; d += 1) {
        let acc = 0.0;
        const w2Off = offW2 + d * D_FF;
        for (let m = 0; m < D_FF; m += 1) {
          acc = Math.fround(acc + Math.fround(ffHid[m] * wf[w2Off + m]));
        }
        hOut[hBase + d] = Math.fround(hMid[d] + acc);
      }
    } else {
      for (let d = 0; d < D_MODEL; d += 1) {
        let acc = 0.0;
        const oOff = offO + d * D_ATTN;
        for (let c = 0; c < D_ATTN; c += 1) {
          acc = quantizeF16(acc + quantizeF16(ctxAll[cBase + c] * wf[oOff + c]));
        }
        hMid[d] = quantizeF16(hQ[hBase + d] + acc);
      }

      let nodeMin = Number.POSITIVE_INFINITY;
      for (let m = 0; m < D_FF; m += 1) {
        let acc = wf[offB1 + m];
        const w1Off = offW1 + m * D_MODEL;
        for (let d = 0; d < D_MODEL; d += 1) {
          acc = quantizeF16(acc + quantizeF16(hMid[d] * wf[w1Off + d]));
        }
        if (computeMargins && IS_TAU_PAIR[m]) {
          const margin = tauBandMargin(acc);
          if (margin < nodeMin) nodeMin = margin;
        }
        ffHid[m] = acc > 0.0 ? acc : 0.0;
      }
      if (computeMargins) {
        nodeMargins[i] = nodeMin;
        if (nodeMin < minTauMargin) minTauMargin = nodeMin;
      }

      for (let d = 0; d < D_MODEL; d += 1) {
        let acc = 0.0;
        const w2Off = offW2 + d * D_FF;
        for (let m = 0; m < D_FF; m += 1) {
          acc = quantizeF16(acc + quantizeF16(ffHid[m] * wf[w2Off + m]));
        }
        hOut[hBase + d] = quantizeF16(hMid[d] + acc);
      }
    }
  }

  return {
    hOut,
    attnProbs,
    minTauMargin: computeMargins ? minTauMargin : 1.5,
    nodeMargins: nodeMargins || [],
  };
}

export function runJS(x, numNodes, weights, numSteps, opts = {}) {
  const {
    attnScale = weights.attnScale ?? ATTN_SCALE,
    noiseSigma = 0.0,
    noiseSeed = 1337,
    fp16Sim = false,
    wFlat = null,
    computeMargins = true,
  } = opts;

  const t0 = performance.now();
  const useCachedSparse = noiseSigma === 0.0 && !fp16Sim && !wFlat;
  const effectiveWFlat = useCachedSparse
    ? null
    : (wFlat || materializeWeights(weights, { noiseSigma, noiseSeed, fp16Sim }));

  let h = applyLinear(x, numNodes, weights.w_embed, D_MODEL, D_IN);
  const trace = [new Float32Array(h)];
  const attnTrace = [];
  const stepMargins = [];
  let minTauMargin = Number.POSITIVE_INFINITY;

  for (let s = 0; s < numSteps; s += 1) {
    const res = stepJS(h, numNodes, weights, {
      attnScale,
      noiseSigma,
      noiseSeed,
      fp16Sim,
      wFlat: effectiveWFlat,
      computeMargins,
    });
    h = res.hOut;
    trace.push(new Float32Array(h));
    attnTrace.push(res.attnProbs);
    if (computeMargins) {
      stepMargins.push({ minMargin: res.minTauMargin, nodeMargins: res.nodeMargins });
      if (res.minTauMargin < minTauMargin) minTauMargin = res.minTauMargin;
    }
  }

  const y = applyLinear(h, numNodes, weights.w_out, D_OUT, D_MODEL);
  const computeMs = performance.now() - t0;

  return {
    y,
    trace,
    attnTrace,
    stepMargins,
    minTauMargin: numSteps > 0 && computeMargins ? minTauMargin : 1.5,
    computeMs,
    backend: 'js-f32',
  };
}

/**
 * Execute `numCycles` clocked cycles (each: `settleSteps` at clk=0 + 1 capture at clk=1).
 * Pre-materializes weights once for JS fallback and computes exact tau(z) margins on capture ticks.
 */
export async function runClockedCycles(
  engine,
  h0,
  circuit,
  numCycles,
  {
    settleSteps = 1,
    noiseSigma = 0.0,
    noiseSeed = 1337,
    fp16Sim = false,
    forceJS = false,
  } = {}
) {
  const numNodes = circuit.num_nodes;
  const effSettle = Math.max(1, settleSteps);
  const useJS = !engine.webgpuAvailable || forceJS;
  const wFlat = useJS && (noiseSigma !== 0.0 || fp16Sim)
    ? materializeWeights(engine.weights, { noiseSigma, noiseSeed, fp16Sim })
    : null;

  let h = setClkPulse(h0, numNodes, 0);
  const states = [new Float32Array(h)];
  const captureAttn = [];
  const cycleMargins = [];
  let minTauMargin = Number.POSITIVE_INFINITY;
  let totalMs = 0.0;
  let backend = useJS ? 'js-f32' : 'webgpu-f32';

  for (let c = 0; c < numCycles; c += 1) {
    const settleRes = await engine.runSteps(setClkPulse(h, numNodes, 0), numNodes, effSettle, {
      noiseSigma,
      noiseSeed,
      fp16Sim,
      forceJS,
      wFlat,
      computeMargins: false,
    });
    const capRes = await engine.runSteps(
      setClkPulse(settleRes.trace[effSettle], numNodes, 1),
      numNodes,
      1,
      {
        noiseSigma,
        noiseSeed,
        fp16Sim,
        forceJS,
        wFlat,
        computeMargins: true,
      }
    );

    h = setClkPulse(capRes.trace[1], numNodes, 0);
    states.push(new Float32Array(h));
    captureAttn.push(capRes.attnTrace[0]);
    const marginObj = capRes.stepMargins[0] || { minMargin: capRes.minTauMargin, nodeMargins: [] };
    cycleMargins.push(marginObj);
    if (marginObj.minMargin < minTauMargin) minTauMargin = marginObj.minMargin;
    totalMs += settleRes.computeMs + capRes.computeMs;
    backend = capRes.backend;
  }

  return {
    states,
    captureAttn,
    cycleMargins,
    minTauMargin: Number.isFinite(minTauMargin) ? minTauMargin : 1.5,
    computeMs: totalMs,
    backend,
  };
}

// ---------------------------------------------------------------------------
// WebGPU engine with graceful pure-JS fallback
// ---------------------------------------------------------------------------

function alignTo(size, alignment) {
  return Math.ceil(size / alignment) * alignment;
}

export class LoopgateEngine {
  constructor(weights, shaderCode) {
    this.weights = weights;
    this.shaderCode = shaderCode;
    this.device = null;
    this.pipeline = null;
    this.weightsBuf = null;
    this.backend = 'js-f32';
    this.webgpuAvailable = false;
    this.fallbackReason = null;
  }

  static async create(weights, shaderCode, { preferWebGPU = true } = {}) {
    const engine = new LoopgateEngine(weights, shaderCode);
    if (!preferWebGPU) {
      engine.fallbackReason = 'JS fallback requested';
      return engine;
    }
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      engine.fallbackReason = 'WebGPU API unavailable in this browser';
      return engine;
    }

    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) {
        engine.fallbackReason = 'No compatible WebGPU adapter found';
        return engine;
      }
      const device = await adapter.requestDevice();
      if (device.lost && typeof device.lost.then === 'function') {
        device.lost.then((info) => {
          const msg = info && info.message
            ? `WebGPU device lost (${info.reason || 'unknown'}): ${info.message}`
            : `WebGPU device lost (${(info && info.reason) || 'unknown'})`;
          engine._handleDeviceLost(msg);
        });
      }
      const module = device.createShaderModule({ label: 'loopgate-f32', code: shaderCode });

      if (typeof module.getCompilationInfo === 'function') {
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter((m) => m.type === 'error');
        if (errors.length > 0) {
          throw new Error(errors.map((e) => `L${e.lineNum}: ${e.message}`).join('; '));
        }
      }

      const pipeline = device.createComputePipeline({
        label: 'loopgate-step-pipeline',
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });

      // Upload the 8,352 FP32 weights (33,408 bytes) once to a GPU storage buffer.
      const weightsBuf = device.createBuffer({
        label: 'loopgate-weights',
        size: alignTo(weights.raw.byteLength, 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(weightsBuf, 0, weights.raw);

      engine.device = device;
      engine.pipeline = pipeline;
      engine.weightsBuf = weightsBuf;
      engine.webgpuAvailable = true;
      engine.backend = 'webgpu-f32';
    } catch (err) {
      engine.fallbackReason = err instanceof Error ? err.message : String(err);
      engine.backend = 'js-f32';
    }
    return engine;
  }

  _handleDeviceLost(reason) {
    if (this.weightsBuf) {
      try {
        this.weightsBuf.destroy();
      } catch (_err) {
        // Ignore teardown errors on an already-lost device.
      }
    }
    this.device = null;
    this.pipeline = null;
    this.weightsBuf = null;
    this.webgpuAvailable = false;
    this.backend = 'js-f32';
    this.fallbackReason = reason || 'WebGPU device lost';
  }

  setWeights(weights) {
    this.weights = weights;
    if (this.webgpuAvailable && this.device && this.weightsBuf) {
      this.device.queue.writeBuffer(this.weightsBuf, 0, weights.raw);
    }
  }


  async runSteps(x, numNodes, numSteps, opts = {}) {
    const {
      attnScale = this.weights.attnScale ?? ATTN_SCALE,
      noiseSigma = 0.0,
      noiseSeed = 1337,
      fp16Sim = false,
      forceJS = false,
      wFlat = null,
      computeMargins = true,
    } = opts;

    if (!this.webgpuAvailable || !this.device || !this.pipeline || forceJS) {
      return runJS(x, numNodes, this.weights, numSteps, {
        attnScale,
        noiseSigma,
        noiseSeed,
        fp16Sim,
        wFlat,
        computeMargins,
      });
    }

    const h0 = applyLinear(x, numNodes, this.weights.w_embed, D_MODEL, D_IN);
    if (numSteps <= 0) {
      return {
        y: applyLinear(h0, numNodes, this.weights.w_out, D_OUT, D_MODEL),
        trace: [new Float32Array(h0)],
        attnTrace: [],
        stepMargins: [],
        minTauMargin: 1.5,
        computeMs: 0.0,
        backend: 'webgpu-f32',
      };
    }

    const device = this.device;
    const stateBytes = numNodes * D_MODEL * 4;
    const attnBytes = N_HEADS * numNodes * numNodes * 4;
    const stateStride = alignTo(stateBytes, 256);
    const attnStride = alignTo(attnBytes, 256);

    let stateA = null;
    let stateB = null;
    let attnBuf = null;
    let traceReadBuf = null;
    let attnReadBuf = null;
    const paramsBufs = [];

    const cleanupBuffers = () => {
      for (const buf of [stateA, stateB, attnBuf, traceReadBuf, attnReadBuf, ...paramsBufs]) {
        if (!buf) continue;
        try {
          buf.destroy();
        } catch (_err) {
          // Ignore destroy errors after device loss.
        }
      }
    };

    try {
      stateA = device.createBuffer({
        size: alignTo(stateBytes, 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      stateB = device.createBuffer({
        size: alignTo(stateBytes, 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      attnBuf = device.createBuffer({
        size: alignTo(attnBytes, 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      traceReadBuf = device.createBuffer({
        size: stateStride * numSteps,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      attnReadBuf = device.createBuffer({
        size: attnStride * numSteps,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      // Allocate one 32-byte uniform buffer per step so a single CommandEncoder can run all R steps.
      const layout = this.pipeline.getBindGroupLayout(0);

      device.queue.writeBuffer(stateA, 0, h0);

      const encoder = device.createCommandEncoder({ label: 'loopgate-run' });
      const t0 = performance.now();

      for (let s = 0; s < numSteps; s += 1) {
        const inBuf = s % 2 === 0 ? stateA : stateB;
        const outBuf = s % 2 === 0 ? stateB : stateA;

        const paramData = new ArrayBuffer(32);
        const u32 = new Uint32Array(paramData);
        const f32 = new Float32Array(paramData);
        u32[0] = numNodes >>> 0;
        u32[1] = s >>> 0;
        u32[2] = noiseSeed >>> 0;
        u32[3] = fp16Sim ? 1 : 0;
        f32[4] = attnScale;
        f32[5] = noiseSigma;
        u32[6] = 0;
        u32[7] = 0;

        const pBuf = device.createBuffer({
          size: 32,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(pBuf, 0, paramData);
        paramsBufs.push(pBuf);

        const bg = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: pBuf } },
            { binding: 1, resource: { buffer: this.weightsBuf } },
            { binding: 2, resource: { buffer: inBuf } },
            { binding: 3, resource: { buffer: outBuf } },
            { binding: 4, resource: { buffer: attnBuf } },
          ],
        });

        const pass = encoder.beginComputePass({ label: `loopgate-step-${s}` });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(1, 1, 1);
        pass.end();

        encoder.copyBufferToBuffer(outBuf, 0, traceReadBuf, s * stateStride, stateBytes);
        encoder.copyBufferToBuffer(attnBuf, 0, attnReadBuf, s * attnStride, attnBytes);
      }

      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      const computeMs = performance.now() - t0;

      await Promise.all([
        traceReadBuf.mapAsync(GPUMapMode.READ),
        attnReadBuf.mapAsync(GPUMapMode.READ),
      ]);

      const traceMapped = new Uint8Array(traceReadBuf.getMappedRange());
      const attnMapped = new Uint8Array(attnReadBuf.getMappedRange());

      const trace = [new Float32Array(h0)];
      const attnTrace = [];
      const stepMargins = [];
      let minTauMargin = Number.POSITIVE_INFINITY;

      const effectiveWFlat = computeMargins
        ? (wFlat || (noiseSigma === 0.0 && !fp16Sim ? null : materializeWeights(this.weights, { noiseSigma, noiseSeed, fp16Sim })))
        : null;

      for (let s = 0; s < numSteps; s += 1) {
        const hSlice = traceMapped.slice(s * stateStride, s * stateStride + stateBytes);
        const aSlice = attnMapped.slice(s * attnStride, s * attnStride + attnBytes);
        const hArr = new Float32Array(hSlice.buffer);
        const aArr = new Float32Array(aSlice.buffer);
        trace.push(hArr);
        attnTrace.push(aArr);
        if (computeMargins) {
          const m = computeTauMargins(trace[s], aArr, numNodes, this.weights, {
            noiseSigma,
            noiseSeed,
            fp16Sim,
            wFlat: effectiveWFlat,
          });
          stepMargins.push(m);
          if (m.minMargin < minTauMargin) minTauMargin = m.minMargin;
        }
      }

      traceReadBuf.unmap();
      attnReadBuf.unmap();

      const y = applyLinear(trace[numSteps], numNodes, this.weights.w_out, D_OUT, D_MODEL);

      return {
        y,
        trace,
        attnTrace,
        stepMargins,
        minTauMargin: computeMargins && Number.isFinite(minTauMargin) ? minTauMargin : 1.5,
        computeMs,
        backend: 'webgpu-f32',
      };
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      this._handleDeviceLost(`WebGPU execution failed: ${reason}`);
      return runJS(x, numNodes, this.weights, numSteps, {
        attnScale,
        noiseSigma,
        noiseSeed,
        fp16Sim,
        wFlat,
        computeMargins,
      });
    } finally {
      cleanupBuffers();
    }
  }
}
