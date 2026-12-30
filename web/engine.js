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
  { noiseSigma = 0.0, noiseSeed = 1337, fp16Sim = false } = {}
) {
  const raw = weights.raw;
  const offV = weights.offsets.w_v;
  const offO = weights.offsets.w_o;
  const offW1 = weights.offsets.w1;
  const offB1 = weights.offsets.b1;

  // Compute v_all for all nodes: shape (numNodes, D_ATTN)
  const vAll = new Float32Array(numNodes * D_ATTN);
  for (let i = 0; i < numNodes; i += 1) {
    const hBase = i * D_MODEL;
    const vBase = i * D_ATTN;
    for (let row = 0; row < D_ATTN; row += 1) {
      let acc = 0.0;
      const wBase = offV + row * D_MODEL;
      for (let d = 0; d < D_MODEL; d += 1) {
        const hv = maybeQ16(hState[hBase + d], fp16Sim);
        const wv = weightAt(raw, wBase + d, noiseSigma, noiseSeed, fp16Sim);
        acc = maybeQ16(acc + maybeQ16(hv * wv, fp16Sim), fp16Sim);
      }
      vAll[vBase + row] = acc;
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
        const vBase = j * D_ATTN + cBase;
        for (let hd = 0; hd < D_HEAD; hd += 1) {
          ctx[cBase + hd] = maybeQ16(
            ctx[cBase + hd] + maybeQ16(p * vAll[vBase + hd], fp16Sim),
            fp16Sim
          );
        }
      }
    }

    const hBase = i * D_MODEL;
    for (let d = 0; d < D_MODEL; d += 1) {
      let acc = 0.0;
      const oBase = offO + d * D_ATTN;
      for (let c = 0; c < D_ATTN; c += 1) {
        const wo = weightAt(raw, oBase + c, noiseSigma, noiseSeed, fp16Sim);
        acc = maybeQ16(acc + maybeQ16(ctx[c] * wo, fp16Sim), fp16Sim);
      }
      const hv = maybeQ16(hState[hBase + d], fp16Sim);
      hMid[d] = maybeQ16(hv + acc, fp16Sim);
    }

    let nodeMin = Number.POSITIVE_INFINITY;
    for (const pairIdx of TAU_PAIR_INDICES) {
      let z = weightAt(raw, offB1 + pairIdx, noiseSigma, noiseSeed, fp16Sim);
      const w1Base = offW1 + pairIdx * D_MODEL;
      for (let d = 0; d < D_MODEL; d += 1) {
        const w1v = weightAt(raw, w1Base + d, noiseSigma, noiseSeed, fp16Sim);
        z = maybeQ16(z + maybeQ16(hMid[d] * w1v, fp16Sim), fp16Sim);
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
  { attnScale = ATTN_SCALE, noiseSigma = 0.0, noiseSeed = 1337, fp16Sim = false } = {}
) {
  const raw = weights.raw;
  const offQ = weights.offsets.w_q;
  const offK = weights.offsets.w_k;
  const offV = weights.offsets.w_v;
  const offO = weights.offsets.w_o;
  const offW1 = weights.offsets.w1;
  const offB1 = weights.offsets.b1;
  const offW2 = weights.offsets.w2;

  const hQ = new Float32Array(numNodes * D_MODEL);
  for (let i = 0; i < numNodes * D_MODEL; i += 1) {
    hQ[i] = maybeQ16(hIn[i], fp16Sim);
  }

  const qAll = new Float32Array(numNodes * D_ATTN);
  const kAll = new Float32Array(numNodes * D_ATTN);
  const vAll = new Float32Array(numNodes * D_ATTN);
  const attnProbs = new Float32Array(N_HEADS * numNodes * numNodes);
  const ctxAll = new Float32Array(numNodes * D_ATTN);

  const scaleF = maybeQ16(attnScale, fp16Sim);

  // Project Q, K, V once using the exact same w_at sequence as shader.wgsl.
  for (let head = 0; head < N_HEADS; head += 1) {
    const rowBase = head * D_HEAD;
    for (let i = 0; i < numNodes; i += 1) {
      const hBase = i * D_MODEL;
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
          qAcc = maybeQ16(qAcc + maybeQ16(hv * weightAt(raw, qOff + d, noiseSigma, noiseSeed, fp16Sim), fp16Sim), fp16Sim);
          kAcc = maybeQ16(kAcc + maybeQ16(hv * weightAt(raw, kOff + d, noiseSigma, noiseSeed, fp16Sim), fp16Sim), fp16Sim);
          vAcc = maybeQ16(vAcc + maybeQ16(hv * weightAt(raw, vOff + d, noiseSigma, noiseSeed, fp16Sim), fp16Sim), fp16Sim);
        }

        const outIdx = i * D_ATTN + row;
        qAll[outIdx] = qAcc;
        kAll[outIdx] = kAcc;
        vAll[outIdx] = vAcc;
      }
    }

    // Softmax attention per query node.
    const scores = new Float32Array(numNodes);
    for (let i = 0; i < numNodes; i += 1) {
      const qBase = i * D_ATTN + rowBase;
      let maxScore = -1e30;
      for (let j = 0; j < numNodes; j += 1) {
        const kBase = j * D_ATTN + rowBase;
        let dot = 0.0;
        for (let hd = 0; hd < D_HEAD; hd += 1) {
          dot = maybeQ16(dot + maybeQ16(qAll[qBase + hd] * kAll[kBase + hd], fp16Sim), fp16Sim);
        }
        const s = maybeQ16(dot * scaleF, fp16Sim);
        scores[j] = s;
        if (s > maxScore) maxScore = s;
      }

      let sumExp = 0.0;
      const exps = new Float32Array(numNodes);
      for (let j = 0; j < numNodes; j += 1) {
        const e = maybeQ16(Math.exp(maybeQ16(scores[j] - maxScore, fp16Sim)), fp16Sim);
        exps[j] = e;
        sumExp = maybeQ16(sumExp + e, fp16Sim);
      }

      const attnRow = (head * numNodes + i) * numNodes;
      const cBase = i * D_ATTN + rowBase;
      for (let j = 0; j < numNodes; j += 1) {
        const p = maybeQ16(exps[j] / sumExp, fp16Sim);
        attnProbs[attnRow + j] = p;
        const vBase = j * D_ATTN + rowBase;
        for (let hd = 0; hd < D_HEAD; hd += 1) {
          ctxAll[cBase + hd] = maybeQ16(
            ctxAll[cBase + hd] + maybeQ16(p * vAll[vBase + hd], fp16Sim),
            fp16Sim
          );
        }
      }
    }
  }

  // Residual attention projection, FFN, and residual FFN output + tau(z) margins.
  const hOut = new Float32Array(numNodes * D_MODEL);
  const hMid = new Float32Array(D_MODEL);
  const ffHid = new Float32Array(D_FF);
  const nodeMargins = new Array(numNodes);
  let minTauMargin = Number.POSITIVE_INFINITY;

  for (let i = 0; i < numNodes; i += 1) {
    const hBase = i * D_MODEL;
    const cBase = i * D_ATTN;
    for (let d = 0; d < D_MODEL; d += 1) {
      let acc = 0.0;
      const oOff = offO + d * D_ATTN;
      for (let c = 0; c < D_ATTN; c += 1) {
        acc = maybeQ16(acc + maybeQ16(ctxAll[cBase + c] * weightAt(raw, oOff + c, noiseSigma, noiseSeed, fp16Sim), fp16Sim), fp16Sim);
      }
      hMid[d] = maybeQ16(hQ[hBase + d] + acc, fp16Sim);
    }

    let nodeMin = Number.POSITIVE_INFINITY;
    for (let m = 0; m < D_FF; m += 1) {
      let acc = weightAt(raw, offB1 + m, noiseSigma, noiseSeed, fp16Sim);
      const w1Off = offW1 + m * D_MODEL;
      for (let d = 0; d < D_MODEL; d += 1) {
        acc = maybeQ16(acc + maybeQ16(hMid[d] * weightAt(raw, w1Off + d, noiseSigma, noiseSeed, fp16Sim), fp16Sim), fp16Sim);
      }
      if (TAU_PAIR_INDICES.includes(m)) {
        const margin = tauBandMargin(acc);
        if (margin < nodeMin) nodeMin = margin;
      }
      ffHid[m] = acc > 0.0 ? acc : 0.0;
    }

    nodeMargins[i] = nodeMin;
    if (nodeMin < minTauMargin) minTauMargin = nodeMin;

    for (let d = 0; d < D_MODEL; d += 1) {
      let acc = 0.0;
      const w2Off = offW2 + d * D_FF;
      for (let m = 0; m < D_FF; m += 1) {
        acc = maybeQ16(acc + maybeQ16(ffHid[m] * weightAt(raw, w2Off + m, noiseSigma, noiseSeed, fp16Sim), fp16Sim), fp16Sim);
      }
      hOut[hBase + d] = maybeQ16(hMid[d] + acc, fp16Sim);
    }
  }

  return { hOut, attnProbs, minTauMargin, nodeMargins };
}

export function runJS(x, numNodes, weights, numSteps, opts = {}) {
  const {
    attnScale = weights.attnScale ?? ATTN_SCALE,
    noiseSigma = 0.0,
    noiseSeed = 1337,
    fp16Sim = false,
  } = opts;

  const t0 = performance.now();
  let h = applyLinear(x, numNodes, weights.w_embed, D_MODEL, D_IN);
  const trace = [new Float32Array(h)];
  const attnTrace = [];
  const stepMargins = [];
  let minTauMargin = Number.POSITIVE_INFINITY;

  for (let s = 0; s < numSteps; s += 1) {
    const res = stepJS(h, numNodes, weights, { attnScale, noiseSigma, noiseSeed, fp16Sim });
    h = res.hOut;
    trace.push(new Float32Array(h));
    attnTrace.push(res.attnProbs);
    stepMargins.push({ minMargin: res.minTauMargin, nodeMargins: res.nodeMargins });
    if (res.minTauMargin < minTauMargin) minTauMargin = res.minTauMargin;
  }

  const y = applyLinear(h, numNodes, weights.w_out, D_OUT, D_MODEL);
  const computeMs = performance.now() - t0;

  return {
    y,
    trace,
    attnTrace,
    stepMargins,
    minTauMargin: numSteps > 0 ? minTauMargin : 1.5,
    computeMs,
    backend: 'js-f32',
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

  async runSteps(x, numNodes, numSteps, opts = {}) {
    const {
      attnScale = this.weights.attnScale ?? ATTN_SCALE,
      noiseSigma = 0.0,
      noiseSeed = 1337,
      fp16Sim = false,
      forceJS = false,
    } = opts;

    if (!this.webgpuAvailable || !this.device || !this.pipeline || forceJS) {
      return runJS(x, numNodes, this.weights, numSteps, {
        attnScale,
        noiseSigma,
        noiseSeed,
        fp16Sim,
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

      for (let s = 0; s < numSteps; s += 1) {
        const hSlice = traceMapped.slice(s * stateStride, s * stateStride + stateBytes);
        const aSlice = attnMapped.slice(s * attnStride, s * attnStride + attnBytes);
        const hArr = new Float32Array(hSlice.buffer);
        const aArr = new Float32Array(aSlice.buffer);
        const m = computeTauMargins(trace[s], aArr, numNodes, this.weights, {
          noiseSigma,
          noiseSeed,
          fp16Sim,
        });
        trace.push(hArr);
        attnTrace.push(aArr);
        stepMargins.push(m);
        if (m.minMargin < minTauMargin) minTauMargin = m.minMargin;
      }

      traceReadBuf.unmap();
      attnReadBuf.unmap();

      const y = applyLinear(trace[numSteps], numNodes, this.weights.w_out, D_OUT, D_MODEL);

      return {
        y,
        trace,
        attnTrace,
        stepMargins,
        minTauMargin,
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
      });
    } finally {
      cleanupBuffers();
    }
  }
}
