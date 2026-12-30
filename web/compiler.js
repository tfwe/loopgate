// Pure ES module boolean & sequential logic DSL compiler for loopgate.
// Mirrors src/logic_compiler.py identically with zero DOM dependencies.

import { MAX_NODES } from './engine.js';

const IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const TOKEN_RE = /\s*(?:([A-Za-z_][A-Za-z0-9_]*)|([01])|([|&^~!(),]))/y;

const UNARY_FUNCS = new Set(['NOT']);
const BINARY_FUNCS = new Set(['AND', 'OR', 'NAND', 'NOR', 'XOR']);

export const CUSTOM_PRESETS = Object.freeze([
  {
    key: 'full_adder',
    label: 'Full Adder',
    source: [
      '# 1-bit Full Adder',
      'input a, b, cin',
      'axb = a ^ b',
      'sum = axb ^ cin',
      'cout = (a & b) | (axb & cin)',
      'output sum, cout',
    ].join('\n'),
  },
  {
    key: 'mul_2bit',
    label: '2-bit Mul',
    source: [
      '# 2-bit Unsigned Multiplier (A * B)',
      'input a0, a1, b0, b1',
      'p0 = a0 & b0',
      't1 = a1 & b0',
      't2 = a0 & b1',
      'p1 = t1 ^ t2',
      'c1 = t1 & t2',
      't3 = a1 & b1',
      'p2 = t3 ^ c1',
      'p3 = t3 & c1',
      'output p0, p1, p2, p3',
    ].join('\n'),
  },
  {
    key: 'lfsr_4bit',
    label: '4-bit LFSR',
    source: [
      '# 4-bit Maximal-Length LFSR PRNG (period 15)',
      'dff q0 = q3 ^ q2',
      'dff q1 = q0',
      'dff q2 = q1',
      'dff q3 = q2',
      'init q0 = 1',
      'output q0, q1, q2, q3',
    ].join('\n'),
  },
  {
    key: 'counter_3bit',
    label: '3-bit Ctr',
    source: [
      '# 3-bit Synchronous Binary Up-Counter',
      'dff q0 = ~q0',
      'dff q1 = q1 ^ q0',
      'dff q2 = q2 ^ (q1 & q0)',
      'output q0, q1, q2',
    ].join('\n'),
  },
  {
    key: 'majority_3bit',
    label: 'Majority',
    source: [
      '# 3-input Majority Voter',
      'input a, b, c',
      'maj = (a & b) | (b & c) | (a & c)',
      'output maj',
    ].join('\n'),
  },
]);

export class LogicCompileError extends Error {
  constructor(message) {
    super(message);
    this.name = 'LogicCompileError';
  }
}

function stripComment(line) {
  const slash = line.indexOf('//');
  const hash = line.indexOf('#');
  let cut = line.length;
  if (slash !== -1 && slash < cut) cut = slash;
  if (hash !== -1 && hash < cut) cut = hash;
  return line.slice(0, cut);
}

function splitNameList(raw, lineNo, directive) {
  const names = raw.trim().split(/[\s,]+/).filter(Boolean);
  if (names.length === 0) {
    throw new LogicCompileError(`Line ${lineNo}: '${directive}' requires at least one signal name`);
  }
  for (const name of names) {
    if (!IDENT_RE.test(name)) {
      throw new LogicCompileError(`Line ${lineNo}: invalid identifier '${name}' in '${directive}'`);
    }
  }
  return names;
}

function tokenizeExpr(expr, lineNo) {
  const tokens = [];
  let pos = 0;
  while (pos < expr.length) {
    if (/\s/.test(expr[pos])) {
      pos += 1;
      continue;
    }
    TOKEN_RE.lastIndex = pos;
    const m = TOKEN_RE.exec(expr);
    if (!m || TOKEN_RE.lastIndex === pos) {
      const bad = expr.slice(pos, pos + 12).trim();
      throw new LogicCompileError(`Line ${lineNo}: unexpected token near '${bad}'`);
    }
    if (m[1] !== undefined) tokens.push(['IDENT', m[1]]);
    else if (m[2] !== undefined) tokens.push(['BIT', m[2]]);
    else tokens.push(['SYM', m[3]]);
    pos = TOKEN_RE.lastIndex;
  }
  if (tokens.length === 0) {
    throw new LogicCompileError(`Line ${lineNo}: empty expression`);
  }
  return tokens;
}

function computeCombinationalDepth(nodes) {
  const memo = new Map();
  const visiting = new Set();

  function depth(nid) {
    if (memo.has(nid)) return memo.get(nid);
    const node = nodes[nid];
    const gt = node.gate_type;
    if (gt === 'INPUT' || gt === 'CONST0' || gt === 'CONST1' || gt === 'DFF') {
      memo.set(nid, 0);
      return 0;
    }
    if (visiting.has(nid)) {
      throw new LogicCompileError(`Combinational cycle detected involving node ${nid}`);
    }
    visiting.add(nid);
    const deps = [];
    if (node.fanin_a !== null && node.fanin_a !== undefined) deps.push(depth(node.fanin_a));
    if (node.fanin_b !== null && node.fanin_b !== undefined) deps.push(depth(node.fanin_b));
    visiting.delete(nid);
    const d = 1 + (deps.length ? Math.max(...deps) : 0);
    memo.set(nid, d);
    return d;
  }

  let maxD = 0;
  for (const node of nodes) {
    const d = depth(node.id);
    if (d > maxD) maxD = d;
  }
  return maxD;
}

class ExprParser {
  constructor(tokens, lineNo, nodes, env, constCache, wireName) {
    this.tokens = tokens;
    this.pos = 0;
    this.lineNo = lineNo;
    this.nodes = nodes;
    this.env = env;
    this.constCache = constCache;
    this.wireName = wireName;
    this.tmpIdx = 0;
  }

  nextName(suffix) {
    this.tmpIdx += 1;
    return `${this.wireName}_${suffix}${this.tmpIdx}`;
  }

  addNode(gateType, faninA, faninB, name) {
    const id = this.nodes.length;
    this.nodes.push({ id, gate_type: gateType, fanin_a: faninA, fanin_b: faninB, name });
    return id;
  }

  peek() {
    return this.pos < this.tokens.length ? this.tokens[this.pos] : null;
  }

  consume() {
    return this.tokens[this.pos++];
  }

  expectSym(sym) {
    const tok = this.peek();
    if (!tok || tok[0] !== 'SYM' || tok[1] !== sym) {
      const got = tok ? `'${tok[1]}'` : 'end of expression';
      throw new LogicCompileError(`Line ${this.lineNo}: expected '${sym}', got ${got}`);
    }
    this.consume();
  }

  getConst(bit) {
    if (!this.constCache.has(bit)) {
      const nid = this.addNode(bit === 0 ? 'CONST0' : 'CONST1', null, null, bit === 0 ? 'c0' : 'c1');
      this.constCache.set(bit, nid);
    }
    return this.constCache.get(bit);
  }

  parse() {
    const nid = this.parseOr();
    const trailing = this.peek();
    if (trailing) {
      throw new LogicCompileError(`Line ${this.lineNo}: unexpected trailing token '${trailing[1]}'`);
    }
    return nid;
  }

  parseOr() {
    let left = this.parseXor();
    while (this.peek() && this.peek()[0] === 'SYM' && this.peek()[1] === '|') {
      this.consume();
      const right = this.parseXor();
      left = this.addNode('OR', left, right, this.nextName('or'));
    }
    return left;
  }

  parseXor() {
    let left = this.parseAnd();
    while (this.peek() && this.peek()[0] === 'SYM' && this.peek()[1] === '^') {
      this.consume();
      const right = this.parseAnd();
      left = this.addNode('XOR', left, right, this.nextName('xor'));
    }
    return left;
  }

  parseAnd() {
    let left = this.parseUnary();
    while (this.peek() && this.peek()[0] === 'SYM' && this.peek()[1] === '&') {
      this.consume();
      const right = this.parseUnary();
      left = this.addNode('AND', left, right, this.nextName('and'));
    }
    return left;
  }

  parseUnary() {
    const tok = this.peek();
    if (tok && tok[0] === 'SYM' && (tok[1] === '~' || tok[1] === '!')) {
      this.consume();
      const op = this.parseUnary();
      return this.addNode('NOT', op, null, this.nextName('not'));
    }
    return this.parsePrimary();
  }

  parsePrimary() {
    const tok = this.peek();
    if (!tok) {
      throw new LogicCompileError(`Line ${this.lineNo}: unexpected end of expression`);
    }
    const [kind, val] = tok;
    if (kind === 'SYM' && val === '(') {
      this.consume();
      const inner = this.parseOr();
      this.expectSym(')');
      return inner;
    }
    if (kind === 'BIT') {
      this.consume();
      return this.getConst(Number(val));
    }
    if (kind === 'IDENT') {
      this.consume();
      const next = this.peek();
      if (next && next[0] === 'SYM' && next[1] === '(') {
        const fn = val.toUpperCase();
        this.consume();
        if (UNARY_FUNCS.has(fn)) {
          const argA = this.parseOr();
          this.expectSym(')');
          return this.addNode('NOT', argA, null, this.nextName('not'));
        }
        if (BINARY_FUNCS.has(fn)) {
          const argA = this.parseOr();
          this.expectSym(',');
          const argB = this.parseOr();
          this.expectSym(')');
          return this.addNode(fn, argA, argB, this.nextName(fn.toLowerCase()));
        }
        throw new LogicCompileError(`Line ${this.lineNo}: unknown gate function '${val}'`);
      }
      if (!this.env.has(val)) {
        throw new LogicCompileError(`Line ${this.lineNo}: undefined signal '${val}'`);
      }
      return this.env.get(val);
    }
    throw new LogicCompileError(`Line ${this.lineNo}: unexpected token '${val}'`);
  }
}

export function compileLogicDSL(source, { name = 'custom_circuit' } = {}) {
  if (typeof source !== 'string' || !source.trim()) {
    throw new LogicCompileError('Circuit source is empty');
  }

  const inputsDeclared = [];
  const dffsDeclared = [];
  const assignsDeclared = [];
  const initsDeclared = [];
  const outputsDeclared = [];
  const seenDeclared = new Set();

  const lines = source.split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const lineNo = i + 1;
    const cleaned = stripComment(lines[i]);
    const parts = cleaned.split(';');
    for (const part of parts) {
      const stmt = part.trim();
      if (!stmt) continue;

      if (/^input\b/.test(stmt)) {
        for (const sig of splitNameList(stmt.slice(5), lineNo, 'input')) {
          if (seenDeclared.has(sig)) {
            throw new LogicCompileError(`Line ${lineNo}: duplicate declaration of signal '${sig}'`);
          }
          seenDeclared.add(sig);
          inputsDeclared.push({ lineNo, sig });
        }
        continue;
      }

      if (/^output\b/.test(stmt)) {
        for (const sig of splitNameList(stmt.slice(6), lineNo, 'output')) {
          outputsDeclared.push({ lineNo, sig });
        }
        continue;
      }

      if (/^dff\b/.test(stmt)) {
        const rest = stmt.slice(3).trim();
        const eq = rest.indexOf('=');
        if (eq === -1) {
          throw new LogicCompileError(`Line ${lineNo}: 'dff' requires 'dff name = expr'`);
        }
        const sig = rest.slice(0, eq).trim();
        const rhs = rest.slice(eq + 1).trim();
        if (!IDENT_RE.test(sig)) {
          throw new LogicCompileError(`Line ${lineNo}: invalid DFF identifier '${sig}'`);
        }
        if (seenDeclared.has(sig)) {
          throw new LogicCompileError(`Line ${lineNo}: duplicate declaration of signal '${sig}'`);
        }
        if (!rhs) {
          throw new LogicCompileError(`Line ${lineNo}: empty DFF expression for '${sig}'`);
        }
        seenDeclared.add(sig);
        dffsDeclared.push({ lineNo, sig, rhs });
        continue;
      }

      if (/^init\b/.test(stmt)) {
        const rest = stmt.slice(4).trim();
        const eq = rest.indexOf('=');
        if (eq === -1) {
          throw new LogicCompileError(`Line ${lineNo}: 'init' requires 'init name = 0|1'`);
        }
        const sig = rest.slice(0, eq).trim();
        const valStr = rest.slice(eq + 1).trim();
        if (!IDENT_RE.test(sig)) {
          throw new LogicCompileError(`Line ${lineNo}: invalid identifier '${sig}' in 'init'`);
        }
        if (valStr !== '0' && valStr !== '1') {
          throw new LogicCompileError(`Line ${lineNo}: 'init' value for '${sig}' must be 0 or 1, got '${valStr}'`);
        }
        initsDeclared.push({ lineNo, sig, bit: Number(valStr) });
        continue;
      }

      const eq = stmt.indexOf('=');
      if (eq !== -1) {
        const sig = stmt.slice(0, eq).trim();
        const rhs = stmt.slice(eq + 1).trim();
        if (!IDENT_RE.test(sig)) {
          throw new LogicCompileError(`Line ${lineNo}: invalid wire identifier '${sig}'`);
        }
        if (seenDeclared.has(sig)) {
          throw new LogicCompileError(`Line ${lineNo}: duplicate declaration of signal '${sig}'`);
        }
        if (!rhs) {
          throw new LogicCompileError(`Line ${lineNo}: empty expression for '${sig}'`);
        }
        seenDeclared.add(sig);
        assignsDeclared.push({ lineNo, sig, rhs });
        continue;
      }

      throw new LogicCompileError(`Line ${lineNo}: unrecognized statement '${stmt}'`);
    }
  }

  if (inputsDeclared.length === 0 && dffsDeclared.length === 0 && assignsDeclared.length === 0) {
    throw new LogicCompileError('No inputs, DFFs, or assignments found');
  }

  const nodes = [];
  const inputIds = [];
  const dffIds = [];
  const env = new Map();
  const dffNameToId = new Map();
  const constCache = new Map();

  for (const { sig } of inputsDeclared) {
    const id = nodes.length;
    nodes.push({ id, gate_type: 'INPUT', fanin_a: null, fanin_b: null, name: sig });
    env.set(sig, id);
    inputIds.push(id);
  }

  for (const { sig } of dffsDeclared) {
    const id = nodes.length;
    nodes.push({ id, gate_type: 'DFF', fanin_a: 0, fanin_b: null, name: sig });
    env.set(sig, id);
    dffNameToId.set(sig, id);
    dffIds.push(id);
  }

  let lastWireName = null;
  for (const { lineNo, sig, rhs } of assignsDeclared) {
    const tokens = tokenizeExpr(rhs, lineNo);
    const parser = new ExprParser(tokens, lineNo, nodes, env, constCache, sig);
    const nid = parser.parse();
    const envVals = new Set(env.values());
    const constVals = new Set(constCache.values());
    if (!envVals.has(nid) && !constVals.has(nid)) {
      nodes[nid] = { ...nodes[nid], name: sig };
    }
    env.set(sig, nid);
    lastWireName = sig;
  }

  for (const { lineNo, sig, rhs } of dffsDeclared) {
    const tokens = tokenizeExpr(rhs, lineNo);
    const parser = new ExprParser(tokens, lineNo, nodes, env, constCache, `${sig}_d`);
    const dNid = parser.parse();
    const did = dffNameToId.get(sig);
    nodes[did] = { ...nodes[did], fanin_a: dNid, fanin_b: null };
  }

  const initialDffState = {};
  for (const { lineNo, sig, bit } of initsDeclared) {
    if (!dffNameToId.has(sig)) {
      throw new LogicCompileError(`Line ${lineNo}: 'init' target '${sig}' is not a declared DFF`);
    }
    initialDffState[dffNameToId.get(sig)] = bit;
  }

  let outputIds = [];
  if (outputsDeclared.length > 0) {
    for (const { lineNo, sig } of outputsDeclared) {
      if (!env.has(sig)) {
        throw new LogicCompileError(`Line ${lineNo}: undefined output signal '${sig}'`);
      }
      outputIds.push(env.get(sig));
    }
  } else if (dffsDeclared.length > 0) {
    outputIds = dffsDeclared.map(({ sig }) => dffNameToId.get(sig));
  } else if (lastWireName !== null) {
    outputIds = [env.get(lastWireName)];
  } else {
    outputIds = [env.get(inputsDeclared[inputsDeclared.length - 1].sig)];
  }

  if (nodes.length === 0 || nodes.length > MAX_NODES) {
    throw new LogicCompileError(`Compiled circuit has ${nodes.length} nodes; limit is 1..${MAX_NODES}`);
  }

  const combinationalDepth = computeCombinationalDepth(nodes);
  return {
    circuit: {
      name,
      num_nodes: nodes.length,
      input_ids: inputIds,
      output_ids: outputIds,
      dff_ids: dffIds,
      combinational_depth: combinationalDepth,
      nodes,
    },
    initialDffState,
  };
}
