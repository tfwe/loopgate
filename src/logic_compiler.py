"""Zero-dependency boolean and sequential logic DSL compiler for loopgate.

Compiles human-readable combinational and clocked digital logic equations into
validated `Circuit` objects (<= 128 nodes) that execute on the exact same frozen
8,352-parameter looped transformer weights.

Grammar (newlines or `;` terminate statements; `#` and `//` start line comments):
    input a, b, ...
    dff name = expr
    init name = 0|1
    name = expr
    output a, b, ...

Operators (lowest to highest precedence):
    |  (OR)
    ^  (XOR)
    &  (AND)
    ~ / !  (unary NOT)
    primary: (expr) | 0 | 1 | NOT(a) | AND(a,b) | OR(a,b) | NAND(a,b) | NOR(a,b) | XOR(a,b) | IDENT
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from src.circuit_encode import MAX_NODES
from src.sim_oracle import Circuit, CircuitBuilder

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TOKEN_RE = re.compile(r"\s*(?:([A-Za-z_][A-Za-z0-9_]*)|([01])|([|&^~!(),]))")

_UNARY_FUNCS = frozenset({"NOT"})
_BINARY_FUNCS = frozenset({"AND", "OR", "NAND", "NOR", "XOR"})

PRESET_DSL_CIRCUITS: dict[str, str] = {
    "full_adder": "\n".join(
        [
            "# 1-bit Full Adder",
            "input a, b, cin",
            "axb = a ^ b",
            "sum = axb ^ cin",
            "cout = (a & b) | (axb & cin)",
            "output sum, cout",
        ]
    ),
    "mul_2bit": "\n".join(
        [
            "# 2-bit Unsigned Multiplier (A * B)",
            "input a0, a1, b0, b1",
            "p0 = a0 & b0",
            "t1 = a1 & b0",
            "t2 = a0 & b1",
            "p1 = t1 ^ t2",
            "c1 = t1 & t2",
            "t3 = a1 & b1",
            "p2 = t3 ^ c1",
            "p3 = t3 & c1",
            "output p0, p1, p2, p3",
        ]
    ),
    "lfsr_4bit": "\n".join(
        [
            "# 4-bit Maximal-Length LFSR PRNG (period 15)",
            "dff q0 = q3 ^ q2",
            "dff q1 = q0",
            "dff q2 = q1",
            "dff q3 = q2",
            "init q0 = 1",
            "output q0, q1, q2, q3",
        ]
    ),
    "counter_3bit": "\n".join(
        [
            "# 3-bit Synchronous Binary Up-Counter",
            "dff q0 = ~q0",
            "dff q1 = q1 ^ q0",
            "dff q2 = q2 ^ (q1 & q0)",
            "output q0, q1, q2",
        ]
    ),
    "majority_3bit": "\n".join(
        [
            "# 3-input Majority Voter",
            "input a, b, c",
            "maj = (a & b) | (b & c) | (a & c)",
            "output maj",
        ]
    ),
}


class LogicCompileError(ValueError):
    """Raised when logic DSL source fails lexing, parsing, validation, or node budget."""


@dataclass(frozen=True)
class CompiledCircuit:
    """Validated `Circuit` paired with its declared initial DFF bit state."""

    circuit: Circuit
    initial_dff_state: dict[int, int]


def _strip_comment(line: str) -> str:
    in_slash = line.find("//")
    in_hash = line.find("#")
    cut = len(line)
    if in_slash != -1:
        cut = min(cut, in_slash)
    if in_hash != -1:
        cut = min(cut, in_hash)
    return line[:cut]


def _split_name_list(raw: str, line_no: int, directive: str) -> list[str]:
    names = [tok for tok in re.split(r"[\s,]+", raw.strip()) if tok]
    if not names:
        raise LogicCompileError(f"Line {line_no}: '{directive}' requires at least one signal name")
    for name in names:
        if not _IDENT_RE.match(name):
            raise LogicCompileError(f"Line {line_no}: invalid identifier {name!r} in '{directive}'")
    return names


def _tokenize_expr(expr: str, line_no: int) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    length = len(expr)
    while pos < length:
        if expr[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(expr, pos)
        if not match or match.end() == pos:
            bad = expr[pos : pos + 12].strip()
            raise LogicCompileError(f"Line {line_no}: unexpected token near {bad!r}")
        ident, bit, sym = match.groups()
        if ident is not None:
            tokens.append(("IDENT", ident))
        elif bit is not None:
            tokens.append(("BIT", bit))
        else:
            tokens.append(("SYM", sym))
        pos = match.end()
    if not tokens:
        raise LogicCompileError(f"Line {line_no}: empty expression")
    return tokens


class _ExprParser:
    def __init__(
        self,
        tokens: list[tuple[str, str]],
        line_no: int,
        builder: CircuitBuilder,
        env: dict[str, int],
        const_cache: dict[int, int],
        wire_name: str,
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.line_no = line_no
        self.builder = builder
        self.env = env
        self.const_cache = const_cache
        self.wire_name = wire_name
        self._tmp_idx = 0

    def _next_name(self, suffix: str) -> str:
        self._tmp_idx += 1
        return f"{self.wire_name}_{suffix}{self._tmp_idx}"

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _expect_sym(self, sym: str) -> None:
        tok = self._peek()
        if tok is None or tok != ("SYM", sym):
            got = tok[1] if tok else "end of expression"
            raise LogicCompileError(f"Line {self.line_no}: expected {sym!r}, got {got!r}")
        self._consume()

    def _get_const(self, bit: int) -> int:
        if bit not in self.const_cache:
            if bit == 0:
                self.const_cache[0] = self.builder.add_const0("c0")
            else:
                self.const_cache[1] = self.builder.add_const1("c1")
        return self.const_cache[bit]

    def parse(self) -> int:
        nid = self._parse_or()
        if self._peek() is not None:
            got = self._peek()[1]  # type: ignore[index]
            raise LogicCompileError(f"Line {self.line_no}: unexpected trailing token {got!r}")
        return nid

    def _parse_or(self) -> int:
        left = self._parse_xor()
        while self._peek() == ("SYM", "|"):
            self._consume()
            right = self._parse_xor()
            left = self.builder.add_or(left, right, name=self._next_name("or"))
        return left

    def _parse_xor(self) -> int:
        left = self._parse_and()
        while self._peek() == ("SYM", "^"):
            self._consume()
            right = self._parse_and()
            left = self.builder.add_xor(left, right, name=self._next_name("xor"))
        return left

    def _parse_and(self) -> int:
        left = self._parse_unary()
        while self._peek() == ("SYM", "&"):
            self._consume()
            right = self._parse_unary()
            left = self.builder.add_and(left, right, name=self._next_name("and"))
        return left

    def _parse_unary(self) -> int:
        tok = self._peek()
        if tok is not None and tok[0] == "SYM" and tok[1] in ("~", "!"):
            self._consume()
            operand = self._parse_unary()
            return self.builder.add_not(operand, name=self._next_name("not"))
        return self._parse_primary()

    def _parse_primary(self) -> int:
        tok = self._peek()
        if tok is None:
            raise LogicCompileError(f"Line {self.line_no}: unexpected end of expression")

        kind, val = tok
        if kind == "SYM" and val == "(":
            self._consume()
            inner = self._parse_or()
            self._expect_sym(")")
            return inner

        if kind == "BIT":
            self._consume()
            return self._get_const(int(val))

        if kind == "IDENT":
            self._consume()
            if self._peek() == ("SYM", "("):
                fn = val.upper()
                self._consume()
                if fn in _UNARY_FUNCS:
                    arg_a = self._parse_or()
                    self._expect_sym(")")
                    return self.builder.add_not(arg_a, name=self._next_name("not"))
                if fn in _BINARY_FUNCS:
                    arg_a = self._parse_or()
                    self._expect_sym(",")
                    arg_b = self._parse_or()
                    self._expect_sym(")")
                    if fn == "AND":
                        return self.builder.add_and(arg_a, arg_b, name=self._next_name("and"))
                    if fn == "OR":
                        return self.builder.add_or(arg_a, arg_b, name=self._next_name("or"))
                    if fn == "NAND":
                        return self.builder.add_nand(arg_a, arg_b, name=self._next_name("nand"))
                    if fn == "NOR":
                        return self.builder.add_nor(arg_a, arg_b, name=self._next_name("nor"))
                    return self.builder.add_xor(arg_a, arg_b, name=self._next_name("xor"))
                raise LogicCompileError(f"Line {self.line_no}: unknown gate function {val!r}")

            if val not in self.env:
                raise LogicCompileError(f"Line {self.line_no}: undefined signal {val!r}")
            return self.env[val]

        raise LogicCompileError(f"Line {self.line_no}: unexpected token {val!r}")


def _rename_node(builder: CircuitBuilder, nid: int, new_name: str) -> None:
    node = builder._nodes[nid]
    from src.sim_oracle import GateNode

    builder._nodes[nid] = GateNode(
        id=node.id,
        gate_type=node.gate_type,
        fanin_a=node.fanin_a,
        fanin_b=node.fanin_b,
        name=new_name,
    )


def compile_logic_dsl(source: str, *, name: str = "custom_circuit") -> CompiledCircuit:
    """Compile boolean/sequential logic DSL equations into a validated `CompiledCircuit`."""
    if not isinstance(source, str) or not source.strip():
        raise LogicCompileError("Circuit source is empty")

    inputs_declared: list[tuple[int, str]] = []
    dffs_declared: list[tuple[int, str, str]] = []
    assigns_declared: list[tuple[int, str, str]] = []
    inits_declared: list[tuple[int, str, int]] = []
    outputs_declared: list[tuple[int, str]] = []

    seen_declared: set[str] = set()

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        cleaned = _strip_comment(raw_line)
        for part in cleaned.split(";"):
            stmt = part.strip()
            if not stmt:
                continue

            if re.match(r"^input\b", stmt):
                rest = stmt[5:].strip()
                for sig in _split_name_list(rest, line_no, "input"):
                    if sig in seen_declared:
                        raise LogicCompileError(f"Line {line_no}: duplicate declaration of signal {sig!r}")
                    seen_declared.add(sig)
                    inputs_declared.append((line_no, sig))
                continue

            if re.match(r"^output\b", stmt):
                rest = stmt[6:].strip()
                for sig in _split_name_list(rest, line_no, "output"):
                    outputs_declared.append((line_no, sig))
                continue

            if re.match(r"^dff\b", stmt):
                rest = stmt[3:].strip()
                if "=" not in rest:
                    raise LogicCompileError(f"Line {line_no}: 'dff' requires 'dff name = expr'")
                lhs, rhs = rest.split("=", 1)
                sig = lhs.strip()
                rhs = rhs.strip()
                if not _IDENT_RE.match(sig):
                    raise LogicCompileError(f"Line {line_no}: invalid DFF identifier {sig!r}")
                if sig in seen_declared:
                    raise LogicCompileError(f"Line {line_no}: duplicate declaration of signal {sig!r}")
                if not rhs:
                    raise LogicCompileError(f"Line {line_no}: empty DFF expression for {sig!r}")
                seen_declared.add(sig)
                dffs_declared.append((line_no, sig, rhs))
                continue

            if re.match(r"^init\b", stmt):
                rest = stmt[4:].strip()
                if "=" not in rest:
                    raise LogicCompileError(f"Line {line_no}: 'init' requires 'init name = 0|1'")
                lhs, rhs = rest.split("=", 1)
                sig = lhs.strip()
                val_str = rhs.strip()
                if not _IDENT_RE.match(sig):
                    raise LogicCompileError(f"Line {line_no}: invalid identifier {sig!r} in 'init'")
                if val_str not in ("0", "1"):
                    raise LogicCompileError(f"Line {line_no}: 'init' value for {sig!r} must be 0 or 1, got {val_str!r}")
                inits_declared.append((line_no, sig, int(val_str)))
                continue

            if "=" in stmt:
                lhs, rhs = stmt.split("=", 1)
                sig = lhs.strip()
                rhs = rhs.strip()
                if not _IDENT_RE.match(sig):
                    raise LogicCompileError(f"Line {line_no}: invalid wire identifier {sig!r}")
                if sig in seen_declared:
                    raise LogicCompileError(f"Line {line_no}: duplicate declaration of signal {sig!r}")
                if not rhs:
                    raise LogicCompileError(f"Line {line_no}: empty expression for {sig!r}")
                seen_declared.add(sig)
                assigns_declared.append((line_no, sig, rhs))
                continue

            raise LogicCompileError(f"Line {line_no}: unrecognized statement {stmt!r}")

    if not inputs_declared and not dffs_declared and not assigns_declared:
        raise LogicCompileError("No inputs, DFFs, or assignments found")

    builder = CircuitBuilder()
    env: dict[str, int] = {}
    dff_name_to_id: dict[str, int] = {}
    const_cache: dict[int, int] = {}

    # Pass 1: allocate INPUT and placeholder DFF nodes so feedback resolves cleanly.
    for _ln, sig in inputs_declared:
        env[sig] = builder.add_input(sig)

    for _ln, sig, _rhs in dffs_declared:
        did = builder.add_dff(0, name=sig)
        env[sig] = did
        dff_name_to_id[sig] = did

    # Pass 2: compile combinational assignments in source order.
    last_wire_name: str | None = None
    for line_no, sig, rhs in assigns_declared:
        tokens = _tokenize_expr(rhs, line_no)
        parser = _ExprParser(tokens, line_no, builder, env, const_cache, sig)
        nid = parser.parse()
        # Avoid renaming shared input/DFF/const nodes when aliased directly (e.g. y = a).
        if nid not in env.values() and nid not in const_cache.values():
            _rename_node(builder, nid, sig)
        env[sig] = nid
        last_wire_name = sig

    # Wire DFF D-inputs after all combinational signals exist.
    for line_no, sig, rhs in dffs_declared:
        tokens = _tokenize_expr(rhs, line_no)
        parser = _ExprParser(tokens, line_no, builder, env, const_cache, f"{sig}_d")
        d_nid = parser.parse()
        builder.set_dff_input(dff_name_to_id[sig], d_nid)

    initial_dff_state: dict[int, int] = {}
    for line_no, sig, bit in inits_declared:
        if sig not in dff_name_to_id:
            raise LogicCompileError(f"Line {line_no}: 'init' target {sig!r} is not a declared DFF")
        initial_dff_state[dff_name_to_id[sig]] = bit

    output_ids: list[int] = []
    if outputs_declared:
        for line_no, sig in outputs_declared:
            if sig not in env:
                raise LogicCompileError(f"Line {line_no}: undefined output signal {sig!r}")
            output_ids.append(env[sig])
    elif dffs_declared:
        output_ids = [dff_name_to_id[sig] for _ln, sig, _rhs in dffs_declared]
    elif last_wire_name is not None:
        output_ids = [env[last_wire_name]]
    else:
        output_ids = [env[inputs_declared[-1][1]]]

    if len(builder._nodes) == 0 or len(builder._nodes) > MAX_NODES:
        raise LogicCompileError(
            f"Compiled circuit has {len(builder._nodes)} nodes; limit is 1..{MAX_NODES}"
        )

    circuit = builder.build(output_ids=output_ids, name=name)
    try:
        circuit.combinational_depth()
    except ValueError as exc:
        raise LogicCompileError(str(exc)) from exc

    return CompiledCircuit(circuit=circuit, initial_dff_state=initial_dff_state)
