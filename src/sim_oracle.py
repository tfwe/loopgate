"""Ground-truth digital logic circuit simulator, canonical circuits, and fuzzer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import random


class GateType(str, Enum):
    """Supported primitive node types in a gate-level digital logic circuit."""

    INPUT = "INPUT"
    CONST0 = "CONST0"
    CONST1 = "CONST1"
    NOT = "NOT"
    AND = "AND"
    OR = "OR"
    NAND = "NAND"
    NOR = "NOR"
    XOR = "XOR"
    DFF = "DFF"


_NULLARY_GATES = frozenset({GateType.INPUT, GateType.CONST0, GateType.CONST1})
_UNARY_GATES = frozenset({GateType.NOT, GateType.DFF})
_BINARY_GATES = frozenset({GateType.AND, GateType.OR, GateType.NAND, GateType.NOR, GateType.XOR})
_COMBINATIONAL_GATES = frozenset(
    {GateType.NOT, GateType.AND, GateType.OR, GateType.NAND, GateType.NOR, GateType.XOR}
)


@dataclass(frozen=True)
class GateNode:
    """Single node in a gate-level digital logic circuit."""

    id: int
    gate_type: GateType
    fanin_a: int | None = None
    fanin_b: int | None = None
    name: str = ""


@dataclass(frozen=True)
class Circuit:
    """Validated gate-level digital logic circuit.

    Combinational cycles are permitted during construction to support
    sequential and latch modeling. However, `combinational_depth()` and
    `evaluate_combinational_reference()` explicitly require an acyclic
    combinational subgraph and raise `ValueError` if a combinational cycle is
    encountered.
    """

    nodes: tuple[GateNode, ...]
    input_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "input_ids", tuple(self.input_ids))
        object.__setattr__(self, "output_ids", tuple(self.output_ids))

        num_nodes = len(self.nodes)
        for idx, node in enumerate(self.nodes):
            if node.id != idx:
                raise ValueError(f"Node at index {idx} has mismatched id {node.id}")

            gt = node.gate_type
            if gt in _NULLARY_GATES:
                if node.fanin_a is not None or node.fanin_b is not None:
                    raise ValueError(f"{gt.value} node {node.id} must have no fanins")
            elif gt in _UNARY_GATES:
                if node.fanin_a is None or node.fanin_b is not None:
                    raise ValueError(f"{gt.value} node {node.id} must have exactly fanin_a")
            elif gt in _BINARY_GATES:
                if node.fanin_a is None or node.fanin_b is None:
                    raise ValueError(f"{gt.value} node {node.id} must have both fanin_a and fanin_b")
            else:
                raise ValueError(f"Unknown gate type: {gt}")

            for fid in (node.fanin_a, node.fanin_b):
                if fid is not None and not (0 <= fid < num_nodes):
                    raise ValueError(f"Node {node.id} references out-of-range fanin {fid}")

        seen_inputs: set[int] = set()
        for iid in self.input_ids:
            if not (0 <= iid < num_nodes):
                raise ValueError(f"input_id {iid} out of range")
            if self.nodes[iid].gate_type != GateType.INPUT:
                raise ValueError(f"input_id {iid} is {self.nodes[iid].gate_type.value}, not INPUT")
            if iid in seen_inputs:
                raise ValueError(f"Duplicate input_id {iid}")
            seen_inputs.add(iid)

        for oid in self.output_ids:
            if not (0 <= oid < num_nodes):
                raise ValueError(f"output_id {oid} out of range")

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def dff_ids(self) -> tuple[int, ...]:
        return tuple(n.id for n in self.nodes if n.gate_type == GateType.DFF)

    def combinational_depth(self) -> int:
        """Compute maximum combinational logic depth (raising ValueError on comb cycles)."""
        memo: dict[int, int] = {}
        visiting: set[int] = set()

        def _depth(nid: int) -> int:
            if nid in memo:
                return memo[nid]
            node = self.nodes[nid]
            if node.gate_type in _NULLARY_GATES or node.gate_type == GateType.DFF:
                memo[nid] = 0
                return 0
            if nid in visiting:
                raise ValueError(f"Combinational cycle detected involving node {nid}")
            visiting.add(nid)
            fanin_depths = [_depth(fid) for fid in (node.fanin_a, node.fanin_b) if fid is not None]
            visiting.remove(nid)
            d = 1 + max(fanin_depths, default=0)
            memo[nid] = d
            return d

        return max((_depth(n.id) for n in self.nodes), default=0)


class CircuitBuilder:
    """Helper for constructing validated Circuit instances incrementally."""

    def __init__(self) -> None:
        self._nodes: list[GateNode] = []
        self._input_ids: list[int] = []

    def _add(
        self,
        gate_type: GateType,
        fanin_a: int | None = None,
        fanin_b: int | None = None,
        name: str = "",
    ) -> int:
        nid = len(self._nodes)
        self._nodes.append(GateNode(id=nid, gate_type=gate_type, fanin_a=fanin_a, fanin_b=fanin_b, name=name))
        return nid

    def add_input(self, name: str = "") -> int:
        nid = self._add(GateType.INPUT, name=name)
        self._input_ids.append(nid)
        return nid

    def add_const0(self, name: str = "") -> int:
        return self._add(GateType.CONST0, name=name)

    def add_const1(self, name: str = "") -> int:
        return self._add(GateType.CONST1, name=name)

    def add_not(self, a: int, name: str = "") -> int:
        return self._add(GateType.NOT, fanin_a=a, name=name)

    def add_and(self, a: int, b: int, name: str = "") -> int:
        return self._add(GateType.AND, fanin_a=a, fanin_b=b, name=name)

    def add_or(self, a: int, b: int, name: str = "") -> int:
        return self._add(GateType.OR, fanin_a=a, fanin_b=b, name=name)

    def add_nand(self, a: int, b: int, name: str = "") -> int:
        return self._add(GateType.NAND, fanin_a=a, fanin_b=b, name=name)

    def add_nor(self, a: int, b: int, name: str = "") -> int:
        return self._add(GateType.NOR, fanin_a=a, fanin_b=b, name=name)

    def add_xor(self, a: int, b: int, name: str = "") -> int:
        return self._add(GateType.XOR, fanin_a=a, fanin_b=b, name=name)

    def add_dff(self, d: int, name: str = "") -> int:
        return self._add(GateType.DFF, fanin_a=d, name=name)

    def set_dff_input(self, dff_id: int, d: int) -> None:
        node = self._nodes[dff_id]
        if node.gate_type != GateType.DFF:
            raise ValueError(f"Node {dff_id} is {node.gate_type.value}, not DFF")
        self._nodes[dff_id] = GateNode(id=node.id, gate_type=GateType.DFF, fanin_a=d, fanin_b=None, name=node.name)

    def build(self, output_ids: Sequence[int], name: str = "") -> Circuit:
        return Circuit(
            nodes=tuple(self._nodes),
            input_ids=tuple(self._input_ids),
            output_ids=tuple(output_ids),
            name=name,
        )


def _eval_gate(gate_type: GateType, val_a: int, val_b: int) -> int:
    if gate_type == GateType.NOT:
        return 1 - val_a
    if gate_type == GateType.AND:
        return val_a & val_b
    if gate_type == GateType.OR:
        return val_a | val_b
    if gate_type == GateType.NAND:
        return 1 - (val_a & val_b)
    if gate_type == GateType.NOR:
        return 1 - (val_a | val_b)
    if gate_type == GateType.XOR:
        return val_a ^ val_b
    raise ValueError(f"Not a combinational gate: {gate_type}")


def _validate_bit(val: int) -> int:
    bit = int(val)
    if bit not in (0, 1):
        raise ValueError(f"Signal value must be 0 or 1, got {val}")
    return bit


class CircuitSimulator:
    """Step-by-step gate propagation simulator with explicit DFF clock edges.

    - `tick()` performs 1 synchronous combinational propagation step.
    - `clock_step()` performs 1 rising clock edge, latching all DFFs simultaneously.
    """

    def __init__(self, circuit: Circuit) -> None:
        self.circuit = circuit
        self.state: list[int] = [0] * circuit.num_nodes
        self.reset()

    def reset(
        self,
        inputs: Mapping[int, int] | Sequence[int] | None = None,
        *,
        dff_state: Mapping[int, int] | None = None,
    ) -> list[int]:
        """Reset all nodes (CONST1 -> 1, all others -> 0) and optionally set inputs/DFFs."""
        self.state = [1 if n.gate_type == GateType.CONST1 else 0 for n in self.circuit.nodes]
        if dff_state is not None:
            self.set_dff_state(dff_state)
        if inputs is not None:
            self.set_inputs(inputs)
        return list(self.state)

    def set_dff_state(self, dff_state: Mapping[int, int]) -> None:
        """Assign binary values to DFF nodes by node-id mapping."""
        dff_set = set(self.circuit.dff_ids)
        for nid, val in dff_state.items():
            if nid not in dff_set:
                raise ValueError(f"Node {nid} is not a DFF node")
            self.state[nid] = _validate_bit(val)

    def set_inputs(self, inputs: Mapping[int, int] | Sequence[int]) -> None:
        """Assign binary values to INPUT nodes by node-id mapping or ordered sequence."""
        if isinstance(inputs, Mapping):
            input_set = set(self.circuit.input_ids)
            for nid, val in inputs.items():
                if nid not in input_set:
                    raise ValueError(f"Node {nid} is not an INPUT node")
                self.state[nid] = _validate_bit(val)
        else:
            if len(inputs) != len(self.circuit.input_ids):
                raise ValueError(
                    f"Expected {len(self.circuit.input_ids)} input values, got {len(inputs)}"
                )
            for nid, val in zip(self.circuit.input_ids, inputs):
                self.state[nid] = _validate_bit(val)

    def get_outputs(self) -> list[int]:
        """Return current binary values of the circuit's output nodes."""
        return [self.state[oid] for oid in self.circuit.output_ids]

    def tick(self) -> list[int]:
        """Advance combinational logic by 1 parallel propagation step."""
        prev = self.state
        nxt = list(prev)
        for node in self.circuit.nodes:
            gt = node.gate_type
            if gt == GateType.INPUT or gt == GateType.DFF:
                nxt[node.id] = prev[node.id]
            elif gt == GateType.CONST0:
                nxt[node.id] = 0
            elif gt == GateType.CONST1:
                nxt[node.id] = 1
            elif gt == GateType.NOT:
                assert node.fanin_a is not None
                nxt[node.id] = 1 - prev[node.fanin_a]
            else:
                assert node.fanin_a is not None and node.fanin_b is not None
                nxt[node.id] = _eval_gate(gt, prev[node.fanin_a], prev[node.fanin_b])
        self.state = nxt
        return list(self.state)

    def propagate(self, max_ticks: int | None = None) -> tuple[list[int], int, bool]:
        """Run `tick()` until fixed-point convergence or `max_ticks` is exhausted.

        Returns:
            (outputs, ticks_taken, converged)
        """
        limit = self.circuit.num_nodes + 2 if max_ticks is None else max_ticks
        for step in range(1, limit + 1):
            prev = list(self.state)
            curr = self.tick()
            if curr == prev:
                return self.get_outputs(), step, True
        return self.get_outputs(), limit, False

    def clock_step(self) -> list[int]:
        """Latch all DFF nodes simultaneously from their current fanin_a (D) values.

        This reads directly from the current `self.state` without running
        combinational propagation; callers should call `propagate()` first to
        avoid capturing stale combinational values.
        """
        prev = self.state
        nxt = list(prev)
        for node in self.circuit.nodes:
            if node.gate_type == GateType.DFF:
                assert node.fanin_a is not None
                nxt[node.id] = prev[node.fanin_a]
        self.state = nxt
        return list(self.state)


def evaluate_combinational_reference(
    circuit: Circuit,
    inputs: Mapping[int, int] | Sequence[int],
    dff_state: Mapping[int, int] | None = None,
) -> list[int]:
    """Evaluate the exact combinational fixed point of `circuit` via DFS memoization."""
    input_map: dict[int, int] = {}
    if isinstance(inputs, Mapping):
        for iid in circuit.input_ids:
            input_map[iid] = _validate_bit(inputs.get(iid, 0))
    else:
        if len(inputs) != len(circuit.input_ids):
            raise ValueError(f"Expected {len(circuit.input_ids)} inputs, got {len(inputs)}")
        for iid, val in zip(circuit.input_ids, inputs):
            input_map[iid] = _validate_bit(val)

    dff_map = {} if dff_state is None else {k: _validate_bit(v) for k, v in dff_state.items()}
    memo: dict[int, int] = {}
    visiting: set[int] = set()

    def _eval(nid: int) -> int:
        if nid in memo:
            return memo[nid]
        node = circuit.nodes[nid]
        gt = node.gate_type
        if gt == GateType.INPUT:
            val = input_map[nid]
        elif gt == GateType.CONST0:
            val = 0
        elif gt == GateType.CONST1:
            val = 1
        elif gt == GateType.DFF:
            val = dff_map.get(nid, 0)
        else:
            if nid in visiting:
                raise ValueError(f"Combinational cycle detected at node {nid}")
            visiting.add(nid)
            assert node.fanin_a is not None
            va = _eval(node.fanin_a)
            vb = _eval(node.fanin_b) if node.fanin_b is not None else 0
            visiting.remove(nid)
            val = _eval_gate(gt, va, vb)
        memo[nid] = val
        return val

    return [_eval(n.id) for n in circuit.nodes]


# ---------------------------------------------------------------------------
# Canonical circuit builders
# ---------------------------------------------------------------------------


def build_ripple_carry_adder(bits: int, name: str | None = None) -> Circuit:
    """Build an N-bit ripple-carry adder.

    Inputs (2*bits + 1): a[0..bits-1], b[0..bits-1], cin (LSB-first).
    Outputs (bits + 1): sum[0..bits-1], cout (LSB-first).
    """
    if bits <= 0:
        raise ValueError(f"bits must be positive, got {bits}")

    b = CircuitBuilder()
    a_ids = [b.add_input(f"a{i}") for i in range(bits)]
    b_ids = [b.add_input(f"b{i}") for i in range(bits)]
    carry = b.add_input("cin")

    sum_ids: list[int] = []
    for i in range(bits):
        axb = b.add_xor(a_ids[i], b_ids[i], name=f"axb{i}")
        s_i = b.add_xor(axb, carry, name=f"sum{i}")
        ab = b.add_and(a_ids[i], b_ids[i], name=f"ab{i}")
        axb_c = b.add_and(axb, carry, name=f"axb_c{i}")
        carry = b.add_or(ab, axb_c, name=f"cout{i}")
        sum_ids.append(s_i)

    return b.build(output_ids=[*sum_ids, carry], name=name or f"adder_{bits}bit")


def build_4bit_adder() -> Circuit:
    """Build a 4-bit ripple-carry adder (9 inputs -> 5 outputs)."""
    return build_ripple_carry_adder(4, name="adder_4bit")


def build_8bit_adder() -> Circuit:
    """Build an 8-bit ripple-carry adder (17 inputs -> 9 outputs)."""
    return build_ripple_carry_adder(8, name="adder_8bit")


def build_4bit_alu() -> Circuit:
    """Build a 4-bit ALU supporting ADD (00), AND (01), OR (10), XOR (11).

    Inputs (10): a[0..3], b[0..3], op0, op1 (opcode = op0 + 2 * op1).
        - op1=0, op0=0 (0): ADD
        - op1=0, op0=1 (1): AND
        - op1=1, op0=0 (2): OR
        - op1=1, op0=1 (3): XOR
    Outputs (5): result[0..3], cout (adder carry-out when ADD, else 0).
    """
    b = CircuitBuilder()
    a_ids = [b.add_input(f"a{i}") for i in range(4)]
    b_ids = [b.add_input(f"b{i}") for i in range(4)]
    op0 = b.add_input("op0")
    op1 = b.add_input("op1")

    not_op0 = b.add_not(op0, name="not_op0")
    not_op1 = b.add_not(op1, name="not_op1")

    sel_add = b.add_and(not_op1, not_op0, name="sel_add")
    sel_and = b.add_and(not_op1, op0, name="sel_and")
    sel_or = b.add_and(op1, not_op0, name="sel_or")
    sel_xor = b.add_and(op1, op0, name="sel_xor")

    carry = b.add_const0("add_cin0")
    res_ids: list[int] = []

    for i in range(4):
        and_i = b.add_and(a_ids[i], b_ids[i], name=f"and{i}")
        or_i = b.add_or(a_ids[i], b_ids[i], name=f"or{i}")
        xor_i = b.add_xor(a_ids[i], b_ids[i], name=f"xor{i}")

        add_i = b.add_xor(xor_i, carry, name=f"add{i}")
        c_prop = b.add_and(xor_i, carry, name=f"c_prop{i}")
        carry = b.add_or(and_i, c_prop, name=f"carry{i}")

        m_add = b.add_and(sel_add, add_i, name=f"m_add{i}")
        m_and = b.add_and(sel_and, and_i, name=f"m_and{i}")
        m_or = b.add_and(sel_or, or_i, name=f"m_or{i}")
        m_xor = b.add_and(sel_xor, xor_i, name=f"m_xor{i}")

        m01 = b.add_or(m_add, m_and, name=f"m01_{i}")
        m23 = b.add_or(m_or, m_xor, name=f"m23_{i}")
        res_ids.append(b.add_or(m01, m23, name=f"res{i}"))

    cout = b.add_and(sel_add, carry, name="cout")
    return b.build(output_ids=[*res_ids, cout], name="alu_4bit")


def build_4bit_shift_register() -> Circuit:
    """Build a 4-bit serial-in, parallel-out shift register using 4 DFFs.

    Inputs (1): serial_in.
    Outputs (4): q0, q1, q2, q3 (shifted by 1 stage on each `clock_step()`).
    """
    b = CircuitBuilder()
    serial_in = b.add_input("serial_in")
    q0 = b.add_dff(serial_in, name="q0")
    q1 = b.add_dff(q0, name="q1")
    q2 = b.add_dff(q1, name="q2")
    q3 = b.add_dff(q2, name="q3")
    return b.build(output_ids=[q0, q1, q2, q3], name="shift_register_4bit")


def build_rule110(
    cells: int = 24,
    *,
    periodic: bool = True,
    name: str | None = None,
) -> Circuit:
    """Build a clocked Turing-complete Rule 110 elementary cellular automaton.

    Uses 1 DFF + 4 combinational gates per cell:
        next_i = (NOT(left) AND right) OR (center XOR right)
    which implements the exact Rule 110 truth table (0b01101110).
    For `cells=24, periodic=True`: 120 nodes (<= 128), combinational depth 3.
    """
    if cells < 3:
        raise ValueError(f"cells must be >= 3, got {cells}")
    max_cells = 25 if periodic else 25  # 5*25=125 <= 128; 5*25+1=126 <= 128
    if cells > max_cells:
        raise ValueError(f"cells must be <= {max_cells} to fit within 128 nodes, got {cells}")

    b = CircuitBuilder()
    dffs = [b.add_dff(0, name=f"c{i}") for i in range(cells)]
    const0 = None if periodic else b.add_const0("bound0")

    for i in range(cells):
        if i == 0:
            left = dffs[cells - 1] if periodic else const0
        else:
            left = dffs[i - 1]
        center = dffs[i]
        if i == cells - 1:
            right = dffs[0] if periodic else const0
        else:
            right = dffs[i + 1]
        assert left is not None and right is not None

        nl = b.add_not(left, name=f"nl{i}")
        an = b.add_and(nl, right, name=f"an{i}")
        xr = b.add_xor(center, right, name=f"xr{i}")
        nx = b.add_or(an, xr, name=f"nx{i}")
        b.set_dff_input(dffs[i], nx)

    return b.build(output_ids=dffs, name=name or f"rule110_{cells}")


def build_8bit_fibonacci(name: str = "fibonacci_8bit") -> Circuit:
    """Build a clocked 8-bit Fibonacci state machine (50 nodes, depth 14).

    Registers A[0..7] (ids 0..7) and B[0..7] (ids 8..15) update synchronously:
        A_next = B
        B_next = (A + B) mod 256
    Outputs (16): a0..a7, b0..b7 (LSB-first).
    """
    b = CircuitBuilder()
    a_dffs = [b.add_dff(0, name=f"a{i}") for i in range(8)]
    b_dffs = [b.add_dff(0, name=f"b{i}") for i in range(8)]

    sum_ids: list[int] = []
    # Bit 0: half-adder
    s0 = b.add_xor(a_dffs[0], b_dffs[0], name="s0")
    carry = b.add_and(a_dffs[0], b_dffs[0], name="c0")
    sum_ids.append(s0)

    # Bits 1..6: full-adders
    for i in range(1, 7):
        axb = b.add_xor(a_dffs[i], b_dffs[i], name=f"axb{i}")
        s_i = b.add_xor(axb, carry, name=f"s{i}")
        ab = b.add_and(a_dffs[i], b_dffs[i], name=f"ab{i}")
        axb_c = b.add_and(axb, carry, name=f"axbc{i}")
        carry = b.add_or(ab, axb_c, name=f"c{i}")
        sum_ids.append(s_i)

    # Bit 7: sum only (mod 256)
    axb7 = b.add_xor(a_dffs[7], b_dffs[7], name="axb7")
    s7 = b.add_xor(axb7, carry, name="s7")
    sum_ids.append(s7)

    for i in range(8):
        b.set_dff_input(a_dffs[i], b_dffs[i])
        b.set_dff_input(b_dffs[i], sum_ids[i])

    return b.build(output_ids=[*a_dffs, *b_dffs], name=name)


# ---------------------------------------------------------------------------
# Seeded randomized DAG / sequential circuit fuzzer
# ---------------------------------------------------------------------------

_FUZZ_GATE_POOL = (
    GateType.NOT,
    GateType.AND,
    GateType.OR,
    GateType.NAND,
    GateType.NOR,
    GateType.XOR,
)


def fuzz_circuit(
    seed: int,
    *,
    num_inputs: int = 4,
    num_gates: int = 16,
    num_dffs: int = 0,
    num_outputs: int = 4,
    include_consts: bool = True,
) -> Circuit:
    """Generate a seeded random combinational DAG or sequential circuit.

    Combinational gates are always added in strict topological order (fanins
    come only from earlier nodes or DFF outputs), guaranteeing that the
    combinational sub-graph is acyclic and reaches a deterministic fixed point.
    When `num_dffs > 0`, each DFF's D input is wired to any node in the circuit,
    creating valid clocked sequential feedback loops.
    """
    if num_inputs <= 0:
        raise ValueError(f"num_inputs must be positive, got {num_inputs}")
    if num_gates < 0:
        raise ValueError(f"num_gates must be >= 0, got {num_gates}")
    if num_dffs < 0:
        raise ValueError(f"num_dffs must be >= 0, got {num_dffs}")
    if num_outputs <= 0:
        raise ValueError(f"num_outputs must be positive, got {num_outputs}")

    rng = random.Random(seed)
    b = CircuitBuilder()

    available: list[int] = []
    for i in range(num_inputs):
        available.append(b.add_input(f"in{i}"))

    if include_consts:
        available.append(b.add_const0("c0"))
        available.append(b.add_const1("c1"))

    dff_ids: list[int] = []
    for i in range(num_dffs):
        # Placeholder fanin 0; rewired below after combinational gates exist.
        did = b.add_dff(0, name=f"dff{i}")
        dff_ids.append(did)
        available.append(did)

    gate_ids: list[int] = []
    for i in range(num_gates):
        gt = rng.choice(_FUZZ_GATE_POOL)
        if gt == GateType.NOT:
            fa = rng.choice(available)
            gid = b.add_not(fa, name=f"g{i}")
        else:
            fa = rng.choice(available)
            fb = rng.choice(available)
            if gt == GateType.AND:
                gid = b.add_and(fa, fb, name=f"g{i}")
            elif gt == GateType.OR:
                gid = b.add_or(fa, fb, name=f"g{i}")
            elif gt == GateType.NAND:
                gid = b.add_nand(fa, fb, name=f"g{i}")
            elif gt == GateType.NOR:
                gid = b.add_nor(fa, fb, name=f"g{i}")
            else:
                gid = b.add_xor(fa, fb, name=f"g{i}")
        gate_ids.append(gid)
        available.append(gid)

    for did in dff_ids:
        b.set_dff_input(did, rng.choice(available))

    candidate_outputs = gate_ids + dff_ids
    if len(candidate_outputs) < num_outputs:
        candidate_outputs = list(available)
    out_count = min(num_outputs, len(candidate_outputs))
    output_ids = rng.sample(candidate_outputs, k=out_count)

    kind = "seq" if num_dffs > 0 else "comb"
    return b.build(output_ids=output_ids, name=f"fuzz_{kind}_s{seed}")
