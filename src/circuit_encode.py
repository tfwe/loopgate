"""Pure digital-logic circuit encoder and decoder for the looped transformer.

Defines the fixed channel layout (`D_MODEL = 40`) used by the analytically
compiled transformer weights in `src.write_weights`, plus helper functions to
encode a `Circuit` and decode node states back to booleans.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from src.sim_oracle import Circuit, GateType

# ---------------------------------------------------------------------------
# Fixed architecture and channel layout constants
# ---------------------------------------------------------------------------

ADDR_BITS: int = 7
MAX_NODES: int = 1 << ADDR_BITS  # 128 addressable gates

D_IN: int = 40
D_MODEL: int = 40
N_HEADS: int = 2
D_HEAD: int = 8
D_ATTN: int = N_HEADS * D_HEAD  # 16
D_FF: int = 32
D_OUT: int = 40
ATTN_SCALE: float = 10.0

GATE_TYPE_ORDER: tuple[GateType, ...] = (
    GateType.INPUT,
    GateType.CONST0,
    GateType.CONST1,
    GateType.NOT,
    GateType.AND,
    GateType.OR,
    GateType.NAND,
    GateType.NOR,
    GateType.XOR,
    GateType.DFF,
)

SELF_ID_SLICE: slice = slice(0, 7)
FANIN_A_ID_SLICE: slice = slice(7, 14)
FANIN_B_ID_SLICE: slice = slice(14, 21)
GATE_TYPE_SLICE: slice = slice(21, 31)
GATE_TYPE_TO_CH: dict[GateType, int] = {
    gt: GATE_TYPE_SLICE.start + idx for idx, gt in enumerate(GATE_TYPE_ORDER)
}

CH_VAL: int = 31
CH_SCRATCH_A: int = 32
CH_SCRATCH_B: int = 33
CH_CLK_PULSE: int = 34
PAD_SLICE: slice = slice(35, 40)

CHANNEL_MAP: dict[str, Any] = {
    "self_id": [SELF_ID_SLICE.start, SELF_ID_SLICE.stop],
    "fanin_a_id": [FANIN_A_ID_SLICE.start, FANIN_A_ID_SLICE.stop],
    "fanin_b_id": [FANIN_B_ID_SLICE.start, FANIN_B_ID_SLICE.stop],
    "gate_type": [GATE_TYPE_SLICE.start, GATE_TYPE_SLICE.stop],
    "gate_type_channels": {gt.value: ch for gt, ch in GATE_TYPE_TO_CH.items()},
    "val": CH_VAL,
    "scratch_a": CH_SCRATCH_A,
    "scratch_b": CH_SCRATCH_B,
    "clk_pulse": CH_CLK_PULSE,
    "pad": [PAD_SLICE.start, PAD_SLICE.stop],
}


def _validate_bit(val: int | bool, *, name: str = "signal") -> float:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv in (0, 1):
            return float(iv)
    raise ValueError(f"{name} must be 0, 1, or bool, got {val!r}")


def _resolve_input_map(
    circuit: Circuit,
    inputs: Mapping[int, int] | Sequence[int],
) -> dict[int, float]:
    input_map: dict[int, float] = {}
    if isinstance(inputs, Mapping):
        input_set = set(circuit.input_ids)
        for nid, val in inputs.items():
            if nid not in input_set:
                raise ValueError(f"Node {nid} is not an INPUT node of circuit {circuit.name!r}")
            input_map[nid] = _validate_bit(val, name=f"input[{nid}]")
        for iid in circuit.input_ids:
            input_map.setdefault(iid, 0.0)
    else:
        if len(inputs) != len(circuit.input_ids):
            raise ValueError(
                f"Expected {len(circuit.input_ids)} inputs for circuit {circuit.name!r}, got {len(inputs)}"
            )
        for iid, val in zip(circuit.input_ids, inputs):
            input_map[iid] = _validate_bit(val, name=f"input[{iid}]")
    return input_map


def encode_node_id(
    node_id: int,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
) -> np.ndarray:
    """Encode a gate id in `[0, MAX_NODES)` as a 7-bit bipolar vector in `{-1, +1}^7`."""
    if not isinstance(node_id, (int, np.integer)) or isinstance(node_id, bool):
        raise ValueError(f"node_id must be an integer, got {node_id!r}")
    nid = int(node_id)
    if not (0 <= nid < MAX_NODES):
        raise ValueError(f"node_id {nid} out of range [0, {MAX_NODES})")
    return np.array(
        [1.0 if ((nid >> bit) & 1) else -1.0 for bit in range(ADDR_BITS)],
        dtype=dtype,
    )


def encode_circuit(
    circuit: Circuit,
    inputs: Mapping[int, int] | Sequence[int],
    *,
    clk_pulse: int | bool = 0,
    dff_state: Mapping[int, int] | None = None,
    initial_vals: Sequence[int | float] | None = None,
    dtype: np.dtype[Any] | type[np.floating[Any]] | torch.dtype = np.float32,
    as_torch: bool = False,
    device: torch.device | str | None = None,
) -> np.ndarray | torch.Tensor:
    """Encode a `Circuit`, its inputs, and clock pulse into initial token state `H0`.

    Returns shape `(num_nodes, D_MODEL)`. Nullary/unary unused fan-in addresses
    default to `node.id` so both attention heads always have an exact match.
    """
    n_nodes = circuit.num_nodes
    if not (1 <= n_nodes <= MAX_NODES):
        raise ValueError(f"Circuit must have 1..{MAX_NODES} nodes, got {n_nodes}")

    clk_val = _validate_bit(clk_pulse, name="clk_pulse")
    input_map = _resolve_input_map(circuit, inputs)

    dff_map: dict[int, float] = {}
    if dff_state is not None:
        dff_set = set(circuit.dff_ids)
        for did, val in dff_state.items():
            if did not in dff_set:
                raise ValueError(f"Node {did} is not a DFF node of circuit {circuit.name!r}")
            dff_map[did] = _validate_bit(val, name=f"dff_state[{did}]")

    if initial_vals is not None and len(initial_vals) != n_nodes:
        raise ValueError(f"initial_vals length {len(initial_vals)} != num_nodes {n_nodes}")

    np_dtype = np.float32 if isinstance(dtype, torch.dtype) else dtype
    h = np.zeros((n_nodes, D_MODEL), dtype=np_dtype)

    for node in circuit.nodes:
        nid = node.id
        fa = node.fanin_a if node.fanin_a is not None else nid
        fb = node.fanin_b if node.fanin_b is not None else nid

        h[nid, SELF_ID_SLICE] = encode_node_id(nid, dtype=np_dtype)
        h[nid, FANIN_A_ID_SLICE] = encode_node_id(fa, dtype=np_dtype)
        h[nid, FANIN_B_ID_SLICE] = encode_node_id(fb, dtype=np_dtype)
        h[nid, GATE_TYPE_TO_CH[node.gate_type]] = 1.0

        if initial_vals is not None:
            h[nid, CH_VAL] = float(initial_vals[nid])
        elif node.gate_type == GateType.INPUT:
            h[nid, CH_VAL] = input_map[nid]
        elif node.gate_type == GateType.CONST1:
            h[nid, CH_VAL] = 1.0
        elif node.gate_type == GateType.DFF:
            h[nid, CH_VAL] = dff_map.get(nid, 0.0)
        else:
            h[nid, CH_VAL] = 0.0

        h[nid, CH_SCRATCH_A] = 0.0
        h[nid, CH_SCRATCH_B] = 0.0
        h[nid, CH_CLK_PULSE] = clk_val

    if as_torch or isinstance(dtype, torch.dtype):
        torch_dtype = dtype if isinstance(dtype, torch.dtype) else torch.float32
        return torch.as_tensor(h, dtype=torch_dtype, device=device)
    return h


def set_clk_pulse(h: np.ndarray | torch.Tensor, clk_pulse: int | bool) -> np.ndarray | torch.Tensor:
    """Return a copy of hidden state `h` with `CH_CLK_PULSE` set to `clk_pulse`."""
    clk_val = _validate_bit(clk_pulse, name="clk_pulse")
    if isinstance(h, torch.Tensor):
        if h.ndim not in (2, 3) or h.shape[-1] != D_MODEL:
            raise ValueError(f"Expected h shape (N, {D_MODEL}) or (B, N, {D_MODEL}), got {tuple(h.shape)}")
        out = h.clone()
        out[..., CH_CLK_PULSE] = clk_val
        return out
    arr = np.asarray(h)
    if arr.ndim not in (2, 3) or arr.shape[-1] != D_MODEL:
        raise ValueError(f"Expected h shape (N, {D_MODEL}) or (B, N, {D_MODEL}), got {arr.shape}")
    out_np = arr.copy()
    out_np[..., CH_CLK_PULSE] = clk_val
    return out_np


def set_circuit_inputs(
    h: np.ndarray | torch.Tensor,
    circuit: Circuit,
    inputs: Mapping[int, int] | Sequence[int],
) -> np.ndarray | torch.Tensor:
    """Return a copy of hidden state `h` with `INPUT` node `CH_VAL` channels updated."""
    input_map = _resolve_input_map(circuit, inputs)
    if isinstance(h, torch.Tensor):
        if h.ndim not in (2, 3) or h.shape[-2] != circuit.num_nodes or h.shape[-1] != D_MODEL:
            raise ValueError(
                f"Expected h shape (..., {circuit.num_nodes}, {D_MODEL}), got {tuple(h.shape)}"
            )
        out = h.clone()
        for iid, val in input_map.items():
            out[..., iid, CH_VAL] = val
        return out
    arr = np.asarray(h)
    if arr.ndim not in (2, 3) or arr.shape[-2] != circuit.num_nodes or arr.shape[-1] != D_MODEL:
        raise ValueError(
            f"Expected h shape (..., {circuit.num_nodes}, {D_MODEL}), got {arr.shape}"
        )
    out_np = arr.copy()
    for iid, val in input_map.items():
        out_np[..., iid, CH_VAL] = val
    return out_np


def decode_nodes_array(
    h: np.ndarray | torch.Tensor,
    *,
    threshold: float = 0.5,
) -> np.ndarray:
    """Decode node boolean values as an `int8` array of shape `(..., N)`."""
    if isinstance(h, torch.Tensor):
        arr = h.detach().cpu().to(torch.float32).numpy()
    else:
        arr = np.asarray(h, dtype=np.float32)

    if arr.ndim >= 2 and arr.shape[-1] == D_MODEL:
        vals = arr[..., CH_VAL]
    elif arr.ndim >= 2 and arr.shape[-1] == 1:
        vals = arr[..., 0]
    elif arr.ndim >= 1:
        vals = arr
    else:
        raise ValueError(f"Unsupported hidden state shape {arr.shape}")

    return (vals >= threshold).astype(np.int8)


def decode_nodes(
    h: np.ndarray | torch.Tensor,
    *,
    threshold: float = 0.5,
) -> list[int]:
    """Decode an unbatched hidden state `(N, D_MODEL)` into a list of node bits."""
    bits = decode_nodes_array(h, threshold=threshold)
    if bits.ndim != 1:
        raise ValueError(f"Expected unbatched state with 1D decoded nodes, got shape {bits.shape}")
    return [int(b) for b in bits.tolist()]


def decode_outputs(
    h: np.ndarray | torch.Tensor,
    circuit: Circuit,
    *,
    threshold: float = 0.5,
) -> list[int]:
    """Decode the ordered output node bits for `circuit` from an unbatched state."""
    node_vals = decode_nodes(h, threshold=threshold)
    if len(node_vals) != circuit.num_nodes:
        raise ValueError(f"Decoded {len(node_vals)} nodes, expected {circuit.num_nodes}")
    return [node_vals[oid] for oid in circuit.output_ids]


def pack_heterogeneous_batch(
    items: Sequence[
        tuple[Circuit, Mapping[int, int] | Sequence[int]]
        | tuple[Circuit, Mapping[int, int] | Sequence[int], Mapping[int, int] | None]
    ],
    *,
    pad_to: int | None = None,
    clk_pulse: int | bool = 0,
    dtype: np.dtype[Any] | type[np.floating[Any]] | torch.dtype = np.float32,
    as_torch: bool = False,
    device: torch.device | str | None = None,
) -> np.ndarray | torch.Tensor:
    """Pack heterogeneous circuits of varying sizes into one `(B, seq_len, D_MODEL)` batch.

    Unused trailing slots `k >= circuit.num_nodes` are filled with isolated `CONST0`
    dummy nodes carrying unique 7-bit bipolar addresses `k`, preventing any active node
    from attending to padding tokens (softmax leakage <= e^{-20}).
    """
    if not items:
        raise ValueError("items must contain at least one circuit")

    max_nodes = max(entry[0].num_nodes for entry in items)
    seq_len = max_nodes if pad_to is None else int(pad_to)
    if not (max_nodes <= seq_len <= MAX_NODES):
        raise ValueError(
            f"pad_to={seq_len} must satisfy max_nodes ({max_nodes}) <= pad_to <= {MAX_NODES}"
        )

    clk_val = _validate_bit(clk_pulse, name="clk_pulse")
    np_dtype = np.float32 if isinstance(dtype, torch.dtype) else dtype

    # Precompute isolated CONST0 padding template with unique 7-bit node addresses.
    pad_template = np.zeros((seq_len, D_MODEL), dtype=np_dtype)
    const0_ch = GATE_TYPE_TO_CH[GateType.CONST0]
    for k in range(seq_len):
        addr = encode_node_id(k, dtype=np_dtype)
        pad_template[k, SELF_ID_SLICE] = addr
        pad_template[k, FANIN_A_ID_SLICE] = addr
        pad_template[k, FANIN_B_ID_SLICE] = addr
        pad_template[k, const0_ch] = 1.0
        pad_template[k, CH_VAL] = 0.0
        pad_template[k, CH_SCRATCH_A] = 0.0
        pad_template[k, CH_SCRATCH_B] = 0.0
        pad_template[k, CH_CLK_PULSE] = clk_val

    batch_size = len(items)
    batch = np.broadcast_to(pad_template, (batch_size, seq_len, D_MODEL)).copy()

    for b, entry in enumerate(items):
        if len(entry) == 2:
            circuit, inputs = entry
            dff_state = None
        elif len(entry) == 3:
            circuit, inputs, dff_state = entry
        else:
            raise ValueError(f"Each item must be a 2- or 3-tuple, got length {len(entry)}")
        encoded = encode_circuit(
            circuit,
            inputs,
            clk_pulse=clk_pulse,
            dff_state=dff_state,
            dtype=np_dtype,
        )
        batch[b, : circuit.num_nodes, :] = encoded

    if as_torch or isinstance(dtype, torch.dtype):
        torch_dtype = dtype if isinstance(dtype, torch.dtype) else torch.float32
        return torch.as_tensor(batch, dtype=torch_dtype, device=device)
    return batch
