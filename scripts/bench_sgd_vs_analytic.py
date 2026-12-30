"""Empirical comparison: 146 hand-written weights vs. AdamW gradient descent.

Trains the exact same 8,352-parameter looped transformer architecture (`src/runner.py`,
`d_model=40, n_heads=2, d_head=8, d_ff=32, attn_scale=10.0`, no norm) on 2,048 seeded
combinational DAGs (dense all-node `CH_VAL` supervision) under two regimes:

  1. `sgd_scratch`: Random initialization trained from scratch with AdamW (2,000 steps).
  2. `sgd_noisy_recovery`: Analytic 146-weight solution perturbed with additive Gaussian
     noise (`sigma = 0.015`, collapsed well below 50% exact output), then fine-tuned
     with AdamW (2,000 steps) to test whether SGD can recover the analytic deadband basin.

Evaluated on the same held-out suites as `scripts/bench_precision_noise.py`:
  - `fuzzed_dags` (24 held-out DAGs x 4 inputs = 96 evals, depth <= 7)
  - `alu_4bit` (64 stratified cases, depth 11)
  - `adder_8bit` (64 cases, depth 17)

Runnable as:
    python -m scripts.bench_sgd_vs_analytic
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.circuit_encode import (
    FANIN_A_ID_SLICE,
    FANIN_B_ID_SLICE,
    SELF_ID_SLICE,
    CH_VAL,
    MAX_NODES,
    encode_node_id,
    D_ATTN,
    D_FF,
    D_MODEL,
    N_HEADS,
    encode_circuit,
    pack_heterogeneous_batch,
)
from src.runner import LoopedTransformerWeights, run_torch
from src.sim_oracle import (
    Circuit,
    build_4bit_alu,
    build_8bit_adder,
    evaluate_combinational_reference,
    fuzz_circuit,
)
from src.write_weights import DEFAULT_ARTIFACTS_DIR, build_weights

OUTPUT_PATH: Path = DEFAULT_ARTIFACTS_DIR / "sgd_vs_analytic.json"


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> i) & 1 for i in range(width)]


def _build_eval_suites(device: torch.device) -> dict[str, dict[str, Any]]:
    """Construct held-out evaluation suites matching bench_precision_noise.py."""
    suites: dict[str, dict[str, Any]] = {}

    # 1. Held-out fuzzed DAGs (24 circuits x 4 inputs = 96 evals, seeds 2026..2049)
    dag_circuits: list[Circuit] = []
    dag_inputs: list[list[int]] = []
    dag_targets: list[list[int]] = []
    dag_out_ids: list[list[int]] = []
    rng_eval = random.Random(9001)
    for idx in range(24):
        c = fuzz_circuit(
            seed=2026 + idx,
            num_inputs=rng_eval.randint(3, 5),
            num_gates=rng_eval.randint(8, 22),
            num_outputs=rng_eval.randint(2, 4),
        )
        for _ in range(4):
            inp = [rng_eval.randint(0, 1) for _ in range(len(c.input_ids))]
            ref_nodes = evaluate_combinational_reference(c, inp)
            dag_circuits.append(c)
            dag_inputs.append(inp)
            dag_targets.append(ref_nodes)
            dag_out_ids.append(list(c.output_ids))

    max_dag_depth = max(c.combinational_depth() for c in dag_circuits)
    x_dag = pack_heterogeneous_batch(list(zip(dag_circuits, dag_inputs)), pad_to=32, dtype=torch.float32, as_torch=True, device=device)
    suites["fuzzed_dags"] = {
        "x": x_dag.to(device),
        "num_steps": max_dag_depth,
        "targets": dag_targets,
        "out_ids": dag_out_ids,
        "num_nodes": [c.num_nodes for c in dag_circuits],
    }

    # 2. 4-bit ALU (64 stratified cases across ADD/AND/OR/XOR, depth 11)
    alu = build_4bit_alu()
    alu_xs: list[np.ndarray] = []
    alu_targets: list[list[int]] = []
    rng_alu = random.Random(4242)
    for op in range(4):
        for _ in range(16):
            a = rng_alu.randint(0, 15)
            b = rng_alu.randint(0, 15)
            inp = _int_to_bits(a, 4) + _int_to_bits(b, 4) + _int_to_bits(op, 2)
            ref_nodes = evaluate_combinational_reference(alu, inp)
            alu_xs.append(encode_circuit(alu, inp, clk_pulse=0, dtype=np.float32))
            alu_targets.append(ref_nodes)
    suites["alu_4bit"] = {
        "x": torch.from_numpy(np.stack(alu_xs, axis=0)).to(device),
        "num_steps": alu.combinational_depth(),
        "targets": alu_targets,
        "out_ids": [list(alu.output_ids)] * len(alu_targets),
        "num_nodes": [alu.num_nodes] * len(alu_targets),
    }

    # 3. 8-bit ripple-carry adder (64 cases, depth 17)
    adder8 = build_8bit_adder()
    add_xs: list[np.ndarray] = []
    add_targets: list[list[int]] = []
    rng_add = random.Random(8088)
    corners = [
        (0, 0, 0), (255, 1, 0), (255, 255, 1), (127, 1, 0), (170, 85, 0),
        (170, 85, 1), (15, 240, 1), (128, 128, 0), (1, 0, 1), (200, 100, 0),
    ]
    for idx in range(64):
        if idx < len(corners):
            a, b, cin = corners[idx]
        else:
            a = rng_add.randint(0, 255)
            b = rng_add.randint(0, 255)
            cin = rng_add.randint(0, 1)
        inp = _int_to_bits(a, 8) + _int_to_bits(b, 8) + [cin]
        ref_nodes = evaluate_combinational_reference(adder8, inp)
        add_xs.append(encode_circuit(adder8, inp, clk_pulse=0, dtype=np.float32))
        add_targets.append(ref_nodes)
    suites["adder_8bit"] = {
        "x": torch.from_numpy(np.stack(add_xs, axis=0)).to(device),
        "num_steps": adder8.combinational_depth(),
        "targets": add_targets,
        "out_ids": [list(adder8.output_ids)] * len(add_targets),
        "num_nodes": [adder8.num_nodes] * len(add_targets),
    }

    return suites


def _build_train_dataset(
    num_samples: int,
    pad_to: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `num_samples` seeded combinational DAGs packed to `pad_to` nodes."""
    rng = random.Random(77777)
    circuits: list[Circuit] = []
    inputs: list[list[int]] = []
    target_vals = np.zeros((num_samples, pad_to), dtype=np.float32)
    valid_mask = np.zeros((num_samples, pad_to), dtype=np.float32)

    for i in range(num_samples):
        c = fuzz_circuit(
            seed=100_000 + i,
            num_inputs=rng.randint(3, 5),
            num_gates=rng.randint(8, 22),
            num_outputs=rng.randint(2, 4),
        )
        inp = [rng.randint(0, 1) for _ in range(len(c.input_ids))]
        ref_nodes = evaluate_combinational_reference(c, inp)
        circuits.append(c)
        inputs.append(inp)
        target_vals[i, : c.num_nodes] = np.asarray(ref_nodes, dtype=np.float32)
        valid_mask[i, : c.num_nodes] = 1.0

    x_train_np = pack_heterogeneous_batch(list(zip(circuits, inputs)), pad_to=pad_to, dtype=np.float32, as_torch=False)
    # Randomize 7-bit bipolar node IDs across [0, MAX_NODES) per DAG so all 7 address
    # bits receive balanced {-1, +1} supervision (avoiding frozen high bits on N <= 32).
    addr_table = np.stack([encode_node_id(nid, dtype=np.float32) for nid in range(MAX_NODES)], axis=0)
    for i, c in enumerate(circuits):
        perm = rng.sample(range(MAX_NODES), pad_to)
        for k, node in enumerate(c.nodes):
            fa = node.fanin_a if node.fanin_a is not None else k
            fb = node.fanin_b if node.fanin_b is not None else k
            x_train_np[i, k, SELF_ID_SLICE] = addr_table[perm[k]]
            x_train_np[i, k, FANIN_A_ID_SLICE] = addr_table[perm[fa]]
            x_train_np[i, k, FANIN_B_ID_SLICE] = addr_table[perm[fb]]
        for k in range(c.num_nodes, pad_to):
            x_train_np[i, k, SELF_ID_SLICE] = addr_table[perm[k]]
            x_train_np[i, k, FANIN_A_ID_SLICE] = addr_table[perm[k]]
            x_train_np[i, k, FANIN_B_ID_SLICE] = addr_table[perm[k]]
    x_train = torch.from_numpy(x_train_np).to(device)
    return (
        x_train,
        torch.from_numpy(target_vals).to(device),
        torch.from_numpy(valid_mask).to(device),
    )


@torch.no_grad()
def _evaluate_weights(
    weights: LoopedTransformerWeights[torch.Tensor],
    suites: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Measure output-exact %, output-bit %, and all-node-bit % on each suite."""
    results: dict[str, dict[str, float]] = {}
    for name, s in suites.items():
        y = run_torch(s["x"], weights, num_steps=s["num_steps"], return_trace=False)
        vals = y[:, :, CH_VAL].detach().cpu().numpy()

        exact_cases = 0
        out_bits_ok = 0
        out_bits_total = 0
        node_bits_ok = 0
        node_bits_total = 0
        for i, ref_nodes in enumerate(s["targets"]):
            n_nodes = s["num_nodes"][i]
            preds = (vals[i, :n_nodes] >= 0.5).astype(np.int64)
            ref_arr = np.asarray(ref_nodes, dtype=np.int64)
            node_bits_ok += int(np.sum(preds == ref_arr))
            node_bits_total += n_nodes

            oids = s["out_ids"][i]
            o_ok = sum(1 for oid in oids if int(preds[oid]) == int(ref_arr[oid]))
            out_bits_ok += o_ok
            out_bits_total += len(oids)
            if o_ok == len(oids):
                exact_cases += 1

        n_cases = len(s["targets"])
        results[name] = {
            "output_exact_pct": round(100.0 * exact_cases / n_cases, 2),
            "output_bit_pct": round(100.0 * out_bits_ok / out_bits_total, 2),
            "node_bit_pct": round(100.0 * node_bits_ok / node_bits_total, 2),
        }
    return results


def _make_trainable_block(
    base_weights: LoopedTransformerWeights[np.ndarray],
    mode: str,
    device: torch.device,
    seed: int = 42,
    init_sigma: float = 0.015,
) -> tuple[dict[str, torch.nn.Parameter], torch.Tensor, torch.Tensor]:
    """Create trainable looped-block parameters (`w_q, w_k, w_v, w_o, w1, b1, w2`)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_embed = torch.from_numpy(base_weights.w_embed).to(device=device, dtype=torch.float32)
    w_out = torch.from_numpy(base_weights.w_out).to(device=device, dtype=torch.float32)

    names = ("w_q", "w_k", "w_v", "w_o", "w1", "b1", "w2")
    params: dict[str, torch.nn.Parameter] = {}
    if mode == "scratch":
        shapes = {
            "w_q": (D_ATTN, D_MODEL),
            "w_k": (D_ATTN, D_MODEL),
            "w_v": (D_ATTN, D_MODEL),
            "w_o": (D_MODEL, D_ATTN),
            "w1": (D_FF, D_MODEL),
            "b1": (D_FF,),
            "w2": (D_MODEL, D_FF),
        }
        for name in names:
            t = torch.empty(shapes[name], dtype=torch.float32)
            if t.ndim == 2:
                torch.nn.init.xavier_uniform_(t, generator=g)
            else:
                torch.nn.init.zeros_(t)
            params[name] = torch.nn.Parameter(t.to(device))
    elif mode == "noisy_recovery":
        for name in names:
            arr = torch.from_numpy(getattr(base_weights, name).copy()).to(torch.float32)
            noise = torch.randn(arr.shape, generator=g, dtype=torch.float32) * init_sigma
            params[name] = torch.nn.Parameter((arr + noise).to(device))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return params, w_embed, w_out


def _pack_weights(
    params: dict[str, torch.nn.Parameter],
    w_embed: torch.Tensor,
    w_out: torch.Tensor,
    attn_scale: float,
) -> LoopedTransformerWeights[torch.Tensor]:
    return LoopedTransformerWeights(
        n_heads=N_HEADS,
        w_embed=w_embed,
        w_q=params["w_q"],
        w_k=params["w_k"],
        w_v=params["w_v"],
        w_o=params["w_o"],
        w1=params["w1"],
        b1=params["b1"],
        w2=params["w2"],
        w_out=w_out,
        attn_scale=attn_scale,
    )



def _forward_differentiable(
    x: torch.Tensor,
    params: dict[str, torch.Tensor],
    w_embed: torch.Tensor,
    w_out: torch.Tensor,
    n_heads: int,
    attn_scale: float | None,
    num_steps: int,
) -> torch.Tensor:
    """Exact differentiable PyTorch forward pass matching src.runner.run_torch."""
    batch_size, seq_len, _ = x.shape
    d_attn = params["w_q"].shape[0]
    d_head = d_attn // n_heads
    scale = attn_scale if attn_scale is not None else (1.0 / (d_head ** 0.5))
    h = torch.nn.functional.linear(x, w_embed)
    for _ in range(num_steps):
        q = torch.nn.functional.linear(h, params["w_q"]).reshape(batch_size, seq_len, n_heads, d_head).transpose(1, 2)
        k = torch.nn.functional.linear(h, params["w_k"]).reshape(batch_size, seq_len, n_heads, d_head).transpose(1, 2)
        v = torch.nn.functional.linear(h, params["w_v"]).reshape(batch_size, seq_len, n_heads, d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).reshape(batch_size, seq_len, d_attn)
        h = h + torch.nn.functional.linear(ctx, params["w_o"])
        ff = torch.relu(torch.nn.functional.linear(h, params["w1"], params["b1"]))
        h = h + torch.nn.functional.linear(ff, params["w2"])
    return torch.nn.functional.linear(h, w_out)


def _train_regime(
    *,
    name: str,
    mode: str,
    base_weights: LoopedTransformerWeights[np.ndarray],
    x_train: torch.Tensor,
    y_target: torch.Tensor,
    valid_mask: torch.Tensor,
    suites: dict[str, dict[str, Any]],
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 128,
    lr: float = 3e-3,
    train_loop_steps: int = 8,
    init_sigma: float = 0.015,
    seed: int = 42,
) -> dict[str, Any]:
    params, w_embed, w_out = _make_trainable_block(
        base_weights, mode=mode, device=device, seed=seed, init_sigma=init_sigma
    )
    optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)

    eval_milestones = {0, 100, 250, 500, 1000, 1500, steps}
    trajectory: list[dict[str, Any]] = []
    num_train = x_train.shape[0]
    rng = torch.Generator(device=device).manual_seed(seed + 100)

    t0 = time.perf_counter()
    w = _pack_weights(params, w_embed, w_out, base_weights.attn_scale)
    trajectory.append({"step": 0, "train_loss": None, "eval": _evaluate_weights(w, suites)})

    last_loss = 0.0
    for step in range(1, steps + 1):
        idx = torch.randint(0, num_train, (batch_size,), generator=rng, device=device)
        xb = x_train[idx]
        yb = y_target[idx]
        mb = valid_mask[idx]

        optimizer.zero_grad(set_to_none=True)
        out = _forward_differentiable(
            xb, params, w_embed, w_out, base_weights.n_heads, base_weights.attn_scale, train_loop_steps
        )
        pred_val = out[:, :, CH_VAL]
        loss = ((pred_val - yb) ** 2 * mb).sum() / mb.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        optimizer.step()
        scheduler.step()
        last_loss = float(loss.detach().item())

        if step in eval_milestones:
            w = _pack_weights(params, w_embed, w_out, base_weights.attn_scale)
            trajectory.append(
                {
                    "step": step,
                    "train_loss": round(last_loss, 6),
                    "eval": _evaluate_weights(w, suites),
                }
            )

    elapsed_s = round(time.perf_counter() - t0, 2)
    final_eval = trajectory[-1]["eval"]
    trainable_params = sum(p.numel() for p in params.values())
    return {
        "name": name,
        "mode": mode,
        "seed": seed,
        "init_sigma": init_sigma if mode == "noisy_recovery" else 0.0,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "train_loop_steps": train_loop_steps,
        "trainable_params": trainable_params,
        "elapsed_s": elapsed_s,
        "final_train_loss": round(last_loss, 6),
        "final_eval": final_eval,
        "trajectory": trajectory,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_weights = build_weights()

    print(f"[sgd-vs-analytic] device={device} (building datasets...)")
    suites = _build_eval_suites(device)
    x_train, y_target, valid_mask = _build_train_dataset(num_samples=2048, pad_to=32, device=device)

    # 1. Evaluate analytic 146-weight baseline
    analytic_t = LoopedTransformerWeights(
        n_heads=base_weights.n_heads,
        w_embed=torch.from_numpy(base_weights.w_embed).to(device),
        w_q=torch.from_numpy(base_weights.w_q).to(device),
        w_k=torch.from_numpy(base_weights.w_k).to(device),
        w_v=torch.from_numpy(base_weights.w_v).to(device),
        w_o=torch.from_numpy(base_weights.w_o).to(device),
        w1=torch.from_numpy(base_weights.w1).to(device),
        b1=torch.from_numpy(base_weights.b1).to(device),
        w2=torch.from_numpy(base_weights.w2).to(device),
        w_out=torch.from_numpy(base_weights.w_out).to(device),
        attn_scale=base_weights.attn_scale,
    )
    analytic_eval = _evaluate_weights(analytic_t, suites)
    print(f"[sgd-vs-analytic] analytic_146: {analytic_eval}")

    # 2. Train from random scratch (AdamW, 2,000 steps)
    scratch = _train_regime(
        name="sgd_scratch",
        mode="scratch",
        base_weights=base_weights,
        x_train=x_train,
        y_target=y_target,
        valid_mask=valid_mask,
        suites=suites,
        device=device,
        steps=2000,
        batch_size=128,
        lr=3e-3,
        train_loop_steps=8,
        seed=42,
    )
    print(f"[sgd-vs-analytic] sgd_scratch ({scratch['elapsed_s']}s): {scratch['final_eval']}")

    # 3. Train from noisy analytic basin (sigma=0.015 additive noise -> AdamW recovery)
    recovery = _train_regime(
        name="sgd_noisy_recovery",
        mode="noisy_recovery",
        base_weights=base_weights,
        x_train=x_train,
        y_target=y_target,
        valid_mask=valid_mask,
        suites=suites,
        device=device,
        steps=2000,
        batch_size=128,
        lr=2e-3,
        train_loop_steps=8,
        init_sigma=0.015,
        seed=42,
    )
    print(
        f"[sgd-vs-analytic] sgd_noisy_recovery ({recovery['elapsed_s']}s): "
        f"step0={recovery['trajectory'][0]['eval']} -> final={recovery['final_eval']}"
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "architecture": {
            "total_params": 8352,
            "looped_block_trainable_params": 5152,
            "analytic_looped_block_nonzero": 146,
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "d_ff": D_FF,
            "attn_scale": base_weights.attn_scale,
        },
        "train_dataset": {
            "num_dags": 2048,
            "pad_to": 32,
            "supervision": "dense_all_node_CH_VAL_mse",
        },
        "analytic_146": {
            "steps": 0,
            "nonzero_block_weights": 146,
            "eval": analytic_eval,
        },
        "sgd_scratch": scratch,
        "sgd_noisy_recovery": recovery,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[sgd-vs-analytic] wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
