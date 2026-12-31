# Exploratory Appendix: Off-the-Shelf `AdamW` Noisy-Recovery Probe

*Status: Exploratory single-seed probe (`seed=42`). Kept out of the main README because it confounds loop depth with sequence-length padding and is not a general claim about gradient descent.*

Starting near the exact 146-weight solution (`analytic + N(0, 0.015²)` across the 7 looped-block tensors, `5,152` trainable parameters), we ran a minimal `AdamW` loop (`2,000` steps, `batch_size=128`, cosine LR `2e-3`, final-step-only `CH_VAL` MSE at `R=8`, `seed=42`) on `2,048` seeded DAGs (`≤ 32` nodes, depth `≤ 7`, randomized 7-bit bipolar node IDs in `[0, 128)`) on an RTX 5070 Ti (`12.3 s`).

![Analytic 146 weights vs. 2,000 steps of AdamW noisy recovery](../artifacts/charts/sgd_vs_analytic.svg)

| Regime (Same 8,352-Param Architecture) | Training Steps | Nonzero Block Weights | Fuzzed DAGs (ID, depth ≤ 7) | 4-bit ALU (OOD, depth 11) | 8-bit Adder (OOD, depth 17) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Analytic 146w ISA (`weights.bin`)** | `0` | **`146`** | **`100.0%`** exact (`100.0%` bit) | **`100.0%`** exact (`100.0%` bit) | **`100.0%`** exact (`100.0%` bit) |
| **Off-the-shelf `AdamW` (`analytic + N(0, 0.015²)`)** | `2,000` (`12.3s`) | `5,152` dense | **`100.0%`** exact (`100.0%` bit) | **`98.4%`** exact (`99.7%` bit) | `14.1%` exact (`76.6%` bit) |

## Experimental Limits

1. **Padding & depth confound:** Training DAGs pad to `32` tokens while `adder_8bit` (`57`) and `alu_4bit` (`70`) shift both loop depth (`R=8 → 17`) and softmax denominator (`~2×` more keys).
2. **Single seed & device sensitivity:** This is a single-seed (`seed=42`) CUDA probe perturbing only the 7 block tensors (`5,152` params vs. all 9 tensors in `scripts/bench_precision_noise.py`), with depth-17 exactness varying across devices (`0–14%`).
3. **From-scratch baseline omitted:** The unnormalized from-scratch `AdamW` run (`lr=3e-3`, Xavier init) diverged to MSE `0.670` (worse than the `0.352` zero-block floor and `0.25` constant-`0.5` baseline; raw numbers remain in [`artifacts/sgd_vs_analytic.json`](../artifacts/sgd_vs_analytic.json)).

Reproduce with:

```bash
python -m scripts.bench_sgd_vs_analytic
```
