# loopgate

**An 8,352-parameter (33.4 KB) looped transformer with zero gradient training that simulates arbitrary combinational and clocked digital logic circuits — running in one persistent Triton TF32 kernel launch on RTX 5070 Ti (`sm_120`, 48.8 μs on `adder_4bit` at `R=16`), verified 100% exact in PyTorch native FP16/BF16 (`run_torch` at combinational depth, 224 cases), with a zero-backend WebGPU visualizer.**

No `float64` precision crutch. No `1e13` attention logit hacks. No circuit logic inside the runner. Every weight is analytically compiled into a single shared 2-head, 40-wide, 32-FFN transformer block without LayerNorm or RMSNorm, executed identically by NumPy, PyTorch, Triton, pure-FP32 WGSL WebGPU, and pure-JS fallback.

| Metric | Measured Value | Verification Source |
| :--- | :--- | :--- |
| **Total parameters** | `8,352` (`33,408` B = `32.6` KiB FP32; `< 20,000` budget, zeros included) | [`artifacts/model_meta.json`](artifacts/model_meta.json) |
| **Nonzero parameters** | `226` / `8,352` (`97.29%` sparse; `146` nonzero in the looped block) | [`artifacts/weights.bin`](artifacts/weights.bin) |
| **Kernel launches (`R=32`)** | `1` persistent CUDA kernel launch (`grid=(B,)`) | `tests/test_triton_parity.py` |
| **4-bit Adder latency (`R=64`)** | **`0.178 ms`** median (`11.94×` vs FP32 CUDA Graphs, **`11.03×`** vs TF32 CUDA Graphs) | [`artifacts/benchmark_results.json`](artifacts/benchmark_results.json) |
| **128-node DAG latency (`R=64`)** | **`0.555 ms`** median (`4.46×` vs FP32 CUDA Graphs, **`3.74×`** vs TF32 CUDA Graphs) | [`artifacts/benchmark_results.json`](artifacts/benchmark_results.json) |
| **PyTorch native FP16 / BF16 exactness** | **100.00%** output & all-node exact across `224` cases (`run_torch` at combinational depth; `0.00e+00` worst `CH_VAL` error) | [`artifacts/noise_sweep.json`](artifacts/noise_sweep.json) |
| **Weight-noise survival (100% prefix)** | Additive `σ ≤ 0.001–0.002` · Multiplicative `σ ≤ 0.002–0.005` (`5` seeds/`σ`) | [`artifacts/noise_sweep.json`](artifacts/noise_sweep.json) |
| **Runner purity** | Zero circuit/logic/norm imports or terms in [`src/runner.py`](src/runner.py) | AST check in `tests/test_runner_generic.py` |

---

## Demo

![loopgate 10-second live visualizer demo: carry ripple propagation, live bit toggle, Gaussian noise collapse and recovery](artifacts/demo/loopgate_demo.gif)

*12-second capture of the zero-backend visualizer (`web/`) running `adder_4bit` (`15+1`): carry propagation across loop steps `t = 0..9` with live attention arcs, an interactive input bit flip (`15+1 → 15+0 → 15+1`), and Gaussian weight-noise collapse (`σ: 0.000 → 0.010`) with instant recovery.*

---

## 1. Execution-Tier Latency Ladder (RTX 5070 Ti, `sm_120`)

![Single-Launch Persistent Triton Beats CUDA Graphs by up to 12.4x (11.4x vs TF32)](artifacts/charts/latency_ladder.svg)

Measured with pre-resident CUDA tensors on **NVIDIA GeForce RTX 5070 Ti** (`sm_120`, 70 SMs, 16,302.6 MiB, PyTorch `2.9.0+cu128`, Triton `3.5.0`, CUDA `12.8`). All timings are `triton.testing.do_bench` medians (`warmup=50 ms`, `rep=200 ms`, `batch_size=1`), excluding compile and host-to-device copy overhead. `torch._dynamo.reset()` runs per `(circuit, R)` to avoid cache-limit fallbacks.

Because the persistent Triton kernel uses TF32 matmuls (`tf32x3` on `W2` and optional `embed`/`out`) with FP32 softmax, **Tier 4 (`CUDA Graphs TF32`)** enables `torch.set_float32_matmul_precision("high")` and `allow_tf32=True` for a strictly like-for-like comparison alongside the strict IEEE FP32 baselines (Tiers 1–3). Across all 12 `(circuit, R)` cells and all 5 tiers, discrete outputs match `src/runner.py` 100% with measured `val_max_abs_diff = 0.0`.

| Circuit | `N` | Depth | `R` | Eager (FP32) | `torch.compile` (FP32) | CUDA Graphs (FP32) | CUDA Graphs (TF32) | Persistent Triton (1 launch) | vs GrpFP32 | vs GrpTF32 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adder_4bit` | 29 | 9 | 16 | 2.3279 ms | 2.1988 ms | 0.4997 ms | 0.4608 ms | **0.0488 ms** | 10.25× | **9.45×** |
| `adder_4bit` | 29 | 9 | 64 | 9.4319 ms | 8.6651 ms | 2.1230 ms | 1.9621 ms | **0.1778 ms** | 11.94× | **11.03×** |
| `adder_4bit` | 29 | 9 | 128 | 20.0524 ms | 20.3457 ms | 4.3347 ms | 4.0057 ms | **0.3499 ms** | 12.39× | **11.45×** |
| `adder_8bit` | 57 | 17 | 16 | 2.2932 ms | 2.1191 ms | 0.5287 ms | 0.4756 ms | **0.0672 ms** | 7.86× | **7.08×** |
| `adder_8bit` | 57 | 17 | 64 | 9.6403 ms | 8.6149 ms | 2.2609 ms | 2.0584 ms | **0.2515 ms** | 8.99× | **8.18×** |
| `adder_8bit` | 57 | 17 | 128 | 18.5135 ms | 19.8585 ms | 4.7288 ms | 4.2430 ms | **0.4951 ms** | 9.55× | **8.57×** |
| `alu_4bit` | 70 | 11 | 16 | 2.3471 ms | 2.1277 ms | 0.5406 ms | 0.4778 ms | **0.1410 ms** | 3.84× | **3.39×** |
| `alu_4bit` | 70 | 11 | 64 | 9.8674 ms | 9.4511 ms | 2.3812 ms | 2.0184 ms | **0.5424 ms** | 4.39× | **3.72×** |
| `alu_4bit` | 70 | 11 | 128 | 19.5235 ms | 19.6782 ms | 4.7985 ms | 4.2239 ms | **1.0862 ms** | 4.42× | **3.89×** |
| `circuit_128node` | 128 | 1 | 16 | 2.2718 ms | 2.2032 ms | 0.5629 ms | 0.4669 ms | **0.1430 ms** | 3.94× | **3.27×** |
| `circuit_128node` | 128 | 1 | 64 | 9.4528 ms | 9.3117 ms | 2.4733 ms | 2.0756 ms | **0.5549 ms** | 4.46× | **3.74×** |
| `circuit_128node` | 128 | 1 | 128 | 19.1558 ms | 18.6137 ms | 4.9381 ms | 4.1394 ms | **1.1060 ms** | 4.47× | **3.74×** |

Why the persistent kernel wins: at `d_model=40`, `d_ff=32`, and `N ≤ 128`, every step's hidden state fits completely in SM registers and shared memory. Eager, `torch.compile`, and CUDA Graphs still round-trip activations through HBM/L2 between hundreds of tiny per-step kernel launches; fusing all `R` iterations into a single `@triton.jit` launch eliminates both dispatch and intermediate memory traffic. Notice the step jump between `adder_8bit` (`BLOCK_N=64`, `4` warps) and `alu_4bit` (`BLOCK_N=128`, `8` warps) where the kernel transitions to the 128-node tile.

---

## 2. Precision & Weight-Noise Collapse Analysis

![Bipolar Addressing Holds 100% Exact in FP16/BF16 and Survives up to σ ≤ 0.005 Multiplicative Noise](artifacts/charts/noise_collapse.svg)

### Precision Sweep (`σ = 0`, 224 evaluations across 3 suites)

Suites evaluated at each circuit's combinational depth:
- **`alu_4bit`**: 1 circuit, 64 stratified cases across `ADD`/`AND`/`OR`/`XOR` (depth 11)
- **`adder_8bit`**: 1 circuit, 10 corner + 54 random cases (depth 17)
- **`fuzzed_dags`**: 24 seeded combinational DAGs × 4 input vectors = 96 evaluations (max depth 7)

| Precision Config | `alu_4bit` OutExact | `adder_8bit` OutExact | `fuzzed_dags` OutExact | Finite Rate | Worst `\|CH_VAL err\|` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fp64` | 100.0% | 100.0% | 100.0% | 100.0% | `0.00e+00` |
| `fp32` | 100.0% | 100.0% | 100.0% | 100.0% | `0.00e+00` |
| `bf16_fp32_attn` | 100.0% | 100.0% | 100.0% | 100.0% | `0.00e+00` |
| `bf16_native_attn` | 100.0% | 100.0% | 100.0% | 100.0% | `0.00e+00` |
| `fp16_fp32_attn` | 100.0% | 100.0% | 100.0% | 100.0% | `0.00e+00` |
| `fp16_native_attn` | 100.0% | 100.0% | 100.0% | 100.0% | `0.00e+00` |

### Why No `float64` / `1e13`-Logit Crutch Is Needed

Many analytic transformer constructions use extreme logit temperatures (`~1e13` in `float64`) to approximate hard argmax attention, overflowing FP16 (`max = 65,504`) immediately and collapsing under low precision. `loopgate` avoids this with two complementary mechanisms:

1. **Bounded 7-bit bipolar addressing (`max |logit| = 70`):** Each node `id ∈ [0, 128)` and fan-in pointer is encoded in `{-1, +1}^7`. With `attn_scale = 10.0`, an exact address match scores `+7 × 10 = +70`, while even a 1-bit Hamming mismatch drops to `+5 × 10 = +50` — a fixed **`20.0` logit margin**. Across up to `127` competing nodes, softmax leakage is strictly bounded by `127 · e^{-20} ≈ 2.6 × 10^{-7}`, while `max |logit| = 70` sits comfortably inside FP16/BF16 dynamic range.
2. **Hard `τ(z)` snapping every step:** Each gate truth table is implemented by a pair of ReLU neurons computing `τ(z) = ReLU(z) - ReLU(z - 1)`. Because `τ(z)` is flat (`0` for `z ≤ 0`, `1` for `z ≥ 1`), inputs weighted by `±4.0` and shifted by half-integer biases (`-13.5`, `-9.5`, `-5.5`, `-1.5`) sit at least **`±1.5` units deep** inside the saturated deadband. Any sub-`1e-6` attention leakage is wiped cleanly to exact `0.0` or `1.0` on every single loop iteration instead of accumulating across `R` steps.

### Weight-Noise Collapse Summary (FP32, 5 seeds/`σ`, `σ ∈ [0.0, 0.1]`)

`max_sigma_100pct_output_exact` is the highest `σ` in the **contiguous prefix from `σ = 0`** where exact-output accuracy remains 100.0%:

| Mode | Suite | Max `σ` (100% prefix) | First `σ < 99%` | First `σ < 50%` |
| :--- | :--- | ---: | ---: | ---: |
| **Additive** `W + N(0, σ²)` | `alu_4bit` (d=11) | `0.001` | `0.002` | `0.010` |
| **Additive** `W + N(0, σ²)` | `adder_8bit` (d=17) | `0.001` | `0.002` | `0.005` |
| **Additive** `W + N(0, σ²)` | `fuzzed_dags` (d≤7) | `0.002` | `0.005` | `0.015` |
| **Multiplicative** `W · (1 + N(0, σ²))` | `alu_4bit` (d=11) | `0.002` | `0.005` | `0.015` |
| **Multiplicative** `W · (1 + N(0, σ²))` | `adder_8bit` (d=17) | `0.005` | `0.010` | `0.010` |
| **Multiplicative** `W · (1 + N(0, σ²))` | `fuzzed_dags` (d≤7) | `0.005` | `0.010` | `0.030` |

**Why additive vs multiplicative noise diverge by 2×–5×:** The compiled weights are **`97.29%` sparse** (`8,126` exact zeros out of `8,352` parameters). Multiplicative noise `W · (1 + ε)` leaves every structural zero identically zero, so perturbations stay confined to the 226 active signal paths and only need to respect the `±1.5` `τ(z)` deadband. Additive noise `W + ε` fills all `8,126` zeros with dense Gaussian cross-talk across address bits, scratch channels, and residual streams, likely injecting compounding drift over `R` recurrent steps (mean max value error on `adder_8bit` reaches `2.46 × 10^{12}` at `σ = 0.1` additive vs `7.06 × 10^{10}` multiplicative, while remaining 100% finite).

---

## 3. Architecture & Parameter Budget (`8,352` Params)

The runner in [`src/runner.py`](src/runner.py) implements the strictly task-agnostic recurrence:

```text
h_0 = x @ W_embed.T
for _ in range(R):
    h = h + Attn(h)                    # 2 heads, d_head=8, attn_scale=10.0, no norm
    h = h + W2 @ ReLU(W1 @ h + b1)     # d_model=40, d_ff=32, no norm
y   = h_R @ W_out.T
```

AST tests in [`tests/test_runner_generic.py`](tests/test_runner_generic.py) enforce zero circuit/logic imports, identifiers, string literals, or `LayerNorm`/`RMSNorm` terms inside `src/runner.py`.

### Exact Tensor & Sparsity Breakdown (`artifacts/model_meta.json`)

| Tensor | Shape | Total Params | Bytes (FP32) | Nonzero | Sparsity | Role |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `w_embed` | `[40, 40]` | 1,600 | 6,400 | 40 | 97.50% | Identity input projection |
| `w_q` | `[16, 40]` | 640 | 2,560 | 14 | 97.81% | Head 0 reads `fanin_a_id`, Head 1 reads `fanin_b_id` |
| `w_k` | `[16, 40]` | 640 | 2,560 | 14 | 97.81% | Both heads match against `self_id` |
| `w_v` | `[16, 40]` | 640 | 2,560 | 2 | 99.69% | Reads `CH_VAL` (ch 31) |
| `w_o` | `[40, 16]` | 640 | 2,560 | 2 | 99.69% | Writes `CH_SCRATCH_A` (32), `CH_SCRATCH_B` (33) |
| `w1` | `[32, 40]` | 1,280 | 5,120 | 64 | 95.00% | Wipe pairs + 11 `τ(z)` gate truth-table pairs |
| `b1` | `[32]` | 32 | 128 | 22 | 31.25% | Half-integer deadband biases |
| `w2` | `[40, 32]` | 1,280 | 5,120 | 28 | 97.81% | Writes wiped scratch + snapped `CH_VAL` |
| `w_out` | `[40, 40]` | 1,600 | 6,400 | 40 | 97.50% | Identity readout projection |
| **Total** | — | **8,352** | **33,408** | **226** | **97.29%** | **41.8% of the `< 20,000` budget** |

### 40-Channel Token State (`d_model = 40`)

| Channels | Width | Signal |
| :--- | ---: | :--- |
| `0..6` | 7 | `self_id` — 7-bit bipolar node address in `{-1, +1}^7` |
| `7..13` | 7 | `fanin_a_id` — primary fan-in pointer (Head 0 query) |
| `14..20` | 7 | `fanin_b_id` — secondary fan-in pointer (Head 1 query) |
| `21..30` | 10 | `gate_type` one-hot (`INPUT`, `CONST0`, `CONST1`, `NOT`, `AND`, `OR`, `NAND`, `NOR`, `XOR`, `DFF`) |
| `31` | 1 | `val` — current boolean logic level (`0.0` / `1.0`) |
| `32` | 1 | `scratch_a` — Head 0 fetched value (wiped to `0` at end of every step) |
| `33` | 1 | `scratch_b` — Head 1 fetched value (wiped to `0` at end of every step) |
| `34` | 1 | `clk_pulse` — `0` holds DFF state; `1` latches `fanin_a` simultaneously |
| `35..39` | 5 | Zero-padded headroom |

---

## 4. Honest Limitations & Blackwell (`sm_120`) Kernel Profile

We explicitly publish constraints rather than hiding them:

- **`B=1` single-CTA occupancy:** For single-circuit latency (`B=1`), the persistent Triton kernel launches `grid=(1,)` — occupying **1 of 70 SMs** on the RTX 5070 Ti. This minimizes single-circuit latency via on-chip residency, not full-GPU throughput. Batched execution (`grid=(B,)`) scales linearly across SMs.
- **255-register ceiling & minor spills at `N > 32`:** At `BLOCK_N=64` and `BLOCK_N=128`, the kernel hits the hardware 255-register ceiling and spills a small number of registers to local memory, while staying well under the 99 KB `sm_120` SMEM limit and using zero datacenter-only PTX (`tcgen05`, `wgmma`, `tmem`).

| Circuit | `seq_len` | `BLOCK_N` | `num_warps` | SMEM (B) | SMEM Limit (B) | `n_regs` | `n_spills` | Forbidden PTX |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `adder_4bit` | 29 | 32 | 4 | 49,152 | 101,376 | 148 | 0 | `[]` |
| `adder_8bit` | 57 | 64 | 4 | 49,152 | 101,376 | 254 | **2** | `[]` |
| `alu_4bit` | 70 | 128 | 8 | 57,344 | 101,376 | 255 | 0 | `[]` |
| `circuit_128node` | 128 | 128 | 8 | 57,344 | 101,376 | 255 | **10** | `[]` |

- **TF32 matmuls in Triton:** Triton uses TF32 tensor-core dots for `Q/K/V`, `QK^T`, `PV`, `W_o`, and `W1`, with FP32 softmax and `tf32x3` on `W2` (and optional `embed`/`out`). Discrete outputs are exact with `CH_VAL` drift guaranteed `< 1e-3` (measured `0.0` across all 12 benchmark cells).
- **128-node circuit ceiling:** 7-bit bipolar addresses cap a single circuit at `128` gates; larger circuits require widening `ADDR_BITS` and `d_model`.
- **Sequential `clk_pulse` contract:** Synchronous circuits assume `clk_pulse=0` settling ticks followed by a single `clk_pulse=1` capture tick (see [`src/sim_oracle.py`](src/sim_oracle.py)).
- **Above-1 ms latency at `R=128`, `N ≥ 70`:** `triton_persistent` stays `< 1 ms` on both median (`0.178–0.555 ms`) and `event_p95_ms` (`0.449–0.947 ms`) up to `R=64` across all 4 circuits (and `< 1 ms` `event_p95_ms` at `R=32` in `tests/test_triton_parity.py`). At `R=128`, `adder_4bit` (`0.350 ms` median, `0.628 ms` p95) and `adder_8bit` (`0.495 ms` median, `0.908 ms` p95) remain sub-1 ms while `alu_4bit` (`1.086 ms` median, `1.969 ms` p95) and `circuit_128node` (`1.106 ms` median, `1.955 ms` p95) exceed 1 ms.

---

## 5. One-Command Reproduction & Local WebGPU Visualizer

### Reproduce Artifacts, Charts, and Tests

Using Python 3.12+ with PyTorch (`cu128`), Triton, NumPy, pytest, and Node.js (for JS reference engine parity tests; note that CI and `tests/test_webgpu_parity.py` verify the pure-JS `f32` reference engine plus static WGSL shader/layout checks rather than headless GPU WebGPU execution):

```bash
# Optional: regenerate analytic weights, model_meta.json, and golden_trace.json
~/activation-steering-lab/.venv/bin/python -m src.write_weights

# Run 5-tier latency ladder, precision/noise sweep, editorial SVG charts, and full test suite
~/activation-steering-lab/.venv/bin/python -m scripts.bench_latency && \
~/activation-steering-lab/.venv/bin/python -m scripts.bench_precision_noise && \
~/activation-steering-lab/.venv/bin/python -m scripts.generate_charts && \
~/activation-steering-lab/.venv/bin/pytest -q
```

### Launch the Zero-Backend WebGPU Visualizer

`web/` is plain ES modules + pure-`f32` WGSL with zero build step and zero external CDN dependencies (plus automatic `device.lost` fallback to pure-JS `f32`, and opt-in simulated `f16` / Gaussian weight-noise controls):

```bash
python3 -m http.server 8000
# Open http://localhost:8000/web/
```

---

## Repository Map

| Path | Responsibility |
| :--- | :--- |
| [`src/runner.py`](src/runner.py) | Strictly task-agnostic looped transformer (`NumPy float64` + `PyTorch fp32/bf16/fp16`) |
| [`src/sim_oracle.py`](src/sim_oracle.py) | Ground-truth digital logic simulator, circuit builders, and fuzzer |
| [`src/circuit_encode.py`](src/circuit_encode.py) | 40-channel bipolar circuit encoder/decoder |
| [`src/write_weights.py`](src/write_weights.py) | Analytic `< 20K`-weight compiler and artifact exporter |
| [`src/triton_persistent.py`](src/triton_persistent.py) | Single-launch persistent Triton kernel tuned for consumer Blackwell (`sm_120`) |
| [`scripts/bench_latency.py`](scripts/bench_latency.py) | 5-tier CUDA latency ladder (including TF32-matched CUDA Graphs) |
| [`scripts/bench_precision_noise.py`](scripts/bench_precision_noise.py) | FP64/FP32/BF16/FP16 precision sweep & additive/multiplicative noise collapse sweep |
| [`scripts/generate_charts.py`](scripts/generate_charts.py) | Zero-dependency stdlib SVG chart generator |
| [`web/`](web/) | Pure-`f32` WGSL compute shader + interactive visualizer (`index.html`, `style.css`, `engine.js`, `main.js`) |
| [`artifacts/`](artifacts/) | Exported weights (`weights.bin`, `weights.npz`), metadata, golden traces, benchmark JSONs, and SVG charts |
| [`tests/`](tests/) | 76 unit, AST-purity, accuracy, Triton single-launch, SMEM/PTX, and JS reference engine / static WGSL parity tests |
