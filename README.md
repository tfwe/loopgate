# loopgate

**A 146-weight digital-logic interpreter inside one frozen looped transformer** — it executes arbitrary `≤ 128`-node clocked circuits (inputs, constants, gates, and flip-flops) encoded in the input tokens, and muting 10 specific weights turns every `XOR` gate into `OR` live. All `8,352` parameters (`33.4 KB` FP32; `146` nonzero looped-block weights + `80` identity I/O weights) are analytically constructed with zero training, verified bit-exact across `224` native FP16/BF16 test cases, and accelerated via a single-launch persistent Triton kernel and a zero-backend WebGPU browser lab.

**[Try the live browser demo & Weight-Space Ablation Lab → `carloflores.com/loopgate`](https://carloflores.com/loopgate/)** · **[Jump straight into live `XOR → OR` surgical ablation (`-10` weights) → `#circuit=rule110_24&ablate=gate_XOR_and`](https://carloflores.com/loopgate/#circuit=rule110_24&ablate=gate_XOR_and)**

![loopgate 15-second live visualizer demo: Rule 110 spacetime diagram, live surgical weight-space ablation (XOR to OR and scratch explosion), 8-bit Fibonacci state machine, and custom logic DSL compiler](artifacts/demo/loopgate_demo.gif)

*15-second capture of the zero-backend visualizer (`web/`, pure-FP32 WebGPU + JS fallback) running on the exact same frozen 33.4 KB weights: **0–4s** 24-cell periodic Rule 110 (`120` nodes) evolving `g0 → g28` on all `146` looped-block weights; **4–8s** live surgical ablation via the 60s Tour — muting `XOR_and` (`-10` weights, degrading `XOR → OR` live with `40 / 120` mismatches), muting `wipe_scratch_a` (`-4` weights, causing residual scratch explosion), and restoring `146 / 146` weights; **8–11.5s** externally clocked 8-bit Fibonacci machine counting `0 → 233`; **11.5–15s** live Custom DSL compiling a 2-bit multiplier (`3 × 3 = 9`) with Head 0 / Head 1 attention arcs.*

| Metric | Measured Value | Verification Source |
| :--- | :--- | :--- |
| **Total parameters** | `8,352` (`33,408` B = `32.6` KiB FP32, zeros included) | [`artifacts/model_meta.json`](artifacts/model_meta.json) |
| **Nonzero parameters** | `146` in the looped block (`124` weights + `22` biases; `97.17%` sparse of `5,152`) · `226` / `8,352` total incl. `80` identity I/O (`97.29%` sparse) | [`artifacts/weights.bin`](artifacts/weights.bin) |
| **Heterogeneous batch throughput (`N=64, R=16`)** | **`1.30M` 16-tick passes/s** peak at `B=1,024` (`0.77 µs/pass`, `5.26×` vs TF32 CUDA Graphs); **`4,096` distinct circuits in `3.36 ms`** (**`5.17×`** vs chunked `4×1024` TF32 CUDA Graphs, **1 launch**; `R=32` settled: `598k/s`, `5.02×`) | [`artifacts/batch_benchmark_results.json`](artifacts/batch_benchmark_results.json) |
| **Heterogeneous batch throughput (`N=128, R=16`)** | **`4,096` distinct circuits in `9.20 ms`** (`2.25 µs/pass`, **`8.22×`** vs chunked `4×1024` TF32 CUDA Graphs, **1 launch**) | [`artifacts/batch_benchmark_results.json`](artifacts/batch_benchmark_results.json) |
| **Single-circuit latency (`B=1`, settled)** | **`3.24×–11.06×`** vs TF32 CUDA Graphs (`adder_4bit`: `0.049 ms` at `R=16` / `9.37×`, `0.178 ms` at `R=64` / `11.06×`, `0.350 ms` at `R=128` / `11.03×`) | [`artifacts/benchmark_results.json`](artifacts/benchmark_results.json) |
| **PyTorch native FP16 / BF16 exactness** | **100.00%** output & all-node exact across `224` cases (`0.00e+00` worst `CH_VAL` error) | [`artifacts/noise_sweep.json`](artifacts/noise_sweep.json) |
| **Weight-noise survival (100% prefix)** | Additive `σ ≤ 0.001–0.002` · Multiplicative `σ ≤ 0.002–0.005` (`5` seeds/`σ`) | [`artifacts/noise_sweep.json`](artifacts/noise_sweep.json) |
| **Runner purity** | Zero circuit/logic/norm imports or terms in [`src/runner.py`](src/runner.py) | AST check in `tests/test_runner_generic.py` |

---

## Why This Exists & Prior Work

This is a **systems and numerical-engineering showcase**, not a claim about how gradient-trained LLMs learn logic and not a replacement for Verilator or conventional RTL simulators. All weights are **analytically constructed** (zero training). Circuits live in the **input tokens**, while the fixed weights act as a netlist interpreter. The host loop drives the external `clk_pulse` channel (`ch 34`) and combinational settling depth `R`, and fixed 7-bit bipolar addressing bounds circuits to `N ≤ 128` nodes including inputs and constants (so the 24-cell periodic Rule 110 ring is a `2²⁴`-state finite instantiation of a Turing-complete local rule, not an unbounded tape).

- **Constant-attention property:** Because `Q` and `K` read only static address channels (`fanin_a`, `fanin_b`, `self_id`) that are never modified inside the loop, the attention pattern is identical across all `R` ticks — a fixed pointer gather followed by ReLU threshold logic. Neither the persistent Triton kernel nor the PyTorch baselines cache `QK^T` across steps because `src/runner.py` is kept strictly generic.

- **Relation to prior work:** [Dehghani et al. (2018), *Universal Transformers*](https://arxiv.org/abs/1807.03819) introduced weight-tied looped transformers; [Pérez et al. (2021), *Attention is Turing-Complete*](https://jmlr.org/papers/v22/20-302.html) builds a hard-attention, unbounded-precision encoder-decoder per Turing machine (universality via a universal machine); [Giannou et al. (2023), *Looped Transformers as Programmable Computers*](https://arxiv.org/abs/2301.13196) constructs a fixed-weight looped transformer executing sequential `SUBLEQ`-style (`FLEQ`) programs in input tokens; [Weiss et al. (2021)](https://arxiv.org/abs/2106.06981) introduced the RASP language, while [Tracr (Lindner et al., 2023)](https://arxiv.org/abs/2301.05062) and [ALTA (Shaw et al., 2024)](https://arxiv.org/abs/2410.18077) compile programs into *per-program* weights (with ALTA adding loops in Universal Transformers); [Merrill & Sabharwal (2023)](https://arxiv.org/abs/2210.02671) characterize log-precision (and discuss finite-precision) expressivity bounds; [Fan et al. (2024)](https://arxiv.org/abs/2409.15647) train looped transformers for length generalization by supervising the output at varied loop counts without intermediate-step supervision; [Percepta (March 2026)](https://percepta.ai/blog/can-llms-be-computers) ([`transformer-vm`](https://github.com/Percepta-Core/transformer-vm)) analytically compiles a WebAssembly VM into transformer weights; and [Loom (2026)](https://arxiv.org/abs/2604.08816) builds a full program-independent fixed-weight neural computer architecture with in-browser and FPGA execution. `loopgate` occupies a narrower, complementary niche: **(1)** a tiny, fully inspectable **146-weight parallel netlist interpreter** where all `≤ 128` nodes evaluate simultaneously per tick, **(2)** **bounded-logit (`max |logit| = 70`) exact native FP16/BF16 execution** without `float64` or hard-attention assumptions, and **(3)** **single-launch persistent Triton** heterogeneous multi-circuit batching paired with an interactive WebGPU surgical-ablation lab.
- **Explicit numerical trade-off:** Avoiding `float64` and extreme attention temperatures is not free — `loopgate` buys bounded `max |logit| = 70` (with 1-bit Hamming separation giving a `20.0` logit margin and `≤ 127 · e⁻²⁰ ≈ 2.6 × 10⁻⁷` FP32/BF16 softmax leakage, snapped back to exact `{0, 1}` on every tick by the `τ(z)` deadband; in FP16, `e⁻²⁰ ≈ 2.06 × 10⁻⁹` also underflows below FP16's smallest subnormal `5.96 × 10⁻⁸` to `0`) by fixing a 7-bit bipolar address space (`N ≤ 128` nodes).
- **Concrete engineering contributions:** (1) An explicit, inspectable **146-weight netlist interpreter** ([`src/write_weights.py`](src/write_weights.py)) in standard attention + ReLU, (2) bounded 7-bit bipolar addressing + `τ(z)` deadband snapping for exact native FP16/BF16 across all `224` tested cases, (3) a single-launch persistent Triton kernel on consumer Blackwell (`sm_120`) hitting `1.30M` distinct circuits/sec at `N=64, B=1,024` (`5.26×` vs TF32 CUDA Graphs), `5.17×` (`N=64`) and `8.22×` (`N=128`) vs chunked `4×1024` TF32 CUDA Graphs at `B=4,096`, and `3.24×–11.06×` at `B=1` across settled circuits, and (4) a live zero-backend WebGPU spacetime visualizer, custom-logic compiler, and **surgical weight-ablation lab**.
- **Speedup scope:** GPU latency and throughput comparisons measure **execution tiers of the same looped transformer**. A direct gate simulator in plain Python is much faster (`~11 µs` for `adder_4bit` on CPU vs. `49 µs` for the Triton transformer on RTX 5070 Ti); the point here is the construction and on-chip persistent kernel.
---

## 1. How the 146 Nonzero Weights Work (Weight-Space ISA)

Every parameter in the recurrent transformer block in [`src/write_weights.py`](src/write_weights.py#L110-L212) is analytically constructed — **146 nonzero floats** inside the loop (`226` total including the `40 + 40` identity entries in `w_embed` and `w_out`). Zero black-box mystery: the entire externally clocked interpreter decomposes into **three weight-space primitives** (with a fixed non-default attention temperature `attn_scale = 10.0` vs. standard `1/√8 ≈ 0.354`) operating on a 40-channel residual stream (`self_id[0..6]`, `fanin_a[7..13]`, `fanin_b[14..20]`, `gate_type[21..30]`, `val[31]`, `scratch_a[32]`, `scratch_b[33]`, `clk[34]`).

```mermaid
flowchart LR
    H["40-ch Token State<br/>(id, fanin_a/b, type, val, clk)"]
    subgraph ATTN["1. Dual-Port Pointer Bus (32 weights, all 1.0)"]
        H0["Head 0: fanin_a -> self_id<br/>copies val -> scratch_a (ch 32)"]
        H1["Head 1: fanin_b -> self_id<br/>copies val -> scratch_b (ch 33)"]
    end
    subgraph ERASE["2. Residual-Stream Erase (12 weights, FFN 0..5)"]
        W["-ReLU(x) + ReLU(-x) = -x<br/>zeros scratch_a, scratch_b, old val"]
    end
    subgraph ALU["3. Parallel ALU + DFF (102 weights, FFN 6..27)"]
        T["11 tau(z) = ReLU(z) - ReLU(z-1) pairs<br/>evaluate every gate & snap val in {0, 1}"]
    end
    H --> H0 & H1
    H0 & H1 --> W --> T -->|"next loop step (R ticks)"| H
```

### Complete Weight-Space ISA (All 146 Nonzero Block Weights)

Let `τ(z) = ReLU(z) - ReLU(z - 1)` denote the two-neuron saturated step ramp (`0` for `z ≤ 0`, `1` for `z ≥ 1`). Every gate input is weighted by `±4.0` with half-integer biases (`-13.5, -9.5, -5.5, -1.5`) so valid Boolean states sit at least **`±1.5` deep** inside the flat deadband.

| Stage | Primitive | Location | Nonzero | Exact Weight-Space Equation | Writes | Mechanistic Role |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| **Pointer Bus** (`32`) | `head0_fanin_a` | Head 0 (`0..7`) | 16 | `Q=fanin_a[7..13]`, `K=self_id[0..6]`, `V=val[31]`, `O→ch 32` | `scratch_a` | Dereferences `fanin_a` (`+70` exact vs `≤ +50` mismatch) |
| **Pointer Bus** | `head1_fanin_b` | Head 1 (`8..15`) | 16 | `Q=fanin_b[14..20]`, `K=self_id[0..6]`, `V=val[31]`, `O→ch 33` | `scratch_b` | Dereferences `fanin_b` in parallel on the same step |
| **Erase** (`12`) | `wipe_scratch_a` | FFN `n 0..1` | 4 | `-ReLU(s_a) + ReLU(-s_a) = -s_a` | `scratch_a` | Overwrites residual register back to `0` |
| **Erase** | `wipe_scratch_b` | FFN `n 2..3` | 4 | `-ReLU(s_b) + ReLU(-s_b) = -s_b` | `scratch_b` | Overwrites residual register back to `0` |
| **Erase** | `clear_val` | FFN `n 4..5` | 4 | `-ReLU(val) + ReLU(-val) = -val` | `val` | Clears stale `val` (`CONST0` needs **0** gate weights) |
| **ALU / DFF** (`102`) | `gate_INPUT` | FFN `n 6..7` | 8 | `+τ(4·val + 8·is_INPUT - 9.5)` | `val` | Re-snaps and holds external input pins |
| **ALU / DFF** | `gate_CONST1` | FFN `n 8..9` | 6 | `+τ(4·is_CONST1 - 1.5)` | `val` | Drives constant `1` |
| **ALU / DFF** | `gate_NOT` | FFN `n 10..11` | 8 | `+τ(-4·s_a + 8·is_NOT - 5.5)` | `val` | Logical inverter `¬a` |
| **ALU / DFF** | `gate_AND` | FFN `n 12..13` | 10 | `+τ(4·s_a + 4·s_b + 8·is_AND - 13.5)` | `val` | Fires only when `a=1, b=1` (`z = +2.5`) |
| **ALU / DFF** | `gate_OR` | FFN `n 14..15` | 10 | `+τ(4·s_a + 4·s_b + 12·is_OR - 13.5)` | `val` | Fires when `a + b ≥ 1` (`z ≥ +2.5`) |
| **ALU / DFF** | `gate_NAND` | FFN `n 16..17` | 10 | `+τ(-4·s_a - 4·s_b + 12·is_NAND - 5.5)` | `val` | Fires unless `a=1, b=1` |
| **ALU / DFF** | `gate_NOR` | FFN `n 18..19` | 10 | `+τ(-4·s_a - 4·s_b + 8·is_NOR - 5.5)` | `val` | Fires only when `a=0, b=0` |
| **ALU / DFF** | `gate_XOR_or` | FFN `n 20..21` | 10 | `+τ(4·s_a + 4·s_b + 12·is_XOR - 13.5)` | `val` | Positive `+OR(a, b)` half of `XOR = OR - AND` |
| **ALU / DFF** | `gate_XOR_and` | FFN `n 22..23` | 10 | `-τ(4·s_a + 4·s_b + 8·is_XOR - 13.5)` | `val` | Negative `-AND(a, b)` cancellation half of `XOR` |
| **ALU / DFF** | `gate_DFF_hold` | FFN `n 24..25` | 10 | `+τ(4·val - 4·clk + 8·is_DFF - 9.5)` | `val` | Holds flip-flop state whenever `clk = 0` |
| **ALU / DFF** | `gate_DFF_capture` | FFN `n 26..27` | 10 | `+τ(4·s_a + 4·clk + 8·is_DFF - 13.5)` | `val` | Latches `fanin_a` on rising `clk = 1` pulse |
| **Tile Pad** | `pad` | FFN `n 28..31` | 0 | `0` | — | Zero padding to align `d_ff = 32` for GPU tiles |
| **Block Total** | **16 active primitives** | **2 heads + 28 neurons** | **146** | **All weights in `{-4, -1, 1, 4, 8, 12}` + half-int biases** | — | **+ `80` identity I/O weights (`w_embed`/`w_out`) = `226` total** |

### Live Surgical Ablation (Try It in the Browser)

Open the **Weight-Space ISA & Ablation** panel in the [live visualizer](https://carloflores.com/loopgate/) to mute any of these 16 primitives on the fly (running on both WebGPU and pure-JS) and observe its exact mechanistic failure mode:
- **Mute `gate_XOR_and` (`n 22..23`):** Every `XOR` gate immediately degrades into an `OR` gate (`1 ⊕ 1 = 1`), warping the Rule 110 spacetime diagram and corrupting Fibonacci/Adder sum bits.
- **Mute `wipe_scratch_a` (`n 0..1`):** Residual `scratch_a` accumulates across loop ticks instead of resetting to `0` (`Max |scratch|` climbs past `1.0` and saturates downstream gates).
- **Mute `gate_DFF_hold` (`n 24..25`):** Clocked flip-flops lose their latched bit whenever `clk = 0`, collapsing the 8-bit Fibonacci machine and Rule 110 state to `0`.

---

## 2. Execution-Tier Latency Ladder (`B=1`, RTX 5070 Ti `sm_120`)

![Single-Launch Persistent Triton: 3.2x to 11.1x Faster Than TF32 CUDA Graphs (B=1)](artifacts/charts/latency_ladder.svg)

Measured with pre-resident CUDA tensors on **NVIDIA GeForce RTX 5070 Ti** (`sm_120`, 70 SMs, 16,302.6 MiB, PyTorch `2.9.0+cu128`, Triton `3.5.0`, CUDA `12.8`). All timings are `triton.testing.do_bench` medians (`warmup=50 ms`, `rep=200 ms`, `batch_size=1`), excluding compile and host-to-device copy overhead. `torch._dynamo.reset()` runs per `(circuit, R)` to avoid cache-limit fallbacks.

Because the persistent Triton kernel uses TF32 matmuls (`tf32x3` on `W2` and optional `embed`/`out`) with FP32 softmax, **Tier 4 (`CUDA Graphs TF32`)** enables `torch.set_float32_matmul_precision("high")` and `allow_tf32=True` for a conservative comparison alongside strict IEEE FP32 baselines (Tiers 1–3; Triton's `tf32x3` on `W2` is slower than single-pass TF32). Across all 16 `(circuit, R)` cells and all 5 tiers, discrete outputs match `src/runner.py` 100% with measured `val_max_abs_diff = 0.0`.

| Circuit | `N` | Depth | `R` | Eager (FP32) | `torch.compile` (FP32) | CUDA Graphs (FP32) | CUDA Graphs (TF32) | Persistent Triton (1 launch) | vs GrpFP32 | vs GrpTF32 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adder_4bit` | 29 | 9 | 16 | 2.3123 ms | 2.5004 ms | 0.4968 ms | 0.4567 ms | **0.0488 ms** | 10.19× | **9.37×** |
| `adder_4bit` | 29 | 9 | 64 | 8.6902 ms | 8.9558 ms | 2.0848 ms | 1.9663 ms | **0.1778 ms** | 11.72× | **11.06×** |
| `adder_4bit` | 29 | 9 | 128 | 18.7097 ms | 20.4385 ms | 4.2920 ms | 3.8595 ms | **0.3498 ms** | 12.27× | **11.03×** |
| `adder_8bit` | 57 | 17 | 32 | 4.6075 ms | 4.3799 ms | 1.0518 ms | 0.9421 ms | **0.1286 ms** | 8.18× | **7.32×** |
| `adder_8bit` | 57 | 17 | 64 | 8.6589 ms | 8.7543 ms | 2.1053 ms | 1.8734 ms | **0.2496 ms** | 8.44× | **7.51×** |
| `adder_8bit` | 57 | 17 | 128 | 19.7105 ms | 22.8629 ms | 4.5084 ms | 4.0235 ms | **0.4952 ms** | 9.10× | **8.12×** |
| `alu_4bit` | 70 | 11 | 16 | 2.4246 ms | 2.1366 ms | 0.5372 ms | 0.4733 ms | **0.1409 ms** | 3.81× | **3.36×** |
| `alu_4bit` | 70 | 11 | 64 | 9.1449 ms | 8.3053 ms | 2.2673 ms | 2.1136 ms | **0.5425 ms** | 4.18× | **3.90×** |
| `alu_4bit` | 70 | 11 | 128 | 20.8918 ms | 20.0400 ms | 4.6009 ms | 4.2355 ms | **1.0815 ms** | 4.25× | **3.92×** |
| `circuit_128node` | 128 | 10 | 16 | 2.1504 ms | 2.0910 ms | 0.5565 ms | 0.4636 ms | **0.1430 ms** | 3.89× | **3.24×** |
| `circuit_128node` | 128 | 10 | 64 | 10.1739 ms | 8.4294 ms | 2.2221 ms | 1.9715 ms | **0.5516 ms** | 4.03× | **3.57×** |
| `circuit_128node` | 128 | 10 | 128 | 18.0017 ms | 22.2090 ms | 4.8041 ms | 3.9943 ms | **1.0974 ms** | 4.38× | **3.64×** |

*(All rows above are fully settled: `R ≥ depth`. Full 16-row dataset including `R=32` for all circuits is in `artifacts/benchmark_results.json`.)*

Why the persistent kernel wins: at `d_model=40`, `d_ff=32`, and `N ≤ 128`, every step's hidden state fits completely in SM registers and shared memory. Eager, `torch.compile`, and CUDA Graphs still round-trip activations through GDDR7/L2 between repeated per-step kernel launches; fusing all `R` iterations into a single `@triton.jit` launch eliminates both dispatch and intermediate memory traffic.

---

## 3. Heterogeneous Multi-Circuit Batching Across All 70 SMs (`B = 1 → 4,096`)

![Up to 1.30M Distinct Circuits/s in 1 Launch on RTX 5070 Ti](artifacts/charts/batch_throughput.svg)

Because every circuit's wiring lives in the **tokens** rather than the weights, a single `[B, N, 40]` batch packs **`B` completely different hardware topologies** (mixing `adder_4bit`, `adder_8bit`, `alu_4bit`, `fibonacci_8bit`, `rule110_24`, and thousands of unique fuzzed DAGs) padded with isolated unique-address `CONST0` tokens (`pack_heterogeneous_batch` in [`src/circuit_encode.py`](src/circuit_encode.py)). Launching `grid=(B,)` fans all `B` circuits across all **70 SMs** of the RTX 5070 Ti in **exactly 1 CUDA kernel launch**.

Scaling from `B = 1` to `B = 70` distinct circuits at `N=64, R=16` adds just **`1.8 µs`** total (`0.0672 ms → 0.0690 ms`), immediately breaking **1.01M circuits/sec**. Because an unchunked `B = 4,096` CUDA Graph hits a memory-footprint cliff when materializing `[4096, 2, N, N]` attention tensors (`31.38 ms` at `N=64`, vs. `4.13 ms` at `B=1,024`), we also benchmark a **chunked `4×1024` CUDA Graph** that replays four `B=1,024` slices inside a single captured graph (`17.39 ms` at `N=64` → **`5.17×`** vs Triton; `75.64 ms` at `N=128` → **`8.22×`**). Every slot across all 16 cells was verified **100% discrete-bit exact** against strict FP32 `run_torch` (`1` verified launch per cell).

| `pad_to` | `R` | Batch `B` (Unique Topologies) | Eager (TF32) | CUDA Graphs (TF32) | Chunked `4×1024` Grp | Persistent Triton (1 launch) | `µs` / circ | Circuits / s | vs Best Grp | Exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 1 | 5.0672 ms | 0.4465 ms | — | **0.0672 ms** | 67.20 µs | 14,881 | 6.65× | 1/1 |
| 64 | 16 | 16 | 3.5265 ms | 0.4995 ms | — | **0.0672 ms** | 4.20 µs | 238,095 | 7.43× | 16/16 |
| 64 | 16 | 70 *(all SMs)* | 2.4194 ms | 0.4773 ms | — | **0.0690 ms** | 0.99 µs | 1,015,081 | 6.92× | 70/70 |
| 64 | 16 | 256 | 2.7460 ms | 1.0660 ms | — | **0.2187 ms** | 0.85 µs | 1,170,789 | 4.88× | 256/256 |
| 64 | 16 | 1,024 | 6.5090 ms | 4.1332 ms | — | **0.7861 ms** | **0.77 µs** | **1,302,666** | 5.26× | 1,024/1,024 |
| 64 | 16 | 4,096 | 39.5925 ms | 31.3840 ms | **17.3875 ms** | **3.3617 ms** | 0.82 µs | 1,218,444 | **5.17×** *(9.34× unchunked)* | 4,096/4,096 |
| 128 | 16 | 1 | 2.2417 ms | 0.5357 ms | — | **0.1430 ms** | 143.01 µs | 6,993 | 3.75× | 1/1 |
| 128 | 16 | 70 *(all SMs)* | 2.7677 ms | 0.9003 ms | — | **0.1471 ms** | 2.10 µs | 475,854 | 6.12× | 70/70 |
| 128 | 16 | 1,024 | 27.1935 ms | 18.9874 ms | — | **2.3274 ms** | 2.27 µs | 439,974 | 8.16× | 1,024/1,024 |
| 128 | 16 | 4,096 | 122.8681 ms | 95.3440 ms | **75.6364 ms** | **9.2038 ms** | 2.25 µs | 445,034 | **8.22×** *(10.36× unchunked)* | 4,096/4,096 |
| 64 | 32 | 4,096 | 79.2975 ms | 60.7913 ms | **34.3852 ms** | **6.8440 ms** | 1.67 µs | 598,483 | **5.02×** *(8.88× unchunked)* | 4,096/4,096 |

*(Full 16-row dataset including `B=16, 256` at `N=128` and `B=1, 70, 1024` at `R=32` is in [`artifacts/batch_benchmark_results.json`](artifacts/batch_benchmark_results.json).)*

---

## 4. Precision & Weight-Noise Collapse Analysis

![Bipolar Addressing Holds 100% Exact in FP16/BF16 (Noise Limit: σ ≤ 0.001 Add / 0.005 Mult)](artifacts/charts/noise_collapse.svg)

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

### Why No `float64` or Extreme Attention Temperatures Are Needed

1. **Bounded 7-bit bipolar addressing (`max |logit| = 70`):** Each node `id ∈ [0, 128)` and fan-in pointer is encoded in `{-1, +1}^7`. With `attn_scale = 10.0`, an exact match scores `+70` vs `+50` for even a 1-bit Hamming mismatch — a fixed **`20.0` logit margin**. Across up to `127` competing nodes, FP32/BF16 softmax leakage is strictly bounded by `127 · e^{-20} ≈ 2.6 × 10^{-7}` (which `τ(z)` snaps back to exact `{0, 1}` on every tick); in FP16, `e^{-20} ≈ 2.06 × 10^{-9}` additionally underflows below FP16's smallest subnormal (`5.96 × 10^{-8}`) to exact `0`.
2. **Hard `τ(z)` snapping every step:** Each gate truth table uses a pair of ReLU neurons computing `τ(z) = ReLU(z) - ReLU(z - 1)`. Inputs weighted by `±4.0` and shifted by half-integer biases (`-13.5`, `-9.5`, `-5.5`, `-1.5`) sit at least **`±1.5` units deep** inside the saturated deadband, wiping sub-`1e-6` attention leakage back to exact `0.0` or `1.0` on every loop iteration.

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

**Why additive vs multiplicative diverge by 2×–5×:** The compiled weights are **`97.29%` sparse** (`8,126` exact zeros out of `8,352` parameters). Multiplicative noise `W · (1 + ε)` leaves every structural zero identically zero, while additive noise `W + ε` fills all `8,126` zeros with dense Gaussian cross-talk across channels and recurrent steps.

*(An exploratory single-seed `AdamW` noisy-recovery probe is archived in [`docs/adamw_probe.md`](docs/adamw_probe.md).)*

---

## 5. Architecture & Parameter Budget (`8,352` Params)

The runner in [`src/runner.py`](src/runner.py) implements the strictly task-agnostic recurrence (untouched since v1):

```text
h_0 = x @ W_embed.T
for _ in range(R):
    h = h + Attn(h)                    # 2 heads, d_head=8, attn_scale=10.0, no norm
    h = h + W2 @ ReLU(W1 @ h + b1)     # d_model=40, d_ff=32, no norm
y   = h_R @ W_out.T
```

AST tests in [`tests/test_runner_generic.py`](tests/test_runner_generic.py) enforce zero circuit/logic imports, identifiers, string literals, or `LayerNorm`/`RMSNorm` terms inside `src/runner.py`.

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
| **Total** | — | **8,352** | **33,408** | **226** | **97.29%** | **`97.29%` sparse overall (`146` looped-block weights)** |

---

## 6. Honest Limitations & Blackwell (`sm_120`) Kernel Profile

- **`B=1` latency vs `B=4,096` throughput:** At `B=1`, `grid=(1,)` occupies 1 of 70 SMs to minimize single-circuit latency via on-chip residency; batching `B ≥ 70` distinct circuits saturates all 70 SMs (`1.30M circuits/s` at `N=64, R=16, B=1,024`).
- **255-register ceiling & minor spills on `adder_8bit` / `circuit_128node`:** At `BLOCK_N=64` (`adder_8bit`: `254` regs, `2` spills) and `BLOCK_N=128` (`alu_4bit`: `255` regs, `0` spills; `circuit_128node`: `255` regs, `10` spills), the kernel stays well under the 99 KB `sm_120` SMEM limit and uses zero datacenter/Hopper-only PTX (`tcgen05`, `wgmma`, `tmem`). Weight tiles (`W_q`, `W_k`, `W_v`, `W_o`, `W1`, `W2`) are reloaded from L1 cache inside the step loop rather than hoisted into registers to stay within the 255-register ceiling.

| Circuit | `seq_len` | `BLOCK_N` | `num_warps` | SMEM (B) | SMEM Limit (B) | `n_regs` | `n_spills` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adder_4bit` | 29 | 32 | 4 | 49,152 | 101,376 | 148 | 0 |
| `adder_8bit` | 57 | 64 | 4 | 49,152 | 101,376 | 254 | **2** |
| `alu_4bit` | 70 | 128 | 8 | 57,344 | 101,376 | 255 | 0 |
| `circuit_128node` | 128 | 128 | 8 | 57,344 | 101,376 | 255 | **10** |

- **128-node circuit ceiling:** 7-bit bipolar addresses cap a single circuit at `128` gates (enough for 24-cell periodic Rule 110 at `120` nodes, 8-bit Fibonacci at `50` nodes, and 4-bit ALU at `70` nodes).
- **TF32 matmuls in Triton:** Triton uses TF32 dots for `Q/K/V`, `QK^T`, `PV`, `W_o`, and `W1`, with FP32 softmax and `tf32x3` on `W2`. Measured `CH_VAL` drift stays `< 4e-6` even at `B=4,096, R=32`.
- **Apples-to-apples identity `w_embed`/`w_out` handling:** Both `src/triton_persistent.py` (`apply_embed_out=False`) and the PyTorch / `torch.compile(..., mode="default")` / manual `CUDAGraph()` benchmark baselines (`scripts/bench_latency.py`, `scripts/bench_heterogeneous_batch.py`) skip the outside-the-loop identity `w_embed`/`w_out` matmuls so all execution tiers compare the same looped block.
- **Sequential `clk_pulse` contract:** Synchronous circuits run `clk_pulse=0` settling ticks followed by a single `clk_pulse=1` capture tick (see [`src/sim_oracle.py`](src/sim_oracle.py)).
- **Automated WebGPU coverage:** Local `pytest` checks run the pure-JS `f32` reference engine + static WGSL shader/layout checks rather than headless GPU WebGPU execution (GitHub Actions only deploys the static site).

---

## 7. One-Command Reproduction & Live Visualizer

```bash
# Create a virtual environment and install (Python >= 3.10)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"         # or: pip install -e ".[dev,gpu]" on Linux/CUDA for Triton
# CPU-only Linux (avoids large CUDA wheels): pip install torch --index-url https://download.pytorch.org/whl/cpu

# Run the test suite (CPU or GPU; JS-parity tests auto-skip if Node.js is absent)
pytest -q

# Optional: regenerate golden_trace.json (weights.bin stays byte-for-byte identical)
python -m src.write_weights

# GPU-only (requires CUDA + Triton): benchmarks, precision/noise sweep, AdamW probe, and charts
python -m scripts.bench_latency && \
python -m scripts.bench_heterogeneous_batch && \
python -m scripts.bench_precision_noise && \
python -m scripts.bench_sgd_vs_analytic && \
python -m scripts.generate_charts

# Or run the zero-backend visualizer locally (also hosted at https://carloflores.com/loopgate/)
python -m http.server 8000
# Open http://localhost:8000/web/
```

---

## Repository Map

| Path | Responsibility |
| :--- | :--- |
| [`src/runner.py`](src/runner.py) | Strictly task-agnostic looped transformer (`NumPy float64` + `PyTorch fp32/bf16/fp16`) |
| [`src/sim_oracle.py`](src/sim_oracle.py) | Ground-truth digital logic simulator, Rule 110 CA, 8-bit Fibonacci, adders, ALU, shift reg, and fuzzer |
| [`src/logic_compiler.py`](src/logic_compiler.py) | Zero-dependency boolean & sequential DSL compiler (`≤ 128` nodes) |
| [`src/circuit_encode.py`](src/circuit_encode.py) | 40-channel bipolar circuit encoder/decoder + `pack_heterogeneous_batch` |
| [`src/write_weights.py`](src/write_weights.py) | Analytic `< 20K`-weight compiler and artifact exporter |
| [`src/triton_persistent.py`](src/triton_persistent.py) | Single-launch persistent Triton kernel tuned for consumer Blackwell (`sm_120`) |
| [`scripts/bench_latency.py`](scripts/bench_latency.py) | 5-tier `B=1` CUDA latency ladder (including TF32-matched CUDA Graphs) |
| [`scripts/bench_heterogeneous_batch.py`](scripts/bench_heterogeneous_batch.py) | Heterogeneous `B = 1 → 4,096` multi-circuit batching throughput benchmark |
| [`scripts/bench_precision_noise.py`](scripts/bench_precision_noise.py) | FP64/FP32/BF16/FP16 precision sweep & additive/multiplicative noise collapse sweep |
| [`scripts/bench_sgd_vs_analytic.py`](scripts/bench_sgd_vs_analytic.py) | Off-the-shelf `AdamW` probe vs. analytic `146`-weight baseline (`artifacts/sgd_vs_analytic.json`) |
| [`scripts/generate_charts.py`](scripts/generate_charts.py) | Zero-dependency stdlib editorial SVG chart generator |
| [`scripts/export_static_site.py`](scripts/export_static_site.py) | Self-contained static bundle exporter for Cloudflare Pages / GitHub Pages |
| [`web/`](web/) | Pure-`f32` WGSL compute shader + interactive Rule 110 / Fibonacci / Custom DSL visualizer |
| [`artifacts/`](artifacts/) | Unchanged exported weights (`weights.bin`), metadata, golden traces, benchmark JSONs, charts, and demo media |
| [`tests/`](tests/) | 87 unit, AST-purity, compiler parity, Rule 110/Fibonacci, heterogeneous batching, SMEM/PTX, and JS/WGSL tests |
