# loopgate Launch Copy (X + LinkedIn)

Ready-to-paste copy referencing the generated launch assets in this repository. All metrics match [`artifacts/benchmark_results.json`](../benchmark_results.json), [`artifacts/noise_sweep.json`](../noise_sweep.json), and [`artifacts/model_meta.json`](../model_meta.json).

---

## X Thread (6 Tweets)

### Tweet 1
**Attach:** `artifacts/demo/loopgate_demo.mp4`

```text
I compiled digital logic circuits into an 8,352-parameter (33.4 KB) looped transformer with zero gradient training.

- 1 persistent Triton TF32 launch: 48.8 us (adder_4bit, R=16) on RTX 5070 Ti
- 100% exact in PyTorch native FP16/BF16 (224 cases)
- Zero-backend WebGPU demo
```

### Tweet 2
**Attach:** none (text only)

```text
The runner is strictly generic: d_model=40, 2 heads (d_head=8), d_ff=32, no LayerNorm or RMSNorm.

226 of 8,352 weights are nonzero (97.29% sparse). AST tests enforce zero circuit, gate, or norm terms inside src/runner.py. Every gate runs through one shared recurrent block.
```

### Tweet 3
**Attach:** `artifacts/charts/latency_ladder.png`

```text
At B=1, per-step kernels are launch- and memory-bound. Fusing R steps into one sm_120 Triton TF32 kernel (FP32 softmax) vs TF32 CUDA Graphs:

- adder_4bit R=64: 0.178 ms (11.03x)
- adder_4bit R=128: 0.350 ms (11.45x)
- 128-node DAG R=64: 0.555 ms (3.74x)
```

### Tweet 4
**Attach:** `artifacts/charts/noise_collapse.png`

```text
No float64 or 1e13-logit hacks. 7-bit bipolar addressing (max |logit|=70, 20.0 margin) + tau(z) snapping (+-1.5 deadband) stays 100% exact in PyTorch FP16/BF16 (224 cases, 0.00e+00 err).

Noise 100% prefix: add <=0.001-0.002 vs mult <=0.002-0.005 (likely 97.29% sparsity).
```

### Tweet 5
**Attach:** none (text only)

```text
Known constraints:

- B=1 uses grid=(1,), occupying 1/70 SMs (latency, not throughput)
- 7-bit addresses cap circuits at 128 nodes
- 255-reg cap: 2 spills (N=57), 10 (N=128)
- R=128 >1 ms for N>=70 (1.086-1.106 ms)
- CI checks JS f32 + static WGSL
```

### Tweet 6
**Attach:** none (link card renders automatically)

```text
Try the zero-backend visualizer locally:

python3 -m http.server 8000 -> localhost:8000/web/

Flip input bits, scrub propagation waves, inspect softmax routing arcs, and drag sigma until the circuit collapses.

76 tests passing. Code + charts: https://github.com/tfwe/loopgate
```

---

## LinkedIn Showcase Post

**Attachment order:**
1. Primary video: `artifacts/demo/loopgate_demo.mp4`
2. Optional carousel / follow-up image order (if posting charts separately or as a comment):
   1. `artifacts/demo/loopgate_poster.png`
   2. `artifacts/charts/latency_ladder.png`
   3. `artifacts/charts/noise_collapse.png`

**Post copy (paste directly):**

```text
I built loopgate: an 8,352-parameter (33.4 KB) looped transformer with zero gradient training that simulates combinational and clocked digital logic circuits.

The runner (src/runner.py) is generic: d_model=40, 2 heads, d_ff=32, no LayerNorm or RMSNorm. AST tests enforce zero circuit or logic terms. Only 226 of 8,352 weights are nonzero (97.29% sparse).

Two details make it fast and stable:

1. Single-launch persistence (RTX 5070 Ti, sm_120): At N<=128, every step fits in registers and shared memory. Fusing all R steps into one Triton TF32 kernel cuts launch overhead and HBM/L2 traffic. vs TF32 CUDA Graphs at B=1: 48.8 us on adder_4bit (R=16, 9.45x), 0.178 ms at R=64 (11.03x), 0.350 ms at R=128 (11.45x), and 0.555 ms on a 128-node DAG at R=64 (3.74x), with 0.0 value error.

2. No float64 or 1e13-logit hacks: 7-bit bipolar addressing (max |logit|=70, 20.0 margin) plus tau(z) snapping (+-1.5 deadband) keeps PyTorch native FP16/BF16 100% exact across 224 cases (0.00e+00 err). Under FP32 noise, the 100%-exact prefix reaches sigma=0.001-0.002 additive vs 0.002-0.005 multiplicative, likely because additive noise fills all 8,126 structural zeros.

Trade-offs: B=1 uses 1/70 SMs, 7-bit addresses cap circuits at 128 nodes, register spills hit 2 (N=57) and 10 (N=128), and CI checks the JS f32 reference engine plus static WGSL.

Demo (web/), benchmarks, charts, and 76 tests:
https://github.com/tfwe/loopgate
```
