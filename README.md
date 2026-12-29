# loopgate

Sub-1ms `<20K`-weight LLM-written looped transformer running a clocked digital logic circuit simulator, with a single-launch persistent Triton kernel on consumer Blackwell (RTX 5070 Ti) and a zero-backend FP32 WebGPU visualizer.

## Core Guarantees
- **Zero runner shortcuts:** `src/runner.py` is strictly task-agnostic (`embed -> R * block -> readout`), enforced by AST tests.
- **No float64 / 1e13-logit crutch:** Bounded logits verified in FP32, BF16, and FP16, with an empirical precision and noise-collapse sweep.
- **Honest GPU benchmark ladder:** Eager PyTorch -> `torch.compile` -> CUDA Graphs -> Persistent Triton.
