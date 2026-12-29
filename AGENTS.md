# loopgate Agent Invariants

- **Venv / test command:** `~/activation-steering-lab/.venv/bin/pytest -q`
- **Purity rule:** `src/runner.py` MUST contain zero task/circuit/logic imports or domain control flow.
- **Weight budget:** Analytic compiled transformer must stay strictly `< 20,000` total parameters (zeros included).
- **Hardware (`sm_120`, RTX 5070 Ti):** 128 KB SRAM/SM, 99 KB max SMEM/CTA, 48 MB L2, extended `mma.sync`. NEVER use `tcgen05`, `TMEM`, `wgmma`, or cross-CTA spin-barriers.
- **WebGPU:** Default WGSL compute shader to pure `f32`; expose `f16`/noise only as opt-in collapse controls.
- **PR-only:** Never push directly to `main`; run `~/bin/agent-review --base origin/main` before merge.
