"""Generate deterministic, editorial-grade SVG charts for loopgate Phase 5.

Reads exclusively from:
  - artifacts/benchmark_results.json
  - artifacts/noise_sweep.json

Outputs (UTF-8, LF, pure Python stdlib, zero external plotting dependencies):
  - artifacts/charts/latency_ladder.svg
  - artifacts/charts/noise_collapse.svg

Runnable as:
    python -m scripts.generate_charts
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CHARTS_DIR = ARTIFACTS_DIR / "charts"
BENCHMARK_JSON = ARTIFACTS_DIR / "benchmark_results.json"
NOISE_JSON = ARTIFACTS_DIR / "noise_sweep.json"
BATCH_JSON = ARTIFACTS_DIR / "batch_benchmark_results.json"
SGD_JSON = ARTIFACTS_DIR / "sgd_vs_analytic.json"

# Light editorial palette
BG = "#FAF9F6"
SURFACE = "#FFFFFF"
INK = "#1E293B"
MUTED = "#64748B"
SUBTLE = "#94A3B8"
GRID = "#E2E8F0"
RULE = "#CBD5E1"
VERMILION = "#D94E2A"
TEAL = "#0F766E"
SLATE_DARK = "#1E293B"
SLATE_MID = "#64748B"
SLATE_LIGHT = "#CBD5E1"

FONT_SANS = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
FONT_MONO = '"JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace'

CIRCUIT_LABELS: dict[str, str] = {
    "adder_4bit": "4-bit Adder",
    "adder_8bit": "8-bit Adder",
    "alu_4bit": "4-bit ALU",
    "circuit_128node": "128-node DAG",
}

CIRCUIT_SUBLABELS: dict[str, str] = {
    "adder_4bit": "N=29, d=9",
    "adder_8bit": "N=57, d=17",
    "alu_4bit": "N=70, d=11",
    "circuit_128node": "N=128, d=10",
}

TIER_SPECS: tuple[tuple[str, str, str], ...] = (
    ("pytorch_eager", "PyTorch eager (FP32)", "#CBD5E1"),
    ("torch_compile_default", "torch.compile (FP32)", "#94A3B8"),
    ("torch_compile_cudagraph", "CUDA Graphs (FP32)", SLATE_DARK),
    ("torch_compile_cudagraph_tf32", "CUDA Graphs (TF32)", TEAL),
    ("triton_persistent", "Persistent Triton (1 launch, TF32)", VERMILION),
)


def _fmt_ms(val: float) -> str:
    if val < 0.1:
        return f"{val:.3f} ms"
    if val < 1.0:
        return f"{val:.2f} ms"
    if val < 10.0:
        return f"{val:.2f} ms"
    return f"{val:.1f} ms"


def _fmt_ms_short(val: float) -> str:
    if val < 0.1:
        return f"{val:.3f}"
    if val < 10.0:
        return f"{val:.2f}"
    return f"{val:.1f}"


def _fmt_sigma(sigma: float) -> str:
    if sigma == 0.0:
        return "0"
    text = f"{sigma:.3f}".rstrip("0").rstrip(".")
    return text


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f"  <title>{escape(title)}</title>",
        "  <style>",
        f"    .sans {{ font-family: {FONT_SANS}; }}",
        f"    .mono {{ font-family: {FONT_MONO}; }}",
        "    .kicker { font-size: 10.5px; font-weight: 700; fill: #0D9488; letter-spacing: 0.08em; }",
        "    .axis-label { font-size: 10px; fill: #475569; }",
        "    .title { font-size: 20.5px; font-weight: 700; fill: #0F172A; letter-spacing: -0.02em; }",
        "    .subtitle { font-size: 12px; fill: #475569; }",
        "    .panel-title { font-size: 12.5px; font-weight: 700; fill: #1E293B; letter-spacing: 0.01em; }",
        "    .panel-sub { font-size: 10.5px; fill: #64748B; }",
        "    .tick { font-size: 10px; fill: #64748B; }",
        "    .label { font-size: 11px; fill: #1E293B; font-weight: 600; }",
        "    .label-sub { font-size: 9.5px; fill: #64748B; }",
        "    .val { font-size: 9.6px; fill: #334155; font-weight: 500; }",
        "    .val-accent { font-size: 9.8px; fill: #B5391B; font-weight: 700; }",
        "    .legend { font-size: 10.3px; fill: #334155; }",
        "    .caption { font-size: 9.8px; fill: #64748B; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{BG}"/>',
    ]


def _validate_and_write_svg(path: Path, lines: list[str]) -> None:
    content = "\n".join(lines) + "\n"
    ET.fromstring(content)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _find_row(rows: list[dict[str, Any]], circuit: str, num_steps: int) -> dict[str, Any]:
    for row in rows:
        if row["circuit"] == circuit and int(row["num_steps"]) == num_steps:
            return row
    raise KeyError(f"Missing benchmark row for circuit={circuit!r}, num_steps={num_steps}")


def build_latency_chart(bench: dict[str, Any]) -> list[str]:
    rows: list[dict[str, Any]] = bench["results"]
    hw = bench["hardware"]
    sw = bench["software"]
    params = int(bench["model_param_count"])
    sm_count = int(hw["multiprocessor_count"])
    gpu_short = str(hw["gpu_name"]).replace("NVIDIA GeForce ", "")
    cc = str(hw["compute_capability"])

    settled_rows = [r for r in rows if int(r["num_steps"]) >= int(r["combinational_depth"])]
    min_vs_tf32 = min(float(r["speedup_triton_vs_cudagraph_tf32"]) for r in settled_rows)
    max_vs_tf32 = max(float(r["speedup_triton_vs_cudagraph_tf32"]) for r in settled_rows)
    has_tf32 = all("torch_compile_cudagraph_tf32" in r["tiers"] for r in rows)
    if not has_tf32:
        raise ValueError("benchmark_results.json is missing torch_compile_cudagraph_tf32 tier")

    width, height = 1060, 565
    title = (
        f"Single-Launch Persistent Triton: {min_vs_tf32:.1f}\u00d7\u2013{max_vs_tf32:.1f}\u00d7 Faster "
        f"Than TF32 CUDA Graphs (B=1)"
    )
    subtitle = (
        f"{gpu_short} ({cc}, {sm_count} SMs)  \u00b7  {params:,} params ({params * 4 / 1024:.1f} KiB FP32)"
        f"  \u00b7  B=1 single-CTA  \u00b7  triton.testing.do_bench median latency"
    )

    out = _svg_open(width, height, title)
    # Subtle top editorial rule
    out.append(f'  <rect x="40" y="22" width="36" height="3" fill="{VERMILION}"/>')
    out.append(f'  <text x="40" y="50" class="sans title">{escape(title)}</text>')
    out.append(f'  <text x="40" y="70" class="sans subtitle">{escape(subtitle)}</text>')

    # Legend strip
    leg_y = 95
    leg_x = 40.0
    leg_widths = [148, 138, 138, 136, 224]
    for (tier_key, label, color), lw in zip(TIER_SPECS, leg_widths):
        out.append(
            f'  <rect x="{leg_x:.1f}" y="{leg_y - 8.5:.1f}" width="11" height="9" rx="1.5" fill="{color}"/>'
        )
        out.append(
            f'  <text x="{leg_x + 16:.1f}" y="{leg_y:.1f}" class="sans legend">{escape(label)}</text>'
        )
        leg_x += lw

    # Panel divider background cards
    out.append(
        f'  <rect x="40" y="114" width="590" height="392" rx="4" fill="{SURFACE}" stroke="{GRID}" stroke-width="1"/>'
    )
    out.append(
        f'  <rect x="650" y="114" width="370" height="392" rx="4" fill="{SURFACE}" stroke="{GRID}" stroke-width="1"/>'
    )

    # ------------------------------------------------------------------
    # LEFT PANEL: Horizontal grouped bars at R = 64 (log10 scale)
    # ------------------------------------------------------------------
    target_r = 64
    out.append(
        f'  <text x="58" y="138" class="sans panel-title">A. Execution-Tier Latency Ladder (R = {target_r} loops)</text>'
    )
    out.append(
        '  <text x="58" y="154" class="sans panel-sub">Log scale (ms) \u2014 lower is faster; direct labels show median latency</text>'
    )

    lp_x0 = 152.0
    lp_x1 = 548.0
    lp_y0 = 174.0
    lp_y1 = 466.0
    min_ms_l = 0.03
    max_ms_l = 35.0
    log_min_l = math.log10(min_ms_l)
    log_max_l = math.log10(max_ms_l)

    def lx(ms: float) -> float:
        clamped = max(min(ms, max_ms_l), min_ms_l)
        return lp_x0 + (math.log10(clamped) - log_min_l) / (log_max_l - log_min_l) * (lp_x1 - lp_x0)

    x_ticks_l = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    for t in x_ticks_l:
        px = lx(t)
        is_one = abs(t - 1.0) < 1e-9
        stroke = VERMILION if is_one else GRID
        dash = ' stroke-dasharray="4 3"' if is_one else ""
        sw_val = "1.2" if is_one else "0.9"
        out.append(
            f'  <line x1="{px:.1f}" y1="{lp_y0:.1f}" x2="{px:.1f}" y2="{lp_y1:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw_val}"{dash}/>'
        )
        tick_lbl = f"{t:g}"
        out.append(
            f'  <text x="{px:.1f}" y="{lp_y1 + 16:.1f}" text-anchor="middle" '
            f'class="mono tick" fill="{VERMILION if is_one else MUTED}">{tick_lbl}</text>'
        )

    out.append(
        f'  <text x="{lx(1.0):.1f}" y="{lp_y0 - 5:.1f}" text-anchor="middle" '
        f'class="sans" font-size="9" font-weight="700" fill="{VERMILION}">1 ms target</text>'
    )
    out.append(
        f'  <text x="{(lp_x0 + lp_x1) / 2:.1f}" y="{lp_y1 + 33:.1f}" text-anchor="middle" '
        'class="sans tick">Latency (ms, log\u2081\u2080 scale)</text>'
    )

    circuit_order = ("adder_4bit", "adder_8bit", "alu_4bit", "circuit_128node")
    group_h = (lp_y1 - lp_y0) / len(circuit_order)
    bar_h = 10.5
    bar_gap = 2.0
    total_bars_h = len(TIER_SPECS) * bar_h + (len(TIER_SPECS) - 1) * bar_gap

    for idx, ckey in enumerate(circuit_order):
        row = _find_row(rows, ckey, target_r)
        gy = lp_y0 + idx * group_h
        center_y = gy + group_h / 2.0
        if idx > 0:
            out.append(
                f'  <line x1="58" y1="{gy:.1f}" x2="612" y2="{gy:.1f}" stroke="{GRID}" stroke-width="0.8"/>'
            )

        out.append(
            f'  <text x="{lp_x0 - 10:.1f}" y="{center_y - 3:.1f}" text-anchor="end" '
            f'class="sans label">{escape(CIRCUIT_LABELS[ckey])}</text>'
        )
        out.append(
            f'  <text x="{lp_x0 - 10:.1f}" y="{center_y + 10:.1f}" text-anchor="end" '
            f'class="mono label-sub">{escape(CIRCUIT_SUBLABELS[ckey])}</text>'
        )

        bars_top = center_y - total_bars_h / 2.0
        for b_idx, (tier_key, _label, color) in enumerate(TIER_SPECS):
            ms = float(row["tiers"][tier_key]["do_bench_median_ms"])
            by = bars_top + b_idx * (bar_h + bar_gap)
            bw = max(lx(ms) - lp_x0, 2.0)
            out.append(
                f'  <rect x="{lp_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="1.5" fill="{color}"/>'
            )
            if tier_key == "triton_persistent":
                sp_tf32 = float(row["speedup_triton_vs_cudagraph_tf32"])
                txt = f"{_fmt_ms(ms)} ({sp_tf32:.1f}\u00d7 vs TF32)"
                out.append(
                    f'  <text x="{lp_x0 + bw + 5:.1f}" y="{by + bar_h - 1.5:.1f}" '
                    f'class="mono val-accent">{escape(txt)}</text>'
                )
            elif tier_key in ("torch_compile_cudagraph_tf32", "torch_compile_cudagraph", "pytorch_eager"):
                out.append(
                    f'  <text x="{lp_x0 + bw + 5:.1f}" y="{by + bar_h - 1.5:.1f}" '
                    f'class="mono val">{escape(_fmt_ms(ms))}</text>'
                )

    # ------------------------------------------------------------------
    # RIGHT PANEL: Loop-count scaling (R = 16, 64, 128)
    # ------------------------------------------------------------------
    out.append(
        '  <text x="668" y="138" class="sans panel-title">B. Scaling Across Loop Depth R</text>'
    )
    out.append(
        '  <text x="668" y="154" class="sans panel-sub">CUDA Graphs (TF32) vs Persistent Triton (log ms)</text>'
    )

    rp_x0 = 702.0
    rp_x1 = 948.0
    rp_y0 = 176.0
    rp_y1 = 438.0
    min_ms_r = 0.03
    max_ms_r = 10.0
    log_min_r = math.log10(min_ms_r)
    log_max_r = math.log10(max_ms_r)

    def rx(r_val: int) -> float:
        r_vals = (16, 64, 128)
        idx = r_vals.index(r_val)
        return rp_x0 + idx * (rp_x1 - rp_x0) / 2.0

    def ry(ms: float) -> float:
        clamped = max(min(ms, max_ms_r), min_ms_r)
        return rp_y1 - (math.log10(clamped) - log_min_r) / (log_max_r - log_min_r) * (rp_y1 - rp_y0)

    for yt in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0):
        py = ry(yt)
        is_one = abs(yt - 1.0) < 1e-9
        stroke = VERMILION if is_one else GRID
        dash = ' stroke-dasharray="4 3"' if is_one else ""
        out.append(
            f'  <line x1="{rp_x0:.1f}" y1="{py:.1f}" x2="{rp_x1:.1f}" y2="{py:.1f}" '
            f'stroke="{stroke}" stroke-width="{"1.2" if is_one else "0.9"}"{dash}/>'
        )
        out.append(
            f'  <text x="{rp_x0 - 8:.1f}" y="{py + 3.5:.1f}" text-anchor="end" '
            f'class="mono tick" fill="{VERMILION if is_one else MUTED}">{yt:g}</text>'
        )

    r_steps = (16, 64, 128)
    for r_val in r_steps:
        px = rx(r_val)
        out.append(
            f'  <line x1="{px:.1f}" y1="{rp_y0:.1f}" x2="{px:.1f}" y2="{rp_y1:.1f}" stroke="{GRID}" stroke-width="0.7"/>'
        )
        out.append(
            f'  <text x="{px:.1f}" y="{rp_y1 + 16:.1f}" text-anchor="middle" class="mono tick">R={r_val}</text>'
        )

    out.append(
        f'  <text x="{(rp_x0 + rp_x1) / 2:.1f}" y="{rp_y1 + 33:.1f}" text-anchor="middle" '
        'class="sans tick">Shared-block loop iterations (R)</text>'
    )

    series = (
        ("circuit_128node", "torch_compile_cudagraph_tf32", TEAL, "4 3", "128n Graph", -10.0),
        ("adder_4bit", "torch_compile_cudagraph_tf32", TEAL, "", "4b Graph", 16.0),
        ("circuit_128node", "triton_persistent", VERMILION, "4 3", "128n Triton", -2.0),
        ("adder_4bit", "triton_persistent", VERMILION, "", "4b Triton", 2.0),
    )

    for ckey, tkey, color, dash_pat, end_lbl, y_nudge in series:
        pts: list[tuple[float, float, float]] = []
        for r_val in r_steps:
            row = _find_row(rows, ckey, r_val)
            ms = float(row["tiers"][tkey]["do_bench_median_ms"])
            pts.append((rx(r_val), ry(ms), ms))
        d_str = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py, _ms) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash_pat}"' if dash_pat else ""
        out.append(
            f'  <path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.1"{dash_attr}/>'
        )
        for px, py, _ms in pts:
            out.append(
                f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{SURFACE}" stroke="{color}" stroke-width="2"/>'
            )
        end_x, end_y, end_ms = pts[-1]
        out.append(
            f'  <text x="{end_x + 7:.1f}" y="{end_y + 3 + y_nudge:.1f}" class="sans" '
            f'font-size="9.2" font-weight="600" fill="{color}">{escape(end_lbl)}</text>'
        )
        out.append(
            f'  <text x="{end_x + 7:.1f}" y="{end_y + 13 + y_nudge:.1f}" class="mono" '
            f'font-size="8.6" fill="{MUTED}">{escape(_fmt_ms_short(end_ms))} ms</text>'
        )

    # Mini key inside Panel B
    out.append(
        f'  <line x1="668" y1="487" x2="688" y2="487" stroke="{SLATE_MID}" stroke-width="2"/>'
    )
    out.append('  <text x="693" y="490" class="sans caption">Solid: 4-bit adder (N=29)</text>')
    out.append(
        f'  <line x1="836" y1="487" x2="856" y2="487" stroke="{SLATE_MID}" stroke-width="2" stroke-dasharray="4 3"/>'
    )
    out.append('  <text x="861" y="490" class="sans caption">Dashed: 128-node DAG</text>')

    # Footer
    spills = bench["triton_kernel_resources"]
    spill_note = (
        f"Spills: N=29 ({spills['adder_4bit']['n_spills']}), N=57 ({spills['adder_8bit']['n_spills']}), "
        f"N=70 ({spills['alu_4bit']['n_spills']}), N=128 ({spills['circuit_128node']['n_spills']})"
    )
    out.append(
        f'  <text x="40" y="531" class="sans caption">'
        f'Source: artifacts/benchmark_results.json  \u00b7  PyTorch {escape(str(sw["pytorch_version"]))}  \u00b7  '
        f'Triton {escape(str(sw["triton_version"]))}  \u00b7  {escape(spill_note)}.'
        '</text>'
    )
    out.append(
        f'  <text x="40" y="547" class="sans caption">'
        f'Honest note: B=1 persistent Triton launches grid=(1,) (1/{sm_count} SMs) for minimum single-circuit latency; '
        'all tiers use pre-resident CUDA tensors (excluding compile/H2D).'
        '</text>'
    )
    out.append("</svg>")
    return out


def _fmt_pct(pct: float) -> str:
    if abs(pct - round(pct)) < 1e-6:
        return f"{pct:.0f}%"
    return f"{pct:.1f}%"


def _fmt_sigma_range(lo: float, hi: float) -> str:
    if abs(hi - lo) < 1e-12:
        return _fmt_sigma(lo)
    return f"{_fmt_sigma(lo)}\u2013{_fmt_sigma(hi)}"


def build_noise_chart(noise: dict[str, Any]) -> list[str]:
    suites_meta = noise["suites"]
    precision = noise["precision_sweep"]
    sweep = noise["noise_sweep"]
    summary = noise["collapse_summary"]
    total_cases = sum(int(s["total_cases"]) for s in suites_meta.values())

    def _config_exact_pct(config_name: str) -> float:
        weighted_sum = 0.0
        case_sum = 0
        for suite_rows in precision.values():
            for row in suite_rows:
                if row["config"] == config_name:
                    cases = int(row["total_cases"])
                    weighted_sum += float(row["output_exact_acc"]) * 100.0 * cases
                    case_sum += cases
                    break
        if case_sum == 0:
            raise KeyError(f"Missing precision_sweep config: {config_name!r}")
        return weighted_sum / case_sum

    # Verify precision headline strictly from JSON
    fp64_pct = _config_exact_pct("fp64")
    fp32_pct = _config_exact_pct("fp32")
    bf16_pct = _config_exact_pct("bf16_native_attn")
    fp16_pct = _config_exact_pct("fp16_native_attn")
    low_prec_pct = min(fp16_pct, bf16_pct)
    worst_val_err = max(
        float(row["worst_max_val_err"])
        for s_rows in precision.values()
        for row in s_rows
        if row["worst_max_val_err"] is not None
    )

    mult_vals = [
        float(v["max_sigma_100pct_output_exact"] or 0.0)
        for v in summary["multiplicative"].values()
    ]
    add_vals = [
        float(v["max_sigma_100pct_output_exact"] or 0.0)
        for v in summary["additive"].values()
    ]
    mult_min, mult_max = min(mult_vals), max(mult_vals)
    add_min, add_max = min(add_vals), max(add_vals)

    width, height = 1060, 560
    title = (
        f"Bipolar Addressing Holds {_fmt_pct(low_prec_pct)} Exact in FP16/BF16 "
        f"(\u03c3 \u2264 {_fmt_sigma(add_min)} Add / {_fmt_sigma(mult_max)} Mult)"
    )
    subtitle = (
        f"FP32 weight-noise sweep ({len(noise['noise_seeds'])} seeds/\u03c3, {total_cases} evaluations)  \u00b7  "
        f"100%-exact prefix range: additive \u03c3 \u2264 {_fmt_sigma_range(add_min, add_max)}, "
        f"multiplicative \u03c3 \u2264 {_fmt_sigma_range(mult_min, mult_max)}"
    )

    out = _svg_open(width, height, title)
    out.append(f'  <rect x="40" y="22" width="36" height="3" fill="{TEAL}"/>')
    out.append(f'  <text x="40" y="50" class="sans title">{escape(title)}</text>')
    out.append(f'  <text x="40" y="70" class="sans subtitle">{escape(subtitle)}</text>')

    # Inline precision-sweep badge strip (derived dynamically from JSON)
    prec_text = (
        f"PRECISION SWEEP (\u03c3 = 0, {total_cases} cases):  "
        f"FP64 {_fmt_pct(fp64_pct)}  \u00b7  FP32 {_fmt_pct(fp32_pct)}  \u00b7  "
        f"BF16 (native attn) {_fmt_pct(bf16_pct)}  \u00b7  "
        f"FP16 (native attn) {_fmt_pct(fp16_pct)}  \u00b7  "
        f"worst |val err| = {worst_val_err:.3f}"
    )
    out.append(
        f'  <rect x="40" y="83" width="980" height="24" rx="3" fill="#F0FDF4" stroke="#BBF7D0" stroke-width="0.9"/>'
    )
    out.append(
        f'  <text x="530" y="99" text-anchor="middle" class="mono" font-size="10.2" '
        f'font-weight="600" fill="{TEAL}">{escape(prec_text)}</text>'
    )

    # Suite legend
    suite_specs: tuple[tuple[str, str, str, str], ...] = (
        ("fuzzed_dags", "Fuzzed DAGs", "24 circuits, d \u2264 7 (96 cases)", TEAL),
        ("alu_4bit", "4-bit ALU", "70 nodes, d = 11 (64 cases)", SLATE_DARK),
        ("adder_8bit", "8-bit Adder", "57 nodes, d = 17 (64 cases)", VERMILION),
    )

    leg_y = 128.0
    leg_x = 40.0
    leg_widths = [290, 250, 260]
    for (_key, name, meta, color), lw in zip(suite_specs, leg_widths):
        out.append(
            f'  <line x1="{leg_x:.1f}" y1="{leg_y - 3.5:.1f}" x2="{leg_x + 18:.1f}" y2="{leg_y - 3.5:.1f}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
        out.append(
            f'  <circle cx="{leg_x + 9:.1f}" cy="{leg_y - 3.5:.1f}" r="3.2" fill="{SURFACE}" '
            f'stroke="{color}" stroke-width="1.8"/>'
        )
        out.append(
            f'  <text x="{leg_x + 25:.1f}" y="{leg_y:.1f}" class="sans legend">'
            f'<tspan font-weight="700">{escape(name)}</tspan>'
            f'<tspan fill="{MUTED}">  {escape(meta)}</tspan></text>'
        )
        leg_x += lw

    # Panel boxes
    panels = (
        ("additive", 40.0, "A. Additive Noise: W + N(0, \u03c3\u00b2)", "Perturbs structural zeros (~97% of weights)"),
        ("multiplicative", 542.0, "B. Multiplicative Noise: W \u00b7 (1 + N(0, \u03c3\u00b2))", "Preserves exact zero sparsity"),
    )

    # Piecewise monotonic x spacing so sigma=0..0.1 reads cleanly with zero crowding
    sigmas: list[float] = [float(s) for s in noise["sigmas"]]
    x_positions_norm: dict[float, float] = {
        0.0: 0.00,
        0.001: 0.14,
        0.002: 0.27,
        0.005: 0.43,
        0.01: 0.56,
        0.015: 0.65,
        0.02: 0.72,
        0.03: 0.80,
        0.05: 0.88,
        0.075: 0.94,
        0.1: 1.00,
    }
    labeled_ticks = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)

    panel_w = 478.0
    panel_y = 144.0
    panel_h = 360.0
    plot_pad_l = 52.0
    plot_pad_r = 24.0
    plot_y0 = 200.0
    plot_y1 = 446.0

    for mode, px_card, p_title, p_sub in panels:
        out.append(
            f'  <rect x="{px_card:.1f}" y="{panel_y:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            f'rx="4" fill="{SURFACE}" stroke="{GRID}" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{px_card + 18:.1f}" y="{panel_y + 24:.1f}" class="sans panel-title">{escape(p_title)}</text>'
        )
        out.append(
            f'  <text x="{px_card + 18:.1f}" y="{panel_y + 40:.1f}" class="sans panel-sub">{escape(p_sub)}</text>'
        )

        x0 = px_card + plot_pad_l
        x1 = px_card + panel_w - plot_pad_r

        def sx(sigma: float) -> float:
            frac = x_positions_norm[sigma]
            return x0 + frac * (x1 - x0)

        def sy(acc: float) -> float:
            clamped = max(0.0, min(1.0, acc))
            return plot_y1 - clamped * (plot_y1 - plot_y0)

        # Subtle 100%-exact band
        out.append(
            f'  <rect x="{x0:.1f}" y="{plot_y0 - 4:.1f}" width="{x1 - x0:.1f}" height="8" fill="#F0FDF4"/>'
        )

        # Horizontal grid & y-axis labels
        for yt in (0.0, 0.25, 0.5, 0.75, 1.0):
            py = sy(yt)
            is_half = abs(yt - 0.5) < 1e-9
            stroke = "#94A3B8" if is_half else GRID
            dash = ' stroke-dasharray="4 3"' if is_half else ""
            out.append(
                f'  <line x1="{x0:.1f}" y1="{py:.1f}" x2="{x1:.1f}" y2="{py:.1f}" '
                f'stroke="{stroke}" stroke-width="{"1.1" if is_half else "0.9"}"{dash}/>'
            )
            out.append(
                f'  <text x="{x0 - 8:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="mono tick">{int(yt * 100)}%</text>'
            )

        out.append(
            f'  <text x="{x1 - 2:.1f}" y="{sy(0.5) - 5:.1f}" text-anchor="end" '
            'class="sans" font-size="8.7" fill="#64748B">50% exact</text>'
        )

        # Vertical ticks
        for s_tick in labeled_ticks:
            px = sx(s_tick)
            out.append(
                f'  <line x1="{px:.1f}" y1="{plot_y0:.1f}" x2="{px:.1f}" y2="{plot_y1:.1f}" stroke="{GRID}" stroke-width="0.6"/>'
            )
            out.append(
                f'  <text x="{px:.1f}" y="{plot_y1 + 16:.1f}" text-anchor="middle" class="mono tick">{escape(_fmt_sigma(s_tick))}</text>'
            )
        out.append(
            f'  <text x="{(x0 + x1) / 2:.1f}" y="{plot_y1 + 34:.1f}" text-anchor="middle" '
            'class="sans tick">Gaussian noise scale (\u03c3)</text>'
        )

        # Shaded +/- 1 std bands (drawn behind curves)
        for skey, _sname, _smeta, color in suite_specs:
            entries = sorted(sweep[mode][skey], key=lambda r: float(r["sigma"]))
            upper = [
                f"{sx(float(e['sigma'])):.1f},{sy(float(e['output_exact_acc']) + float(e['output_exact_std'])):.1f}"
                for e in entries
            ]
            lower = [
                f"{sx(float(e['sigma'])):.1f},{sy(float(e['output_exact_acc']) - float(e['output_exact_std'])):.1f}"
                for e in reversed(entries)
            ]
            out.append(
                f'  <polygon points="{" ".join(upper + lower)}" fill="{color}" fill-opacity="0.10" stroke="none"/>'
            )

        # Curves and points
        for skey, _sname, _smeta, color in suite_specs:
            entries = sorted(sweep[mode][skey], key=lambda r: float(r["sigma"]))
            d_str = " ".join(
                f"{'M' if i == 0 else 'L'} {sx(float(e['sigma'])):.1f} {sy(float(e['output_exact_acc'])):.1f}"
                for i, e in enumerate(entries)
            )
            out.append(
                f'  <path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>'
            )
            for e in entries:
                s_val = float(e["sigma"])
                if s_val in (0.0, 0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1):
                    out.append(
                        f'  <circle cx="{sx(s_val):.1f}" cy="{sy(float(e["output_exact_acc"])):.1f}" '
                        f'r="2.8" fill="{SURFACE}" stroke="{color}" stroke-width="1.7"/>'
                    )

        # Direct callout badge summarizing contiguous 100%-exact thresholds from collapse_summary
        c_sum = summary[mode]
        bits = [
            f"8-bit Adder \u2264 {_fmt_sigma(float(c_sum['adder_8bit']['max_sigma_100pct_output_exact'] or 0.0))}",
            f"ALU \u2264 {_fmt_sigma(float(c_sum['alu_4bit']['max_sigma_100pct_output_exact'] or 0.0))}",
            f"Fuzzed \u2264 {_fmt_sigma(float(c_sum['fuzzed_dags']['max_sigma_100pct_output_exact'] or 0.0))}",
        ]
        summary_line = "100%-exact prefix:  " + "  \u00b7  ".join(bits)
        out.append(
            f'  <text x="{px_card + panel_w / 2:.1f}" y="{panel_y + panel_h - 14:.1f}" text-anchor="middle" '
            f'class="mono" font-size="9.2" fill="{INK}">{escape(summary_line)}</text>'
        )

    # Footer
    out.append(
        '  <text x="40" y="529" class="sans caption">'
        'Source: artifacts/noise_sweep.json  \u00b7  Solid lines show mean exact-output accuracy across 5 seeds/\u03c3; '
        'shaded bands show \u00b11 std. dev.'
        '</text>'
    )
    out.append(
        '  <text x="40" y="545" class="sans caption">'
        'Note: Additive noise turns structural zero weights nonzero, likely coupling unrelated channels across R steps; '
        'multiplicative noise preserves zero sparsity and survives 2\u20135\u00d7 higher \u03c3.'
        '</text>'
    )
    out.append("</svg>")
    return out


def _fmt_cps(val: float) -> str:
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M/s"
    if val >= 1_000:
        return f"{val / 1_000:.1f}K/s"
    return f"{val:.0f}/s"


def build_batch_throughput_chart(batch_bench: dict[str, Any]) -> list[str]:
    rows: list[dict[str, Any]] = batch_bench["results"]
    hw = batch_bench["hardware"]
    sm_count = int(hw["multiprocessor_count"])
    gpu_short = str(hw["gpu_name"]).replace("NVIDIA GeForce ", "")
    cc = str(hw["compute_capability"])

    rows_64_r16 = sorted(
        (r for r in rows if int(r["pad_to"]) == 64 and int(r["num_steps"]) == 16),
        key=lambda r: int(r["batch_size"]),
    )
    rows_128_r16 = sorted(
        (r for r in rows if int(r["pad_to"]) == 128 and int(r["num_steps"]) == 16),
        key=lambda r: int(r["batch_size"]),
    )
    if not rows_64_r16 or not rows_128_r16:
        raise ValueError("batch_benchmark_results.json missing N=64 or N=128 (R=16) sweeps")

    peak_row = max(rows_64_r16, key=lambda r: float(r["circuits_per_sec"]))
    peak_cps = float(peak_row["circuits_per_sec"])
    peak_b = int(peak_row["batch_size"])
    peak_us = float(peak_row["per_circuit_us"])
    peak_sp = float(peak_row["speedup_triton_vs_cudagraph_tf32"])

    width, height = 1060, 565
    title = (
        f"Up to {peak_cps / 1_000_000:.2f}M Distinct Circuits/s in 1 Launch "
        f"({peak_us:.2f} \u00b5s/circ at B={peak_b:,})"
    )
    subtitle = (
        f"{gpu_short} ({cc}, {sm_count} SMs)  \u00b7  Same frozen 8,352-param weights  \u00b7  "
        f"TF32-matched baselines  \u00b7  100% exact across all B circuits"
    )

    out = _svg_open(width, height, title)
    out.append(f'  <rect x="40" y="22" width="36" height="3" fill="{VERMILION}"/>')
    out.append(f'  <text x="40" y="50" class="sans title">{escape(title)}</text>')
    out.append(f'  <text x="40" y="70" class="sans subtitle">{escape(subtitle)}</text>')

    # Legend
    leg_y = 95
    leg_specs = (
        ("Persistent Triton (1 launch, grid=B)", VERMILION, 236),
        ("CUDA Graphs batched (TF32)", TEAL, 198),
        ("PyTorch eager batched (TF32)", SLATE_MID, 198),
    )
    lx_cur = 40.0
    for lbl, color, lw in leg_specs:
        out.append(f'  <line x1="{lx_cur:.1f}" y1="{leg_y - 3.5:.1f}" x2="{lx_cur + 16:.1f}" y2="{leg_y - 3.5:.1f}" stroke="{color}" stroke-width="2.6"/>')
        out.append(f'  <circle cx="{lx_cur + 8:.1f}" cy="{leg_y - 3.5:.1f}" r="2.8" fill="{SURFACE}" stroke="{color}" stroke-width="1.8"/>')
        out.append(f'  <text x="{lx_cur + 22:.1f}" y="{leg_y:.1f}" class="sans legend">{escape(lbl)}</text>')
        lx_cur += lw

    # Panel cards
    out.append(f'  <rect x="40" y="114" width="560" height="392" rx="4" fill="{SURFACE}" stroke="{GRID}" stroke-width="1"/>')
    out.append(f'  <rect x="620" y="114" width="400" height="392" rx="4" fill="{SURFACE}" stroke="{GRID}" stroke-width="1"/>')

    # Panel A: Log-log throughput vs B (N=64, R=16)
    out.append('  <text x="58" y="138" class="sans panel-title">A. Heterogeneous Throughput (N=64, R=16)</text>')
    out.append('  <text x="58" y="154" class="sans panel-sub">Log-log 16-tick passes/s vs batch size B (chunked 4\u00d71024 at B=4,096)</text>')

    ax0, ax1 = 112.0, 572.0
    ay0, ay1 = 178.0, 456.0
    b_ticks = [int(r["batch_size"]) for r in rows_64_r16]
    min_lb, max_lb = math.log10(0.8), math.log10(5200.0)

    def map_bx(bsz: float) -> float:
        return ax0 + (math.log10(bsz) - min_lb) / (max_lb - min_lb) * (ax1 - ax0)

    all_cps: list[float] = []
    for r in rows_64_r16:
        b = int(r["batch_size"])
        all_cps.append(float(r["circuits_per_sec"]))
        g_key = "torch_compile_cudagraph_tf32_chunk1024" if "torch_compile_cudagraph_tf32_chunk1024" in r["tiers"] else "torch_compile_cudagraph_tf32"
        all_cps.append(b / (float(r["tiers"][g_key]["batch_latency_ms"]) / 1000.0))
        all_cps.append(b / (float(r["tiers"]["pytorch_eager_tf32"]["batch_latency_ms"]) / 1000.0))
    min_p = max(100.0, 10 ** math.floor(math.log10(min(all_cps))))
    max_p = 10 ** math.ceil(math.log10(max(all_cps) * 1.4))
    min_lp, max_lp = math.log10(min_p), math.log10(max_p)

    def map_py(cps: float) -> float:
        clamped = max(min(cps, max_p), min_p)
        return ay1 - (math.log10(clamped) - min_lp) / (max_lp - min_lp) * (ay1 - ay0)

    exp_lo = int(round(min_lp))
    exp_hi = int(round(max_lp))
    for exp_v in range(exp_lo, exp_hi + 1):
        val = 10.0 ** exp_v
        py = map_py(val)
        out.append(f'  <line x1="{ax0:.1f}" y1="{py:.1f}" x2="{ax1:.1f}" y2="{py:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        lbl = f"10^{exp_v}" if exp_v < 3 else _fmt_cps(val).replace("/s", "")
        out.append(f'  <text x="{ax0 - 8:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="mono tick">{escape(lbl)}</text>')

    for b in b_ticks:
        px = map_bx(b)
        is_sm = b == sm_count
        stroke = SLATE_DARK if is_sm else GRID
        dash = ' stroke-dasharray="4 3"' if is_sm else ""
        out.append(f'  <line x1="{px:.1f}" y1="{ay0:.1f}" x2="{px:.1f}" y2="{ay1:.1f}" stroke="{stroke}" stroke-width="{"1.2" if is_sm else "0.8"}"{dash}/>')
        out.append(f'  <text x="{px:.1f}" y="{ay1 + 16:.1f}" text-anchor="middle" class="mono tick">{b:,}</text>')

    sm_px = map_bx(sm_count)
    out.append(f'  <text x="{sm_px:.1f}" y="{ay0 - 6:.1f}" text-anchor="middle" class="sans" font-size="9" font-weight="700" fill="{SLATE_DARK}">All {sm_count} SMs</text>')
    out.append(f'  <text x="{(ax0 + ax1) / 2:.1f}" y="{ay1 + 35:.1f}" text-anchor="middle" class="sans tick">Batch size B (distinct circuits per launch)</text>')
    out.append(f'  <text x="56" y="{(ay0 + ay1) / 2:.1f}" transform="rotate(-90 56 {(ay0 + ay1) / 2:.1f})" text-anchor="middle" class="sans tick">Circuits / sec (log scale)</text>')

    series_defs = (
        ("pytorch_eager_tf32", SLATE_MID),
        ("torch_compile_cudagraph_tf32", TEAL),
        ("triton_persistent", VERMILION),
    )
    for tier_key, color in series_defs:
        pts: list[tuple[float, float, float]] = []
        for r in rows_64_r16:
            b = int(r["batch_size"])
            eff_key = "torch_compile_cudagraph_tf32_chunk1024" if (tier_key == "torch_compile_cudagraph_tf32" and "torch_compile_cudagraph_tf32_chunk1024" in r["tiers"]) else tier_key
            ms = float(r["tiers"][eff_key]["batch_latency_ms"])
            cps = b / (ms / 1000.0)
            pts.append((map_bx(b), map_py(cps), cps))
        d_str = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py, _) in enumerate(pts))
        out.append(f'  <path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round"/>')
        for px, py, _ in pts:
            out.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{SURFACE}" stroke="{color}" stroke-width="1.9"/>')
        if tier_key == "triton_persistent":
            last_row = rows_64_r16[-1]
            last_sp = float(last_row.get("speedup_triton_vs_cudagraph_tf32_chunk1024", last_row["speedup_triton_vs_cudagraph_tf32"]))
            last_x, last_y, last_cps = pts[-1]
            out.append(
                f'  <text x="{last_x - 4:.1f}" y="{last_y + 16:.1f}" text-anchor="end" class="mono val-accent">'
                f'B=4,096: {escape(_fmt_cps(last_cps))} ({last_sp:.2f}\u00d7)</text>'
            )
            peak_idx = max(range(len(pts)), key=lambda i: pts[i][2])
            if peak_idx != len(pts) - 1:
                pk_x, pk_y, pk_cps = pts[peak_idx]
                pk_b = int(rows_64_r16[peak_idx]["batch_size"])
                out.append(
                    f'  <text x="{pk_x:.1f}" y="{pk_y - 10:.1f}" text-anchor="middle" class="mono val-accent">'
                    f'peak {escape(_fmt_cps(pk_cps))} @ B={pk_b:,}</text>'
                )
            first_x, first_y, first_cps = pts[0]
            out.append(
                f'  <text x="{first_x + 8:.1f}" y="{first_y + 4:.1f}" text-anchor="start" class="mono val-accent">'
                f'{escape(_fmt_cps(first_cps))}</text>'
            )

    # Panel B: Effective latency per circuit (us/circuit) for N=64 and N=128 at selected B
    out.append('  <text x="638" y="138" class="sans panel-title">B. Amortized Latency (\u00b5s / circuit)</text>')
    out.append('  <text x="638" y="154" class="sans panel-sub">Persistent Triton vs TF32 CUDA Graphs (chunked 4\u00d71024 at B=4,096)</text>')

    target_bs = (1, 70, 1024, 4096)
    map_64 = {int(r["batch_size"]): r for r in rows_64_r16}
    map_128 = {int(r["batch_size"]): r for r in rows_128_r16}

    bx0, bx1 = 688.0, 916.0
    by0, by1 = 178.0, 456.0
    all_us = []
    for b in target_bs:
        for src in (map_64[b], map_128[b]):
            all_us.append(float(src["per_circuit_us"]))
            all_us.append(float(src["tiers"]["torch_compile_cudagraph_tf32"]["batch_latency_ms"]) * 1000.0 / b)
    min_us = 0.2
    max_us = max(all_us) * 2.2
    log_min_u, log_max_u = math.log10(min_us), math.log10(max_us)

    def map_ux(us: float) -> float:
        clamped = max(min(us, max_us), min_us)
        return bx0 + (math.log10(clamped) - log_min_u) / (log_max_u - log_min_u) * (bx1 - bx0)

    for ut in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0):
        if ut > max_us:
            continue
        px = map_ux(ut)
        out.append(f'  <line x1="{px:.1f}" y1="{by0:.1f}" x2="{px:.1f}" y2="{by1:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        out.append(f'  <text x="{px:.1f}" y="{by1 + 16:.1f}" text-anchor="middle" class="mono tick">{ut:g}</text>')

    out.append(f'  <text x="{(bx0 + bx1) / 2:.1f}" y="{by1 + 35:.1f}" text-anchor="middle" class="sans tick">\u00b5s / circuit (log scale \u2014 lower is better)</text>')

    grp_h = (by1 - by0) / len(target_bs)
    bh = 10.0
    bgap = 3.0
    for idx, b in enumerate(target_bs):
        gy = by0 + idx * grp_h
        cy = gy + grp_h / 2.0
        if idx > 0:
            out.append(f'  <line x1="638" y1="{gy:.1f}" x2="1002" y2="{gy:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
        out.append(f'  <text x="680" y="{cy + 4:.1f}" text-anchor="end" class="mono label">B={b:,}</text>')

        k_tier = "torch_compile_cudagraph_tf32_chunk1024" if "torch_compile_cudagraph_tf32_chunk1024" in map_64[b]["tiers"] else "torch_compile_cudagraph_tf32"
        k_sp = "speedup_triton_vs_cudagraph_tf32_chunk1024" if "speedup_triton_vs_cudagraph_tf32_chunk1024" in map_64[b] else "speedup_triton_vs_cudagraph_tf32"
        bars = (
            ("N=64", float(map_64[b]["per_circuit_us"]), VERMILION, float(map_64[b][k_sp])),
            ("N=128", float(map_128[b]["per_circuit_us"]), "#EA580C", float(map_128[b][k_sp])),
            ("Grp64", float(map_64[b]["tiers"][k_tier]["batch_latency_ms"]) * 1000.0 / b, TEAL, None),
            ("Grp128", float(map_128[b]["tiers"][k_tier]["batch_latency_ms"]) * 1000.0 / b, "#0369A1", None),
        )
        start_y = cy - (len(bars) * bh + (len(bars) - 1) * bgap) / 2.0
        for bi, (blbl, us_val, color, sp_val) in enumerate(bars):
            y_bar = start_y + bi * (bh + bgap)
            x_end = map_ux(us_val)
            out.append(f'  <rect x="{bx0:.1f}" y="{y_bar:.1f}" width="{max(x_end - bx0, 2.0):.1f}" height="{bh:.1f}" rx="1.5" fill="{color}"/>')
            txt = f"{blbl} {us_val:.2f}\u00b5s" if sp_val is None else f"{blbl} {us_val:.2f}\u00b5s ({sp_val:.1f}\u00d7)"
            cls = "mono val" if sp_val is None else "mono val-accent"
            if x_end > 878:
                out.append(
                    f'  <text x="{x_end - 5.0:.1f}" y="{y_bar + bh - 1.5:.1f}" text-anchor="end" '
                    f'class="mono" font-size="9.0" font-weight="600" fill="#FFFFFF">{escape(txt)}</text>'
                )
            else:
                out.append(
                    f'  <text x="{x_end + 4.5:.1f}" y="{y_bar + bh - 1.5:.1f}" text-anchor="start" '
                    f'class="{cls}">{escape(txt)}</text>'
                )

    out.append(
        '  <text x="40" y="529" class="sans caption">'
        'Source: artifacts/batch_benchmark_results.json  \u00b7  Every batch slot contains a distinct circuit topology '
        'padded with unique-address CONST0 tokens.'
        '</text>'
    )
    out.append(
        '  <text x="40" y="545" class="sans caption">'
        'Note: Verified 1 CUDA kernel launch for Triton across all B (including B=4,096) and 100% discrete bit-exactness vs strict FP32 run_torch.'
        '</text>'
    )
    out.append("</svg>")
    return out




def build_sgd_vs_analytic_chart(sgd: dict[str, Any]) -> list[str]:
    """Build a 2-panel editorial chart comparing Analytic 146w vs AdamW noisy recovery."""
    W, H = 960, 560
    out = _svg_open(W, H, "Analytically Compiled 146w vs. AdamW Noisy Recovery")

    # Header
    out.append(
        '  <text x="40" y="34" class="sans kicker">ANALYTIC 146W ISA VS. OFF-THE-SHELF ADAMW RECOVERY (SAME 8,352-PARAM ARCHITECTURE)</text>'
    )
    out.append(
        '  <text x="40" y="64" class="sans title">AdamW denoises depth ≤11 from σ=0.015, then collapses at depth 17</text>'
    )
    out.append(
        '  <text x="40" y="86" class="sans subtitle">'
        '2,000 AdamW steps from perturbed analytic init (randomized 7-bit IDs in [0, 128), depth ≤ 7, R=8) vs. frozen 146 weights'
        '</text>'
    )
    out.append('  <line x1="40" y1="100" x2="920" y2="100" stroke="#CBD5E1" stroke-width="1"/>')

    # Left panel: Training trajectory (step 0..2000)
    lx, ly, lw, lh = 56, 134, 444, 344
    out.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" fill="{SURFACE}" stroke="{GRID}" stroke-width="1"/>')
    out.append(f'  <text x="{lx + 16}" y="{ly + 24}" class="sans panel-title">A. Noisy-Init Recovery over 2,000 AdamW Steps</text>')
    out.append(f'  <text x="{lx + 16}" y="{ly + 41}" class="sans" font-size="10.5" fill="{MUTED}">Output exact-match (%) on ID DAGs, OOD depth-11 ALU, &amp; depth-17 Adder</text>')

    px0, px1 = lx + 52, lx + lw - 24
    py0, py1 = ly + 64, ly + lh - 42

    def x_step(st: float) -> float:
        return px0 + (st / 2000.0) * (px1 - px0)

    def y_pct(pct: float) -> float:
        return py1 - (pct / 100.0) * (py1 - py0)

    for pct in (0, 25, 50, 75, 100):
        yy = y_pct(pct)
        stroke = RULE if pct == 0 else GRID
        out.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        out.append(f'  <text x="{px0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="mono axis-label">{pct}%</text>')

    for st in (0, 500, 1000, 1500, 2000):
        xx = x_step(st)
        out.append(f'  <line x1="{xx:.1f}" y1="{py1}" x2="{xx:.1f}" y2="{py1 + 4}" stroke="{RULE}" stroke-width="1"/>')
        out.append(f'  <text x="{xx:.1f}" y="{py1 + 17}" text-anchor="middle" class="mono axis-label">{st}</text>')
    out.append(f'  <text x="{(px0 + px1) / 2:.1f}" y="{py1 + 33}" text-anchor="middle" class="sans axis-label">AdamW training step (batch 128, depth-8 loop)</text>')

    # Analytic 146w ceiling
    y100 = y_pct(100.0)
    out.append(f'  <line x1="{px0}" y1="{y100:.1f}" x2="{px1}" y2="{y100:.1f}" stroke="{TEAL}" stroke-width="1.6" stroke-dasharray="5,4"/>')
    out.append(f'  <text x="{px1 - 4}" y="{y100 - 6:.1f}" text-anchor="end" class="sans" font-size="10" font-weight="600" fill="{TEAL}">Analytic 146w: 100.0% on all 3 suites (0 steps)</text>')

    def poly(traj: list[dict[str, Any]], suite: str, color: str, dash: str = "", sw: float = 2.2) -> None:
        pts = " ".join(f"{x_step(pt['step']):.1f},{y_pct(pt['eval'][suite]['output_exact_pct']):.1f}" for pt in traj)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'  <polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        for pt in traj:
            cx, cy = x_step(pt["step"]), y_pct(pt["eval"][suite]["output_exact_pct"])
            out.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.0" fill="{SURFACE}" stroke="{color}" stroke-width="1.8"/>')

    noisy_traj = sgd["sgd_noisy_recovery"]["trajectory"]
    poly(noisy_traj, "fuzzed_dags", TEAL, "", 2.4)
    poly(noisy_traj, "alu_4bit", VERMILION, "4,3", 2.1)
    poly(noisy_traj, "adder_8bit", SLATE_MID, "2,2", 2.0)

    # Clear, non-overlapping right-aligned labels placed in open space
    last_dag = noisy_traj[-1]["eval"]["fuzzed_dags"]["output_exact_pct"]
    last_alu = noisy_traj[-1]["eval"]["alu_4bit"]["output_exact_pct"]
    last_add = noisy_traj[-1]["eval"]["adder_8bit"]["output_exact_pct"]
    out.append(f'  <text x="{px1 - 6}" y="{y_pct(86):.1f}" text-anchor="end" class="sans" font-size="10.2" font-weight="600" fill="{TEAL}">Held-out DAGs, depth ≤ 7 ({last_dag:.1f}%)</text>')
    out.append(f'  <text x="{px1 - 6}" y="{y_pct(74):.1f}" text-anchor="end" class="sans" font-size="10.2" font-weight="600" fill="{VERMILION}">OOD 4-bit ALU, depth 11 ({last_alu:.1f}%)</text>')
    out.append(f'  <text x="{px1 - 6}" y="{y_pct(26):.1f}" text-anchor="end" class="sans" font-size="10.2" font-weight="600" fill="{SLATE_MID}">OOD 8-bit Adder, depth 17 ({last_add:.1f}%)</text>')

    # Right panel: Final Exact-Match Comparison across 3 Suites
    rx, ry, rw, rh = 516, 134, 404, 344
    out.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="6" fill="{SURFACE}" stroke="{GRID}" stroke-width="1"/>')
    out.append(f'  <text x="{rx + 16}" y="{ry + 24}" class="sans panel-title">B. Final Held-Out Exact-Match Accuracy (%)</text>')
    out.append(f'  <text x="{rx + 16}" y="{ry + 41}" class="sans" font-size="10.5" fill="{MUTED}">All-output exact match across ID and deeper OOD circuits</text>')

    leg_y = ry + 62
    for idx_l, (lbl, col) in enumerate([("Analytic 146w (0 steps)", TEAL), ("AdamW noisy recovery (2,000 steps)", VERMILION)]):
        lx_i = rx + 16 + idx_l * 172
        out.append(f'  <rect x="{lx_i}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="{col}"/>')
        out.append(f'  <text x="{lx_i + 15}" y="{leg_y + 1}" class="sans" font-size="10" fill="{INK}">{lbl}</text>')

    suites_meta = [
        ("fuzzed_dags", "Fuzzed DAGs", "ID · depth ≤ 7 (n=96)"),
        ("alu_4bit", "4-bit ALU", "OOD · depth 11 (n=64)"),
        ("adder_8bit", "8-bit Adder", "OOD · depth 17 (n=64)"),
    ]

    bar_x0 = rx + 116
    bar_max_w = rw - 170
    row_y0 = ry + 100
    row_gap = 78
    bh = 19
    bgap = 7

    for idx_s, (key, label, sub) in enumerate(suites_meta):
        gy = row_y0 + idx_s * row_gap
        out.append(f'  <text x="{rx + 16}" y="{gy + 16}" class="sans" font-size="11.5" font-weight="600" fill="{INK}">{escape(label)}</text>')
        out.append(f'  <text x="{rx + 16}" y="{gy + 31}" class="sans" font-size="9.5" fill="{MUTED}">{escape(sub)}</text>')

        vals = [
            (sgd["analytic_146"]["eval"][key]["output_exact_pct"], TEAL),
            (sgd["sgd_noisy_recovery"]["final_eval"][key]["output_exact_pct"], VERMILION),
        ]
        for j, (v, col) in enumerate(vals):
            yb = gy + j * (bh + bgap)
            bw = max(2.0, (v / 100.0) * bar_max_w)
            out.append(f'  <rect x="{bar_x0}" y="{yb}" width="{bar_max_w}" height="{bh}" rx="2" fill="#F1F5F9"/>')
            out.append(f'  <rect x="{bar_x0}" y="{yb}" width="{bw:.1f}" height="{bh}" rx="2" fill="{col}"/>')
            out.append(f'  <text x="{bar_x0 + bar_max_w + 6}" y="{yb + 13}" class="mono" font-size="10.5" font-weight="600" fill="{INK}">{v:.1f}%</text>')

    out.append(
        '  <text x="40" y="514" class="sans caption">'
        'Source: artifacts/sgd_vs_analytic.json  ·  RTX 5070 Ti (CUDA 12.8), seed=42, AdamW batch 128, randomized 7-bit IDs in [0, 128).'
        '</text>'
    )
    out.append(
        '  <text x="40" y="532" class="sans caption">'
        'Note: From-scratch AdamW row omitted (diverged to MSE 0.670 > 0.352 zero-block floor). See docs/adamw_probe.md for scope &amp; sequence-length caveats.'
        '</text>'
    )
    out.append("</svg>")
    return out

def generate_all(
    benchmark_path: Path = BENCHMARK_JSON,
    noise_path: Path = NOISE_JSON,
    batch_path: Path = BATCH_JSON,
    sgd_path: Path = SGD_JSON,
    charts_dir: Path = CHARTS_DIR,
) -> tuple[Path, ...]:
    bench = json.loads(benchmark_path.read_text(encoding="utf-8"))
    noise = json.loads(noise_path.read_text(encoding="utf-8"))

    latency_path = charts_dir / "latency_ladder.svg"
    collapse_path = charts_dir / "noise_collapse.svg"

    _validate_and_write_svg(latency_path, build_latency_chart(bench))
    _validate_and_write_svg(collapse_path, build_noise_chart(noise))

    print(f"Wrote {latency_path}")
    print(f"Wrote {collapse_path}")
    written: list[Path] = [latency_path, collapse_path]

    if batch_path.is_file():
        batch_bench = json.loads(batch_path.read_text(encoding="utf-8"))
        batch_svg_path = charts_dir / "batch_throughput.svg"
        _validate_and_write_svg(batch_svg_path, build_batch_throughput_chart(batch_bench))
        print(f"Wrote {batch_svg_path}")
        written.append(batch_svg_path)

    if sgd_path.is_file():
        sgd_data = json.loads(sgd_path.read_text(encoding="utf-8"))
        sgd_svg_path = charts_dir / "sgd_vs_analytic.svg"
        _validate_and_write_svg(sgd_svg_path, build_sgd_vs_analytic_chart(sgd_data))
        print(f"Wrote {sgd_svg_path}")
        written.append(sgd_svg_path)

    return tuple(written)


def main() -> None:
    generate_all()


if __name__ == "__main__":
    main()
