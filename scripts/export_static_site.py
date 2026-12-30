"""Export a self-contained static bundle of the loopgate WebGPU visualizer.

Produces a clean directory ready for Cloudflare Pages (`carloflores.com/loopgate/`)
or GitHub Pages (`tfwe.github.io/loopgate/`), without adding external URLs or
deployment metadata to the offline `web/` source files.

Usage:
    python3 scripts/export_static_site.py --out _site --base-url https://carloflores.com/loopgate/
"""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import shutil

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

WEB_ASSETS = (
    "index.html",
    "style.css",
    "shader.wgsl",
    "engine.js",
    "compiler.js",
    "main.js",
)
ARTIFACT_ASSETS = (
    "weights.bin",
    "model_meta.json",
    "golden_trace.json",
)


def export_static_site(
    out_dir: Path,
    *,
    base_url: str = "https://carloflores.com/loopgate/",
    repo_url: str = "https://github.com/tfwe/loopgate",
) -> Path:
    """Build a self-contained static site directory under `out_dir`."""
    normalized_base = base_url if base_url.endswith("/") else f"{base_url}/"
    target = out_dir.resolve()
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    for filename in WEB_ASSETS:
        src = WEB_DIR / filename
        if not src.is_file():
            raise FileNotFoundError(f"Missing web asset: {src}")
        shutil.copy2(src, target / filename)

    art_out = target / "artifacts"
    art_out.mkdir(parents=True, exist_ok=True)
    for filename in ARTIFACT_ASSETS:
        src = ARTIFACTS_DIR / filename
        if not src.is_file():
            raise FileNotFoundError(f"Missing artifact asset: {src}")
        shutil.copy2(src, art_out / filename)

    poster_src = ARTIFACTS_DIR / "demo" / "loopgate_poster.png"
    has_poster = poster_src.is_file()
    if has_poster:
        shutil.copy2(poster_src, target / "og-poster.png")

    index_path = target / "index.html"
    html = index_path.read_text(encoding="utf-8")

    title = "loopgate — Externally Clocked 33.4 KB Looped-Transformer Computer (WebGPU)"
    description = (
        "One frozen 8,352-parameter looped transformer (146 nonzero looped-block weights) executing "
        "Rule 110 on a 24-cell periodic ring, 8-bit Fibonacci, 4-bit ALU, and live user-compiled logic in your browser."
    )
    meta_lines = [
        '  <meta name="loopgate-artifacts-base" content="./artifacts">',
        f'  <meta name="description" content="{escape(description, quote=True)}">',
        f'  <link rel="canonical" href="{escape(normalized_base, quote=True)}">',
        f'  <meta property="og:title" content="{escape(title, quote=True)}">',
        f'  <meta property="og:description" content="{escape(description, quote=True)}">',
        '  <meta property="og:type" content="website">',
        f'  <meta property="og:url" content="{escape(normalized_base, quote=True)}">',
        '  <meta name="twitter:card" content="summary_large_image">',
        f'  <meta name="twitter:title" content="{escape(title, quote=True)}">',
        f'  <meta name="twitter:description" content="{escape(description, quote=True)}">',
    ]
    if has_poster:
        poster_url = f"{normalized_base}og-poster.png"
        meta_lines.extend(
            [
                f'  <meta property="og:image" content="{escape(poster_url, quote=True)}">',
                f'  <meta name="twitter:image" content="{escape(poster_url, quote=True)}">',
            ]
        )

    if "</head>" not in html:
        raise ValueError("web/index.html is missing </head>")
    html = html.replace("</head>", "\n".join(meta_lines) + "\n</head>", 1)

    github_badge = (
        f'      <a class="tel-item tel-link" href="{escape(repo_url, quote=True)}" '
        'target="_blank" rel="noopener noreferrer">'
        '<span class="tel-label">Source</span>'
        '<span class="tel-value mono">GitHub &#8599;</span></a>\n'
        '    </div>\n  </header>'
    )
    if "    </div>\n  </header>" in html:
        html = html.replace("    </div>\n  </header>", github_badge, 1)

    index_path.write_text(html, encoding="utf-8", newline="\n")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Export self-contained loopgate static visualizer bundle.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for static bundle")
    parser.add_argument(
        "--base-url",
        default="https://carloflores.com/loopgate/",
        help="Canonical public URL for OpenGraph metadata",
    )
    parser.add_argument(
        "--repo-url",
        default="https://github.com/tfwe/loopgate",
        help="Repository link added to topbar",
    )
    args = parser.parse_args()
    out = export_static_site(args.out, base_url=args.base_url, repo_url=args.repo_url)
    print(f"Exported static site bundle to {out}")


if __name__ == "__main__":
    main()
