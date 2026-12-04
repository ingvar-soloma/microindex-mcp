"""Generate an anonymized report, social post text, and 1200x630 SVG viral card from a benchmark JSON."""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _fmt_num(val: float | int) -> str:
    if isinstance(val, int) or float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:,.1f}"


def render_anonymized_markdown(report: dict[str, Any], label: str = "Private Production Codebase") -> str:
    """Render a 100% anonymized Markdown report safe for public sharing."""
    s = report["summary"]
    top_k = int(s.get("top_k", 5))
    lines = [
        f"# MicroIndex Benchmark Report ({label})",
        "",
        f"- **MicroIndex Version:** `{s.get('microindex_version', 'v1.0-lite')}`",
        f"- **Embedding Provider:** `{s['provider']}` (`{s['model']}`)",
        f"- **Codebase Scale:** `{s['total_files']}` files | `{s['total_chunks']}` AST chunks | `{s['num_queries']}` queries",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Hit@{top_k}** | `{s['hit_at_5']:.2f}` ({s['hit_at_5'] * 100:.1f}%) |",
        f"| **MRR** | `{s['mrr']:.4f}` |",
        f"| **Avg Chunk Precision** | `{s['avg_chunk_precision']:.2f}` ({s['avg_chunk_precision'] * 100:.1f}%) |",
        f"| **Latency (Avg / P50 / P95)** | `{s['latency_avg_ms']:.1f} / {s['latency_p50_ms']:.1f} / {s['latency_p95_ms']:.1f} ms` |",
        f"| **Avg Tokens / Query (MicroIndex)** | `{_fmt_num(s['avg_ast_tokens_per_query'])} tok` |",
        f"| **Avg Tokens / Query (Baseline)** | `{_fmt_num(s['avg_baseline_tokens_per_query'])} tok` |",
        f"| **Token Savings vs Baseline** | **`{s['token_savings_pct']:.2f}%`** |",
        "",
        "## Anonymized Per-Query Breakdown",
        "",
        f"| Query | Category | Hit@{top_k} | RR | Prec | Latency | AST Tok | Base Tok | Saved |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for idx, q in enumerate(report["per_query"], start=1):
        status = "PASS" if q["hit_at_k"] else "MISS"
        lines.append(
            f"| `Query #{idx}` | `{q['category']}` | {status} | {q['reciprocal_rank']:.2f} | "
            f"{q['chunk_precision']:.2f} | {q['latency_ms']:.1f} ms | {q['ast_tokens']} | "
            f"{q['baseline_tokens']} | {q['token_savings_pct']:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def render_social_post(report: dict[str, Any], label: str = "a private production repo") -> str:
    """Render ready-to-paste LinkedIn / X post copy."""
    s = report["summary"]
    top_k = int(s.get("top_k", 5))
    provider_note = (
        f"100% local {s['model']}"
        if s["provider"] == "local"
        else f"{s['provider']} / {s['model']}"
    )
    return (
        f"Just benchmarked MicroIndex MCP ({s.get('microindex_version', 'v1.0-lite')}) on {label} "
        f"({s['total_files']} files / {s['total_chunks']:,} Tree-sitter AST chunks):\n\n"
        f"• Token Savings: {s['token_savings_pct']:.2f}% "
        f"({_fmt_num(s['avg_ast_tokens_per_query'])} vs {_fmt_num(s['avg_baseline_tokens_per_query'])} tok/query)\n"
        f"• Hit@{top_k}: {s['hit_at_5'] * 100:.1f}% | MRR: {s['mrr']:.4f}\n"
        f"• Search Latency: {s['latency_avg_ms']:.1f} ms ({provider_note})\n\n"
        "Instead of letting AI agents grep + read entire files, give them a 2-tool AST + LanceDB MCP server.\n"
        "Repo: https://github.com/ingvar-soloma/microindex-mcp\n"
        "Open Source (MIT) by Ihor Solomianyi (ingvarsoloma.dev)\n"
        "#AI #MCP #TreeSitter #DevTools #OpenSource\n"
    )


def render_viral_svg_card(report: dict[str, Any], label: str = "Private Production Codebase") -> str:
    """Render a crisp 1200x630 dark-mode SVG card for LinkedIn / X."""
    s = report["summary"]
    top_k = int(s.get("top_k", 5))
    version = html.escape(str(s.get("microindex_version", "v1.0-lite")))
    safe_label = html.escape(label)
    model = html.escape(f"{s['provider']} / {s['model']}")
    savings_str = f"{s['token_savings_pct']:.1f}%"
    hit_str = f"{s['hit_at_5'] * 100:.0f}%"
    mrr_str = f"{s['mrr']:.2f}"
    lat_str = f"{s['latency_avg_ms']:.1f} ms"

    ast_tok = float(s["avg_ast_tokens_per_query"])
    base_tok = max(1.0, float(s["avg_baseline_tokens_per_query"]))
    ast_bar_w = max(14, min(540, int(round((ast_tok / base_tok) * 540))))

    ast_tok_str = f"{_fmt_num(ast_tok)} tok/query"
    base_tok_str = f"{_fmt_num(base_tok)} tok/query"
    badge_text = f"MICROINDEX MCP • {version}"
    pill_w = max(260, len(badge_text) * 11 + 48)
    pill_cx = 64 + pill_w // 2
    files_str = f"{s['total_files']} files"
    chunks_str = f"{s['total_chunks']:,} AST chunks"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#090d16"/>
      <stop offset="60%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#06281e"/>
    </linearGradient>
    <linearGradient id="accent" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1e293b" stroke-width="1" stroke-opacity="0.45"/>
    </pattern>
  </defs>

  <rect width="1200" height="630" fill="url(#bg)"/>
  <rect width="1200" height="630" fill="url(#grid)"/>

  <!-- Top Header -->
  <rect x="64" y="48" width="{pill_w}" height="36" rx="18" fill="#10b981" fill-opacity="0.16" stroke="#10b981" stroke-opacity="0.5"/>
  <text x="{pill_cx}" y="72" text-anchor="middle" fill="#34d399" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="700" letter-spacing="1.2">{badge_text}</text>
  <text x="1136" y="72" text-anchor="end" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="16" font-weight="500">{safe_label}</text>

  <!-- Hero Metric -->
  <text x="64" y="192" fill="url(#accent)" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="108" font-weight="800" letter-spacing="-3">{savings_str}</text>
  <text x="64" y="236" fill="#f8fafc" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="28" font-weight="700">Token Savings vs Grep + Full-File Read</text>
  <text x="64" y="268" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="17">Measured with tiktoken (o200k_base) across {s['num_queries']} developer queries • {model}</text>

  <!-- Token Comparison Bars -->
  <rect x="64" y="302" width="1072" height="106" rx="14" fill="#0f172a" fill-opacity="0.85" stroke="#1e293b" stroke-width="1.5"/>
  <text x="88" y="336" fill="#cbd5e1" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="600">Baseline (Grep + Read)</text>
  <rect x="290" y="321" width="540" height="18" rx="9" fill="#334155"/>
  <text x="1104" y="336" text-anchor="end" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="14" font-weight="600">{base_tok_str}</text>

  <text x="88" y="382" fill="#34d399" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="700">MicroIndex (AST + Vec)</text>
  <rect x="290" y="367" width="{ast_bar_w}" height="18" rx="9" fill="url(#accent)"/>
  <text x="1104" y="382" text-anchor="end" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="14" font-weight="700">{ast_tok_str}</text>

  <!-- 4 Metric Tiles -->
  <rect x="64" y="436" width="248" height="112" rx="14" fill="#0f172a" fill-opacity="0.9" stroke="#1e293b" stroke-width="1.5"/>
  <text x="88" y="470" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="600">HIT@{top_k} RECALL</text>
  <text x="88" y="520" fill="#f8fafc" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="38" font-weight="800">{hit_str}</text>

  <rect x="338" y="436" width="248" height="112" rx="14" fill="#0f172a" fill-opacity="0.9" stroke="#1e293b" stroke-width="1.5"/>
  <text x="362" y="470" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="600">MRR</text>
  <text x="362" y="520" fill="#f8fafc" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="38" font-weight="800">{mrr_str}</text>

  <rect x="612" y="436" width="248" height="112" rx="14" fill="#0f172a" fill-opacity="0.9" stroke="#1e293b" stroke-width="1.5"/>
  <text x="636" y="470" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="600">AVG LATENCY</text>
  <text x="636" y="520" fill="#34d399" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="38" font-weight="800">{lat_str}</text>

  <rect x="886" y="436" width="250" height="112" rx="14" fill="#0f172a" fill-opacity="0.9" stroke="#1e293b" stroke-width="1.5"/>
  <text x="910" y="470" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="600">INDEXED SCALE</text>
  <text x="910" y="506" fill="#f8fafc" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="26" font-weight="800">{files_str}</text>
  <text x="910" y="532" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="600">{chunks_str}</text>

  <!-- Footer -->
  <text x="64" y="592" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="500">github.com/ingvar-soloma/microindex-mcp • MIT Open Source</text>
  <text x="1136" y="592" text-anchor="end" fill="#94a3b8" font-family="Inter,Segoe UI,system-ui,sans-serif" font-size="15" font-weight="600">Ihor Solomianyi • ingvarsoloma.dev</text>
</svg>
"""


def generate_share_bundle(
    report: dict[str, Any],
    out_dir: str | Path,
    stem: str,
    label: str = "Private Production Codebase",
) -> dict[str, Path]:
    """Write anonymized Markdown, social post text, SVG card, and optional PNG (if rsvg-convert exists)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    anon_md_path = target_dir / f"{stem}_anon.md"
    post_txt_path = target_dir / f"{stem}_share.txt"
    svg_path = target_dir / f"{stem}_card.svg"

    anon_md_path.write_text(render_anonymized_markdown(report, label=label), encoding="utf-8")
    post_txt_path.write_text(render_social_post(report, label=label), encoding="utf-8")
    svg_path.write_text(render_viral_svg_card(report, label=label), encoding="utf-8")

    outputs: dict[str, Path] = {
        "anon_md": anon_md_path,
        "post_txt": post_txt_path,
        "svg": svg_path,
    }

    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        png_path = target_dir / f"{stem}_card.png"
        proc = subprocess.run(
            [rsvg, "-w", "1200", "-h", "630", str(svg_path), "-o", str(png_path)],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and png_path.is_file():
            outputs["png"] = png_path

    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate anonymized report + viral 1200x630 social card from a benchmark JSON."
    )
    parser.add_argument("report_json", help="Path to a saved benchmark JSON report.")
    parser.add_argument(
        "--label",
        default="Private Production Codebase",
        help="Anonymized project label for the card (default: Private Production Codebase).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: same directory as report_json).",
    )
    args = parser.parse_args(argv)

    json_path = Path(args.report_json).expanduser().resolve()
    report = json.loads(json_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else json_path.parent
    outputs = generate_share_bundle(report, out_dir=out_dir, stem=json_path.stem, label=args.label)

    print("Generated anonymized share bundle:")
    for key, path in outputs.items():
        print(f"  {key:8s}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
