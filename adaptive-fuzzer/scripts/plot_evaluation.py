#!/usr/bin/env python3
"""
plot_evaluation.py — Cross-Condition Evaluation Figures & Tables (ENV-4 Step 7).

Generates paper-style comparison charts and summary tables from multiple
`campaign_summary.json` / `coverage_timeline.csv` directories (`stock_afl`,
`random`, `adaptive`):
  1. Coverage & Edges Over Time (`coverage_over_time.svg`)
  2. Productive Execution Efficiency (`productive_efficiency.svg`)
  3. Throughput & Validated Bugs / Crashes (`bugs_and_throughput.svg`)
  4. Comparative markdown table (`evaluation_report.md`)
  5. Paper-style Fig. 3 (per-target) and Fig. 4 (overall) coverage figures via
     plot_paper_figures.py (fig3_coverage_per_target.*, fig4_coverage_overall.*);
     run plot_paper_figures.py directly for --denominator/--replay-early/--log-time.

Uses `matplotlib` (`Agg` backend) if installed and falls back cleanly to a
zero-dependency SVG writer so plotting never fails in headless environments.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from typing import Optional, Any, Dict, List, Tuple


_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def _load_campaign(path_or_dir: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    p = os.path.abspath(path_or_dir)
    if os.path.isdir(p):
        cand_eval = os.path.join(p, "evaluation", "campaign_summary.json")
        cand_flat = os.path.join(p, "campaign_summary.json")
        summary_path = cand_eval if os.path.isfile(cand_eval) else cand_flat
    else:
        summary_path = p

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    eval_dir = os.path.dirname(summary_path)
    timeline_path = summary.get("timeline_csv_path") or os.path.join(eval_dir, "coverage_timeline.csv")
    timeline: List[Dict[str, Any]] = []
    if os.path.isfile(timeline_path):
        with open(timeline_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                timeline.append({
                    "relative_time_s": float(row["relative_time_s"]),
                    "edges_found": float(row["edges_found"]),
                    "bitmap_cvg_pct": float(row["bitmap_cvg_pct"]),
                    "execs_per_sec": float(row["execs_per_sec"]),
                })
    return summary, timeline


def _label_for(s: Dict[str, Any]) -> str:
    target = s.get("target") or "unknown"
    mode = s.get("mode") or "unknown"
    rm = s.get("reward_mode")
    if rm and mode == "adaptive":
        return f"{target}:{mode}({rm})"
    return f"{target}:{mode}"


def _write_bar_svg(out_path: str, title: str, ylabel: str, bars: List[Tuple[str, float, str]]) -> None:
    w, h = 760, 400
    ml, mr, mt, mb = 80, 30, 50, 110
    pw, ph = w - ml - mr, h - mt - mb
    max_val = max([v for _, v, _ in bars] + [1e-6])
    n = max(1, len(bars))
    slot_w = pw / n
    bar_w = slot_w * 0.58

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold">{title}</text>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#333" stroke-width="1.5"/>',
        f'<text x="20" y="{mt+ph/2:.1f}" transform="rotate(-90 20 {mt+ph/2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="12">{ylabel}</text>',
    ]
    for idx, (label, val, color) in enumerate(bars):
        bh = (val / max_val) * (ph * 0.9)
        bx = ml + idx * slot_w + (slot_w - bar_w) / 2.0
        by = mt + ph - bh
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}"/>')
        lines.append(
            f'<text x="{bx+bar_w/2:.1f}" y="{max(mt+12, by-6):.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11">{val:.4g}</text>'
        )
        lx = bx + bar_w / 2
        ly = mt + ph + 20
        lines.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" transform="rotate(20 {lx:.1f} {ly:.1f})" '
            f'text-anchor="start" font-family="sans-serif" font-size="11">{label}</text>'
        )
    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_line_svg(out_path: str, title: str, series: List[Tuple[str, List[Tuple[float, float]], str]],
                    ylabel: str = "Edges Found", log_x: bool = False, y_max: Optional[float] = None) -> None:
    w, h = 760, 400
    ml, mr, mt, mb = 80, 210, 50, 60
    pw, ph = w - ml - mr, h - mt - mb
    all_x = [x for _, pts, _ in series for x, _ in pts] or [1.0]
    all_y = [y for _, pts, _ in series for _, y in pts] or [1.0]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = 0.0, max(y_max if y_max is not None else max(all_y), 1e-6)
    if log_x:
        min_x = max(min_x, 1.0)
        _fx = lambda v: math.log10(max(v, min_x))
        span_x = max(_fx(max_x) - _fx(min_x), 1e-6)
    else:
        _fx = lambda v: v
        span_x = max(max_x - min_x, 1.0)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{(w-mr+ml)/2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold">{title}</text>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#333" stroke-width="1.5"/>',
        f'<text x="{ml+pw/2:.1f}" y="{h-15}" text-anchor="middle" font-family="sans-serif" font-size="12">Elapsed Time (s{", log scale" if log_x else ""})</text>',
        f'<text x="20" y="{mt+ph/2:.1f}" transform="rotate(-90 20 {mt+ph/2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="12">{ylabel}</text>',
    ]
    for idx, (label, pts, color) in enumerate(series):
        if pts:
            coords = []
            for x, y in pts:
                px = ml + ((_fx(x) - _fx(min_x)) / span_x) * pw
                py = mt + ph - (y / max_y) * (ph * 0.92)
                coords.append(f"{px:.1f},{py:.1f}")
            if len(coords) == 1:
                px, py = coords[0].split(",")
                lines.append(f'<circle cx="{px}" cy="{py}" r="4" fill="{color}"/>')
            else:
                lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(coords)}"/>')
        ly = mt + 18 + idx * 22
        lx = ml + pw + 16
        lines.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}"/>')
        lines.append(f'<text x="{lx+18}" y="{ly}" font-family="sans-serif" font-size="11">{label}</text>')
    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def generate_evaluation_plots(campaign_paths: List[str], out_dir: str) -> Dict[str, str]:
    """Generate comparison figures + Markdown table from evaluated campaigns."""
    loaded = [_load_campaign(p) for p in campaign_paths]
    os.makedirs(out_dir, exist_ok=True)

    cov_series: List[Tuple[str, List[Tuple[float, float]], str]] = []
    eff_bars: List[Tuple[str, float, str]] = []
    eps_bars: List[Tuple[str, float, str]] = []
    bug_bars: List[Tuple[str, float, str]] = []

    for idx, (summary, timeline) in enumerate(loaded):
        lbl = _label_for(summary)
        color = _PALETTE[idx % len(_PALETTE)]
        pts = [(pt["relative_time_s"], pt["edges_found"]) for pt in timeline]
        if not pts:
            pts = [(float(summary.get("run_time_sec", 0)), float(summary.get("edges_found", 0)))]
        cov_series.append((lbl, pts, color))

        ratio = summary.get("productive_execution_ratio")
        eff_bars.append((lbl, float(ratio or 0.0) * 100.0, color))
        eps_bars.append((lbl, float(summary.get("execs_per_sec", 0.0) or 0.0), color))
        bugs_or_crashes = summary.get("unique_validated_bugs")
        if bugs_or_crashes is None:
            bugs_or_crashes = summary.get("saved_crashes", 0)
        bug_bars.append((lbl, float(bugs_or_crashes or 0), color))

    # Fig. 4 style: coverage relative to edges reachable on the same target, log time axis.
    reach: Dict[str, float] = {}
    for summary, timeline in loaded:
        t = str(summary.get("target"))
        best = max([float(summary.get("edges_found", 0) or 0)] + [pt["edges_found"] for pt in timeline])
        reach[t] = max(reach.get(t, 0.0), best)
    fig4_series: List[Tuple[str, List[Tuple[float, float]], str]] = []
    for (lbl, pts, color), (summary, _) in zip(cov_series, loaded):
        denom = max(reach.get(str(summary.get("target")), 0.0), 1.0)
        fig4_series.append((lbl, [(x, 100.0 * y / denom) for x, y in pts], color))
    fig4_svg = os.path.join(out_dir, "coverage_fig4.svg")
    _write_line_svg(fig4_svg, "Temporal Coverage Growth (% of reachable edges)", fig4_series,
                    ylabel="Coverage (% of reachable edges)", log_x=True, y_max=100.0)

    cov_svg = os.path.join(out_dir, "coverage_over_time.svg")
    eff_svg = os.path.join(out_dir, "productive_efficiency.svg")
    eps_svg = os.path.join(out_dir, "throughput_comparison.svg")
    bug_svg = os.path.join(out_dir, "bugs_and_crashes.svg")

    _write_line_svg(cov_svg, "Coverage Edges Discovered Over Time", cov_series)
    _write_bar_svg(eff_svg, "Productive Mutated Execution Efficiency (%)", "Productive Ratio (%)", eff_bars)
    _write_bar_svg(eps_svg, "Execution Throughput (exec/s)", "Execs / sec", eps_bars)
    _write_bar_svg(bug_svg, "Unique Validated Bugs / Saved Crashes", "Count", bug_bars)

    report_md = os.path.join(out_dir, "evaluation_report.md")
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("# Campaign Comparative Evaluation (ENV-4)\n\n")
        f.write("Coverage % = edges found / AFL `total_edges` (every instrumented edge in the binary, "
                "including code the input cannot reach). Reach. % = edges found / the most edges any listed "
                "campaign found on the same target (`coverage_fig4.svg`).\n\n")
        f.write("| Campaign | Target | Mode | Runtime (s) | Edges Found | Coverage % | Reach. % | Exec/s | Mutated Execs | Productive % | Crashes | Validated Bugs |\n")
        f.write("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for s, _ in loaded:
            prod_pct = (
                f"{100.0 * s['productive_execution_ratio']:.2f}%"
                if s.get("productive_execution_ratio") is not None
                else "N/A"
            )
            bugs_str = str(s["unique_validated_bugs"]) if s.get("unique_validated_bugs") is not None else "N/A"
            f.write(
                f"| {s.get('campaign_name')} | {s.get('target')} | {s.get('mode')} | "
                f"{s.get('run_time_sec')} | {s.get('edges_found')}/{s.get('total_edges')} | "
                f"{s.get('bitmap_coverage_pct', 0.0):.2f}% | "
                f"{100.0 * float(s.get('edges_found', 0) or 0) / max(reach.get(str(s.get('target')), 0.0), 1.0):.2f}% | "
                f"{s.get('execs_per_sec', 0.0):.1f} | "
                f"{s.get('total_mutated_execs', 0)} | {prod_pct} | "
                f"{s.get('saved_crashes', 0)} | {bugs_str} |\n"
            )

    paper_figs: Dict[str, str] = {}
    try:
        from plot_paper_figures import generate_paper_figures
        paper_figs = generate_paper_figures(campaign_paths, out_dir)
    except Exception as exc:  # matplotlib/numpy missing or no timeline data
        print(f"[plot_eval] paper-style Fig. 3/4 skipped: {exc}")

    return {
        **paper_figs,
        "coverage_over_time": cov_svg,
        "coverage_fig4": fig4_svg,
        "productive_efficiency": eff_svg,
        "throughput_comparison": eps_svg,
        "bugs_and_crashes": bug_svg,
        "report_md": report_md,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Generate cross-condition evaluation figures (ENV-4).")
    p.add_argument("--campaigns", nargs="+", required=True, help="List of campaign dirs or campaign_summary.json paths")
    p.add_argument("--out-dir", required=True, help="Output directory for figures and evaluation_report.md")
    args = p.parse_args()

    outputs = generate_evaluation_plots(args.campaigns, args.out_dir)
    for k, v in outputs.items():
        print(f"[plot_eval] {k}: {v}")


if __name__ == "__main__":
    main()
