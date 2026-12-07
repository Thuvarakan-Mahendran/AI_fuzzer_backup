#!/usr/bin/env python3
"""
plot_paper_figures.py — Paper-style coverage figures (Fig. 3 and Fig. 4 layouts).

  Fig. 3 style  (fig3_coverage_per_target.{png,pdf}):
      One panel per target (e.g. base64 / md5sum / uniq / who), one line per
      fuzzer (stock AFL++, random, adaptive), edge coverage (%) vs. time.

  Fig. 4 style  (fig4_coverage_overall.{png,pdf}):
      One panel, one line per fuzzer: coverage averaged over all targets that
      fuzzer was run on, vs. time ("overall LAVA-M" view).

Input: campaign directories (or campaign_summary.json files) that were already
processed by evaluate_campaign.py. Campaigns are grouped by (target, mode);
when a group has several repetitions, the median is drawn with a min–max band.

Coverage percentage (--denominator):
  total      edges_found / AFL `total_edges` (every instrumented edge in the
             binary, including code the inputs can never reach)   [default]
  reachable  edges_found / the most edges any listed campaign found on the
             same target (relative coverage; state this in any paper caption)
  edges      plot absolute edge counts, no percentage

Early timeline (--replay-early):
  AFL++ writes its first plot_data row only after ~60 s, but small targets can
  saturate within seconds. With --replay-early, queue entries discovered before
  the first plot_data row are replayed with afl-showmap in discovery order
  (time:<ms> in their file names) to reconstruct the missing early curve. The
  result is cached in <campaign>/evaluation/early_timeline.csv.

Usage:
  python3 plot_paper_figures.py --campaigns <dirs...> --out-dir <dir> \
      [--denominator total|reachable|edges] [--replay-early] [--log-time] [--time-unit auto|s|min|h]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")
import matplotlib.pyplot as plt  # noqa: E402

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_SHOWMAP = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "..", "AFLplusplus", "afl-showmap"))

MODE_LABELS = {"stock_afl": "AFL++", "random": "Random", "adaptive": "Adaptive"}
MODE_COLORS = {"stock_afl": "#d62728", "random": "#ff7f0e", "adaptive": "#17becf"}
MODE_ORDER = ["stock_afl", "random", "adaptive"]
TARGET_ORDER = ["base64", "md5sum", "uniq", "who", "base64_argv", "modbus", "uart"]
TARGET_LABELS = {"base64_argv": "base64 (options fuzzed)"}

Curve = List[Tuple[float, float]]  # (time_s, edges)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _summary_path(path_or_dir: str) -> str:
    p = os.path.abspath(path_or_dir)
    if os.path.isdir(p):
        for cand in (os.path.join(p, "evaluation", "campaign_summary.json"),
                     os.path.join(p, "campaign_summary.json")):
            if os.path.isfile(cand):
                return cand
        raise FileNotFoundError(f"No campaign_summary.json under {p} (run evaluate_campaign.py first)")
    return p


def _campaign_dir(summary_path: str, summary: Dict[str, Any]) -> str:
    out = summary.get("out_dir")
    if out and os.path.isdir(out):
        return out
    d = os.path.dirname(summary_path)
    return os.path.dirname(d) if os.path.basename(d) == "evaluation" else d


def _load_timeline(summary_path: str, summary: Dict[str, Any]) -> Curve:
    eval_dir = os.path.dirname(summary_path)
    path = summary.get("timeline_csv_path") or os.path.join(eval_dir, "coverage_timeline.csv")
    pts: Curve = []
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pts.append((float(row["relative_time_s"]), float(row["edges_found"])))
    if not pts:
        pts = [(float(summary.get("run_time_sec", 0) or 0), float(summary.get("edges_found", 0) or 0))]
    return sorted(pts)


def _find_queue_dir(camp_dir: str) -> Optional[str]:
    for root, dirs, _ in os.walk(camp_dir):
        if os.path.basename(root) == "default" and "queue" in dirs:
            return os.path.join(root, "queue")
    return None


def _target_cmd(camp_dir: str) -> Optional[List[str]]:
    for root, _, files in os.walk(camp_dir):
        if "cmdline" in files and os.path.basename(root) == "default":
            with open(os.path.join(root, "cmdline"), "r", encoding="utf-8", errors="replace") as f:
                cmd = [ln.rstrip("\n") for ln in f if ln.strip()]
            return cmd or None
    return None


def _replay_early(camp_dir: str, until_s: float, showmap: str) -> Curve:
    """Reconstruct cumulative edge coverage before `until_s` from queue discovery times."""
    cache = os.path.join(camp_dir, "evaluation", "early_timeline.csv")
    if os.path.isfile(cache):
        with open(cache, "r", encoding="utf-8") as f:
            return [(float(r["relative_time_s"]), float(r["edges_found"])) for r in csv.DictReader(f)]

    queue = _find_queue_dir(camp_dir)
    cmd = _target_cmd(camp_dir)
    if not queue or not cmd or not os.access(showmap, os.X_OK):
        return []

    entries = []
    for name in os.listdir(queue):
        m = re.search(r"time:(\d+)", name)
        t = int(m.group(1)) / 1000.0 if m else 0.0
        if t <= until_s:
            entries.append((t, name))
    entries.sort()

    seen: set = set()
    curve: Curve = []
    fd, tmp = tempfile.mkstemp(prefix="showmap_")
    os.close(fd)
    try:
        for t, name in entries:
            path = os.path.join(queue, name)
            argv = [path if a == "@@" else a for a in cmd]
            stdin = None if "@@" in cmd else open(path, "rb")
            try:
                subprocess.run([showmap, "-q", "-t", "1000", "-o", tmp, "--"] + argv,
                               stdin=stdin or subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            except subprocess.TimeoutExpired:
                continue
            finally:
                if stdin:
                    stdin.close()
            with open(tmp, "r", encoding="utf-8", errors="replace") as f:
                before = len(seen)
                seen.update(ln.split(":", 1)[0] for ln in f if ln.strip())
            if len(seen) > before or not curve:
                curve.append((t, float(len(seen))))
    finally:
        os.unlink(tmp)

    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_time_s", "edges_found"])
        w.writerows(curve)
    return curve


def load_campaigns(paths: List[str], replay_early: bool, showmap: str) -> List[Dict[str, Any]]:
    runs = []
    for p in paths:
        sp = _summary_path(p)
        with open(sp, "r", encoding="utf-8") as f:
            summary = json.load(f)
        curve = _load_timeline(sp, summary)
        if replay_early and curve:
            early = _replay_early(_campaign_dir(sp, summary), curve[0][0], showmap)
            # Early replay counts edges with afl-showmap; never let it exceed AFL's own count.
            cap = curve[0][1]
            curve = [(t, min(e, cap)) for t, e in early if t < curve[0][0]] + curve
        runs.append({
            "target": str(summary.get("target") or "unknown"),
            "mode": str(summary.get("mode") or "unknown"),
            "total_edges": int(summary.get("total_edges", 0) or 0),
            "run_time": float(summary.get("run_time_sec", 0) or (curve[-1][0] if curve else 0)),
            "curve": curve,
            "name": summary.get("campaign_name") or os.path.basename(_campaign_dir(sp, summary)),
        })
    return runs


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

def _step_sample(curve: Curve, grid: np.ndarray, run_time: float) -> np.ndarray:
    """Sample a monotone coverage step function on `grid`; NaN outside the run."""
    t = np.array([p[0] for p in curve])
    e = np.maximum.accumulate(np.array([p[1] for p in curve]))
    idx = np.searchsorted(t, grid, side="right") - 1
    out = np.where(idx >= 0, e[np.clip(idx, 0, None)], np.nan)
    out[grid > max(run_time, t[-1])] = np.nan
    return out


def _to_pct(edges: np.ndarray, run: Dict[str, Any], denominator: str, reach: Dict[str, float]) -> np.ndarray:
    if denominator == "edges":
        return edges
    if denominator == "reachable":
        d = reach.get(run["target"], 0.0)
    else:
        d = float(run["total_edges"])
    return 100.0 * edges / d if d > 0 else edges * np.nan


def _time_unit(max_s: float, unit: str) -> Tuple[float, str]:
    if unit == "auto":
        unit = "h" if max_s >= 3 * 3600 else ("min" if max_s >= 180 else "s")
    return {"s": (1.0, "Time (seconds)"), "min": (60.0, "Time (minutes)"), "h": (3600.0, "Time (hours)")}[unit]


def _ylabel(denominator: str) -> str:
    return {"total": "Edge Coverage (%)",
            "reachable": "Edge Coverage (% of reachable)",
            "edges": "Edges Found"}[denominator]


def _sorted_keys(keys, order):
    return sorted(keys, key=lambda k: (order.index(k) if k in order else len(order), k))


def _plot_group(ax, grid_u: np.ndarray, series: List[np.ndarray], mode: str) -> None:
    arr = np.vstack(series)
    with np.errstate(all="ignore"):
        valid = ~np.all(np.isnan(arr), axis=0)
        med = np.nanmedian(np.where(valid, arr, 0.0), axis=0)
        lo = np.nanmin(np.where(valid, arr, 0.0), axis=0)
        hi = np.nanmax(np.where(valid, arr, 0.0), axis=0)
    med[~valid] = np.nan
    label = MODE_LABELS.get(mode, mode)
    if len(series) > 1:
        label += f" (median of {len(series)})"
        ax.fill_between(grid_u[valid], lo[valid], hi[valid], color=MODE_COLORS.get(mode), alpha=0.18, linewidth=0)
    ax.plot(grid_u, med, color=MODE_COLORS.get(mode), linewidth=1.8, label=label,
            marker="o", markevery=0.08, markersize=3.5)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def generate_paper_figures(campaign_paths: List[str], out_dir: str, denominator: str = "total",
                           replay_early: bool = False, time_unit: str = "auto",
                           showmap: str = _DEFAULT_SHOWMAP, points: int = 400,
                           log_time: bool = False) -> Dict[str, str]:
    runs = load_campaigns(campaign_paths, replay_early, showmap)
    if not runs:
        raise ValueError("No campaigns loaded")
    os.makedirs(out_dir, exist_ok=True)

    max_t = max(max(r["run_time"], r["curve"][-1][0]) for r in runs)
    # Dense near t=0 (where small targets saturate) and linear afterwards.
    grid = np.unique(np.concatenate([np.geomspace(0.5, max(max_t, 1.0), points // 2),
                                     np.linspace(0.0, max_t, points // 2)]))
    scale, xlabel = _time_unit(max_t, time_unit)
    if log_time:
        xlabel += ", log scale"
        grid = grid[grid > 0]
    grid_u = grid / scale

    reach: Dict[str, float] = defaultdict(float)
    for r in runs:
        reach[r["target"]] = max(reach[r["target"]], max(e for _, e in r["curve"]))

    groups: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
    for r in runs:
        edges = _step_sample(r["curve"], grid, r["run_time"])
        groups[(r["target"], r["mode"])].append(_to_pct(edges, r, denominator, reach))

    targets = _sorted_keys({t for t, _ in groups}, TARGET_ORDER)
    modes = _sorted_keys({m for _, m in groups}, MODE_ORDER)
    outputs: Dict[str, str] = {}

    # ---- Fig. 3 style: one panel per target -------------------------------
    n = len(targets)
    ncols = 1 if n == 1 else 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 3.8 * nrows), squeeze=False)
    for i, tgt in enumerate(targets):
        ax = axes[i // ncols][i % ncols]
        for mode in modes:
            if (tgt, mode) in groups:
                _plot_group(ax, grid_u, groups[(tgt, mode)], mode)
        ax.set_title(f"({chr(97 + i)}) {TARGET_LABELS.get(tgt, tgt)}")
        if log_time:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(_ylabel(denominator))
        ax.grid(True, alpha=0.4)
        ax.legend(loc="lower right", fontsize=8)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle("Code coverage per benchmark over time", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"fig3_coverage_per_target.{ext}")
        fig.savefig(path, dpi=200)
        outputs[f"fig3_{ext}"] = path
    plt.close(fig)

    # ---- Fig. 4 style: overall (mean over targets) per fuzzer ---------------
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    notes = []
    for mode in modes:
        per_target = []
        for tgt in targets:
            if (tgt, mode) in groups:
                with np.errstate(all="ignore"):
                    per_target.append(np.nanmedian(np.vstack(groups[(tgt, mode)]), axis=0))
        if not per_target:
            continue
        arr = np.vstack(per_target)
        with np.errstate(all="ignore"):
            # Only average where every target of this fuzzer has data (no mixing of run lengths).
            mean = np.where(np.any(np.isnan(arr), axis=0), np.nan, np.nanmean(arr, axis=0))
        n_t = len(per_target)
        label = MODE_LABELS.get(mode, mode) + (f" (mean of {n_t} targets)" if n_t > 1 else "")
        ax.plot(grid_u, mean, color=MODE_COLORS.get(mode), linewidth=2.0, label=label,
                marker="o", markevery=0.08, markersize=4)
        notes.append(f"{MODE_LABELS.get(mode, mode)}: {n_t} target(s)")
    target_names = ", ".join(TARGET_LABELS.get(t, t) for t in targets)
    ax.set_title(f"Overall code coverage over time ({target_names})")
    if log_time:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(_ylabel(denominator))
    ax.grid(True, alpha=0.4)
    ax.legend(title="Fuzzer", loc="lower right", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"fig4_coverage_overall.{ext}")
        fig.savefig(path, dpi=200)
        outputs[f"fig4_{ext}"] = path
    plt.close(fig)

    # ---- Data behind the figures -------------------------------------------
    csv_path = os.path.join(out_dir, "paper_figures_data.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = [(t, m) for t in targets for m in modes if (t, m) in groups]
        w.writerow(["time_s"] + [f"{t}:{m}:median" for t, m in keys])
        meds = []
        for k in keys:
            with np.errstate(all="ignore"):
                meds.append(np.nanmedian(np.vstack(groups[k]), axis=0))
        for i, t in enumerate(grid):
            w.writerow([round(float(t), 3)] + ["" if np.isnan(m[i]) else round(float(m[i]), 4) for m in meds])
    outputs["data_csv"] = csv_path

    meta = {
        "denominator": denominator,
        "replay_early": replay_early,
        "log_time": log_time,
        "groups": {f"{t}:{m}": len(v) for (t, m), v in groups.items()},
        "reachable_edges": dict(reach),
        "campaigns": [r["name"] for r in runs],
        "fig4_note": "Per fuzzer: median over repetitions per target, then mean over targets; "
                     "drawn only where every target of that fuzzer has data. " + "; ".join(notes),
    }
    meta_path = os.path.join(out_dir, "paper_figures_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    outputs["meta_json"] = meta_path
    return outputs


def main() -> None:
    p = argparse.ArgumentParser(description="Paper-style coverage figures (Fig. 3 per-target, Fig. 4 overall).")
    p.add_argument("--campaigns", nargs="+", required=True, help="Campaign dirs or campaign_summary.json files")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--denominator", choices=["total", "reachable", "edges"], default="total",
                   help="Coverage %% denominator (default: total = AFL total_edges)")
    p.add_argument("--replay-early", action="store_true",
                   help="Reconstruct the first ~60 s from queue discovery times via afl-showmap")
    p.add_argument("--time-unit", choices=["auto", "s", "min", "h"], default="auto")
    p.add_argument("--log-time", action="store_true",
                   help="Logarithmic time axis (shows the first seconds/minutes of small targets)")
    p.add_argument("--showmap", default=os.environ.get("AFL_SHOWMAP", _DEFAULT_SHOWMAP))
    args = p.parse_args()
    if args.replay_early and not shutil.which(args.showmap) and not os.access(args.showmap, os.X_OK):
        p.error(f"afl-showmap not found at {args.showmap} (use --showmap)")
    outs = generate_paper_figures(args.campaigns, args.out_dir, args.denominator,
                                  args.replay_early, args.time_unit, args.showmap,
                                  log_time=args.log_time)
    for k, v in outs.items():
        print(f"[paper_figs] {k}: {v}")


if __name__ == "__main__":
    main()
