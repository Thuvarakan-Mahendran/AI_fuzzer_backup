#!/usr/bin/env python3
"""
harvest_lava_bugs.py — Official ENV-3 LAVA-M Bug Harvest & Ground-Truth Attribution.

Replays saved AFL++ queue inputs, crash inputs, and LAVA witness files through the
compiled LAVA-M target binary (without relying on artificial SIGSEGV), parses
`"Successfully triggered bug <id>"` and optional MAP_SHARED `lava_bug_shm_t` outputs,
cross-checks against the dataset's `validated_bugs` oracle, and merges timing/action
metadata from `bug_events.jsonl` to distinguish:
  - unique validated LAVA-M bugs (true ground truth)
  - crashing vs non-crashing bug triggers
  - unvalidated injected triggers
  - saved AFL++ crashes directory count
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)
_RESEARCH_DIR = os.path.dirname(_PROJECT_DIR)

BUG_LINE_RE = re.compile(r"Successfully triggered bug (\d+)")

# Matches adaptive-fuzzer/ipc_bridge/common/lava_bug_shm.h
_SHM_FMT = "<IIQIB3s64IQ"
_SHM_MAGIC = 0x4C415641
_SHM_VERSION = 1

DEFAULT_LAVA_EXTRA_ARGS: Dict[str, str] = {
    "base64": "-d @@",
    "base64_argv": "@@",  # options are inside the input (argv_file_harness)
    "md5sum": "-c @@",
    "uniq": "@@",
    "who": "@@",
}


def load_validated_bugs_oracle(oracle_path: Optional[str]) -> Optional[Set[int]]:
    """Load integer bug IDs from a LAVA-M `validated_bugs` file."""
    if not oracle_path or not os.path.isfile(oracle_path):
        return None
    valid: Set[int] = set()
    with open(oracle_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                valid.add(int(line.split()[0]))
            except ValueError:
                continue
    return valid


def resolve_validated_bugs_path(target_name: str) -> Optional[str]:
    """Resolve default `validated_bugs` oracle file for a LAVA-M target."""
    if not target_name:
        return None
    oracle_name = {"base64_argv": "base64"}.get(target_name, target_name)
    cand = os.path.join(_RESEARCH_DIR, "lava_corpus", "LAVA-M", oracle_name, "validated_bugs")
    return cand if os.path.isfile(cand) else None


def find_bug_events_path(out_dir: str) -> Optional[str]:
    """Locate `bug_events.jsonl` in campaign output subdirectories."""
    candidates = [
        os.path.join(out_dir, "bug_events.jsonl"),
        os.path.join(out_dir, "metrics", "bug_events.jsonl"),
        os.path.join(out_dir, "default", "bug_events.jsonl"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def load_bug_events(events_path: Optional[str]) -> Dict[int, Dict[str, Any]]:
    """Read earliest event metadata per bug_id from `bug_events.jsonl`."""
    first_events: Dict[int, Dict[str, Any]] = {}
    if not events_path or not os.path.isfile(events_path):
        return first_events
    with open(events_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                ev = json.loads(raw)
                bug_id = int(ev["bug_id"])
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
            prev = first_events.get(bug_id)
            if prev is None or float(ev.get("elapsed_sec", 0.0)) < float(prev.get("elapsed_sec", 0.0)):
                first_events[bug_id] = ev
    return first_events


def _collect_input_files(out_dir: str) -> List[Tuple[str, str]]:
    """Collect replayable input files tagged by source category (`queue`, `crashes`, `lava_bugs`)."""
    items: List[Tuple[str, str]] = []
    search_roots = [
        ("crashes", [os.path.join(out_dir, "crashes"), os.path.join(out_dir, "default", "crashes")]),
        ("queue", [os.path.join(out_dir, "queue"), os.path.join(out_dir, "default", "queue")]),
        ("lava_bugs", [os.path.join(out_dir, "lava_bugs"), os.path.join(out_dir, "metrics", "lava_bugs")]),
    ]
    seen_paths: Set[str] = set()
    for category, dirs in search_roots:
        for d in dirs:
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d)):
                if name.startswith(".") or name == "README.txt":
                    continue
                full = os.path.abspath(os.path.join(d, name))
                if os.path.isfile(full) and full not in seen_paths:
                    seen_paths.add(full)
                    items.append((category, full))
    return items


def _replay_single_file(
    binary: str,
    input_path: str,
    extra_args: str,
    shm_path: str,
    timeout_sec: float = 2.0,
) -> Tuple[Set[int], int, bool]:
    """Replay one file through LAVA binary and return `(triggered_bugs, returncode, crashed)`."""
    tokens = shlex.split(extra_args) if extra_args.strip() else ["@@"]
    use_stdin = True
    cmd = [binary]
    for tok in tokens:
        if tok == "@@":
            cmd.append(input_path)
            use_stdin = False
        else:
            cmd.append(tok)

    # Reset shared-memory bug buffer cleanly before running target
    shm_init = struct.pack(_SHM_FMT, _SHM_MAGIC, _SHM_VERSION, 0, 0, 0, b"\x00\x00\x00", *([0] * 64), 0)
    with open(shm_path, "r+b") as sf:
        sf.seek(0)
        sf.write(shm_init)
        sf.flush()

    env = os.environ.copy()
    env["LAVA_BUG_SHM_PATH"] = shm_path

    stdin_bytes: Optional[bytes] = None
    if use_stdin:
        with open(input_path, "rb") as f:
            stdin_bytes = f.read()

    try:
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            timeout=timeout_sec,
        )
        rc = proc.returncode
        combined = proc.stdout.decode("utf-8", errors="replace") + "\n" + proc.stderr.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return set(), -999, False

    bugs: Set[int] = {int(m.group(1)) for m in BUG_LINE_RE.finditer(combined)}

    # Also read SHM channel in case stdout/stderr was truncated or suppressed
    with open(shm_path, "rb") as sf:
        raw = sf.read(struct.calcsize(_SHM_FMT))
    if len(raw) == struct.calcsize(_SHM_FMT):
        unpacked = struct.unpack(_SHM_FMT, raw)
        magic, ver, _seq, cnt = unpacked[:4]
        if magic == _SHM_MAGIC and ver == _SHM_VERSION:
            cnt = min(int(cnt), 64)
            bugs.update(int(x) for x in unpacked[6 : 6 + cnt] if int(x) > 0)

    crashed = rc < 0 or rc in (134, 136, 139)  # signal kill / SIGABRT / SIGFPE / SIGSEGV
    return bugs, rc, crashed


def harvest_campaign(
    out_dir: str,
    binary: Optional[str] = None,
    target_name: str = "",
    extra_args: Optional[str] = None,
    validated_bugs_path: Optional[str] = None,
    timeout_sec: float = 2.0,
) -> Dict[str, Any]:
    """Harvest ground-truth LAVA-M bug counts and timing telemetry for one campaign directory."""
    abs_out = os.path.abspath(out_dir)
    if validated_bugs_path is None and target_name:
        validated_bugs_path = resolve_validated_bugs_path(target_name)
    oracle = load_validated_bugs_oracle(validated_bugs_path)

    events_path = find_bug_events_path(abs_out)
    first_events = load_bug_events(events_path)

    all_inputs = _collect_input_files(abs_out)
    crashes_dir_count = sum(1 for cat, _ in all_inputs if cat == "crashes")
    queue_dir_count = sum(1 for cat, _ in all_inputs if cat == "queue")
    witness_dir_count = sum(1 for cat, _ in all_inputs if cat == "lava_bugs")

    triggered_all: Set[int] = set(first_events.keys())
    crashing_bugs: Set[int] = set()
    non_crashing_seen: Set[int] = set()
    witness_map: Dict[int, str] = {}

    if extra_args is None:
        extra_args = DEFAULT_LAVA_EXTRA_ARGS.get(target_name, "@@")

    replayed_files = 0
    if binary and os.path.isfile(binary) and os.access(binary, os.X_OK):
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        with tempfile.NamedTemporaryFile(dir=shm_dir, prefix="lava_harvest_", delete=True) as sf:
            sf.write(b"\x00" * struct.calcsize(_SHM_FMT))
            sf.flush()
            for cat, fpath in all_inputs:
                bugs, _rc, crashed = _replay_single_file(
                    binary=binary,
                    input_path=fpath,
                    extra_args=extra_args,
                    shm_path=sf.name,
                    timeout_sec=timeout_sec,
                )
                replayed_files += 1
                for bid in bugs:
                    triggered_all.add(bid)
                    witness_map.setdefault(bid, fpath)
                    if crashed or cat == "crashes":
                        crashing_bugs.add(bid)
                    else:
                        non_crashing_seen.add(bid)

    if oracle is not None:
        validated_triggered = sorted(b for b in triggered_all if b in oracle)
        unvalidated_triggered = sorted(b for b in triggered_all if b not in oracle)
    else:
        validated_triggered = sorted(triggered_all)
        unvalidated_triggered = []

    crashing_validated = sorted(b for b in validated_triggered if b in crashing_bugs)
    non_crashing_validated = sorted(b for b in validated_triggered if b not in crashing_bugs)

    first_discovery_times: Dict[str, float] = {}
    for bid in validated_triggered:
        ev = first_events.get(bid)
        if ev is not None and "elapsed_sec" in ev:
            first_discovery_times[str(bid)] = round(float(ev["elapsed_sec"]), 6)

    tte_first_bug: Optional[float] = (
        min(first_discovery_times.values()) if first_discovery_times else None
    )

    return {
        "out_dir": abs_out,
        "target": target_name or None,
        "binary": os.path.abspath(binary) if binary else None,
        "oracle_path": os.path.abspath(validated_bugs_path) if validated_bugs_path else None,
        "oracle_total_bugs": len(oracle) if oracle is not None else None,
        "events_path": events_path,
        "replayed_files": replayed_files,
        "input_counts": {
            "crashes_dir": crashes_dir_count,
            "queue_dir": queue_dir_count,
            "witness_dir": witness_dir_count,
        },
        "unique_validated_bugs_count": len(validated_triggered),
        "unique_validated_bugs": validated_triggered,
        "unique_crashing_validated_bugs_count": len(crashing_validated),
        "unique_crashing_validated_bugs": crashing_validated,
        "unique_non_crashing_bugs_count": len(non_crashing_validated),
        "unique_non_crashing_bugs": non_crashing_validated,
        "unique_unvalidated_bugs_count": len(unvalidated_triggered),
        "unique_unvalidated_bugs": unvalidated_triggered,
        "tte_first_bug_sec": tte_first_bug,
        "first_discovery_times_sec": first_discovery_times,
        "sample_witnesses": {str(b): witness_map[b] for b in sorted(witness_map)},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Harvest LAVA-M ground-truth bugs from AFL++ outputs (ENV-3).")
    p.add_argument("--out-dir", required=True, help="Campaign output directory")
    p.add_argument("--binary", default="", help="Path to LAVA target binary (optional if parsing bug_events.jsonl only)")
    p.add_argument("--target", default="", help="LAVA-M target name (base64, md5sum, uniq, who)")
    p.add_argument("--extra-args", default=None, help="Target command-line flags containing @@")
    p.add_argument("--validated-bugs", default=None, help="Path to validated_bugs oracle file")
    p.add_argument("--timeout-sec", type=float, default=2.0, help="Per-input replay timeout")
    p.add_argument("--output", default="", help="Output JSON summary path (default: <out-dir>/lava_harvest_summary.json)")
    args = p.parse_args()

    summary = harvest_campaign(
        out_dir=args.out_dir,
        binary=args.binary or None,
        target_name=args.target,
        extra_args=args.extra_args,
        validated_bugs_path=args.validated_bugs,
        timeout_sec=args.timeout_sec,
    )
    out_json = args.output or os.path.join(os.path.abspath(args.out_dir), "lava_harvest_summary.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[harvest] target={summary['target']} replayed={summary['replayed_files']} "
        f"validated_bugs={summary['unique_validated_bugs_count']} "
        f"(crashing={summary['unique_crashing_validated_bugs_count']}, "
        f"non_crashing={summary['unique_non_crashing_bugs_count']}, "
        f"unvalidated={summary['unique_unvalidated_bugs_count']}) -> {out_json}"
    )


if __name__ == "__main__":
    main()
