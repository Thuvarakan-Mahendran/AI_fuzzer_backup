#!/usr/bin/env bash
# setup_host.sh — Formal AFL++ Host Environment Check / Setup / Restore (ENV-9)
#
# Modes:
#   --check   Inspect kernel.core_pattern and CPU scaling governors; exit 0 if ready, 1 otherwise.
#   --apply   Save original host state and configure core_pattern='core' + governor='performance' (requires root).
#   --restore Restore previously saved core_pattern and CPU governors (requires root).
#
# Flags:
#   --json               Print single-line JSON diagnostic summary.
#   --state-file PATH    Backup file path (default: /var/tmp/adaptive_fuzzer_host_state.json).

set -euo pipefail

MODE="check"
JSON_OUT=0
STATE_FILE="/var/tmp/adaptive_fuzzer_host_state.json"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            MODE="check"
            shift
            ;;
        --apply)
            MODE="apply"
            shift
            ;;
        --restore)
            MODE="restore"
            shift
            ;;
        --json)
            JSON_OUT=1
            shift
            ;;
        --state-file)
            STATE_FILE="${2:?Missing path after --state-file}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,14p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

inspect_host_json() {
    python3 - <<'PY'
import glob, json, os

core_pattern = ""
if os.path.exists("/proc/sys/kernel/core_pattern"):
    with open("/proc/sys/kernel/core_pattern", "r", encoding="utf-8", errors="replace") as f:
        core_pattern = f.read().strip()

gov_files = sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"))
governors = {}
for p in gov_files:
    cpu = p.split("/")[-3]
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            governors[cpu] = f.read().strip()
    except OSError as e:
        governors[cpu] = f"unreadable:{e.errno}"

core_ok = bool(core_pattern) and not core_pattern.startswith("|")
non_perf = sorted({c: g for c, g in governors.items() if g != "performance"}.items())
# If cpufreq is exposed, require every readable CPU to be 'performance'
gov_ok = (len(governors) == 0) or (len(non_perf) == 0)
host_ready = core_ok and gov_ok

print(json.dumps({
    "core_pattern": core_pattern,
    "core_pattern_ok": core_ok,
    "cpufreq_count": len(governors),
    "governors_unique": sorted(set(governors.values())),
    "governors_ok": gov_ok,
    "non_performance_cpus": [c for c, _ in non_perf],
    "host_ready": host_ready,
}))
PY
}

if [[ "$MODE" == "check" ]]; then
    INFO_JSON="$(inspect_host_json)"
    READY="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["host_ready"] else "0")' "$INFO_JSON")"
    if [[ "$JSON_OUT" -eq 1 ]]; then
        echo "$INFO_JSON"
    else
        python3 - <<'PY' "$INFO_JSON"
import json, sys
d = json.loads(sys.argv[1])
print(f"[setup_host] core_pattern      : {d['core_pattern']!r} (ok={d['core_pattern_ok']})")
print(f"[setup_host] cpufreq governors : {d['governors_unique']} across {d['cpufreq_count']} CPUs (ok={d['governors_ok']})")
print(f"[setup_host] host_ready        : {d['host_ready']}")
if not d["host_ready"]:
    print("[setup_host] Host is NOT configured for formal AFL++ benchmarking.")
    print("[setup_host] Fix formally via: sudo bash adaptive-fuzzer/scripts/setup_host.sh --apply")
    print("[setup_host] Or for unprivileged dev smoke tests only, pass --dev-allow-host-bypasses to run_campaign.sh")
PY
    fi
    [[ "$READY" == "1" ]] && exit 0 || exit 1
fi

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    echo "[setup_host] ERROR: --${MODE} requires root privileges (use sudo)." >&2
    exit 1
fi

if [[ "$MODE" == "apply" ]]; then
    python3 - <<'PY' "$STATE_FILE"
import glob, json, os, sys

state_file = sys.argv[1]
if not os.path.exists(state_file):
    core_orig = ""
    if os.path.exists("/proc/sys/kernel/core_pattern"):
        with open("/proc/sys/kernel/core_pattern", "r", encoding="utf-8", errors="replace") as f:
            core_orig = f.read().rstrip("\n")
    govs_orig = {}
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")):
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                govs_orig[p] = f.read().strip()
        except OSError:
            pass
    os.makedirs(os.path.dirname(os.path.abspath(state_file)), exist_ok=True)
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump({"core_pattern": core_orig, "governors": govs_orig}, f, indent=2)
    print(f"[setup_host] Saved original host state to {state_file}")

with open("/proc/sys/kernel/core_pattern", "w", encoding="utf-8") as f:
    f.write("core\n")

changed = 0
for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")):
    try:
        with open(p, "w", encoding="utf-8") as f:
            f.write("performance\n")
        changed += 1
    except OSError as e:
        print(f"[setup_host] Warning: failed updating {p}: {e}", file=sys.stderr)

print(f"[setup_host] Applied kernel.core_pattern='core' and set {changed} CPUs to 'performance'.")
PY
    INFO_JSON="$(inspect_host_json)"
    [[ "$JSON_OUT" -eq 1 ]] && echo "$INFO_JSON" || echo "[setup_host] Verify: $INFO_JSON"
    exit 0
fi

if [[ "$MODE" == "restore" ]]; then
    if [[ ! -f "$STATE_FILE" ]]; then
        echo "[setup_host] ERROR: Backup state file not found: $STATE_FILE" >&2
        exit 1
    fi
    python3 - <<'PY' "$STATE_FILE"
import json, sys

state_file = sys.argv[1]
with open(state_file, "r", encoding="utf-8") as f:
    saved = json.load(f)

core_orig = saved.get("core_pattern", "")
if core_orig:
    with open("/proc/sys/kernel/core_pattern", "w", encoding="utf-8") as f:
        f.write(core_orig + "\n")

restored = 0
for p, val in saved.get("governors", {}).items():
    try:
        with open(p, "w", encoding="utf-8") as f:
            f.write(val + "\n")
        restored += 1
    except OSError as e:
        print(f"[setup_host] Warning: failed restoring {p}: {e}", file=sys.stderr)

print(f"[setup_host] Restored kernel.core_pattern={core_orig!r} and {restored} CPU governors.")
PY
    exit 0
fi
