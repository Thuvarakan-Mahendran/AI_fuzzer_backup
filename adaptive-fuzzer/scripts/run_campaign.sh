#!/usr/bin/env bash
# =============================================================================
# run_campaign.sh – Unified Orchestrator for Adaptive Fuzzing Campaigns
#
# Aligned with IEEE DSN 2025:
#   "Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection
#    Using Reinforcement and Deep Learning"
#
# Features:
#   1. Starts PPO Mutation Scheduler daemon (ppo_daemon.py) on UNIX socket
#   2. Starts DL Seed Prioritization daemon (dl_daemon.py) on UNIX socket
#   3. Waits for IPC socket handshakes before launching AFL++
#   4. Binds AFL++ Custom Mutator (libmutator.so)
#   5. Launches AFL++ campaign with specified duration (default: 12h = 43200s)
#   6. Handles clean shutdown (SIGINT/SIGTERM) to stop daemons gracefully
#
# Usage:
#   ./scripts/run_campaign.sh <target> [duration_seconds] [output_dir]
#
# Examples:
#   ./scripts/run_campaign.sh base64 43200        # 12-hour LAVA-M base64 campaign
#   ./scripts/run_campaign.sh modbus 43200        # 12-hour Zephyr Modbus campaign
#   ./scripts/run_campaign.sh uart 60             # 1-minute test campaign
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RESEARCH_DIR="$(dirname "$PROJECT_DIR")"

# Target selection
TARGET="${1:-base64}"
DURATION="${2:-43200}"  # Default 12 hours (43,200s) per base paper Figure 4
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
OUT_DIR="${3:-${PROJECT_DIR}/fuzzing_out/campaign_${TARGET}_${RUN_ID}}"
CKPT_DIR="${OUT_DIR}/checkpoints"
METRICS_DIR="${OUT_DIR}/metrics"

# Socket paths
AI_SOCK="/tmp/afl_ai_bridge.sock"
DL_SOCK="/tmp/afl_dl_bridge.sock"

# Map target to binary, corpus, and arguments
case "$TARGET" in
    base64)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_base64"
        CORPUS="${PROJECT_DIR}/corpus/lava_base64"
        EXTRA_ARGS="-d @@"
        ;;
    md5sum)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_md5sum"
        CORPUS="${PROJECT_DIR}/corpus/lava_md5sum"
        EXTRA_ARGS="-c @@"
        ;;
    uniq)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_uniq"
        CORPUS="${PROJECT_DIR}/corpus/lava_uniq"
        EXTRA_ARGS="@@"
        ;;
    who)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_who"
        CORPUS="${PROJECT_DIR}/corpus/lava_who"
        EXTRA_ARGS="@@"
        ;;
    modbus)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_modbus_native"
        CORPUS="${PROJECT_DIR}/corpus/modbus_seeds"
        EXTRA_ARGS="@@"
        ;;
    uart)
        BINARY="${PROJECT_DIR}/build/native/fuzzer_uart_native"
        CORPUS="${PROJECT_DIR}/corpus/uart_seeds"
        EXTRA_ARGS="@@"
        ;;
    *)
        echo "[ERROR] Unknown target '$TARGET'."
        echo "Supported targets: base64, md5sum, uniq, who, modbus, uart"
        exit 1
        ;;
esac

# Pre-flight checks
if [ ! -x "$BINARY" ]; then
    echo "[ERROR] Binary not found or not executable: $BINARY"
    echo "Build the targets first with 'make native' or 'make lava'."
    exit 1
fi

if [ ! -d "$CORPUS" ]; then
    echo "[ERROR] Seed corpus directory missing: $CORPUS"
    exit 1
fi

MUTATOR_SO="${PROJECT_DIR}/c_mutator/libmutator.so"
if [ ! -f "$MUTATOR_SO" ]; then
    echo "[INFO] Compiling custom mutator library..."
    make -C "${PROJECT_DIR}/c_mutator"
fi

echo "============================================================================="
echo " Adaptive Fuzzing Campaign: ${TARGET^^}"
echo "============================================================================="
echo " Target Binary   : $BINARY"
echo " Seed Corpus     : $CORPUS"
echo " Duration        : ${DURATION}s ($(( DURATION / 3600 ))h $(( (DURATION % 3600) / 60 ))m)"
echo " Output Directory: $OUT_DIR"
echo " Mutator Library : $MUTATOR_SO"
echo "============================================================================="

# Clean stale sockets
rm -f "$AI_SOCK" "$DL_SOCK"

# PID tracking for clean teardown
PPO_PID=""
DL_PID=""

cleanup() {
    echo ""
    echo "[SHUTDOWN] Terminating adaptive learning daemons..."
    if [ -n "$PPO_PID" ] && kill -0 "$PPO_PID" 2>/dev/null; then
        kill -TERM "$PPO_PID" 2>/dev/null || true
        wait "$PPO_PID" 2>/dev/null || true
        echo "  [OK] PPO daemon stopped."
    fi
    if [ -n "$DL_PID" ] && kill -0 "$DL_PID" 2>/dev/null; then
        kill -TERM "$DL_PID" 2>/dev/null || true
        wait "$DL_PID" 2>/dev/null || true
        echo "  [OK] DL daemon stopped."
    fi
    rm -f "$AI_SOCK" "$DL_SOCK"
    echo "[SHUTDOWN] Clean exit."
}

trap cleanup EXIT INT TERM

# Prepare per-campaign directories before starting learning daemons (PPO-8 & PPO-11)
mkdir -p "$CKPT_DIR" "$METRICS_DIR" "${PROJECT_DIR}/logs"

PPO_EXTRA_ARGS=()
if [ -n "${PPO_LOAD_CHECKPOINT:-}" ]; then
    PPO_EXTRA_ARGS+=(--load-checkpoint "$PPO_LOAD_CHECKPOINT")
fi

# 1. Start PPO Daemon (Background)
echo "[1/4] Starting PPO Mutation Scheduler daemon..."
python3 "${RESEARCH_DIR}/ppo_scheduler/ppo_daemon.py" \
    --sock "$AI_SOCK" \
    --save-checkpoint "${CKPT_DIR}/ppo_final.pt" \
    --metrics-dir "${METRICS_DIR}" \
    "${PPO_EXTRA_ARGS[@]}" \
    > "${PROJECT_DIR}/logs/ppo_daemon_${TARGET}.log" 2>&1 &
PPO_PID=$!

# 2. Start DL Seed Optimizer Daemon (Background)
echo "[2/4] Starting DL Seed Prioritization daemon..."
python3 "${RESEARCH_DIR}/dl_seed_optimizer/dl_daemon.py" \
    --sock "$DL_SOCK" \
    > "${PROJECT_DIR}/logs/dl_daemon_${TARGET}.log" 2>&1 &
DL_PID=$!

# 3. Wait for IPC sockets to initialize
echo "[3/4] Waiting for IPC bridge sockets..."
MAX_WAIT=10
WAITED=0
while [ $WAITED -lt $MAX_WAIT ]; do
    if [ -S "$AI_SOCK" ] && [ -S "$DL_SOCK" ]; then
        break
    fi
    sleep 0.5
    WAITED=$(( WAITED + 1 ))
done

if [ ! -S "$AI_SOCK" ] || [ ! -S "$DL_SOCK" ]; then
    echo "[ERROR] Daemons failed to bind sockets within ${MAX_WAIT}s."
    echo "Check logs at ${PROJECT_DIR}/logs/ppo_daemon_${TARGET}.log and ${PROJECT_DIR}/logs/dl_daemon_${TARGET}.log"
    exit 1
fi
echo "  [OK] PPO daemon connected on $AI_SOCK (PID: $PPO_PID)"
echo "  [OK] DL daemon connected on $DL_SOCK (PID: $DL_PID)"

# 4. Configure AFL++ Environment
export AFL_CUSTOM_MUTATOR_LIBRARY="$MUTATOR_SO"
export AFL_CUSTOM_MUTATOR_ONLY=1
export AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1
export AFL_SKIP_CPUFREQ=1
export AFL_NO_AFFINITY=1

# Clear previous output directory if needed, or let AFL resume
mkdir -p "$(dirname "$OUT_DIR")"
mkdir -p "${PROJECT_DIR}/logs"

echo "[4/4] Launching AFL++ campaign..."
echo "Command: afl-fuzz -i '$CORPUS' -o '$OUT_DIR' -V '$DURATION' -- '$BINARY' $EXTRA_ARGS"
echo "-----------------------------------------------------------------------------"

# Run afl-fuzz
afl-fuzz -i "$CORPUS" -o "$OUT_DIR" -V "$DURATION" -- "$BINARY" $EXTRA_ARGS

echo "============================================================================="
echo " Campaign Completed: ${TARGET^^}"
echo " Results stored in: $OUT_DIR"
echo "============================================================================="
