#!/usr/bin/env bash
# =============================================================================
# scripts/env.sh – Environment setup for ad-hoc manual AFL++ runs with custom mutator.
#
# Usage:
#   source adaptive-fuzzer/scripts/env.sh
#
# Notes:
#   - Host bypasses (AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES / AFL_SKIP_CPUFREQ)
#     are intentionally NOT exported here so formal evaluations follow ENV-9
#     via `sudo bash scripts/setup_host.sh --apply`.
#   - Set MUTATOR_MAX_SIZE_BYTES (default 1048576; e.g. 640 for UART, 256 for Modbus)
#     to match `afl-fuzz -G <bytes>` (ENV-10).
# =============================================================================

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PROJECT_DIR="$(dirname "$_SCRIPT_DIR")"
_RESEARCH_DIR="$(dirname "$_PROJECT_DIR")"

# Required: point AFL++ at our custom mutator shared library
export AFL_CUSTOM_MUTATOR_LIBRARY="${_PROJECT_DIR}/c_mutator/libmutator.so"
export AFL_CUSTOM_MUTATOR_ONLY=1

# Optional AFL++ UI & log verbosity flags
export AFL_NO_UI=1
export AFL_QUIET=1

# Schema v3 & ENV-10 mutator configuration defaults
export MUTATOR_MAX_SIZE_BYTES="${MUTATOR_MAX_SIZE_BYTES:-1048576}"
export FUZZ_REWARD_MODE="${FUZZ_REWARD_MODE:-crash_only}"

# IPC socket paths (non-AFL_ prefix avoids unknown-env warnings)
export AI_BRIDGE_SOCK="${AI_BRIDGE_SOCK:-/tmp/afl_ai_bridge.sock}"
export DL_BRIDGE_SOCK="${DL_BRIDGE_SOCK:-/tmp/afl_dl_bridge.sock}"

echo "[env.sh] AFL_CUSTOM_MUTATOR_LIBRARY=${AFL_CUSTOM_MUTATOR_LIBRARY}"
echo "[env.sh] AFLplusplus binary: ${_RESEARCH_DIR}/AFLplusplus/afl-fuzz"
echo "[env.sh] MUTATOR_MAX_SIZE_BYTES=${MUTATOR_MAX_SIZE_BYTES} FUZZ_REWARD_MODE=${FUZZ_REWARD_MODE}"
