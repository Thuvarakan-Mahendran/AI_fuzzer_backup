# Adaptive Fuzzing Framework: Environment (`ENV*`) Issues & Infrastructure Review

> **Reference Context:** Khan, Pashiourtides, Marnerides, *"Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning"*, IEEE DSC 2025 (referred to herein as the "base paper" or "Alg. 1").  
> **Evaluation Scope:** All environment, compilation, campaign orchestration, benchmarking, target instrumentation, and runtime execution issues designated under the `ENV*` category.  
> **Primary Source Files Audited:**
> - Orchestration & Environment: [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh), [`env.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/env.sh)
> - Build System: [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile)
> - Mutator & IPC Core: [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h), [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c), [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c), [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h), [`operators.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.h), [`operators.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.c), [`protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h), [`socket_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c)
> - PPO Telemetry & Plotting: [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py), [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py)
> - Target Implementations: [`base64.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe/src/base64.c), [`md5sum.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/md5sum/coreutils-8.24-lava-safe/src/md5sum.c), [`uniq.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/uniq/coreutils-8.24-lava-safe/src/uniq.c), [`who.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c), [`harness_modbus.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/harness_modbus.c), [`harness_uart.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/harness_uart.c)
>
> **Status Notice (Rev. 5 Alignment — Post-DL & Post-PPO Codebase Audit):** All reinforcement and deep learning defects across `REW*`, `DL*` (`DL-1`..`DL-14`), and `PPO*` (`PPO-1`..`PPO-12`, `DOC-1`) have now been **resolved and verified in the codebase** (`test_agg` **11/11** passing, IPC check **5000/5000** passing, PPO unit tests **62/62** passing, and DL seed optimizer suites passing).  
> A fresh source-level audit of `ENV-1` through `ENV-10` confirms:
> - **0 of 10 `ENV*` issues are completely closed**, because target instrumentation, operator bit-width, build staging, QEMU orchestration, and buffer sizing were outside the DL/PPO scope.
> - **3 issues (`ENV-1`, `ENV-3`, `ENV-4`) were partially mitigated/resolved** by DL & PPO changes:
>   - `ENV-1`: The 100 ms IPC timeout & stream-shift bug is **resolved** (`PPO_IPC_TIMEOUT_MS = 10000` + `EAGAIN` disconnect safety), though per-execution synchronous Python IPC throughput overhead remains **Open**.
>   - `ENV-3`: End-to-end crash reward & telemetry plumbing across C, PPO (`MSG_MUT_REQ.found_crash`), and DL (`MSG_DL_REWARD.found_crash` + terminal `done=True`) is **resolved**, though unpatched LAVA-M `lava_get()` exit-0 behavior and missing bug-ID harvesting remain **Open**.
>   - `ENV-4`: **Figure 5 PPO loss convergence CSV logging & plotting (`plot_metrics.py`), 1,280-step operator outcome JSONL, and timestamped campaign directories are now RESOLVED**, while Figure 4/6 coverage, TTE, LAVA bug counting, and multi-trial statistical tooling remain **Open**.
> - **7 issues (`ENV-2`, `ENV-5`, `ENV-6`, `ENV-7`, `ENV-8`, `ENV-9`, `ENV-10`) remain completely Open** and constitute the final blockers before full campaign benchmarking.

---

## 1. Executive Summary & Impact Matrix

The environment and campaign infrastructure represent the bridge between the stabilized learning models (synchronous on-policy PPO scheduler and calibrated-trace DQN seed prioritizer) and the real target binaries. Auditing the live repository after the DL and PPO fixes confirms **10 environment issues (`ENV-1` through `ENV-10`)**, of which **3 are Partially Mitigated/Resolved** and **7 remain Fully Open**.

```mermaid
flowchart TD
    subgraph STABILIZED_RL_DL["Stabilized RL & DL Core (Rev. 4/5 Verified)"]
        RL_OK["Rewards, Calibrated Traces (DL-3..12), Synchronous PPO (PPO-1..12, DOC-1), and Fig. 5 CSV/Plotter Verified"]
    end

    subgraph CRITICAL_BLOCKERS["Critical Open Environment Blockers"]
        ENV10["ENV-10 (Open): 256-Byte Global Cap in mutator.h truncates who, uniq, md5sum, uart, and large base64 inputs"]
        ENV3["ENV-3 (Partial - Oracle Open): Mutator/RL crash plumbing fixed, but non-faulting LAVA bugs exit(0) & who.c is #if 0"]
        ENV2["ENV-2 (Open): AFL_CUSTOM_MUTATOR_ONLY=1 with 14 single-edit ops; no 32-bit magic values or random control flag"]
        ENV1["ENV-1 (Partial - Latency Open): 10s timeout fixed desync, but per-exec Python IPC still caps native speed at ~600-1k execs/s"]
    end

    subgraph INFRA_GAPS["Infrastructure & Campaign Gaps"]
        ENV4["ENV-4 (Partial - Fig. 5 Fixed): Fig. 5 PPO loss plotter done; missing Fig. 4/6 coverage, TTE, bug harvester & 5-trial runner"]
        ENV5["ENV-5 (Open): run_campaign.sh launches native x86_64 only; lacks QEMU -Q ARM/RISC-V orchestration"]
        ENV6["ENV-6 (Open): fuzzer_md5sum, fuzzer_uniq, fuzzer_who & build/riscv/ still unbuilt"]
    end

    subgraph APPROXIMATIONS["Methodological & Host Approximations"]
        ENV7["ENV-7 (Open): QEMU 5.2.50 vs 7.2; Linux-user ARMv7-A/rv64 vs Cortex-M3/rv32"]
        ENV8["ENV-8 (Open): ASAN enabled on native modbus/uart only; absent on static ARM/RISC-V & LAVA"]
        ENV9["ENV-9 (Open): AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 & AFL_SKIP_CPUFREQ=1 active"]
    end

    STABILIZED_RL_DL --> CRITICAL_BLOCKERS
    CRITICAL_BLOCKERS --> FAIL["Full Paper Reproduction Still Blocked Until ENV Fixes"]
    INFRA_GAPS --> FAIL
```

### Comprehensive `ENV*` Register (Post-DL & Post-PPO Codebase Audit)

| Issue ID | Severity | Status (Rev. 5 Audit) | Area | Current Codebase State | Impact on Main Research Goal |
|---|---|---|---|---|---|
| **ENV-1** | **High** 🧪 | **Partially Mitigated (Open)** | Execution / Throughput | 100 ms timeout hazard **fixed** (`PPO_IPC_TIMEOUT_MS=10000` + `EAGAIN` close); synchronous `283 B` IPC + sync 128-step PPO update still runs per exec | Eliminates timeout fallback/desync, but native fuzzing remains capped at ~600–1k execs/s vs. 4k–39k execs/s native AFL++ |
| **ENV-2** | **High** | **Open** | Mutation Engine | `AFL_CUSTOM_MUTATOR_ONLY=1` with frozen 14 single-edit ops in [`operators.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.c); no 32-bit ops, dictionary, cmplog, or `--baseline random` flag | Cannot solve LAVA-M 4-byte magic gates (`0x6c617564`) via single-byte edits; lacks automated random-policy control arm |
| **ENV-3** | **High** 🧪 | **Partially Mitigated (Open)** | Target Instrumentation | C/PPO/DL crash plumbing **fixed** (`found_crash` in `MSG_MUT_REQ` & `MSG_DL_REWARD`); LAVA `lava_get()` still lacks `raise(SIGSEGV)` (`who.c` `#if 0`) & no replay harvester | Non-faulting LAVA triggers (e.g., `base64` bug 235) exit with status `0` (`saved_crashes` stays `0`, crash reward silent); Table II bug IDs uncounted |
| **ENV-4** | **High** | **Partially Resolved (Open)** | Evaluation & Metrics | **Fig. 5 PPO CSV logging & [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py) + timestamped `OUT_DIR` implemented**; still no script for Fig. 4/6 coverage %, TTE, bug IDs, or $\ge 5$ trials | Fig. 5 & operator telemetry ready, but Table II/IV bug/TTE metrics and Fig. 4 coverage curves still lack automated evaluators |
| **ENV-5** | **Medium** | **Open** | Campaign Runner | [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L45-L81) still hardcodes `build/native/fuzzer_*` and native `afl-fuzz` | Embedded ARM and RISC-V QEMU campaigns cannot be launched via the unified orchestrator |
| **ENV-6** | **Medium** | **Open** | Build System | `build/native/` still has only `fuzzer_base64`, `fuzzer_modbus_native`, `fuzzer_uart_native`; `md5sum`, `uniq`, `who`, and `build/riscv/` remain missing | `run_campaign.sh` fails pre-flight binary checks on 3 of the 4 LAVA-M benchmarks and all RISC-V targets |
| **ENV-7** | **Low** | **Open** | Toolchain / Arch | `afl-qemu-trace` binaries are QEMU `5.2.50` (vs. 7.2); `arm-linux-gnueabihf-gcc` & `riscv64-linux-gnu-gcc` static user-mode builds | Architectural approximation vs. paper's QEMU 7.2 / Cortex-M3 description; requires explicit documentation |
| **ENV-8** | **Low** | **Open** | Oracle Asymmetry | [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L42-L75) enables `-fsanitize=address` on native `modbus`/`uart`, but omits ASAN and hard assertions on static ARM/RISC-V | Memory errors caught immediately on native `modbus`/`uart` silently pass on ARM/RISC-V QEMU |
| **ENV-9** | **Low** | **Open** | AFL++ Configuration | `AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1` and `AFL_SKIP_CPUFREQ=1` remain exported in [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L185-L187) and [`env.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/env.sh#L41-L42) | Risks missed crash signals if kernel `core_pattern` pipes to `apport` and adds CPU scaling variance |
| **ENV-10** | **High** 🧪 | **Open** | Mutator Buffer | `#define MUTATOR_MAX_SIZE 256` in [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L23) still clamps all inputs/outputs to 256 B in [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L311-L329) | Truncates canonical seeds for `who` (31,872 B), `uniq` (6,972 B), `md5sum` (915 B), `uart` (640 B), and >256 B `base64` inputs |

---

## 2. Deep Technical Breakdown of All Ten Issues (Updated Post-DL & Post-PPO)

---

### 2.1 ENV-1: Synchronous Python IPC Round-Trip Latency and Throughput Bottleneck (PARTIALLY MITIGATED — CORE BOTTLENECK OPEN)

#### Current Code Locations
- Mutator timeout constant: [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L25-L28) (`#define PPO_IPC_TIMEOUT_MS 10000`)
- Mutator IPC round-trip: [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L85-L96) (`select_next_action()`) and client init [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L136-L155)
- C socket timeout/desync safety: [`socket_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L151-L178)
- PPO synchronous handler & rollout update: [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L379-L539)

```c
/* mutator.c: select_next_action() lines 86-96 */
if (ipc_client_is_connected(state->ipc)) {
    struct mut_response_msg resp;
    memset(&resp, 0, sizeof(resp));

    if (ipc_client_send_mut_req(state->ipc, &req) &&
        ipc_client_recv_mut_resp(state->ipc, &resp)) {
        if (resp.action < TOTAL_OPERATORS) {
            return resp.action;
        }
    }
}
```

#### Post-DL & PPO Audit Findings
1. **Resolved Sub-Issue (100 ms Timeout & Stream Desynchronization Eliminated):** Previously, `mutator.c` initialized the PPO socket with a `100 ms` `SO_RCVTIMEO`, which collided with ~95–150 ms PPO gradient updates and risked leaving unread `MSG_MUT_RESP` bytes in the socket buffer. During the `PPO-5/6` fix, `PPO_IPC_TIMEOUT_MS` was raised to `10000` ms (10s, configurable via `AFL_PPO_TIMEOUT_MS`) and `ipc_client_recv_mut_resp()` in [`socket_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L151-L178) now closes the socket on `EAGAIN`/`EWOULDBLOCK` to prevent off-by-one response shifts.
2. **DL IPC Overhead Properly Amortized (`DL-3`/`DL-5`/`DL-12`):** Seed trace scoring (`MSG_TRACE_SUBMIT` $\to$ `MSG_TRACE_SCORE` in [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L243-L271)) executes only on queue switches (`afl_custom_queue_get()`), while per-execution `MSG_DL_REWARD` ([`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L69-L78)) is a non-blocking one-way `send()`.
3. **Remaining Open Bottleneck (Per-Execution Synchronous PPO IPC):** For **every fuzz execution**, AFL++ still sends a `283`-byte `MSG_MUT_REQ` (`protocol.h` lines 138–155) to `ppo_daemon.py`, waits for Python state normalization + PyTorch Actor/Critic inference (~0.7–1.0 ms/exec), and pauses ~150 ms synchronously every $N=128$ executions (`~1.17 ms/exec` amortized) during `agent.update()`.
   - Native targets (`base64` at ~4,400 execs/s; persistent `modbus_native` at ~39,000 execs/s) remain bottlenecked at **~600–1,000 execs/s** (a 4×–40× slowdown).
   - Shared-memory / in-process C policy inference (`libmutator.so` evaluating Actor MLP weights directly) has **not** been implemented yet.

---

### 2.2 ENV-2: Operator Pool Capability Gap & `AFL_CUSTOM_MUTATOR_ONLY=1` (OPEN)

#### Current Code Locations
- Mode configuration: [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L184) and [`env.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/env.sh#L29)
- Operator definitions: [`operators.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.h#L22-L38) and [`operators.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.c#L53-L166)

```bash
# run_campaign.sh line 184
export AFL_CUSTOM_MUTATOR_ONLY=1
```

#### Post-DL & PPO Audit Findings
- **Unchanged & Still Open:** While `PPO-12` unified Python's `DEFAULT_ACTION_DIM = 14` with `TOTAL_OPERATORS = 14`, the C operator pool in [`operators.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.c#L62-L165) remains restricted to 14 single-edit primitives (1/2/4-bit flips, 1/2/4-byte XOR `0xFF`, 8/16-bit $\pm 1$ arithmetic, 8-bit interesting values, random block delete, 1-byte random insert, and cross-seed tail splice).
- **Measured Impact:**
  1. **LAVA-M 4-Byte Magic Gates Unreachable:** `AFL_CUSTOM_MUTATOR_ONLY=1` disables AFL++ havoc, deterministic stages, dictionaries, and `cmplog`. Without 32-bit arithmetic/interesting ops, dictionary tokens, or stacked edits, solving 4-byte LAVA checks (`0x6c617564 == lava_get(...)`) via independent random single edits has probability $(1/256)^4 \approx 2.33 \times 10^{-10}$.
  2. **Missing Explicit Random Baseline Flag:** [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh) still has no `--baseline random` / `--no-daemon` option to run an automated A/B control arm using `fallback_action()` over the identical 14 operators.

---

### 2.3 ENV-3: LAVA-M Bug Instrumentation Oracle Disconnect (PARTIALLY MITIGATED — TARGET ORACLE OPEN)

#### Current Code Locations
- LAVA bug trigger definitions:
  - [`base64.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe/src/base64.c#L11-L20)
  - [`md5sum.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/md5sum/coreutils-8.24-lava-safe/src/md5sum.c#L8-L18)
  - [`uniq.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/uniq/coreutils-8.24-lava-safe/src/uniq.c#L8-L19)
  - [`who.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c#L7-L20)
- Verified Mutator/PPO/DL crash plumbing: [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L89-L135), [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L296-L298), and [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L69-L78)

```c
/* base64.c lines 11-20 (identical non-signaling pattern in md5sum.c and uniq.c) */
unsigned int lava_get(unsigned int bug_num) {
    if (0x6c617661 - bug_num == lava_val[bug_num] ||
        SWAP_UINT32(0x6c617661 - bug_num) == lava_val[bug_num]) {
        dprintf(1, "Successfully triggered bug %d, crashing now!\n", bug_num);
    }
    return lava_val[bug_num];  /* Returns cleanly — no raise(SIGSEGV) */
}

/* who.c lines 7-20: trigger message block is #if 0 disabled! */
unsigned int lava_get(unsigned int bug_num) {
#if 0
    if (0x6c617661 - bug_num == lava_val[bug_num] || ...) {
        printf("Successfully triggered bug %d, crashing now!\n", bug_num);
        exit(0);
    }
#endif
    return lava_val[bug_num];
}
```

#### Post-DL & PPO Audit Findings
1. **Resolved Sub-Issue (Mutator, PPO & DL Crash Plumbing Complete):** Following `REW-4`, `DL-4`/`DL-7`, and `PPO-9`, whenever AFL++ actually increments `afl->saved_crashes`, [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L89-L135) sets `last_found_crash = 1u`, adds `+10.0f` to the PPO reward, transmits `found_crash` inside `MSG_MUT_REQ` (`ppo_action_monitoring.jsonl` per-operator crash rates), and sends `MSG_DL_REWARD.found_crash = 1u` to `dl_daemon.py` (`done = True` terminal DQN target).
2. **Remaining Open Defect (Inconsistent/Silent LAVA Target Crash Oracle):**
   - Empirical testing of `build/native/fuzzer_base64` against upstream `lava_corpus/LAVA-M/base64` validated inputs confirms that while pointer-offset LAVA injections (e.g., `bug 1`, `bug 222`) fault downstream with `SIGSEGV` (`rc=139`), **non-faulting value/arithmetic LAVA bugs (e.g., `bug 235`) print `"Successfully triggered bug 235, crashing now!"` four times and exit cleanly with `rc=0`**.
   - For all `rc=0` LAVA triggers, AFL++ `saved_crashes` never increments, crashing inputs are not saved to `crashes/`, and neither PPO nor DL receives the `+10.0` crash reward.
   - Furthermore, in [`who.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c#L8-L18), the `"Successfully triggered bug %d"` banner inside `lava_get()` is `#if 0` compiled out, and no `harvest_lava_bugs.py` script exists in `adaptive-fuzzer/scripts/` to count unique LAVA bug IDs for Table II.

---

### 2.4 ENV-4: Absence of Automated Evaluation & Benchmark Tooling (PARTIALLY RESOLVED — CAMPAIGN SUITE OPEN)

#### Current Code Locations
- Implemented PPO telemetry & plotting: [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L106-L300), [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py), [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L35-L39)
- Campaign scripts directory: `adaptive-fuzzer/scripts/` (contains only `env.sh`, `run_campaign.sh`, `run_mock_daemon.py`, `run_ppo_daemon.sh`)

#### Post-DL & PPO Audit Matrix vs. Base Paper Metrics

| Metric in Base Paper | Required Data Source | Post-DL & Post-PPO State in Repository |
|---|---|---|
| **Code Coverage % (Figure 4)** | Cumulative bitmap edges over 12 hours from `plot_data` or `fuzzer_stats` | ❌ **Open:** No parser/plotter script or static target edge denominator (`total_edges`) |
| **Bugs Detected (Table II & IV)** | Unique LAVA bug IDs and Zephyr assertion crashes | ❌ **Open:** No replay harvester script (`harvest_lava_bugs.py`) |
| **Mutation Efficiency** | Campaign-wide ratio of coverage-expanding execs to total execs | 🟡 **Partial:** Windowed per-operator `coverage_gain_per_exec` logged in `ppo_action_monitoring.jsonl` (`PPO-9`), but no campaign-level aggregator vs. stock AFL++ |
| **Time-To-Exploit (TTE)** | Elapsed seconds until each unique bug/crash is first triggered | ❌ **Open:** No parser for crash timestamps (`id:...,time:...`) or `plot_data` |
| **PPO Loss Convergence (Figure 5)** | Clipped surrogate loss, value loss, entropy & KL vs. epochs | ✔️ **RESOLVED (`PPO-8`):** `PPOMetricsRecorder` writes `ppo_epoch_metrics.csv` & `ppo_rollout_metrics.csv`, and [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py) generates Figure 5 plots |
| **Statistical Validity (§IV-G)** | $\ge 5$ independent repeated trials with confidence intervals | 🟡 **Partial:** [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L35-L39) now uses non-colliding timestamped `OUT_DIR`s (`campaign_${TARGET}_${RUN_ID}`), but lacks a multi-trial runner & CI/IQR aggregator |

---

### 2.5 ENV-5: Campaign Orchestrator Native-Only Limitation (OPEN)

#### Current Code Location
[`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L45-L81) and [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L198)

```bash
# run_campaign.sh lines 45-75 (still native-only)
case "$TARGET" in
    base64) BINARY="${PROJECT_DIR}/build/native/fuzzer_base64" ;;
    ...
    modbus) BINARY="${PROJECT_DIR}/build/native/fuzzer_modbus_native" ;;
    uart)   BINARY="${PROJECT_DIR}/build/native/fuzzer_uart_native" ;;
esac
...
# line 198: Standard native execution only
afl-fuzz -i "$CORPUS" -o "$OUT_DIR" -V "$DURATION" -- "$BINARY" $EXTRA_ARGS
```

#### Post-DL & PPO Audit Findings
- **Still Open:** Although [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh) was updated during `PPO-8`/`PPO-11` to manage checkpoints and metrics directories, it still lacks an architecture selector (`native` / `arm` / `riscv`), `-Q` QEMU mode invocation, `AFL_PATH` configuration (`build/qemu_arm_bin` / `build/qemu_riscv_bin`), and `AFL_QEMU_PERSISTENT_*` environment variables.

---

### 2.6 ENV-6: Missing Target Build Artifacts (OPEN)

#### Current Code Location
- Directory audit of `adaptive-fuzzer/build/`:
  - `build/native/`: contains `fuzzer_base64`, `fuzzer_modbus_native`, `fuzzer_uart_native` — **still missing `fuzzer_md5sum`, `fuzzer_uniq`, `fuzzer_who`**.
  - `build/arm/`: contains `fuzzer_modbus_arm`, `fuzzer_uart_arm`.
  - `build/riscv/`: **directory still does not exist** (`fuzzer_modbus_riscv` and `fuzzer_uart_riscv` unbuilt, although `build/qemu_riscv_bin/afl-qemu-trace` is present).

#### Post-DL & PPO Audit Findings
- **Still Open:** Build rules exist in [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L96-L107) (`make riscv`) and [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L219-L305) (`make lava`), but the artifacts have not yet been built and staged under `adaptive-fuzzer/build/`, causing `run_campaign.sh` pre-flight checks (`lines 84–88`) to abort on `md5sum`, `uniq`, and `who`.

---

### 2.7 ENV-7: Emulation Toolchain and Architecture Approximations (OPEN)

#### Post-DL & PPO Audit Findings
- **Unchanged Architectural Approximations:**
  1. **QEMU Version:** Both `build/qemu_arm_bin/afl-qemu-trace --version` and `build/qemu_riscv_bin/afl-qemu-trace --version` report **`QEMU 5.2.50 (v5.0.0-8771-ga1321713c7-dirty)`** vs. QEMU 7.2 in the base paper.
  2. **ARM Profile:** [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L71-L95) compiles static Linux user-mode ARMv7-A binaries (`arm-linux-gnueabihf-gcc -O2 -static`) rather than baremetal Cortex-M3 Thumb-2 firmware.
  3. **RISC-V Profile:** [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L72-L107) targets 64-bit Linux user-mode `riscv64-linux-gnu-gcc` rather than 32-bit embedded `rv32`.

---

### 2.8 ENV-8: Cross-Architecture Sanitizer Asymmetry (OPEN)

#### Current Code Locations
- Build flags: [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L42-L44), [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L73-L75), and [`Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L202-L203)
- Target harnesses: [`harness_modbus.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/harness_modbus.c#L92-L105) and [`harness_uart.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/harness_uart.c#L65-L85)

#### Post-DL & PPO Audit Findings
- **Still Open:**
  - Tier A native `modbus` and `uart` builds enable `-fsanitize=address`, whereas Tier B cross-compiled ARM/RISC-V builds (`CROSS_CFLAGS := -O2 -static -g ...`) and native LAVA-M builds (`LAVA_CFLAGS := -g -O2 ...`) omit ASAN.
  - Neither [`harness_modbus.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/harness_modbus.c#L92-L105) (invariant assertions commented out) nor [`harness_uart.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/harness_uart.c#L77-L84) (logs `LOG_WRN` instead of `abort()`) enforces architecture-independent explicit crash assertions, preserving crash-oracle asymmetry between native x86_64 and QEMU ARM/RISC-V.

---

### 2.9 ENV-9: Misconfiguration Suppression Environment Flags (OPEN)

#### Current Code Locations
[`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L185-L187) and [`env.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/env.sh#L41-L42)

```bash
export AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1
export AFL_SKIP_CPUFREQ=1
export AFL_NO_AFFINITY=1
```

#### Post-DL & PPO Audit Findings
- **Still Open:** Both scripts still unconditionally bypass AFL++'s `/proc/sys/kernel/core_pattern` and CPU governor checks, and no `setup_host.sh` helper script exists yet in `adaptive-fuzzer/scripts/`.

---

### 2.10 ENV-10: Global 256-Byte Input/Output Truncation Cap (OPEN)

#### Current Code Locations
- Header definition: [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L23) (`#define MUTATOR_MAX_SIZE 256`)
- State init & fuzzing clamp: [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L122) and [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L311-L329)

```c
/* mutator.h line 23 */
#define MUTATOR_MAX_SIZE 256

/* mutator.c: afl_custom_fuzz() lines 311-329 */
size_t cur_len = (buf_size > data->max_size) ? data->max_size : buf_size;
memcpy(data->out_buf, buf, cur_len);
...
size_t effective_max = (max_size < data->max_size) ? max_size : data->max_size;
size_t mutated_len   = mutate_apply(chosen_op,
                                    data->out_buf, cur_len,
                                    add_buf, add_buf_size,
                                    effective_max);
```

#### Physical Inspection of Canonical Seeds & Trigger Inputs
Auditing [`adaptive-fuzzer/corpus/`](file:///home/captainalan2/Research/adaptive-fuzzer/corpus/) and upstream `lava_corpus/LAVA-M/` confirms severe ongoing truncation:

| Benchmark Target | Seed / Input File | Actual Size | Clamped Size in Mutator | Truncation Impact |
|---|---|---|---|---|
| **`who`** | `lava_who/utmp.clean` | **31,872 bytes** | **256 bytes** | **-99.2% (< 1 `struct utmp` of 384 B; main loop executes 0 times!)** |
| **`uniq`** | `lava_uniq/seed.txt` | **6,972 bytes** | **256 bytes** | **-96.3%** |
| **`md5sum`** | `lava_md5sum/seed.txt` | **915 bytes** | **256 bytes** | **-72.0%** |
| **`uart`** | `uart_seeds/stream_640b.bin` (& `512b`) | **640 bytes** | **256 bytes** | **-60.0% (clips `HARNESS_BUF_SIZE = 640` path)** |
| **`base64`** | `lava_base64/seed.txt` / upstream `utmp-fuzzed-*.b64` | 175 B / **43,056 B** | 175 B / **256 B** | Initial seed intact, but >256 B queue growth & upstream LAVA triggers clamped |
| **`modbus`** | `modbus_seeds/*.bin` | 8–13 bytes | 8–13 bytes | 0% (Matches 256 B Modbus RTU frame limit, though blocks `HARNESS_BUF_SIZE = 512` oversize tests) |

---

## 3. Concrete Implementation Solutions for Remaining `ENV*` Issues

---

### 3.1 Solution for ENV-10: Dynamic Per-Target Size Cap

#### In [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L23):
Replace the hardcoded 256-byte constant with a sensible default and dynamic sizing:
```c
/* Default max buffer size: 1 MB (matches standard AFL++ MAX_FILE) */
#define MUTATOR_DEFAULT_MAX_SIZE (1024 * 1024)
```

#### In [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L121-L129):
Read target size limits dynamically in `afl_custom_init()` via environment variable `AFL_CUSTOM_MUTATOR_MAX_SIZE`:
```c
mutator_state_t *afl_custom_init(afl_state_t *afl, unsigned int seed)
{
    ...
    state->afl = afl;

    /* Check for explicit target size override */
    const char *max_sz_env = getenv("AFL_CUSTOM_MUTATOR_MAX_SIZE");
    if (max_sz_env && atoi(max_sz_env) > 0) {
        state->max_size = (size_t)atoi(max_sz_env);
    } else {
        /* Default to 1 MB so who/uniq/md5sum/uart/base64 are never truncated */
        state->max_size = MUTATOR_DEFAULT_MAX_SIZE;
    }

    state->out_buf = (uint8_t *)malloc(state->max_size);
    ...
}
```
In [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh), set `AFL_CUSTOM_MUTATOR_MAX_SIZE=256` (or `512` to match `HARNESS_BUF_SIZE`) only for `modbus`, while allowing `who`, `uniq`, `md5sum`, `uart`, and `base64` to operate with full native buffer sizes.

---

### 3.2 Solution for ENV-3: LAVA Bug Signal Oracle Patch & ID Harvester

#### 1. Signal Patch for LAVA Bug Triggers (Including Enabling `who.c`)
In [`base64.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe/src/base64.c#L11-L20), [`md5sum.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/md5sum/coreutils-8.24-lava-safe/src/md5sum.c#L8-L18), [`uniq.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/uniq/coreutils-8.24-lava-safe/src/uniq.c#L8-L19), and [`who.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c#L7-L20) (removing `#if 0` and `exit(0)` in `who.c`):
```c
#include <signal.h>

unsigned int lava_get(unsigned int bug_num) {
    if (0x6c617661 - bug_num == lava_val[bug_num] ||
        SWAP_UINT32(0x6c617661 - bug_num) == lava_val[bug_num]) {
        dprintf(1, "Successfully triggered bug %d, crashing now!\n", bug_num);
        raise(SIGSEGV); /* Raise real POSIX signal so AFL++ registers saved_crashes++ */
    }
    return lava_val[bug_num];
}
```
*Direct Connection to Verified `REW-4`, `DL-7`, and `PPO-9` Fixes:* With `raise(SIGSEGV)` added, even non-pointer LAVA triggers (such as `base64` bug 235) increment AFL++'s `saved_crashes`. The already-verified crash plumbing in [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L89-L135) and [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L69-L78) will immediately award `+10.0` to PPO, record per-operator crash rates in `ppo_action_monitoring.jsonl`, and dispatch `MSG_DL_REWARD.found_crash = 1` (`done=True`) to `dl_daemon.py`.

#### 2. Standalone Queue/Crash Bug-ID Replay Harvester (`adaptive-fuzzer/scripts/harvest_lava_bugs.py`)
To reproduce Table II unique bug counts across both `queue/` and `crashes/`, provide an automated replay harvester:
```python
#!/usr/bin/env python3
"""harvest_lava_bugs.py – Replay AFL++ queue/crashes and count unique LAVA bug IDs."""
import os, subprocess, re

def harvest(target_bin, input_dirs, extra_args):
    bug_regex = re.compile(r"Successfully triggered bug (\d+)")
    found_bugs = set()

    for d in input_dirs:
        if not os.path.isdir(d):
            continue
        for seed in sorted(os.listdir(d)):
            seed_path = os.path.join(d, seed)
            if not os.path.isfile(seed_path):
                continue
            cmd = [target_bin] + extra_args.replace("@@", seed_path).split()
            try:
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2)
                for match in bug_regex.finditer(res.stdout.decode("latin1", errors="ignore")):
                    found_bugs.add(int(match.group(1)))
            except Exception:
                pass

    print(f"Total Unique Bugs Triggered: {len(found_bugs)}")
    print(f"Bug IDs: {sorted(found_bugs)}")
```

---

### 3.3 Solution for ENV-1 & ENV-2: Operator Enrichment, Random Control Arm & In-Process Inference

#### 1. Enrich the Operator Pool in [`operators.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.c)
Add 32-bit arithmetic/interesting primitives (note that `PPO_STATE_SCHEMA_VERSION = 2` in [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L27-L40) already reserves 16-slot operator blocks, so expanding from 14 up to 16 operators fits without altering the 192-D state layout, requiring only `TOTAL_OPERATORS` and `DEFAULT_ACTION_DIM` alignment; or pair with AFL++ `cmplog` / hybrid stages via `AFL_CUSTOM_MUTATOR_ONLY=0` ablation):
- `OP_ARITH_INC_32` / `OP_ARITH_DEC_32`
- `OP_INTERESTING_16` / `OP_INTERESTING_32` (or dictionary token insertion)

#### 2. Establish a Scientific Random Control Arm
In [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh), support `--baseline random` (or `BASELINE_MODE=random`):
- Skip launching `ppo_daemon.py` (and optionally `dl_daemon.py`).
- `libmutator.so` automatically falls back to `fallback_action()` (`rand() % TOTAL_OPERATORS`), isolating PPO scheduling gains from the operator pool itself.

#### 3. Throughput Optimization (In-Process Policy Sampling for Native Targets)
Whereas `PPO-5/6` already eliminated timeout fallbacks via `PPO_IPC_TIMEOUT_MS = 10000`, eliminating the ~0.7–1.0 ms per-execution IPC overhead on fast native targets requires shared-memory weight export:
- After each synchronous PPO update ($N=128$), export Actor MLP weights + frozen `RunningNormalizer` mean/var (`~470 KB`) to `/dev/shm/ppo_policy.bin`.
- Evaluate the 2-layer MLP forward pass directly inside `libmutator.so` (~15 µs/exec) and batch transition submission every 128 executions.

---

### 3.4 Solution for ENV-4: Remaining Campaign Evaluation Suite (Building on `PPO-8` / `PPO-9`)

With Figure 5 PPO loss CSV logging, [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py), per-operator JSONL monitoring, and timestamped campaign directories already implemented, implement `adaptive-fuzzer/scripts/evaluate_campaign.py` for the remaining campaign-level metrics:
1. **Parse `fuzzer_stats`:** Extract `edges_found`, `total_execs`, `execs_per_sec`, `saved_crashes`, and campaign-wide mutation efficiency.
2. **Parse `plot_data`:** Extract $(t, \text{edges}(t))$ timelines and generate Figure 4 / Figure 6 coverage curves.
3. **Parse Crash Timestamps:** Compute Time-to-Exploit (TTE) from AFL++ crash filenames (`id:...,time:...`).
4. **Multi-Trial Aggregator:** Orchestrate $\ge 5$ repeated trials and report mean/CI and median $\pm$ IQR.

---

### 3.5 Solution for ENV-5 & ENV-6: Multi-Architecture Campaign Orchestrator & Build Staging

1. Stage missing LAVA-M and RISC-V binaries via `make -C adaptive-fuzzer lava riscv`.
2. Update [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh) to accept an `ARCH` argument (`native`, `arm`, `riscv`):
```bash
ARCH="${4:-native}"

case "$ARCH" in
    native)
        AFL_CMD=(afl-fuzz)
        ;;
    arm)
        AFL_CMD=(afl-fuzz -Q)
        export AFL_PATH="${PROJECT_DIR}/build/qemu_arm_bin"
        BINARY="${PROJECT_DIR}/build/arm/fuzzer_${TARGET}_arm"
        ;;
    riscv)
        AFL_CMD=(afl-fuzz -Q)
        export AFL_PATH="${PROJECT_DIR}/build/qemu_riscv_bin"
        BINARY="${PROJECT_DIR}/build/riscv/fuzzer_${TARGET}_riscv"
        ;;
esac
```

---

### 3.6 Solution for ENV-8 & ENV-9: Cross-Arch Assertions & Host Setup Script

1. **Cross-Architecture Oracle Parity (`ENV-8`):** Add explicit invariant `abort()` checks in [`harness_modbus.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/harness_modbus.c#L92-L105) and [`harness_uart.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/harness_uart.c#L65-L85) (or provide a non-ASAN native build target) so native and QEMU ARM/RISC-V runs share identical bug oracles.
2. **Host Configuration (`ENV-9`):** Provide `adaptive-fuzzer/scripts/setup_host.sh` to configure `/proc/sys/kernel/core_pattern` (`core`) and CPU scaling governor (`performance`), and make the `AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES` / `AFL_SKIP_CPUFREQ` bypasses opt-in for unprivileged dev environments only.

---

## 4. Impact on Achieving the Main Research Goal (Post-DL & Post-PPO Rev. 5)

The table below contrasts the repository state **now (after all `REW*`, `DL*`, and `PPO*` fixes)** with the target state once the remaining `ENV*` fixes are applied:

| Target Result in Base Paper | Pre-Fix Status Quo | Current State After `REW*` + `DL*` + `PPO*` Fixes (Rev. 5) | Target State After Remaining `ENV*` Fixes |
|---|---|---|---|
| **Figure 5: PPO Loss & KL Convergence** | **Broken.** Logged `0.0000` (`PPO-8`); no KL early stop (`PPO-7`). | ✔️ **RESOLVED.** Synchronous on-policy PPO (`PPO-5/6`), KL early stop (`PPO-7`), CSV logs + [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py) (`PPO-8`). | **Ready for Live Campaign Plotting.** |
| **Table II: 1,748 Bugs on LAVA-M** | **0 bugs recorded.** Crash flag broken (`REW-4`), exit 0 (`ENV-3`), 256B clamp (`ENV-10`), missing binaries (`ENV-6`). | **RL/DL Crash Plumbing Ready, Target Blocked.** C/PPO/DL propagate crashes (`REW-4`, `DL-7`, `PPO-9`), but non-faulting LAVA bugs still `exit(0)` (`ENV-3`), inputs clamp at 256B (`ENV-10`), and 3 binaries are unbuilt (`ENV-6`). | **Reproducible.** `lava_get()` raises `SIGSEGV` (`ENV-3`), 1 MB dynamic buffer (`ENV-10`), all 4 LAVA binaries staged (`ENV-6`), and `harvest_lava_bugs.py` counts unique bug IDs. |
| **Table IV: Throughput (120 $\to$ 200 execs/s)** | **Slow + Desync Risk.** ~1 ms IPC + 100 ms timeout collisions (`ENV-1`). | **Timeout Safe, Native Still IPC-Bound.** 10s timeout + `EAGAIN` close prevents desync (`PPO-5/6`), but per-exec Python IPC still caps native speed at ~600–1k execs/s (`ENV-1`). | **Aligned.** QEMU campaigns run via orchestrator (`ENV-5`); optional SHM C inference unlocks >20k execs/s on native targets (`ENV-1`). |
| **Figure 4 & 6: 12h Coverage & Seed Priority** | **Corrupted.** Neighbor-diff rewards (`REW-2`) & uncalibrated traces (`DL-3`). | **Signals Verified, Plotter Open.** True `global_bitmap` novelty (`REW-2`) + calibrated seed traces (`DL-3`..`DL-12`) + timestamped `OUT_DIR`s, awaiting `evaluate_campaign.py` (`ENV-4`). | **Reproducible.** `evaluate_campaign.py` aggregates $\ge 5$ trials and plots 12-hour coverage & TTE curves (`ENV-4`). |
| **Embedded Validation (ARM & RISC-V)** | **Non-functional.** Native-only runner (`ENV-5`), missing `build/riscv` (`ENV-6`), ASAN mismatch (`ENV-8`). | **Still Unwired.** `run_campaign.sh` remains native-only (`ENV-5`), `build/riscv/` unbuilt (`ENV-6`), and ASAN asymmetry persists (`ENV-8`). | **Functional.** Multi-arch `run_campaign.sh` (`native`/`arm`/`riscv`) with harmonized assertion oracles. |

---

## 5. Recommended Implementation Order & Verification Checkpoints

```mermaid
flowchart TD
    P1["Phase 1: Critical Target & Mutator Unblocking - 1) Dynamic AFL_CUSTOM_MUTATOR_MAX_SIZE 1MB default (ENV-10), 2) Patch lava_get() raise(SIGSEGV) + enable who.c (ENV-3), 3) Stage make lava & make riscv (ENV-6)"]
    P2["Phase 2: Campaign Evaluation & Host Hygiene - 1) Add scripts/harvest_lava_bugs.py (ENV-3/4), 2) Add scripts/evaluate_campaign.py for Fig. 4/6, TTE & 5-trial CI (ENV-4), 3) Add scripts/setup_host.sh (ENV-9)"]
    P3["Phase 3: Multi-Arch Orchestration & Baselines - 1) Add ARCH=native|arm|riscv QEMU -Q support in run_campaign.sh (ENV-5), 2) Harmonize modbus/uart assertions (ENV-8), 3) Add --baseline random flag (ENV-2)"]
    P4["Phase 4: Operator Width & Native Speedup - 1) Add 32-bit ops / dictionary or hybrid stage ablation (ENV-2), 2) Optional C SHM Actor inference (ENV-1)"]

    P1 --> P2
    P2 --> P3
    P3 --> P4
```

### Verification Checkpoints
1. **Verified RL/DL Regression Baseline (Currently Passing):**
   - C aggregator & `DOC-1`/`PPO-9` tests (**11/11 passing**): `./adaptive-fuzzer/c_mutator/test_agg`
   - Binary IPC 283-byte round-trip & fault resilience (**5000/5000 passing**): `cd adaptive-fuzzer/ipc_bridge/tests && ./run_ipc_check.sh`
   - Python PPO & DL test suites (**62/62 PPO** + DL suites passing): `pytest ppo_scheduler/tests dl_seed_optimizer/tests`
2. **Verify Seed Intactness After Fixing `ENV-10`:**
   ```bash
   ./adaptive-fuzzer/build/native/fuzzer_who adaptive-fuzzer/corpus/lava_who/utmp.clean
   # Must process all 83 utmp records (31,872 B) without 256-byte truncation.
   ```
3. **Verify Crash Oracle After Fixing `ENV-3`:**
   ```bash
   ./adaptive-fuzzer/build/native/fuzzer_base64 -d lava_corpus/LAVA-M/base64/inputs/utmp-fuzzed-235.b64
   # Must terminate with SIGSEGV (rc=139) rather than clean exit (rc=0).
   ```
4. **Verify Build Completeness After Fixing `ENV-6`:**
   ```bash
   test -x adaptive-fuzzer/build/native/fuzzer_md5sum && \
   test -x adaptive-fuzzer/build/native/fuzzer_uniq && \
   test -x adaptive-fuzzer/build/native/fuzzer_who && \
   test -x adaptive-fuzzer/build/riscv/fuzzer_modbus_riscv && \
   test -x adaptive-fuzzer/build/riscv/fuzzer_uart_riscv && echo "ALL TARGETS STAGED"
   ```
