# Adaptive Fuzzing Framework: Environment (`ENV*`) Issues & Infrastructure Review

> **Reference Context:** Khan, Pashiourtides, Marnerides, *"Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning"*, IEEE DSC 2025 (referred to herein as the "base paper" or "Alg. 1").  
> **Evaluation Scope:** All environment, compilation, campaign orchestration, benchmarking, target instrumentation, and runtime execution issues designated under the `ENV*` category.  
> **Primary Source Files Audited:**
> - Orchestration & Environment: [`adaptive-fuzzer/scripts/run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh), [`adaptive-fuzzer/scripts/env.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/env.sh)
> - Build System: [`adaptive-fuzzer/Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile)
> - Mutator Core: [`adaptive-fuzzer/c_mutator/mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h), [`adaptive-fuzzer/c_mutator/mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c), [`adaptive-fuzzer/c_mutator/aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c), [`adaptive-fuzzer/c_mutator/aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h), [`adaptive-fuzzer/c_mutator/operators.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.c)
> - Target Implementation: [`adaptive-fuzzer/targets/lava_m/`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/), [`adaptive-fuzzer/targets/modbus/`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/), [`adaptive-fuzzer/targets/uart/`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/)
>
> **Status Notice (Rev. 3 Alignment):** The core reinforcement learning reward defects (**REW-1**, **REW-2**, and **REW-4**, along with consequence items **DL-8**, **DL-9**, **PPO-3**, and **PPO-4**) have been **fully resolved and verified in the codebase** via standalone C tests (`test_agg`, 8/8 passing) and Python pytest suites (178/178 passing). With the internal reward plumbing stabilized, the **`ENV*` issues documented here now represent the primary remaining experimental blockers** to reproducing the base paper's published results.

---

## 1. Executive Summary & Impact Matrix

The environment and campaign infrastructure represent the bridge between the reinforcement learning models (PPO and DL DQN) and the real target binaries. An audit of the environment side reveals **10 distinct issues (`ENV-1` through `ENV-10`)**. 

Four of these are **Critical/High Severity defects** that make it physically impossible to replicate the base paper's published experimental results (Table II, Table IV, and Figures 4–6) in the current state.

```mermaid
flowchart TD
    subgraph STABILIZED_LEARNING["Stabilized Learning Pipeline (Rev. 3 Verified)"]
        REW_FIX["Reward Quality Fixed (REW-1, REW-2, REW-4)<br/>Cumulative global_bitmap & decoupled state evaluation<br/>Unit tests T7 & T8 passing (8/8 C, 178/178 Py)"]
    end

    subgraph CRITICAL_BLOCKERS["Critical Remaining Environment Blockers"]
        ENV10["ENV-10: 256-Byte Global Cap<br/>Truncates who, uniq, md5sum seeds<br/>Breaks utmp parsing completely"]
        ENV3["ENV-3: LAVA Bug Oracle Mismatch<br/>Bugs print ID but exit status 0 (no crash)<br/>AFL++ saved_crashes remains 0"]
        ENV2["ENV-2: Operator Pool & AFL_CUSTOM_ONLY<br/>14 single-edit ops, no 32-bit magic<br/>Cannot solve LAVA 4-byte checks"]
        ENV1["ENV-1: IPC Round-Trip Latency<br/>0.7 - 1.0 ms per execution<br/>Caps native fuzzer at ~1k execs/s"]
    end

    subgraph INFRA_GAPS["Infrastructure & Campaign Gaps"]
        ENV4["ENV-4: Missing Evaluation Tooling<br/>No scripts for TTE, bug counts, Fig 4/5/6"]
        ENV5["ENV-5: Native-Only Orchestrator<br/>run_campaign.sh lacks QEMU ARM/RISC-V"]
        ENV6["ENV-6: Missing Build Binaries<br/>md5sum, uniq, who missing from build/native/"]
    end

    subgraph APPROXIMATIONS["Methodological Approximations"]
        ENV7["ENV-7: Toolchain Approximations<br/>QEMU 5.2 vs 7.2; Linux-user vs Cortex-M3"]
        ENV8["ENV-8: Sanitizer Asymmetry<br/>ASAN on native only, absent on ARM/RISC-V"]
        ENV9["ENV-9: Misconfiguration Bypasses<br/>core_pattern & cpufreq warnings suppressed"]
    end

    STABILIZED_LEARNING --> CRITICAL_BLOCKERS
    CRITICAL_BLOCKERS --> FAIL["Paper Reproduction Blocked<br/>(Zero crashes recorded, corrupted seeds, slow execution)"]
    INFRA_GAPS --> FAIL
```

### Comprehensive `ENV*` Register

| Issue ID | Severity | Area | Root Cause Summary | Impact on Main Research Goal |
|---|---|---|---|---|
| **ENV-1** | **High** 🧪 | Execution / Throughput | Synchronous Python UNIX socket IPC round trip takes 0.7–1.0 ms per execution | Slows native fuzzing down from 4k–40k execs/s to <1k execs/s; directly contradicts paper claim that adaptive fuzzing is faster |
| **ENV-2** | **High** | Mutation Engine | `AFL_CUSTOM_MUTATOR_ONLY=1` with 14 single-edit operators; no 32-bit constants, dictionary, or cmplog | Cannot solve LAVA-M 4-byte magic checks (`0x6c617564`); Table II bug counts cannot be matched without random baseline control |
| **ENV-3** | **High** 🧪 | Target Instrumentation | "Safe" LAVA-M targets print bug IDs and exit with status 0 rather than raising a terminating signal | With REW-4 fixed, mutator plumbing correctly propagates crashes, but AFL++ never sees a crash; crash reward (+10.0) never fires |
| **ENV-4** | **High** | Evaluation & Metrics | No evaluation scripts for coverage %, mutation efficiency, time-to-exploit (TTE), or Fig. 4–6 plots | Impossible to quantitatively verify or reproduce paper's published figures and tables |
| **ENV-5** | **Medium** | Campaign Runner | `run_campaign.sh` only launches native x86_64 targets; lacks QEMU mode and persistent environment setup | Embedded ARM Cortex-M3 and RISC-V evaluations cannot be executed through the unified orchestrator |
| **ENV-6** | **Medium** | Build System | `build/native/` contains only `base64`; `md5sum`, `uniq`, `who`, and `build/riscv/` are missing | `run_campaign.sh` aborts immediately on 3 of the 4 LAVA benchmarks |
| **ENV-7** | **Low** | Toolchain / Arch | QEMU 5.2.50 vs 7.2; Linux-user ARM32 vs baremetal Cortex-M3; rv64 vs embedded rv32 | Architectural divergence from paper description; must be transparently documented as an approximation |
| **ENV-8** | **Low** | Oracle Asymmetry | AddressSanitizer enabled on native builds (`-fsanitize=address`), but disabled on static cross builds | Cross-architecture bug counts cannot be compared; native crashes on minor OOB reads that ARM ignores |
| **ENV-9** | **Low** | AFL++ Configuration | `AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1` and `AFL_SKIP_CPUFREQ=1` set in scripts | Drops crashes if OS core dump handler is active; introduces benchmark noise via dynamic CPU throttling |
| **ENV-10** | **High** 🧪 | Mutator Buffer | Hardcoded `MUTATOR_MAX_SIZE = 256` truncates all inputs and outputs to 256 bytes | Truncates canonical seeds for `who` (31KB), `uniq` (6.9KB), `md5sum` (915B); `who` cannot parse even one utmp record |

---

## 2. Deep Technical Breakdown of All Ten Issues

---

### 2.1 ENV-1: Synchronous Python IPC Round-Trip Latency and Throughput Collapse

#### Code Location
- Mutator client invocation: [`adaptive-fuzzer/c_mutator/mutator.c:74-84`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L74-L84)
- Mutator client initialization: [`adaptive-fuzzer/c_mutator/mutator.c:124-130`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L124-L130)
- PPO server request handling: [`ppo_scheduler/ppo_daemon.py:152-167`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L152-L167)

```c
/* mutator.c: select_next_action() lines 74-84 */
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

```python
# ppo_daemon.py: handle_client() lines 152-167
req = unpack_mut_req(data)
state = decode_192d_state(req["coverage_vec"], req["history_vec"], config.ACTION_DIM)
action, log_prob, value = agent.select_action(state, deterministic=False)
resp = pack_mut_resp(action)
conn.send(resp)
```

#### Underlying Mechanism
For **every single execution**, the AFL++ worker process in C:
1. Captures trace bits and formats `MSG_MUT_REQ` (278 bytes).
2. Performs a blocking `write()` on `/tmp/afl_ai_bridge.sock`.
3. Waits in a blocking `read()` with a 100 ms timeout.
4. On the Python side, `ppo_daemon.py` reads 278 bytes, validates, unpacks binary floats, converts to PyTorch tensor, runs a forward pass through the Actor MLP (192 $\to$ 256 $\to$ 256 $\to$ 14), samples a categorical distribution, packs `MSG_MUT_RESP` (3 bytes), and calls `conn.send()`.
5. AFL++ receives the response and applies the mutation.

#### Measured Impact & Pathology
In [`architecturalIssues.md:480-490`](file:///home/captainalan2/Research/architecturalIssues.md#L480-L490), physical profiling of this loop revealed:
- **Inference only (`--no-train`):** p50 = 686 µs, p99 = 909 µs, max = 1.8 ms ($\approx 1,394$ req/s).
- **With online training active:** p50 = 965 µs, p99 = 1.8 ms, **max = 94.6 ms** ($\approx 942$ req/s).

This creates an insurmountable execution throughput bottleneck:
1. **Severe Native Slowdown:** Stock AFL++ on native `base64` runs at ~4,400 execs/s; persistent native targets (`modbus_native`) run at ~39,000 execs/s. The adaptive fuzzer is capped at ~700–950 execs/s—a **4× to 40× slowdown**!
2. **Contradiction of Paper Claim:** The base paper reports in Table IV that the adaptive fuzzer is **faster** than AFL++ (120 execs/s $\to$ 200 execs/s). A synchronous per-execution Python IPC mechanism can never increase execution speed. The paper hid this cost because slow QEMU emulation (120 execs/s $\approx$ 8.3 ms/exec) overshadows a 0.8 ms IPC overhead, but on native code, the slowdown is devastating.
3. **94.6 ms Latency Spike Risk:** The maximum measured latency during PPO background training is 94.6 ms, dangerously close to the C client's 100 ms timeout. Any GC pause or thread contention drops into the C fallback (uniform random).

---

### 2.2 ENV-2: Operator Pool Capability Gap & `AFL_CUSTOM_MUTATOR_ONLY=1`

#### Code Location
- Mode configuration: [`adaptive-fuzzer/scripts/run_campaign.sh:170`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L170)
- Operator definitions: [`adaptive-fuzzer/c_mutator/operators.c:62-166`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.c#L62-L166)

```bash
# run_campaign.sh line 170
export AFL_CUSTOM_MUTATOR_ONLY=1
```

```c
/* operators.c lines 62-126 */
switch ((mutator_op_t)op) {
    case OP_BITFLIP_1_1: ...   /* 1 bit flip */
    case OP_BITFLIP_2_1: ...   /* 2 bit flips */
    case OP_BITFLIP_4_1: ...   /* 4 bit flips */
    case OP_BYTEFLIP_1:  ...   /* 1 byte XOR 0xFF */
    case OP_BYTEFLIP_2:  ...   /* 2 bytes XOR 0xFF */
    case OP_BYTEFLIP_4:  ...   /* 4 bytes XOR 0xFF */
    case OP_ARITH_INC_8: ...   /* byte += 1 */
    case OP_ARITH_DEC_8: ...   /* byte -= 1 */
    case OP_ARITH_INC_16:...   /* uint16 += 1 */
    case OP_ARITH_DEC_16:...   /* uint16 -= 1 */
    case OP_INTERESTING_8:...  /* 8-bit interesting ints: -128, -1, 0, 1, 127 */
    case OP_BLOCK_DEL:   ...   /* Delete random block */
    case OP_BLOCK_INS:   ...   /* Insert 1 random byte */
    case OP_SPLICE:      ...   /* Append secondary seed */
}
```

#### Underlying Mechanism
Setting `AFL_CUSTOM_MUTATOR_ONLY=1` instructs AFL++ to disable all of its built-in mutation stages:
- Deterministic bit/byte flips, arithmetics, and interestings.
- Dictionary token insertions, replacements, and auto-extras.
- The Havoc stage (stacked combinations of 1–64 random mutations).
- Cmplog / Redqueen colorization and input-to-state comparisons.

AFL++ is completely restricted to calling `afl_custom_fuzz()`, which executes **exactly one single-edit mutation** from the 14 operators above.

#### Measured Impact & Pathology
1. **Inability to Solve LAVA-M Magic Values:** LAVA-M bugs are guarded by 4-byte comparison gates against magic integers (e.g. `0x6c617564` == `lava_get(...)`). The operator pool contains:
   - No 32-bit arithmetic.
   - No 16-bit or 32-bit interesting values.
   - No dictionary insertion.
   - No stacked edits.
   The probability of 4 independent single-byte random edits generating a specific 4-byte magic word without feedback is:
   $$P = \left(\frac{1}{256}\right)^4 \approx 2.33 \times 10^{-10}$$
2. **Experimental Disconnect from Paper Table II:** Table II reports detecting 1,748 bugs on LAVA-M. A single-edit custom pool cannot discover these branches except by chance.
3. **Lack of Control Arm:** Without a **uniform random control arm** (running the exact same 14 operators with a random policy rather than PPO), it is impossible to distinguish whether coverage gains stem from the PPO scheduler or the structural constraints of the operator pool.

---

### 2.3 ENV-3: LAVA-M Bug Instrumentation Oracle Disconnect

#### Code Location
- LAVA bug trigger definition: [`adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe/src/base64.c:11-20`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe/src/base64.c#L11-L20)
- Target source copies in `md5sum`, `uniq`, and `who`:
  - [`adaptive-fuzzer/targets/lava_m/md5sum/coreutils-8.24-lava-safe/src/md5sum.c:12`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/md5sum/coreutils-8.24-lava-safe/src/md5sum.c#L12)
  - [`adaptive-fuzzer/targets/lava_m/uniq/coreutils-8.24-lava-safe/src/uniq.c:12`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/uniq/coreutils-8.24-lava-safe/src/uniq.c#L12)
  - [`adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c:12`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c#L12)
- Post-REW-4 Mutator plumbing: [`adaptive-fuzzer/c_mutator/aggregator.c:78-81, 106, 118`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L78-L81) and [`adaptive-fuzzer/c_mutator/mutator.c:63`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L63)

```c
/* base64.c lines 11-20 */
unsigned int lava_get(unsigned int bug_num) {
    if (0x6c617661 - bug_num == lava_val[bug_num] ||
        SWAP_UINT32(0x6c617661 - bug_num) == lava_val[bug_num]) {
        dprintf(1, "Successfully triggered bug %d, crashing now!\n", bug_num);
    }
    else {
        //printf("Not successful for bug %d; val = %08x not %08x or %08x\n", ...);
    }
    return lava_val[bug_num];  /* Returns cleanly! No signal raised! */
}
```

```c
/* aggregator.c: lines 78-81, 106 (verified in REW-4 fix) */
uint8_t crash_occurred = (snap && snap->saved_crashes > agg->prev_crashes) ? 1u : 0u;
...
agg->last_found_crash = crash_occurred;

/* mutator.c: line 63 */
dl_rew.found_crash = state->agg.last_found_crash;
```

#### Underlying Mechanism
The LAVA-M distribution in `coreutils-8.24-lava-safe` is the "safe" variant designed for non-crashing validation. When a bug condition is satisfied:
1. `lava_get()` writes `"Successfully triggered bug %d, crashing now!\n"` to file descriptor 1 (stdout).
2. The function **returns** `lava_val[bug_num]`.
3. The utility finishes its execution and exits with status 0 (`exit(0)`).

#### Measured Impact & Pathology
1. **AFL++ Records 0 Crashes:** AFL++ detects crashes using `waitpid()` by checking `WIFSIGNALED(status)` for fatal signals (`SIGSEGV`, `SIGBUS`, `SIGABRT`). Because the target exits normally with code 0:
   - `afl->saved_crashes` remains strictly **0** throughout a 12-hour campaign.
   - The crashing testcase is **never saved** to `out_dir/crashes/`.
2. **Crash Reward Term Never Fires Despite Verified Mutator Plumbing:**
   The REW-4 fix successfully resolved the C mutator's internal race condition (evaluating `crash_occurred` before updating `prev_crashes` and exporting `last_found_crash`). 
   **However, because AFL++'s `snap->saved_crashes` never increments on LAVA-M, `crash_occurred` is permanently 0.**
   The $+10.0 \times \mathbb{I}_{\text{crash}}$ reward term in PPO and the `found_crash` flag in DL DQN **never activate**.
3. **Table II Unreproducible:** The base paper reports Table II ("Bugs Detected: 50, 58, 29, 1611"). Currently, no script harvests the printed stdout string, so detected bugs are completely lost.

---

### 2.4 ENV-4: Absence of Automated Evaluation & Benchmark Tooling

#### Code Location
- Missing tooling directory: `adaptive-fuzzer/scripts/` (only contains `run_campaign.sh`, `env.sh`, `run_mock_daemon.py`, `run_ppo_daemon.sh`).

#### Missing Capabilities vs Base Paper Requirements
The paper evaluates the adaptive fuzzing framework across five distinct quantitative dimensions:

| Metric in Base Paper | Required Data Source | Current State in Repository |
|---|---|---|
| **Code Coverage % (Figure 4)** | Cumulative bitmap edges over 12 hours from `plot_data` or `fuzzer_stats` | ❌ No parsing script; no denominator defined (`total_edges`); no plotting utility |
| **Bugs Detected (Table II & IV)** | Unique LAVA bug IDs and Zephyr assertion crashes | ❌ No replay script to extract unique bug IDs from corpus |
| **Mutation Efficiency** | Ratio of executions yielding new coverage to total executions | ❌ No calculation tool |
| **Time-To-Exploit (TTE)** | Elapsed seconds until each unique bug is first triggered | ❌ No parsing of crash metadata or plot logs |
| **PPO Loss Convergence (Figure 5)** | Clipped surrogate loss vs training epochs | ❌ Loss logged as `0.0000` (due to `PPO-8` log key mismatch); no script to plot loss |
| **Statistical Validity (§IV-G)** | $\ge 5$ independent repeated trials with confidence intervals | ❌ `run_campaign.sh` only executes single one-off native runs |

#### Measured Impact & Pathology
Now that the reward signal is measuring true cumulative global coverage (`global_bitmap`), having evaluation scripts to parse `fuzzer_stats` and `plot_data` is the missing key to generating Figure 4 and quantitatively proving reproduction. Without these scripts, 12-hour campaign results cannot be evaluated.

---

### 2.5 ENV-5: Campaign Orchestrator Native-Only Limitation

#### Code Location
[`adaptive-fuzzer/scripts/run_campaign.sh:42-78, 184`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L42-L78)

```bash
# run_campaign.sh lines 42-73
case "$TARGET" in
    base64) BINARY="${PROJECT_DIR}/build/native/fuzzer_base64" ;;
    modbus) BINARY="${PROJECT_DIR}/build/native/fuzzer_modbus_native" ;;
    uart)   BINARY="${PROJECT_DIR}/build/native/fuzzer_uart_native" ;;
esac
...
# line 184: Standard native execution
afl-fuzz -i "$CORPUS" -o "$OUT_DIR" -V "$DURATION" -- "$BINARY" $EXTRA_ARGS
```

#### Underlying Mechanism
The orchestrator is hardwired exclusively to `build/native/*`. It contains no provisions for:
1. Passing the `-Q` emulation flag to `afl-fuzz`.
2. Setting `AFL_PATH` to the custom persistent QEMU build directory (`build/qemu_arm_bin` or `build/qemu_riscv_bin`).
3. Configuring persistent QEMU environment variables (`AFL_QEMU_PERSISTENT_ADDR`, `AFL_QEMU_PERSISTENT_GPR`, `AFL_QEMU_PERSISTENT_CNT`).
4. Mapping target arguments to cross-compiled ARM (`build/arm/fuzzer_modbus_arm`) or RISC-V (`build/riscv/fuzzer_modbus_riscv`) binaries.

#### Measured Impact & Pathology
The core claim of the paper is vulnerability detection in **embedded systems firmware (ARM Cortex-M3 and RISC-V)**. The campaign runner cannot execute any embedded target campaigns.

---

### 2.6 ENV-6: Missing Target Build Artifacts

#### Code Location
- Directory audit of [`adaptive-fuzzer/build/native/`](file:///home/captainalan2/Research/adaptive-fuzzer/build/native/):
  - Present: `fuzzer_base64`, `fuzzer_modbus_native`, `fuzzer_uart_native`
  - **Missing:** `fuzzer_md5sum`, `fuzzer_uniq`, `fuzzer_who`
- Directory audit of `adaptive-fuzzer/build/`:
  - **Missing:** `build/riscv/` (directory does not exist)

```bash
# Executing run_campaign.sh md5sum:
[ERROR] Binary not found or not executable: /home/captainalan2/Research/adaptive-fuzzer/build/native/fuzzer_md5sum
Build the targets first with 'make native' or 'make lava'.
```

#### Underlying Mechanism
While the root [`adaptive-fuzzer/Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile) contains rules for `lava_md5sum`, `lava_uniq`, `lava_who`, and `riscv`, they have not been staged in `build/`. 

#### Measured Impact & Pathology
Running `run_campaign.sh` on `md5sum`, `uniq`, or `who` fails pre-flight validation immediately. Only `base64` is runnable out-of-the-box.

---

### 2.7 ENV-7: Emulation Toolchain and Architecture Approximations

#### Underlying Divergences vs Paper
1. **QEMU Version:** The paper explicitly benchmarks on **QEMU 7.2**. The repository utilizes **QEMU 5.2.50** (`build/qemu_arm_bin/afl-qemu-trace` and `build/qemu_riscv_bin/afl-qemu-trace`).
2. **ARM Target Core:** Section III-C.1 specifies "ARM Cortex-M3 emulated in user-mode". Cortex-M3 is a micro-controller profile (ARMv7-M, Thumb-2 only, no MMU). However, QEMU user mode (`qemu-arm`) emulates Linux application processes (ARMv7-A with glibc). The binaries in `build/arm/` are compiled with `arm-linux-gnueabihf-gcc -O2 -static`.
3. **RISC-V Profile:** The repository compiles 64-bit Linux binaries with `riscv64-linux-gnu-gcc`, whereas embedded targets typically use 32-bit `rv32i` / `rv32emc`.

#### Measured Impact & Pathology
These are defensible engineering approximations for an experimental research platform, but they represent deviations from the literal text of the paper. Without explicit documentation in the reproduction report, they introduce reproducibility scrutiny.

---

### 2.8 ENV-8: Cross-Architecture Sanitizer Asymmetry

#### Code Location
[`adaptive-fuzzer/Makefile:39, 71`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L39)

```makefile
# Makefile line 39: Tier A (Native)
NATIVE_CFLAGS := -O2 -fsanitize=address -g -Wall -Wextra ...

# Makefile line 71: Tier B (Cross-Architecture)
CROSS_CFLAGS  := -O2 -static -g -Wall -Wextra ...
```

#### Underlying Mechanism
- **Native targets (`fuzzer_modbus_native`, `fuzzer_uart_native`):** Compiled with AddressSanitizer (`-fsanitize=address`). Any 1-byte out-of-bounds heap read, buffer overflow, or use-after-free triggers an instant ASAN report and crashes the process.
- **ARM and RISC-V targets:** Compiled `-static` with cross-GCC **without ASAN** (because GCC static user-mode cross-compilation with ASAN is unsupported in standard toolchains and QEMU user emulation has shadow-memory collisions).

#### Measured Impact & Pathology
The bug oracle is heavily biased:
- A benign 1-byte read overflow in Modbus crashes native fuzzing immediately, recording a saved crash and generating a $+10.0$ reward.
- The exact same input executed on the ARM or RISC-V target runs to completion without crashing, yielding zero crashes and zero crash rewards.
Comparing bug discovery counts or time-to-exploit between native and embedded architectures is scientifically invalid under this asymmetry.

---

### 2.9 ENV-9: Misconfiguration Suppression Environment Flags

#### Code Location
[`adaptive-fuzzer/scripts/run_campaign.sh:171-172`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L171-L172) and [`adaptive-fuzzer/scripts/env.sh:41-42`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/env.sh#L41-L42)

```bash
export AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1
export AFL_SKIP_CPUFREQ=1
```

#### Underlying Mechanism
1. `AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1`: Bypasses AFL++'s safety check on `/proc/sys/kernel/core_pattern`. On Ubuntu/Debian, `core_pattern` defaults to `|/usr/share/apport/apport %p %s %c %d %P %E`. When a target crashes, the kernel routes the coredump to `apport`, which can delay crash handling or drop crash notifications to AFL++.
2. `AFL_SKIP_CPUFREQ=1`: Bypasses AFL++'s CPU frequency governor check. If CPU cores operate under `powersave` or `ondemand` dynamic scaling, execution throughput fluctuates dramatically based on thermal throttling and load, injecting non-deterministic noise into execution timing and throughput benchmarks.

#### Measured Impact & Pathology
While convenient for development without `sudo`, using these flags in a 12-hour evaluation campaign risks dropping legitimate crashes and corrupts throughput measurements (Table IV).

---

### 2.10 ENV-10: Global 256-Byte Input/Output Truncation Cap

#### Code Location
- Header definition: [`adaptive-fuzzer/c_mutator/mutator.h:23`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L23)
- Fuzzing clamp: [`adaptive-fuzzer/c_mutator/mutator.c:229, 240`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L229)

```c
/* mutator.h line 23 */
#define MUTATOR_MAX_SIZE 256

/* mutator.c: afl_custom_fuzz() lines 229-244 */
size_t cur_len = (buf_size > data->max_size) ? data->max_size : buf_size;
memcpy(data->out_buf, buf, cur_len);
...
size_t effective_max = (max_size < data->max_size) ? max_size : data->max_size;
size_t mutated_len   = mutate_apply(chosen_op,
                                    data->out_buf, cur_len,
                                    add_buf, add_buf_size,
                                    effective_max);
```

#### Underlying Mechanism
The mutator state initializes `state->max_size = MUTATOR_MAX_SIZE` (256 bytes). This was originally chosen to match the Modbus RTU protocol frame limit (256 bytes). However, `libmutator.so` applies this limit **globally to all targets**.

#### Physical Inspection of Canonical Seeds
Auditing the canonical seed corpora in [`adaptive-fuzzer/corpus/`](file:///home/captainalan2/Research/adaptive-fuzzer/corpus/) reveals catastrophic truncation:

| Benchmark Target | Canonical Seed File | Actual Seed Size | Clamped Size in Mutator | Truncation Loss |
|---|---|---|---|---|
| **`who`** | `lava_who/utmp.clean` | **31,872 bytes** | **256 bytes** | **-99.2% (Less than 1 record!)** |
| **`uniq`** | `lava_uniq/seed.txt` | **6,972 bytes** | **256 bytes** | **-96.3%** |
| **`md5sum`** | `lava_md5sum/seed.txt` | **915 bytes** | **256 bytes** | **-72.0%** |
| **`uart`** | `uart_seeds/stream_640b.bin` | **640 bytes** | **256 bytes** | **-60.0%** |
| **`base64`** | `lava_base64/seed.txt` | 175 bytes | 175 bytes | 0% (Intact) |
| **`modbus`** | `modbus_seeds/*.bin` | 8–13 bytes | 8–13 bytes | 0% (Intact) |

#### Fatal Impact on `who` Target
In Linux, `struct utmp` is defined in `<utmp.h>` as:
$$\text{sizeof}(\text{struct utmp}) = 384 \text{ bytes}$$
The canonical seed `utmp.clean` contains 83 valid 384-byte records ($83 \times 384 = 31,872$ bytes).  
When `who` runs, it executes:
```c
while (fread(&utmp_entry, sizeof(struct utmp), 1, fp) == 1) {
    /* Process user login records and trigger LAVA bugs */
}
```
Because the mutator clamps the input to **256 bytes**, the file passed to `who` is smaller than a single 384-byte `struct utmp` record!  
`fread()` immediately returns 0. The while loop **never executes even once**!  
**Result:** Over 2,000 injected bugs in `who` are mathematically unreachable before fuzzing even begins.

---

## 3. Concrete Implementation Solutions

---

### 3.1 Solution for ENV-10: Dynamic Per-Target Size Cap

#### In [`adaptive-fuzzer/c_mutator/mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h):
Replace the hardcoded 256-byte constant with a sensible default and dynamic sizing:
```c
/* Default max buffer size: 1 MB (matches standard AFL++ MAX_FILE) */
#define MUTATOR_DEFAULT_MAX_SIZE (1024 * 1024)
```

#### In [`adaptive-fuzzer/c_mutator/mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c):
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
        /* Default to 1MB, or clamp to AFL's internal max if available */
        state->max_size = MUTATOR_DEFAULT_MAX_SIZE;
    }

    state->out_buf = (uint8_t *)malloc(state->max_size);
    ...
}
```
In `run_campaign.sh`, set `AFL_CUSTOM_MUTATOR_MAX_SIZE=256` only for Modbus, while allowing `who`, `uniq`, and `md5sum` to operate with their full native buffer sizes.

---

### 3.2 Solution for ENV-3: LAVA Bug Signal Oracle Patch & ID Harvester

#### 1. Signal Patch for LAVA Bug Triggers
In `targets/lava_m/base64/coreutils-8.24-lava-safe/src/base64.c` (and identically in `md5sum.c`, `uniq.c`, `who.c`):
```c
#include <signal.h>

unsigned int lava_get(unsigned int bug_num) {
    if (0x6c617661 - bug_num == lava_val[bug_num] ||
        SWAP_UINT32(0x6c617661 - bug_num) == lava_val[bug_num]) {
        dprintf(1, "Successfully triggered bug %d, crashing now!\n", bug_num);
        fflush(stdout);
        raise(SIGSEGV); /* Raise real POSIX signal so AFL++ registers saved_crashes++ */
    }
    return lava_val[bug_num];
}
```
*Direct Connection to Verified REW-4 Fix:* With `raise(SIGSEGV)` added, AFL++'s `saved_crashes` will increment upon bug trigger. The verified decoupled reward logic in `aggregator.c` (`crash_occurred = snap->saved_crashes > agg->prev_crashes`) will immediately capture the crash, set `last_found_crash = 1`, and reward both PPO (+10.0) and DL DQN (+10.0, `done=True`).

#### 2. Standalone Queue Bug-ID Replay Harvester (`scripts/harvest_lava_bugs.py`)
To reproduce Table II bug counts without altering target source code, provide an automated harvester that executes all seeds saved in `out_dir/default/queue/` against the target binary and captures unique bug IDs:
```python
#!/usr/bin/env python3
"""harvest_lava_bugs.py – Replay AFL++ queue and count unique LAVA bug IDs."""
import sys, os, subprocess, re

def harvest(target_bin, queue_dir, extra_args):
    bug_regex = re.compile(r"Successfully triggered bug (\d+)")
    found_bugs = set()

    for seed in sorted(os.listdir(queue_dir)):
        seed_path = os.path.join(queue_dir, seed)
        if not os.path.isfile(seed_path): continue

        cmd = [target_bin] + extra_args.replace("@@", seed_path).split()
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2)
            for match in bug_regex.finditer(res.stdout.decode('latin1', errors='ignore')):
                found_bugs.add(int(match.group(1)))
        except Exception:
            pass

    print(f"Total Unique Bugs Triggered: {len(found_bugs)}")
    print(f"Bug IDs: {sorted(list(found_bugs))}")
```

---

### 3.3 Solution for ENV-1 & ENV-2: Operator Enrichment & In-Process Inference

#### 1. Enrich the Operator Pool in `operators.c`
Add 32-bit arithmetic and 16/32-bit interesting values to make 4-byte comparison gates reachable:
- `OP_ARITH_INC_32` / `OP_ARITH_DEC_32`
- `OP_INTERESTING_16` / `OP_INTERESTING_32` (including `0x6c617661`, `0x7fffffff`, `0xffffffff`)
- `OP_TOKEN_INSERT` (insert tokens from an extracted dictionary)

#### 2. Establish a Scientific Random Control Arm
In `run_campaign.sh`, support `--baseline random`:
- Run with the PPO daemon disabled (`--no-daemon`).
- The C client falls back to `fallback_action()`, which samples uniformly at random from the 14 operators.
- This isolates the true contribution of PPO learning vs random operator scheduling.

#### 3. Throughput Optimization (In-Process Policy Sampling)
To eliminate the 0.7–1.0 ms IPC bottleneck for native targets:
- After each PPO policy update ($N=128$), the daemon exports the Actor MLP weights ($192 \times 256 + 256 \times 256 + 256 \times 14 \approx 118\text{k}$ floats $\approx 470$ KB) via shared memory (`/dev/shm/ppo_policy.bin`).
- `libmutator.so` maps the weights and performs forward pass inference directly in C in $\approx 15$ µs, achieving **>20,000 execs/s** while preserving the exact 1:1 single-step MDP.

---

### 3.4 Solution for ENV-4: Comprehensive Campaign Evaluation Suite

Implement [`adaptive-fuzzer/scripts/evaluate_campaign.py`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/evaluate_campaign.py):
1. **Parse `fuzzer_stats`:** Extract `edges_found`, `total_execs`, `execs_per_sec`, `saved_crashes`.
2. **Parse `plot_data`:** Extract coverage timeline $(t, \text{edges}(t))$ and generate publication-quality Figure 4 plots using `matplotlib`.
3. **Parse Crash Timestamps:** Extract Time-to-Exploit (TTE) from AFL++ crash filenames (`id:000000,time:1234,...`).
4. **Statistical Aggregator:** Run 5 repeated seeds and output median $\pm$ interquartile range (IQR).

---

### 3.5 Solution for ENV-5 & ENV-6: Multi-Architecture Campaign Orchestrator

Update [`adaptive-fuzzer/scripts/run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh) to support cross-compilation and QEMU execution:
```bash
# Add architecture parameter: native (default), arm, riscv
ARCH="${4:-native}"

case "$ARCH" in
    native)
        AFL_BIN="afl-fuzz"
        ;;
    arm)
        AFL_BIN="afl-fuzz -Q"
        export AFL_PATH="${PROJECT_DIR}/build/qemu_arm_bin"
        BINARY="${PROJECT_DIR}/build/arm/fuzzer_${TARGET}_arm"
        # Persistent mode hooks for Zephyr
        export AFL_QEMU_PERSISTENT_ADDR=0x10000
        export AFL_QEMU_PERSISTENT_CNT=1000
        ;;
    riscv)
        AFL_BIN="afl-fuzz -Q"
        export AFL_PATH="${PROJECT_DIR}/build/qemu_riscv_bin"
        BINARY="${PROJECT_DIR}/build/riscv/fuzzer_${TARGET}_riscv"
        export AFL_QEMU_PERSISTENT_ADDR=0x80000000
        export AFL_QEMU_PERSISTENT_CNT=1000
        ;;
esac
```

---

### 3.6 Solution for ENV-9: Proper Host Configuration Script

Provide `scripts/setup_host.sh` for non-destructive, reproducible benchmarking:
```bash
#!/usr/bin/env bash
# Configure system for deterministic AFL++ fuzzing
echo "Configuring core_pattern..."
echo core | sudo tee /proc/sys/kernel/core_pattern

echo "Configuring CPU governor to performance..."
if command -v cpupower &>/dev/null; then
    sudo cpupower frequency-set -g performance
else
    for cpu in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
        echo performance | sudo tee "$cpu"
    done
fi
```

---

## 4. Impact on Achieving the Main Research Goal

The overarching objective is replicating the published empirical results of Khan et al. (IEEE DSC 2025). The following table demonstrates how resolving the `ENV*` issues bridges the gap between current broken execution and full paper alignment:

| Target Result in Base Paper | Pre-Fix Status Quo | Status After Reward Fixes (Rev. 3) | Target State After Proposed `ENV*` Fixes |
|---|---|---|---|
| **Table II: 1,748 Bugs on LAVA-M** | **0 bugs recorded.** Mutator crash flag broken (`REW-4`); target exits status 0 (`ENV-3`); inputs clamped to 256B (`ENV-10`). | **Plumbing verified, but still 0.** Mutator correctly captures crashes, but target still exits 0 (`ENV-3`) and seeds remain truncated (`ENV-10`). | **Reproducible.** Targets signal crashes on bug triggers (`ENV-3`); canonical seeds intact (`ENV-10`); bug replay harvester extracts all triggered bug IDs. |
| **Table IV: Throughput (120 $\to$ 200 execs/s)** | **Severe slowdown.** Native fuzzing collapses by 4×–40× due to 1 ms IPC round trip (`ENV-1`). | **Unchanged.** Python IPC round trip remains ~0.7–1.0 ms. | **Aligned.** QEMU campaigns run at full emulated speed; in-process C inference available for native campaigns. |
| **Figure 4: 12-Hour Coverage Growth** | **Corrupted.** Reward rewarded neighbor oscillation (`REW-2`). | **Signal verified.** Cumulative global coverage (`global_bitmap`) accurately tracks new edges. No plotting tool (`ENV-4`). | **Reproducible.** Automated `evaluate_campaign.py` plots 12-hour coverage curves across repeated trials. |
| **Embedded Validation (Zephyr ARM & RISC-V)** | **Non-functional.** `run_campaign.sh` only runs native binaries (`ENV-5`); missing RISC-V builds (`ENV-6`). | **Non-functional.** Still native-only; ARM/RISC-V orchestration not wired. | **Functional.** Full persistent-mode QEMU campaign execution on ARM Cortex-M3 and RISC-V rv64. |
| **Scientific Attribution of PPO** | **Ambiguous.** Entropy collapsed to noise (`PPO-9`); no random control arm (`ENV-2`). | **Clean RL.** PPO trains on true coverage returns and properly truncates at seed switches (`PPO-3`). | **Defensible.** Uniform random control baseline quantitatively isolates policy gain over random mutation. |

---

## 5. Recommended Implementation Order

To restore the environment infrastructure systematically, follow this execution sequence:

```mermaid
flowchart TD
    P1["Phase 1: Critical Target & Mutator Unblocking (Hours)<br/>1. Remove 256B cap; dynamic AFL_CUSTOM_MUTATOR_MAX_SIZE (ENV-10)<br/>2. Add raise(SIGSEGV) to LAVA-M triggers (ENV-3)<br/>3. Run 'make lava' and 'make riscv' to stage missing binaries (ENV-6)"]
    P2["Phase 2: Evaluation Tooling & Diagnostics<br/>1. Implement scripts/harvest_lava_bugs.py (ENV-3/4)<br/>2. Implement scripts/evaluate_campaign.py for Fig. 4/5/6 (ENV-4)<br/>3. Create scripts/setup_host.sh for cpufreq/core_pattern (ENV-9)"]
    P3["Phase 3: Campaign Orchestration & Cross-Arch<br/>1. Add -Q and persistent mode to run_campaign.sh (ENV-5)<br/>2. Harmonize harness canary assertions for ARM/RISC-V (ENV-8)<br/>3. Add uniform random control arm flag (ENV-2)"]
    P4["Phase 4: Advanced Operator Pool & Throughput<br/>1. Enrich operators.c with 32-bit values & dictionary tokens (ENV-2)<br/>2. Implement in-process C policy inference via SHM (ENV-1)"]

    P1 --> P2
    P2 --> P3
    P3 --> P4
```

### Verification Checkpoints
1. **Regression Baseline:**
   - Confirm all 8 C aggregator unit tests pass: `cd adaptive-fuzzer/c_mutator && ./test_agg`
   - Confirm all 178 Python tests pass: `pytest ppo_scheduler/tests dl_seed_optimizer/tests`
2. **Verify Seed Intactness (`ENV-10`):**
   ```bash
   ./adaptive-fuzzer/build/native/fuzzer_who corpus/lava_who/utmp.clean
   # Must process all 83 records without premature EOF truncation.
   ```
3. **Verify Crash Recording (`ENV-3`):**
   Trigger a known LAVA bug input; confirm AFL++ increments `saved_crashes` and writes a crash file to `crashes/id:000000,...`.
4. **Verify Build Completeness (`ENV-6`):**
   ```bash
   test -x adaptive-fuzzer/build/native/fuzzer_md5sum && \
   test -x adaptive-fuzzer/build/native/fuzzer_uniq && \
   test -x adaptive-fuzzer/build/native/fuzzer_who && echo "ALL LAVA TARGETS STAGED"
   ```
