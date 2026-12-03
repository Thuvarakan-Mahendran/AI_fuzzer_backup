# Codebase & Runtime Feasibility Analysis of `Consolidated_ENV_Solutions.md`

> **Scope:** Independent verification of the recommended solutions, smoke tests, validation steps, and deferral strategy in [Consolidated_ENV_Solutions.md](file:///home/captainalan2/Research/Consolidated_ENV_Solutions.md) against the live repository (`AFL++ 4.08c`, C custom mutator, binary IPC bridge, PPO/DL daemons, LAVA-M & Zephyr targets, and the local Linux host).  
> **Reference Audit:** [environmentIssues.md](file:///home/captainalan2/Research/environmentIssues.md) (Rev. 5, post-DL & post-PPO codebase state).

---

## 1. Executive Verdict & Readiness Summary

**Overall Verdict:** **Conditionally Implementable — Architecturally Sound, with 8 Concrete Codebase/Runtime Traps That Must Be Addressed During Implementation.**

1. **Deferring `ENV-1`, `ENV-5`, and `ENV-7` for an initial 12-hour native diagnostic campaign is sound.** Because `PPO-5/6` already raised the PPO IPC timeout to 10s (`PPO_IPC_TIMEOUT_MS = 10000`) and closed timed-out sockets safely, native execution (~600–1,000 execs/s, or ~25M–36M executions in 12 hours) will run stably without dropping rollouts or desynchronizing IPC frames, making it well-suited to stress-test the end-to-end C $\leftrightarrow$ IPC $\leftrightarrow$ PPO/DL pipeline.
2. **All seven active solutions (`ENV-2`, `ENV-3`, `ENV-4`, `ENV-6`, `ENV-8`, `ENV-9`, `ENV-10`) can be implemented to resolve their engineering defects**, *except* that **`ENV-2` alone will not solve LAVA-M 4-byte magic comparisons** (an inherent algorithmic limit of unguided single-edit operators without `cmplog` or dictionaries, which the plan itself acknowledges).
3. **However, direct inspection of the live repository, `AFLplusplus` 4.08c C sources, and local host state uncovered critical blockers and subtle traps**—including a silent `/dev/null` stdin bug on `modbus`/`uart`, an AFL++ 60-second empty `plot_data` gate that breaks short smoke tests, a missing `torch` package in system `python3`, an order-only `Makefile` dependency trap on `fuzzer_base64`, and non-existent helper functions referenced in `harness_modbus.c`—that **must** be handled for the smoke tests and 12-hour campaign to succeed for real.

### Summary Matrix Across All `ENV*` Items

| Issue | Plan Status | Resolves Issue for Real? | Smoke Test Viable as Written? | Key Codebase / Runtime Finding |
|---|---|---|---|---|
| **ENV-1** | Deferred | N/A (Deferred) | Yes (for 12h native) | Safe to defer: 10s timeout ([mutator.h](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L27)) prevents desync; expect ~25M–36M execs in 12h native run. |
| **ENV-2** | Active | **Mechanical: Yes / LAVA Magic: Partial** | Yes, after full 198-D sync | Requires coordinated update across 12+ C/Python files (`MSG_MUT_REQ` `283` $\to$ `307` B); remove even-byte offset masking; still cannot synthesize 4-byte LAVA magic values without `cmplog`/dicts. |
| **ENV-3** | Active | **Yes (Superior to `SIGSEGV`)** | Needs SHM + `clean_lava` | AFL++ redirects child `stdout`/`stderr` to `/dev/null` ([afl-forkserver.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-forkserver.c#L896-L897)), so SHM channel is mandatory; [who.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c#L8-L18) has both `#if 0` and `exit(0)` to remove; deduplicate saved witness files to protect disk. |
| **ENV-4** | Active | **Yes, with 3 AFL++ 4.08c fixes** | **Fails if smoke test $\le 60$s** | [afl-fuzz-stats.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c#L468) writes **zero rows** to `plot_data` during the first 60s; stock AFL++ lacks `productive_mutated_execs` unless local [AFLplusplus](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c) is instrumented and invoked directly. |
| **ENV-5** | Deferred | N/A (Deferred) | N/A (Native-only now) | Cleanly deferrable, **provided** `ENV-8` Step 4 decouples its native sanitizer selector from `ENV-5`. |
| **ENV-6** | Active | **Yes, after fixing `@@` bug** | **Modbus/UART fail with `@@`** | Compilers (`clang-14`, `afl-clang-fast`, `arm`/`riscv64` GCC) exist; `Makefile` order-only rules skip rebuilds unless `clean_lava` is run; [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L69) passes `@@` to stdin-reading `modbus`/`uart` harnesses! |
| **ENV-7** | Deferred | N/A (Deferred) | N/A | Does not affect 12-hour native campaigns. |
| **ENV-8** | Active | **Yes, with C accessor & care** | Yes (native + standalone QEMU) | `modbus_server.c` & `uart_async_rx.c` **already** contain Table III assertions; `modbus_rtu_get_context()` in [harness_modbus.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/harness_modbus.c#L102) **does not exist yet**; do **not** `abort()` on UART `g_fifo.count > 0`. |
| **ENV-9** | Active | **Yes on bare-metal host (`sudo`)** | Needs bypass opt-in for non-root | Host currently has `core_pattern = |/usr/share/apport/...` and governor `powersave`; removing bypass flags without `sudo setup_host.sh --apply` causes `afl-fuzz` to abort immediately. |
| **ENV-10** | Active | **Yes** | Needs `UART_FIFO_SIZE` & env fix | `afl_custom_fuzz()` returning `0` with `*out_buf = NULL` ([afl-fuzz-one.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-one.c#L1955-L1962)) skips oversized seeds cleanly; [uart_async_rx.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/uart_async_rx.c#L135) clamps at `512` B despite `640` B harness/seed; `AFL_CUSTOM_MUTATOR_MAX_SIZE` triggers AFL++ unknown-env warning. |

---

## 2. Five Cross-Cutting Blockers Uncovered in the Live Repository & Host

Before evaluating each `ENV` plan individually, five repository-wide findings affect **every** smoke test and the planned 12-hour native campaign:

### 2.1 Blocker 1 — Missing `torch` in Default `python3` ([run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L147-L160))
- **Codebase Reality:** [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L147) and [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L157) hardcode `python3`, which currently resolves to `/usr/bin/python3` where `import torch` raises `ModuleNotFoundError: No module named 'torch'`.
- **Consequence:** Both `ppo_daemon.py` and `dl_daemon.py` terminate on import, and `run_campaign.sh` aborts at line 177 (`[ERROR] Daemons failed to bind sockets within 10s`).
- **Required Fix:** Provision a dedicated Python environment (`venv`/conda) with `torch` and `numpy` installed, and parameterize `PYTHON_BIN="${PYTHON_BIN:-python3}"` in [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh) with a preflight `import torch, numpy` check.

### 2.2 Blocker 2 — Silent `/dev/null` Stdin Bug on `modbus` and `uart` ([run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L66-L75) vs. [afl-forkserver.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-forkserver.c#L901-L910))
- **Codebase Reality:**
  - [harness_modbus.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/harness_modbus.c#L79-L80) and [harness_uart.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/harness_uart.c#L104) define `int main(void)` (ignoring `argv` completely) and read testcases exclusively via `read(STDIN_FILENO, input_buf, sizeof(input_buf))` inside `while (__AFL_LOOP(1000))`.
  - However, [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L69) (`modbus`) and [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L74) (`uart`) set `EXTRA_ARGS="@@"`.
  - In AFL++ 4.08c ([afl-forkserver.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-forkserver.c#L901-L904)), passing `@@` sets `fsrv->use_stdin = false` and executes `dup2(fsrv->dev_null_fd, 0)`.
- **Consequence:** On every dry-run seed and every fuzzing execution, `fuzzer_modbus_native` and `fuzzer_uart_native` read `0` bytes (`EOF` from `/dev/null`), never parsing a single byte of any seed! When `EXTRA_ARGS=""` is used instead, `fsrv->use_stdin` stays `true` and [afl-forkserver.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-forkserver.c#L1562-L1566) properly `ftruncate()`s and `lseek(fd, 0, SEEK_SET)`s `fd 0` before every persistent loop iteration.
- **Required Fix:** Set `EXTRA_ARGS=""` for `modbus` and `uart` in [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L66-L75) (or add `argv[1]` file-open support when `argc > 1` in both harnesses).

### 2.3 Blocker 3 — Custom `AFL_*` Prefix Warning & Startup Delay ([afl-common.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-common.c#L741-L820))
- **Codebase Reality:** `ENV-10` Step 2 proposes `AFL_CUSTOM_MUTATOR_MAX_SIZE` (and [mutator.c](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L138) already reads `AFL_PPO_TIMEOUT_MS`). In AFL++ 4.08c, `check_environment_vars()` ([afl-common.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-common.c#L756-L820)) checks every `AFL_*` variable against `afl_environment_variables[]` in [envs.h](file:///home/captainalan2/Research/AFLplusplus/include/envs.h). Neither `AFL_CUSTOM_MUTATOR_MAX_SIZE` nor `AFL_PPO_TIMEOUT_MS` is in `envs.h`.
- **Consequence:** Unless `AFL_IGNORE_UNKNOWN_ENVS=1` is set, AFL++ logs `WARNF("Mistyped AFL environment variable: ...")` and sleeps 2 seconds at launch (and note `ENV-9` removes `AFL_QUIET`/bypasses!).
- **Required Fix:** Rename project-private variables to a non-`AFL_` prefix (e.g., `MUTATOR_MAX_SIZE_BYTES`, `PPO_IPC_TIMEOUT_MS`, matching `AI_BRIDGE_SOCK` in [env.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/env.sh#L45-L46)), or accept both while exporting `MUTATOR_*` from [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh).

### 2.4 Blocker 4 — Order-Only Prerequisite Trap in `make lava` ([Makefile](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L225-L305))
- **Codebase Reality:** All four LAVA-M rules in [Makefile](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L225-L305) declare **only** order-only directory prerequisites, e.g.:
  ```makefile
  $(FUZZER_BASE64): | $(BUILD_NATIVE) $(CORPUS_BASE64)
  ```
  They do **not** depend on `src/base64.c` or [lava_compat.h](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/lava_compat.h). Because `build/native/fuzzer_base64` already exists on disk, editing `base64.c` under `ENV-3` and running `make -C adaptive-fuzzer lava` will **not rebuild `fuzzer_base64`**.
- **Required Fix:** Add the target `.c` and `lava_compat.h` files as normal prerequisites in [Makefile](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L225-L305), and always run `make -C adaptive-fuzzer clean_lava lava` after `ENV-3` changes.

### 2.5 Blocker 5 — 12-Hour Disk Hygiene & Missing DL Checkpoint Flag ([run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L157-L160))
- **Codebase & Host Reality:**
  1. The workspace filesystem (`/dev/nvme0n1p7`) is currently **93% full (11 GB free)**, whereas `/dev/shm` has **7.7 GB free (0% used)**. If `ENV-3` saves a copy of every triggering input without deduplicating by `bug_id`, repeated triggers on 32–43 KB `who`/`base64` inputs will quickly exhaust the remaining 11 GB.
  2. In [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L157-L160), `dl_daemon.py` is started **without `--checkpoint "${CKPT_DIR}/dl_final.pt"`**, even though [dl_daemon.py](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L471-L480) already supports `--checkpoint` on clean shutdown! Passing `--checkpoint "${CKPT_DIR}/dl_final.pt"` preserves trained DQN weights after the 12-hour run.
  3. In [dl_daemon.py](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L156), `self.seed_traces` caches `(tokens, trace_len)` for every `seed_id` in RAM indefinitely (`512 * 8 B = 4 KB` per seed $\approx 40$ MB for 10,000 seeds—safe for 12h, though `/dev/shm/afl_dl_traces/` should be cleaned between campaigns in `run_campaign.sh` so stale `<seed_id>.trace` files from a prior campaign are never read during cold start!).

---

## 3. Assessment of the Deferral Strategy (`ENV-1`, `ENV-5`, `ENV-7`)

```mermaid
flowchart LR
    DEF["Defer ENV-1 (C SHM Inference), ENV-5 (QEMU CLI), ENV-7 (QEMU 7.2 / Cortex-M3)"]
    FIX["Implement Active ENV-10, ENV-6, ENV-9, ENV-8, ENV-3, ENV-2, ENV-4 + Fix Blockers 1-5"]
    RUN["Run 12h Native Diagnostic Campaign (base64 / who / modbus / uart)"]
    DIAG["Inspect PPO CSV/JSONL, DL Replay/Checkpoints, IPC Stability & Bug Events"]

    DEF --> FIX --> RUN --> DIAG
```

- **Why Deferral Works for the 12-Hour Diagnostic Goal:**
  - **`ENV-1` (IPC Latency):** On native targets, ~600–1,000 execs/s over 12 hours still yields **25M–43M executions** and **~200,000–330,000 synchronous PPO rollout updates** ($N = 128$). That is more than enough volume to expose any reward drift, entropy collapse, value divergence, normalizer instability, or DL replay buffer saturation before investing in C shared-memory MLP inference.
  - **`ENV-5` & `ENV-7` (QEMU Multi-Arch Orchestration & Toolchain Fidelity):** Isolating pipeline debugging on deterministic native x86_64 binaries avoids conflating RL/DL/IPC bugs with QEMU persistent-hook address or user-mode emulation quirks.
- **One Coupling to Watch:** `ENV-8` Step 4 ([Consolidated_ENV_Solutions.md](file:///home/captainalan2/Research/Consolidated_ENV_Solutions.md#L377)) mentions adding a sanitizer selector *"alongside the ENV-5 architecture selector"*. Since `ENV-5` is deferred, implement the native sanitizer flag (`SANITIZER_MODE=asan|none`) standalone in `run_campaign.sh` now, and test ARM/RISC-V builds in `ENV-6`/`ENV-8` via direct standalone `afl-qemu-trace` smoke checks.

---

## 4. Issue-by-Issue Deep Analysis of Active Recommended Solutions

---

### 4.1 `ENV-2` — Expand Mutation Operator Pool (`14` $\to$ `18` Operators, `192-D` $\to$ `198-D` State)

#### Feasibility & Codebase Alignment
**Mechanically 100% implementable**, provided every hardcoded dimension across C, IPC, and Python is updated atomically:
1. **C Mutator & Aggregator:**
   - [operators.h](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.h#L22-L38): Append `OP_ARITH_INC_32 = 14`, `OP_ARITH_DEC_32 = 15`, `OP_INTERESTING_16 = 16`, `OP_INTERESTING_32 = 17`, set `TOTAL_OPERATORS = 18`, and define `MUT_INTERESTING_16[]` / `MUT_INTERESTING_32[]`.
   - [operators.c](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.c#L101-L127): **Subtle alignment trap in existing code:** lines 104 & 114 mask 16-bit offsets with `& ~(size_t)1` (even offsets only). For `OP_ARITH_*_32`, `OP_INTERESTING_16`, and `OP_INTERESTING_32`, **do not force 2- or 4-byte alignment**—use `rand_off(size - 3)` (when `size >= 4`) with `memcpy` and test both native little-endian and byte-swapped interesting values, because protocol fields and LAVA-M magic checks occur at unaligned byte offsets!
   - [aggregator.h](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L27-L45) & [aggregator.c](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L181-L206): Set `PPO_STATE_SCHEMA_VERSION = 3`, `HISTORY_DIM = 70`, `ACTIVE_OPERATORS = 18`, `OPERATOR_BLOCK_SLOTS = 18`, `HIST_USAGE_OFFSET = 0`, `HIST_SUCCESS_OFFSET = 18`, `HIST_LAST_OP_OFFSET = 36`, `HIST_TELEM_OFFSET = 54`, and **remove the hardcoded `+ 14` / `+ 15` zero-assignments** in [aggregator.c](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L188-L201).
2. **Binary IPC Wire Format:**
   - [protocol.h](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L138-L146): Change `float history_vec[64]` $\to$ `float history_vec[70]`. Payload size changes from `283` bytes to **`307` bytes** (`1 + 4 + 16 + 280 + 1 + 4 + 1`).
   - [socket_server.py](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py#L43): Update `MUT_REQ_FMT = "<B f 16s 70f B I B"` (`307` B) and remove/reject legacy `278`/`283`-byte fallback unpacking so mismatched binaries fail fast as required by Step 4.
3. **Python PPO Modules (Hidden Hardcoded `192` / `16` Sites to Update):**
   - [config.py](file:///home/captainalan2/Research/ppo_scheduler/config.py#L13-L29): `DEFAULT_ACTION_DIM = 18`, `PPO_STATE_SCHEMA_VERSION = 3`, `STATE_DIM = 198` (and update `_validate()` which currently asserts `STATE_DIM == 192`).
   - [state_preprocessor.py](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L20-L48): Update `STATE_DIM = 198`, slice constants `[128:146]`, `[146:164]`, `[164:182]`, `[182:198]`, and `validate_state()` default `action_dim = 18`.
   - [environment.py](file:///home/captainalan2/Research/ppo_scheduler/environment.py): Expand `_BASE_SUCCESS_PROBS` from 16 to **18** entries and update mock observation assembly to `198-D` (while keeping unit tests with smaller explicit `action_dim` working by sizing operator blocks to `max(18, action_dim)` or `18`).
   - [networks.py](file:///home/captainalan2/Research/ppo_scheduler/networks.py), [buffer.py](file:///home/captainalan2/Research/ppo_scheduler/buffer.py), [agent.py](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L590-L635), [ppo_daemon.py](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L85-L104): Update `state_dim` defaults (`192` $\to$ `198`), `load()` validation (`state_dim == 198`, `state_schema_version == 3`), and `OP_NAMES` (18 labels) in `ActionOutcomeMonitor`.
   - **DL Module Check:** Confirmed—`dl_seed_optimizer` consumes edge-ID traces (`uint16_t` tokens) and has **zero dependency** on `TOTAL_OPERATORS` or `198-D` PPO states.

#### Will `ENV-2` Resolve the Issue "For Real"?
- **For Modbus, UART, `uniq`, and `who` boundary logic:** **Yes**—16/32-bit interesting integers and 32-bit $\pm 1$ arithmetic genuinely unlock multi-byte length/counter branches.
- **For LAVA-M 4-byte magic gates (`0x6c617661 - bug_num`):** **No (Partial only).** Notice in [afl-fuzz-one.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-one.c#L1993) that AFL++ resets `memcpy(out_buf, in_buf, len)` after **every single `afl_custom_fuzz()` call**! Single mutations do not stack unless an intermediate mutant discovers a new bitmap edge and enters the queue. Since LAVA-M checks full 32-bit equality (`0x6c617564 == lava_get(253)`) in a single branch without intermediate byte-by-byte coverage feedback, 18 unguided single-edit operators without `cmplog` (`-c`) or target dictionaries will still rarely trigger new LAVA magic gates from scratch. Keep expectations realistic when analyzing 12-hour LAVA-M bug counts!

---

### 4.2 `ENV-3` — Non-Crashing LAVA-M Bug Observation & Generalized Fault Feedback

#### Feasibility & Why This Plan Is Strictly Better Than `raise(SIGSEGV)`
Rejecting artificial `raise(SIGSEGV)` is **scientifically and technically superior**:
1. Our empirical test on `fuzzer_base64` with `utmp-fuzzed-235.b64` proved that a single execution can traverse `lava_get()` **multiple times** (and potentially trigger multiple distinct bug IDs in one pass on `who` or `base64`); forced `SIGSEGV` kills the process on the very first hit and distorts downstream coverage.
2. **Why Shared Memory (Step 3) Is Mandatory:** In [afl-forkserver.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-forkserver.c#L894-L899), AFL++ redirects child `stdout` (`fd 1`) and `stderr` (`fd 2`) to `/dev/null`! Thus `dprintf(1, "Successfully triggered bug %d...")` is **invisible** during live fuzzing; only a shared-memory channel survives across `fork()` and crashes.

#### Concrete Implementation Traps & Required Refinements
1. **`who.c` Has BOTH `#if 0` AND `exit(0)` ([who.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c#L8-L18)):**
   When restoring bug reporting in `who.c` (Step 2), you must remove `#if 0 ... #endif`, replace `printf(...)` with `dprintf(1, ...)` (so `harvest_lava_bugs.py` stdout replay works identically across all 4 LAVA targets!), **and delete `exit(0);` at line 13** so `who` continues scanning remaining `struct utmp` records!
2. **Forkserver Lifecycle for the SHM Bug Channel (Step 3):**
   - Because AFL++ starts the forkserver **before `main()`**, the target's SHM attachment should live in a `__attribute__((constructor))` function (can be included cleanly via [lava_compat.h](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/lava_compat.h), which [Makefile](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L203) already force-includes via `-include .../lava_compat.h` across all 4 LAVA-M builds!).
   - Use a non-`AFL_` env var (e.g., `LAVA_BUG_SHM_PATH=/dev/shm/lava_bugs_<run_id>`) containing a compact per-execution header (`uint64_t exec_seq; uint32_t count; uint32_t bug_ids[64]; uint8_t overflow;`).
3. **Exact Hook Timing for Input Retention & Attribution in [mutator.c](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c) (Steps 3–8):**
   - In `afl_custom_fuzz()` ([mutator.c](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L303-L330)): right **before** returning `mutated_len`, clear the per-execution SHM slot (`count = 0`), increment `exec_seq`, and store `state->last_mutated_len = mutated_len` (`state->out_buf` already holds the exact bytes until the next `afl_custom_fuzz()`!).
   - In the **next** call to `select_next_action()` ([mutator.c](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L58-L84))—and once more inside `afl_custom_deinit()` so the final execution of a campaign is never lost—read the SHM slot **before** `agg_compute_reward()`.
   - **Critical Calibration/Trim Guard:** Between two `afl_custom_fuzz()` calls, AFL++ may run `calibrate_case()` or `trim_case()` if the mutant discovered new coverage! If `lava_get()` only appends to SHM when `count < 64` (deduplicating `bug_num` within the slot), calibration re-runs of the *same* mutant merely re-report the *same* `bug_num`, keeping attribution to `state->last_action` and `state->agg.last_fuzzed_entry` accurate!
   - **Disk Protection Rule (Step 4):** Save the witness input (`state->out_buf[0..last_mutated_len]`) to `${OUT_DIR}/lava_bugs/bug_<id>.bin` **only on the first campaign sighting** of `bug_id` (using a static/heap bitset over validated IDs), never on duplicate triggers!
4. **Validated Oracle Lookup (Step 4):**
   - Ground-truth `validated_bugs` lists already exist in `/home/captainalan2/Research/lava_corpus/LAVA-M/{base64,md5sum,uniq,who}/validated_bugs`. Note that LAVA source trees contain unvalidated `lava_get()` IDs beyond `validated_bugs`; pass `--oracle-file` / `LAVA_VALIDATED_BUGS_FILE` so `I_bug` strictly credits validated IDs (while logging any unvalidated triggers separately in `bug_events.jsonl`).
5. **DL Curation Nuance in `crash_only` vs. `generalized_fault` Mode (Step 9 vs. Line 153):**
   - In [dl_daemon.py](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L269), curation currently checks `if (total_reward > 0.0 or round_obj.found_crash) and round_obj.length > 0:`.
   - To keep `crash_only` mode strictly paper-aligned (as required by line 153: *"in `crash_only` mode, bug-only discoveries remain evaluation events"*), gate replay retention on `(total_reward > 0.0 or round_obj.found_qualifying_fault)` where `found_qualifying_fault = found_crash` in `crash_only` mode and `(found_crash or found_new_bug)` in `generalized_fault` mode! Do **not** push zero-reward bug-only transitions into the DQN replay buffer when running `crash_only` mode.

---

### 4.3 `ENV-4` — Single-Campaign Evaluation & Comparative Reporting

#### Three Critical AFL++ 4.08c Traps Discovered in [afl-fuzz-stats.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c)
1. **Trap 1 — `plot_data` Is Empty for Campaigns $\le 60$ Seconds (Affects Step 8 Smoke Tests!):**
   Inspection of [afl-fuzz-stats.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c#L467-L470) reveals:
   ```c
   if (unlikely(!afl->force_ui_update &&
                (... || !afl->queue_cycle ||
                 get_cur_time() - afl->start_time <= 60000))) {
     return;
   }
   ```
   AFL++ 4.08c suppresses **all** `plot_data` rows during the first **60,000 ms (60s)** and before `queue_cycle >= 1`!
   - **Impact on Step 8:** Any 15s–60s smoke test will produce a header-only `plot_data` file!
   - **Required Adjustment:** Run Step 8 smoke tests for **$\ge 75\text{–}90$ seconds**, and make `evaluate_campaign.py` fall back cleanly to `fuzzer_stats` (`run_time`, `edges_found`, `total_edges`) for single-point summaries if `plot_data` has 0 data rows.
2. **Trap 2 — Exact 13-Column `plot_data` & `fuzzer_stats` Schema in AFL++ 4.08c:**
   Even the C comment inside `afl-fuzz-stats.c:486-488` is outdated (lists 11 columns), whereas `fprintf` at [afl-fuzz-stats.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c#L490-L497) actually writes **13 comma-separated columns**:
   `# relative_time, cycles_done, cur_item, corpus_count, pending_total, pending_favs, map_size, unique_crashes, unique_hangs, max_depth, execs_per_sec, total_execs, edges_found` (where `map_size` has a trailing `%` and `edges_found` is column index `12`).  
   Meanwhile, `fuzzer_stats` ([afl-fuzz-stats.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c#L323-L324)) natively exports **both** `edges_found` and **`total_edges`** (the exact instrumented edge count registered by `afl-clang-fast`!), giving `ENV-4` Step 3 a built-in, deterministic edge-coverage denominator (`edges_found / total_edges * 100`) for all native `afl-clang-fast` binaries!
3. **Trap 3 — Baseline Parity for `productive_mutated_execs` (Step 4):**
   In stock AFL++ (`AFL_CUSTOM_MUTATOR_LIBRARY` unset), `libmutator.so` / `aggregator.c` is **not loaded**, and stock `fuzzer_stats` does **not** record `productive_mutated_execs` (only `corpus_found`, which counts saved queue entries and misses crash/hang-only coverage hits, and `execs_done`, which includes dry-run/calibration/trimming).
   - **How to Implement Step 4 for Real:** We verified that `/home/captainalan2/Research/AFLplusplus/afl-fuzz` (`943,328` B, writable by user) is the exact build of `/usr/local/bin/afl-fuzz` (read-only). Adding two `u64` counters (`total_mutated_execs`, `productive_mutated_execs`) inside `common_fuzz_stuff()` ([afl-fuzz-one.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-one.c)) gated on `afl->stage_name` excluding calibration/trim, printing them in [afl-fuzz-stats.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c), rebuilding `make -C AFLplusplus`, **and updating `run_campaign.sh` to invoke `"${RESEARCH_DIR}/AFLplusplus/afl-fuzz"` instead of bare `afl-fuzz`** gives 100% identical accounting in both stock AFL++ and adaptive modes!

---

### 4.4 `ENV-6` — Build & Stage Missing Target Artifacts (`md5sum`, `uniq`, `who`, `riscv`)

#### Toolchain & Build Verification
- **Compilers Verified Present on Host:**
  - `/usr/local/bin/afl-clang-fast` + `/usr/lib/llvm-14/bin/clang` (`clang-14`)
  - `/usr/bin/arm-linux-gnueabihf-gcc`
  - `/usr/bin/riscv64-linux-gnu-gcc`
- **LAVA-M Source Trees Verified:** Pre-existing Autotools `Makefile`s already exist in `targets/lava_m/{base64,md5sum,uniq,who}/coreutils-8.24-lava-safe/`, and `-DSLOW_BUT_NO_HACKS=1 -include .../lava_compat.h` ([Makefile](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L202-L203)) already resolves glibc 2.35+ `freadseek.c` and `<sys/sysmacros.h>` incompatibilities.
- **Harnesses Verified:** Both [harness_modbus.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/harness_modbus.c#L118-L121) and [harness_uart.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/harness_uart.c#L127-L130) already implement `__AFL_INIT()` and `while (__AFL_LOOP(1000))`, and reset all static state per iteration inside `modbus_rtu_fuzz_inject()` and `uart_mock_inject()`.
- **Two Caveats for Step 5 Validation:**
  1. Fix Blocker 2 (`EXTRA_ARGS=""` for `modbus` and `uart` in `run_campaign.sh`) before testing AFL++ forkserver/persistent execution on `modbus` and `uart`.
  2. When smoke-testing `build/riscv/fuzzer_{modbus,uart}_riscv` with `build/qemu_riscv_bin/afl-qemu-trace`, test **ordinary QEMU forkserver execution** (`afl-fuzz -Q` without `AFL_QEMU_PERSISTENT_ADDR`), as `ENV-6` Step 5 wisely notes.

---

### 4.5 `ENV-8` — Cross-Architecture Sanitizer Asymmetry & Harness Assertions

#### Critical Codebase Findings (Avoid Breaking Existing Assertions or Build!)
1. **Existing Table III Assertions Are Already Active in Target Sources:**
   - [modbus_server.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/modbus_server.c#L333-L559) **already** contains `__ASSERT(coil_addr < 1000U, ...)` (FC05, FC15) and `__ASSERT(reg_addr < 1000U, ...)` (FC06, FC16), and [modbus_rtu.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/modbus_rtu.c#L251) **already** checks `__ASSERT_NO_MSG(ctx->tx_adu.length <= sizeof(ctx->tx_adu.data))`.
   - [uart_async_rx.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/uart_async_rx.c#L296-L328) **already** raises `SIGSEGV` (`*NULL = 0xFF`) on `PollingMisalignment` and `BufferOverflow`, plus `__ASSERT_NO_MSG` checks at lines 476, 494, 541, 561.
   - However, because `__ASSERT` maps to standard `<assert.h>` `assert(cond)` ([zephyr_compat.h](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/include/zephyr_compat.h#L453-L454)), **Step 3's requirement to guard against `-DNDEBUG` is spot-on**: replace `assert(cond)` in `__ASSERT` / `__ASSERT_NO_MSG` (or harness invariant macros) with an unconditional `do { if (!(cond)) { fprintf(stderr, ...); abort(); } } while (0)` so `-DNDEBUG` can never compile them out!
2. **Step 1 Trap (`harness_modbus.c` lines 92–105):**
   [harness_modbus.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/harness_modbus.c#L102-L103) references `modbus_rtu_get_context()`, which **does not exist** (`g_ctx` is `static` in [modbus_rtu.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/modbus/modbus_rtu.c#L64)). To implement Step 1 cleanly, export `const struct modbus_context *modbus_rtu_get_context(void) { return &g_ctx; }` from `modbus_rtu.c`, declare it in `zephyr_compat.h`, and check genuine post-dispatch invariants (`ctx->cfg->uart_buf_ctr <= MODBUS_MAX_FRAME_SIZE`, `ctx->rx_adu.length <= MODBUS_MAX_FRAME_SIZE`, `ctx->tx_adu.length <= MODBUS_MAX_FRAME_SIZE`).
3. **Step 2 Trap (`harness_uart.c` lines 65–85 — False-Positive Crash Hazard!):**
   - Checking `if (!uart_mock_all_consumed()) abort();` (`g_async_rx.pending_bytes == 0`) **is valid** because `uart_mock_process()` runs a bounded drain loop ([uart_async_rx.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/uart_async_rx.c#L381-L400)) before returning.
   - **Do NOT `abort()` when `g_fifo.count > 0` or `uart_mock_claimed_total() < injected`!** Looking at [uart_async_rx.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/uart_async_rx.c#L351-L356), whenever an input contains $> 256$ non-`0x00`/non-`0xFF` bytes, all 4 sub-buffers (`4 * 64 = 256` B) fill up, triggering normal recoverable slab starvation (`break;` with remaining bytes left in `g_fifo`). Crashing on `g_fifo.count > 0` would flood AFL++ with false crashes on ordinary inputs!
4. **Step 4 (`ASAN_OPTIONS` Compatibility):**
   When exporting `ASAN_OPTIONS` in `run_campaign.sh` for native ASan builds (`fuzzer_modbus_native`, `fuzzer_uart_native`), always include `abort_on_error=1:symbolize=0:detect_leaks=0` (required by [afl-fuzz.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz.c#L250-L251), and prevents overriding `__asan_default_options()` leak suppression in persistent mode).

---

### 4.6 `ENV-9` — Host Preflight, Setup/Restore & Removal of Unconditional Bypasses

#### Live Host Inspection Results
Probing the current Linux machine (`Linux 6.8.0-149-generic x86_64`) revealed:
- `/proc/sys/kernel/core_pattern`: **`|/usr/share/apport/apport -p%p -s%s -c%c -d%d -P%P -u%u -g%g -F%F -- %E`** (piped crash handler active!).
- `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`: **`powersave`** (`cpufreq` sysfs exists and is currently in `powersave` mode!).

#### Practical Implication for Smoke Tests vs. 12-Hour Campaign
1. **On the Bare-Metal Host Terminal (with `sudo`):** `sudo ./adaptive-fuzzer/scripts/setup_host.sh --apply` will succeed in setting `core_pattern` to `core` and CPU governors to `performance`, allowing `AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES` and `AFL_SKIP_CPUFREQ` to be **completely unset** (`unset AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES AFL_SKIP_CPUFREQ`) for the 12-hour campaign!
2. **Inside Unprivileged/Sandboxed Sessions (`no_new_privs` / without `sudo`):** Writing `/proc/sys/kernel/core_pattern` or `scaling_governor` is blocked by kernel permissions, and `afl-fuzz` **will immediately FATAL-abort** if those two `AFL_*` bypasses are unset while `apport` and `powersave` are active.
3. **Verdict on `ENV-9` Design:** Step 3 & Step 4's design—unsetting bypass flags by default, failing fast in `setup_host.sh --check` during formal runs, and requiring an explicit, logged flag (e.g., `--dev-allow-host-bypasses`) when running unprivileged smoke tests—is **100% realistic and necessary** on this exact machine. Also ensure CPU core allocation leaves cores free for `ppo_daemon.py` and `dl_daemon.py` when AFL++ binds to a core (`AFL_NO_AFFINITY` unset).

---

### 4.7 `ENV-10` — Dynamic Per-Target Mutator Buffer Sizing

#### Verification Against AFL++ 4.08c Custom Mutator Internals
1. **Allocator Compatibility (Step 3):** Checked [afl-fuzz-one.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-one.c#L1949-L1994): AFL++ treats `mutated_buf` (`*out_buf`) as mutator-owned memory and never frees or reallocates it. Using `malloc()` in `afl_custom_init()` and `free()` in `afl_custom_deinit()` is completely valid.
2. **Exact Oversized-Seed Skip Behavior & PPO/DL Safety (Step 4):**
   In [afl-fuzz-one.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-one.c#L1955-L1960):
   ```c
   if (unlikely(!mutated_buf)) {
     break;
   }
   ```
   - When `buf_size > effective_max` in `afl_custom_fuzz()`, setting `*out_buf = NULL; return 0;` **before** calling `select_next_action(data)` cleanly exits the custom-mutator stage for that oversized seed in a single step (whereas setting `*out_buf = data->out_buf; return 0;` would spin uselessly through all `stage_max` iterations!).
   - Because `select_next_action(data)` is **not** called on the skipped seed, no phantom PPO action is sampled, `data->has_pending_action` preserves any uncollected reward from the preceding valid execution, and `MSG_DL_REWARD` counts remain 100% accurate.
   - For `buf_size == 0`, return `0` with `*out_buf = NULL` before `select_next_action(data)` as well.
3. **UART `640` B vs. `512` B Codebase Mismatch (Steps 1, 6, 7):**
   - [harness_uart.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/harness_uart.c#L59) reads up to `HARNESS_BUF_SIZE = 640U` bytes (matching `corpus/uart_seeds/stream_640b.bin`), **but** [uart_async_rx.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/uart_async_rx.c#L135) defines `#define UART_FIFO_SIZE 512U` and clamps `if (len > UART_FIFO_SIZE) len = UART_FIFO_SIZE;` at line 227!
   - **Resolution:** Either raise `UART_FIFO_SIZE` to `640U` in [uart_async_rx.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/uart_async_rx.c#L135) so `stream_640b.bin` is processed without internal truncation, or set the UART campaign limit to `512` bytes and exclude/replace `stream_640b.bin` in corpus validation!
4. **AFL++ CLI Size Matching & Env Var Naming (Steps 2 & 6):**
   - Installed `afl-fuzz` 4.08c supports `-G <maxlength>` (verified via `afl-fuzz -h`; default `1048576` = 1 MiB). Pass `-G "$TARGET_MAX_SIZE"` to `afl-fuzz` in `run_campaign.sh` so stock AFL++ and adaptive AFL++ enforce identical maximum generated input lengths!
   - Use `MUTATOR_MAX_SIZE_BYTES` (or also set `AFL_IGNORE_UNKNOWN_ENVS=1` if keeping `AFL_CUSTOM_MUTATOR_MAX_SIZE`) per Blocker 3 (§2.3).
5. **Telemetry & Operator Safety at 1 MiB (Step 5):**
   - `operators.c` uses `size_t` throughout (`OP_BLOCK_DEL`, `OP_BLOCK_INS`, `OP_SPLICE`); one performance note at `1 MiB` (`base64` / `who`): `rand()` on Linux glibc has `RAND_MAX = 2147483647` ($2^{31}-1 \gg 10^6$), so `rand() % size` does **not** wrap at 1 MiB (unlike 15-bit `RAND_MAX` platforms), though `OP_BLOCK_DEL` `del_len = 1 + rand() % (size - off)` deletes on average half the remaining file on large seeds—acceptable, and bounds-safe.
   - In [aggregator.c](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L264), `LIVE_TELEM_SEED_LEN_NORM` divides by `4096.0f` and applies `clamp_unit()`, which is memory- and NaN-safe (saturating to `1.0f` for seeds $> 4$ KB; optionally rescale to `log2f(1.0f + cur_seed_len) / 20.0f` during `ENV-2`'s schema v3 bump so PPO distinguishes 4 KB vs. 32 KB seeds).

---

## 5. Recommended Dependency-Safe Implementation Sequence Before the 12h Campaign

Because `ENV-2` and `ENV-3` both touch `protocol.h`, `aggregator.h`, `socket_server.py`, and `ppo_daemon.py`, and `ENV-3` + `ENV-8` require target rebuilds under `ENV-6`, implementing the 7 active items in strict numerical order (`2 -> 3 -> 4 -> 6 -> 8 -> 9 -> 10`) would cause redundant rebuilds and double IPC schema migrations. Execute them in the following 4 stages instead:

1. **Stage 1 — Runtime & Input Integrity Foundation (`Blockers 1–3`, `ENV-10`, `ENV-9`):**
   - Provision Python `torch`/`numpy` (`PYTHON_BIN`), fix `EXTRA_ARGS=""` for `modbus`/`uart` + `--checkpoint` for `dl_daemon.py` + `/dev/shm/afl_dl_traces` cleanup in [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh).
   - Implement `ENV-10` per-target `effective_max` + `-G` flag (aligning `UART_FIFO_SIZE = 640U`) and `ENV-9` `setup_host.sh` (`--check` / `--apply` / `--restore` + opt-in dev bypass).
2. **Stage 2 — Target Instrumentation, Harnesses & Artifact Staging (`ENV-3` target side, `ENV-8`, `ENV-6`):**
   - Add SHM bug-event hook in [lava_compat.h](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/lava_compat.h) and restore bug reporting (without `exit(0)`) across `base64.c`, `md5sum.c`, `uniq.c`, `who.c`.
   - Implement `modbus_rtu_get_context()`, `NDEBUG`-proof harness assertions, and sanitized vs. unsanitized native targets in [Makefile](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile) (`ENV-8`), fix `make lava` prerequisites, and run `make clean_lava lava native arm riscv` (`ENV-6`).
3. **Stage 3 — Unified IPC, Aggregator & RL/DL Schema v3 (`ENV-2` + `ENV-3` feedback side):**
   - Perform **one** coordinated schema v3 update across `operators.{h,c}`, `aggregator.{h,c}`, `protocol.h`, `socket_server.py`, `ppo_scheduler/*`, and `dl_daemon.py` combining the 18-operator / `198-D` PPO state (`ENV-2`) with `found_new_bug` / `generalized_fault` vs. `crash_only` modes (`ENV-3`).
4. **Stage 4 — Campaign Telemetry, Evaluators & ≥90s Smoke Validation (`ENV-4` + `ENV-3` harvester):**
   - Add `total_mutated_execs` / `productive_mutated_execs` to local [AFLplusplus](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c), implement `manifest.json`, `harvest_lava_bugs.py`, `evaluate_campaign.py`, and `plot_evaluation.py`, and run **90-second smoke tests** (past AFL++'s 60s `plot_data` gate) before launching the 12-hour native campaign.


---

## 6. Clarification & Suitability Analysis: Phased Research Execution Plan (5–15m $\to$ 30–60m $\to$ 12h)

### 6.1 Verdict: **Highly Suitable — Strongly Recommended With Two Codebase-Derived Adjustments**

Running **Phase 1 (5–15 min native smoke campaign)** followed by **Phase 2 (30–60 min native integration campaign)** before committing to a **12-hour campaign** is **strongly suitable and aligned with the repository's internal timers, rollout horizons, and host constraints**.

Mapping those exact time windows against the live codebase parameters (assuming ~750 execs/s average native adaptive throughput) confirms what each phase actually exercises—and exposes **two important timing/threshold behaviors** to account for when judging pass/fail:

| Subsystem / Mechanism | Codebase Threshold / Timer | Phase 1: 5–15 min (`300–900s`, ~225k–675k execs) | Phase 2: 30–60 min (`1,800–3,600s`, ~1.35M–2.7M execs) |
|---|---|---|---|
| **AFL++ `plot_data` Logging** | `> 60,000 ms` & `queue_cycle >= 1` ([afl-fuzz-stats.c](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c#L468)) | ✔️ **Cleared** ($5\times\text{–}15\times$ past 60s gate); verifies `evaluate_campaign.py` timeline parsing. | ✔️ **Dense timeline** (~30–60+ rows) verifying steady-state coverage & throughput trends. |
| **PPO Synchronous Updates** | `ROLLOUT_LENGTH = 128` ([config.py](file:///home/captainalan2/Research/ppo_scheduler/config.py#L72)) | ✔️ **~1,750–5,270 updates**; verifies `initial_kl == 0.0`, KL early stopping, and `ppo_epoch_metrics.csv`. | ✔️ **~10,500–21,000 updates**; exposes medium-horizon entropy collapse (`PPO-9`) or critic drift. |
| **PPO Operator Monitoring** | `1,280` steps / window ([ppo_daemon.py](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L208)) | ✔️ **~175–525 JSONL windows** in `ppo_action_monitoring.jsonl`. | ✔️ **~1,050–2,100 JSONL windows**; sufficient to verify per-operator coverage/bug attribution. |
| **PPO Periodic Checkpoints** | Every `300.0s` (5 min), retain `3` ([config.py](file:///home/captainalan2/Research/ppo_scheduler/config.py#L115-L119)) | ⚠️ **5 min (`300s`) is borderline** (races `-V 300` exit); **10–15 min** guarantees 1–2 periodic saves + `ppo_final.pt`. | ✔️ **6–12 periodic saves** — **first phase that exercises `CHECKPOINT_RETENTION_COUNT = 3` pruning!** |
| **DL Seed Trace Scoring** | Per seed switch + `CACHE_TTL = 30s` ([config.py](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L126)) | ✔️ Verifies `/dev/shm/afl_dl_traces/*.trace`, `MSG_TRACE_SUBMIT`, Q-cache expiry, and `ActiveSeedRound` flushing. | ✔️ Verifies sustained `/dev/shm` trace I/O and `self.seed_traces` RAM footprint across queue cycles. |
| **DL DQN Gradient Updates** | `MIN_BUFFER_SIZE = 1,000` positive-reward seed rounds ([config.py](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L86)) | ⚠️ **Likely `0` gradient steps!** Only positive-reward *seed rounds* enter `ReplayBuffer` ([dl_daemon.py](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L269)). | ⚠️ **May still remain `< 1,000` transitions** on smaller targets (`modbus`, `uart`, `base64`), or spike unthrottled once $\ge 1,000$! (See §6.2). |
| **Disk & RAM Extrapolation** | `11 GB` free on `/`, `7.7 GB` free on `/dev/shm` | Quick sanity check against runaway crash/witness logging. | ✔️ **1/24th to 1/12th scale model of 12h** — multiplying disk/RAM delta by $12\times\text{–}24\times$ directly predicts 12h safety. |

---

### 6.2 Two Critical Codebase Clarifications for Phase 1 & Phase 2

1. **Set Phase 1 to 10–15 Minutes (Not 5 Minutes Sharp):**
   - In [config.py](file:///home/captainalan2/Research/ppo_scheduler/config.py#L115), `CHECKPOINT_INTERVAL_SECONDS` is `300.0`s (5 minutes), checked only at rollout boundaries (`N = 128`). A 5-minute (`-V 300`) run can exit via `SIGTERM` milliseconds before the first periodic checkpoint fires, testing only `ppo_final.pt` on shutdown.
   - Running Phase 1 for **10 minutes (`600s`)** guarantees at least one live mid-run `ppo_latest.pt` + `ppo_update_XXXX.pt` write, while **Phase 2 (30–60 min)** is still essential because checkpoint pruning (`CHECKPOINT_RETENTION_COUNT = 3`, requiring $\ge 4$ saves = $\ge 20$ min) is **never** exercised in Phase 1.

2. **Watch `DLConfig.MIN_BUFFER_SIZE = 1,000` & `BackgroundDQNWorker` Pacing in Phase 2:**
   - Because `DL-7` + `DL-10` changed `DLDaemon` to push **one transition per completed positive-reward seed round** ([dl_daemon.py](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L265-L280)) rather than one per mutation execution, `ReplayBuffer` grows at the rate of *productive seed rounds* (often ~50–400 transitions in 30–60 minutes on `modbus`, `uart`, or `base64`).
   - With `MIN_BUFFER_SIZE: int = 1_000` in [config.py](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L86) ([trainer.py](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L121)), **`DQNTrainer.gradient_steps` will legitimately stay `0` during Phase 1—and potentially throughout Phase 2—unless $> 1,000$ productive seed rounds occur!**
   - Conversely, inspect [dl_daemon.py](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L108-L118): the moment `len(buffer) >= MIN_BUFFER_SIZE`, `BackgroundDQNWorker._worker_loop()` calls `train_step()` every `1 ms` (`time.sleep(0.001)`) without checking `TRAIN_INTERVAL = 4` ([config.py](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L91)), which will spin ~500–1,000 gradient updates/sec continuously on a static buffer and consume heavy CPU/GPU!
   - **Actionable Recommendation Before Phase 2:** Lower `MIN_BUFFER_SIZE` for seed-round transitions (e.g., `64` or `128` productive seed rounds, still $\ge 2 \times \text{BATCH\_SIZE}$) **and** gate `BackgroundDQNWorker` so it runs `1` gradient step per `TRAIN_INTERVAL` (`4`) newly pushed transitions (matching `config.py:91`). That way, Phase 2 (30–60 min) genuinely validates live DQN training, Q-cache step invalidation (`CACHE_MAX_STEPS = 100`), and CPU/GPU resource steadiness before the 12-hour run.

---

### 6.3 Concrete Gate Checklist Between Phase 1, Phase 2, and the 12-Hour Campaign

- **Phase 1 Gate (10–15 min native run — Go/No-Go for Phase 2):**
  - [ ] `setup_host.sh --check` passes, `manifest.json` created, both sockets bind cleanly.
  - [ ] `fuzzer_stats` shows `execs_done > 0` and non-zero `edges_found` (confirming stdin/`@@` and `ENV-10` seed sizes work).
  - [ ] `plot_data` has $\ge 1$ data rows; `evaluate_campaign.py` & `plot_metrics.py` run without errors.
  - [ ] `ppo_rollout_metrics.csv`, `ppo_epoch_metrics.csv`, and `ppo_action_monitoring.jsonl` contain finite non-zero losses and all 18 operator columns (`ENV-2`).
  - [ ] `ppo_latest.pt`, at least one `ppo_update_XXXX.pt`, `ppo_final.pt`, and `dl_final.pt` exist and pass `weights_only=True` / checkpoint load verification.
  - [ ] `dl_daemon` log confirms non-zero `MSG_TRACE_SUBMIT` queries, `MSG_DL_REWARD` messages, and `ReplayBuffer` insertions (`len(buffer) > 0`).

- **Phase 2 Gate (30–60 min native run — Go/No-Go for 12-Hour Campaign):**
  - [ ] Exactly `3` `ppo_update_XXXX.pt` files remain in `checkpoints/` (confirming `CHECKPOINT_RETENTION_COUNT = 3` rotation works).
  - [ ] Policy entropy in `ppo_rollout_metrics.csv` remains healthy (no collapse to a single degenerate operator) and `initial_kl <= 1e-5` holds across all ~10k–20k updates without rollbacks or IPC socket timeouts.
  - [ ] DQN `gradient_steps` advances proportionally to new replay insertions (without pinning CPU/GPU in an unthrottled 1 ms loop), and `q_cache` invalidations behave as expected.
  - [ ] Extrapolated 12-hour disk footprint (`24 ×` 30-min delta or `12 ×` 60-min delta across `fuzzing_out/` + `/dev/shm/afl_dl_traces/`) stays safely below **6 GB** (leaving headroom on the 11 GB `/` partition), and daemon RSS memory shows zero upward leak slope.


---

## 7. Go / No-Go Decision: Can We Start Implementing the Recommended `ENV*` Solutions Now?

### 7.1 Decision: **YES — Ready to Start Implementation Immediately**

We **can start implementing all seven active `ENV*` solutions (`ENV-2`, `ENV-3`, `ENV-4`, `ENV-6`, `ENV-8`, `ENV-9`, `ENV-10`) immediately**, while keeping `ENV-1`, `ENV-5`, and `ENV-7` deferred as planned in [Consolidated_ENV_Solutions.md](file:///home/captainalan2/Research/Consolidated_ENV_Solutions.md).

All required native and cross-compilation toolchains (`clang-14`, `afl-clang-fast`, `arm-linux-gnueabihf-gcc`, `riscv64-linux-gnu-gcc`, `make`, and the writable local [AFLplusplus](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c) tree) are already present and functional in the workspace, so **there are zero blockers to writing the code, building all target/mutator binaries, and running unit/IPC/target regression suites**.

---

### 7.2 Separation Between Immediate Code Implementation vs. Live Campaign Prerequisites

| Workstream | Ready Right Now? | Notes & Required Action |
|---|---|---|
| **1. Code & Script Implementation (`ENV-2`, `ENV-3`, `ENV-4`, `ENV-8`, `ENV-9`, `ENV-10`)** | ✔️ **100% Ready Now** | Incorporate the codebase refinements identified in §§2, 4, and 6 (stdin `EXTRA_ARGS=""` fix, non-`AFL_` env names, `modbus_rtu_get_context()`, `UART_FIFO_SIZE = 640U`, unified schema v3 IPC update, and DL `MIN_BUFFER_SIZE` / `TRAIN_INTERVAL` pacing). |
| **2. Target & AFL++ Builds (`ENV-6`, `ENV-3`, `ENV-4`, `ENV-8`)** | ✔️ **100% Ready Now** | Fix order-only prerequisites in [Makefile](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L225-L305), run `make clean_lava lava native arm riscv`, and rebuild local [AFLplusplus](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c) with mutation-efficiency counters. |
| **3. Offline Unit, Binary & IPC Verification** | ✔️ **100% Ready Now** | Run C mutator/aggregator/IPC tests, verify 18-operator bounds & 1 MiB/640B/256B `afl_custom_fuzz()` limits, test SHM LAVA bug events & `harvest_lava_bugs.py` via direct binary replay, and run `setup_host.sh --check`. |
| **4. Live Phase 1 (10–15m) & Phase 2 (30–60m) Campaigns** | ⚠️ **2 Host Actions Before Launch** | **(a)** Install `torch` + `numpy` in a Python venv (`PYTHON_BIN` in [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L147-L160)) so `ppo_daemon.py` and `dl_daemon.py` start live.<br/>**(b)** Run `sudo ./adaptive-fuzzer/scripts/setup_host.sh --apply` on the host terminal for formal runs (or pass the explicit dev bypass flag during unprivileged Phase 1 smoke tests). |

---

### 7.3 Recommended Execution Order Once Implementation Begins

Follow the dependency-safe 4-stage build order from §5 so every layer compiles and verifies cleanly on the first pass:

1. **Stage 1 (`ENV-10` + `ENV-9` + Orchestrator Fixes):** Dynamic per-target mutator buffer sizing (`1 MiB` / `640 B` / `256 B` + `-G`), `UART_FIFO_SIZE = 640U` in [uart_async_rx.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/uart/uart_async_rx.c#L135), `setup_host.sh` (`--check`/`--apply`/`--restore`), `EXTRA_ARGS=""` for `modbus`/`uart`, `--checkpoint` for `dl_daemon.py`, and `/dev/shm/afl_dl_traces` cleanup in [run_campaign.sh](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh).
2. **Stage 2 (`ENV-3` Target Side + `ENV-8` + `ENV-6`):** SHM bug-event hook in [lava_compat.h](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/lava_compat.h), restored reporting (without `exit(0)`) in [who.c](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/who/coreutils-8.24-lava-safe/src/who.c#L8-L18), `NDEBUG`-safe assertions + `modbus_rtu_get_context()` + non-ASan native build targets in [Makefile](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile), and full staging of all 5 missing binaries (`md5sum`, `uniq`, `who`, `modbus_riscv`, `uart_riscv`).
3. **Stage 3 (`ENV-2` + `ENV-3` Feedback Side + DL Pacing):** Single unified schema v3 update (`18` operators, `198-D` state, `found_new_bug` / `crash_only` vs. `generalized_fault` reward modes across C, IPC, PPO, and DL, plus `DLConfig.MIN_BUFFER_SIZE` & `TRAIN_INTERVAL` gating in [dl_daemon.py](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L108-L118)).
4. **Stage 4 (`ENV-4` + `ENV-3` Harvester):** Local [AFLplusplus](file:///home/captainalan2/Research/AFLplusplus/src/afl-fuzz-stats.c) `productive_mutated_execs` instrumentation, `manifest.json`, `harvest_lava_bugs.py`, `evaluate_campaign.py`, and `plot_evaluation.py`—followed by **Phase 1 (10–15 min)** $\to$ **Phase 2 (30–60 min)** $\to$ **12-hour native campaign**.
