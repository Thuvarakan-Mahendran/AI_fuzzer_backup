# Consolidated Environment (ENV) Solutions

## Current campaign decision

ENV-1, ENV-5 and ENV-7 are deferred for now, not considered resolved. The immediate priority is to conduct a 12-hour native fuzzing campaign, analyze its results to identify issues in the fuzzing pipeline and the PPO and DL learning modules, and rectify the identified issues before revisiting the deferred ENV items.

The remaining seven recommended solutions are reproduced unchanged from their original Markdown files, in ENV numerical order. Their original statuses, dependencies and limitations are retained.


---

# ENV-1 — Deferred for now

**Status:** Deferred — not resolved.

Revisit after the 12-hour native campaign, analysis of the pipeline and learning modules, and rectification of identified issues.


---

# ENV-2 — Recommended Solution: Expand the Mutation Operator Pool

## Objective

Expand the existing 14-operator pool to 18 operators while retaining `AFL_CUSTOM_MUTATOR_ONLY=1` and the existing PPO/DL architecture. Synchronize all operator-count-dependent components across C and Python.

## Step 1 — Define the expanded operator pool
**File:** `adaptive-fuzzer/c_mutator/operators.h`

Retain the existing IDs (0–13) and append four general-purpose operators:

| Proposed ID | Operator | Description |
|---|---|---|
| 14 | `OP_ARITH_INC_32` | 32-bit arithmetic increment |
| 15 | `OP_ARITH_DEC_32` | 32-bit arithmetic decrement |
| 16 | `OP_INTERESTING_16` | 16-bit interesting-value mutation |
| 17 | `OP_INTERESTING_32` | 32-bit interesting-value mutation |

Update `TOTAL_OPERATORS` from 14 to 18. Keep a consistent ID-to-name mapping across the framework.

## Step 2 — Extend the C mutation engine
**Files:** `operators.c`, `mutator.c`

Implement the four additional general-purpose operators and register them in `mutate_apply()`. Follow the existing mutation conventions and ensure safe input-length checks, byte-order handling and buffer bounds. Avoid benchmark-specific constants. Review dispatch, action validation and existing fallback logic so all 18 IDs are supported.

## Step 3 — Update the PPO state representation
**Files:** `aggregator.h`, `aggregator.c`, `ppo_scheduler/state_preprocessor.py`, `ppo_scheduler/environment.py`

The current state schema reserves only 16 slots per operator-history block. Since 18 operators exceed this capacity, expand each of the three operator-related blocks to 18 entries while retaining the existing 128 coverage features and 16 telemetry features.

| State component | Current slice | Proposed slice |
|---|---|---|
| Coverage | `[0:128]` | `[0:128]` |
| Operator usage EMA | `[128:144]` | `[128:146]` |
| Operator success EMA | `[144:160]` | `[146:164]` |
| Previous operator one-hot | `[160:176]` | `[164:182]` |
| Telemetry | `[176:192]` | `[182:198]` |

Update state dimension to 198, history dimension to 70, all feature offsets, array capacities, loops, normalization dimensions and mock-state construction. Increment `PPO_STATE_SCHEMA_VERSION` from 2 to 3 and synchronize its Python counterpart. Document that the resulting state dimension differs from the paper's 192-dimensional representation.

## Step 4 — Synchronize the IPC interface
**Files:** `ipc_bridge/common/protocol.h`, `ipc_bridge/server_python/socket_server.py`, `socket_client.c`, `ppo_daemon.py`

Update any affected state dimensions, encoding/decoding formats, payload lengths and validation checks on both sides. Ensure the action field represents IDs 0–17. Update protocol/schema compatibility checks and rebuild both endpoints together; reject incompatible versions instead of silently decoding them.

## Step 5 — Update PPO configuration and networks
**Files:** `ppo_scheduler/config.py`, `agent.py`, `train.py`, `evaluate.py`, `ppo_daemon.py`, network and rollout-buffer modules

Change `DEFAULT_ACTION_DIM` and live action defaults from 14 to 18, and state defaults from 192 to 198. Ensure the actor produces 18 logits, actor and critic accept 198 features, and rollout storage uses the new dimensions. Extend mock-environment probability tables if needed (the audit reports 16 entries). Preserve explicitly smaller mock-test configurations. Keep the existing PPO loss, reward and synchronous training methodology unchanged.

## Step 6 — Update monitoring and checkpoint compatibility
**Files:** `ppo_daemon.py`, `agent.py`, `plot_metrics.py` and relevant campaign configuration

Resize per-operator counters, probability histograms, outcome telemetry and operator labels to cover all 18 actions. Record operator mapping, action dimension and state-schema version in checkpoint/run metadata. Start with fresh PPO weights and normalization statistics; reject old 14-action/192-state checkpoints. Preserve existing mock/live checkpoint provenance checks.

## Step 7 — Rebuild and verify
**Components:** C mutator, IPC tests, PPO and DL regression suites

- [ ] Verify all 18 operators on ordinary and boundary-length test buffers.
- [ ] Confirm all IDs, feature offsets and dimensions match across C and Python.
- [ ] Verify state serialization and IPC round trips under the updated schema.
- [ ] Confirm PPO inference, rollout collection, training and per-operator feedback attribution work for the expanded action space.
- [ ] Run existing C aggregator, IPC, PPO and DL regression tests and a short authorized benchmark campaign.
- [ ] Confirm incompatible checkpoints are rejected and telemetry includes all 18 operators.

## Scope and design decisions

- The ENV-2 audit (§2.2 and §3.3) proposes four additional primitives but also notes that only two extra operators fit the existing 16-slot blocks. This plan chooses all four as separate actions, requiring the state/schema expansion above. An alternative is to group increment/decrement as one action and interesting-value widths as another, preserving 192 features, but that changes action semantics.
- The base paper (§III-B.1) specifies 128 coverage and 64 mutation-history features but does not mandate an operator count. The proposed 198-feature design is therefore an explicit implementation deviation, not an exact reproduction of the state layout.
- No random-selection baseline, hybrid AFL++ mode or target-specific mutation constants are included. The DL architecture requires no direct dimension change unless source inspection reveals a shared dependency.
- This is an implementation plan based on the supplied Rev. 5 audit and review, not a verified repository patch. Exact additional call sites must be identified during implementation. Operator enrichment alone does not resolve the separate baseline concern or guarantee improved benchmark results.


---

# ENV-3 — Recommended Implementation Solution

**Issue:** LAVA-M Bug Instrumentation Oracle Disconnect  
**Status:** Proposed — implementation and validation pending.

## Objective

Enable PPO and DL to learn from validated LAVA-M bug activations, including those that do not cause crashes, while preserving natural target execution and measuring bug discoveries independently of crashes.

## Implementation steps

| Step | Change to be made | Description |
|---|---|---|
| 1 | Validate existing LAVA-M builds | Replay known triggering inputs and record bug IDs, exit status and actual failure signals. Investigate and correct any build or source configuration defects before extending feedback. |
| 2 | Restore bug reporting | Update `base64.c`, `md5sum.c`, `uniq.c` and `who.c` where necessary. Restore the disabled reporting in `who.c` without restoring forced termination. Do not introduce `raise(SIGSEGV)` or artificial crashes. |
| 3 | Add runtime bug-event collection | Implement a target-specific observation channel (e.g., shared memory). Clear per-execution event state before execution and collect bug IDs afterward, including on crashes. Associate events with the executed input, parent seed, mutation action and discovery time. Detect event loss or stale records. |
| 4 | Deduplicate and retain discoveries | Validate bug IDs against the benchmark oracle and track first discoveries per target and campaign. Retain triggering inputs even when AFL++ would discard them. Repeated activations must not generate additional new-bug rewards. |
| 5 | Extend the feedback aggregator | Update `aggregator.c` and `aggregator.h` to preserve `found_crash` and add `found_new_bug`. Derive `found_fault` from the logical OR of both indicators. Keep the existing coverage calculation unchanged. Preserve actual execution outcomes separately from saved-crash novelty. |
| 6 | Extend reward calculation | Support `crash_only` and `generalized_fault` reward modes. Initially retain the existing weights of 10 for crash/fault and 1 for novelty. Award at most one fault bonus per execution. |
| 7 | Update the IPC interface | Extend `MSG_MUT_REQ` and `MSG_DL_REWARD` in `protocol.h`, `mutator.c` and the corresponding C/Python IPC handlers. Synchronize message layouts and verify that feedback belongs to the correct execution, action and seed. |
| 8 | Integrate PPO feedback | Update `ppo_daemon.py` and relevant reward logic to credit the executed mutation action with the revised reward. Retain the existing Actor/Critic architecture, rollout collection and PPO loss. Avoid recalculating or adding the same bonus twice. |
| 9 | Integrate DL feedback | Update `dl_daemon.py` and DL-10 dataset curation to accumulate qualifying bug discoveries during the seed round. Retain bug-producing rounds even without new coverage or a saved crash. Preserve the DL-7 one-step seed-round formulation and existing network/loss. |
| 10 | Implement benchmark evaluation | Add `scripts/harvest_lava_bugs.py` to replay retained inputs and verify bug IDs and execution outcomes. Report unique validated bug IDs, saved crashes, non-crashing discoveries and first-discovery timestamps separately. Integrate these metrics with ENV-4. |
| 11 | Validate and benchmark | Test natural crashes, non-crashing activations, duplicate IDs, simultaneous crash/bug events, event attribution and input retention. Verify unchanged Modbus/UART behavior and measure observation overhead. Compare reward modes under matched campaign settings. |

## Reward definition

Preserve the existing crash-only configuration:

$$
R_t = \Delta coverage_t + 10 I_{crash,t} + I_{novel,t}
$$

For the extended configuration:

$$
I_{fault,t} = I_{crash,t} \lor I_{bug,t}
$$

$$
R_t = \Delta coverage_t + 10 I_{fault,t} + I_{novel,t}
$$

- `I_crash`: newly saved AFL++ crash under the existing reward convention.
- `I_bug`: first qualifying activation of a validated LAVA-M bug ID in the campaign.
- `I_novel`: existing novelty indicator, unchanged.

| Execution outcome | `I_crash` | `I_bug` | `I_fault` | Fault bonus |
|---|---:|---:|---:|---:|
| No new fault discovery | 0 | 0 | 0 | 0 |
| Newly saved crash | 1 | 0 | 1 | 10 |
| New non-crashing bug | 0 | 1 | 1 | 10 |
| New bug and newly saved crash | 1 | 1 | 1 | 10 |
| Previously observed bug, no newly saved crash | 0 | 0 | 0 | 0 |

The OR prevents duplicate bonuses within an execution, not necessarily across different executions. Distinct bug IDs must still be recorded individually.

For DL, preserve the existing round-level binary bonus convention: use the accumulated coverage gain, one fault bonus if any qualifying event occurred in the round, and the existing round novelty bonus. Store the round when it has valid trace data and new coverage or qualifying fault feedback; in `crash_only` mode, bug-only discoveries remain evaluation events.

## Experimental controls and scope

- Keep `crash_only` for paper-aligned comparison and `generalized_fault` as the proposed extension. Use identical target builds, instrumentation, corpora and campaign settings across comparison arms.
- Keep LAVA-specific logic outside the learning models. For Modbus RTU, UART and other targets without a separate bug oracle, `I_bug = 0`, preserving existing reward behavior. Address harness and sanitizer limitations under ENV-8.
- A benchmark bug activation is not proof of a natural crash or exploitability. Validate the oracle and preserve the actual outcome in evaluation records.
- The generalized fault reward changes the semantics of the base paper's crash reward. The event channel, IPC changes and reward modes are proposed design decisions, not verified repository implementations or explicit paper requirements.

**Final decision:** Reject forced crash generation; adopt independent bug observation, generalized fault feedback for PPO/DL, and replay-based verification.


---

# ENV-4 — Recommended Solution

**Issue:** Absence of automated evaluation and benchmark tooling  
**Status:** Partially resolved — campaign evaluation pending  
**Scope decision:** One full-duration campaign per target and experimental configuration; repeated trials and cross-trial statistical analysis are excluded due to resource constraints.

## Implementation steps

### Step 1 — Define the evaluation metrics
**Changes:** Document the following measurement rules before implementing the evaluator. Apply the same rules to baseline and adaptive campaigns.

| Metric | Measurement rule |
|---|---|
| Code coverage | Unique covered basic blocks or edges / total measurable blocks or edges × 100. Report these separately where available. |
| Mutation efficiency | Mutated executions discovering new coverage / total executed mutations × 100. |
| Vulnerability detection | Number of distinct validated LAVA-M bug IDs or confirmed Zephyr faults. |
| Time-to-Exploit (TTE) | Elapsed campaign time until the first confirmed vulnerability was triggered. |
| Throughput | Completed target executions / elapsed campaign seconds, including learning and IPC overhead. Report QEMU and native results separately. |

Do not treat bitmap occupancy as program coverage, coverage gain per execution as mutation efficiency, or saved-crash counts as unique vulnerabilities.

### Step 2 — Extend campaign metadata collection
**File:** `adaptive-fuzzer/scripts/run_campaign.sh`

**Changes:** Retain timestamped output directories and create a `manifest.json` for each campaign. Record the target, architecture, experiment mode, duration, random seeds, corpus and binary hashes, software versions, instrumentation, hardware allocation, and learning configuration. Use fresh model initialization for independent campaign configurations.

### Step 3 — Collect coverage data
**Files:** AFL++ `fuzzer_stats`, `plot_data`; proposed coverage measurement utility.

**Changes:** Extract timestamped AFL++ coverage-entry counts. Establish an independent, documented coverage denominator using suitable source-level or architecture-specific instrumentation. If using corpus replay, keep it outside the timed campaign and label the results as retained-corpus coverage. If no valid denominator is available, report coverage-entry counts rather than a misleading percentage.

### Step 4 — Collect campaign-wide mutation efficiency counters
**Files:** Common AFL++ execution/feedback path; `c_mutator/aggregator.c` where applicable.

**Changes:** Record `total_mutated_execs` and `productive_mutated_execs`. Increment the productive counter once per eligible mutation execution that discovers new coverage, regardless of how many edges it discovers. Exclude calibration, trimming and crash-verification executions from both counters. Ensure equivalent accounting in stock AFL++ and adaptive modes; custom-mutator telemetry alone is insufficient for the baseline. Preserve existing per-operator monitoring.

### Step 5 — Integrate vulnerability observation and validation (ENV-3)
**Files:** Proposed `bug_events.jsonl` and `adaptive-fuzzer/scripts/harvest_lava_bugs.py`.

**Changes:** Record benchmark bug activations during campaigns, including target, bug ID, execution ID, elapsed time and reproducible input reference. Deduplicate LAVA-M IDs per target and validate retained inputs through replay. For Zephyr, reproduce and triage faults to establish distinct vulnerabilities. Keep saved crashes separate from confirmed bugs and preserve the original target termination and learning reward semantics. Replay-only harvesting is a lower bound if unsaved inputs are not observed.

### Step 6 — Implement the single-campaign evaluator
**New file:** `adaptive-fuzzer/scripts/evaluate_campaign.py`

**Changes:** Parse the manifest, AFL++ statistics, coverage timeline, mutation counters and validated bug events. Calculate all five metrics and export `campaign_summary.json` and a coverage timeline CSV. Derive TTE from the original trigger time of the first subsequently confirmed bug, not the validation time. If no bug is found, report `not observed within campaign duration` rather than zero or a fabricated TTE. Flag missing or invalid data instead of silently substituting zero.

### Step 7 — Implement comparative reporting
**New file:** `adaptive-fuzzer/scripts/plot_evaluation.py`

**Changes:** Compare matched baseline and adaptive campaign summaries and generate coverage progression curves, vulnerability counts, mutation efficiency, TTE and throughput comparisons (corresponding to the relevant metrics in Figures 3, 4 and 6 and Tables II and IV). Report absolute and relative differences where defined; distinguish percentage points from percentage changes. Retain the existing `plot_metrics.py` and PPO epoch/rollout CSV logging for Figure 5; do not reimplement them.

### Step 8 — Validate with short smoke tests
**Changes:** Run short functional campaigns to verify that counters, timestamps, bug observations, output files and plots are correct. Check that the evaluator handles missing data, zero productive mutations, no discovered vulnerabilities and zero baseline values safely. Confirm that baseline and adaptive modes use equivalent measurement definitions. These are functional checks, not repeated research trials.

### Step 9 — Conduct and evaluate the final campaigns
**Changes:** Run one campaign per selected target, architecture and experimental configuration, using matched initial corpora, target binaries, instrumentation, duration, random-seed settings and hardware allocation. Include stock AFL++ and the adaptive framework, plus any selected ENV-2 controls. Preserve raw logs and manifests. Generate descriptive comparisons and report all outcomes, including unsuccessful campaigns.

## Excluded from implementation scope

- Five independent repeated trials per configuration.
- Multi-trial orchestration (`run_experiments.py`) and statistical aggregation (`aggregate_trials.py`).
- Cross-trial confidence intervals, IQR and statistical significance testing.

## Completion criteria

- [ ] All five metrics are collected and calculated consistently for baseline and adaptive campaigns.
- [ ] Coverage denominators and mutation-counting rules are documented.
- [ ] Confirmed vulnerabilities and first-discovery times are recorded separately from saved crashes.
- [ ] Campaign summaries, comparison plots and existing PPO convergence plots are available.
- [ ] Short functional tests pass and experiment manifests are retained.
- [ ] Single-run evaluation limitations are documented in the dissertation.

## Research limitation and implementation notes

Single-run comparisons demonstrate observed performance under the specified conditions, not statistical significance or consistent superiority across independent runs. Fixed seeds and controlled environments reduce some sources of variability but cannot replace repeated trials. The base paper does not specify a five-trial minimum.

This plan builds on the ENV-4 audit (sections 2.4 and 3.4), the paper-alignment review, and the base paper (sections IV and IV-G). The proposed script names, manifest schema and measurement implementation are project design choices, not explicit paper requirements. Exact AFL++ field names, instrumentation compatibility and source-level integration points require verification against the live repository. No code changes or campaign tests have been performed as part of this recommendation.


---

# ENV-5 — Deferred for now

**Status:** Deferred — not resolved.

Revisit after the 12-hour native campaign, analysis of the pipeline and learning modules, and rectification of identified issues.


---

# ENV-6 — Recommended Solution: Missing Target Build Artifacts

**Objective:** Build, stage and validate the five missing target executables using the existing compilation infrastructure, while ensuring compatibility with AFL++ forkserver and persistent execution mechanisms where supported.

**Scope:** ENV-6 only. ENV-7 (emulator version and architectural fidelity) is deferred. ENV-5 runtime integration remains a separate task.

## Step 1 — Review existing build rules

**File:** `adaptive-fuzzer/Makefile`

Inspect the `lava` and `riscv` build targets (audit lines 219–305 and 96–107 respectively). Confirm compiler availability, dependencies, instrumentation flags and output paths. Retain existing rules unless an actual build defect is identified.

## Step 2 — Verify native instrumentation and persistent harness support

**Files:** `Makefile`, `targets/modbus/harness_modbus.c`, `targets/uart/harness_uart.c`, and relevant LAVA-M sources/harnesses.

- Confirm native targets are compiled and linked using compatible AFL++ compiler instrumentation for coverage and forkserver support.
- Inspect UART and Modbus harnesses for `__AFL_LOOP()` and, where appropriate, `__AFL_INIT()`. Add or correct persistent-loop support only if missing or defective; ensure fresh input and target-state reset on each iteration.
- Retain ordinary forkserver execution for LAVA-M utilities unless a safe persistent adaptation is established. The paper does not specify persistent mode for every LAVA-M target.
- Preserve the existing ARM/RISC-V cross-compilation approach for now. QEMU forkserver and persistent execution depend on backend support and runtime settings, not cross-compilation alone.

## Step 3 — Build the missing targets

From the parent directory of `adaptive-fuzzer`, execute the existing build rules separately so failures can be diagnosed independently:

```bash
make -C adaptive-fuzzer lava
make -C adaptive-fuzzer riscv
```

Resolve confirmed compiler, dependency, linker or staging errors if encountered. Reuse the existing source and build rules rather than redesigning the build system.

## Step 4 — Verify executable staging and architecture

Confirm that all five missing artifacts are generated at the expected paths.

| Expected executable (relative to `adaptive-fuzzer/`) | Architecture |
|---|---|
| `build/native/fuzzer_md5sum` | x86-64 |
| `build/native/fuzzer_uniq` | x86-64 |
| `build/native/fuzzer_who` | x86-64 |
| `build/riscv/fuzzer_modbus_riscv` | RV64 Linux |
| `build/riscv/fuzzer_uart_riscv` | RV64 Linux |

Use `test -x` to verify executable availability and `file` or `readelf -h` to verify architecture. Also check that existing native and ARM artifacts remain available.

## Step 5 — Validate functionality and AFL++ execution support

Run representative benign corpus inputs against each target in its intended execution environment. Confirm meaningful coverage feedback, successful forkserver initialization and stable repeated execution. For native persistent harnesses, verify that each iteration receives fresh input and resets relevant state.

For cross-built targets, use the matching AFL++ QEMU helper when testing coverage and forkserver support. Do not claim RISC-V persistent support without verifying the actual backend. Architecture-specific launch settings and persistent addresses belong to ENV-5; backend fidelity belongs to deferred ENV-7.

## Step 6 — Rebuild final benchmark artifacts and record provenance

After accepted target-level changes under ENV-3 and ENV-8, rebuild affected executables. Record source revision, compiler version, build flags, target architecture, instrumentation/fault detector and binary hash. Use identical target binaries for matched standard AFL++ and adaptive experiments within each architecture.

## Step 7 — Integrate with the campaign launcher

**File:** `adaptive-fuzzer/scripts/run_campaign.sh`

Ensure the existing pre-flight checks recognize the staged binaries. Coordinate architecture-specific target selection and QEMU launch settings with ENV-5; do not duplicate the orchestration implementation under ENV-6.

## Completion criteria

- [ ] All five missing executables are built and staged.
- [ ] All ten intended target–architecture build combinations are available and architecture-verified.
- [ ] Representative input execution and AFL++ feedback are validated for the newly built targets.
- [ ] Native persistent support is checked for UART and Modbus; any missing or defective support is addressed and tested.
- [ ] Build provenance is recorded and affected targets are rebuilt after relevant source changes.
- [ ] Campaign launcher pre-flight checks accept the appropriate staged artifacts; full multi-architecture integration is tracked under ENV-5.

**Decision:** Accept the existing `make lava` and `make riscv` solution with the additional build and execution validation above. No PPO or DL architectural changes are required solely for ENV-6.

**Basis and limitations:** Environment review Rev. 5, §§2.6 and 3.5; accompanying solution review, ENV-6; base paper §§III-A, III-B.3, III-C.5 and IV-B. The paper reports persistent execution and forkserver use but does not prescribe exact harness macros, build commands or per-architecture persistent configurations. The validation and provenance steps are recommended engineering safeguards. The live Makefile, harnesses and binaries have not been independently inspected or executed in this review; build success and runtime support remain unverified. ENV-7 is intentionally deferred.


---

# ENV-7 — Deferred for now

**Status:** Deferred — not resolved.

Revisit after the 12-hour native campaign, analysis of the pipeline and learning modules, and rectification of identified issues.


---

# ENV-8 — Cross-Architecture Sanitizer Asymmetry

## Recommended solution

Implement common, validated fault assertions in the UART and Modbus harnesses, retain native AddressSanitizer (ASan) support, and introduce a separate unsanitized native build for controlled comparisons.

## Step-by-step implementation

### Step 1 — Restore Modbus invariant checks
**File:** `adaptive-fuzzer/targets/modbus/harness_modbus.c` (audit lines 92–105)

Review the commented-out assertions and restore only those that represent genuine internal safety or correctness violations. Preserve normal rejection of malformed protocol inputs.

### Step 2 — Add UART invariant checks
**File:** `adaptive-fuzzer/targets/uart/harness_uart.c` (audit lines 65–85)

Review the existing `LOG_WRN` conditions. Add explicit `abort()` checks or enabled assertions for verified internal invariant violations, such as invalid buffer positions or FIFO occupancy. Keep ordinary recoverable warnings unchanged.

### Step 3 — Separate sanitizer build configurations
**File:** `adaptive-fuzzer/Makefile`

Retain the existing native ASan builds and introduce separate native non-ASan builds with distinct output filenames. Compile the shared harness checks into every configuration and ensure that `NDEBUG` does not disable required assertions. Keep ARM and RISC-V builds unsanitized initially.

| Build configuration | ASan | Common assertions |
|---|---|---|
| Native sanitized | Enabled | Enabled |
| Native unsanitized | Disabled | Enabled |
| ARM QEMU | Disabled | Enabled |
| RISC-V QEMU | Disabled | Enabled |

### Step 4 — Integrate build selection into the campaign launcher
**File:** `adaptive-fuzzer/scripts/run_campaign.sh`

Add an explicit sanitizer-build selector alongside the ENV-5 architecture selector. Resolve the correct binary, reject unsupported combinations, and configure ASan fault termination appropriately for sanitized campaigns. Use identical target binaries and fault detectors for matched baseline and adaptive runs.

### Step 5 — Rebuild and validate the targets
**Components:** Makefile and target test suite

Rebuild UART and Modbus for all four configurations. Test valid inputs, safely rejected malformed inputs, and controlled invariant violations. Confirm that genuine assertion failures terminate abnormally and that AFL++ recognizes them under native and QEMU execution. Verify ASan detection separately.

### Step 6 — Verify PPO and DL crash feedback
**Files:** `c_mutator/aggregator.c`, `c_mutator/mutator.c`, `ppo_scheduler/ppo_daemon.py`, `dl_seed_optimizer/dl_daemon.py`

Retain the existing reward equations and IPC interfaces. Verify that a newly saved AFL++ crash propagates through `found_crash`, produces the configured PPO crash bonus, and is attributed to the correct DL seed round. Check that repeated or safely handled inputs do not generate artificial crash rewards.

### Step 7 — Conduct controlled pilot campaigns and document results
**Components:** Campaign launcher and ENV-4 evaluation tooling

Compare standard AFL++ and adaptive AFL++ separately within each build configuration. Record architecture, sanitizer settings, assertion status, binary hash, crash counts, confirmed faults and throughput. Use sanitized native builds for supplementary memory-error triage and report their results separately from unsanitized campaigns.

## Completion criteria

- [ ] Validated common harness assertions are active across native, ARM and RISC-V builds.
- [ ] Native ASan and non-ASan binaries can be selected independently.
- [ ] Normal input rejection does not generate artificial crashes.
- [ ] Controlled faults are observable through AFL++ and correctly attributed to PPO and DL.
- [ ] Matched baseline and adaptive runs use identical fault-detection configurations.
- [ ] Pilot results and remaining oracle limitations are documented.

## Scope and limitations

Common assertions improve consistency for explicitly checked conditions; they do not replace ASan or guarantee identical fault detection across architectures. Cross-architecture ASan integration is deferred until toolchain compatibility is established. No LAVA-M instrumentation changes are required for this UART/Modbus solution (see ENV-3 separately).

The base paper (§III-C.3) describes harness invariants and assertions but does not prescribe ASan. Separate native build variants and the launcher selector are recommended engineering decisions. Exact assertions and build rules must be verified against the live repository; no implementation or runtime testing has been performed in preparing this plan.

**References:** Environment infrastructure review (Rev. 5), §§2.8 and 3.6; environment alignment review, ENV-8; base paper, §§III-C.3 and IV-C.


---

# ENV-9 — Recommended Solution (Without Dockerization)

## Objective

Remove unconditional AFL++ host-check bypasses and establish a reliable, reproducible Linux environment for local fuzzing campaigns. Defer containerization and cross-machine migration until the local test campaigns succeed.

## Implementation steps

### Step 1 — Implement host preflight inspection
**Create:** `adaptive-fuzzer/scripts/setup_host.sh`

Add a read-only `--check` mode to inspect `/proc/sys/kernel/core_pattern`, CPU frequency governors, available CPU resources and affinity restrictions. Identify external crash handlers (a leading `|` in `core_pattern`) and report unavailable or unsupported settings explicitly.

### Step 2 — Configure and restore host settings
**Modify:** `adaptive-fuzzer/scripts/setup_host.sh`

Add `--apply` and `--restore` modes. Save the original settings before making changes. With explicit authorization and appropriate privileges, set `core_pattern` to `core` if necessary and select the `performance` governor where supported. Verify the changes and restore previous values after benchmarking or a failed setup. Do not silently modify system-wide settings when launching a campaign.

### Step 3 — Remove unconditional AFL++ environment flags
**Modify:** `adaptive-fuzzer/scripts/run_campaign.sh` and `adaptive-fuzzer/scripts/env.sh`

- `AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES`: disable by default; allow an explicit, documented exception only when necessary and crash classification has been validated.
- `AFL_SKIP_CPUFREQ`: disable by default; allow an explicit, documented exception when frequency controls are unavailable or cannot be configured.
- `AFL_NO_AFFINITY`: retain AFL++ automatic binding by default; allow disabling it when CPU affinity is managed externally or a justified environment restriction requires it.

Centralize flag handling to prevent conflicting exports. Explicitly unset disabled flags, including inherited values, rather than setting them to `0`.

### Step 4 — Integrate campaign preflight validation
**Modify:** `adaptive-fuzzer/scripts/run_campaign.sh`

Invoke `setup_host.sh --check` before starting AFL++ or the PPO/DL daemons. Validate the effective host configuration and bypass policy. Stop formal benchmarking if mandatory checks fail, unless a documented and validated exception applies. Keep development exceptions visible in logs. Use a consistent CPU allocation policy for all comparison arms, accounting for learning-process resources.

### Step 5 — Record host configuration for evaluation
**Modify:** `run_campaign.sh` and the ENV-4 campaign manifest/evaluation tooling.

Record the actual kernel version, CPU model, available CPU resources, governor, `core_pattern`, effective affinity/resource allocation and enabled bypass flags for each campaign. Record unavailable values as unknown. Use matched host settings and clearly defined CPU budgets for baseline and adaptive experiments.

### Step 6 — Validate the local implementation
**Scope:** Existing regression tests and short local pilot campaigns.

- Confirm host preflight and AFL++ startup work with the intended flags.
- Verify controlled faults are correctly classified in native and, when available, supported QEMU modes; check newly saved crash feedback reaches PPO and DL correctly.
- Run short matched baseline and adaptive campaigns; inspect throughput, timeouts and resource contention.
- Verify that original host settings can be restored.

## Acceptance criteria

ENV-9 is resolved for the validated local environment when host checks are explicit, unconditional bypasses are removed, resource allocation is controlled and recorded, crash-feedback tests pass, pilot campaigns complete successfully, and modified host settings can be restored. Any remaining exceptions must be documented and validated.

## Scope and limitations

The original environment audit (sections 2.9 and 3.6) proposes `setup_host.sh`, crash-handler and CPU governor configuration, and opt-in bypass flags. The inspection/restoration modes, affinity policy, metadata and regression checks are recommended refinements. No PPO/DL algorithm or reward-function changes are required for ENV-9 itself. Dockerization is explicitly deferred; this does not eliminate the need for host validation on future deployment machines. The live repository and local host configuration have not been tested as part of this plan.


---

# ENV-10 — Recommended Solution

**Severity:** High | **Status:** Open — implementation and verification required

## Objective

Replace the global 256-byte custom mutator cap with a validated, configurable per-target limit. Preserve complete eligible seeds, prevent unintended truncation, and respect AFL++'s maximum output size.

## Step-by-step implementation

### Step 1 — Define target-specific size limits
**Files:** `c_mutator/mutator.h`, `scripts/run_campaign.sh`

Replace `MUTATOR_MAX_SIZE` with `MUTATOR_DEFAULT_MAX_SIZE (1024 * 1024)` and establish the following campaign limits:

| Target | Recommended limit |
|---|---:|
| LAVA-M (`base64`, `md5sum`, `uniq`, `who`) | 1 MiB (1,048,576 bytes) |
| UART | 640 bytes, subject to harness validation |
| Modbus RTU | 256 bytes |
| Modbus oversized-input experiment (optional) | 512 bytes |

The Modbus primary limit follows the base paper (§III-C.2(b)). The other limits are proposed engineering choices. A 1 MiB buffer does not guarantee that all future seeds will fit.

### Step 2 — Implement validated size configuration
**File:** `c_mutator/mutator.c` — `afl_custom_init()`

Read `AFL_CUSTOM_MUTATOR_MAX_SIZE` (a project-defined variable) during initialization. Replace the suggested `atoi()` conversion with checked `strtoull()` or equivalent. Reject empty, malformed, negative, zero, overflowing or unsupported values; use the default only when the override is absent. Check conversion to `size_t` and the supported AFL++ size range.

### Step 3 — Allocate and manage the output buffer safely
**Files:** `c_mutator/mutator.c`, `c_mutator/mutator.h`

Allocate the configured capacity once during initialization, record the actual allocated capacity and check allocation success. On failure, clean up and fail initialization explicitly. Release the buffer in `afl_custom_deinit()` using the allocator required by the installed AFL++ custom-mutator API. Keep capacity separate from actual input length.

### Step 4 — Correct input copying and output-size enforcement
**File:** `c_mutator/mutator.c` — `afl_custom_fuzz()`

Calculate `effective_max = min(configured_limit, allocated_capacity, max_size)` **before** copying or selecting a new mutation. Copy the complete seed when `buf_size <= effective_max`; remove the existing silent truncation. If the seed exceeds the limit, explicitly report and skip/reject it using the installed AFL++ API's supported behavior. Handle zero-length inputs safely. Pass `effective_max` to `mutate_apply()` and validate the returned length before publishing `out_buf`.

Ensure skipped or failed operations do not create false PPO action–reward pairs or DL execution counts; preserve feedback for the preceding completed execution.

### Step 5 — Review all mutation operators and length-dependent interfaces
**Files:** `c_mutator/operators.c`, `operators.h`, relevant aggregator and IPC files

Remove remaining unintended 256-byte assumptions. Verify offset and length types, multi-byte access boundaries, insertion capacity, deletion underflow and splice donor/destination lengths. Prevent arithmetic overflow and out-of-bounds reads/writes. Check telemetry and IPC length fields for compatibility with larger inputs. Retain the existing operator set for this fix; operator enrichment belongs to ENV-2.

### Step 6 — Integrate size policies into campaign orchestration
**Files:** `scripts/run_campaign.sh`, `scripts/env.sh`, target harnesses where necessary

Set the target-specific limit explicitly for each campaign, avoiding inherited settings from previous runs. Configure AFL++'s own maximum input-size setting using the installed version's supported interface, and match effective size policies across standard AFL++, random-control and adaptive campaigns. Validate initial/resumed corpus sizes before launch; reject incompatible corpora rather than silently truncating them. Confirm that the UART and Modbus harnesses enforce the intended input policy consistently.

### Step 7 — Rebuild and perform custom-mutator regression tests
**Files:** `Makefile`, custom mutator test suite

Rebuild `libmutator.so` and any changed harnesses. Test the actual `afl_custom_fuzz()` callback using deterministic operators and verify returned lengths and contents. Direct target execution alone does not test the mutation path.

| Test | Expected result |
|---|---|
| LAVA-M inputs: 255, 256, 257 bytes | No unintended truncation |
| `who`: 31,872 bytes; `uniq`: 6,972 bytes; `md5sum`: 915 bytes | Complete seed preserved by length-preserving operator |
| `base64`: 175 and 43,056 bytes | Complete eligible input preserved |
| UART: 512 and 640 bytes | Complete input preserved if validated limit permits |
| Modbus: 256 and 257 bytes | 256 accepted; oversized input explicitly handled |
| AFL++ limit smaller than configured capacity | Never return more than AFL++ permits |
| Invalid configuration, allocation failure, empty input and capacity boundaries | Safe, documented handling |

Run the C mutator tests with memory-safety instrumentation where supported, and retain the existing aggregator, IPC, PPO and DL regression suites. Confirm the compiled `who` record layout and full-seed processing when its binary becomes available (ENV-6).

### Step 8 — Validate learning feedback and run fresh pilot campaigns
**Files:** Existing PPO/DL modules, campaign manifest and evaluation tooling

Verify trace provenance, sequence-length handling and action/seed reward attribution with larger inputs. Record configured and effective limits, actual input sizes and rejected-input counts. Start independent trials with fresh model weights and replay buffers to avoid carrying over experience from the truncated environment. Compare baseline and adaptive configurations under matched size policies.

No redesign of PPO/DQN architectures, state dimensions or reward equations is required solely for ENV-10.

## Completion criteria

ENV-10 can be closed once representative eligible seeds pass through the actual custom mutation path without silent truncation, all returned lengths respect capacity and AFL++ limits, operator boundary tests pass, and learning feedback remains correctly attributed. End-to-end validation for missing target binaries depends on ENV-6.

## Source basis and limitations

- `environmentIssues.md` (Rev. 5), §§2.10, 3.1 and 5: defect, proposed dynamic sizing and verification checkpoint.
- Supplied secondary review, ENV-10: validated per-target limits, allocation checks and AFL++ limit compliance.
- Base paper, §III-C.2(b): Modbus-specific 256-byte frame cap.

This plan incorporates corrections to the original proposal: unsafe `atoi()` parsing, unchecked allocation, continued silent truncation, limit calculation after copying, unverified operator assumptions and insufficient direct-target-only verification. The provisional UART limit, matched campaign size policy and fresh training recommendation are additional project decisions, not paper requirements. The live repository has not been modified or tested as part of this document.
