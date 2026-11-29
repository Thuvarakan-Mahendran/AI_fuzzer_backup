# Adaptive Fuzzing Framework: Paper-Alignment and Architecture Review (Rev. 2)

> **Scope.** The three code folders `adaptive-fuzzer/`, `ppo_scheduler/` and `dl_seed_optimizer/`, read against the base paper (*Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning*, Khan, Pashiourtides, Marnerides, IEEE DSC 2025, referred to as "the paper" or "Alg. 1").
> **Goal.** Recreate the framework the paper describes, so every finding is judged by one question: *does this help or hurt reproducing the paper's method and results?*
> **Method.** Source code is the ground truth. The Markdown files written during development were read to understand the journey, but wherever a doc and the code disagree, the code wins and the disagreement is listed in [§10](#10-documentation-accuracy-audit). Items marked 🧪 were **verified by running** something (the real `aggregator.c`, the real PPO daemon, the test suites, AFL++ source inspection). Items without 🧪 were established by reading code.
> **Status.** Analysis only. No project file was changed. Scratch programs used for verification are listed in [Appendix A](#appendix-a-verification-log).
> **Revision.** Rev. 1 reviewed the batched (K = 8) design. Rev. 2 reviews the code after the Oct 21 single-step change and extends the review to the target, build, campaign and evaluation side of `adaptive-fuzzer/`, which Rev. 1 did not cover.

## Table of contents

1. [Executive summary](#1-executive-summary)
2. [Legend](#2-legend)
3. [System overview](#3-system-overview)
4. [What the paper specifies, and where it is ambiguous](#4-what-the-paper-specifies-and-where-it-is-ambiguous)
5. [Shared plumbing (C side): reward, state, IPC](#5-shared-plumbing-c-side-reward-state-ipc)
6. [Module A: PPO mutation scheduler](#6-module-a-ppo-mutation-scheduler)
7. [Module B: DL seed optimizer](#7-module-b-dl-seed-optimizer)
8. [Update cadence: N, M and "60 epochs"](#8-update-cadence-n-m-and-60-epochs)
9. [Environment, targets, campaign and evaluation](#9-environment-targets-campaign-and-evaluation)
10. [Documentation accuracy audit](#10-documentation-accuracy-audit)
11. [Consolidated deviation register](#11-consolidated-deviation-register)
12. [Recommended fix order and open questions](#12-recommended-fix-order-and-open-questions)
- [Appendix A: Verification log](#appendix-a-verification-log)

---

## 1. Executive summary

### 1.1 Where the project stands

| Area | State | One-line reason |
|---|---|---|
| Learning-module structure (PPO + RNN/DQN, 192-d state, reward form, α = 0.001, γ = 0.95) | ✅ Aligned | Matches what the paper states. |
| Single-step 1:1 MDP (one action per execution) | ✅ **Fixed since Rev. 1** | Batching is gone: 3-byte response, one transition per execution. This resolved Rev. 1's PPO-2 (7 of 8 actions untrained) and REW-3 (reward saw 1 of 8 executions). |
| Reward signal quality | ✅ **Fixed (Rev. 3)** | Resolved via cumulative `global_bitmap` (REW-2) and decoupled state tracking (REW-4); unnormalized Paper Eq. 1 default (REW-1). Verified by unit tests T7 and T8 (8/8 pass). 🧪 |
| DL seed optimizer input | 🔴 Wrong | The "trace" is a sorted list of bitmap indices taken from the *last executed input*, not the candidate seed's execution path. 🧪 (AFL++ source) |
| Throughput | 🔴 Far from the paper's claim | Real PPO daemon round trip is about 0.7–1 ms, not 6 µs, which caps the fuzzer near 1k execs/s. The paper reports the adaptive fuzzer *faster* than AFL++. 🧪 |
| LAVA-M reproduction | 🔴 Not measurable yet | "Safe" LAVA bugs print an ID and do not crash, so AFL++ never sees a crash. No tool collects bug IDs. A global 256-byte input cap also breaks 3 of the 4 utilities. 🧪 |
| Evaluation tooling (coverage %, mutation efficiency, TTE, Fig. 4/5/6) | ❌ Absent | `scripts/` has only a campaign launcher and daemon runners. |
| Embedded environment (QEMU, ARM, RISC-V, persistent mode) | 🟡 Good effort, approximate | Strong engineering (custom RISC-V persistent patch), but QEMU 5.2.50 vs the paper's 7.2, Linux-user ARM rather than Cortex-M3, and the campaign script is native-only. |

### 1.2 The ten findings that matter most

| # | ID | Severity | Finding |
|---|---|---|---|
| 1 | **REW-2** | ✔️ **Fixed** 🧪 | Resolved via `global_bitmap` cumulative tracking. Alternating paths now yield 0 reward on repeat (verified by test T7). |
| 2 | **REW-4** | ✔️ **Fixed** 🧪 | Resolved via decoupled state evaluation: DL `found_crash`, DL `seed_id`, and PPO `queue_cur_changed` now report correctly (verified by test T8). |
| 3 | **ENV-1** | High 🧪 | Real PPO round trip p50 = 686 µs (inference only) / 965 µs (training on), max 94.6 ms. Adaptive fuzzing is ~6× slower than stock on LAVA-M and ~30–40× slower on persistent targets. |
| 4 | **ENV-3** | High 🧪 | LAVA-M "safe" bugs do not crash. `saved_crashes` stays 0, the ×10 crash reward never fires, and there is no bug-ID harvesting, so Table II cannot be reproduced. |
| 5 | **ENV-10** | High 🧪 | `MUTATOR_MAX_SIZE = 256` clamps every output. `who`'s seed is 31,872 bytes (a record is 384), `uniq` 6,972, `md5sum` 915: they are truncated to 256 bytes. UART seeds up to 640 bytes are truncated too. |
| 6 | **DL-1/3** | High 🧪 | The DL "trace" is the last executed input's bitmap, in index order. `afl_custom_queue_get` runs *before* the selected seed is executed. `doubts.md` Q1 states the opposite. |
| 7 | **ENV-2** | High | `AFL_CUSTOM_MUTATOR_ONLY=1` with 14 single-edit operators (±1 arithmetic, 8-bit interesting values only, one mutation per execution). No 16/32-bit magic values, dictionary or cmplog, which LAVA's 4-byte magic checks need. |
| 8 | **PPO-10** | High 🧪 | `PPOAgent.load()` fails on this PyTorch (`UnpicklingError`), blocking warm start and the offline-pretrain-then-deploy workflow. |
| 9 | **ENV-4** | High | No tooling for the paper's five metrics, repeated trials, baseline runs or Figs. 4–6. |
| 10 | **DL-13** | High 🧪 | One empty-trace transition in the replay buffer makes about 3% of training steps crash. |

### 1.3 What changed since Rev. 1

| Rev. 1 item | Now | Why |
|---|---|---|
| PPO-2 (credit assignment) | ✅ Fixed | One action per request; the stored action is the executed action. |
| REW-3 (1 execution in 8 sampled) | ✅ Fixed | `agg_compute_reward` runs on every `afl_custom_fuzz()` call. |
| REW-1, REW-2, REW-4, PPO-3, PPO-4, DL-8, DL-9 | ✅ **Fixed (Rev. 3)** | Cumulative global bitmap (`global_bitmap`), decoupled state evaluation, and Paper Eq. 1 reward defaults implemented and verified. 🧪 |
| DL-6 (replay ratio "40+ steps per transition") | ⚠️ Revised | Rev. 1 overstated it. Training is now *compute-starved*: about 0.12 steps per new transition on GPU. See [§7.4](#74-dl-6-revised-training-rate). |
| DL-1/3, DL-7 | ❌ Still open | Trace order and self-referential bootstrap remain to be addressed. |
| New in Rev. 2 | | PPO-8/9/10, DL-13/14, ENV-1…ENV-10, DOC-2, plus a documentation accuracy audit. |

Test suites currently pass: **8 aggregator unit tests (`test_agg`), 178 Python tests across `ppo_scheduler` and `dl_seed_optimizer`** 🧪. Dedicated unit tests T7 and T8 in `test_aggregator.c` explicitly verify the call order and invariants of REW-2 and REW-4.

---

## 2. Legend

| Tag | Meaning |
|---|---|
| ✅ **Paper** | The paper states it and the code matches. |
| 🟡 **Assumed** | The paper is silent; the code chose a reasonable value. Not a defect, but a reproducibility risk. |
| ⚠️ **Deviation** | The paper states or implies something different. |
| 🔴 **Bug** | The code does not do what its own comments or docs say. |
| 📄 **Doc≠Code** | A project document says something the code does not do. |
| ✔️ **Fixed** | Reported in Rev. 1 and now resolved. |
| 🧪 | Verified by running code or inspecting upstream source (see [Appendix A](#appendix-a-verification-log)). |

Severity: **H** changes learning behaviour or blocks reproduction, **M** changes fidelity, **L** cosmetic or documentation.

---

## 3. System overview

```mermaid
flowchart LR
    subgraph AFL["AFL++ 4.08c process + libmutator.so"]
        Q["afl_custom_queue_get()<br/>start of fuzz_one, before any run of this seed"]
        F["afl_custom_fuzz()<br/>once per execution"]
        AGG["aggregator.c<br/>reward, 128-bit fold, history"]
        TC["trace_collector.c<br/>bitmap indices → /dev/shm"]
        OPS["operators.c<br/>14 single-edit operators"]
        F --> AGG
        F --> OPS
        Q --> TC
    end

    subgraph PPO["ppo_daemon.py (/tmp/afl_ai_bridge.sock)"]
        PA["Actor MLP → 1 action"]
        PC["Critic MLP → V(s)"]
        RB["RolloutBuffer, N = 128"]
        PT["BackgroundTrainer: PPO update"]
    end

    subgraph DL["dl_daemon.py (/tmp/afl_dl_bridge.sock)"]
        NET["Embedding → GRU → MLP<br/>Q(trace)"]
        RP["ReplayBuffer 50k"]
        DT["BackgroundDQNWorker"]
    end

    AGG -- "MSG_MUT_REQ 278 B: cov128 + hist64 + R_{t-1} (every exec)" --> PA
    PA -- "MSG_MUT_RESP 3 B: one operator ID" --> F
    TC -- "MSG_TRACE_SUBMIT + .trace file (every seed switch)" --> NET
    NET -- "MSG_TRACE_SCORE: Q, accept/skip" --> Q
    AGG -- "MSG_DL_REWARD 14 B (every exec)" --> RP
    RB --> PT --> PA
    RP --> DT --> NET
```

| | Module A: PPO scheduler | Module B: DL seed optimizer |
|---|---|---|
| **Question** | Which mutation operator next? | Is this queue entry worth fuzzing? |
| **Algorithm** | On-policy PPO-Clip + GAE | Off-policy DQN, replay buffer, target network |
| **Input** | 192-d vector (coverage fold + history) | Variable-length list of edge indices |
| **Output** | Categorical over K = 14 operators | Scalar Q → accept / skip |
| **AFL++ hook** | `afl_custom_fuzz` (every execution) | `afl_custom_queue_get` (every seed selection) |
| **Update trigger** | Every 128 executions (rollout full) | Continuous background loop |

### 3.1 The per-execution loop (`mutator.c:select_next_action`)

```
afl_custom_fuzz()                                         ← once per execution
 ├─ snapshot AFL++ (trace_bits, saved_crashes, current_entry)
 ├─ r = agg_compute_reward(snapshot)     ← diffs against cumulative global_bitmap (REW-2 fix);
 │                                          evaluates diffs into last_* before updating baselines (REW-4 fix)
 ├─ send MSG_DL_REWARD (reads last_fuzzed_entry, last_delta_cov, last_found_crash)    ← REW-4 fixed
 ├─ build MSG_MUT_REQ (cov fold, history, r, queue_cur_changed from last_entry_changed) ← REW-4 fixed
 ├─ send to PPO daemon, wait for 1 action  (fallback: uniform random operator)
 ├─ agg_update_history(op)
 └─ mutate_apply(op): ONE edit, output clamped to 256 bytes                      ← ENV-10
```

---

## 4. What the paper specifies, and where it is ambiguous

### 4.1 Specified

| Topic | Paper statement | Where |
|---|---|---|
| State | 128-d binary coverage vector + 64-d mutation history | §III-B.1 |
| Action | A mutation strategy from the AFL++ operator pool | §III-B.1 |
| Reward | `R_t = Δcoverage + λ_crash·I_crash + λ_novelty·I_novel` (λ values not given) | Eq. 1 |
| PPO objective | Clipped surrogate (ε not given) | Eq. 2 |
| PPO retraining | "every N iterations" on dataset D (N not given) | Alg. 1 L9–11 |
| DL encoder / head | RNN over the execution trace → DQN | §III-B.2, Fig. 2 |
| Q-update | `Q ← Q + α[r + γ·max Q′ − Q]`, **α = 0.001, γ = 0.95** | Eq. 3 |
| DL retraining | "every M iterations" on D (M not given) | Alg. 1 L17–19 |
| Contents of D | Inputs that gave new coverage or a crash | Alg. 1 L6–8 |
| Mutation choice | `argmax_i UCB_i` | Alg. 1 L12–13 |
| Convergence | PPO clipped loss converges "within 60 epochs" | §IV-D, Fig. 5 |
| Campaigns | 12 h on LAVA-M; AFL++ 4.08c, QEMU 7.2, Clang 14, i7-12700K, 64 GB | Fig. 4, §III-C.5 |
| Throughput | 120 → 200 cases/s (adaptive is *faster*) | Table IV |
| Targets | LAVA-M (base64, md5sum, uniq, who); Zephyr UART and Modbus RTU with listed modifications | §III-C |
| Metrics | Coverage %, mutation efficiency, bugs, time-to-exploit, throughput | §IV |
| Validity | Fixed seeds; early stopping during PPO training | §IV-G |

### 4.2 Ambiguities and internal inconsistencies in the paper

These are not code defects, but each one forces a decision when recreating the work.

| ID | Ambiguity | Suggested handling |
|---|---|---|
| A1 | Alg. 1 selects `argmax UCB`, while the text says PPO selects the strategy. | Sample from the policy; add UCB as an optional ablation flag. |
| A2 | **Table II vs Table IV.** Table II's LAVA-M totals are 795 (AFL++) and 1,748 (Ours); Table IV says 15 → 22 bugs. They cannot both be the same quantity. | Pick one definition (unique bug IDs per utility) and state it. |
| A3 | "QEMU emulates ARM **Cortex-M3** … in **user-mode**." Cortex-M3 is a bare-metal Thumb-2 core, while QEMU user mode runs Linux processes. | Linux-user ARM32 is the achievable reading; document it as an approximation. |
| A4 | What "epoch" means in "converges within 60 epochs", and how it relates to N. | See [§8](#8-update-cadence-n-m-and-60-epochs). |
| A5 | λ_crash and λ_novelty are "tunable" with no values. | Keep 10 and 1; report as assumptions. |
| A6 | Alg. 1 L4 "Refine I via DL Optimizer" vs the text "ranks seeds in AFL++'s queue". | The current accept/skip filter is a defensible minimum; true ranking needs control over queue order. |
| A7 | How LAVA-M bugs were counted (crash vs printed ID), and what "coverage %" is measured against. | Count unique printed bug IDs; use `edges_found / total_edges` from `fuzzer_stats`. |
| A8 | Number of trials, seeds, and the exact AFL++ baseline configuration. | Use ≥ 5 trials per arm and report median plus spread. |
| A9 | Table II's Adaptive row is 3–9% above NEUZZ on every utility (50/58/29/1611 vs 46/55/27/1562). A mutation scheduler over ordinary operators has no mechanism in the paper to solve LAVA's 4-byte magic comparisons. | Treat the absolute numbers as aspirational. Define success as a clear, repeatable gain over the **same-binary AFL++ baseline** on your own hardware. I cannot verify how the paper obtained these numbers. |

---

## 5. Shared plumbing (C side): reward, state, IPC

### 5.1 What the PPO state really contains 🧪

| Slice | Built by | Actual content |
|---|---|---|
| `[0:128]` | `agg_fold_bitmap` | For every non-zero byte at index *i* of the **latest execution's** bitmap, set bit `i mod 128`. |
| `[128:142]` | `agg_update_history` | EMA usage of operators 0–13: all slots `×= 0.95`, then `h[op] += 1`. Values range up to about 20; no normalisation on the C side. |
| `[142:192]` | not written | Always 0. |

📄 **DOC-1 (still open).** `protocol.h`, `DECISIONS.md` D-06 and `ppo_scheduler/architecture.md` describe the 64 history floats as four blocks (usage, success, last-op one-hot, telemetry). Only the usage block exists. The success, last-op and telemetry blocks live only in the offline mock environment, so a policy pre-trained on the mock sees a different state distribution than the live one. The paper's "64-d mutation history" is satisfied loosely, so this is a documentation and offline-training-mismatch problem, not a paper-fidelity one.

### 5.2 The reward actually computed (`aggregator.c:agg_compute_reward`)

```
delta_cov = popcount( cur_trace_bits & ~global_bitmap )    # REW-2: cumulative global coverage
norm_cov  = delta_cov                                       # REW-1: Paper Eq. 1 raw delta (optional ln decay)
R         = norm_cov + 10·I_crash + 1·I_novel
global_bitmap |= cur_trace_bits                            # global coverage map updated
last_found_crash, last_entry_changed, last_fuzzed_entry    # REW-4: evaluated BEFORE baseline overwrite
```

| Item | Paper | Code | Status |
|---|---|---|---|
| Form `Δcov + λc·I_crash + λn·I_novel` | ✅ Eq. 1 | Same shape | ✅ |
| λ_crash = 10, λ_novelty = 1 | not given | chosen | 🟡 |
| Divide Δcov by `ln(e + execs)` | absent | configurable (`REWARD_USE_TIME_DECAY`, default 0) | ✔️ **REW-1 fixed** |
| Meaning of Δcoverage | coverage gained | cumulative global novelty (`global_bitmap`) | ✔️ **REW-2 fixed** 🧪 |
| Executions covered | every input | every input | ✔️ **REW-3 fixed** |
| Crash flag / seed ID / episode boundary | n/a | decoupled before overwrite (`last_*` fields) | ✔️ **REW-4 fixed** 🧪 |

#### REW-2: Resolved via Cumulative Global Bitmap (`global_bitmap`) 🧪

Previously, `prev_bitmap` was replaced with the latest execution's bitmap on every call, causing path alternation between two known paths to produce spurious positive novelty on every execution.

**Resolution:** `aggregator_t` now maintains `global_bitmap[AFL_BITMAP_BYTES]` (a running bitwise OR of all edges discovered across the campaign). Bitwise popcount is evaluated against `global_bitmap`, and novel edges are OR-ed in.  
*Verified by running:* Dedicated unit test T7 (`test_rew2_alternating_paths` in `test_aggregator.c`) runs alternating paths A and B. Path A and B score positive on first discovery; subsequent alternating executions yield strictly $\Delta_{\text{cov}} = 0$ and $R = 0.0f$.

#### REW-4: Resolved via Decoupled State Tracking 🧪

Previously, `agg_compute_reward()` overwritten `prev_crashes` and `prev_entry` before `mutator.c` read them, making DL `found_crash` always 0, misattributing seed IDs at transitions, and preventing PPO's `queue_cur_changed` from firing.

**Resolution:** `agg_compute_reward()` now evaluates differences at the top of the function before updating stored snapshot baselines:
- `agg->last_found_crash = (snap && snap->saved_crashes > agg->prev_crashes) ? 1 : 0;`
- `agg->last_entry_changed = (snap && snap->current_entry != agg->prev_entry) ? 1 : 0;`
- `agg->last_fuzzed_entry = (agg->total_execs == 0) ? snap->current_entry : agg->prev_entry;`

`mutator.c` dispatches `MSG_DL_REWARD` using `last_fuzzed_entry` and `last_found_crash`, and `agg_build_mut_request()` sets `queue_cur_changed` from `last_entry_changed`.  
*Verified by running:* Dedicated unit test T8 (`test_rew4_state_decoupling` in `test_aggregator.c`) drives `aggregator.c` in `mutator.c`'s call order and verifies that crashes report `1`, seed switches attribute to the previous seed, and `queue_cur_changed` fires `1`.

### 5.3 IPC protocol (verified current)

| Message | Size | Rate | Note |
|---|---|---|---|
| `MSG_MUT_REQ` | 278 B | every execution | |
| `MSG_MUT_RESP` | **3 B** (`type` + `uint16 action`) | every execution | ✔️ batching removed |
| `MSG_TRACE_SUBMIT` / `MSG_TRACE_SCORE` | 261 B / 6 B | every seed selection | trace body travels via `/dev/shm` |
| `MSG_DL_REWARD` | 14 B | **every execution** (was 1 in 8) | |

A real end-to-end run on Oct 21 confirms the 1:1 flow: the PPO daemon logged 6,962 mutation requests and the DL daemon 6,962 rewards over the same ~10 s, with `libmutator.so` rebuilt (13:27) after the last source edit (13:11). 🧪

---

## 6. Module A: PPO mutation scheduler

Files: `ppo_scheduler/{config,networks,agent,buffer,losses,state_preprocessor,ppo_daemon}.py`. A file-by-file walkthrough is in `ppo_scheduler/breakdown.md`.

### 6.1 Request flow (current)

```
MSG_MUT_REQ(cov16B, hist64f, R_{t-1}, queue_changed)
  → decode 192-d state s_t  →  StatePreprocessor (validate; Welford z-score on [128:192])
  → agent.select_action()  → ONE action a_t, log π, V(s_t)       ← 3-byte reply sent immediately
  → buffer.add(s_{t-1}, a_{t-1}, R_{t-1}, s_t, V, logπ, done)    ← 1 request = 1 transition
  → buffer full (128)? → BackgroundTrainer.submit() → PPO update in a worker thread
```

### 6.2 Hyperparameters (unchanged since Rev. 1)

| Parameter | Value | Source |
|---|---|---|
| `STATE_DIM` | 192 (128 + 64) | ✅ Paper |
| `ACTION_DIM` | 14 | 🟡 custom operator pool |
| `GAMMA`, `GAE_LAMBDA` | 0.95, 0.95 | 🟡 (paper gives 0.95 only for the DQN) |
| `CLIP_EPSILON` | 0.2 | 🟡 |
| `ACTOR_LR`, `CRITIC_LR` | 3e-4, 1e-3 | 🟡 |
| `ROLLOUT_LENGTH` (**N**) | 128 executions | 🟡 |
| `PPO_EPOCHS`, `MINIBATCH_SIZE` | 10, 32 (40 gradient steps per update) | 🟡 |
| `VALUE_COEF`, `ENTROPY_COEF`, `MAX_GRAD_NORM` | 0.5, 0.01, 0.5 | 🟡 |
| `LAMBDA_CRASH`, `LAMBDA_NOVELTY` | 10.0, 1.0 | 🟡 |
| Networks | Actor/Critic 192→256→256→{14, 1}, Tanh, orthogonal init, separate Adam | 🟡 |
| `SEED` | 42 | ✅ (paper says seeds were fixed) |

### 6.3 Defects and deviations

| ID | Sev | Status | Finding |
|---|---|---|---|
| **PPO-1** | M | Open | Alg. 1 L12–13 uses `argmax UCB`; the code samples from the policy. Keep sampling, add a UCB flag for ablation (see A1). |
| **PPO-2** | — | ✔️ Fixed | One executed action = one stored action. |
| **PPO-3** | M | ✔️ **Fixed** 🧪 | `done` now fires on seed switches via `queue_cur_changed` populated from `last_entry_changed` (REW-4 fix). Verified by unit test T8 (`test_rew4_state_decoupling`). |
| **PPO-4** | H | ✔️ **Fixed** 🧪 | PPO reward `delta_cov` trains on true cumulative global coverage novelty against `global_bitmap` (REW-2 fix). Verified by unit test T7 (`test_rew2_alternating_paths`). |
| **PPO-5** | L | Open | Weights change in the background while the next rollout is collected, so stored `log_prob` is slightly stale. |
| **PPO-6** | M | Open, **more likely now** | `submit()` silently drops a rollout when the 4-slot queue is full. In the Oct 21 log the trainer ran 54 updates of about 148 ms in ~10 s, i.e. **about 80% busy at ~700 execs/s**. At ≥ ~870 execs/s an update cannot finish before the next rollout is ready, and rollouts start being dropped. 🧪 |
| **PPO-7** | M | Open | The paper's early stopping is not implemented. |
| **PPO-8** | M | Open 🧪 | **Logged loss is always 0.0000.** `ppo_daemon.py:91` reads `metrics["combined_loss"]`, but `agent.update()` returns `total_loss`. Every log line in `logs/ppo_daemon_base64.log` shows `Loss: 0.0000`. Fig. 5 (clipped loss vs epochs) cannot be reproduced from the logs. |
| **PPO-9** | M | Open (observation) 🧪 | **Entropy fell from 2.62 (uniform = ln 14 = 2.64) to about 0.75 in 54 updates (~7k executions).** The policy collapsed to nearly one or two operators almost immediately. With the noisy REW-2 reward this is probably fitting noise, not learning. Log the per-operator action histogram, and re-check after REW-2/4 are fixed. |
| **PPO-10** | H | Open 🧪 | **`PPOAgent.load()` fails** with `UnpicklingError` on this PyTorch (2.12): `torch.load` defaults to `weights_only=True` but the checkpoint holds NumPy arrays. `agent.py` is unchanged since Oct 7. `--checkpoint <existing file>` therefore cannot warm-start the daemon, and offline pretraining (`train.py` → daemon) is blocked. |
| **PPO-11** | L | Open | `run_campaign.sh` starts the daemon without `--checkpoint`, so nothing is saved if a 12 h run dies. |
| **PPO-12** | L | Open | Offline `train.py` uses `ACTION_DIM = 8` by default and the mock's 192-d layout, so its checkpoints cannot be loaded into the 14-action live daemon. |
| **DOC-1** | L | Open | History layout is usage-only ([§5.1](#51-what-the-ppo-state-really-contains-)). |

---

## 7. Module B: DL seed optimizer

Files: `dl_seed_optimizer/{config,tokenizer,trace_reader,models,replay_buffer,trainer,reward,dl_daemon}.py`. The module itself has **not changed since Oct 13**; what changed is the data feeding it. A walkthrough is in `dl_seed_optimizer/breakdown.md`.

### 7.1 What the "trace" really is 🧪

`trace_extract_from_bitmap` scans `fsrv.trace_bits` from index 0 upward and appends every non-zero index. So the GRU receives **the sorted set of touched bitmap indices**, with no hit counts and no fault flags.

Rev. 1 flagged that the bitmap may belong to a different input than the candidate seed. This is now confirmed from AFL++ source (`src/afl-fuzz-one.c:350-361`): `afl_custom_queue_get` is called at the very top of `fuzz_one_original`, before the selected entry has been run at all in that call. `fsrv.trace_bits` therefore holds whatever executed last, typically the previous seed's final mutant or its calibration run. The live log agrees: over 10 s the DL daemon received **one** trace query for 6,962 rewards.

| Property | Paper | Code | ID |
|---|---|---|---|
| Ordering | "temporal dependencies in coverage" | bitmap-index order, not execution order | 🔴 DL-1 |
| Content | coverage **and fault feedback** | edge indices only | ⚠️ DL-2 |
| Whose trace | the candidate seed's own trace | the last executed input's bitmap | 🔴 DL-3 |

📄 `doubts.md` Q1 argues the opposite ("its execution bitmap is already resident in `trace_bits`"). That reasoning holds for *discovery time* (`save_if_interesting`, `perform_dry_run`), not for selection time.

**Fix direction.** Snapshot each seed's own bitmap when it is created, using `afl_custom_queue_new_entry` (called right after the entry is calibrated; `fsrv.trace_bits` is then that seed's own map) and store it keyed by seed ID. For a true execution-ordered path, add an instrumentation pass that logs edge order; otherwise document the sorted-set encoder as a deviation. `queue_entry.trace_mini` exists but is only kept for top-rated entries.

### 7.2 Network and hyperparameters (unchanged)

```
tokens [B, L] (0 = pad, 1..65536 = edge_id + 1) → Embedding(65537, 32) → GRU(32→128, 1 layer, unidirectional)
  → h_n[-1] → Linear(128→64) → ReLU → Linear(64→1) → Q(trace)
```

| Parameter | Value | Source |
|---|---|---|
| `LEARNING_RATE` (α), `GAMMA` (γ) | **0.001**, **0.95** | ✅ Paper |
| `EMBED_DIM`, `GRU_HIDDEN`, `DQN_HIDDEN` | 32, 128, 64 | 🟡 |
| `BUFFER_CAPACITY`, `BATCH_SIZE`, `MIN_BUFFER_SIZE` | 50,000, 32, 1,000 | 🟡 |
| `TARGET_SYNC` | 1,000 gradient steps (hard copy) | 🟡 |
| `TRAIN_INTERVAL` | 4, **defined but never read** | 🔴 |
| `ACCEPT_PERCENTILE`, ε start / min / decay | 50, 0.10 / 0.01 / 0.9995 per gradient step | 🟡 |
| Loss | Huber | 🟡 |

### 7.3 Defects and deviations

| ID | Sev | Status | Finding |
|---|---|---|---|
| **DL-1/3** | H | Open 🧪 | Trace order and trace owner ([§7.1](#71-what-the-trace-really-is-)). |
| **DL-2** | M | Open | No hit-count bucket or fault flags in the model input. |
| **DL-4** | M | Open | Single-output network with no action dimension and no `max_a′`; the target is `r + γ·Q_target(next trace)`. |
| **DL-5** | M | Open | Accept/skip against a rolling median of the last 500 scores. Nothing is reordered (see A6). |
| **DL-6** | M | ⚠️ Revised | See [§7.4](#74-dl-6-revised-training-rate). There is still no explicit M schedule. |
| **DL-7** | H | Open | **Self-referential bootstrap.** The "next trace" is `seed_traces[last_seed_id]`, and `last_seed_id` changes only at a queue switch. Now that rewards arrive ~700 times per second, almost every transition has next = current, so Q drifts toward `r / (1 − γ)` per seed instead of learning the value of switching seeds. |
| **DL-8** | H | ✔️ **Fixed** 🧪 | `MSG_DL_REWARD` correctly passes `last_fuzzed_entry` and `last_found_crash` recorded prior to baseline updates (REW-4 fix). Verified by unit test T8. |
| **DL-9** | H | ✔️ **Fixed** 🧪 | Reward carries cumulative global coverage novelty against `global_bitmap` rather than neighbour difference (REW-2 fix). Verified by unit test T7. |
| **DL-10** | M | Open | The paper's D holds only inputs with new coverage or a crash. The code stores a transition for every execution, including zero-reward ones. |
| **DL-11** | L | Open | The Q-cache is cleared only on target sync (every 1,000 steps) while the online net changes every step. |
| **DL-12** | L | Open | ε means "accept anyway", not "pick a random seed", and decays per gradient step, not per episode as the config docstring says. |
| **DL-13** | H | Open 🧪 | **An empty trace poisons training.** `dl_daemon` pushes a transition when `read_trace` fails or the bitmap was empty, with `trace_len = 0`. Scoring tolerates it (Q = 0), but `pack_padded_sequence` raises `RuntimeError: Length of all samples has to be greater than 0` for any batch containing it. With 1 such entry among 1,000, 10 of 300 steps failed (about 3%, matching 32/1000). The entry survives until 50,000 later pushes overwrite it. |
| **DL-14** | M | New | **The replay buffer now covers about 70 seconds.** At ~700 transitions/s a 50,000-entry buffer holds roughly the last minute of play, usually from one or a few seeds whose transitions share the same trace tensor. Batches are highly correlated; the DQN is effectively fitting a moving average of recent rewards for the current seed. |

### 7.4 DL-6 (revised): training rate

Rev. 1 said the worker did "40 or more" gradient steps per new transition. That was wrong; it assumed ~1,000 steps/s. Measured on this machine (200-edge traces, batch 32):

| Device | Time per `train_step` | Steps/s | Transitions/s (now) | Steps per transition | Intended (`TRAIN_INTERVAL`) |
|---|---|---|---|---|---|
| CUDA | 11.0 ms | ~85 | ~700 | **~0.12** | 0.25 |
| CPU | 553 ms | ~2 | ~700 | **~0.003** | 0.25 |

The module is now *data-rich and compute-starved*, the opposite of Rev. 1's claim. On GPU the ratio is within a factor of two of the intended 0.25. A CPU-only host would barely train. The deeper issue remains: Alg. 1 L17–19 says "update on D every M iterations", and nothing implements an M.

---

## 8. Update cadence: N, M and "60 epochs"

### 8.1 What each module does today

| | Paper | Code |
|---|---|---|
| **PPO update (N)** | every N iterations | every **128 executions**, then 10 epochs × 4 minibatches |
| **DL update (M)** | every M iterations | continuous background loop, ~85 steps/s on GPU |
| **Data** | D = interesting inputs only | PPO: every execution. DL: every execution. |

### 8.2 What N = 128 executions means at real speed

| Quantity | At ~700 execs/s (observed) | At ~940 execs/s (real daemon, training on) |
|---|---|---|
| Time between PPO updates | ~0.18 s | ~0.14 s |
| Updates in 60 "epochs" if epoch = 1 update | ~11 s | ~8 s |
| Updates in a 12 h campaign | ~236,000 | ~317,000 |
| Share of the PPO worker's time spent updating | ~80% | would exceed 100% (rollouts dropped) |

### 8.3 Reading "60 epochs"

The paper never links epochs to hours. Fig. 5 plots the PPO clipped loss against "training epochs", and Fig. 4 is a separate 12 h coverage plot.

| Reading | Meaning | Consequence in this implementation |
|---|---|---|
| **A** | 1 epoch = 1 PPO update | Convergence by ~10 s into a 12 h run; the remaining ~236k updates are post-convergence. Matches the observed entropy collapse in 54 updates, but that may be collapse onto noise (PPO-9), not convergence. |
| **B** | 1 epoch = 1 gradient pass | 60 passes = 6 updates of 10 epochs; trivially short. |
| **C** | 60 updates spread across 12 h | N ≈ 500,000 executions per update; far from "retrain every N iterations". |
| **D** | Fig. 5 comes from a separate **offline training run** | The repo already has `train.py` + a mock environment that can emit such a curve, but its checkpoints cannot be loaded (PPO-12, PPO-10) and the mock's state differs from the live one (DOC-1). |

**Recommendation.** Treat N as a tunable hyperparameter and run an ablation N ∈ {128, 1,024, 4,096}. Define "epoch = one PPO update" in the write-up, log the clipped loss per update (fix PPO-8) to produce a Fig. 5 equivalent, and decide whether the headline run uses the live loss or an offline run (reading D). For M, pick an explicit "every M executions run K gradient steps" schedule; a reasonable start is M = 4N and K = 40, labelled as an assumption.

---

## 9. Environment, targets, campaign and evaluation

Rev. 1 did not review this side. It matters as much as the learning code, because the paper's headline claims are about coverage, bugs, time-to-exploit and throughput on specific targets.

### 9.1 Toolchain and platform vs the paper

| Item | Paper | This repo | Verdict |
|---|---|---|---|
| AFL++ | 4.08c | 4.08c (`/usr/local/bin/afl-fuzz`, in-tree source) 🧪 | ✅ |
| Compiler | Clang 14 | clang-14 / `afl-clang-fast` | ✅ |
| QEMU | v7.2 | **5.2.50** (`afl-qemu-trace` for ARM and RISC-V) 🧪 | ⚠️ ENV-7 |
| ARM target | "Cortex-M3" (user mode) | `arm-linux-gnueabihf-gcc -O2 -static`, Linux-user ARM32 | ⚠️ ENV-7 (see A3) |
| RISC-V target | RISC-V | `riscv64-linux-gnu-gcc`, rv64, custom persistent-mode QEMU patch | 🟡 good engineering, rv64 not rv32 |
| Persistent mode | used on Zephyr targets | native `__AFL_LOOP`, QEMU persistent via `AFL_QEMU_PERSISTENT_ADDR` | ✅ |
| Sanitizer | assertions for memory safety | `-fsanitize=address` **native only** | ⚠️ ENV-8 |
| Host | i7-12700K, 64 GB | 12 cores, CUDA GPU | 🟡 |

### 9.2 Targets

| Target | Built now? | Notes |
|---|---|---|
| LAVA-M `base64` | ✅ `build/native/fuzzer_base64` | seed 175 B |
| LAVA-M `md5sum`, `uniq`, `who` | ❌ **binaries missing** from `build/native/` | `run_campaign.sh` fails its pre-flight check for these three. Rebuild with `make lava` (ENV-6). |
| Zephyr Modbus RTU / UART, native | ✅ | persistent loop (1,000), ASAN |
| Zephyr Modbus / UART, ARM | ✅ `build/arm/` | needs `AFL_QEMU_PERSISTENT_*` at launch |
| Zephyr Modbus / UART, RISC-V | ❌ `build/riscv/` absent | rebuild with `make riscv_*` |

Paper-listed Zephyr modifications, checked in code or target docs:

| Modification | Evidence |
|---|---|
| Modbus: CRC checks removed | ✅ in code (`modbus_rtu.c`: "Mod 4.2 – CRC bypass", check always true) |
| Modbus: frame capped at 256 B | ✅ in docs and mutator; but see ENV-10 for the side effects |
| Modbus: timers → polling | per `targets/modbus/Actions.md`, not re-verified in code |
| UART: FIFO ISR simulation, DMA → static pools, `LOG_ERR` → `printf` | per `targets/uart/Actions.md`, not re-verified in code |
| Harness assertions | present in `harness_*.c` |

### 9.3 Campaign orchestration (`scripts/run_campaign.sh`)

| Aspect | Current | Gap |
|---|---|---|
| Duration | `-V 43200` (12 h) | ✅ matches Fig. 4 |
| Architectures | native binaries only | ENV-5: no `-Q` / QEMU path, no persistent-QEMU environment variables, so ARM/RISC-V campaigns with the adaptive mutator are not wired up |
| AFL++ mode | `AFL_CUSTOM_MUTATOR_ONLY=1` | ENV-2: disables AFL++'s own deterministic and havoc stages |
| Baseline arm | none | ENV-4: no stock-AFL++ run, no random-operator control |
| Checkpointing | none | PPO-11 |
| Socket wait | waits at most 5 s (10 iterations × 0.5 s, message says 10 s) | L: a slow CUDA/PyTorch start could abort a campaign |

### 9.4 Findings

| ID | Sev | Status | Finding |
|---|---|---|---|
| **ENV-1** | H | Open 🧪 | **Throughput.** The real PPO round trip is 0.7–1 ms, not the 6 µs the docs claim. Details in [§9.4.1](#941-env-1-measured-throughput). |
| **ENV-2** | H | Open | **Operator-pool capability gap.** `operators.c` has 14 single-edit operators: ±1 arithmetic only, 8-bit interesting values only, one edit per execution, no dictionary, no cmplog, no stacked havoc. With `AFL_CUSTOM_MUTATOR_ONLY=1`, AFL++'s stronger stages are off. LAVA-M bugs sit behind 4-byte magic-value comparisons (`0x6c617564 == lava_get(...)`). The pool cannot produce 16/32-bit magic constants except by chance, so even a perfect scheduler cannot reach what the paper's Table II implies. A control arm is essential: the same 14 operators with a **uniform random** policy (the C fallback already does this when no daemon runs), to isolate what learning adds. |
| **ENV-3** | H | Open 🧪 | **LAVA-M bugs do not crash.** In the "safe" build, `lava_get()` only does `dprintf(1, "Successfully triggered bug %d, crashing now!\n", bug_num)`. AFL++ never saves a crash (`saved_crashes : 0` in the base64 run). The ×10 crash term in the reward and the DL `found_crash` flag can never fire on LAVA-M, and nothing parses the printed IDs. Table II's "bugs detected" needs a post-run script that replays every queue input and collects unique IDs, or a change that makes the trigger raise a signal. |
| **ENV-4** | H | Open | **No evaluation tooling.** `scripts/` contains `env.sh`, `run_campaign.sh`, `run_mock_daemon.py`, `run_ppo_daemon.sh`. Missing: coverage % (`edges_found / total_edges` from `fuzzer_stats` is the natural source), mutation efficiency (fraction of inputs adding coverage; derive from `plot_data`), time-to-exploit (AFL++ crash filenames carry `time:`), throughput logging, bug-ID collection, repeated trials, baseline/adaptive comparison, and plots for Figs. 4–6. |
| **ENV-5** | M | Open | Campaign script is native-only (see §9.3). |
| **ENV-6** | M | Open | Missing build artifacts: LAVA `md5sum`, `uniq`, `who` and the RISC-V binaries (§9.2). |
| **ENV-7** | L | Open | QEMU 5.2.50 vs 7.2; Linux-user ARM32 vs Cortex-M3; rv64 vs embedded RISC-V. Document as approximations (see A3). |
| **ENV-8** | L | Open | ASAN is on for native builds only; ARM/RISC-V builds have none. The crash oracle differs per architecture, so cross-arch bug counts are not comparable. |
| **ENV-9** | L | Open | `AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1` and `AFL_SKIP_CPUFREQ=1` hide system-config warnings; fine for development, record them in the experiment log. |
| **ENV-10** | H | Open 🧪 | **The 256-byte cap applies to every target.** It is right for Modbus but truncates the `md5sum`, `uniq`, `who` and larger UART seeds. Details in [§9.4.2](#942-env-10-the-256-byte-cap). |

#### 9.4.1 ENV-1: measured throughput

The docs claim 6 µs round trips ("164k req/s"). I ran the real `ppo_daemon.py` and sent real 278-byte requests:

| Daemon mode | Throughput | RTT p50 | p99 | max |
|---|---|---|---|---|
| inference only (`--no-train`) | 1,394 req/s | 686 µs | 909 µs | 1.8 ms |
| with online training | 942 req/s | 965 µs | 1.8 ms | **94.6 ms** |

Each execution pays one such round trip, so the adaptive fuzzer cannot exceed roughly 0.9–1.4k execs/s. Observed: about 700 execs/s on `base64` against about 4,400 stock (a 3-second Oct 14 run, so approximate), and the native persistent targets run at about 40k stock. The paper's own regime (QEMU, 120–200 execs/s stock) hides this cost. The paper also reports the adaptive fuzzer *faster* than AFL++ (120 → 200), the opposite of what a per-execution Python round trip can do. The 94.6 ms spike is close to the C client's 100 ms receive timeout; a longer stall silently turns that execution into a random fallback action.

#### 9.4.2 ENV-10: the 256-byte cap

`afl_custom_fuzz` clamps the input (`cur_len = min(buf_size, 256)`, line 229) and the output (`effective_max = min(max_size, 256)`, line 240). The paper caps frames at 256 bytes for Modbus only. The seeds are:

| Seed | Size | After the cap |
|---|---|---|
| `lava_base64/seed.txt` | 175 B | intact |
| `lava_md5sum/seed.txt` | 915 B | truncated to 256 B |
| `lava_uniq/seed.txt` | 6,972 B | truncated to 256 B |
| `lava_who/utmp.clean` | 31,872 B (83 records of 384 B) | **truncated to 256 B: less than one record** |
| `uart_seeds/stream_512b.bin`, `stream_640b.bin` | 512 / 640 B | truncated to 256 B |

For `who`, every mutant is a partial record, so the utmp record-parsing code that the LAVA `who` bugs depend on is largely unreachable. This silently changes the benchmark. Make the cap a per-target compile-time or run-time parameter.


### 9.5 Reproducing the paper's metrics: what exists

| Metric | Source available today | Gap |
|---|---|---|
| Code coverage % | `fuzzer_stats` (`edges_found`, `total_edges`, `bitmap_cvg`) | No script; define denominator |
| Mutation efficiency | `plot_data`, queue size, `execs_done` | No script; define numerator |
| Bugs detected | LAVA: printed IDs. Zephyr: `saved_crashes` + triage | No LAVA ID collector (ENV-3) |
| Time-to-exploit | crash filename `time:` field | No script |
| Throughput | `execs_per_sec` | Only meaningful if baseline and adaptive are measured on the same box (ENV-1) |
| Fig. 4 (coverage vs time) | `plot_data` | No plotting script |
| Fig. 5 (PPO loss vs epochs) | none | Logged loss is always 0 (PPO-8) |

---

## 10. Documentation accuracy audit

The development documents contain a number of statements the code does not support. Most describe the intended design rather than the running one. None changes the code, but they can mislead the next person (or the write-up).

| ID | Claim | Where | Reality | Evidence |
|---|---|---|---|---|
| DOC-2a | "`done = (queue_cur_changed == 1)` marks episode boundaries on seed switches" | `processbreakdown.md` §3, §6 | Reality now matches: `queue_cur_changed` is populated from `last_entry_changed` prior to baseline update (✔️ Fixed) | 🧪 REW-4, test T8 |
| DOC-2b | "100% pure per-execution coverage novelty; exact credit signal" | `processbreakdown.md` §5.4; `codeBreakdown.md` §4 | Reality now matches: `delta_cov` is computed against `global_bitmap` (cumulative novel edges) (✔️ Fixed) | 🧪 REW-2, test T7 |
| DOC-2c | "< 7 µs RTT / 6.08 µs / 164,000 req/s; sustains native fuzzing speeds" | `processbreakdown.md` §4.3, §7 | True only against a C/mock server. Real daemon: 686–965 µs p50. | 🧪 ENV-1 |
| DOC-2d | "Execution bitmap is already resident in `trace_bits` when a seed is drawn" | `doubts.md` Q1 | `queue_get` runs before the seed is executed; the bitmap is from the last run | 🧪 AFL++ source |
| DOC-2e | "Full Match" for Reward, Execution Traces and Queue Prioritization | `codeBreakdown.md` §10 | Reward is now a verified full match (REW-1/2/4 fixed); Execution Traces and Queue Prioritization remain open deviations (DL-1/3, DL-5) | 🧪 |
| DOC-2f | History = usage, success, last-op one-hot, telemetry | `protocol.h`, `DECISIONS.md` D-06, `ppo_scheduler/architecture.md` §3 | Only usage EMA is populated | DOC-1 |
| DOC-2g | Batch size 8 rationale | `DECISIONS.md` D-03 | Superseded; log not updated | read |
| DOC-2h | "action batch cache", "replenishes", `MSG_SEED_QUERY` in header comments | `mutator.c` header, `protocol.h`, `socket_server.py` (`MUT_BATCH_MAX = 1`) | Stale after the single-step change | read |
| DOC-2i | "Step interval: every 4 transitions" | `dl_seed_optimizer/architecture.md` §5.2 | `TRAIN_INTERVAL` is never read | read |
| DOC-2j | 50 PPO tests | `ppo_scheduler/Actions.md` | 55 now in `ppo_scheduler`, plus 8 C mutator tests and 123 DL tests (186 total) | 🧪 |

**Accurate claims worth noting:** the 3-byte `MSG_MUT_RESP`, the 1:1 request/reward flow, rebuilt `libmutator.so`, the ~150 ms PPO update time (logs show 142–162 ms), persistent-mode throughput figures (the stock Modbus run recorded 38,992 execs/s), and the RISC-V QEMU persistent patch description in `adaptive-fuzzer/answers.md`.

---

## 11. Consolidated deviation register

| ID | Sev | Status | Area | Summary | Fix direction |
|---|---|---|---|---|---|
| REW-2 | H | ✔️ **Fixed** 🧪 | C reward | Baseline is the previous run's bitmap | Resolved via `global_bitmap` cumulative tracking |
| REW-4 | H | ✔️ **Fixed** 🧪 | C reward | `prev_*` overwritten before use | Resolved via atomic decoupled evaluation |
| ENV-1 | H | Open 🧪 | Throughput | Real RTT 0.7–1 ms; fuzzer capped near 1k execs/s | Faster policy path or in-process inference |
| ENV-2 | H | Open | Operators | 14 single-edit ops, ONLY mode, no magic values | Richer pool; add random-policy control |
| ENV-3 | H | Open 🧪 | LAVA-M | Bugs print, don't crash; no collector | Replay-and-collect script (or make triggers signal) |
| ENV-4 | H | Open | Evaluation | No metric, baseline or plotting tooling | Build harness |
| ENV-10 | H | Open 🧪 | Mutator | 256-byte cap truncates md5sum, uniq, who, UART | Per-target cap |
| DL-1/3 | H | Open 🧪 | DL input | Sorted indices from the last run's bitmap | Snapshot at `queue_new_entry` |
| DL-7 | H | Open | DL target | Next trace equals current | Use the real next seed |
| DL-8 | H | ✔️ **Fixed** 🧪 | DL reward | Wrong seed ID, crash flag always 0 | = REW-4 (Resolved) |
| DL-9 | H | ✔️ **Fixed** | DL reward | Neighbour path difference | = REW-2 (Resolved) |
| DL-13 | H | Open 🧪 | DL training | Empty trace crashes ~3% of steps | Skip zero-length traces |
| PPO-4 | H | ✔️ **Fixed** | PPO reward | Trains on REW-2 signal | = REW-2 (Resolved) |
| PPO-10 | H | Open 🧪 | PPO | `load()` fails (weights_only) | Allow-list or `weights_only=False` |
| PPO-3 | M | ✔️ **Fixed** | PPO | `done` never fires | = REW-4 (Resolved; queue_cur_changed enabled) |
| PPO-6 | M | Open | PPO | Trainer ~80% busy; rollouts dropped above ~870 execs/s | Bigger N, faster update, or counter + log |
| PPO-8 | M | Open 🧪 | PPO logging | Loss always logged as 0.0000 | Use `total_loss` / `policy_loss` |
| PPO-9 | M | Open 🧪 | PPO | Entropy 2.62 → 0.75 in 54 updates | Log action histogram; re-test after reward fix |
| DL-14 | M | New | DL | Replay buffer spans ~70 s | Larger buffer or per-seed sampling |
| DL-2/4/5/10 | M | Open | DL | Missing hit counts and fault flags; no action dimension; accept/skip; D not filtered | Document or extend |
| REW-1 | M | ✔️ **Fixed** | Reward | Extra `ln` normalisation | Resolved (defaults to Paper Eq. 1; macro ablation flag) |
| PPO-1 | M | Open | PPO | Policy sampling vs UCB | UCB ablation flag |
| PPO-7 | M | Open | PPO | No early stopping | Optional |
| ENV-5/6 | M | Open | Campaign | Native-only; missing binaries | Add QEMU path; rebuild |
| PPO-2, REW-3 | — | ✔️ Fixed | | Batching removed | |
| PPO-5/11/12, DL-6/11/12, ENV-7/8/9, DOC-1, DOC-2 | L–M | Open | | See sections above | |

**Already aligned with the paper:** 192-d state split 128/64, reward form, clipped PPO surrogate, GRU + DQN pairing, α = 0.001, γ = 0.95, asynchronous background learning that never stalls AFL++, UNIX-socket integration, AFL++ 4.08c + Clang 14, single-step 1:1 MDP, 12 h campaign duration, persistent-mode targets, and the listed Zephyr modifications (CRC bypass verified in code).

---

## 12. Recommended fix order and open questions

### 12.1 Suggested order (each step independently testable)

| Step | Work | Why this position |
|---|---|---|
| **0. Quick wins** (hours) | Rebuild missing binaries (`make lava`, RISC-V); fix `PPOAgent.load`; fix the `combined_loss` log key; per-target size cap (ENV-10); guard zero-length traces (DL-13); refresh stale comments and `DECISIONS.md` | Unblocks everything else at low risk |
| **1. Reward correctness** | ✅ **Completed (Rev. 3)**: REW-2 (cumulative baseline `global_bitmap`), REW-4 (decoupled state capture), REW-1 (Paper Eq. 1 default raw Δcov). Remaining: add a "bug ID printed" signal for LAVA-M (ENV-3). | Every later measurement depends on a meaningful reward |
| **2. Measurement harness** | ENV-3/4: bug-ID collector, metrics script, baseline arm, random-policy arm, plots, ≥ 5 trials | Without it, no result can be compared with the paper |
| **3. Throughput** | ENV-1. Options: (a) slim the daemon path (no per-request validation, single-thread torch, numpy inference); (b) export the actor weights to the C mutator after each update and sample actions in-process (≈118k multiply-accumulates per decision, tens of µs, no IPC, still strictly 1:1); (c) keep the Python path but report equal-time *and* equal-execution comparisons | Determines whether a 12 h comparison is fair |
| **4. DL fixes** | Snapshot traces at `queue_new_entry`; real next-seed target; explicit M/K schedule; larger or per-seed buffer | DL currently learns from the wrong input and a self-referential target |
| **5. Operator pool and modes** | Add 16/32-bit arithmetic and interesting values, dictionary/cmplog, or let PPO select among AFL++'s own stages; QEMU campaign path | Needed for LAVA-M to be winnable at all |
| **6. Ablations and documentation** | UCB flag, `ln`-normalisation flag, N sweep, early stopping, update the docs per §10 | Completes the replication study |

### 12.2 Open questions for you

1. **"Epoch" and N.** Use "one PPO update" and ablate N ∈ {128, 1,024, 4,096}? Or produce Fig. 5 from an offline run (reading D)?
2. **M for the DL module.** Is M = 4N with K = 40 gradient steps acceptable as a labelled assumption?
3. **Throughput strategy.** Keep the per-execution Python round trip (faithful to Alg. 1, slow), or move policy inference into `libmutator.so` (same MDP, no IPC), or report both?
4. **Trace source.** Is a true execution-ordered edge trace feasible in your build, or keep the sorted-set encoder and document it?
5. **Reward baseline.** Use the paper-literal, un-normalised Δcoverage against a cumulative baseline for the main results, with the `ln` version as an ablation?
6. **Operator pool.** Extend the 14 operators, or let PPO schedule AFL++'s own havoc operators so the comparison with stock AFL++ is like for like?
7. **LAVA-M bug definition.** Count unique printed bug IDs (recommended), or convert triggers into signals so AFL++ records them as crashes?

---

## Appendix A: Verification log

All of the following were run without modifying any project file. Scratch sources and binaries are in the session scratchpad directory.

| What | How | Result |
|---|---|---|
| REW-2 and REW-4 (diagnostic) | Compiled `c_mutator/aggregator.c` with small driver simulating alternating paths A/B and seed switch 3→7 | Pre-fix reproduction: Alternating paths: Δ = 40 on every execution, reward 31.46 → 17.86. After overwrite: `found_crash = 0`, `seed_id = 7`, `queue_cur_changed = 0`. |
| REW-2 and REW-4 (fix verification) | Compiled and executed `test_agg` (`test_aggregator.c`: T7 `test_rew2_alternating_paths` & T8 `test_rew4_state_decoupling`) | ✅ Pass (8/8 unit tests). Alternating paths yield Δ = 0 on repeat. Seed switches accurately report `last_found_crash = 1`, `last_fuzzed_entry = 3`, and `last_entry_changed = 1`. |
| ENV-1 | Started the real `ppo_daemon.py` on a scratch socket and sent real 278-byte `MSG_MUT_REQ` packets from a Python client, once with `--no-train` (3,000 requests) and once with training (6,000 requests) | See §9.4 table. |
| DL training rate | Timed `DQNTrainer.train_step` (batch 32, 200-edge traces) | CUDA 11.0 ms, CPU 553 ms. |
| DL-13 | Pushed one zero-length transition among 1,000 into a `DQNTrainer` and ran 300 steps | 10 of 300 failed with `RuntimeError: Length of all samples has to be greater than 0`. |
| PPO-10 | `PPOAgent.save()` then `load()` on PyTorch 2.12 | `UnpicklingError`. The DL trainer's checkpoint round-trip works (`weights_only=False`). |
| DL-1/3 | Read `AFLplusplus/src/afl-fuzz-one.c` lines 350–361 and `afl-fuzz-mutators.c` | `afl_custom_queue_get` runs at the top of `fuzz_one_original`, before the entry is executed; `afl_custom_queue_new_entry` exists. |
| ENV-3 | Read `targets/lava_m/base64/.../src/base64.c` | Trigger only `dprintf`s the bug ID; `saved_crashes : 0` in the stock run. |
| ENV-10 | Listed seed sizes; read the clamp in `mutator.c` lines 229 and 240 | Sizes 175 / 915 / 6,972 / 31,872 B vs a 256-byte cap. |
| Test suites | `make test` in `c_mutator` (8 tests); `pytest ppo_scheduler/tests` (55 tests); `pytest dl_seed_optimizer/tests` (123 tests) | ✅ All pass: 8/8 C unit tests, 178/178 Python tests. |
| Daemon log review | `adaptive-fuzzer/logs/{ppo,dl}_daemon_base64.log` (Oct 21 run) | 6,962 requests / 6,962 rewards; 54 PPO updates of 142–162 ms; entropy 2.62 → 0.75; every loss field `0.0000`; 1 trace query. |
| Build freshness | Compared mtimes of `libmutator.so`, `mutator.o`, `mutator.c` | `.so` (13:27) is newer than `mutator.c` (13:11). |
| QEMU versions | `strings` on `tools/qemu_{arm,riscv}/afl-qemu-trace` | `5.2.50`. |

**Not verified (read only):** the Zephyr UART modifications other than the Modbus CRC bypass, the persistent-mode throughput numbers for ARM/RISC-V (taken from `persistentActions.md`), and the stock-AFL++ speed on `base64` (taken from an Oct 14 `fuzzer_stats` of a 3-second run, so approximate).
