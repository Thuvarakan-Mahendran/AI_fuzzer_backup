# Adaptive Fuzzing Framework: Learning-Module Architecture and Paper-Alignment Review

> **Scope.** This document describes the two learning modules, `ppo_scheduler/` and `dl_seed_optimizer/`, and the C-side feedback pipeline that feeds them. It covers their inputs, networks, hyperparameters and training flow.
> **Paper.** *Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning* (Khan, Pashiourtides, Marnerides, IEEE DSC 2025), referred to below as "the paper" or "Alg. 1".
> **Method.** Every statement was checked against the source files, not only the existing `architecture.md` files. Where the code and the older docs disagree, the code wins and the disagreement is flagged.
> **Status.** Analysis only. No code was changed.

## Table of contents

1. [Legend and how to read the deviation tags](#1-legend)
2. [System overview](#2-system-overview)
3. [What the paper actually specifies](#3-what-the-paper-actually-specifies)
4. [Shared plumbing: AFL++ → aggregator → IPC](#4-shared-plumbing)
5. [Module A: PPO mutation scheduler](#5-module-a-ppo-mutation-scheduler)
6. [Module B: DL seed optimizer](#6-module-b-dl-seed-optimizer)
7. [Update cadence: N, M and "60 epochs"](#7-update-cadence-n-m-and-60-epochs)
8. [Consolidated deviation register](#8-consolidated-deviation-register)
9. [Recommended fix order and open questions](#9-recommended-fix-order-and-open-questions)

---

## 1. Legend

Deviation tags are used throughout and collected in [§8](#8-consolidated-deviation-register).

| Tag | Meaning |
|---|---|
| ✅ **Paper** | The value or mechanism is stated in the paper and matches. |
| 🟡 **Assumed** | The paper is silent and the implementation chose a standard or reasonable value. This is not a deviation, but it is a reproducibility risk. |
| ⚠️ **Deviation** | The paper states or implies something different from what the code does. |
| 🔴 **Bug** | The code does not do what its own comments or docs say. This affects learning quality whatever the paper says. |
| 📄 **Doc≠Code** | The older `architecture.md` claims something the code does not do. |

---

## 2. System overview

```mermaid
flowchart LR
    subgraph AFL["AFL++ process (libmutator.so)"]
        Q["afl_custom_queue_get()<br/>seed switch"]
        F["afl_custom_fuzz()<br/>every exec"]
        AGG["aggregator.c<br/>reward + 128-bit fold + history"]
        TC["trace_collector.c<br/>edge list to /dev/shm"]
        F --> AGG
        Q --> TC
    end

    subgraph PPO["ppo_daemon.py (/tmp/afl_ai_bridge.sock)"]
        PA["Actor MLP"]
        PC["Critic MLP"]
        RB["RolloutBuffer T=128"]
        PT["BackgroundTrainer<br/>PPO update"]
    end

    subgraph DL["dl_daemon.py (/tmp/afl_dl_bridge.sock)"]
        NET["Embedding → GRU → MLP head<br/>Q(trace)"]
        RP["ReplayBuffer 50k"]
        DT["BackgroundDQNWorker<br/>DQN update"]
    end

    AGG -- "MSG_MUT_REQ: 128-bit cov + 64-float history + reward" --> PA
    PA -- "MSG_MUT_RESP: 8 operator IDs" --> F
    TC -- "MSG_TRACE_SUBMIT + .trace file" --> NET
    NET -- "MSG_TRACE_SCORE: Q, accept/skip" --> Q
    AGG -- "MSG_DL_REWARD" --> RP
    RB --> PT --> PA
    RP --> DT --> NET
```

| | Module A: PPO scheduler | Module B: DL seed optimizer |
|---|---|---|
| **Question it answers** | *Which mutation operator next?* | *Is this queue seed worth fuzzing?* |
| **Paper name** | RL-based mutation scheduler (PPO) | DL-based seed prioritizer (RNN → DQN) |
| **Algorithm** | On-policy PPO-Clip + GAE | Off-policy DQN, replay buffer, target network |
| **Input** | 192-d vector (coverage fold + history) | Variable-length list of edge IDs |
| **Output** | Categorical over K = 14 operators | Scalar Q → accept / skip |
| **Hook in AFL++** | `afl_custom_fuzz` | `afl_custom_queue_get` |

---

## 3. What the paper actually specifies

The paper is short on training detail. This table separates what is given from what has to be assumed.

| Topic | Paper statement | Source in paper |
|---|---|---|
| State (PPO) | 128-d binary coverage vector + 64-d mutation-history vector | §III-B.1 |
| Action (PPO) | Pick one strategy from the AFL++ operator pool | §III-B.1 |
| Reward | `R_t = Δcoverage + λ_crash·I_crash + λ_novelty·I_novel`, λ values **not given** | Eq. 1 |
| PPO objective | Clipped surrogate, ratio `r_t(θ)`, advantage `A_t`, ε **not given** | Eq. 2 |
| PPO retraining | "retrains every **N** iterations" on dataset D, N **not given** | Alg. 1 L9–11 |
| DL encoder | An RNN over the execution trace (coverage + fault feedback) | §III-B.2, Fig. 2 |
| DL head | A DQN estimating long-term reward for mutating that seed | §III-B.2 |
| Q-update | `Q(s,a) ← Q + α[r + γ·maxQ(s′,a′) − Q]`, **α = 0.001, γ = 0.95** | Eq. 3 |
| DL retraining | "Update DL Optimizer on D every **M** iterations", M **not given** | Alg. 1 L17–19 |
| What goes in D | An input is stored in corpus and D only if it yields new coverage or a crash | Alg. 1 L6–8 |
| Mutation choice | `argmax_i UCB_i` over mutation strategies | Alg. 1 L12–13 |
| Seed use | DL refines/ranks the seed before mutation | Alg. 1 L4, §III-B.2 |
| Convergence | PPO clipped loss "converges within **60 epochs**" | §IV-D, Fig. 5 |
| Campaign length | 12-hour campaigns on LAVA-M | Fig. 4 |
| Throughput | ~200 execs/s on Zephyr under QEMU | §IV-B |
| Early stopping | Mentioned for PPO training | §IV-G |
| Everything else | Network widths, learning rates for PPO, minibatch size, epochs per update, buffer sizes, ε-greedy, GAE λ, value/entropy coefficients | **not specified** |

> The only learning hyperparameters the paper gives numerically are the DQN **α = 0.001** and **γ = 0.95**.

---

## 4. Shared plumbing

Both modules are fed by the same AFL++ process through `adaptive-fuzzer/c_mutator/`.

### 4.1 The batch loop (`mutator.c`)

AFL++ calls `afl_custom_fuzz()` once per execution. The mutator keeps a small queue of operator IDs:

```
afl_custom_fuzz()
 ├─ if action queue empty → replenish_action_queue()
 │    1. snapshot AFL++ (trace_bits, saved_crashes, current_entry)
 │    2. r = agg_compute_reward()          ← deferred reward R_{t-1}
 │    3. send MSG_DL_REWARD to DL daemon
 │    4. build MSG_MUT_REQ (cov fold, history, r, queue_cur_changed)
 │    5. send to PPO daemon → receive 8 operator IDs (fallback: random op)
 ├─ pop next operator ID
 ├─ agg_update_history(op)                 ← decay all slots ×0.95, history[op] += 1
 └─ mutate_apply(op, buffer)               ← AFL++ then executes the target
```

So **one PPO "iteration" = one IPC request = 8 target executions** (`MUTATOR_BATCH_SIZE = 8`).

### 4.2 What the PPO state really contains

The 192-d state is `[128-bit coverage fold] ++ [64 floats history]`.

| Slice | Built by | Actual content in code |
|---|---|---|
| `[0:128]` | `agg_fold_bitmap` | For every non-zero byte at index *i* of the AFL++ bitmap, set bit `i mod 128`. This is a hash-folded OR. |
| `[128:142]` | `agg_update_history` | EMA usage of operators 0–13: `h *= 0.95` on all slots, then `h[op] += 1`. |
| `[142:192]` | not written | **Always 0.** |

📄 **Doc≠Code (DOC-1).** `ppo_scheduler/architecture.md` and the config comments describe the history as four 16-slot blocks: usage, success EMA, last-operator one-hot, and campaign telemetry. `aggregator.c` populates only the usage EMA (grep for `history[` finds only the decay loop and `history[executed_op] += 1`). The success, last-op and telemetry slices are never filled on the real path. They exist only in `ppo_scheduler/environment.py`, the mock training environment. The daemon's one-hot sanity check on `hist[32:48]` is therefore a no-op.
**Effect on the paper:** the paper's "64-d mutation history" is satisfied loosely by a usage-only vector, so this is not a fidelity problem. It does mean the code and docs disagree, and 50 of the 64 history inputs are constant zeros.

### 4.3 The reward actually computed (`aggregator.c:agg_compute_reward`)

```
delta_cov = popcount( cur_trace_bits & ~prev_bitmap )          # bits set now but not in previous snapshot
norm_cov  = delta_cov / ln(e + total_execs)
R         = norm_cov + 10·I_crash + 1·I_novel
prev_bitmap ← cur_trace_bits                                    # baseline replaced EVERY call
```

| Item | Paper | Code | Tag |
|---|---|---|---|
| Form `Δcov + λc·I_crash + λn·I_novel` | ✅ Eq. 1 | Same shape | ✅ |
| λ_crash = 10, λ_novelty = 1 | not given | chosen | 🟡 |
| `/ ln(e + execs)` on Δcov | absent | added | ⚠️ **REW-1** |
| Meaning of Δcoverage | new coverage found (global discovery) | new bits relative to the **previous snapshot's own bitmap** | 🔴 **REW-2** |
| Sampling | every executed input | one exec in 8 | 🔴 **REW-3** |

- **REW-2.** `prev_bitmap` is overwritten with the latest `trace_bits` on every call. AFL++'s `trace_bits` is the per-execution map, not the cumulative virgin map. The reward is therefore "this run touched edges the previous sampled run did not". That is path-to-path difference, not coverage discovery. Two unrelated paths give a positive reward even when nothing new was found globally. A true Δcoverage needs a cumulative baseline (a running OR) or AFL++'s `virgin_bits`.
- **REW-3.** The reward is computed only in `replenish_action_queue`, once per 8 executions. It sees only the 8th execution's bitmap. The other 7 executions of the batch leave no trace in the reward.
- **REW-4 (ordering bug).** `agg_compute_reward` overwrites `prev_crashes` and `prev_entry` with the current snapshot. Afterwards `mutator.c` computes
  - `found_crash = snap.saved_crashes > agg.prev_crashes`, which is always false,
  - `seed_id = agg.prev_entry`, which is the *current* entry rather than the one that was fuzzed,
  - and `agg_build_mut_request` computes `queue_cur_changed = current_entry != agg->prev_entry`, which is always 0.

  Net effect: the DL module's crash flag is always 0, and the PPO episode boundary `done` is never set.
  The PPO reward itself is not affected, because `I_crash` is computed before the overwrite.

---

## 5. Module A: PPO mutation scheduler

Files: `ppo_scheduler/{config,networks,agent,buffer,losses,state_preprocessor,ppo_daemon}.py`

### 5.1 Inputs and how they reach the network

```mermaid
sequenceDiagram
    participant C as C mutator
    participant D as ppo_daemon.handle_client
    participant P as StatePreprocessor
    participant A as Actor / Critic
    participant B as RolloutBuffer
    C->>D: MSG_MUT_REQ(cov16B, hist64f, R_{t-1}, queue_cur_changed)
    D->>D: unpackbits(cov16B) → 128 floats, concat hist → s_t [192]
    D->>P: s_t
    P->>P: [0:128] unchanged, [128:192] Welford z-score
    P->>A: normalised state
    A-->>D: action a_t, log π(a_t|s_t), V(s_t)
    D->>D: sample 7 more actions from the SAME policy
    D-->>C: MSG_MUT_RESP (8 operator IDs)
    D->>B: add(s_{t-1}, a_{t-1}, R_{t-1}, s_t, V, logπ, done)
    Note over B: when len(B)==128 → hand to BackgroundTrainer
```

Key points:

- **Reward is deferred by one step.** `R_{t-1}` arrives with the request for `s_t`. The transition recorded at `s_{t-1}` is therefore stored as `(s_{t-1}, a_{t-1}, R_{t-1}, s_t)`.
- **Normalisation.** Coverage bits are never normalised. The 64 history floats are z-scored with running Welford statistics. Statistics update during interaction and are frozen during gradient epochs.
- **Batch of 8.** The daemon draws the primary action plus 7 more from the same policy for the same state.

### 5.2 Network architecture

```
Actor : 192 → Linear 256 → Tanh → Linear 256 → Tanh → Linear K=14 → Categorical(logits)
Critic: 192 → Linear 256 → Tanh → Linear 256 → Tanh → Linear 1     → V(s)
Init  : orthogonal (gain 1.0), actor head gain 0.01, critic head gain 1.0, biases 0
```

- Actor and critic are separate networks with no shared trunk, each with its own Adam optimizer.
- Loss: `L = L_clip + 0.5·L_value − 0.01·Entropy`.
- Advantage: GAE-λ, then normalised to zero mean and unit variance within the rollout.

| Component | Paper | Tag |
|---|---|---|
| PPO with clipped surrogate | ✅ Eq. 2 | ✅ |
| Separate actor/critic MLPs, Tanh, width 256 | not specified | 🟡 |
| Value and entropy terms, GAE | not specified (standard PPO) | 🟡 |

### 5.3 Hyperparameters (`ppo_scheduler/config.py`)

| Parameter | Value | Source |
|---|---|---|
| `STATE_DIM` | 192 (128 + 64) | ✅ Paper |
| `ACTION_DIM` | 14 (daemon overrides the config default of 8) | 🟡 (operator pool is custom, not AFL++'s) |
| `GAMMA` | 0.95 | 🟡 (paper gives 0.95 only for the DQN) |
| `GAE_LAMBDA` | 0.95 | 🟡 |
| `CLIP_EPSILON` | 0.2 | 🟡 |
| `ACTOR_LR` / `CRITIC_LR` | 3e-4 / 1e-3 | 🟡 |
| `ROLLOUT_LENGTH` (**N**) | 128 requests ≈ 1,024 execs | 🟡 |
| `PPO_EPOCHS` | 10 | 🟡 |
| `MINIBATCH_SIZE` | 32 (4 minibatches/epoch, 40 gradient steps per update) | 🟡 |
| `VALUE_COEF` / `ENTROPY_COEF` | 0.5 / 0.01 | 🟡 |
| `MAX_GRAD_NORM` | 0.5 | 🟡 |
| `LAMBDA_CRASH` / `LAMBDA_NOVELTY` | 10.0 / 1.0 | 🟡 |
| `COVERAGE_WINDOW` | 100 (only used by the mock env) | 🟡 |
| Daemon `batch_size` | 8 actions per request | 🟡 |
| `SEED` | 42 | ✅ (the paper says seeds were fixed) |

### 5.4 Training process flow

```
repeat forever (AFL++ drives the clock):
  1. MSG_MUT_REQ arrives  → decode state, sample 8 actions, reply (<1 ms)
  2. Store transition (s_{t-1}, a_{t-1} primary only, R_{t-1}, V, logπ, done)
  3. If buffer has 128 transitions:
       a. submit buffer to BackgroundTrainer (queue size 4; if full → rollout is DROPPED)
       b. start a fresh buffer
  4. Trainer thread, per rollout:
       a. bootstrap V(s_T); GAE backward pass; returns = A + V; normalise A
       b. for epoch in 1..10:
            shuffle 128 → 4 minibatches of 32
            loss = clip + 0.5·value − 0.01·entropy ; Adam step on actor and critic
       c. weights updated in place
  Meanwhile inference keeps using the live (changing) weights.
```

### 5.5 PPO deviations and defects

| ID | Tag | Finding |
|---|---|---|
| **PPO-1** | ⚠️ | **Action selection.** Alg. 1 L12–13 selects `argmax UCB_i`, but the code samples from the learned policy. The paper's own text says PPO selects the strategy, so the pseudocode and text conflict. Sampling is the more coherent reading. Treat UCB as an optional ablation flag. |
| **PPO-2** | 🔴 | **Credit assignment.** The reward covers a batch of 8 executions that used 8 sampled actions, but only the primary action and its `log_prob` are stored. The other 7 actions are never trained on and the advantage is attributed to the wrong action. Fix: one action per request, or store all 8 with split reward. |
| **PPO-3** | 🔴 | **`done` never fires** (see REW-4), so GAE never resets at seed boundaries. Whether it should is a design decision, but today it is dead logic. |
| **PPO-4** | ⚠️ | **Reward quality** (REW-1/2/3). PPO learns from a noisy path-difference signal sampled 1 in 8. |
| **PPO-5** | 🟡 | **Stale rollout.** Weights change in the background while the next rollout is being collected, so the stored `log_prob` is slightly off-policy. The effect is small. |
| **PPO-6** | 🟡 | **Dropped rollouts.** `trainer.submit` silently discards a rollout when its queue is full. This is only logged. |
| **PPO-7** | ⚠️ | **Early stopping** is mentioned in the paper's validity section and is not implemented. |
| **DOC-1** | 📄 | History layout is usage-only (see §4.2). |

---

## 6. Module B: DL seed optimizer

Files: `dl_seed_optimizer/{config,tokenizer,trace_reader,models,replay_buffer,trainer,reward,dl_daemon}.py`, `c_mutator/trace_collector.c`

### 6.1 Inputs and how they reach the network

```mermaid
sequenceDiagram
    participant C as C mutator (queue_get)
    participant S as /dev/shm/afl_dl_traces
    participant D as dl_daemon.handle_client
    participant N as SeedQNetwork
    C->>C: trace_extract_from_bitmap(fsrv.trace_bits)
    C->>S: write <seed_id>.trace  [seed_id, len, uint16 edges...]
    C->>D: MSG_TRACE_SUBMIT(seed_id, path)
    D->>S: read_trace(path) → uint16[] edges
    D->>D: tokenize: token = edge_id + 1  (0 = pad)
    D->>N: score_single(tokens)  (Q-cache hit skips this)
    N-->>D: Q
    D->>D: accept = ε-accept OR Q ≥ 50th percentile of last 500 Qs
    D-->>C: MSG_TRACE_SCORE(Q, accept)   → AFL++ fuzzes or skips the seed
    Note over C,D: later: MSG_DL_REWARD(seed_id, delta_edges, found_crash, execs) → ReplayBuffer
```

### 6.2 What the "trace" really is

`trace_extract_from_bitmap` does this:

```c
for i in 0..map_size: if (trace_bits[i]) trace_append_edge(i & 0xFFFF)
```

So the sequence fed to the GRU is **the list of non-zero bitmap indices in ascending index order**, taken from `fsrv.trace_bits` at the moment `afl_custom_queue_get` runs.

| Property | Paper | Code | Tag |
|---|---|---|---|
| Ordering | "temporal dependencies in coverage" | hash-index order, **not** execution order | 🔴 **DL-1** |
| Content | coverage **and fault feedback** | edge IDs only (no hit-count bucket, no fault flags) | ⚠️ **DL-2** |
| Whose trace | the candidate seed's trace | whatever ran last in the fuzzer; `trace_bits` is stale at queue switch and may belong to a different input | 🔴 **DL-3** |

A GRU over a sorted set of edge IDs is effectively a set encoder, so the recurrence adds little over a bag of edges. `Actions.md`/`architecture.md` mention `(edge_id, hit_count_bin, fault_flags)` steps for the legacy `MSG_SEED_QUERY` path. The primary path uses none of them.

### 6.3 Network architecture

```
tokens [B, L]  (0 = pad, 1..65536 = edge_id+1)
  → Embedding(65537, 32, padding_idx=0)                 ≈ 8.4 MB
  → pack_padded_sequence (variable length, no truncation)
  → GRU(32 → 128), 1 layer, unidirectional
  → h_n[-1]  [B, 128]  latent seed vector
  → Linear 128→64 → ReLU → Linear 64→1
  → Q(trace)  [B]
```

| Component | Paper | Tag |
|---|---|---|
| Recurrent trace encoder | RNN | ✅ (GRU is a valid RNN) |
| DQN value head | DQN | ✅ in spirit |
| Q is a function of the trace only | paper writes `Q(s,a)` with `max_a′ Q(s′,a′)` | ⚠️ **DL-4**: single-output net with no action dimension. The target is `r + γ·Q_target(next_trace)`; there is no max over actions. |
| Ranks seeds in the queue | "ranks seeds in AFL++'s queue … prioritize high-impact seeds" | ⚠️ **DL-5**: a binary accept/skip filter against a rolling percentile. Nothing is reordered. |
| Embed 32, GRU 128, MLP 64 | not specified | 🟡 |

### 6.4 Hyperparameters (`dl_seed_optimizer/config.py`)

| Parameter | Value | Source |
|---|---|---|
| `LEARNING_RATE` (α) | **0.001** (Adam) | ✅ Paper |
| `GAMMA` (γ) | **0.95** | ✅ Paper |
| `VOCAB_SIZE` | 65,537 | 🟡 (AFL++ map size + pad) |
| `EMBED_DIM` / `GRU_HIDDEN` / `GRU_LAYERS` / `DQN_HIDDEN` | 32 / 128 / 1 / 64 | 🟡 |
| `BUFFER_CAPACITY` | 50,000 (FIFO) | 🟡 |
| `BATCH_SIZE` | 32 | 🟡 |
| `MIN_BUFFER_SIZE` | 1,000 | 🟡 |
| `TRAIN_INTERVAL` | 4, **defined but never used** | 🔴 **DL-6** |
| `TARGET_SYNC` | 1,000 gradient steps (hard copy) | 🟡 |
| `MAX_GRAD_NORM` | 1.0 | 🟡 |
| Loss | Huber (`SmoothL1`) | 🟡 (paper shows plain TD) |
| `ACCEPT_PERCENTILE` | 50 (top half of the last ≤500 Qs; accept-all while <10 samples) | 🟡 |
| `EPSILON_START` / `MIN` / `DECAY` | 0.10 / 0.01 / 0.9995 per **gradient step** | 🟡 |
| `LAMBDA_CRASH` / `LAMBDA_NOVELTY` | 10.0 / 1.0 | 🟡 |

### 6.5 Training process flow

```
IPC thread (per message):
  MSG_TRACE_SUBMIT → read trace → Q (cached per (seed_id, model_version)) → accept/skip → reply (<2 ms)
  MSG_DL_REWARD    → r = compute_dl_reward(delta_edges, found_crash, total_execs)
                   → Transition(trace, r, next_trace, done=found_crash) → ReplayBuffer.push

Background worker thread (runs in a tight loop, 1 ms sleep after each step):
  if len(buffer) < 1000: sleep 20 ms
  else:
    batch = sample 32 uniformly
    y = r + 0.95 · Q_target(next_trace) · (1 − done)
    loss = Huber(Q_online(trace), y) ; Adam step (lr 1e-3, clip 1.0)
    every 1000 gradient steps: target ← online, model_version++, Q-cache cleared
    ε ← max(0.01, ε · 0.9995)
```

### 6.6 DL deviations and defects

| ID | Tag | Finding |
|---|---|---|
| **DL-1/2/3** | 🔴/⚠️ | Trace content and ordering (see §6.2). |
| **DL-4** | ⚠️ | No action dimension and no `max_a′`. |
| **DL-5** | ⚠️ | Accept/skip filter, not ranking. |
| **DL-6** | 🔴 | **No M.** The paper updates "every M iterations on D" in batches (Alg. 1 L17–19). The worker instead trains continuously. `TRAIN_INTERVAL = 4` was meant to be a "one gradient step per 4 new transitions" gate and is dead config. Transitions arrive about once per 8 execs (one `MSG_DL_REWARD` per replenish, so roughly 25/s at 200 execs/s). The worker can run up to ~1,000 steps/s. That is on the order of 40 or more gradient steps per new transition, against an intended 0.25. This causes heavy sample reuse and overfitting to early data. `TARGET_SYNC` and ε-decay then advance on wall-clock time rather than on data. ε reaches its floor after about 4,600 steps, within minutes. |
| **DL-7** | 🔴 | **Self-referential bootstrap.** `next_trace` is the trace of `last_seed_id`. That variable changes only at a queue switch, so for nearly every reward the "next" trace equals the current trace. The target is `r + γ·Q_target(same trace)`, which drives Q towards `r / (1 − γ)` per seed. It does not learn the long-term value of switching to a new seed. |
| **DL-8** | 🔴 | **Wrong `seed_id` and crash flag** on reward messages (REW-4): the reward is attributed to the current entry rather than the fuzzed one, and `found_crash` is always 0. The ×10 crash signal never reaches the DQN. |
| **DL-9** | ⚠️ | **Reward quality.** `delta_edges` is the single-sample path-difference from REW-2/3, passed through `compute_dl_reward(prev=0, curr=delta_edges)`. |
| **DL-10** | ⚠️ | **Contents of D.** The paper stores only inputs that gave new coverage or a crash. The code stores a transition for every reward message, including zero-reward ones. |
| **DL-11** | 🟡 | **Cache staleness.** The Q-cache is cleared only on target sync (every 1,000 steps), while the online network changes every step. Cached scores can be up to 1,000 updates old. |
| **DL-12** | 🟡 | **ε semantics.** The docs say ε picks "a random seed". The code makes ε the probability of *accepting* a seed regardless of Q. |

---

## 7. Update cadence: N, M and "60 epochs"

### 7.1 What each module does today

| | Paper | Current code |
|---|---|---|
| **PPO update (N)** | every N iterations, batch on D | every **128 requests ≈ 1,024 execs**, then 10 epochs × 4 minibatches |
| **DL update (M)** | every M iterations, batch on D | **continuous**, ≥1,000 transitions in buffer, 1 step per ~1 ms |
| **Data source** | D = interesting inputs only | PPO: all transitions. DL: all reward messages. |

### 7.2 Reading "60 epochs"

The paper never ties epochs to hours. Fig. 5 plots the PPO clipped loss against "training epochs" and says it converges within 60. Fig. 4 is a separate 12-hour coverage-versus-time plot.

| Interpretation | Meaning here | Wall-clock at 200 execs/s |
|---|---|---|
| **A (recommended)** | 1 epoch = 1 PPO update cycle (one N-iteration rollout, then training) | 60 updates × 1,024 execs ≈ **5 minutes** |
| B | 1 epoch = 1 gradient pass | 60 passes = 6 updates of 10 epochs ≈ 30 s |
| C | Spread 60 updates across a 12-hour campaign | N ≈ 144k execs ≈ 18k requests |

- Under A, convergence by update 60, then continued adaptation for the remaining ~8,400 updates of a 12 h run, fits the paper's claim of early convergence plus "sustained upward trend" in Fig. 4.
- The recommendation is to keep N = 128 requests, log the clipped loss per update to reproduce Fig. 5, and state the definition of "epoch" in the write-up.
- **M is unspecified.** Pick M greater than N, because DL transitions are noisier and the replay buffer is meant to decorrelate them. Implement it as "every M iterations run K gradient steps". A reasonable starting point is M = 4N and K = 40, which matches the PPO's 40 gradient steps per update. This is an assumption and should be labelled as one.

---

## 8. Consolidated deviation register

Severity: **H** = changes learning behaviour, **M** = changes fidelity, **L** = cosmetic or documentation.

| ID | Sev | Module | Summary | Fix direction |
|---|---|---|---|---|
| REW-2 | H | shared (C) | Reward baseline is the previous sampled run, not cumulative coverage | Keep a cumulative OR bitmap, or use `virgin_bits` |
| REW-3 | H | shared (C) | Reward sees 1 of every 8 execs | Accumulate Δ across the batch |
| REW-4 | H | shared (C) | `prev_*` overwritten before use: DL crash flag always 0, wrong `seed_id`, PPO `done` never set | Capture old values before `agg_compute_reward` or return them in a struct |
| PPO-2 | H | PPO | 8 actions executed, 1 trained | Batch = 1, or store all 8 with split reward |
| DL-6 | H | DL | No M, unbounded replay ratio, `TRAIN_INTERVAL` unused | Gate training by new transitions or an explicit M, K |
| DL-7 | H | DL | Next-state equals current-state bootstrap | Use the actually selected next seed |
| DL-1/3 | H | DL | Trace is bitmap-ordered and stale | Record real execution-ordered edges (or a hit-count–bucketed sequence) for the candidate seed |
| REW-1 | M | shared | Extra `ln` normalisation | Make it a flag; report both |
| PPO-1 | M | PPO | Policy sampling vs paper's UCB | Optional UCB flag for ablation |
| DL-2 | M | DL | No hit counts or fault flags | Add them as extra token features |
| DL-4/5 | M | DL | No action dimension; accept/skip rather than ranking | Document, or rank by Q when queue order can be controlled |
| DL-10 | M | DL | D not restricted to interesting inputs | Optional filter |
| PPO-7 | M | PPO | Early stopping absent | Optional |
| PPO-3/5/6, DL-8/9/11/12 | L–M | both | See tables above | |
| DOC-1 | L | docs | History layout is usage-only | Update `architecture.md` |

**Already aligned with the paper:** 192-d state split 128/64, reward form, PPO clipped surrogate, GRU + DQN pairing, α = 0.001, γ = 0.95, periodic background learning that never blocks AFL++, Unix-socket integration, and QEMU user-mode targets.

---

## 9. Recommended fix order and open questions

**Suggested order** (each step is independently testable):

1. Fix the C-side aggregator ordering and reward semantics (REW-2/3/4). The other fixes depend on a correct reward signal.
2. Fix PPO credit assignment (PPO-2).
3. Replace the DL continuous loop with an explicit M/K schedule, and fix the next-trace bootstrap (DL-6/7).
4. Fix trace content and ordering (DL-1/2/3).
5. Add the ablation flags (REW-1, PPO-1) and PPO early stopping.
6. Update `architecture.md` for both modules to match reality (DOC-1).

**Open questions for you:**

1. **"Epoch" definition.** Is interpretation A (one PPO update cycle) acceptable?
2. **M.** Do you want M = 4N and K = 40 as the default, or a different ratio?
3. **Trace source.** Is a strict execution-ordered edge trace feasible in your QEMU/AFL++ build, or should the sorted-set encoder be kept and documented as a deviation?
4. **Reward baseline.** Do you want the paper-literal Δcoverage (global, un-normalised) for the main results, with the `ln` version as an ablation?
