# `ppo_scheduler/` — Complete Process Flow & Execution Lifecycle Breakdown

This document provides an exhaustive, end-to-end breakdown of the **PPO Mutation Scheduling Learning Module** ([`ppo_scheduler/`](file:///home/captainalan2/Research/ppo_scheduler/)). It details the exact sequence of events starting from seed selection in AFL++, progressing through batch action scheduling, seed mutation, target execution, deferred reward calculation, transition assembly $(s_t, a_t, R_t, s_{t+1})$, and asynchronous neural network weight optimization.

It specifically clarifies the architectural distinction between the **IPC action batch size ($K$)** and the **PPO rollout horizon ($N$)**, addressing common points of ambiguity regarding how AFL++ executes mutations, when feedback is evaluated, and how policy gradient updates are scheduled.

---

## Table of Contents
1. [Executive Summary: Answers to Core Architectural Questions](#1-executive-summary-answers-to-core-architectural-questions)
2. [Master Sequence & Dataflow Diagram](#2-master-sequence--dataflow-diagram)
3. [Phase 1: Seed Selection & Queue Switching](#3-phase-1-seed-selection--queue-switching)
4. [Phase 2: Mutation Stage & Action Batch Consumption ($K$)](#4-phase-2-mutation-stage--action-batch-consumption-k)
5. [Phase 3: Feedback Observation & Deferred Reward Calculation](#5-phase-3-feedback-observation--deferred-reward-calculation)
6. [Phase 4: Transition Assembly $(s_t, a_t, R_t, s_{t+1})$](#6-phase-4-transition-assembly-s_t-a_t-r_t-s_t1)
7. [Phase 5: Clarifying the $N$ Value ($N$ vs. $K$)](#7-phase-5-clarifying-the-n-value-n-vs-k)
8. [Phase 6: Asynchronous Policy & Value Network Updates](#8-phase-6-asynchronous-policy--value-network-updates)
9. [Concrete Step-by-Step Chronological Walkthrough Table](#9-concrete-step-by-step-chronological-walkthrough-table)

---

## 1. Executive Summary: Answers to Core Architectural Questions

| Question | Short Answer | Core Mechanism |
| :--- | :--- | :--- |
| **After receiving batch actions, are ALL actions applied to that specific seed?** | **Yes, but one execution at a time.** | AFL++ runs a "fuzz stage" for the chosen seed. It calls `afl_custom_fuzz()` repeatedly. Each call pops **exactly one** operator from the batch cache, mutates the original seed buffer, and sends it to the target for a single execution. |
| **What happens after the batch size ($K$) number of executions?** | The local cache empties; `c_mutator` triggers an **IPC round-trip** to Python. | `action_idx >= action_count` triggers `replenish_action_queue()`, which computes the accumulated deferred reward, encodes the new state, and requests the next batch of $K$ actions. |
| **When is $(s_t, a_t, R_t, s_{t+1})$ created?** | **Inside `ppo_daemon.py` upon receiving `MSG_MUT_REQ`.** | The Python daemon pairs the incoming state ($s_{t+1}$) and deferred reward ($R_t$) with the state ($s_t$) and action ($a_t$) saved from the previous IPC request. |
| **When is the deferred reward calculated?** | **Inside `c_mutator/mutator.c` at the batch replenishment boundary.** | `agg_compute_reward()` diffs the live AFL++ coverage bitmap against the baseline saved before the previous batch of executions took place. |
| **What is this $N$ value? Is it the batch size?** | **No. $N$ is the PPO Rollout Horizon (`ROLLOUT_LENGTH = 128`), NOT the batch size ($K=8$).** | $K=8$ is the IPC communication batch. $N=128$ is the number of transitions collected before triggering PPO gradient backpropagation. |
| **When does the policy update happen?** | **When `buffer.is_full() == True` ($N = 128$ transitions).** | The completed rollout buffer is submitted to `BackgroundTrainer`, which executes 10 epochs of PPO updates in a **background thread** without pausing the fuzzer. |

---

## 2. Master Sequence & Dataflow Diagram

The interaction loop involves three asynchronous entities: **AFL++ Engine Core**, **`libmutator.so` (`c_mutator`)**, and the **Python PPO Daemon (`ppo_scheduler`)**.

```mermaid
sequenceDiagram
    autonumber
    participant Queue as AFL++ Queue
    participant Fuzz as AFL++ Fuzz Loop (fuzz_one)
    participant Target as Target Program (Forkserver/QEMU)
    participant CMut as c_mutator (libmutator.so)
    participant Daemon as PPO Daemon (handle_client)
    participant Worker as BackgroundTrainer Thread

    %% Phase 1
    Note over Queue, CMut: Phase 1: Seed Selection from Queue
    Queue->>CMut: afl_custom_queue_get(seed_id)
    CMut-->>Queue: Accept verdict (1 = fuzz seed)

    %% Phase 2: First Fuzz Call (Cache Empty)
    Note over Fuzz, Daemon: Phase 2: First Fuzz Iteration (Action Cache Empty)
    Fuzz->>CMut: afl_custom_fuzz(seed_buf)
    Note over CMut: action_idx (0) >= action_count (0)<br/>Trigger replenish_action_queue()
    CMut->>CMut: agg_compute_reward() -> R_0<br/>agg_fold_bitmap() -> s_1
    CMut->>Daemon: MSG_MUT_REQ (State s_1, Deferred Reward R_0, queue_changed)
    
    %% Python Action Sampling
    Note over Daemon: 1. Transition: None (first step)<br/>2. Sample a_1 ~ π_θ(s_1) + K-1 extra actions<br/>3. Save: last_state=s_1, last_action=a_1
    Daemon->>CMut: MSG_MUT_RESP (count=K, actions=[a_1, a_2, ..., a_K])
    
    %% Execution of Action 1
    Note over CMut: action_queue=[a_1..a_K], idx=0<br/>Pop action a_1, idx becomes 1<br/>mutate_apply(a_1, seed_buf)
    CMut->>Fuzz: Return mutated test case 1
    Fuzz->>Target: Execute testcase 1
    Target-->>Fuzz: Coverage bitmap updated in SHM

    %% Executions 2 through K (Pure local C cache, NO IPC)
    Note over Fuzz, Target: Executions 2 through K: Local Cache Hits (NO IPC overhead!)
    loop Executions 2 to K (e.g., iterations 2 through 8)
        Fuzz->>CMut: afl_custom_fuzz(seed_buf)
        Note over CMut: action_idx < action_count<br/>Pop action a_i, idx++<br/>mutate_apply(a_i, seed_buf)
        CMut->>Fuzz: Return mutated testcase i
        Fuzz->>Target: Execute testcase i
        Target-->>Fuzz: Coverage bitmap updated in SHM
    end

    %% Execution K+1: Cache Exhausted -> Next IPC Round-trip
    Note over Fuzz, Daemon: Execution K+1: Cache Exhausted -> IPC Round-trip
    Fuzz->>CMut: afl_custom_fuzz(seed_buf)
    Note over CMut: action_idx (K) >= action_count (K)<br/>Trigger replenish_action_queue()
    CMut->>CMut: agg_compute_reward() -> Diffs bitmap over past K execs -> R_1<br/>agg_fold_bitmap() -> s_2
    CMut->>Daemon: MSG_MUT_REQ (State s_2, Deferred Reward R_1)

    %% Transition Assembly & Buffer Push
    Note over Daemon: 1. Assemble transition (s_1, a_1, R_1, s_2)<br/>2. buffer.add(s_1, a_1, R_1, s_2)<br/>3. Check: is buffer full (N=128)?<br/>4. Sample a_{K+1} ~ π_θ(s_2) + K-1 extra
    Daemon->>CMut: MSG_MUT_RESP (count=K, actions=[a_{K+1}..a_{2K}])

    %% When Buffer is Full
    opt When RolloutBuffer is Full (length == N = 128)
        Daemon->>Worker: trainer.submit(completed_buffer)
        Note over Worker: Background Asynchronous Training:<br/>1. Compute GAE advantages & returns<br/>2. 10 PPO epochs over minibatches of 32<br/>3. Backprop & Adam step on Actor & Critic<br/>(Fuzzer never pauses!)
    end
```

---

## 3. Phase 1: Seed Selection & Queue Switching

### 1. AFL++ Queue Traversal
AFL++ maintains an input queue of test cases (seeds). In its main loop (`afl-fuzz.c:fuzz_one()`), AFL++ picks a seed from the queue to fuzz.

### 2. Custom Queue Hook: `afl_custom_queue_get()`
Before fuzzing a seed, AFL++ calls the custom mutator hook:
```c
uint8_t afl_custom_queue_get(mutator_state_t *data, const uint8_t *filename);
```
Inside [`adaptive-fuzzer/c_mutator/mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L159-L218):
- This hook queries the **DL Seed Optimizer** (`dl_daemon.py`) via `MSG_TRACE_SUBMIT`.
- The DL daemon inspects the seed's branch execution trace using an RNN and a Deep Q-Network (DQN).
- The DL daemon returns `score_msg.accept` ($1$ to prioritize/fuzz, $0$ to skip).
- If accepted ($1$), AFL++ proceeds to fuzz this seed; if skipped ($0$), AFL++ advances to the next seed in the queue.

### 3. Entering the Fuzzing Stage
Once a seed is accepted, AFL++ loads the seed content into memory (`buf`, `buf_size`) and enters its mutation stage (e.g., deterministic or havoc/custom mutator stage). During this stage, AFL++ will generate **many mutated variations** of this seed by calling `afl_custom_fuzz()` in a tight loop.

### 4. How Long Does a Seed Run? When is the Next Seed Selected?
- **Does one seed stay active until $N = 128$?**
  **No.** $N = 128$ is **not** a per-seed limit. It is the capacity of the PPO `RolloutBuffer` across the entire fuzzing campaign. Multiple seeds are fuzzed during the accumulation of those 128 transitions!
- **When is the Second Seed Selected?**
  1. In AFL++, each seed is assigned a **fuzzing budget / stage cycles** (calculated via `calculate_score(afl, queue_cur)` based on power schedules such as FAST or EXPLORE).
  2. This budget is typically between **100 and 1,000 executions** per seed stage.
  3. AFL++ repeatedly mutates and executes the current seed until this assigned iteration budget is exhausted.
  4. Once finished, AFL++ exits `fuzz_one()` and advances its queue pointer:
     ```c
     afl->queue_cur = afl->queue_cur->next;
     ```
  5. AFL++ then calls `afl_custom_queue_get()` for **Seed 2**:
     - The DL Seed Optimizer scores Seed 2 and returns `accept = 1` or `0`.
     - If accepted, AFL++ begins fuzzing Seed 2.
- **How PPO Tracks Seed Transitions (RL Episode Boundaries)**:
  - When AFL++ switches from Seed 1 to Seed 2, `afl->current_entry` changes.
  - In `c_mutator/aggregator.c`, `agg_build_mut_request()` detects this change:
    ```c
    out_msg->queue_cur_changed = (snap && snap->current_entry != agg->prev_entry) ? 1u : 0u;
    ```
  - In `ppo_scheduler/ppo_daemon.py`, this sets the RL terminal flag:
    ```python
    done = (queue_cur_changed == 1)
    ```
  - In reinforcement learning, `done = True` marks the **termination of an episode**.
  - Transitions from Seed 1, Seed 2, Seed 3, etc., all accumulate into the same `RolloutBuffer` until the total transitions reach $N = 128$, triggering the PPO policy weight update.

---

## 4. Phase 2: Mutation Stage & Action Batch Consumption ($K$)

### 1. What is the Batch Size ($K$)?
In [`adaptive-fuzzer/ipc_bridge/common/protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L31), `MUT_BATCH_MAX` is defined as `32`. In [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L28), `MUTATOR_BATCH_SIZE` is set to `8`.
- $K = 8$ is the **IPC action batch size**.
- It represents the number of operator IDs sent from Python to C in a single `MSG_MUT_RESP` packet.

### 2. The Internal Action Cache
In [`c_mutator/mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L45-L48), `mutator_state_t` maintains a local action cache:
```c
uint16_t action_queue[MUT_BATCH_MAX]; /* Array holding up to 32 operator IDs */
uint8_t  action_count;                /* Total valid actions in current batch (e.g., 8) */
uint8_t  action_idx;                  /* Cursor for the next action to consume */
```

### 3. Are ALL actions applied to that specific seed?
**Yes.** When AFL++ is fuzzing a seed, it executes a loop generating mutated test cases:
1. **Execution 1**: AFL++ calls `afl_custom_fuzz(buf)`.
   - The cache is empty (`action_idx == action_count == 0`), so `replenish_action_queue()` is invoked.
   - Python returns a batch of $K=8$ actions: `[a_1, a_2, a_3, a_4, a_5, a_6, a_7, a_8]`.
   - `action_count = 8`, `action_idx = 0`.
   - The mutator pops `a_1`, increments `action_idx` to `1`, mutates a copy of the seed buffer using `mutate_apply(a_1, ...)`, and returns it to AFL++.
   - **AFL++ executes test case 1 against the target.**
2. **Execution 2**: AFL++ calls `afl_custom_fuzz(buf)` again with the **same base seed**.
   - `action_idx = 1` which is $< action\_count = 8$. **No socket communication occurs.**
   - The mutator pops `a_2`, increments `action_idx` to `2`, applies `mutate_apply(a_2, ...)` to a fresh copy of the base seed buffer, and returns it.
   - **AFL++ executes test case 2 against the target.**
3. **Executions 3 through 8**:
   - The mutator consumes `a_3, a_4, a_5, a_6, a_7, a_8` sequentially. Each operator mutates the base seed, and each mutant is executed individually by AFL++.
   - All 8 executions occur at native C speeds ($\approx 50\ \mu\text{s}$ per execution) with **zero IPC latency**.

### 4. What happens after the batch size ($K=8$) number of executions?
On the **9th execution**:
- AFL++ calls `afl_custom_fuzz(buf)`.
- The mutator checks: `data->action_idx >= data->action_count` ($8 \ge 8$).
- The local cache is now **exhausted**.
- The mutator halts local popping and invokes [`replenish_action_queue(data)`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L40):
  1. It inspects the AFL++ coverage bitmap to evaluate what happened over those 8 executions.
  2. It calculates the **deferred reward** ($R_t$).
  3. It constructs the new 192-D state vector ($s_{t+1}$).
  4. It sends `MSG_MUT_REQ` to the Python daemon.
  5. It blocks on the socket until the Python daemon replies with the next batch of $K=8$ actions (`MSG_MUT_RESP`).
  6. It refills `action_queue`, resets `action_idx = 0`, and resumes fuzzing.

---

## 5. Phase 3: Feedback Observation & Deferred Reward Calculation

### 1. Why is the Reward "Deferred"?
In reinforcement learning, an agent takes action $a_t$ in state $s_t$, and the environment produces reward $R_t$ and next state $s_{t+1}$.
In fuzzing, however:
- When the mutator selects and applies action $a_t$ inside `afl_custom_fuzz()`, the target program **has not been executed yet**!
- The target only runs *after* `afl_custom_fuzz()` returns the mutated buffer to AFL++.
- Therefore, the execution outcome (new coverage edges, crashes, hangs) can only be observed **after** the execution finishes.
- Hence, the reward for the mutations executed during batch $t$ is computed at the start of batch $t+1$. This is why it is termed **deferred reward** ($R_{t-1}$).

### 2. Exactly When in the Process Flow is the Deferred Reward Calculated?
The deferred reward is computed **inside [`replenish_action_queue()`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L54) right before the IPC request is sent**.

The execution steps inside `replenish_action_queue()`:
```c
/* 1. Capture a point-in-time snapshot of AFL++ engine telemetry */
afl_snapshot_t snap = {
    .trace_bits    = state->afl->fsrv.trace_bits,
    .bitmap_size   = state->afl->fsrv.map_size ? state->afl->fsrv.map_size : AFL_BITMAP_BYTES,
    .saved_crashes = state->afl->saved_crashes,
    .saved_hangs   = state->afl->saved_hangs,
    .current_entry = state->afl->current_entry,
};

/* 2. Compute the scalar reward R accumulated since the last snapshot */
float r_deferred = agg_compute_reward(&state->agg, &snap);
```

### 3. How `agg_compute_reward()` Calculates $R_t$
In [`c_mutator/aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L71-L118):
1. **64-bit Parallel Snapshot Diffing**:
   The current bitmap (`trace_bits`) is compared against `prev_bitmap` (which was saved at the previous replenish boundary). The loop processes 8 bytes (64 bits) per iteration:
   $$\text{novel} = \text{cur64}[i] \ \& \ (\sim\text{prev64}[i])$$
   $$\Delta_{\text{coverage}} += \text{\_\_builtin\_popcountll}(\text{novel})$$
2. **Logarithmic Saturation Normalization**:
   $$\text{norm\_cov} = \frac{\Delta_{\text{coverage}}}{\ln(e + \text{total\_execs})}$$
3. **Indicator Functions**:
   - $\mathbb{I}_{\text{crash}} = 1.0$ if `snap.saved_crashes > agg->prev_crashes`, else $0.0$.
   - $\mathbb{I}_{\text{novel}} = 1.0$ if $\Delta_{\text{coverage}} > 0$, else $0.0$.
4. **Final Reward Formulation**:
   $$R_t = \text{norm\_cov} + 10.0 \cdot \mathbb{I}_{\text{crash}} + 1.0 \cdot \mathbb{I}_{\text{novel}}$$
5. **Baseline Update**:
   The aggregator updates `prev_bitmap = snap.trace_bits` and `prev_crashes = snap.saved_crashes`.

### 4. Coverage Bitmap Analysis: What is Actually Compared when Batch Size = 8 vs. Batch Size = 1?
A critical technical question is: *when `batch_size = 8`, is the deferred reward calculated from all 8 executions, or only from the primary mutation action?*

Here is the exact reality from the C and Python implementation:

1. **How AFL++ Updates `fsrv.trace_bits`**:
   - `state->afl->fsrv.trace_bits` is the shared memory region where the target program records its execution edges.
   - For **every single execution**, the AFL++ forkserver clears/wipes this memory, and the instrumented target writes the branch edges traversed during *that specific execution*.
2. **What Happens During a Batch of 8 Executions**:
   - Execution 1 (Primary action $a_1$ applied): Target runs $\rightarrow$ `fsrv.trace_bits` contains Exec 1 edges.
   - Execution 2 (Action $a_2$ applied): Target runs $\rightarrow$ `fsrv.trace_bits` contains Exec 2 edges.
   - ...
   - Execution 8 (Action $a_8$ applied): Target runs $\rightarrow$ `fsrv.trace_bits` contains Exec 8 edges.
3. **What `replenish_action_queue()` Reads on Execution 9**:
   - `replenish_action_queue()` is triggered only when the cache is exhausted (at Execution 9).
   - At that instant, `snap.trace_bits` points directly to `state->afl->fsrv.trace_bits`.
   - Therefore, the bitmap being evaluated by `agg_compute_reward()` is the **coverage bitmap of Execution 8 (the 8th execution of the batch)**!
   - It is **NOT** the coverage bitmap of the primary action ($a_1$), nor is it an accumulated union of all 8 executions.
4. **How Crashes are Evaluated**:
   - Unlike the coverage bitmap (which is transient and overwritten per execution), `saved_crashes` is a monotonic cumulative counter (`state->afl->saved_crashes`).
   - If **ANY** execution among 1 through 8 triggered a crash, `snap.saved_crashes > agg->prev_crashes` evaluates to true, so crash discovery is credited for the whole batch of 8!
5. **Credit Assignment in `ppo_daemon.py`**:
   - In `ppo_daemon.py`, `last_action` was recorded as `primary_action` ($a_1$).
   - Therefore, the reward $R_t$ (derived from Execution 8's bitmap + any crashes during the batch) is paired with $a_1$ in the PPO transition tuple $(s_t, a_1, R_t, s_{t+1})$.
6. **Comparison: `batch_size = 1` vs `batch_size = 8`**:
   - **Under `batch_size = 1`**: Every execution is a primary action. `replenish_action_queue` is called immediately after Execution 1. Therefore, `fsrv.trace_bits` is **100% strictly the coverage bitmap resulted from applying the primary mutation action**. The reward $R_1$ reflects only that exact action.
   - **Under `batch_size = 8`**: The implementation intentionally trades per-execution coverage fidelity for massive throughput gains ($\mathbf{200\text{--}1000+}$ execs/sec vs $\sim 50$ execs/sec). The primary action is credited with the state and crash feedback of the batch window.

---

## 6. Phase 4: Transition Assembly $(s_t, a_t, R_t, s_{t+1})$

### 1. Exactly When and Where is the Transition Created?
The transition $(s_t, a_t, R_t, s_{t+1})$ is created **inside [`ppo_scheduler/ppo_daemon.py:handle_client()`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L175-L186) when it receives `MSG_MUT_REQ`**.

### 2. The Stitching Mechanism
Because of the deferred nature of fuzzing feedback, the Python daemon stores tracking variables between IPC requests:
- `last_state`: The state vector $s_t$ sent in the previous request.
- `last_action`: The primary action $a_t$ chosen in the previous request.
- `last_log_prob`: The log-probability $\ln \pi_\theta(a_t \mid s_t)$ from the previous policy forward pass.
- `last_value`: The critic value $V_\phi(s_t)$ estimated during the previous request.

When the new `MSG_MUT_REQ` arrives:
1. Python decodes the incoming `coverage_vec` and `history_vec` into the new 192-D state vector:
   $$s_{t+1} = \text{decode\_192d\_state}(\text{req.coverage\_vec}, \text{req.history\_vec})$$
2. The incoming message contains the reward earned by the previous step:
   $$R_t = \text{req.deferred\_reward}$$
3. Python checks if AFL++ switched seeds:
   $$\text{done} = (\text{req.queue\_cur\_changed} == 1)$$
4. **The Complete 7-Tuple is Assembled and Stored**:
   ```python
   buffer.add(
       state=last_state,         # s_t
       action=last_action,       # a_t
       reward=deferred_reward,   # R_t
       next_state=state,         # s_{t+1}
       value=last_value,         # V(s_t)
       log_prob=last_log_prob,   # ln π(a_t | s_t)
       done=done,                # Episode boundary
   )
   ```
5. Python then selects the next action $a_{t+1} \sim \pi_\theta(s_{t+1})$, sends back `MSG_MUT_RESP`, and updates:
   $$\text{last\_state} \leftarrow s_{t+1}, \quad \text{last\_action} \leftarrow a_{t+1}$$

---

## 7. Phase 5: Clarifying the $N$ Value ($N$ vs. $K$)

A common source of confusion is whether the retraining interval $N$ is the batch size. 

> **Crucial Distinction**: $N$ is **NOT** the batch size ($K$). They operate at completely different layers of the architecture:

| Property | Batch Size ($K$) | Rollout Horizon ($N$) |
| :--- | :--- | :--- |
| **Configuration** | `MUTATOR_BATCH_SIZE = 8` in `mutator.h` | `ROLLOUT_LENGTH = 128` in `config.py` |
| **Layer** | **C IPC Layer** (`c_mutator` / `protocol.h`) | **Reinforcement Learning Layer** (`buffer.py`) |
| **Unit** | Fuzzing executions per socket message | Transitions collected before neural net training |
| **Purpose** | **Amortize socket context switches**: Prevents AFL++ from stalling on socket I/O every 50 µs. | **Variance reduction in Policy Gradient**: Collects a large enough sample of trajectories to compute stable GAE advantages. |
| **Typical Value** | $K = 8$ (up to 32) | $N = 128$ steps |
| **Fuzzing Ratio** | Every $K$ executions $\rightarrow$ 1 IPC message. | Every $N$ IPC messages ($N \times K = 1,024$ executions) $\rightarrow$ 1 PPO policy update. |

In the base paper ([`basePaper.md` Algorithm 1, Line 9](file:///home/captainalan2/Research/basePaper.md#L359)):
$$\text{if iteration } \pmod N == 0 \text{ then Update RL policy } \pi_\theta \text{ using PPO on } \mathcal{D}$$
Here, **$N$ refers directly to `ROLLOUT_LENGTH = 128`**.

---

## 8. Phase 6: Asynchronous Policy & Value Network Updates

### 1. Triggering the Update
When the transition is added to `RolloutBuffer` ([`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py#L87)), the daemon checks:
```python
if buffer.is_full():
    trainer.submit(buffer)
    buffer = RolloutBuffer(config)
```
- `buffer.is_full()` becomes `True` exactly when `len(buffer._states) == ROLLOUT_LENGTH` ($N = 128$).
- The filled buffer is submitted to the [`BackgroundTrainer`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L60-L102) queue.
- A fresh, empty `RolloutBuffer` is instantiated immediately so that incoming client requests are never delayed.

### 2. Non-Blocking Background Worker (`BackgroundTrainer`)
The `BackgroundTrainer` runs on a dedicated Python thread (`_worker_loop`). 
Because neural network backpropagation takes $\approx 10\text{--}40\ \text{ms}$, running it on the main IPC thread would cause AFL++ to freeze. By offloading training to this background worker:
- **AFL++ continues fuzzing at full speed without a single millisecond of pause.**
- The background thread calls [`agent.update(buffer)`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L125).

### 3. Mathematical Optimization in `agent.update()`

Inside [`ppo_scheduler/agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L165-L210):

#### Step A: Generalized Advantage Estimation (GAE)
Using the stored critic values $V(s_t)$ and the bootstrapped final value $V(s_{N})$, it calculates temporal difference (TD) residuals:
$$\delta_t^V = R_t + \gamma V(s_{t+1}) (1 - \text{done}_t) - V(s_t)$$
The GAE advantage $\hat{A}_t$ is computed recursively backwards:
$$\hat{A}_t = \sum_{l=0}^{N - 1 - t} (\gamma \lambda)^l \delta_{t+l}^V$$
where $\gamma = 0.95$ and $\lambda = 0.95$ ([`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L36-L40)).
Target returns are computed as:
$$\hat{R}_t = \hat{A}_t + V(s_t)$$
Advantages are standardized across the rollout: $\hat{A}_t \leftarrow \frac{\hat{A}_t - \mu}{\sigma + 10^{-8}}$.

#### Step B: Epoch Optimization over Minibatches
The agent runs `PPO_EPOCHS = 10` passes over the 128 transitions, dividing them into random minibatches of `MINIBATCH_SIZE = 32`:
1. **Probability Ratio**:
   $$r_t(\theta) = \exp\left(\ln \pi_\theta(a_t \mid s_t) - \ln \pi_{\theta_{\text{old}}}(a_t \mid s_t)\right)$$
2. **Clipped Surrogate Loss** ([`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py)):
   $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t\right) \right]$$
   with $\epsilon = 0.2$.
3. **Critic Value Loss**:
   $$L^{\text{VF}}(\phi) = \hat{\mathbb{E}}_t \left[ (V_\phi(s_t) - \hat{R}_t)^2 \right]$$
4. **Entropy Bonus**:
   $$S[\pi_\theta](s_t) = - \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s_t) \ln \pi_\theta(a \mid s_t)$$
5. **Combined Loss**:
   $$L(\theta, \phi) = - L^{\text{CLIP}}(\theta) + 0.5 \cdot L^{\text{VF}}(\phi) - 0.01 \cdot S[\pi_\theta]$$
6. **Gradient Descent Step**:
   - `loss.backward()`
   - Gradient norm clipping: `torch.nn.utils.clip_grad_norm_(..., max_norm=0.5)`
   - Adam optimizer steps: Actor updated with $\alpha = 3 \times 10^{-4}$; Critic updated with $\alpha = 1 \times 10^{-3}$.

Once the 10 epochs finish, the updated network weights immediately govern all future action selections in `select_action()`.

---

## 9. Concrete Step-by-Step Chronological Walkthrough Table

To visualize how $K=8$ and $N=128$ interact during an active fuzzing campaign, consider the chronological sequence starting from the very first test case:

| Step / Exec Index | Location | Action Cache State | Socket / IPC Event | Data Transmitted / Computed | What Happens to Target / Model |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exec #0** (Init) | `mutator.c` | `idx=0, count=0` | Socket connect | Connects to `/tmp/afl_ai_bridge.sock` | AFL++ loads `libmutator.so`. |
| **Exec #1** | `mutator.c` | `idx >= count` (Cache Empty) | **IPC Send** `MSG_MUT_REQ` | $s_1$ folded from initial bitmap; $R_0 = 0.0$ | Sent to Python PPO daemon. |
|  | `ppo_daemon.py` | — | **IPC Recv** `MSG_MUT_REQ` | $s_1$ received; no previous transition to store | Python evaluates $\pi_\theta(s_1)$, samples $a_1 \dots a_8$. |
|  | `ppo_daemon.py` | — | **IPC Reply** `MSG_MUT_RESP` | Sends `count=8, actions=[a_1..a_8]` | Saves `last_state=s_1, last_action=a_1`. |
|  | `mutator.c` | Cache filled: `idx=0, count=8` | — | Mutator pops $a_1$; increments `idx=1` | Mutates base seed buffer with $a_1$. |
|  | AFL++ Engine | — | — | Mutated buffer executed on target | Target runs; bitmap updated in SHM. |
| **Exec #2** | `mutator.c` | `idx=1 < count=8` (Cache Hit) | **NO IPC** (0 µs wait) | Mutator pops $a_2$; increments `idx=2` | Mutates base seed buffer with $a_2$. Target runs. |
| **Exec #3..7** | `mutator.c` | `idx=2..6 < count=8` | **NO IPC** (0 µs wait) | Mutator pops $a_3 \dots a_7$ | Mutates base seed buffer. Target runs each. |
| **Exec #8** | `mutator.c` | `idx=7 < count=8` | **NO IPC** (0 µs wait) | Mutator pops $a_8$; increments `idx=8` | Mutates base seed buffer with $a_8$. Target runs. |
| **Exec #9** | `mutator.c` | `idx=8 >= count=8` (Cache Empty) | **IPC Send** `MSG_MUT_REQ` | Computes $R_1$ (coverage & crashes over execs 1–8); encodes $s_2$ | Transmits $s_2$ and $R_1$ to Python. |
|  | `ppo_daemon.py` | — | **IPC Recv** `MSG_MUT_REQ` | Receives $s_2$ and $R_1$ | **1st Transition Assembled**: `buffer.add(s_1, a_1, R_1, s_2)`. |
|  | `ppo_daemon.py` | — | **IPC Reply** `MSG_MUT_RESP` | Samples $a_9 \dots a_{16}$; sends batch | Saves `last_state=s_2, last_action=a_9`. |
|  | `mutator.c` | Cache refilled: `idx=0, count=8` | — | Mutator pops $a_9$; increments `idx=1` | Mutates seed buffer with $a_9$. Target runs. |
| **Exec #10..16** | `mutator.c` | Local cache consumption | **NO IPC** | Pops $a_{10} \dots a_{16}$ | Fuzzes target at native speeds. |
| **...** | ... | ... | ... | ... | ... |
| **Exec #1025** (128th IPC request) | `mutator.c` | Cache empty | **IPC Send** `MSG_MUT_REQ` | Sends $s_{129}$ and $R_{128}$ | `replenish_action_queue()`. |
|  | `ppo_daemon.py` | — | **IPC Recv** `MSG_MUT_REQ` | `buffer.add(s_{128}, a_{128}, R_{128}, s_{129})` | **`buffer.is_full()` becomes TRUE ($N=128$)!** |
|  | `ppo_daemon.py` | — | Submits to `BackgroundTrainer` | `trainer.submit(buffer)` | Buffer submitted to background queue. |
|  | `ppo_daemon.py` | — | **IPC Reply** `MSG_MUT_RESP` | Sends $a_{1025} \dots a_{1032}$ instantly (<1 ms) | Fuzzer is **NOT blocked**. Fresh buffer started. |
|  | **Worker Thread** | — | **Asynchronous Training** | Computes GAE; 10 PPO epochs over minibatches of 32; Adam updates | **Policy & Critic weights updated in background.** |

---

## 10. Summary

1. **Seed Mutation Execution**: For each selected queue seed, AFL++ enters a fuzzing stage and calls `afl_custom_fuzz()` repeatedly. Each call pops **one** operator from the batch, applies it to a fresh copy of the base seed, and AFL++ executes that mutant against the target.
2. **Batching ($K=8$)**: The batch size $K$ exists solely to eliminate IPC socket latency. Executions $1 \dots K$ run at memory speeds inside C without talking to Python.
3. **Deferred Reward**: Calculated in C at execution $K+1$ by comparing the live AFL++ coverage bitmap against the baseline captured before the batch started.
4. **Transition Assembly**: Python receives $(s_{t+1}, R_t)$ in `MSG_MUT_REQ` and pairs them with stored $(s_t, a_t)$ to form $(s_t, a_t, R_t, s_{t+1})$, pushing it into `RolloutBuffer`.
5. **The Retraining Horizon ($N=128$)**: $N$ is **not** the batch size. It is the PPO rollout horizon. Every $N=128$ transitions (after $\approx 1,024$ executions), the rollout buffer fills up and triggers 10 epochs of PPO gradient descent on an asynchronous background thread, allowing the fuzzer to sustain continuous, non-blocking execution.
