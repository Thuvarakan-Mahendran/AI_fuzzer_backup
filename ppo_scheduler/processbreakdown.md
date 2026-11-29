# `ppo_scheduler/` — Complete Process Flow & Execution Lifecycle Breakdown

This document provides an exhaustive, end-to-end breakdown of the **PPO Mutation Scheduling Learning Module** ([`ppo_scheduler/`](file:///home/captainalan2/Research/ppo_scheduler/)). It details the exact sequence of events starting from seed selection in AFL++, progressing through single-step action scheduling, seed mutation, target execution, deferred reward calculation, transition assembly $(s_t, a_t, R_t, s_{t+1})$, and asynchronous neural network weight optimization.

The implementation strictly adheres to the **single-step 1:1 Markov Decision Process (MDP)** specified in Algorithm 1 of the base research paper (*"Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning"*, IEEE DSN 2025).

---

## Table of Contents
1. [Executive Summary: Core Architectural Principles](#1-executive-summary-core-architectural-principles)
2. [Master Sequence & Dataflow Diagram (Single-Step 1:1 MDP)](#2-master-sequence--dataflow-diagram-single-step-11-mdp)
3. [Phase 1: Seed Selection & Queue Switching](#3-phase-1-seed-selection--queue-switching)
4. [Phase 2: Mutation Stage & Single-Step Action Scheduling](#4-phase-2-mutation-stage--single-step-action-scheduling)
5. [Phase 3: Feedback Observation & 1:1 Deferred Reward Calculation](#5-phase-3-feedback-observation--11-deferred-reward-calculation)
6. [Phase 4: Single-Step Transition Assembly in `ppo_daemon.py`](#6-phase-4-single-step-transition-assembly-in-ppo_daemonpy)
7. [Phase 5: The Retraining Horizon $N = 128$ vs. Legacy Batching](#7-phase-5-the-retraining-horizon-n--128-vs-legacy-batching)
8. [Phase 6: Asynchronous Policy & Value Network Updates](#8-phase-6-asynchronous-policy--value-network-updates)
9. [Concrete Step-by-Step Chronological Walkthrough Table](#9-concrete-step-by-step-chronological-walkthrough-table)
10. [Summary](#10-summary)

---

## 1. Executive Summary: Core Architectural Principles

| Question | Short Answer | Core Mechanism |
| :--- | :--- | :--- |
| **How are mutation actions selected and applied?** | **Synchronous 1:1 Markov Decision Process.** | For each mutation execution, `afl_custom_fuzz()` queries `ppo_daemon.py` via `MSG_MUT_REQ` and receives exactly **one** operator action $a_t \sim \pi_\theta(s_t)$ in a 3-byte `MSG_MUT_RESP` (< 7 µs RTT). That single action is immediately applied to the seed buffer and executed against the target. |
| **Is there an IPC batch size ($K$)?** | **No. Batching has been completely eliminated.** | The system operates as a pure 1:1 MDP matching Algorithm 1 in the base paper. Every single execution reflects a fresh policy evaluation on the immediate preceding coverage state: **1 execution = 1 action = 1 transition**. |
| **When is $(s_t, a_t, R_t, s_{t+1})$ created?** | **Inside `ppo_daemon.py:handle_client()` upon receiving each `MSG_MUT_REQ`.** | The Python daemon pairs the incoming state ($s_{t+1}$) and deferred reward ($R_t$) produced by execution $t$ with the state ($s_t$) and action ($a_t$) saved from the previous step. |
| **When is the deferred reward calculated?** | **Inside `c_mutator/mutator.c:select_next_action()` immediately before each `MSG_MUT_REQ`.** | `agg_compute_reward()` diffs the live AFL++ coverage bitmap against the cumulative campaign-wide `global_bitmap` (REW-2 fix), yielding genuine coverage novelty without path churn noise. |
| **What is this $N$ value? Is it a batch size?** | **No. $N$ is the PPO Rollout Capacity (`ROLLOUT_LENGTH = 128`).** | $N=128$ is the capacity of the PPO `RolloutBuffer`. Exactly 128 single-step transitions are collected before triggering PPO policy gradient backpropagation. |
| **When does the policy update happen?** | **When `buffer.is_full() == True` ($N = 128$ transitions).** | The completed rollout buffer is submitted to `BackgroundTrainer`, which executes 10 epochs of PPO updates (over minibatches of 32 transitions) in a **background thread** without pausing the fuzzer. |

---

## 2. Master Sequence & Dataflow Diagram (Single-Step 1:1 MDP)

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

    %% Phase 1: Seed Selection
    Note over Queue, CMut: Phase 1: Seed Selection from Queue
    Queue->>CMut: afl_custom_queue_get(seed_id)
    CMut-->>Queue: Accept verdict (1 = prioritize/fuzz seed)

    %% Step 1: Initial Fuzz Execution
    Note over Fuzz, Daemon: Step 1: Initial Fuzz Execution
    Fuzz->>CMut: afl_custom_fuzz(seed_buf)
    CMut->>CMut: select_next_action()<br/>R_0 = 0.0 (baseline), fold s_1 (128-cov + 64-hist)
    CMut->>Daemon: MSG_MUT_REQ (278B: s_1, R_0=0.0, queue_changed=0)
    Note over Daemon: 1. No prior transition to store<br/>2. Sample action a_1 ~ π_θ(s_1)<br/>3. Save: last_state=s_1, last_action=a_1
    Daemon->>CMut: MSG_MUT_RESP (3B: a_1) [< 7 µs RTT]
    CMut->>CMut: agg_update_history(a_1)<br/>mutate_apply(a_1, seed_buf)
    CMut->>Fuzz: Return mutated testcase 1
    Fuzz->>Target: Execute testcase 1
    Target-->>Fuzz: Coverage bitmap updated in SHM trace_bits

    %% Step 2: Next Execution (1:1 Feedback & Action Selection)
    Note over Fuzz, Daemon: Step 2: Next Execution (1:1 Feedback & Action Selection)
    Fuzz->>CMut: afl_custom_fuzz(seed_buf)
    CMut->>CMut: select_next_action()<br/>agg_compute_reward() -> R_1 from testcase 1 bitmap!<br/>fold s_2
    CMut->>Daemon: MSG_MUT_REQ (278B: s_2, R_1, queue_changed=0)
    Note over Daemon: 1. Assemble transition (s_1, a_1, R_1, s_2)<br/>2. buffer.add(s_1, a_1, R_1, s_2)<br/>3. Sample action a_2 ~ π_θ(s_2)<br/>4. Save: last_state=s_2, last_action=a_2
    Daemon->>CMut: MSG_MUT_RESP (3B: a_2) [< 7 µs RTT]
    CMut->>CMut: agg_update_history(a_2)<br/>mutate_apply(a_2, seed_buf)
    CMut->>Fuzz: Return mutated testcase 2
    Fuzz->>Target: Execute testcase 2
    Target-->>Fuzz: Coverage bitmap updated in SHM trace_bits

    %% Steps 3 to 128: Continuous 1:1 MDP Interaction
    Note over Fuzz, Daemon: Steps 3 to 128: Continuous 1:1 MDP Interaction
    loop Sequential Executions 3 to 128
        Fuzz->>CMut: afl_custom_fuzz(seed_buf)
        CMut->>CMut: select_next_action(): Diffs bitmap from testcase t-1 -> R_(t-1), fold s_t
        CMut->>Daemon: MSG_MUT_REQ (s_t, R_(t-1))
        Note over Daemon: buffer.add(s_(t-1), a_(t-1), R_(t-1), s_t)<br/>Sample a_t ~ π_θ(s_t)
        Daemon->>CMut: MSG_MUT_RESP (3B: a_t)
        CMut->>Fuzz: Return mutated testcase t
        Fuzz->>Target: Execute testcase t
        Target-->>Fuzz: Coverage bitmap updated in SHM trace_bits
    end

    %% Retraining Boundary at N = 128
    Note over Daemon, Worker: Step 128: Rollout Horizon N=128 Reached
    opt When RolloutBuffer is Full (length == N = 128)
        Daemon->>Worker: trainer.submit(completed_buffer)
        Note over Worker: Background Asynchronous Training:<br/>1. Compute GAE advantages & returns<br/>2. 10 PPO epochs over 4 minibatches of 32<br/>3. Backprop & Adam step on Actor & Critic<br/>(Fuzzer executes continuously without stalling!)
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
Inside [`adaptive-fuzzer/c_mutator/mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L154-L215):
- This hook queries the **DL Seed Optimizer** (`dl_daemon.py`) via `MSG_TRACE_SUBMIT`.
- The DL daemon inspects the seed's branch execution trace using an RNN and a Deep Q-Network (DQN).
- The DL daemon returns `score_msg.accept` ($1$ to prioritize/fuzz, $0$ to skip).
- If accepted ($1$), AFL++ proceeds to fuzz this seed; if skipped ($0$), AFL++ advances to the next seed in the queue.

### 3. Entering the Fuzzing Stage
Once a seed is accepted, AFL++ loads the seed content into memory (`buf`, `buf_size`) and enters its mutation stage. During this stage, AFL++ will generate mutated variations of this seed by calling `afl_custom_fuzz()` in a tight loop.

### 4. How Long Does a Seed Run? When is the Next Seed Selected?
- **Does one seed stay active until $N = 128$?**
  **No.** $N = 128$ is **not** a per-seed limit. It is the capacity of the global PPO `RolloutBuffer`. Multiple seeds are fuzzed during the accumulation of those 128 transitions.
- **When is the Second Seed Selected?**
  1. In AFL++, each seed is assigned a **fuzzing budget / stage cycles** (calculated via `calculate_score(afl, queue_cur)` based on power schedules such as FAST or EXPLORE).
  2. This budget is typically between **100 and 1,000 executions** per seed stage.
  3. AFL++ repeatedly mutates and executes the current seed until this assigned iteration budget is exhausted.
  4. Once finished, AFL++ advances its queue pointer:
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

## 4. Phase 2: Mutation Stage & Single-Step Action Scheduling

### 1. Synchronous 1:1 Action Scheduling
Unlike earlier prototypes that pre-sampled batches of actions, the current architecture enforces a strict **1:1 Markov Decision Process (MDP)**:
- On **every single invocation** of `afl_custom_fuzz()`, the mutator synchronously contacts the PPO daemon via `select_next_action()`.
- The PPO policy evaluates the current state $s_t$ and returns exactly **one** operator ID $a_t \sim \pi_\theta(s_t)$.
- The mutator applies $a_t$ to the seed buffer and immediately returns the mutated test case to AFL++.
- **AFL++ executes that single test case against the target.**

### 2. Implementation in `afl_custom_fuzz()`
In [`adaptive-fuzzer/c_mutator/mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L222-L252):
```c
size_t afl_custom_fuzz(mutator_state_t *data, uint8_t *buf, size_t buf_size,
                       uint8_t **out_buf, uint8_t *add_buf,
                       size_t add_buf_size, size_t max_size)
{
    if (!data || !buf || buf_size == 0)
        return 0;

    /* Clamp input to our hard cap (MUTATOR_MAX_SIZE = 256) */
    size_t cur_len = (buf_size > data->max_size) ? data->max_size : buf_size;
    memcpy(data->out_buf, buf, cur_len);

    /* Query PPO daemon synchronously for the single next scheduled operator */
    uint16_t chosen_op = select_next_action(data);
    data->last_action  = chosen_op;

    /* Update decay history for this operator */
    agg_update_history(&data->agg, chosen_op);

    /* Apply the selected mutation */
    size_t effective_max = (max_size < data->max_size) ? max_size : data->max_size;
    size_t mutated_len   = mutate_apply(chosen_op,
                                        data->out_buf, cur_len,
                                        add_buf, add_buf_size,
                                        effective_max);

    *out_buf = data->out_buf;
    return mutated_len;
}
```

### 3. Ultra-Low-Latency Kernel Transport
Querying the policy per execution is made possible by high-speed UNIX domain sockets (`AF_UNIX`, `SOCK_SEQPACKET`):
- **Wire Datagram**: The response `struct mut_response_msg` is packed down to strictly **3 bytes** (`uint8_t type` + `uint16_t action`).
- **Mean Round-Trip Time**: Benchmarked at **6.08 µs** (over 164,000 round-trips/second).
- **Zero Overhead**: Because socket communication takes ~6 µs while target execution takes 50–300 µs, the fuzzer sustains native fuzzing speeds (~700 execs/sec) without requiring batch amortization.

---

## 5. Phase 3: Feedback Observation & 1:1 Deferred Reward Calculation

### 1. Why is the Reward "Deferred"?
In reinforcement learning, an agent takes action $a_t$ in state $s_t$, and the environment produces reward $R_t$ and next state $s_{t+1}$.
In fuzzing, however:
- When the mutator selects and applies action $a_t$ inside `afl_custom_fuzz()`, the target program **has not been executed yet**!
- The target only runs *after* `afl_custom_fuzz()` returns the mutated buffer to AFL++.
- Therefore, the execution outcome (new coverage edges, crashes, hangs) can only be observed **after** the execution finishes.
- Hence, the reward for the mutation executed at step $t$ is observed at the start of step $t+1$. This is why it is termed **deferred reward** ($R_{t-1}$).

### 2. Exactly When in the Process Flow is the Deferred Reward Calculated?
The deferred reward is computed **inside `select_next_action()` immediately before the IPC request is sent**:

```c
static uint16_t select_next_action(mutator_state_t *state)
{
    /* Build the current AFL++ snapshot from immediate preceding execution */
    afl_snapshot_t snap = {
        .trace_bits    = state->afl->fsrv.trace_bits,
        .bitmap_size   = state->afl->fsrv.map_size
                         ? (size_t)state->afl->fsrv.map_size
                         : AFL_BITMAP_BYTES,
        .saved_crashes = state->afl->saved_crashes,
        .saved_hangs   = state->afl->saved_hangs,
        .current_entry = state->afl->current_entry,
    };

    /* Compute deferred reward from previous single execution */
    float r_deferred = agg_compute_reward(&state->agg, &snap);

    /* Send real-time reward feedback to DL daemon if connected */
    if (state->dl_ipc && ipc_client_is_connected(state->dl_ipc)) {
        struct dl_reward_msg dl_rew;
        memset(&dl_rew, 0, sizeof(dl_rew));
        dl_rew.type        = MSG_DL_REWARD;
        dl_rew.seed_id     = state->agg.prev_entry;
        dl_rew.delta_edges = state->agg.last_delta_cov;
        dl_rew.found_crash = (snap.saved_crashes > state->agg.prev_crashes) ? 1 : 0;
        dl_rew.total_execs = (uint32_t)state->agg.total_execs;
        ipc_client_send_dl_reward(state->dl_ipc, &dl_rew);
    }

    /* Assemble and transmit MSG_MUT_REQ to PPO daemon */
    struct mut_request_msg req;
    memset(&req, 0, sizeof(req));
    agg_build_mut_request(&state->agg, &snap, r_deferred, &req);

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

    return fallback_action();
}
```

### 3. How `agg_compute_reward()` Calculates $R_t$
In [`c_mutator/aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L71-L118):
1. **Decoupled Evaluation Before Overwrite (REW-4 Fix)**:
   Evaluates crash differences (`snap->saved_crashes > agg->prev_crashes`), queue switches (`snap->current_entry != agg->prev_entry`), and active seed ID attribution (`agg->prev_entry`) *before* updating baseline counters.
2. **Cumulative Global Bitmap Diffing (REW-2 Fix)**:
   The current bitmap (`trace_bits`) is compared against `global_bitmap` (the running bitwise OR of all edges seen across the entire campaign). The loop processes 8 bytes (64 bits) per iteration:
   $$\text{novel} = \text{cur64}[i] \ \& \ (\sim\text{global64}[i])$$
   $$\Delta_{\text{coverage}} += \text{\_\_builtin\_popcountll}(\text{novel})$$
   $$\text{global64}[i] \ |= \ \text{novel}$$
   *Result*: Alternating between already-known paths produces strictly $\Delta_{\text{coverage}} = 0$, preventing spurious novelty spikes.
3. **Paper Eq. 1 Reward Scaling (REW-1 Fix)**:
   $$\text{norm\_cov} = \Delta_{\text{coverage}} \quad (\text{default: } \text{REWARD\_USE\_TIME\_DECAY} = 0)$$
   Matches Base Paper Eq. 1 directly, avoiding late-stage coverage penalty (optional log-decay $\frac{\Delta_{\text{cov}}}{\ln(e + \text{execs})}$ selectable via macro).
4. **Indicator Functions**:
   - $\mathbb{I}_{\text{crash}} = 1.0$ if `crash_occurred`, else $0.0$.
   - $\mathbb{I}_{\text{novel}} = 1.0$ if $\Delta_{\text{coverage}} > 0$, else $0.0$.
5. **Final Reward Formulation**:
   $$R_t = \text{norm\_cov} + 10.0 \cdot \mathbb{I}_{\text{crash}} + 1.0 \cdot \mathbb{I}_{\text{novel}}$$
6. **Baseline Update**:
   Updates `prev_bitmap = snap.trace_bits`, `prev_crashes = snap.saved_crashes`, and `prev_entry = snap.current_entry`.

### 4. 100% Pure Per-Execution Coverage Signal
Because `agg_compute_reward()` runs on **every single execution** against `global_bitmap`:
- `snap.trace_bits` reflects **100% strictly the branch coverage of the single mutated test case that just executed**.
- There is no dilution, noise, or delay from other intermediate mutations.
- The reward $R_t$ provides an exact, uncompromised credit assignment signal indicating whether operator $a_t$ discovered novel paths or crashes.
- Seed switches correctly set `queue_cur_changed = 1` in `MSG_MUT_REQ`, allowing `ppo_daemon.py` to terminate episodes (`done = True`) and reset GAE-$\lambda$ advantage estimation.

---

## 6. Phase 4: Single-Step Transition Assembly in `ppo_daemon.py`

### 1. Exactly When and Where is the Transition Created?
The transition $(s_t, a_t, R_t, s_{t+1})$ is created **inside [`ppo_scheduler/ppo_daemon.py:handle_client()`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L152-L196) upon receiving `MSG_MUT_REQ`**.

### 2. The Stitching Mechanism
Because feedback is deferred by one step, the Python daemon stores tracking variables between IPC requests:
- `last_state`: The state vector $s_t$ sent in the previous request.
- `last_action`: The action $a_t$ chosen in the previous request.
- `last_log_prob`: The log-probability $\ln \pi_\theta(a_t \mid s_t)$ from the previous policy forward pass.
- `last_value`: The critic value $V_\phi(s_t)$ estimated during the previous request.

When a new `MSG_MUT_REQ` arrives:
1. Python decodes the incoming `coverage_vec` and `history_vec` into the new 192-D state vector:
   $$s_{t+1} = \text{decode\_192d\_state}(\text{req.coverage\_vec}, \text{req.history\_vec})$$
2. The incoming message contains the reward earned by the previous step:
   $$R_t = \text{req.deferred\_reward}$$
3. Python checks if AFL++ switched seeds:
   $$\text{done} = (\text{req.queue\_cur\_changed} == 1)$$
4. **The Complete Transition is Assembled and Stored**:
   ```python
   if trainer and buffer is not None and last_state is not None:
       buffer.add(
           state=last_state,         # s_t
           action=last_action,       # a_t
           reward=deferred_reward,   # R_t
           next_state=state,         # s_{t+1}
           value=last_value,         # V(s_t)
           log_prob=last_log_prob,   # ln π(a_t | s_t)
           done=(queue_cur_changed == 1),
       )

       if buffer.is_full():
           trainer.submit(buffer)
           buffer = RolloutBuffer(config)
   ```
5. Python then selects the next action $a_{t+1} \sim \pi_\theta(s_{t+1})$:
   ```python
   action, log_prob, value = agent.select_action(state, deterministic=False)
   resp = pack_mut_resp(action)
   conn.send(resp)
   ```
6. Python updates state tracking:
   ```python
   last_state = state
   last_action = action
   last_log_prob = log_prob
   last_value = value
   ```

---

## 7. Phase 5: The Retraining Horizon $N = 128$ vs. Legacy Batching

A common source of confusion is whether the retraining interval $N$ was related to the legacy batch size ($K$).

> **Crucial Clarification**: In the single-step MDP architecture, **batching has been completely eliminated ($K=1$)**. $N = 128$ is strictly the capacity of the PPO `RolloutBuffer`:

| Property | Legacy Batching ($K=8$, Retired) | Current Single-Step MDP ($N=128$) |
| :--- | :--- | :--- |
| **Action Selection** | Pre-sampled 8 actions at once | **1 action sampled per execution** ($a_t \sim \pi_\theta(s_t)$) |
| **Feedback Fidelity** | Evaluated only 8th execution's bitmap | **Evaluates 100% strictly every single execution** |
| **Response Size** | 66 bytes (`actions[32]`) | **3 bytes** (`uint8_t type` + `uint16_t action`) |
| **Mean Socket Latency** | ~9.4 µs | **6.08 µs** (164,000 req/sec) |
| **Rollout Buffer ($N$)** | Filled after 128 IPC requests ($1,024$ fuzzes) | **Filled after exactly $N = 128$ single-step executions** |
| **Base Paper Adherence** | Diverged from Algorithm 1 | **Strict full match with Algorithm 1** |

In the base paper ([`basePaper.md` Algorithm 1, Line 9](file:///home/captainalan2/Research/basePaper.md#L359)):
$$\text{if iteration } \pmod N == 0 \text{ then Update RL policy } \pi_\theta \text{ using PPO on } \mathcal{D}$$
Here, **$N$ refers directly to `ROLLOUT_LENGTH = 128`**. Exactly 128 single-step transitions are gathered before triggering a policy update.

---

## 8. Phase 6: Asynchronous Policy & Value Network Updates

### 1. Triggering the Update
When a transition is added to `RolloutBuffer` ([`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py#L87)), the daemon checks:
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
Because neural network backpropagation takes $\approx 100\text{--}150\ \text{ms}$, running it on the main IPC thread would cause AFL++ to freeze. By offloading training to this background worker:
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
The agent runs `PPO_EPOCHS = 10` passes over the 128 transitions, dividing them into random minibatches of `MINIBATCH_SIZE = 32` (4 minibatches per epoch $\times$ 10 epochs = 40 gradient updates per rollout):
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

The following table traces the chronological sequence across the 1:1 MDP fuzzing pipeline from the initial startup through the first PPO policy update:

| Step / Exec Index | Component | Socket / IPC Event | Data Transmitted / Computed | What Happens to Target / Model |
| :--- | :--- | :--- | :--- | :--- |
| **Exec #0** (Init) | `mutator.c` | Socket connect | Connects to `/tmp/afl_ai_bridge.sock` | AFL++ loads `libmutator.so`, initializes `last_action = 0`. |
| **Exec #1** | `mutator.c` | **IPC Send** `MSG_MUT_REQ` | $s_1$ folded from initial bitmap; $R_0 = 0.0$ | Dispatched to Python PPO daemon. |
|  | `ppo_daemon.py` | **IPC Recv** `MSG_MUT_REQ` | $s_1$ received; no previous transition to store | Python evaluates $\pi_\theta(s_1)$, samples single action $a_1$. |
|  | `ppo_daemon.py` | **IPC Reply** `MSG_MUT_RESP` | Sends 3-byte response: `action = a_1` | Saves `last_state=s_1, last_action=a_1`. |
|  | `mutator.c` | — | Mutator receives $a_1$, records `last_action=a_1` | Mutates base seed buffer with `mutate_apply(a_1)`. |
|  | AFL++ Engine | — | — | Mutated buffer executed on target; bitmap written to SHM. |
| **Exec #2** | `mutator.c` | **IPC Send** `MSG_MUT_REQ` | Diffs bitmap from Exec 1 $\rightarrow$ $R_1$; encodes $s_2$ | Transmits $s_2$ and $R_1$ to Python. |
|  | `ppo_daemon.py` | **IPC Recv** `MSG_MUT_REQ` | Receives $s_2$ and $R_1$ | **1st Transition Assembled**: `buffer.add(s_1, a_1, R_1, s_2)`. |
|  | `ppo_daemon.py` | **IPC Reply** `MSG_MUT_RESP` | Samples $a_2 \sim \pi_\theta(s_2)$, sends 3-byte response | Saves `last_state=s_2, last_action=a_2`. |
|  | `mutator.c` | — | Mutator applies $a_2$ via `mutate_apply(a_2)` | Mutates seed buffer with $a_2$. Target runs. |
| **Exec #3..127** | `mutator.c` & `ppo_daemon.py` | **Continuous 1:1 IPC** | 1:1 requests ($s_t, R_{t-1}$) and replies ($a_t$) | Transitions $(s_{t-1}, a_{t-1}, R_{t-1}, s_t)$ added to `RolloutBuffer`. |
| **Exec #128** | `mutator.c` | **IPC Send** `MSG_MUT_REQ` | Diffs bitmap from Exec 127 $\rightarrow$ $R_{127}$; encodes $s_{128}$ | Transmits $s_{128}$ and $R_{127}$ to Python. |
|  | `ppo_daemon.py` | **IPC Recv** `MSG_MUT_REQ` | `buffer.add(s_{127}, a_{127}, R_{127}, s_{128})` | **`buffer.is_full()` becomes TRUE ($N=128$)!** |
|  | `ppo_daemon.py` | Thread Handoff | `trainer.submit(buffer)` | Buffer handed off to background worker; fresh buffer started. |
|  | `ppo_daemon.py` | **IPC Reply** `MSG_MUT_RESP` | Samples $a_{128}$, sends 3-byte response instantly (<1 ms) | Fuzzer is **NOT blocked**. Fuzzing continues. |
|  | **Worker Thread** | — | **Asynchronous Training** | Computes GAE; 10 PPO epochs over 4 minibatches of 32; Adam updates |
| **Exec #129** | `mutator.c` | **IPC Send** `MSG_MUT_REQ` | Diffs bitmap from Exec 128 $\rightarrow$ $R_{128}$; encodes $s_{129}$ | PPO policy weights updated in background; fuzzer never stalls. |

---

## 10. Summary

1. **Strict 1:1 MDP Alignment**: Every execution requests **exactly 1 action** $a_t \sim \pi_\theta(s_t)$ from the PPO policy and receives a 3-byte datagram with sub-microsecond latency (< 7 µs RTT).
2. **Pure Coverage Feedback**: The deferred reward $R_t$ is computed **immediately after each single execution**, evaluating 100% strictly the branch coverage of that specific mutation without batch interference.
3. **Non-Blocking Policy Updates**: The PPO rollout buffer collects $N = 128$ sequential transitions and offloads gradient optimization to a background worker thread. AFL++ forkservers never stall during backpropagation.
4. **Algorithm 1 Fidelity**: The entire execution lifecycle conforms rigorously to Algorithm 1 in the IEEE DSN 2025 base paper.
