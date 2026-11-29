# Comprehensive Analysis: DL Seed Traces, Actor-Critic Networks, and PPO Update Dynamics

This document provides a rigorous, code-level analysis addressing the three foundational architectural and machine learning questions regarding the **DL-Based Seed Optimizer** and the **RL-Based PPO Mutation Scheduler**.

---

## Executive Summary: Quick Reference

| Question | Core Finding / Direct Answer | Code Reference |
| :--- | :--- | :--- |
| **Q1: Where do execution traces come from if DL scores seeds before fuzzing?** | **A seed in AFL++ is never unexecuted.** Initial seeds are executed during AFL++'s startup dry-run (`perform_dry_run`), while dynamic seeds are executed at the moment of their discovery (`save_if_interesting`). When dequeued, their execution bitmap is already resident in `afl->fsrv.trace_bits`. `afl_custom_queue_get()` extracts this trace to predict *future* fuzzing yield. | [`mutator.c#L153-L188`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L153-L188)<br>[`trace_collector.c#L67-L82`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c#L67-L82) |
| **Q2: What are the outputs of Actor and Critic networks? Where, when, and why?** | **Actor outputs 14 unnormalized action logits** $\mathbf{z} \in \mathbb{R}^{14}$ (defining categorical probabilities $\pi_\theta(a \mid s)$ for mutation operators). **Critic outputs a scalar baseline value** $V_\phi(s) \in \mathbb{R}$ (estimating expected future cumulative reward). Actor acts as the *decision maker*; Critic acts as the *evaluator/baseline*. | [`networks.py#L27-L121`](file:///home/captainalan2/Research/ppo_scheduler/networks.py#L27-L121)<br>[`agent.py#L77-L120`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L77-L120) |
| **Q3: Which network is used for which purpose? Do both update? How & when?** | **Only the Actor selects mutations for AFL++**; the Critic is an internal training baseline never seen by AFL++. **Both networks are updated!** Updates occur every **$N = 128$ fuzzing executions** asynchronously in a background thread over 10 PPO epochs $\times$ 4 minibatches (32 samples each) using clipped surrogate loss and mean-squared value loss. | [`ppo_daemon.py#L60-L102`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L60-L102)<br>[`agent.py#L125-L230`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L125-L230) |
| **Q4: Why execute the target after DL acceptance instead of using dry-run feedback?** | **First, the target is NOT executed between DL acceptance and PPO**—PPO *already* uses the dry-run execution feedback as its initial state $s_1$! Second, **the dry-run only executed the benign, unmutated base seed.** Once PPO chooses a mutation, the input is altered into a new mutant $I'$. The target **must be executed** with mutant $I'$ because its outcome (new coverage or crash) is completely unknown in advance. PPO requires this live execution feedback to compute the reward $R_t$ and learn. | [`mutator.c#L40-L88`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L40-L88)<br>[`aggregator.c#L71-L118`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L71-L118) |

---

## Question 1: The Origin of Execution Traces in DL Seed Optimization

### 1.1 The Apparent Paradox
> *"Both modules need fuzzing output to decide the Q value or find the right mutation action... once a seed is drawn from the queue, it must be fuzzed against the target to get feedback. But DL-seed optimizer is the first one to handle the seed and calculates Q-values based on execution traces. Where did these execution traces come from?"*

At first glance, it appears to be a "chicken-and-egg" problem: how can the DL Seed Optimizer evaluate an execution trace of a seed *before* AFL++ has even started fuzzing that seed?

### 1.2 The Solution: The AFL++ Queue Invariant
In AFL++, **no testcase can exist inside the seed queue without having already executed on the target binary at least once**.

There are strictly two ways a testcase enters AFL++'s queue:

```
                          HOW A SEED GETS AN EXECUTION TRACE
                          
       PATH A: Startup Seed Corpus             PATH B: Dynamically Generated Mutant
     (Seeds in -i corpus/ directory)           (Discovered during active fuzzing)
                   │                                           │
                   ▼                                           ▼
      AFL++ runs perform_dry_run()               Fuzzer executes mutant on target
   Executes each input on the target           AFL++ detects novel coverage edges:
    to verify it runs without error                   has_new_bits() == TRUE
                   │                                           │
                   ▼                                           ▼
        Target runs on forkserver                   save_if_interesting() saves mutant
       Control-flow edges recorded                  as new queue file (id:XXXXXX,...)
    into SHM: afl->fsrv.trace_bits               Bitmap remains in afl->fsrv.trace_bits
                   │                                           │
                   └─────────────────────┬─────────────────────┘
                                         │
                                         ▼
                 Seed exists in queue WITH a pre-recorded
                    execution trace in fsrv.trace_bits!
```

1. **Path A: Initial Seeds (Startup Dry-Run)**
   - When AFL++ launches, before calling any mutator or starting the fuzzing loop, it executes `perform_dry_run()`.
   - Every seed in the input corpus (`corpus/lava_base64/seed.txt`) is executed against the target forkserver.
   - The target program executes and writes the traversed basic-block transitions into the 64 KB shared-memory bitmap: `afl->fsrv.trace_bits`.
   - AFL++ verifies that the seed is valid, calculates its execution speed, and records its coverage bitmap.

2. **Path B: Dynamically Discovered Seeds (New Queue Entries)**
   - During fuzzing, AFL++ generates a mutated testcase and executes it against the target.
   - If that testcase triggers new basic-block transitions (`has_new_bits() != 0`), AFL++ enqueues it via `save_if_interesting()`.
   - Because this testcase was **just executed** by the target forkserver, its execution trace is already resident in `afl->fsrv.trace_bits`!

### 1.3 Step-by-Step Code Flow When a Seed is Drawn from Queue

When AFL++ advances to a seed in `afl-fuzz.c:fuzz_one()`:

```mermaid
sequenceDiagram
    autonumber
    participant Engine as AFL++ Engine (fuzz_one)
    participant CMut as c_mutator (mutator.c)
    participant Trace as trace_collector.c
    participant SHM as Shared Memory (/dev/shm)
    participant DLDaemon as DL Daemon (dl_daemon.py)
    participant PPODaemon as PPO Daemon (ppo_daemon.py)

    Note over Engine: Seed selected: afl->current_entry<br/>fsrv.trace_bits holds prior execution!
    Engine->>CMut: afl_custom_queue_get(seed_id)
    
    CMut->>Trace: trace_begin(seed_id)
    CMut->>Trace: trace_extract_from_bitmap(fsrv.trace_bits)
    Note over Trace: Extracts active edge IDs from bitmap
    Trace->>SHM: trace_flush() -> Writes /dev/shm/afl_dl_traces/<seed_id>.trace
    
    CMut->>DLDaemon: MSG_TRACE_SUBMIT (seed_id, trace_path)
    DLDaemon->>SHM: Read trace tokens
    Note over DLDaemon: Tokenizer -> GRU Sequence Encoder -> DQN (SeedQNetwork)<br/>Outputs predicted long-term Q-value
    DLDaemon-->>CMut: MSG_TRACE_SCORE (q_value, accept=1 or 0)
    CMut-->>Engine: Return accept (1 = fuzz seed, 0 = skip)

    alt Seed Accepted (accept = 1)
        Note over Engine, PPODaemon: PPO Mutation Scheduler takes over!
        Engine->>CMut: afl_custom_fuzz(seed_buf)
        CMut->>PPODaemon: MSG_MUT_REQ (192-D state, deferred reward)
        PPODaemon-->>CMut: MSG_MUT_RESP (action a_t)
        CMut-->>Engine: Mutated buffer
        Engine->>Engine: Forkserver executes mutant on target!
        Note over CMut, DLDaemon: Next execution sends ground-truth feedback:
        CMut->>DLDaemon: MSG_DL_REWARD (delta_edges, found_crash, total_execs)
        Note over DLDaemon: Stored in ReplayBuffer to train DQN!
    else Seed Skipped (accept = 0)
        Note over Engine: AFL++ skips to next seed in queue
    end
```

#### Detailed Code Mechanics:
1. **Extraction from Bitmap** ([`mutator.c#L164-L171`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L164-L171)):
   ```c
   uint32_t seed_id = data->afl->current_entry;
   trace_begin(&data->trace_buf, seed_id);
   if (data->afl->fsrv.trace_bits) {
       size_t map_sz = data->afl->fsrv.map_size ? data->afl->fsrv.map_size : AFL_BITMAP_BYTES;
       trace_extract_from_bitmap(&data->trace_buf, data->afl->fsrv.trace_bits, map_sz);
   }
   ```
2. **Serialization to Shared Memory** ([`trace_collector.c#L67-L95`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c#L67-L95)):
   `trace_extract_from_bitmap()` iterates through `trace_bits` and captures every non-zero edge index (`(uint16_t)(i & 0xFFFF)`). `trace_flush()` writes it to `/dev/shm/afl_dl_traces/<seed_id>.trace`.
3. **DQN Inference** ([`dl_daemon.py#L177-L197`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L177-L197)):
   `dl_daemon.py` tokenizes the edge IDs and passes them through `SeedQNetwork`. The network outputs $Q(s)$: the **predicted future coverage and crash yield** if AFL++ spends fuzzing iterations on this seed.
4. **Closing the Feedback Loop via Ground-Truth Reward**:
   When the seed is fuzzed by the PPO module, the resulting coverage changes ($\Delta_{\text{edges}}$) and crash signals are packaged into `MSG_DL_REWARD` by `select_next_action()` and sent to `dl_daemon.py`. `dl_daemon.py` pushes this into its `ReplayBuffer` as a transition:
   $$\left(\text{trace}_{\text{seed}}, \text{reward}, \text{trace}_{\text{next\_seed}}, \text{done}\right)$$
   The background DQN worker trains on these experiences, continuously improving the Q-value predictions.

---

## Question 2: Actor and Critic Networks in PPO

### 2.1 Why Two Networks? (The Actor-Critic Paradigm)
In reinforcement learning, policy gradient methods directly optimize a policy. However, using raw Monte Carlo returns to optimize a policy suffers from **extreme variance**: in fuzzing, a mutation might randomly yield a crash or 50 new edges, or it might yield zero. 

PPO uses the **Actor-Critic architecture** to solve this:
- **Actor ($\pi_\theta$):** The *decision maker*. Learns what action to take.
- **Critic ($V_\phi$):** The *baseline / critic*. Learns to predict the expected reward of a state, acting as a yardstick to evaluate if the Actor's choice was better or worse than expected.

```
                           PPO ACTOR-CRITIC DUAL TOPOLOGY
                           
                           Input State Vector: s_t
                           (192-D Continuous Vector)
                                      │
                   ┌──────────────────┴──────────────────┐
                   ▼                                     ▼
             ACTOR NETWORK                        CRITIC NETWORK
          Linear(192 -> 256)                   Linear(192 -> 256)
                Tanh()                               Tanh()
          Linear(256 -> 256)                   Linear(256 -> 256)
                Tanh()                               Tanh()
         Linear(256 -> 14)                     Linear(256 -> 1)
                   │                                     │
                   ▼                                     ▼
          Action Logits (14-D)                 Scalar Value V(s_t)
     z = [z_0, z_1, ..., z_13]                     (1-D Float)
                   │                                     │
                   ▼                                     ▼
        Categorical(logits=z)                   Baseline Value for GAE
       Sample action a_t in [0..13]               Variance Reduction
```

### 2.2 Deep Breakdown of Network Outputs

#### Network 1: Actor Network (`Actor` in [`networks.py#L27-L82`](file:///home/captainalan2/Research/ppo_scheduler/networks.py#L27-L82))
- **What is the Output?**
  A 14-dimensional vector of unnormalized logits:
  $$\mathbf{z} = \text{Actor}(s_t) = [z_0, z_1, \dots, z_{13}] \in \mathbb{R}^{14}$$
  When wrapped in `torch.distributions.Categorical(logits=z)`, it represents a categorical probability distribution $\pi_\theta(a \mid s_t)$ over the 14 mutation operators:
  $$\pi_\theta(a_i \mid s_t) = \frac{\exp(z_i)}{\sum_{j=0}^{13} \exp(z_j)}$$
- **Where is it used?**
  1. In `agent.select_action(state)`: Samples the discrete action $a_t \sim \pi_\theta(\cdot \mid s_t)$ and computes its log-probability $\ln \pi_\theta(a_t \mid s_t)$.
  2. In `agent.update(buffer)`: Computes the new log-probability $\ln \pi_{\theta_{\text{new}}}(a_t \mid s_t)$ and policy entropy $\mathcal{S}[\pi_\theta]$.
- **When is it used?**
  - **Inference time (every fuzzing execution):** Called on every `MSG_MUT_REQ` to pick the next mutation operator.
  - **Training time (every $N=128$ steps):** Called across minibatches during the 10 PPO training epochs.
- **Why do we need it?**
  The Actor is the **core controller** of the adaptive fuzzer. It replaces AFL++'s blind uniform random havoc mutator with an intelligent agent that dynamically adapts operator probabilities based on coverage feedback and operator history.

#### Network 2: Critic Network (`Critic` in [`networks.py#L84-L121`](file:///home/captainalan2/Research/ppo_scheduler/networks.py#L84-L121))
- **What is the Output?**
  A **single scalar real number**:
  $$V_\phi(s_t) \in \mathbb{R}$$
  This is the estimated state-value function. It represents the expected cumulative discounted future reward that the fuzzer will collect starting from coverage state $s_t$:
  $$V_\phi(s_t) \approx \mathbb{E}_{\pi} \left[ \sum_{k=0}^{\infty} \gamma^k R_{t+k} \;\middle|\; s_t \right]$$
- **Where is it used?**
  1. In `agent.select_action(state)`: Evaluated at state $s_t$ and saved as $V(s_t)$ into the `RolloutBuffer`.
  2. In `buffer.compute_returns_and_advantages()`: Used to compute temporal difference (TD) residuals $\delta_t$ and Generalized Advantage Estimation (GAE-λ) $\hat{A}_t$.
  3. In `losses.value_loss()`: Evaluated on state batches to compute mean-squared error against empirical target returns $\hat{R}_t$.
- **When is it used?**
  - **Inference time:** Evaluated alongside the Actor during `select_action()` to record baseline values.
  - **Training time:** Evaluated during the 10 PPO update epochs to update value estimation weights.
- **Why do we need it?**
  The Critic is essential for **variance reduction**. In fuzzing, if an action yields $+11.0$ (crash found), was it because the operator was brilliant, or because state $s_t$ was already 1 bit away from a crash?
  By computing the **Advantage**:
  $$\hat{A}_t = \text{Actual Return } (\hat{R}_t) - \text{Expected Return } (V_\phi(s_t))$$
  - If $\hat{A}_t > 0$, the action performed **better than average** for that state $\rightarrow$ increase its probability.
  - If $\hat{A}_t < 0$, the action performed **worse than average** $\rightarrow$ decrease its probability.
  Without the Critic, policy gradients fluctuate wildly, causing policy collapse.

---

## Question 3: Network Purposes, Updates, and Process Flow Scheduling

### 3.1 Which Network is Used for Which Purpose?

| Network | Consumer Entity | Runtime Role in Campaign | Used by AFL++ Directly? |
| :--- | :--- | :--- | :--- |
| **Actor** | **AFL++ Custom Mutator** | **Action Selection:** Selects which operator $a_t \in \{0, \dots, 13\}$ mutates the testcase buffer. | **YES.** The sampled action ID is transmitted in `MSG_MUT_RESP` and applied by `mutate_apply()`. |
| **Critic** | **PPO Training Engine** | **Advantage Baseline:** Evaluates state quality $V(s_t)$ to calculate GAE advantage $\hat{A}_t$. | **NO.** Its output stays strictly within Python. AFL++ never sees or uses critic values. |

### 3.2 Do Both Networks Involve Updates?
**YES, both networks are updated!**
- The Actor network parameters $\theta$ are updated via **Clipped Policy Gradient Loss** + **Entropy Bonus**.
- The Critic network parameters $\phi$ are updated via **Mean Squared Value Error Loss**.
- Both networks are optimized using separate Adam optimizers with dedicated learning rates:
  - Actor Optimizer: `lr = 3e-4` ([`config.py#L46`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L46))
  - Critic Optimizer: `lr = 1e-3` ([`config.py#L49`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L49))

### 3.3 How Each Network is Updated (Loss Formulations)

During an update, the parameters minimize the total combined loss ([`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py)):
$$\mathcal{L}_{\text{total}}(\theta, \phi) = \mathcal{L}^{\text{CLIP}}(\theta) + 0.5 \cdot \mathcal{L}^{\text{VF}}(\phi) - 0.01 \cdot \mathcal{S}[\pi_\theta]$$

#### 1. Actor Update: Clipped Surrogate Policy Loss $\mathcal{L}^{\text{CLIP}}(\theta)$
For each transition, compute the probability ratio:
$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp\left(\ln \pi_\theta(a_t \mid s_t) - \ln \pi_{\theta_{\text{old}}}(a_t \mid s_t)\right)$$

The clipped loss bounds the update to prevent destructively large policy shifts:
$$\mathcal{L}^{\text{CLIP}}(\theta) = - \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta) \hat{A}_t, \, \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t\right) \right]$$
where $\epsilon = 0.2$.

An **Entropy Bonus** $\mathcal{S}[\pi_\theta]$ is subtracted:
$$\mathcal{S}[\pi_\theta](s_t) = - \sum_{a=0}^{13} \pi_\theta(a \mid s_t) \ln \pi_\theta(a \mid s_t)$$
This encourages exploration and prevents the Actor from prematurely fixating on a single operator.

#### 2. Critic Update: Value Function Loss $\mathcal{L}^{\text{VF}}(\phi)$
The Critic is trained via regression to fit the empirical TD-λ returns $\hat{R}_t$:
$$\mathcal{L}^{\text{VF}}(\phi) = \hat{\mathbb{E}}_t \left[ \left(V_\phi(s_t) - \hat{R}_t\right)^2 \right]$$
where target return $\hat{R}_t = \hat{A}_t + V(s_t)$.

### 3.4 When and Where Do Updates Occur in the Process Flow?

The update lifecycle is fully asynchronous and decoupled from AFL++ execution:

```mermaid
sequenceDiagram
    autonumber
    participant Mut as c_mutator (AFL++)
    participant Daemon as ppo_daemon (Main IPC Thread)
    participant Buffer as RolloutBuffer (Capacity = 128)
    participant Trainer as BackgroundTrainer (Worker Thread)

    Note over Mut, Daemon: Sequential Executions t = 1, 2, ..., 127
    Mut->>Daemon: MSG_MUT_REQ (State s_t, Deferred Reward R_{t-1})
    Daemon->>Buffer: buffer.add(s_{t-1}, a_{t-1}, R_{t-1}, s_t, V, log_p)
    Daemon-->>Mut: MSG_MUT_RESP (Action a_t) [< 7 µs RTT]
    Note over Mut: AFL++ executes target binary...

    Note over Mut, Daemon: Step t = 128 (Buffer Full Trigger)
    Mut->>Daemon: MSG_MUT_REQ (State s_128, Deferred Reward R_127)
    Daemon->>Buffer: buffer.add(...) -> len == 128!
    Note over Daemon: buffer.is_full() == TRUE!
    
    Daemon->>Trainer: trainer.submit(buffer)
    Note over Daemon: Instantiates fresh empty RolloutBuffer!
    Daemon-->>Mut: MSG_MUT_RESP (Action a_128) [Immediate response: < 1 ms]

    par Fuzzer Keeps Running!
        Note over Mut, Daemon: Step 129, 130, 131...
        Mut->>Daemon: MSG_MUT_REQ
        Daemon-->>Mut: MSG_MUT_RESP
        Note over Mut: Fuzzer NEVER pauses or waits for PyTorch!
    and Asynchronous Training in Background (~100-150 ms)
        Note over Trainer: 1. Bootstrap V(s_128)<br/>2. Compute GAE advantages & returns<br/>3. Loop 10 PPO Epochs:<br/>   - Randomly shuffle 128 transitions<br/>   - Slices 4 minibatches of size 32<br/>   - Computes L_clip, L_vf, Entropy<br/>   - Backward() & grad clipping (0.5)<br/>   - Adam step on Actor (3e-4) & Critic (1e-3)<br/>4. Weights updated in-place!
    end
    Note over Trainer, Daemon: New weights immediately govern all future action selections!
```

#### Exact Timing & Triggers:
1. **Trigger Condition:** `len(buffer._states) == ROLLOUT_LENGTH = 128`.
   Because each execution is a 1:1 transition, **an update occurs once every 128 fuzzing executions**.
2. **Asynchronous Handoff:**
   In [`ppo_daemon.py#L187-L190`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L187-L190):
   ```python
   if buffer.is_full():
       trainer.submit(buffer)
       buffer = RolloutBuffer(config)
   ```
   The main IPC thread submits the full buffer to `BackgroundTrainer.update_queue` and instantiates a brand-new `RolloutBuffer` immediately.
3. **Zero Fuzzing Latency Impact:**
   `MSG_MUT_RESP` is transmitted back to AFL++ in under 1 millisecond. AFL++ continues fuzzing step 129, 130, 131... without pausing.
4. **Background Optimization:**
   The `BackgroundTrainer` worker thread executes `agent.update(buffer)`:
   - Computes GAE-λ advantages across the 128 steps.
   - Runs **10 PPO epochs** over **4 minibatches of 32 transitions** ($10 \times 4 = 40$ gradient updates).
   - Finishes in $\approx 100\text{--}150\text{ ms}$.
   - The updated Actor and Critic weights immediately take effect in memory for all subsequent action selections.

---

## Question 4: The Need for Target Execution After DL Acceptance vs. Using Dry-Run Feedback

### 4.1 Deconstructing the Query & Core Misconceptions
> *"If there is a dry run, then what is the need for fuzzing against the target after the seed got accepted by the DL seed optimizer module before going to PPO module processing? We can use the dry run execution feedback, isn't it?"*

This question touches upon the heart of fuzzing and reinforcement learning. To answer it with absolute clarity, we must dissect two key misconceptions embedded in the premise:

1. **Misconception 1: "Is the target executed between DL acceptance and PPO processing?"**
   - **Reality: NO.** There is **zero target execution** between `afl_custom_queue_get()` (DL acceptance) and `afl_custom_fuzz()` (PPO action selection).
   - The seed is **not** executed against the target prior to PPO processing. In fact, **PPO is the very first module invoked when the seed enters the fuzzing loop!**
   - Furthermore, **PPO *already* uses the dry-run execution feedback as its initial state $s_1$!**

2. **Misconception 2: "Can we use the dry-run execution feedback for the subsequent fuzzing process instead of executing against the target?"**
   - **Reality: NO.** The dry-run execution feedback only reflects the **unmutated base seed**.
   - Fuzzing is not simply re-running the same seed. Fuzzing is the process of **mutating** that seed to discover new paths and crashes.
   - Once PPO selects an action $a_t$ (e.g., bitflip, byte replacement, integer arithmetic), the input buffer is modified into a **new mutant $I'$**.
   - The dry-run execution feedback tells us **nothing** about how the target will respond to mutant $I'$. The target **must be executed** with mutant $I'$ to observe whether $I'$ found new branches or crashed the program.

---

### 4.2 The Exact Process Flow: No Execution Between DL and PPO

Let us trace the precise C-level execution sequence inside AFL++ when a seed is drawn:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. AFL++ Main Loop selects seed: afl->current_entry                         │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. afl_custom_queue_get() is called                                         │
│    - Extracts dry-run bitmap: afl->fsrv.trace_bits                          │
│    - Sends MSG_TRACE_SUBMIT to DL Seed Optimizer                            │
│    - Receives MSG_TRACE_SCORE (accept = 1)                                  │
│    - Returns 1 to AFL++                                                     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                         [NO TARGET EXECUTION OCCURS HERE!]
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. AFL++ immediately enters mutation stage: calls afl_custom_fuzz()        │
│    - Calls select_next_action()                                             │
│    - Builds snapshot: snap.trace_bits is STILL the dry-run bitmap!          │
│    - Encodes 192-D state s_1 directly from the dry-run bitmap!              │
│    - Sends MSG_MUT_REQ(s_1, R_0=0) to PPO Daemon                            │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. PPO Module selects action a_1 ~ π_θ(s_1)                                 │
│    - Replies with MSG_MUT_RESP(action a_1)                                  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. Mutator applies action a_1 to seed buffer: mutate_apply(a_1)             │
│    - Generates brand-new mutated testcase I_1'                              │
│    - Returns mutated buffer to AFL++ forkserver                             │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 6. NOW AFL++ Forkserver executes mutated testcase I_1' on Target!          │
│    - Target runs mutant I_1'                                                │
│    - Updates afl->fsrv.trace_bits with new coverage                         │
│    - Checks for crash/hang                                                  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 7. Next Fuzz Call (Exec #2): afl_custom_fuzz() evaluates action a_1        │
│    - Reads snap.trace_bits (outcome of mutant I_1')                         │
│    - Computes reward R_1: Diffs mutant I_1' against baseline                │
│    - Sends MSG_MUT_REQ(s_2, R_1) to PPO                                     │
│    - PPO stores transition: (s_1, a_1, R_1, s_2)                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

Notice that:
1. Between Step 2 (DL acceptance) and Step 3 (PPO processing), **not a single instruction of the target program is executed**.
2. In Step 3, the PPO module **does** receive and use the dry-run execution feedback as its initial state $s_1$!
3. Target execution only happens in Step 6, **after** PPO has chosen the mutation action and the mutator has applied it to the seed buffer.

---

### 4.3 Why Must the Mutated Testcase Be Executed on the Target?

Why can't we skip Step 6 and keep using the dry-run feedback for subsequent steps?

#### Reason 1: The Core Mission of Fuzzing is Mutation
The base seed is an already-known, valid input (e.g., a standard 175-byte Modbus frame or base64 string). The base seed **does not crash the target**. If we simply re-ran the base seed, we would never find bugs.
The goal of fuzzing is to discover **unknown vulnerabilities** by injecting anomalies, corrupting fields, and exploring edge-case control-flow branches.

#### Reason 2: The Outcome of a Mutation is Fundamentally Unknown Until Execution
Software binaries are complex, non-linear state machines. When PPO selects an operator—for example:
- `OP_BITFLIP_1_1` (flip 1 bit)
- `OP_BYTE_ADD_INT8` (add an integer boundary value like `0xFF` or `0x7F`)
- `OP_BLOCK_DELETE` (truncate a protocol header)

**It is mathematically impossible to know what the target will do without executing it:**
- Will mutant $I'$ reach a new parser branch?
- Will mutant $I'$ trigger an out-of-bounds read (`ASAN_REPORT`)?
- Will mutant $I'$ be rejected by a CRC checksum check?
The dry-run feedback describes what the *unmutated* seed did. It is 100% blind to what the *mutated* testcase will do. The only entity that knows the outcome is the target binary itself when executing mutant $I'$.

#### Reason 3: PPO Reinforcement Learning Requires the Action's Feedback (Credit Assignment)
In the Markov Decision Process (MDP) formulation of the base paper (*Algorithm 1*):
$$\text{State } s_t \xrightarrow{\text{Action } a_t} \text{Target Execution } \xrightarrow{\text{Feedback}} \text{Reward } R_t \text{ and Next State } s_{t+1}$$

The scalar reward $R_t$ is computed as:
$$R_t = \text{norm\_cov} + 10.0 \cdot \mathbb{I}_{\text{crash}} + 1.0 \cdot \mathbb{I}_{\text{novel}}$$

- $\Delta_{\text{coverage}}$ is the number of **new basic-block edges** discovered by mutant $I'$.
- $\mathbb{I}_{\text{crash}}$ is whether mutant $I'$ crashed the target.

If we did not execute mutant $I'$ on the target:
- $\Delta_{\text{coverage}}$ would always be $0$.
- $\mathbb{I}_{\text{crash}}$ would always be $0$.
- Reward $R_t$ would be permanently $0$.
- The PPO policy $\pi_\theta$ would have **zero learning signal**. It could never determine which mutation operators are effective and which are useless.

---

### 4.4 Comparative Analysis: Dry-Run Feedback vs. Live Mutation Feedback

| Dimension | Dry-Run Execution Feedback | Live Mutation Execution Feedback |
| :--- | :--- | :--- |
| **Input Evaluated** | **Unmutated base seed** ($I$) | **Mutated testcase** ($I' = \text{mutate}(I, a_t)$) |
| **When it Occurs** | Once, during AFL++ startup or when a new seed is saved to queue. | On **every single mutation iteration** inside the fuzzing loop. |
| **Primary Consumer** | **DL Seed Optimizer** (`afl_custom_queue_get`) & **PPO Step 1 Initial State** | **PPO Reward Engine** (`agg_compute_reward`) & **PPO Step $t+1$ State** |
| **What it Represents** | The baseline control-flow path of the benign seed. | The differential novelty ($\Delta_{\text{cov}}$, crash) caused specifically by mutation $a_t$. |
| **Can it Find Bugs?** | No. Benign seeds are known to execute cleanly. | **Yes.** Mutations corrupt data structures to trigger crashes and memory corruptions. |
| **Role in Learning** | Used by DL DQN to predict *overall seed fertility* ($Q(s)$). | Used by PPO Actor-Critic to update *operator policy weights* ($\pi_\theta(a \mid s)$). |

---

## 5. Key Takeaways & Conceptual Summary

1. **Pre-Existing Execution Traces (Question 1)**:
   AFL++ seeds never arrive at `afl_custom_queue_get()` unexecuted. Startup seeds are executed during `perform_dry_run()`, while dynamic seeds are executed at the moment of their creation. Their execution bitmap is already resident in `afl->fsrv.trace_bits`, allowing the DL Seed Optimizer to score their future utility before AFL++ allocates fuzzing iterations to them.

2. **Actor vs. Critic Division of Labor (Question 2)**:
   - **Actor:** Maps 192-D state $\rightarrow$ 14 action logits $\rightarrow$ samples mutation operator $a_t$. Used directly by AFL++.
   - **Critic:** Maps 192-D state $\rightarrow$ scalar value $V(s_t)$. Used only internally as a variance-reducing baseline for GAE.

3. **Dual Network Updates (Question 3)**:
   Both networks are updated! Every $N = 128$ executions, a background worker thread executes 40 gradient descent steps (10 epochs $\times$ 4 minibatches of 32) using Adam. The Actor is optimized to maximize clipped advantage; the Critic is optimized to minimize return prediction error. AFL++ never stalls during training.

4. **The Role of Target Execution vs. Dry-Run Feedback (Question 4)**:
   - **No execution happens between DL and PPO:** When a seed is accepted, PPO is contacted *immediately* and actually uses the dry-run bitmap as its initial state $s_1$.
   - **Target execution happens AFTER PPO:** Once PPO selects an action and the mutator mutates the seed, AFL++ executes the *mutated* testcase on the target. This execution is indispensable because only the target binary can reveal whether the mutation uncovered new code paths or crashed the software.


---

## 6. Comprehensive Doubts Clarification: Dataset $\mathcal{D}$, Seed Fuzz Count, Initial Seed Corpus, UCB vs. PPO, and Historical Execution Traces

This section provides code-grounded, mathematically rigorous explanations with concrete evidence from the base paper ([`basePaper.md`](file:///home/captainalan2/Research/basePaper.md)), AFL++ internals, and our implemented codebase.

---

### Question 5: What Does Dataset $\mathcal{D}$ Mean in Algorithm 1, What Does It Store, and Does It Contain Rewards?

#### 5.1 The Textual Evidence in the Paper
In **Algorithm 1 (Page 5)** of the base paper, the dataset $\mathcal{D}$ appears in three distinct lines:
* **Line 7:**
  ```text
  6: if F has new coverage/crash then
  7:     Store I in corpus and dataset D
  8: end if
  ```
* **Line 10 (PPO Retraining):**
  ```text
  9: if iteration mod N == 0 then
  10:    Update RL policy \pi_\theta using PPO on D
  11: end if
  ```
* **Line 18 (DL Optimizer Retraining):**
  ```text
  17: if iteration mod M == 0 then
  18:    Update DL Optimizer on D
  19: end if
  ```

Furthermore, in **Section III-B (Page 3)**:
> *"A feedback aggregator consolidates run-time signals—coverage data, execution traces, and fault metadata—into a structured format for both learning modules."*

And in **Section III-B1 & III-B2 (Page 4)**:
> *"The reward function is designed to reinforce behaviors that increase code coverage, trigger crashes, or explore semantically novel paths... Policy updates use PPO's clipped surrogate objective... with $A_t$ as the advantage estimate."*
> 
> *"The Q-learning update rule is $Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$ where $\alpha = 0.001$ is the learning rate, $\gamma = 0.95$ is the discount factor, and $r$ is the reward obtained from executing the seed."*

#### 5.2 What Dataset $\mathcal{D}$ Actually Represents
In high-level algorithm pseudocode, authors write `Store I in corpus and dataset D` as a concise summary. However, in reinforcement learning and deep learning, a neural network **cannot learn from raw input bytes alone**.

To train PPO (Policy Gradient) and DQN (Value Function), $\mathcal{D}$ represents the **Experience Replay & Rollout Memory**. In our decoupled production architecture, $\mathcal{D}$ is materialized as two dedicated buffers:

```
                        THE COMPOSITION OF DATASET D
                        
┌─────────────────────────────────────────────────────────────────────────────┐
│                    AFL++ Fuzzing Feedback Engine                            │
│           (Coverage Bits, Crash Flags, Executions, Timestamps)              │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
        PPO Rollout Buffer D_PPO               DL Replay Buffer D_DL
        (ppo_scheduler/buffer.py)           (dl_seed_optimizer/replay_buffer.py)
┌──────────────────────────────────────┐ ┌──────────────────────────────────────┐
│ • State s_t (192-D float array)      │ │ • Seed Trace T_i (Tokenized Edges)   │
│ • Action a_t (Operator ID 0..13)     │ │ • Seed Reward r_i (Scalar Float)     │
│ • Reward R_t (Equation 1 scalar)     │ │ • Next Trace T_{i+1}                 │
│ • Next State s_{t+1} (192-D)         │ │ • Done Flag (Queue rollover)         │
│ • Value Baseline V(s_t)              │ │ • Seed Monotonic ID                  │
│ • Old Log-Prob log \pi(a_t | s_t)    │ │                                      │
│ • Done Flag                          │ │                                      │
└──────────────────────────────────────┘ └──────────────────────────────────────┘
                    │                                     │
                    ▼                                     ▼
      PPO Clipped Loss L(\theta)             DQN Temporal Difference Loss
      (Minibatch = 32, Epochs = 10)          Huber(Q(s,a) - [r + \gamma Q_{target}])
```

#### 5.3 Does Dataset $\mathcal{D}$ Contain the Reward?
**YES, ABSOLUTELY. The reward is the core driver of both training updates.**

1. **For the PPO Mutation Scheduler (`ppo_scheduler`)**:
   - PPO updates the policy $\pi_\theta$ using Generalized Advantage Estimation ($\hat{A}_t$):
     $$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V, \quad \text{where } \delta_t^V = R_t + \gamma V(s_{t+1}) - V(s_t)$$
   - Notice $R_t$: if the reward $R_t$ were missing from $\mathcal{D}$, the temporal difference residual $\delta_t^V$ would be zero, the advantage $\hat{A}_t$ would be zero, the clipped policy gradient $\nabla_\theta L^{\text{CLIP}}$ would vanish, and the actor network would never learn which mutation operators yield crashes or coverage!
2. **For the DL Seed Optimizer (`dl_seed_optimizer`)**:
   - Deep Q-learning minimizes the Bellman TD error:
     $$\mathcal{L}(\phi) = \mathbb{E}_{\mathcal{D}} \left[ \left( Q_\phi(\text{trace}_t) - \left(r_t + \gamma \max_{a'} Q_{\text{target}}(\text{trace}_{t+1})\right) \right)^2 \right]$$
   - Here, $r_t$ is the ground-truth reward received from fuzzing that seed. Without $r_t$ in $\mathcal{D}$, the target value collapses to $\gamma \max Q$, disconnecting the network from program feedback.

---

### Question 6: How Many Times Will an Initial Seed Be Fuzzed?

#### 6.1 The Two-Tiered Fuzzing Hierarchy in AFL++
In coverage-guided fuzzing, seeds are not tested only once. Seed execution is governed by a **two-tiered loop**:

```
 12-Hour Campaign
 ├── Queue Cycle 1
 │    ├── Seed 000000 (Initial Seed): Allotted Score = 1,024 Fuzz Iterations (Mutate -> Exec -> Reward)
 │    ├── Seed 000001 (Initial Seed): Allotted Score = 512 Fuzz Iterations
 │    └── Seed 000002 (Dynamically Found): Allotted Score = 256 Fuzz Iterations
 ├── Queue Cycle 2 (Queue Wraps Around)
 │    ├── Seed 000000 (Revisited): Allotted Score = 1,024 Fuzz Iterations
 │    └── ...
 └── Queue Cycle K ...
```

#### 6.2 Tier 1: Fuzz Count Within a Single Queue Round (Energy / Score)
When AFL++ selects a seed from the queue (`afl-fuzz.c:fuzz_one()`):
* AFL++ calculates the seed's **energy score** via `calculate_score()`.
* The score determines how many times `afl_custom_fuzz()` is invoked consecutively on that seed buffer before moving to the next queue item.
* By default, a valid seed receives between **256 and 2,048 mutation iterations** in a single round, depending on its execution speed and bitmap edge count.
* In each iteration, PPO chooses a mutation operator, mutates the input, runs the target binary, and evaluates feedback.

#### 6.3 Tier 2: Fuzz Count Across the Entire Campaign (Queue Cycles)
* Once AFL++ completes a fuzzing round for all seeds in the queue, it increments `queue_cycle` and **wraps back to the first seed**.
* Over a **12-hour campaign** running at **200 cases/sec**, AFL++ executes approximately **$8.64 \times 10^6$ total testcases**.
* In a typical campaign of 10–50 queue cycles, an initial seed is revisited across multiple cycles.
* Therefore, over 12 hours, an initial seed is mutated and fuzzed **thousands to tens of thousands of times**.

#### 6.4 How the DL Seed Optimizer Intervenes
This is precisely why the base paper introduced the **DL Seed Optimizer**:
* In stock AFL++, unfertile seeds waste CPU cycles being fuzzed thousands of times in every cycle.
* In the adaptive framework, each time a seed is dequeued, `afl_custom_queue_get()` queries the DL Seed Optimizer.
* If $Q(s) < \text{percentile threshold}$, the seed is **skipped immediately** (`accept = 0`). The fuzzer spends 0 iterations on it and immediately moves to high-potential seeds.

---

### Question 7: How Many Initial Seeds Are Needed for a Target According to the Paper?

#### 7.1 Direct Answer: Minimal Initial Seeds (Often Exactly 1 Seed File)

In the base paper, the framework is intentionally evaluated from a **minimal seed set**—in fact, for the LAVA-M benchmark, it uses **exactly ONE seed file per target**:

| Benchmark Target | Canonical Seed in Benchmark Distribution | Seed File Size | Number of Initial Seeds Used in Paper |
| :--- | :--- | :--- | :--- |
| **LAVA-M `base64`** | [`lava_corpus/LAVA-M/base64/fuzzer_input/rand.b64`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/base64/fuzzer_input/rand.b64) | 175 Bytes | **1 seed file** |
| **LAVA-M `md5sum`** | [`lava_corpus/LAVA-M/md5sum/fuzzer_input/giantpanda-bin-md5s`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/md5sum/fuzzer_input/giantpanda-bin-md5s) | 915 Bytes | **1 seed file** |
| **LAVA-M `uniq`** | [`lava_corpus/LAVA-M/uniq/fuzzer_input/TODO`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/uniq/fuzzer_input/TODO) | 6,972 Bytes | **1 seed file** |
| **LAVA-M `who`** | [`lava_corpus/LAVA-M/who/inputs/utmp`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/who/inputs/utmp) | 31,872 Bytes | **1 seed file** |
| **Zephyr `modbus`** | [`adaptive-fuzzer/corpus/modbus_seeds/`](file:///home/captainalan2/Research/adaptive-fuzzer/corpus/modbus_seeds) | 8–256 Bytes | **1 to 12 protocol frames** (e.g. FC03, FC06, FC16) |
| **Zephyr `uart`** | [`adaptive-fuzzer/corpus/uart_seeds/`](file:///home/captainalan2/Research/adaptive-fuzzer/corpus/uart_seeds) | 1–640 Bytes | **1 to 8 boundary frames** |

#### 7.2 Why Coverage-Guided Fuzzing Requires Only Minimal Seeds
1. **The Scientific Principle of Fuzzing Evaluations**:
   If a researcher provides thousands of pre-generated seeds that already cover 80% of the program's basic blocks, the fuzzer's mutation engine is barely tested—the experiment merely measures the quality of the initial corpus.
   To rigorously prove that the **PPO mutation scheduler** and **DL seed optimizer** can intelligently uncover deep vulnerabilities (such as the 1,611 bugs in `who` or 58 bugs in `md5sum`), the fuzzer must start from a **cold start** with just a single valid input.
2. **Grammar and Parser Alignment**:
   The single seed must simply be **syntactically valid enough to pass the initial parser check** (e.g. valid Base64 characters, valid UTMP record layout, or valid Modbus ADU header). Once the target executes past initial sanity checks, feedback-guided mutations explore all internal branches.

---

### Question 8: What Is the Need for UCB If PPO Is the Mutation Scheduler?

#### 8.1 The Paradox in the Base Paper
A careful reading of the base paper reveals an apparent structural juxtaposition:
* **Section III-B1 (Page 4):**
  > *"Our reinforcement learning agent uses Proximal Policy Optimization (PPO) [17] to learn an optimal mutation strategy policy $\pi_\theta(a \mid s)$ that maps fuzzing states to mutation actions."*
* **Algorithm 1 Lines 12–13 (Page 5):**
  ```text
  12: Compute UCB values for all mutation strategies
  13: Mutate seed I' <- Mutator(I, argmax_i UCB_i)
  ```

Why does Algorithm 1 compute Upper Confidence Bound (UCB) values if PPO is already an Actor-Critic policy gradient algorithm?

#### 8.2 The Theoretical Purpose: The Exploration-Exploitation Dilemma in Fuzzing
In reinforcement learning, PPO optimizes a neural network policy $\pi_\theta(a \mid s)$. When initialized or during early training iterations:
1. **The Premature Convergence Problem in Fuzzing**:
   Suppose operator $i = \text{OP\_BITFLIP}$ happens by random luck to find a new coverage edge in execution #5. The reward spikes ($R_t > 0$), and PPO's policy gradient increases $\pi_\theta(\text{OP\_BITFLIP} \mid s)$.
   If left unchecked, the actor network can quickly become greedy, allocating 90% of its probability mass to bitflips while completely starving complex operators (such as block deletion, byte insertion, or integer boundary mutations) before they have ever been tested on deeper paths!
2. **The Multi-Armed Bandit (MAB) / UCB Solution**:
   In classic fuzzing literature (such as MOPT [15] and AFL-RL [10], both explicitly cited in Section II-A and II-B), mutation scheduling is treated as a Multi-Armed Bandit.
   Upper Confidence Bound (UCB1) balances the estimated reward of an operator $\hat{\mu}_i$ with an **uncertainty / exploration bonus**:
   $$\text{UCB}_i = \hat{\mu}_i + c \sqrt{\frac{\ln N_{\text{total}}}{N_i}}$$
   where $N_i$ is the number of times operator $i$ has been selected, and $N_{\text{total}}$ is total executions.
   - If an operator has been neglected ($N_i$ is small), its confidence bound $\sqrt{\ln N / N_i}$ grows large, forcing the fuzzer to explore it.
   - Once an operator is tested frequently, its bound shrinks, and selection reflects pure exploitation of high-payoff operators.
3. **Combining PPO with UCB (PUCT Formulation)**:
   In hybrid algorithms (such as AlphaGo / AlphaZero PUCT), the neural policy $\pi_\theta(a \mid s)$ acts as a **prior probability**, while UCB prevents operator starvation:
   $$\text{Score}(a_i) = Q(s, a_i) + c \cdot \pi_\theta(a_i \mid s) \frac{\sqrt{\sum_j N_j}}{1 + N_i}$$
   Algorithm 1 Line 12 uses UCB to guarantee that PPO does not suffer from policy collapse during the early exploration phase.

#### 8.3 How Our Production Codebase Achieves This Balance
In [`ppo_scheduler`](file:///home/captainalan2/Research/ppo_scheduler), this exploration guarantee is implemented through two mathematically equivalent mechanisms:
1. **Entropy Regularization in PPO Loss** ([`losses.py#L122-L135`](file:///home/captainalan2/Research/ppo_scheduler/losses.py#L122-L135)):
   $$\mathcal{L}_{\text{total}} = \mathcal{L}^{\text{CLIP}} + 0.5 \mathcal{L}^{\text{VF}} - c_{\text{entropy}} \cdot \mathcal{S}[\pi_\theta]$$
   With `ENTROPY_COEF = 0.01`, the loss penalizes peaked distributions, forcing the Actor to maintain non-zero exploration probabilities across all 14 operators.
2. **Explicit Operator Usage History in State Vector** ([`aggregator.c#L125-L155`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L125-L155)):
   Slices `[128:144]` of the 192-D state vector contain the running operator frequency and success counts. The Actor network directly observes which operators are under-utilized and dynamically adjusts its logits.

---

### Question 9: What Are Historical Execution Traces, How Were They Drawn From the Initial Seeds, and Are They Seed-Specific?

#### 9.1 What Is a "Historical Execution Trace"?
In AFL++, program instrumentation records control-flow branch transitions in a 64 KB shared-memory bitmap (`afl->fsrv.trace_bits`). When a basic block transition from block $A$ to block $B$ executes, AFL++ hashes the addresses:
$$\text{edge\_id} = (\text{cur\_loc} \oplus (\text{prev\_loc} \gg 1)) \pmod{65536}$$

A **Historical Execution Trace** $T$ is the sequential or indexed list of active branch edges recorded during a target execution:
$$T = \left[ e_1, e_2, e_3, \dots, e_k \right], \quad e_i \in \{1, \dots, 65536\}$$

As defined in **Section III-B2 (Page 4)**:
> *"Each fuzzing input is represented as an execution trace, encoded using a Recurrent Neural Network (RNN) that captures temporal dependencies in coverage and fault feedback. The encoded latent vector is passed to a Deep Q-Network (DQN) that estimates the expected long-term reward for mutating that seed."*

#### 9.2 How Traces Were Drawn from the Initial Set of Seeds
1. **AFL++ Startup Dry-Run (`perform_dry_run()`)**:
   Before active fuzzing begins, AFL++ reads each file in the initial seed corpus (`corpus/lava_base64/seed.txt`, `corpus/modbus_seeds/fc03_read_holding_regs.bin`).
2. **Execution on Forkserver**:
   AFL++ starts the target binary through its forkserver and pipes the initial seed into standard input or file arguments (`@@`).
3. **Trace Extraction**:
   The target binary executes the initial seed. As the program runs, CPU execution sets bytes in `afl->fsrv.trace_bits`.
4. **Recording to Memory**:
   Our C trace collector hook ([`trace_collector.c#L67-L95`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c#L67-L95)) inspects `trace_bits` and serializes the non-zero edge indices to `/dev/shm/afl_dl_traces/<seed_id>.trace`.
5. **Cold-Start Availability**:
   By the time the main fuzzing loop starts, **every initial seed already has its historical trace saved on disk**!

#### 9.3 Are Historical Traces Specific for Each Initial Seed?
**YES, 100% SPECIFIC.** Every seed produces a distinct trace corresponding to its unique code paths:

```mermaid
flowchart TD
    subgraph Target_Binary ["Zephyr Modbus RTU Target Binary"]
        Parser["modbus_rx() ADU Framing"]
        FC01["handle_fc01(): Read Coils"]
        FC03["handle_fc03(): Read Holding Regs"]
        FC06["handle_fc06(): Write Single Reg"]
    end

    Seed1["Seed 1: FC01 Frame\n(\\x01\\x01\\x00\\x00\\x00\\x08...)"] --> Parser
    Parser -->|Branch 0x01| FC01
    FC01 --> Trace1["Trace T_1 = [Edge 104, Edge 289, Edge 512, ...]"]

    Seed2["Seed 2: FC03 Frame\n(\\x01\\x03\\x00\\x00\\x00\\x02...)"] --> Parser
    Parser -->|Branch 0x03| FC03
    FC03 --> Trace2["Trace T_2 = [Edge 104, Edge 311, Edge 684, ...]"]

    Seed3["Seed 3: FC06 Frame\n(\\x01\\x06\\x00\\x01\\x00\\x03...)"] --> Parser
    Parser -->|Branch 0x06| FC06
    FC06 --> Trace3["Trace T_3 = [Edge 104, Edge 450, Edge 892, ...]"]

    Trace1 --> RNN_DQN["DL Seed Optimizer (RNN + DQN)"]
    Trace2 --> RNN_DQN
    Trace3 --> RNN_DQN

    RNN_DQN --> Q1["Q(Seed 1) = 0.42 (Skip)"]
    RNN_DQN --> Q2["Q(Seed 2) = 0.88 (Fuzz Priority)"]
    RNN_DQN --> Q3["Q(Seed 3) = 0.74 (Fuzz Priority)"]
```

#### Why Seed-Specific Traces are Essential for the DL Seed Optimizer
* Because Seed 1 (FC01) and Seed 2 (FC03) traverse completely different branches, their traces $T_1$ and $T_2$ contain different token sequences.
* The unidirectional GRU encoder ([`models.py#L32-L78`](file:///home/captainalan2/Research/dl_seed_optimizer/models.py#L32-L78)) maps $T_1$ and $T_2$ into **different 128-dimensional latent vectors** $\mathbf{h}_1$ and $\mathbf{h}_2$.
* The DQN MLP head computes distinct Q-values: $Q(T_1) \neq Q(T_2)$.
* This allows the framework to dynamically prioritize seeds that touch complex, bug-prone execution paths while deprioritizing shallow or redundant seeds.

---

### Summary Checklist of All Doubts

| Question | Short Answer | Mathematical / Code Grounding |
| :--- | :--- | :--- |
| **What is Dataset $\mathcal{D}$?** | Experience replay and rollout memory holding transitions $(s, a, r, s', \text{done})$. | RolloutBuffer in [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py) & ReplayBuffer in [`replay_buffer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py) |
| **Does $\mathcal{D}$ contain rewards?** | **Yes.** Essential for PPO advantage $\hat{A}_t$ and DQN Bellman targets $y = r + \gamma \max Q$. | Paper Equations (1), (2), and (3) |
| **How many times is an initial seed fuzzed?** | Hundreds to thousands of mutations per round; tens of thousands across 12-hour queue cycles. | AFL++ `calculate_score()` and `fuzz_one()` loop |
| **How many initial seeds are needed?** | **Minimal (1 canonical seed per target)** for LAVA-M; small protocol set for Zephyr. | Paper Table II; `lava_corpus/LAVA-M/*/fuzzer_input/` |
| **Why UCB if PPO is the scheduler?** | Prevents early operator starvation (exploration bonus) alongside PPO's policy prior. | Alg 1 Line 12; PUCT exploration; MOPT [15] & AFL-RL [10] |
| **What are historical traces?** | Ordered basic-block edge IDs ($e_i \in [1, 65536]$) captured from AFL++'s SHM bitmap. | [`trace_collector.c#L67-L95`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c#L67-L95) |
| **How drawn from initial seeds?** | Captured during AFL++'s startup `perform_dry_run()` when each seed is first executed. | AFL++ dry run $\to$ `afl->fsrv.trace_bits` $\to$ `/dev/shm` |
| **Are traces seed-specific?** | **Yes.** Different inputs trigger different branches, yielding different Q-rankings. | GRU latent embeddings in [`models.py#L32-L78`](file:///home/captainalan2/Research/dl_seed_optimizer/models.py#L32-L78) |


---

## 7. Deep-Dive Clarification: Trace Extraction Mechanisms, Startup Run vs. Forkserver vs. Active Fuzzing, Single-Seed Dynamics, and the Seed Discard Paradox

This section directly answers the follow-up inquiries regarding the origin of execution traces, the distinction between startup runs and active fuzzing, and how the DL Seed Optimizer handles targets with only one initial seed.

---

### Question 10: Is Drawing Traces a Default Mechanism in AFL++ or Did We Need to Write Custom Code for It?

#### Direct Answer:
**AFL++ does NOT extract or export execution traces by default. We had to write dedicated C and Python code to bridge AFL++'s raw bitmap into machine-learning execution traces.**

```
                     HOW TRACE EXTRACTION WAS IMPLEMENTED
                     
┌─────────────────────────────────────────────────────────────────────────────┐
│                       AFL++ Native Core Engine                              │
│   • Instruments branches: cur_loc ^ (prev_loc >> 1)                         │
│   • Logs hits into 64 KB Shared Memory: afl->fsrv.trace_bits                │
│   • [LIMITATION]: Only keeps raw byte counts; does NOT export token lists   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│           OUR CUSTOM MUTATOR C CODE (adaptive-fuzzer/c_mutator/)            │
│   1. mutator.c (afl_custom_queue_get): Intercepts dequeued seed             │
│   2. trace_collector.c (trace_extract_from_bitmap): Scans 64 KB bitmap,     │
│      filters non-zero bytes, and extracts active 16-bit edge IDs            │
│   3. trace_collector.c (trace_flush): Formats & writes binary trace file    │
│      to /dev/shm/afl_dl_traces/<seed_id>.trace                              │
│   4. mutator.c sends MSG_TRACE_SUBMIT IPC message over UNIX domain socket   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│             OUR DL SEED OPTIMIZER (dl_seed_optimizer/dl_daemon.py)          │
│   1. trace_reader.py: Reads raw binary trace file from /dev/shm             │
│   2. tokenizer.py: Encodes edge IDs into vocabulary tokens [1..65536]       │
│   3. models.py (SeedQNetwork): Passes tokenized sequence to GRU RNN + DQN   │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### What AFL++ Does by Default vs. What We Built:
1. **AFL++ Default Behavior**:
   AFL++ compiles targets using Clang (`afl-clang-fast`). At every conditional jump and branch destination, it increments a byte in a shared-memory byte array (`trace_bits[edge_id]++`). AFL++ uses this internally *only* for bitwise novelty detection (`has_new_bits()`). It has **no native facility** to export, format, or stream these branch sequences to external AI models.
2. **Our Custom Code**:
   We implemented:
   - [`trace_collector.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.h) & [`trace_collector.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c): Scans `afl->fsrv.trace_bits`, extracts the active edge indices, and dumps them to `/dev/shm`.
   - [`mutator.c#L159-L195`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L159-L195): Hooks into `afl_custom_queue_get()` to notify the DL daemon via `MSG_TRACE_SUBMIT`.
   - [`tokenizer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tokenizer.py) & [`trace_reader.py`](file:///home/captainalan2/Research/dl_seed_optimizer/trace_reader.py): Parses and tokenizes the trace into PyTorch tensors for the RNN.

---

### Question 11: Startup Run vs. Execution on Forkserver vs. Really Fuzzing a Target—How Do They Differ?

The three terms refer to different conceptual layers of the fuzzing process:

| Term | What It Means | Mutates Inputs? | Purpose |
| :--- | :--- | :---: | :--- |
| **Execution on Forkserver** | **The execution mechanism** used for *all* target runs in AFL++. Instead of slow `execve()` calls, a lightweight forkserver inside the target clones the process in $< 1\text{ ms}$. | N/A (Applies to both) | High-speed process spawning. |
| **Startup Run (`perform_dry_run`)** | **A single calibration run** executed on the target forkserver *before* fuzzing begins, using the **original, unmutated** seed files in `corpus/`. | **NO** | Verifies the target doesn't crash on initial input, measures execution time, and records baseline edge coverage into `trace_bits`. |
| **Really Fuzzing a Target (Active Fuzzing)** | **The continuous fuzzing loop** (`fuzz_one()`), where inputs are **repeatedly mutated** (via PPO) and executed on the forkserver hundreds of times per second. | **YES** | Explores new code paths and discovers crashes/vulnerabilities. |

```
                               TIMELINE OF EXECUTION
                               
 [STARTUP PHASE]                                  [ACTIVE FUZZING PHASE]
 AFL++ Initialization                            Continuous Mutation Loop
          │                                                  │
          ▼                                                  ▼
 perform_dry_run()                                  fuzz_one()
 • Run Target via Forkserver                        • Dequeue seed from queue
 • Input = UNMUTATED base seed                      • Input = MUTATED testcase I'
 • Verify exit code == 0                            • Run Target via Forkserver
 • Target writes to fsrv.trace_bits                 • Target writes to fsrv.trace_bits
          │                                                  │
          ▼                                                  ▼
 Trace T_0 extracted here!                          Reward R_t evaluated here!
 (Saved as baseline trace for seed #0)              (Diffed against baseline bitmap)
```

#### Do the Initial Traces Come from the Startup Run and Forkserver?
**YES.** When AFL++ runs `perform_dry_run()`, it invokes the target binary via the forkserver using the unmutated base seed. The target executes its normal parsing path, setting bytes in `afl->fsrv.trace_bits`. This initial startup run produces the first baseline execution trace ($T_0$).

---

### Question 12: If There Is Only 1 Seed File for a Target, Does the Initial Execution Trace Contain Only the Trace of That 1 Seed? Does 1 Seed File Mean 1 Seed?

#### Direct Answer:
**YES to both questions:**
1. **1 Seed File on Disk = Exactly 1 Seed in AFL++ Queue.**
   If `corpus/lava_base64/` contains only `seed.txt`, AFL++ loads exactly one queue entry: `id:000000,time:0,execs:0,orig:seed.txt`.
2. **At startup, there is ONLY 1 initial execution trace ($T_0$).**
   Because only `seed.txt` was executed during `perform_dry_run()`, only one trace file is generated at startup: `/dev/shm/afl_dl_traces/0.trace`.

#### How Does the Trace Corpus Grow if There Is Only 1 Initial Seed?
```
 Startup:
 └── Queue Entry 0 (id:000000) ──────> Has Trace T_0 (from startup dry-run)

 Active Fuzzing Begins on Seed 0:
 ├── Mutation 1 (bitflip)  ──> Executed ──> No new edges
 ├── Mutation 2 (byte add) ──> Executed ──> New branch discovered!
 │                                         └── AFL++ saves as Queue Entry 1 (id:000001)
 │                                             └── Its execution trace T_1 is now stored!
 └── Mutation 3 (replace)  ──> Executed ──> New branch discovered!
                                           └── AFL++ saves as Queue Entry 2 (id:000002)
                                               └── Its execution trace T_2 is now stored!
```
Within minutes of fuzzing, mutations of Seed 0 uncover new branches. Every time new coverage is found, AFL++ saves that mutant as a new seed (`id:000001`, `id:000002`, ...), each automatically inheriting its own distinctive execution trace.

---

### Question 13: The "Seed Discard Paradox"—Is a Seed Fuzzed Earlier to Draw Traces, and What Happens if the Only Initial Seed Is Discarded?

This is a profound question regarding the cold-start behavior of adaptive fuzzing:
> *"If it is the start of fuzzing, then one seed would be chosen from the queue—will it be fuzzed earlier to draw the execution traces, such that those can be input into the DL seed optimizer to decide to accept or discard? If that initial seed is discarded, then in the instance of only 1 seed file available, there won't be any other seed file to fuzz, isn't it?"*

Let us break this down into its two constituent parts:

#### Part A: Was the Initial Seed Fuzzed Earlier to Draw the Trace?
* **NO, it was NOT fuzzed earlier.**
* Fuzzing implies applying mutations. The initial seed was **never mutated** before being scored.
* Instead, it was **cleanly executed** in its original, uncorrupted form during AFL++'s startup dry-run (`perform_dry_run()`). That single clean execution traversed the binary's basic blocks and left its trace in shared memory.

#### Part B: The "Seed Discard Paradox" (What If the Only Initial Seed Is Discarded?)
If the DL Seed Optimizer were allowed to reject Seed #0 when only Seed #0 exists in the queue, AFL++ would stall with an empty/skipped queue.

Our architecture prevents this through **three distinct fail-safe mechanisms**:

#### Fail-Safe 1: Cold-Start Warmup Guarantee in `dl_daemon.py`
In [`dl_daemon.py#L170-L173`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L170-L173):
```python
# If fewer than 10 samples have been scored, ACCEPT ALL SEEDS UNCONDITIONALLY
if len(self.recent_q_values) < 10:
    return 1
```
* **Mechanism**: The DL daemon tracks how many seed traces it has scored.
* **Guarantee**: When the queue has fewer than 10 scored seeds (which includes the initial cold-start with only 1 seed), **`should_accept()` unconditionally returns `accept = 1`**.
* The initial seed **CANNOT be discarded**. It is guaranteed to be accepted and fuzzed.

#### Fail-Safe 2: $\epsilon$-Greedy Exploration
In [`dl_daemon.py#L161-L163`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L161-L163):
```python
# epsilon-greedy exploration: accept with probability epsilon
if np.random.rand() < self.trainer.epsilon:
    return 1
```
Even after hundreds of seeds are discovered, there is a baseline probability ($\epsilon = 0.10$, decaying to $0.01$) that overrides any low Q-value and forces acceptance, preventing permanent queue lockouts.

#### Fail-Safe 3: AFL++ Cyclic Queue Traversal
In AFL++, skipping a seed in `afl_custom_queue_get()` does **not delete the seed from disk**. It only tells AFL++ to bypass mutating it *for that specific turn*. When AFL++ finishes a queue cycle, it loops back to the start (`queue_cur = queue_top`). However, because of **Fail-Safe 1**, Seed #0 is immediately accepted on its very first attempt, mutations are applied, new edges are uncovered, and the queue rapidly populates with children seeds.

---

### Summary Table of Follow-Up Clarifications

| Question | Direct Answer | Mechanism / Code Reference |
| :--- | :--- | :--- |
| **Is trace drawing a default AFL++ feature?** | **No.** AFL++ only keeps bitmap counts in memory. We wrote custom C and Python code to extract, format, and tokenize traces. | [`trace_collector.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c) & [`tokenizer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tokenizer.py) |
| **Startup Run vs. Forkserver vs. Active Fuzzing?** | **Forkserver** is the fast process-cloning mechanism.<br>**Startup Run** is a 1-time unmutated calibration run.<br>**Active Fuzzing** is the continuous mutation loop. | `perform_dry_run()` (startup) vs. `fuzz_one()` (active) |
| **Does 1 seed file mean 1 seed and 1 trace?** | **Yes.** 1 seed file = Seed #0. At startup, there is exactly 1 seed and 1 initial trace ($T_0$). The trace corpus expands as new mutants discover new edges. | Initial: `id:000000` $\to$ Dynamically expands to `id:000001`, `id:000002`... |
| **Was Seed #0 fuzzed earlier to draw the trace?** | **No.** It was cleanly executed (without mutations) during the startup dry-run. | `perform_dry_run()` executes unmutated input |
| **What if the only initial seed is discarded?** | **It is never discarded.** Cold-start guard forces `accept = 1` for the first 10 seeds, ensuring Seed #0 is fuzzed and spawns children. | [`dl_daemon.py#L170-L173`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L170-L173) |


---

## 8. Deep-Dive Clarification: "Corpus" vs. "AFL++ Queue" in Algorithm 1, The Dual-Evaluation Flow (Lines 5–7 vs. Lines 13–16), and Seed Lifecycle Dynamics

This section provides a rigorous, code-grounded clarification regarding the exact roles of the **Corpus** and the **AFL++ Queue** in **Algorithm 1** of the base paper ([`basePaper.md`](file:///home/captainalan2/Research/basePaper.md)), resolving why the pseudocode distinguishes between evaluating seed $I$ (Lines 5–8) and enqueuing mutant $I'$ (Lines 13–16).

---

### Question 14: What Is the "Corpus" in Algorithm 1 Line 7? Is It Different from the "AFL++ Queue" in Line 15?

#### 8.1 The Core Distinction: Corpus vs. Queue

In fuzzing literature and AFL++ internals, the terms **Corpus** and **Queue** refer to two different architectural layers of testcase management:

```
                            THE AFL++ TESTCASE HIERARCHY
                            
┌─────────────────────────────────────────────────────────────────────────────┐
│                          THE GLOBAL CORPUS                                  │
│   The entire persistent collection of all interesting inputs discovered     │
│   during the campaign that triggered unique program behaviors or faults.    │
│                                                                             │
│   ┌──────────────────────────────────┐  ┌────────────────────────────────┐  │
│   │        ACTIVE QUEUE CORPUS       │  │          CRASH CORPUS          │  │
│   │    (<out>/default/queue/id:*)    │  │   (<out>/default/crashes/id:*) │  │
│   │                                  │  │                                │  │
│   │  • Clean, non-crashing inputs    │  │  • Inputs causing SIGSEGV,     │  │
│   │  • Loaded into in-memory linked  │  │    SIGABRT, or ASAN panics     │  │
│   │    list: afl->queue              │  │  • Preserved for exploit       │  │
│   │  • Eligible for future mutation  │  │    triage & bug forensics      │  │
│   │  • Scored & ranked by DL model   │  │  • NEVER mutated again!        │  │
│   └──────────────────────────────────┘  └────────────────────────────────┘  │
│   ┌──────────────────────────────────┐                                      │
│   │           HANG CORPUS            │                                      │
│   │     (<out>/default/hangs/id:*)   │                                      │
│   │  • Inputs causing exec timeouts  │                                      │
│   └──────────────────────────────────┘                                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

| Dimension | The Corpus (`Store I in corpus`) | The AFL++ Queue (`Enqueue I' in AFL++`) |
| :--- | :--- | :--- |
| **Definition** | The **complete historical archive** of all interesting testcases discovered by the fuzzer. | The **active scheduling pipeline** of parent seeds waiting to undergo mutation. |
| **Storage Location** | Persistent disk storage: `<out>/queue/`, `<out>/crashes/`, `<out>/hangs/`. | In-memory doubly linked list: `struct queue_entry *queue` (`afl->queue`). |
| **Contains Crashes?** | **YES.** Crashing inputs are permanently preserved in the crash corpus for vulnerability triage. | **NO.** Crashing inputs are **never** enqueued for further mutation (mutating a crash is redundant). |
| **Role in Fuzzing** | Evaluation ground-truth: used to measure code coverage growth, bug counts, and training data $\mathcal{D}$. | Operational worklist: AFL++ iterates through it (`queue_cur = queue_cur->next`) to pick seeds for fuzzing. |

---

### Question 15: Why Does Algorithm 1 Have TWO Blocks: Storing Seed $I$ in Corpus (Lines 5–8) and Enqueuing Mutant $I'$ in AFL++ (Lines 13–16)?

To understand why Algorithm 1 is structured this way, let us compare the two blocks side by side:

```text
Algorithm 1: Two Distinct Evaluation Phases
───────────────────────────────────────────────────────────────────────────────
PHASE 1: Seed Selection, Refinement, & Baseline Evaluation (Lines 3–8)
  3: Select seed I from AFL++ queue
  4: Refine I via DL Optimizer using historical trace T
  5: Execute I on target and collect feedback F
  6: if F has new coverage/crash then
  7:     Store I in corpus and dataset D
  8: end if
───────────────────────────────────────────────────────────────────────────────
PHASE 2: Mutation Scheduling, Offspring Generation, & Queueing (Lines 12–16)
  12: Compute UCB values for all mutation strategies
  13: Mutate seed I' <- Mutator(I, argmax_i UCB_i)
  14: if I' yields novel behavior then
  15:     Enqueue I' in AFL++
  16: end if
───────────────────────────────────────────────────────────────────────────────
```

#### 8.2 Why Phase 1 Evaluates Seed $I$ (`Store I in corpus and dataset D`)
1. **The Meaning of "Refine $I$ via DL Optimizer" (Line 4)**:
   In academic fuzzing literature (such as DeepFuzz [11] and NeuFuzz [9], cited in Section II-B of the paper), deep learning optimizers do not merely output a scalar number; they can **refine, slice, normalize, or adjust seed inputs** based on learned grammar or latent patterns.
   - If the DL Optimizer refines or modifies seed $I$ (e.g. trimming unexecuted padding or adjusting a protocol length field), the resulting input is no longer identical to the raw queue file.
   - Therefore, Line 5 executes this refined seed $I$ on the target binary.
   - If that refined seed triggers new basic blocks or crashes (e.g., trimming bypassed a length check), Line 7 preserves $I$ in the permanent **corpus** and logs the transition into learning dataset $\mathcal{D}$.
2. **Baseline Calibration**:
   Even if $I$ is unrefined, executing $I$ establishes the baseline snapshot against which subsequent mutations are diffed.

#### 8.3 Why Phase 2 Evaluates Mutant $I'$ (`Enqueue I' in AFL++`)
1. **Generating the Next Generation of Inputs (Lines 12–13)**:
   The mutation scheduler (PPO / UCB) selects an operator $a_t$ (e.g. byte arithmetic, block deletion, bitflip). The mutator applies $a_t$ to parent seed $I$, producing **mutant $I'$**.
2. **Novel Behavior $\to$ Queue Enqueueing (Lines 14–15)**:
   Mutant $I'$ is executed against the target forkserver.
   - If $I'$ reaches a newly uncovered branch (`has_new_bits() != 0`), it has proven itself to be a high-value input.
   - Line 15 enqueues $I'$ into AFL++'s active queue (`afl->queue`).
   - Why? Because **mutant $I'$ now becomes a parent seed** for future generations! In subsequent queue cycles, AFL++ will pull $I'$ from the queue and mutate it further to penetrate even deeper code paths.

---

### Question 16: How Does This Map to AFL++'s Actual C Implementation?

In the actual implementation of our framework ([`c_mutator/mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c)), AFL++ combines these two conceptual phases into a single, high-performance C pipeline:

```mermaid
sequenceDiagram
    autonumber
    participant Engine as AFL++ Engine (fuzz_one)
    participant CMut as c_mutator (mutator.c)
    participant Target as Target Forkserver
    participant DLDaemon as DL Daemon (dl_daemon.py)
    participant PPODaemon as PPO Daemon (ppo_daemon.py)

    Note over Engine: Seed I dequeued from afl->queue
    Engine->>CMut: afl_custom_queue_get() [Algorithm 1 Lines 3-4]
    CMut->>DLDaemon: MSG_TRACE_SUBMIT (trace of I)
    DLDaemon-->>CMut: MSG_TRACE_SCORE (Q-value, accept=1)
    
    Note over Engine: AFL++ proceeds to mutation stage
    Engine->>CMut: afl_custom_fuzz() [Algorithm 1 Lines 12-13]
    CMut->>PPODaemon: MSG_MUT_REQ (192-D state, deferred reward)
    PPODaemon-->>CMut: MSG_MUT_RESP (scheduled action a_t)
    CMut-->>Engine: Returns mutated testcase I'

    Engine->>Target: Executes mutant I' on Target Binary [Algorithm 1 Line 5 / 14]
    Target-->>Engine: Returns execution feedback (bitmap, exit status)

    alt Case 1: Mutant I' triggered a Crash
        Note over Engine: saved_crashes increases!
        Engine->>Engine: save_if_interesting(): Writes <out>/crashes/id:XXXXXX
        Note over Engine: Stored in CRASH CORPUS (Algorithm 1 Line 7)
    else Case 2: Mutant I' found New Coverage (has_new_bits)
        Note over Engine: New bitmap edges set!
        Engine->>Engine: save_if_interesting(): Writes <out>/queue/id:XXXXXX
        Engine->>Engine: Appends I' to afl->queue [Algorithm 1 Line 15]
        Note over Engine: I' is now in BOTH the Corpus AND the Active Queue!
    end

    Note over CMut, PPODaemon: Next iteration sends real-time reward:
    CMut->>PPODaemon: Transition logged into RolloutBuffer D [Algorithm 1 Line 7]
    CMut->>DLDaemon: MSG_DL_REWARD logged into ReplayBuffer D [Algorithm 1 Line 7]
```

#### The Exact Code Level Steps:
1. **Seed $I$ Selection & DL Scoring**:
   In [`mutator.c#L159-L195`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L159-L195), `afl_custom_queue_get()` extracts the execution trace of seed $I$ from `afl->fsrv.trace_bits` and sends `MSG_TRACE_SUBMIT` to `dl_daemon.py`. If accepted, AFL++ proceeds.
2. **PPO Mutation Scheduling**:
   In [`mutator.c#L197-L245`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L197-L245), `afl_custom_fuzz()` requests a scheduled operator from `ppo_daemon.py` and mutates the buffer into $I'$.
3. **Execution & Automatic Corpus Storage**:
   AFL++ executes $I'$ on the target via `common_fuzz_stuff()`.
   If $I'$ triggered a crash or found new coverage, AFL++'s internal function `save_if_interesting()` executes:
   - **For crashes**: Saves $I'$ into `<out>/crashes/` (adding it to the **crash corpus**).
   - **For new coverage**: Saves $I'$ into `<out>/queue/` (adding it to the **corpus**) AND links it into the active scheduling chain (`afl->queue`).
4. **Dataset $\mathcal{D}$ Storage**:
   On the very next iteration, [`agg_compute_reward()`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L71-L117) calculates the coverage delta and crash flags, transmitting them via `MSG_MUT_REQ` (to PPO) and `MSG_DL_REWARD` (to DL), storing the transition directly into dataset $\mathcal{D}$.

---

### Summary Checklist: Algorithm 1 Entity Relationships

| Entity in Algorithm 1 | Physical Manifestation | Role in the Framework |
| :--- | :--- | :--- |
| **Seed $I$** | Input file drawn from AFL++'s queue (`afl->current_entry`). | The **parent seed** being analyzed by DL and mutated by PPO. |
| **Mutant $I'$** | Buffer produced by applying mutation operator $a_t$ to $I$. | The **child input** executed on the target to discover new paths. |
| **Corpus** | Disk directories: `<out>/queue/`, `<out>/crashes/`, `<out>/hangs/`. | The **permanent historical archive** of all unique behaviors found. |
| **AFL++ Queue** | In-memory linked list: `struct queue_entry *queue`. | The **active worklist** of non-crashing seeds scheduled for mutation. |
| **Dataset $\mathcal{D}$** | Python `RolloutBuffer` (PPO) & `ReplayBuffer` (DQN). | The **learning memory** storing $(s, a, R, s', \text{done})$ to train networks. |

## 9. How the implemented PPO scheduler receives feedback, chooses an operator and learns

Source walkthrough of the checkout on 20 November 2026. The example below follows one connected session. Its numbers are illustrative. The descriptions of code behavior come from inspection of the live entry points, the mock training and evaluation programs, and the C/Python interface.

### Q17. What decision does PPO actually own?

Given a summary of recent execution feedback, PPO chooses **one mutation operator for the next mutation request**. Its externally visible answer is an integer operator ID. AFL++ supplies the input and runs the resulting test case. The C mutator implements the operator and returns the mutated bytes to AFL++. The separate DL seed optimizer handles seed prioritization. The PPO daemon still recognizes a legacy seed-query message, but that branch simply replies with a fixed score of 0.85 and accepts the seed. It performs no learned seed ranking. [Live daemon](ppo_scheduler/ppo_daemon.py) · [C mutator](adaptive-fuzzer/c_mutator/mutator.c)

### Q18. Where does the training data come from if there is no training file?

The campaign launcher starts the PPO daemon. The daemon creates an agent with 14 live actions, starts its background trainer by default, and listens on a UNIX socket. Each mutation request supplies a new observation and feedback from the preceding execution. Python contributes the action it previously chose and the predictions it made at that time. Together these pieces form one training example. This is online interaction data. A full rollout can include repeated states and zero rewards. The earlier table equating the paper's dataset D with the two Python buffers needs this qualification: Algorithm 1 adds productive inputs to D, whereas the live PPO buffer collects consecutive decisions regardless of reward. [Launcher](adaptive-fuzzer/scripts/run_campaign.sh) · [Daemon](ppo_scheduler/ppo_daemon.py) · [Algorithm 1](basePaper.md)

### Q19. What crosses the socket, and in which direction?

| Direction | Contents | Why the receiver needs it |
|---|---|---|
| C → Python, 278 bytes | Message type, previous reward as a float, 16 packed coverage bytes, 64 history floats, one seed-change byte | Python decodes the observation for its next decision and can complete the preceding training example. |
| Python → C, 3 bytes | Message type and one unsigned 16-bit operator ID | C immediately dispatches the selected operation. |

The request has no seed bytes, seed ID, previous-action acknowledgment, or training label naming a “correct” operator. Python keeps its previous decision in memory for that connection. The reply omits the action probabilities and critic prediction because only the learner uses them. If the exchange fails or returns an invalid operator ID, C chooses a random fallback locally. Training attribution therefore relies on the normal successful exchange. [Wire codec](adaptive-fuzzer/ipc_bridge/server_python/socket_server.py) · [Request and fallback](adaptive-fuzzer/c_mutator/mutator.c)

### Q20. What do the 192 numbers in a live observation mean?

The first **128** values describe the latest execution's coverage bitmap. For every occupied bitmap position, C sets the bit for its index modulo 128. Several positions can set the same bit. The result tells the model roughly which regions were active, while discarding their order and exact identities. One detail matters when comparing offline and live feature indices: C packs the low bit first within each byte, while the daemon calls NumPy's default high-bit-first unpacking. For example, C bin 0 appears at Python index 7. The live mapping is consistent across requests. [Coverage fold](adaptive-fuzzer/c_mutator/aggregator.c) · [State decoder](ppo_scheduler/ppo_daemon.py)

The remaining **64** values carry mutation history. After choosing an operator, C multiplies every history entry by 0.95 and adds one to the chosen operator's slot. A high value therefore means frequent recent use. With 14 operators, only the first 14 history slots accumulate use. The remaining 50 stay zero on this path. A 192-element vector from the mock environment has different contents, as Q28 explains. [History update](adaptive-fuzzer/c_mutator/aggregator.c) · [Decay constant](adaptive-fuzzer/c_mutator/aggregator.h)

### Q21. How is reward calculated, and which action earns it?

C computes the default reward as **new bitmap bits + 10 for a newly recorded crash + 1 if any new bitmap bit appeared**. It counts bits present in the latest bitmap that have never been set in the accumulated bitmap of this mutator instance. A changed hit-count byte can expose a new bit at an already occupied location, so the count can differ from a count of distinct new program edges. An increase in AFL++'s saved-crash counter supplies the crash indicator. The folded 128-bit observation and this cumulative reward comparison serve different purposes and use different representations. [Reward calculation](adaptive-fuzzer/c_mutator/aggregator.c)

Suppose request 1 carries state S1, and Python replies with operator 3. C applies it and AFL++ runs the result. Suppose the next snapshot contains two previously unseen bitmap bits and no newly saved crash. Request 2 then carries **reward 3** and state S2. Python selects and sends the next operator, then records **(S1, operator 3, reward 3, S2)** with its saved predictions and the boundary flag. Thus the reward arriving with S2 belongs to the decision made at S1. Request 1 cannot complete an example because this connection has no earlier decision. A final action whose feedback never arrives also has no completed example. [Per-connection request handler](ppo_scheduler/ppo_daemon.py)

### Q22. How do the actor and critic turn that observation into a decision?

The preprocessor checks the raw state, including its shape, finite values and binary coverage. It preserves the coverage bits and standardizes the history values with running means and standard deviations. In training mode it updates those statistics before normalizing. The resulting float tensor has shape **1 × 192** for one decision. The actor and critic each have their own two 256-unit hidden layers with tanh activations. The actor produces 14 logits, which define a categorical distribution over operator IDs. The critic produces one number, V(S), estimating the discounted reward the scheduler expects from this state. [Preprocessor](ppo_scheduler/state_preprocessor.py) · [Networks](ppo_scheduler/networks.py)

During live inference the actor samples from its distribution. The agent also saves the sampled action's log probability and the critic's estimate, both computed without gradients. Sampling allows different decisions on successive visits to the same observed state. The deterministic evaluation path chooses the most probable operator. The paper describes PPO and separately specifies UCB argmax in Algorithm 1. The implemented live selection follows the categorical policy. This distinction underlies PPO-1: replacing sampling with deterministic UCB would also change the probability model used in training. [Action selection](ppo_scheduler/agent.py) · [Daemon call site](ppo_scheduler/ppo_daemon.py) · [Paper](basePaper.md)

### Q23. What exactly is a rollout, and when does training start?

One buffer entry holds the raw state, action, deferred reward, next raw state, action-time value estimate, action-time log probability, and done flag. The live handler sets done on the **preceding** decision when the C snapshot reports a seed switch. This keeps later rewards for another seed from flowing backward across that boundary. A seed switch ends the episode for advantage calculation. The buffer continues collecting across switches until it has **128 completed transitions**. Under uninterrupted successful requests, the first full buffer needs 129 requests because the first only establishes a pending action. [Rollout storage](ppo_scheduler/buffer.py) · [Boundary and submission](ppo_scheduler/ppo_daemon.py)

The handler submits the full buffer to the worker, creates an empty one, and continues answering requests. The worker trains on the submitted rollout and releases it. PPO does not maintain a long-lived random replay memory. If the connection closes with a partial buffer, the handler does not submit it. These lifecycle details explain why the number of trained examples can be smaller than the number of decisions even before considering queue overload. [Live handler and worker](ppo_scheduler/ppo_daemon.py)

### Q24. How does the learner decide whether an operator did better than expected?

The critic gives each action a context-dependent baseline. For step t, the code computes a prediction error equal to the observed reward plus the discounted next value, minus the saved current value. At an episode boundary the next-value term is zero. Within the rollout the next value comes from the next stored prediction. At the final nonterminal step the agent evaluates the last next state with the critic to estimate the reward beyond the buffer. A full buffer by itself does not end an episode. [Bootstrap calculation](ppo_scheduler/agent.py) · [Backward pass through the rollout](ppo_scheduler/buffer.py)

Generalized Advantage Estimation (GAE) works backward through those errors. It adds the next step's advantage weighted by gamma × lambda, with both defaults set to 0.95. A seed boundary cuts that carry term. The raw advantage plus the saved value forms the critic's return target. The code then standardizes the advantages across the rollout for the actor. A positive standardized advantage encourages the chosen action relative to other examples in that rollout. A zero immediate reward alone does not tell us the sign because future rewards and the critic's expectation also enter the calculation. [GAE and normalization](ppo_scheduler/buffer.py) · [Configuration](ppo_scheduler/config.py)

### Q25. What actually changes during a PPO update?

The worker freezes updates to the running normalization statistics and normalizes the stored raw states again. It shuffles the 128 examples, divides them into four minibatches of 32, and repeats this for ten epochs by default. That gives **40 optimizer steps per full rollout**. An epoch here means one pass over those same 128 examples. It is different from a new target execution, a seed episode, or a whole rollout update. Reprocessing raw states also means the historical normalized inputs are not stored verbatim. [Update loop](ppo_scheduler/agent.py)

For each recorded action, the actor computes its probability again. The ratio is the exponential of the new log probability minus the stored old log probability. The PPO objective compares the ratio-weighted advantage with a version using the ratio clipped to 0.8–1.2 and takes the smaller surrogate. This limits the incentive for certain large policy changes without enforcing a hard bound on every probability. The critic minimizes squared error against the return targets. The combined objective adds 0.5 times the critic loss and subtracts 0.01 times mean entropy, rewarding some spread in action probabilities. Backpropagation computes gradients, the code clips their combined norm to 0.5, and separate Adam optimizers update the actor and critic at 0.0003 and 0.001 respectively. Subsequent requests use the shared, updated networks. [Loss functions](ppo_scheduler/losses.py) · [Agent](ppo_scheduler/agent.py) · [Defaults](ppo_scheduler/config.py)

### Q26. How can the daemon answer while training, and what can be lost?

The request handler sends each response before recording the preceding transition. A background thread performs optimization on the same agent. This keeps the request handler from waiting for a complete training update. It also means one rollout can contain decisions made at different stages of training, and the preprocessor's train/evaluation mode belongs to that shared agent. Saved log probabilities still record individual decisions, but a rollout has no single frozen policy version. This is the concern in PPO-5. [Background trainer](ppo_scheduler/ppo_daemon.py) · [Preprocessing during optimization](ppo_scheduler/agent.py)

The worker queue accepts up to four **waiting rollouts**. A full queue causes a warning and a failed submission. The handler still replaces its local buffer, so that rollout is lost. Increasing queue capacity can absorb a short burst while also increasing how old a rollout is when training begins. PPO-6 concerns this producer/consumer mismatch. Source inspection establishes the behavior at capacity. The execution rate at which it occurs depends on the run. [Queue and caller](ppo_scheduler/ppo_daemon.py)

### Q27. What outputs can I inspect after training?

The immediate product is an operator ID. Learning also produces updated weights and four per-update averages: policy loss, value loss, total loss and entropy. The live logger asks for combined_loss, a missing name, and substitutes zero. A printed zero therefore cannot establish convergence. The existing base64 log's entropy fell from 2.6220 to 0.7527, which shows a more concentrated distribution during that run. Operator counts and measured outcomes would be needed to identify the favored actions and judge their usefulness. The fixed epoch loop has no early-stopping criterion. These are three distinct questions behind PPO-7, PPO-8 and PPO-9. [Returned metrics](ppo_scheduler/agent.py) · [Logger](ppo_scheduler/ppo_daemon.py) · [Archived log](adaptive-fuzzer/logs/ppo_daemon_base64.log)

The daemon can restore a supplied checkpoint on startup and save one on orderly shutdown when given a path. Its checkpoint includes network weights, optimizer states, normalizer statistics, dimensions, configuration and the update counter. The standard campaign launcher omits the path. Existing checkpoints containing NumPy normalizer arrays can also encounter restricted-loader compatibility problems. This distinguishes PPO-11 (whether a campaign saves anything) from PPO-10 (whether an existing checkpoint loads). [Checkpoint handling](ppo_scheduler/agent.py) · [Campaign launcher](adaptive-fuzzer/scripts/run_campaign.sh)

### Q28. What does offline training teach, and why can it differ from live training?

The offline driver builds the same agent and rollout machinery, but a mock environment generates data from operator-specific probabilities. Its step call immediately returns the next state, reward and episode flag, so no socket or deferred-reward pairing is needed. The mock uses a rolling hashed coverage window, simulates novelty and crashes, and populates history with usage, success, previous operator and telemetry. Live C uses a single-execution coverage fold, cumulative bitmap novelty for reward, and decaying operator usage. These differences change what particular input positions and rewards mean to the learner. [Mock environment](ppo_scheduler/environment.py) · [Offline driver](ppo_scheduler/train.py) · [Live aggregator](adaptive-fuzzer/c_mutator/aggregator.c)

Offline training runs the optimization synchronously after a full buffer and saves checkpoints every 50 rollouts. The offline CLI defaults to eight actions, while the live daemon constructs a 14-action actor. The loader checks that dimension. Matching it resolves the shape problem in PPO-12 but leaves the feature and reward differences above. The standalone evaluator freezes normalization, loads a checkpoint, chooses actions deterministically and measures outcomes in the mock environment. Its reported reward or coverage describes that simulation. [Training driver](ppo_scheduler/train.py) · [Evaluation driver](ppo_scheduler/evaluate.py) · [Checkpoint validation](ppo_scheduler/agent.py)

### Q29. Which older descriptions would change my understanding of the live system?

| If a document describes… | What the current call path does |
|---|---|
| A batch of future actions cached in C | One request yields one action. The daemon retains a deprecated batch-size argument. The batching sentence above the C mutation hook is stale. |
| Four populated history blocks and a rolling coverage window | Those descriptions fit the mock environment. Live coverage and history are built in C as described in Q20. |
| Learned seed scoring inside the PPO socket handler or synchronized PPO/DL rollouts | The legacy seed-query handler returns a constant. The separate DL daemon has its own data path and training schedule. |
| A fixed paper-defined update after exactly 128 executions | The paper leaves N open. The live code chooses 128 completed transitions per rollout. Deferred feedback, partial buffers and queue drops affect the actual update count. |
| A permanently missing seed boundary or reward computed only against the previous bitmap | The current aggregator captures seed switches and compares coverage with accumulated bits. PPO-2, PPO-3 and PPO-4 describe former defects on the normal connected path. |

For the live behavior, follow the request producer, wire codec, handler and update loop in that order. The older architecture and transition-plan documents provide the design history. The issue register includes both historical findings and proposed changes. [Architecture notes](ppo_scheduler/architecture.md) · [Single-step plan](ppo_scheduler/single_step_ppoTransition_plan.md) · [Issue register](PPOIssues.md) · [Current handler](ppo_scheduler/ppo_daemon.py)

---

## 7. Purpose and Removability of the PPO Mock Environment (`environment.py`, `train.py`, `evaluate.py`, and `tests/`)

### Q30. Why are we using this mock environment—is it strictly for testing purposes?

**Yes — the mock environment exists strictly for isolated development, mathematical verification, and fast unit/regression testing of the PPO learning engine.** It plays **zero role** in live fuzzing campaigns and does **not** teach the agent anything transferable about real target binaries.

Specifically, [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py) (`MockMutationEnvironment`), [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py), [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py), and the [`tests/`](file:///home/captainalan2/Research/ppo_scheduler/tests) suite were built to solve four engineering problems during development:

1. **Decoupling RL Math Bugs from C/AFL++/IPC Plumbing Bugs (Staged Development):**
   - As stated in the module header of [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L2-L9), `MockMutationEnvironment` was built as a *"stand-in for the future AFL++ feedback path"* before hooking Python up to C shared memory and UNIX sockets.
   - A live RL-guided fuzzer has two distinct failure surfaces:
     - **RL & PyTorch math:** Actor/Critic forward passes, `RunningNormalizer` Z-scoring, GAE ($\delta_t, \hat{A}_t$) recursion, clipped surrogate ratios (`0.8`–`1.2`), entropy bonuses, and gradient clipping.
     - **Systems & IPC plumbing:** AFL++ `trace_bits` shared memory, C custom mutator hooks (`libmutator.so`), `SOCK_SEQPACKET` datagrams, 1-step deferred reward pairing, and multi-threaded `BackgroundTrainer` queues.
   - Testing PPO in isolation on synthetic data ensures that if learning stalls during a real campaign, RL math bugs can already be ruled out.

2. **Providing a Known Ground-Truth Oracle to Verify Policy Convergence:**
   - Real binary fuzzing rewards are sparse, noisy, and non-stationary—making it hard to tell in a quick 30-second test whether PPO's gradient updates actually move probability mass toward better operators.
   - In [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L64-L69), each simulated operator has **known, fixed reward probabilities** (`_COVERAGE_PROB`, `_CRASH_PROB`, `_NOVELTY_PROB` — e.g., operator `5` has `0.90` coverage probability and `0.35` novelty probability; operator `3` has an elevated `0.05` crash probability weighted by $\lambda_{\text{crash}} = 10.0$).
   - Running [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py) and [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py) verifies in seconds on CPU that `PPOAgent` shifts its `Categorical` distribution toward higher-yield operators without `NaN` losses or policy collapse.

3. **Sub-Second Deterministic Regression Testing Without AFL++ or Target Binaries:**
   - Running `pytest` on [`ppo_scheduler/tests/`](file:///home/captainalan2/Research/ppo_scheduler/tests) verifies 192-D state validation, tensor shapes, GAE edge cases, optimizer updates, and `ppo_daemon.py` packet handling (`MockConnection` / `MockTrainer` in [`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py)) in milliseconds—without needing `afl-fuzz`, compiled LAVA-M binaries, `/dev/shm`, or live sockets.

4. **Why Mock Training Checkpoints Should NOT Be Used to Warm-Start Live Fuzzing:**
   - **Action dimension mismatch:** `train.py` defaults to `ACTION_DIM = 8`, whereas live [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L225) requires `ACTION_DIM = TOTAL_OPERATORS = 14` (`agent.load()` raises `ValueError` on mismatch).
   - **State feature mismatch:** `MockMutationEnvironment` builds `state[0:128]` from a 100-step rolling MurmurHash3 `CoverageTracker` and populates all 64 continuous slots (`state[128:192]`), whereas the live C mutator ([`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L43-L56)) folds single-execution `trace_bits` via `i % 128` and populates decaying operator usage in `agg->history`.
   - **Arbitrary operator probabilities:** `_COVERAGE_PROB` in `environment.py` is synthetic and bears no relation to real C mutation operators (`OP_BITFLIP_1_1`, `OP_ARITH_8_ADD`, etc.) on real program grammars.

---

### Q31. Can we remove the mock environment files as we move to live training and live fuzzing?

**Yes — for live fuzzing and live online PPO training, the mock environment files are 100% unreferenced at runtime and can be removed without affecting live campaigns at all**, provided you respect the exact import boundaries between **mock-only code**, **live-required shared code**, and **live-code unit tests**.

```mermaid
flowchart LR
    subgraph SAFE_DELETE["1. Safe to Remove (Zero Live Dependency)"]
        E["environment.py<br/>(MockMutationEnvironment)"]
        T["train.py<br/>(Mock CLI Trainer)"]
        EV["evaluate.py<br/>(Mock CLI Evaluator)"]
        TE["tests/test_environment.py"]
        DEAD["state_preprocessor.py lines 50-146<br/>(_murmur3_32, edge_to_bin, CoverageTracker)"]
    end

    subgraph KEEP_TESTS["2. Recommended to Keep (Fast Tests for Live Modules)"]
        TD["tests/test_ppo_daemon.py"]
        TU["tests/test_ppo_update.py"]
        TG["tests/test_gae.py"]
        TB["tests/test_buffer.py"]
        TN["tests/test_networks.py"]
        TS["tests/test_state.py"]
    end

    subgraph REQUIRED_LIVE["3. MUST KEEP (Required by Live Fuzzing)"]
        D["ppo_daemon.py"]
        A["agent.py"]
        N["networks.py"]
        L["losses.py"]
        B["buffer.py"]
        C["config.py"]
        SP["state_preprocessor.py lines 35-44, 152-357<br/>(StatePreprocessor, RunningNormalizer, validate_state)"]
        INIT["__init__.py"]
    end

    T --> E --> DEAD
    EV --> E
    EV --> T
    TE --> E
    TD --> D
    TU & TG & TB & TN & TS --> A & B & N & SP
    D --> A & B & C & SP & N & L & INIT
```

#### 1. What Can Be Removed Safely Right Now (Zero Impact on Live Fuzzing)
Across the entire repository (`/home/captainalan2/Research`), **nothing** in [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py), [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh), [`run_ppo_daemon.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_ppo_daemon.sh), or `dl_seed_optimizer/` imports any of the following:
- [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py) (`MockMutationEnvironment`)
- [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py) (offline mock training script)
- [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py) (offline mock evaluation script; note that `evaluate.py` imports `seed_everything` from `train.py` and `MockMutationEnvironment` from `environment.py`, so all three should be removed together)
- [`tests/test_environment.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_environment.py) (tests only `MockMutationEnvironment`)
- **Dead mock-only helpers inside [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L50-L146):** `_murmur3_32()`, `edge_to_bin()`, and `CoverageTracker` (only imported by `environment.py`).

#### 2. What MUST NOT Be Removed (Required by Live Training in `ppo_daemon.py`)
Live training happens **online inside [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py)** (`handle_client` + `BackgroundTrainer`), which actively imports and executes:
- [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py) — UNIX socket server, 192-D state decoder, 1-step delayed transition collector, and `BackgroundTrainer` worker thread.
- [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py) — `PPOAgent.select_action()`, `PPOAgent.update()`, `save()`, and `load()`.
- [`networks.py`](file:///home/captainalan2/Research/ppo_scheduler/networks.py) — `Actor` and `Critic` neural networks.
- [`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py) — `ppo_policy_loss()`, `value_loss()`, `entropy_loss()`, and `combined_loss()`.
- [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py) — `RolloutBuffer` and GAE advantage calculation.
- [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py) — `PPOConfig` hyperparameter container.
- [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L152-L357) — `StatePreprocessor`, `RunningNormalizer`, `validate_state()`, and slice constants (instantiated automatically by `PPOAgent.__init__` at [`agent.py:57`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L57)).
- [`__init__.py`](file:///home/captainalan2/Research/ppo_scheduler/__init__.py) — Package initializer.

#### 3. What About the Remaining 6 Unit Test Files in `tests/`? (Keep Them!)
Notice that the other six test files—[`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py), [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py), [`test_gae.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_gae.py), [`test_buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_buffer.py), [`test_networks.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_networks.py), and [`test_state.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_state.py)—**do NOT import `environment.py`, `train.py`, or `evaluate.py` at all**.
- Even if you delete `environment.py`, `train.py`, `evaluate.py`, and `test_environment.py`, **all 6 of those unit test files will still run and pass**.
- Keeping those 6 test files is strongly recommended during live-fuzzing development: whenever you adjust PPO hyperparameters, losses, normalization, or IPC framing in `ppo_daemon.py`, they verify in <1 second that no `NaN`s, shape errors, or broken `MSG_MUT_REQ`/`MSG_MUT_RESP` packets were introduced before you commit to a multi-hour AFL++ campaign.

#### 4. Practical Recommendation: Remove vs. Archive

| Action Option | Pros | Cons |
|---|---|---|
| **Option A: Delete `environment.py`, `train.py`, `evaluate.py`, `test_environment.py` (and `CoverageTracker` in `state_preprocessor.py`), while keeping the 6 core/daemon unit tests** | Cleaner production package; eliminates confusion between offline `ACTION_DIM=8` mock scripts and live `ACTION_DIM=14` `ppo_daemon.py`; prevents accidental pre-training on synthetic distributions. | Loses the standalone synthetic convergence benchmark unless restored from Git history. |
| **Option B: Move `environment.py`, `train.py`, `evaluate.py` into a clearly labeled `tests/mock_sim/` folder** | Clearly separates mock simulation from live `ppo_scheduler/` production code while retaining a 5-second synthetic convergence sanity check if `PPOAgent`'s optimizer or network math is ever refactored. | Slight maintenance overhead if `PPOAgent` API signatures change. |
