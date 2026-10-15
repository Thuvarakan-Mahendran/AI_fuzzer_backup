# Training and Update Plan for Adaptive Fuzzing Learning Modules

This document establishes the definitive training and network update plan for the two learning modules—**PPO Mutation Scheduler** (`ppo_scheduler`) and **DL Seed Optimizer** (`dl_seed_optimizer`)—aligned with the IEEE DSN 2025 base paper (*"Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning"*).

---

## 1. Algorithmic Overview & Dual-Module Learning Loop

The framework augments the AFL++ fuzzing loop with two interacting, decoupled AI modules operating across UNIX domain sockets:

```mermaid
flowchart TD
    subgraph AFLpp_Core ["AFL++ Fuzzing Engine & Forkserver"]
        Queue["Seed Queue"] -->|Seed I| CustomQueue["afl_custom_queue_get()"]
        CustomQueue -->|Refined / Accepted Seed| CustomFuzz["afl_custom_fuzz()"]
        CustomFuzz -->|Mutated Seed I'| ExecTarget["Execute on Target / QEMU"]
        ExecTarget -->|Coverage & Crash Feedback F| FeedbackAgg["Feedback Aggregator"]
    end

    subgraph DL_Optimizer ["DL Seed Optimizer (dl_seed_optimizer)"]
        TraceCollector["Execution Trace T"] --> RNN["Unidirectional GRU (128-D)"]
        RNN --> DQN["DQN Head Q(s, a)"]
        DQN -->|Q-Value & Accept/Skip| CustomQueue
        FeedbackAgg -->|MSG_DL_REWARD (r_t)| ReplayBuffer["Experience Replay Buffer D (Cap: 50,000)"]
        ReplayBuffer -->|Mini-batch = 32| DQN_Trainer["DQN Batch Update (lr=0.001, γ=0.95)"]
    end

    subgraph PPO_Scheduler ["PPO Mutation Scheduler (ppo_scheduler)"]
        FeedbackAgg -->|192-D State: 128 cov + 64 hist| PPO_Agent["Actor-Critic π_θ(a|s)"]
        PPO_Agent -->|Operator Action Batch| CustomFuzz
        FeedbackAgg -->|Deferred Reward R_t| RolloutBuffer["Rollout Buffer (N = 128)"]
        RolloutBuffer -->|GAE Advantages & Minibatches = 32| PPO_Trainer["PPO Batch Update (60 epochs convergence)"]
    end
```

### Execution Loop (Base Paper Algorithm 1)

1. **Seed Prioritization & Selection (Lines 3–4)**:
   - AFL++ pulls seed $I$ from its queue.
   - `afl_custom_queue_get()` captures its historical execution trace $T$.
   - The **DL Optimizer** scores $T$ via $Q(s, a)$, accepting high-potential seeds ($Q \ge \text{percentile}$) and skipping unpromising ones.
2. **Action Scheduling (Lines 12–13)**:
   - The **PPO Agent** receives the 192-D state $s$ (128-D bitmap coverage + 64-D mutation history).
   - It outputs an action $a \in \mathcal{A}$ selecting an operator from the AFL++ mutation pool.
3. **Execution & Feedback Aggregation (Lines 5–8)**:
   - Mutated seed $I'$ executes on the target (native or QEMU user-mode for ARM/RISC-V).
   - Execution feedback $F = (\Delta_{\text{coverage}}, \mathbb{I}_{\text{crash}}, \mathbb{I}_{\text{novel}})$ is gathered.
   - Reward $R_t = \Delta_{\text{coverage}} + \lambda_{\text{crash}} \cdot \mathbb{I}_{\text{crash}} + \lambda_{\text{novelty}} \cdot \mathbb{I}_{\text{novel}}$ is computed.
   - If novel behavior is triggered, $I'$ is enqueued in AFL++ and stored in dataset $\mathcal{D}$.
4. **Periodic Policy Update (Lines 9–11)**:
   - `if iteration mod N == 0 then`: Update RL policy $\pi_\theta$ using PPO on rollout dataset $\mathcal{D}$.
5. **Periodic Seed Optimizer Update (Lines 17–19)**:
   - `if iteration mod M == 0 then`: Update DL Optimizer $Q$ on experience replay dataset $\mathcal{D}$.

---

## 2. Network Update Mechanism: Batch Update vs Single Seed Update

### Finding: Both Networks MUST Use Batch Updates

A strict theoretical and algorithmic comparison proves that **neither module can use single-seed updates**:

| Module | Update Type | Mathematical & Algorithmic Rationale (Aligned with Paper) |
| :--- | :--- | :--- |
| **PPO Scheduler** (`ppo_scheduler`) | **Batch Update** ($N=128$ steps, Mini-batch = 32) | • **GAE Advantage Estimation**: PPO relies on Generalized Advantage Estimation $\hat{A}_t = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^V$. Computing $\hat{A}_t$ requires an entire trajectory rollout; it is mathematically undefined for single steps ($N=1$).<br>• **Trust-Region Surrogate Loss**: $L(\theta) = \hat{\mathbb{E}}_t [\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1\pm\epsilon)\hat{A}_t)]$. Updating on single seeds immediately breaks the importance sampling ratio $r_t(\theta) = \frac{\pi_\theta(a_t\|s_t)}{\pi_{\theta_{\text{old}}}(a_t\|s_t)}$, causing catastrophic policy divergence.<br>• **Algorithm 1 Line 9**: Explicitly mandates periodic retraining every $N$ iterations (`iteration mod N == 0`). |
| **DL Seed Optimizer** (`dl_seed_optimizer`) | **Batch Update** (Replay Sample = 32, sync = 1000) | • **Sample Decorrelation**: In fuzzing, successive seeds have almost identical traces. Online single-seed SGD causes severe autocorrelation, leading to gradient oscillations.<br>• **Target Network Stability**: Eq. (3) computes TD target $y = r + \gamma \max_{a'} Q_{\text{target}}(s', a')$. Without an experience replay buffer and frozen target network, neural Q-learning diverges.<br>• **Algorithm 1 Line 17**: Explicitly mandates periodic updating on dataset $\mathcal{D}$ (`iteration mod M == 0`). |

> [!IMPORTANT]
> **Performance Guarantee**:
> In both modules, all batch gradient updates are executed inside **dedicated background worker threads** (`BackgroundTrainer` and `BackgroundDQNWorker`). Inference for AFL++ takes **$< 1\text{ ms}$**, meaning PyTorch backpropagation **never stalls the AFL++ forkserver**.

---

## 3. Base Paper Parameter Specifications

### 3.1 Campaign Duration (Hours)
* **Standard Campaign Length**: **12 Hours** (Figure 4: *"Temporal code coverage growth across 12-hour LAVA-M campaigns"*).
* **Target Throughput**: $\approx \mathbf{200\text{ execs/sec}}$ under QEMU emulation (Section IV-B / Table IV).
* **Total Executions per Campaign**: At 200 cases/sec, a 12-hour campaign executes approximately:
  $$\text{Total Executions} = 200 \times 3600 \times 12 \approx 8,640,000 \text{ test cases}$$
* **Time-to-Exploit (TTE)**: Average TTE is **210 seconds** (3.5 minutes) for the adaptive framework vs **320 seconds** for baseline AFL++ (Section IV-A / Table IV).

### 3.2 Training Epochs & Convergence
* **PPO Convergence Horizon**: **60 Epochs** (Section IV-D & Figure 5: *"the agent converges within 60 epochs, suggesting the policy has stabilized and learned mutation strategies that generalize across diverse fuzzing states"*).
* **Early Stopping**: Applied to prevent overfitting when the clipped surrogate loss plateaus (Section IV-G).
* **PPO Epochs per Rollout**: $K = 10$ gradient epochs over each completed 128-step rollout buffer. Thus, 6 rollout cycles ($\approx 768$ environment steps) achieve the 60 cumulative convergence epochs, providing rapid adaptation within the first few seconds of fuzzing.
* **DQN Convergence & Hyperparameters**:
  * Learning rate: $\alpha = 0.001$ (Section III-B2)
  * Discount factor: $\gamma = 0.95$ (Section III-B2)
  * Experience replay capacity: $50,000$ transitions
  * Mini-batch size: $32$ transitions
  * Target network sync frequency: every $1,000$ gradient steps

### 3.3 State & Reward Formulation
* **PPO State Space $s \in \mathbb{R}^{192}$**:
  * Slices `[0:128]`: 128-D binary coverage bitmap (log-scaled hash buckets).
  * Slices `[128:192]`: 64-D mutation history vector (operator counts, success rates, last operator one-hot).
* **Reward Formula**:
  $$R_t = \Delta_{\text{coverage}} + \lambda_{\text{crash}} \cdot \mathbb{I}_{\text{crash}} + \lambda_{\text{novelty}} \cdot \mathbb{I}_{\text{novel}}$$
  * $\lambda_{\text{crash}} = 10.0$
  * $\lambda_{\text{novelty}} = 1.0$
  * $\Delta_{\text{coverage}} = \text{new edges discovered}$

---

## 4. End-to-End Campaign Execution Plan

To execute fuzzing campaigns aligned with the base paper, the training workflow is organized into four phases:

### Phase 1: Environment & Daemon Initialization
1. Ensure IPC bridge sockets are clean: `/tmp/afl_ai_bridge.sock` and `/tmp/afl_dl_bridge.sock`.
2. Start the PPO mutation scheduler daemon (`ppo_daemon.py`):
   ```bash
   python3 ppo_scheduler/ppo_daemon.py --socket /tmp/afl_ai_bridge.sock &
   ```
3. Start the DL seed optimizer daemon (`dl_daemon.py`):
   ```bash
   python3 dl_seed_optimizer/dl_daemon.py --socket /tmp/afl_dl_bridge.sock &
   ```
4. Verify both daemons are listening and responsive via socket ping.

### Phase 2: AFL++ Fuzzer Launch
1. Export environment variables to bind the custom mutator:
   ```bash
   export AFL_CUSTOM_MUTATOR_LIBRARY="/home/captainalan2/Research/adaptive-fuzzer/c_mutator/libmutator.so"
   export AFL_CUSTOM_MUTATOR_ONLY=1
   export AFL_SKIP_CPUFREQ=1
   export AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1
   ```
2. Launch AFL++ with target-specific seeds and binary:
   ```bash
   # Example: 12-hour campaign on LAVA-M base64
   afl-fuzz -i adaptive-fuzzer/corpus/lava_base64 \
            -o fuzzing_out/campaign_base64 \
            -V 43200 -- \
            adaptive-fuzzer/build/native/fuzzer_base64 -d @@
   ```
   *(Note: `-V 43200` runs the campaign for 43,200 seconds = 12 hours).*

### Phase 3: Online Continuous Learning & Monitoring
During the campaign:
1. **PPO Learning**:
   - Gathers 128-step rollouts continuously.
   - Computes GAE advantages ($\gamma=0.95, \lambda=0.95$).
   - Trains 10 PPO epochs with mini-batch size 32.
   - Monitored via `fuzzer_stats`, `policy_loss`, and `entropy`.
2. **DL Seed Optimization**:
   - Collects traces of newly discovered queue entries.
   - Pushes transitions into the 50,000-capacity replay buffer.
   - Once buffer $\ge 1,000$, trains mini-batches of 32 every 4 incoming transitions.
   - Hard-copies online network to target network every 1,000 steps.

### Phase 4: Campaign Triage & Evaluation
At completion of the 12-hour run:
1. **Triage Crashes**: Deduplicate crashes using GDB and address sanitizers.
2. **Verify Metrics against Base Paper**:
   - **LAVA-M Targets**: Compare ground-truth bug counts (Table II: `base64: 50`, `md5sum: 58`, `uniq: 29`, `who: 1611`).
   - **Zephyr Targets**: Check unique bugs (Modbus: `SIGABRT(6)`, UART: `SIGSEGV(11)`).
   - **Coverage**: Verify $\ge 78.5\%$ on LAVA-M and $\ge 74.5\%$ on Zephyr.
   - **Time-to-Exploit (TTE)**: Verify first bug discovered within target window ($\approx 210\text{s}$).
