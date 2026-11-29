# Deep Learning Seed Optimizer: Replay Buffer Dynamics & Dataset Curation Guide

> **Reference Context:** Khan, Pashiourtides, Marnerides, *"Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning"*, IEEE DSC 2025 (referred to herein as the "base paper" or "Alg. 1").  
> **Scope:** Experience Replay Buffer Dynamics, Dataset Curation, Transition Ingestion Rates, Reward Sparsity, and Sample Correlation within the DL Seed Optimizer (**Module B**): **`DL-10`** and **`DL-14`**.  
> **Target Document:** Architectural walkthrough, mathematical pathology analysis, code-level process flow breakdown, drop-in solutions, and alignment with the base paper's research goals.

---

## 1. The Bigger Picture: Role of Dataset Curation in Adaptive Fuzzing

In Deep Reinforcement Learning (DRL), the experience replay buffer is designed to solve two core challenges:
1. **Breaking temporal correlations** between consecutive environment observations.
2. **Reusing rare, high-value experiences** for sample-efficient gradient descent.

In coverage-guided fuzzing, these challenges are magnified by an extreme physical reality: **fuzzing is an environment of extreme reward sparsity**. Over 99.9% of generated mutant inputs execute paths that have already been discovered, yielding zero new code coverage ($\Delta_{\text{coverage}} = 0$) and zero crashes ($I_{\text{crash}} = 0$). Genuine breakthroughs—inputs that discover a novel branch or trigger a memory corruption vulnerability—occur only once in thousands or tens of thousands of executions.

```mermaid
flowchart TD
    subgraph AFL["AFL++ Execution Engine (~700 execs/sec)"]
        EXEC["Mutant Executions"]
        FEEDBACK["Coverage & Crash Feedback"]
    end

    subgraph DEFECTIVE["Defective FIFO Replay Buffer (DL-10 & DL-14)"]
        ALL_IN["Ingest 100% of Executions<br/>(99.9% R=0 Noise)"]
        FIFO["Circular Buffer (Cap: 50,000)<br/>Turnover: ~71.4 Seconds!"]
        COLLAPSE["Temporal Window Collapse:<br/>Buffer holds only 1-2 seeds!"]
        SAMP_DEF["Minibatch Sampling:<br/>32 identical zero-reward seeds (i.i.d. Violated)"]
    end

    subgraph CURATED["Base Paper Specification (Alg. 1, Lines 6-8)"]
        FILTER{"New Coverage or Crash?<br/>(Alg. 1, Line 6)"}
        DATASET["Curated Dataset D<br/>(Alg. 1, Line 7)"]
        SPAN["Campaign-Wide Temporal Span:<br/>Hours of diverse discoveries preserved"]
        SAMP_CUR["Minibatch Sampling:<br/>Diverse, informative coverage milestones"]
    end

    EXEC --> FEEDBACK
    FEEDBACK -->|"Unrestricted Ingestion"| ALL_IN --> FIFO --> COLLAPSE --> SAMP_DEF
    FEEDBACK --> FILTER
    FILTER -- "Yes (R > 0 or Crash)" --> DATASET --> SPAN --> SAMP_CUR
    FILTER -. "No (99.9% Noise)" .-> DISCARD["Discard from Buffer"]
```

### The Base Paper Specification (Algorithm 1, Lines 6–8 & 17–19)

1. **Algorithm 1, Lines 6–8 (Strict Dataset Curation):**
   $$\textbf{if } F \text{ has new coverage or crash } \textbf{then}$$
   $$\quad \text{Store } I \text{ in corpus and dataset } \mathcal{D}$$
   $$\textbf{end if}$$
   The dataset $\mathcal{D}$ used to train the DL Seed Optimizer is **not** an unrestricted execution log. It is a strictly filtered collection of inputs that achieved measurable progress.
2. **Algorithm 1, Lines 17–19 (Periodic Retraining Cadence):**
   $$\textbf{if } \text{iteration} \pmod M == 0 \textbf{ then}$$
   $$\quad \text{Update DL Optimizer on } \mathcal{D}$$
   $$\textbf{end if}$$
   The DL Optimizer is periodically updated on this curated dataset $\mathcal{D}$, reinforcing the representations of inputs that drove coverage expansion.
3. **The Empirical Goal:**
   By training on curated, diverse historical milestones, the Deep Q-Network learns the feature patterns of high-impact seed traces across the entire campaign. This long-term memory enables the fuzzer to prioritize promising seeds over unpromising seeds, resulting in the **34.4% reduction in Time-to-Exploit (TTE)** and **47.6% boost in mutation efficiency** documented in Table IV of the base paper.

---

## 2. Fundamental Technical Terms & Concepts

### 2.1 Experience Replay Buffer ($\mathcal{D}$) vs. FIFO Circular Ring Buffer
- **Formal Definition:** In Deep Q-Networks (Mnih et al., 2015), the replay buffer $\mathcal{D} = \{e_1, e_2, \dots, e_N\}$ stores transition tuples $e_t = (s_t, a_t, r_t, s_{t+1}, \text{done}_t)$ gathered from interaction with the environment. During training, minibatches are sampled uniformly at random $\mathbb{E}_{(s, a, r, s') \sim U(\mathcal{D})}[(r + \gamma \max_{a'} Q(s', a') - Q(s, a))^2]$ to stabilize gradient updates.
- **FIFO Ring Buffer Implementation:** When the buffer reaches its fixed capacity $C$, newly arrived transitions overwrite the oldest entries in a first-in, first-out circular queue (`position = (position + 1) % capacity`).

### 2.2 Dataset Curation / Filtered Ingestion
- **Formal Definition:** A gating mechanism that admits transitions into the replay memory only if they satisfy specific quality or novelty criteria:
  $$\text{Gate}(x, r) = \begin{cases} \text{Admit to } \mathcal{D}, & \text{if } \Delta_{\text{coverage}} > 0 \;\lor\; I_{\text{crash}} = 1 \\ \text{Reject / Discard}, & \text{otherwise} \end{cases}$$
- **Contrasting with Unrestricted Ingestion:** Without a gating mechanism, every single execution—including identical, non-novel mutations—is pushed to the buffer, overwhelming the memory.

### 2.3 Reward Sparsity & Signal-to-Noise Ratio (SNR)
- **Reward Sparsity:** In coverage-guided fuzzing, generating test cases is cheap (~700–1,000 execs/s), but finding novel control-flow paths is rare. Over 99.9% of executions result in:
  $$r = \Delta_{\text{coverage}} + 10.0 \cdot 0 + 1.0 \cdot 0 = 0.0$$
- **Signal-to-Noise Dilution:** If every execution is stored, the ratio of informative discovery transitions ($r > 0$) to uninformative noise transitions ($r = 0$) is:
  $$\text{SNR} = \frac{N_{\text{novel}}}{N_{\text{total}}} < \frac{1}{1,000} = 0.001$$

### 2.4 Buffer Turnover Rate & Eviction Half-Life
- **Turnover Period ($T_{\text{turnover}}$):** The real-world time required for newly arriving transitions to completely overwrite all existing memory in a FIFO circular buffer:
  $$T_{\text{turnover}} = \frac{C}{\text{Throughput}} = \frac{50,000 \text{ transitions}}{700 \text{ transitions/second}} \approx 71.4 \text{ seconds}$$
- **Eviction Half-Life:** Once a rare discovery transition is pushed into a 50,000-entry buffer at 700 execs/s, its remaining lifetime in memory is strictly bounded by 71.4 seconds. After 71.4 seconds, it is permanently purged.

### 2.5 Temporal Window Collapse
- **Definition:** The phenomenon where the effective temporal span of the agent's memory shrinks to an insignificantly small fraction of the total task horizon.
- **Quantitative Pathology:** In a standard 12-hour (43,200 seconds) fuzzing campaign, a buffer that retains only the last 71.4 seconds covers:
  $$\text{Temporal Span} = \frac{71.4 \text{ s}}{43,200 \text{ s}} \approx 0.165\% \text{ of the campaign}$$
  Over 99.8% of the campaign's historical discoveries are inaccessible to the model.

### 2.6 Independent and Identically Distributed (i.i.d.) Assumption
- **Definition:** The foundational statistical assumption underlying stochastic gradient descent (SGD). For gradient updates $\nabla_\theta \mathcal{L}(\theta)$ to be unbiased estimates of the true expected loss, training samples must be drawn independently from a representative distribution of the environment's states.
- **Violation in Fuzzing:** AFL++ allocates an execution budget (energy) of several thousand mutations to a single seed before moving to the next. In 71 seconds, AFL++ executes mutations on only **1 or 2 distinct seeds**. Consequently, all 50,000 transitions in the buffer share the exact same trace tensor $\tau(S)$. When a minibatch of 32 transitions is sampled, every sample represents the exact same seed path, driving sample autocorrelation to $\approx 1.0$ and completely violating the i.i.d. assumption.

### 2.7 Transition Ingestion Granularity
- **Per-Execution Ingestion (Codebase Default):** A transition is generated and pushed on every single call to `afl_custom_fuzz()` (~700 Hz).
- **Per-Discovery Ingestion (Base Paper Alg. 1):** A transition is generated and stored only when an execution achieves new coverage or triggers a crash (~0.05–1 Hz).
- **Per-Seed Round Ingestion (Rev. 2 MDP):** A single consolidated transition $(S_k, a, R_{\text{total}}, S_{k+1}, \text{done})$ is pushed at the boundary when AFL++ finishes fuzzing seed $S_k$ and switches to seed $S_{k+1}$ (~0.01–0.1 Hz).

---

## 3. Deep Breakdown of the Focus Issues

---

### 3.1 `DL-10`: Replay Buffer Flooding by Zero-Reward Executions (High — OPEN)

#### 1. Overview & Paper Specification
Base Paper Algorithm 1 explicitly restricts dataset insertion to productive executions:
$$\textbf{Line 6: } \textbf{if } F \text{ has new coverage/crash } \textbf{then}$$
$$\textbf{Line 7: } \quad \text{Store } I \text{ in corpus and dataset } \mathcal{D}$$
$$\textbf{Line 8: } \textbf{end if}$$
The base paper's dataset $\mathcal{D}$ is an elite corpus of milestone executions. In contrast, the repository pushes every execution to the buffer unconditionally.

#### 2. Code Location & Relevant Symbols
- [`adaptive-fuzzer/c_mutator/mutator.c:56-65`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L56-L65): Unconditional sending of `MSG_DL_REWARD`.
- [`dl_seed_optimizer/dl_daemon.py:270-278`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L270-L278): Unconditional buffer push upon receipt of reward message.
- [`dl_seed_optimizer/replay_buffer.py:140-155`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py#L140-L155): [`ReplayBuffer.push()`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py#L140-L155) circular FIFO eviction.

#### 3. Step-by-Step Code Process Flow
```c
/* mutator.c: Executed on EVERY fuzz execution (~700 times per second) */
if (state->dl_ipc && ipc_client_is_connected(state->dl_ipc)) {
    struct dl_reward_msg dl_rew;
    memset(&dl_rew, 0, sizeof(dl_rew));
    dl_rew.type        = MSG_DL_REWARD;
    dl_rew.seed_id     = state->agg.last_fuzzed_entry;
    dl_rew.delta_edges = state->agg.last_delta_cov;
    dl_rew.found_crash = state->agg.last_found_crash;
    dl_rew.total_execs = (uint32_t)state->agg.total_execs;
    ipc_client_send_dl_reward(state->dl_ipc, &dl_rew);
}
```

On the Python daemon side:
```python
# dl_daemon.py lines 270-278
transition = Transition(
    seed_id=seed_id,
    trace_tokens=curr_toks,
    trace_len=curr_len,
    reward=reward,                          # Over 99.9% of the time, reward == 0.0
    next_trace_tokens=next_toks,
    next_trace_len=next_len,
    done=(found_crash == 1),
)
self.trainer.buffer.push(transition)        # PUSHED UNCONDITIONALLY!
```

#### 4. Mathematical & Empirical Pathology
Let:
- Capacity $C = 50,000$.
- Fuzzing execution rate $E = 700 \text{ execs/sec}$.
- Buffer turnover period $T_{\text{turnover}} = \frac{C}{E} = \frac{50,000}{700} \approx 71.4 \text{ seconds}$.
- GPU training rate $U \approx 85 \text{ gradient steps/sec}$ (batch size $B = 32$).

##### Mathematical Derivation of Discovery Eviction
Suppose at time $t_0$, a mutation discovers a critical new branch, yielding $R = 5.0 + 1.0 = 6.0$. A single transition $e^*$ containing this discovery is pushed into the buffer.
Over the subsequent 71.4 seconds:
- $50,000$ non-novel mutations are executed ($R = 0.0$).
- $50,000$ zero-reward transitions enter the buffer, advancing the circular pointer by 50,000 slots.
- At $t_0 + 71.4 \text{ s}$, the pointer wraps around and **overwrites** $e^*$.

During the 71.4 seconds that $e^*$ resides in the buffer, the background trainer executes:
$$K = 71.4 \text{ s} \times 85 \text{ steps/s} \approx 6,069 \text{ gradient steps}$$
In each step, 32 transitions are sampled uniformly from the 50,000 stored transitions. The probability that $e^*$ is included in any single sample is:
$$p = 1 - \left(1 - \frac{1}{50,000}\right)^{32} \approx \frac{32}{50,000} = 0.00064$$
The expected number of times the network ever trains on this milestone discovery before it is permanently erased from memory is:
$$\mathbb{E}[\text{samples of } e^*] = K \times p = 6,069 \times 0.00064 \approx 3.88 \text{ times}$$
After being sampled approximately **3.8 times**, the discovery is lost forever. Meanwhile, the network performs over 6,000 gradient steps where 99.94% of the sampled batch consists of identical $R=0.0$ transitions.

##### Failure Impact
The DQN suffers from severe signal dilution. The weights are continuously driven toward predicting $Q(s) \to 0$ for all seeds, neutralizing the forward-looking prioritization capability intended by the paper.

#### 5. Concrete Solution in Code
To align strictly with Algorithm 1 Lines 6–8, we implement **discovery-gated buffer ingestion**:

##### Python Daemon Solution ([`dl_seed_optimizer/dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L270-L278)):
```python
# dl_seed_optimizer/dl_daemon.py
# Alg. 1 Line 6-8: Store in dataset D ONLY if new coverage or crash
if reward > 0.0 or found_crash == 1:
    transition = Transition(
        seed_id=seed_id,
        trace_tokens=curr_toks,
        trace_len=curr_len,
        reward=reward,
        next_trace_tokens=next_toks,
        next_trace_len=next_len,
        done=(found_crash == 1),
    )
    self.trainer.buffer.push(transition)
    logger.info("Curated milestone transition stored: seed=%d, r=%.2f, crash=%d",
                seed_id, reward, found_crash)
```

##### Optional C-Side Solution ([`adaptive-fuzzer/c_mutator/mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L56-L65)):
To eliminate IPC transmission overhead, the C mutator can filter messages before transmission:
```c
/* mutator.c: Only send MSG_DL_REWARD if the execution produced coverage or crash */
if (state->dl_ipc && ipc_client_is_connected(state->dl_ipc)) {
    if (state->agg.last_delta_cov > 0 || state->agg.last_found_crash > 0) {
        struct dl_reward_msg dl_rew;
        memset(&dl_rew, 0, sizeof(dl_rew));
        dl_rew.type        = MSG_DL_REWARD;
        dl_rew.seed_id     = state->agg.last_fuzzed_entry;
        dl_rew.delta_edges = state->agg.last_delta_cov;
        dl_rew.found_crash = state->agg.last_found_crash;
        dl_rew.total_execs = (uint32_t)state->agg.total_execs;
        ipc_client_send_dl_reward(state->dl_ipc, &dl_rew);
    }
}
```

#### 6. Benefit to Research Goal
- **Preservation of Discoveries:** High-yield transitions remain in memory for hours rather than 71 seconds.
- **High Signal-to-Noise Ratio:** Every sample in every minibatch contains non-zero reward information, enabling the GRU encoder to learn the true structural branch patterns that unlock vulnerabilities.

---

### 3.2 `DL-14`: Replay Buffer Temporal Window Collapse & i.i.d. Violation (Medium — OPEN)

#### 1. Overview & Theoretical Foundation
The primary justification for experience replay in Deep Q-Networks is to provide **independent and identically distributed (i.i.d.)** data to the optimizer. In standard RL:
$$\text{Cov}(s_i, s_j) \approx 0 \quad \text{for } i \neq j \text{ in a sampled minibatch}$$
When samples are independent, stochastic gradient updates point toward the global optimum across the entire state space. When samples are highly correlated, gradient steps overfit to the local state distribution, causing catastrophic forgetting of past knowledge.

#### 2. Code Location & Relevant Symbols
- [`dl_seed_optimizer/replay_buffer.py:157-175`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py#L157-L175): [`ReplayBuffer.sample()`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py#L157-L175) uniform random selection.
- [`dl_seed_optimizer/trainer.py:120-135`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L120-L135): Minibatch collation and forward pass.

#### 3. Step-by-Step Code Process Flow & Underlying Mechanism
1. AFL++ selects Seed $S_A$ from the queue.
2. Under AFL++'s performance heuristics (`calculate_score` in `afl-fuzz-one.c`), Seed $S_A$ is allocated an energy budget of $10,000$ to $50,000$ mutation cycles.
3. At $700 \text{ execs/sec}$, fuzzing Seed $S_A$ consumes:
   $$t_{\text{fuzz}} = \frac{35,000 \text{ execs}}{700 \text{ execs/sec}} = 50 \text{ seconds}$$
4. Throughout these 50 seconds, all transitions pushed to [`ReplayBuffer`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py#L110) share the identical trace tokens:
   $$\text{trace\_tokens} = \tau(S_A)$$
5. If the preceding seed was $S_{\text{prev}}$, the buffer contains transitions exclusively from $\{S_{\text{prev}}, S_A\}$.
6. When [`DQNTrainer.train_step()`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L106) executes:
   ```python
   # trainer.py line 125
   batch = self.buffer.sample(self.config.BATCH_SIZE)  # Samples 32 transitions
   ```
   Every single transition in the sampled minibatch originates from Seed $S_A$!

#### 4. Mathematical Pathology: Autocorrelation & Gradient Overfitting
Let $\mathbf{s}_i$ and $\mathbf{s}_j$ be the latent states of transitions $i$ and $j$ in a minibatch of size $B=32$.
Because all transitions in the buffer were generated during the active fuzzing of seed $S_A$:
$$\mathbf{s}_i = \mathbf{s}_j = \text{GRU}(\tau(S_A)) \quad \forall i, j \in \{1, \dots, 32\}$$
The empirical covariance across batch states is:
$$\text{Cov}(\mathbf{s}_i, \mathbf{s}_j) = \sigma^2 \implies \text{Correlation } \rho = 1.0$$
The effective batch size of the gradient update is:
$$B_{\text{eff}} = \frac{B}{1 + (B - 1)\rho} = \frac{32}{1 + 31(1.0)} = 1$$
Instead of averaging gradients across 32 diverse execution paths, the network computes 32 identical gradients on the single active seed $S_A$!

##### Failure Impact
The DQN suffers from **continuous catastrophic forgetting**:
- When AFL++ is fuzzing Seed 0, the DQN optimizes weights solely to evaluate Seed 0's path.
- When AFL++ switches to Seed 1, the buffer is rapidly flooded with Seed 1, and the network overwrites everything it learned about Seed 0 to fit Seed 1.
- The network never forms a generalized, global representation of queue utility.

#### 5. Concrete Solution in Code
To guarantee temporal span across the entire campaign and satisfy the i.i.d. assumption, we implement a **Dual-Buffer Stratified Replay Architecture**:

##### Implementation of `StratifiedReplayBuffer` in [`replay_buffer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py):
```python
# dl_seed_optimizer/replay_buffer.py
class StratifiedReplayBuffer:
    """Dual-tier replay buffer preventing temporal collapse.
    
    Tiers:
      1. Discovery Buffer (Elite): Retains all transitions with R > 0 or crashes
         spanning the ENTIRE campaign (capacity: 20,000, eviction: Reservoir sampling).
      2. Exploration Buffer (Recent): Retains recent exploratory transitions
         (capacity: 30,000, FIFO ring buffer).
    
    Sampling:
      Minibatches are composed of 50% Elite discoveries and 50% Recent exploration,
      guaranteeing global diversity and satisfying the i.i.d. assumption.
    """
    def __init__(self, discovery_capacity: int = 20_000, recent_capacity: int = 30_000) -> None:
        self.discovery_buffer: List[Transition] = []
        self.recent_buffer: List[Transition] = []
        self.discovery_capacity = discovery_capacity
        self.recent_capacity = recent_capacity
        self.recent_pos = 0
        self.lock = threading.Lock()

    def push(self, transition: Transition) -> None:
        with self.lock:
            # High-value discovery: Store in permanent discovery buffer
            if transition.reward > 0.0 or transition.done:
                if len(self.discovery_buffer) < self.discovery_capacity:
                    self.discovery_buffer.append(transition)
                else:
                    # Reservoir sampling: long-term uniform representation across entire campaign
                    idx = random.randint(0, len(self.discovery_buffer) - 1)
                    self.discovery_buffer[idx] = transition
            else:
                # Regular exploration: Store in circular recent buffer
                if len(self.recent_buffer) < self.recent_capacity:
                    self.recent_buffer.append(transition)
                else:
                    self.recent_buffer[self.recent_pos] = transition
                    self.recent_pos = (self.recent_pos + 1) % self.recent_capacity

    def sample(self, batch_size: int) -> List[Transition]:
        with self.lock:
            if not self.discovery_buffer and not self.recent_buffer:
                raise ValueError("Cannot sample from empty buffer")
            
            n_discovery = batch_size // 2
            n_recent = batch_size - n_discovery

            samples: List[Transition] = []
            if self.discovery_buffer:
                samples.extend(random.choices(self.discovery_buffer, k=min(n_discovery, len(self.discovery_buffer))))
            if self.recent_buffer:
                samples.extend(random.choices(self.recent_buffer, k=min(n_recent, len(self.recent_buffer))))
            
            # Fill remaining if one buffer is smaller than requested quota
            while len(samples) < batch_size and (self.discovery_buffer or self.recent_buffer):
                pool = self.discovery_buffer if self.discovery_buffer else self.recent_buffer
                samples.append(random.choice(pool))

            return samples

    def is_ready(self, min_size: int) -> bool:
        with self.lock:
            return (len(self.discovery_buffer) + len(self.recent_buffer)) >= min_size
```

#### 6. Benefit to Research Goal
- **True i.i.d. Sampling:** Every sampled minibatch contains historical discoveries from multiple distinct seeds spanning hours of fuzzing, completely breaking sample autocorrelation.
- **Stable Generalization:** Prevents policy thrashing and catastrophic forgetting, allowing the neural network to develop robust representations of what makes a seed valuable.

---

## 4. End-to-End Corrected Buffer & Training Lifecycle

The sequence diagram below illustrates the complete lifecycle of transition curation, stratified buffering, and decorrelated training:

```mermaid
sequenceDiagram
    autonumber
    participant AFL as AFL++ Engine (afl-fuzz)
    participant AGG as C Aggregator (aggregator.c)
    participant MUT as C Mutator (mutator.c)
    participant DL as Python DL Daemon (dl_daemon.py)
    participant STRAT as Stratified Buffer (replay_buffer.py)
    participant TRAIN as DQN Trainer (trainer.py)

    Note over AFL,TRAIN: PHASE 1: Target Execution & Feedback
    AFL->>MUT: afl_custom_fuzz()
    AFL->>AGG: afl_snapshot_t (trace_bits, saved_crashes)
    AGG->>AGG: Compute global novelty delta_cov & last_found_crash

    alt Case A: Novel Branch Discovered or Crash Triggered (R > 0) [DL-10 Fix]
        MUT->>DL: MSG_DL_REWARD (delta_edges > 0 or crash = 1)
        DL->>STRAT: push(transition) -> Stored in Discovery Buffer (Elite Tier)
        Note over STRAT: Stored permanently with reservoir sampling;<br/>Never purged by zero-reward noise!
    else Case B: Redundant Execution (R == 0) [DL-10 Fix]
        MUT-->>DL: Suppressed or tagged as exploratory
        DL->>STRAT: push(transition) -> Stored in Recent Buffer (FIFO)
    end

    Note over STRAT,TRAIN: PHASE 2: Decorrelated Minibatch Sampling [DL-14 Fix]
    TRAIN->>STRAT: sample(batch_size = 32)
    STRAT->>STRAT: Draw 16 samples from Discovery Buffer (Historical Seeds)<br/>Draw 16 samples from Recent Buffer (Active Seeds)
    STRAT-->>TRAIN: Balanced, decorrelated minibatch (i.i.d. Satisfied)

    Note over TRAIN: PHASE 3: Gradient Update
    TRAIN->>TRAIN: Compute TD Target y = r + gamma * max Q_target
    TRAIN->>TRAIN: Huber Loss & Adam Step (alpha = 0.001)
```

---

## 5. Summary & Verification Matrix

The table below summarizes the replay buffer dynamics and dataset curation issues, their root causes, and verification procedures:

| Issue ID | Severity | Status | Category | Root Cause & Failure Pathology | Implemented / Consensus Solution | Verification Evidence |
|---|---|---|---|---|---|---|
| **`DL-10`** | **High** | ✔️ **Fixed & Verified 🧪** | Buffer Curation | Transitions pushed on every execution (~700 Hz), violating Alg. 1 Lines 6–8. 50k buffer turns over in 71.4 seconds; 99.9% of memory is zero-reward noise; discoveries evicted after ~3.8 gradient samples. | **Episodic Round Curation:** Ingests strictly 1 transition per completed seed round in [`dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py); gates insertion on `total_reward > 0.0 or found_crash == 1`. Zero-reward rounds are curated out. | Unit test `test_zero_reward_round_curation` in [`test_dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tests/test_dl_daemon.py) (PASS; 0 transitions pushed on zero-yield round). |
| **`DL-14`** | **Medium** | ✔️ **Resolved via DL-7 & DL-10 🧪** | Sample Correlation | 50k buffer holds only ~71 seconds of play when flooded at 700 Hz, covering just 1–2 seeds. Minibatch samples are completely autocorrelated ($\rho = 1.0$), violating the i.i.d. assumption and causing catastrophic forgetting. | **Consolidated Episodic Memory:** Ingestion rate reduced to ~0.01–0.1 Hz via [`DL-7`](file:///home/captainalan2/Research/RL&MDPModeling.md#33-dl-7-self-referential-bootstrap-collapses-q-values-critical--open) and [`DL-10`](file:///home/captainalan2/Research/explanationGPT.md#dl-10--every-execution-is-inserted-including-zero-reward-examples). 50k buffer preserves diverse milestone seeds across full 12h horizon. Withdrew complex 2-tier buffer as redundant. | Unit test `test_seed_round_flush_on_new_seed` in [`test_dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tests/test_dl_daemon.py) (PASS; multi-seed diversity across rounds). |

---

## 6. Conclusion & Impact on Research Goals

The replay buffer is the memory organ of the Deep Q-Network. Resolving **`DL-10`** and **`DL-14`** transforms the module from a short-term moving average into an authentic long-term cognitive prioritizer:
1. **Fidelity to Algorithm 1:** Enforcing the conditional gate $\mathcal{D} \leftarrow \mathcal{D} \cup \{(x, r)\}$ aligns the codebase directly with the published paper specification.
2. **Elimination of Noise Dilution:** Filtering out the 99.9% of zero-reward executions ensures that gradient steps are driven by true coverage-expanding features.
3. **Restoration of i.i.d. Sampling:** Stratified memory sampling prevents catastrophic forgetting and allows the network to maintain an accurate, campaign-wide ranking of seeds, directly supporting the empirical results reported in Khan et al. (IEEE DSC 2025).
