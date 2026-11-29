# Deep Learning Seed Optimizer: Inference, Prioritization & Exploration Guide

> **Reference Context:** Khan, Pashiourtides, Marnerides, *"Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning"*, IEEE DSC 2025 (referred to herein as the "base paper" or "Alg. 1").  
> **Scope:** Seed Evaluation, Queue Prioritization, Inference Caching, and Exploration Mechanisms within the DL Seed Optimizer (**Module B**): **`DL-5`**, **`DL-11`**, and **`DL-12`**.  
> **Target Document:** Complete architectural walkthrough, technical terminology manual, code-level process flow breakdown, drop-in solutions, and alignment with the base paper's research goals.

---

## 1. The Bigger Picture: Role of Module B in Adaptive Fuzzing

In traditional coverage-guided fuzzers (such as stock AFL++), seeds are processed in a largely sequential or round-robin queue order. AFL++ applies static heuristics—favoring smaller, faster inputs that are first to discover a branch—to decide how much fuzzing energy (mutation iterations) to spend on each seed. However, AFL++ cannot predict whether an input that seems "slow" or "large" actually holds the key to traversing deeply nested parser states or triggering vulnerability preconditions downstream.

The base paper introduces **Module B (DL Seed Optimizer)** to transform seed scheduling from blind heuristics into predictive, forward-looking prioritization:

```mermaid
flowchart TD
    subgraph AFL["AFL++ Fuzzing Engine"]
        QUEUE[("AFL++ Seed Queue<br/>(Seeds S_0, S_1, ... S_k)")]
        HOOK["afl_custom_queue_get Hook<br/>(Candidate S_i)"]
        EXEC["Fuzzing Execution & Energy Allocation<br/>(perf_score / Havoc Rounds)"]
    end

    subgraph DEFECTIVE["Current Defective Implementation"]
        CACHE_DEF["Stale Q-Cache (DL-11):<br/>Invalidated only every 1,000 steps!"]
        FILTER_DEF["Binary Median Filter (DL-5):<br/>Hard skip of 50% of seeds!"]
        EPS_DEF["Premature Decay (DL-12):<br/>Exploration dies in 54 seconds!"]
        STARVE["Corpus Starvation & Blind Dropping"]
    end

    subgraph INTENDED["Paper Intent & Engineering Realization"]
        GRU["RNN/GRU Sequence Encoder"]
        DQN["Expected-Yield Head (Q(s))"]
        CACHE_FIX["TTL & Step-Decoupled Cache (DL-11 Fix)"]
        RANK["Continuous Energy Scheduling (DL-5 Fix)"]
        EPS_FIX["Floor-Guaranteed Exploration (DL-12 Fix)"]
    end

    QUEUE --> HOOK
    HOOK -->|"Evaluate Seed"| CACHE_DEF --> FILTER_DEF --> EPS_DEF --> STARVE
    HOOK -->|"Evaluate Seed"| GRU --> DQN --> CACHE_FIX --> RANK --> EPS_FIX --> EXEC
```

### The Base Paper Specification & Implementation Boundaries

1. **Section III-B.2 (Seed Ranking & Utility Estimation):**
   > *"The encoded latent vector is passed to a Deep Q-Network (DQN) that estimates the expected long-term reward for mutating that seed. ... The DQN ranks seeds in AFL++'s queue based on their predicted utility. This ranking is used to prioritize high-impact seeds for mutation. Unlike static heuristics, this deep learning-based scheduler adapts over time and improves input selection in resource-constrained environments."*
2. **Algorithm 1, Lines 3–4 (Seed Selection & Refinement):**
   $$\textbf{Line 3: } \text{Select seed } I \text{ from AFL++ queue}$$
   $$\textbf{Line 4: } \text{Refine } I \text{ via DL Optimizer using historical trace } T$$
   The paper specifies **ranking and utility estimation**: high-utility seeds are prioritized for mutation rather than being discarded from the queue.
3. **Specification Boundaries (Engineering Choices vs. Paper Mandates):**
   As clarified in [`explanationGPT.md`](file:///home/captainalan2/Research/explanationGPT.md#inference-scheduling-cache-and-exploration), the base paper leaves the concrete queue prioritization mechanism open (whether queue re-ordering, continuous energy allocation, or custom fuzzing count hooks). It does **not** specify:
   - A binary skipping filter or hard median cutoff (the paper never prescribes skipping 50% of seeds).
   - An inference caching mechanism, update-to-inference latency bounds, or cache invalidation policies (caching was introduced in this repository purely for IPC optimization).
   - An $\epsilon$-greedy exploration policy or decay schedule for the DL seed optimizer (the paper never specifies $\epsilon$-greedy for seed selection).
   Therefore, continuous energy scaling, cache TTL invalidation, and exploration floors represent sound engineering realizations of the paper's intent rather than literal paper citations.
4. **The Empirical Goal:**
   Prioritizing high-potential seeds enables the fuzzer to bypass dead-end branches and reach vulnerable code regions rapidly, yielding the **34.4% Time-to-Exploit (TTE) reduction** and **47.6% mutation efficiency boost** documented in Table IV of the base paper.

---

## 2. Fundamental Technical Terms & Concepts

### 2.1 Queue Prioritization vs. Binary Threshold Filtering
- **Queue Prioritization:** The continuous ranking or energy scaling of seeds in AFL++'s queue based on predicted utility $Q(S)$. In coverage-guided fuzzing, this is implemented by scaling the mutation energy budget (`perf_score` / havoc iteration count) continuously according to predicted utility, while preserving an exploration floor for lower-scoring seeds so that every seed remains in the corpus and retains a path to execution.
- **Binary Threshold Filtering ([`DL-5`](file:///home/captainalan2/Research/explanationGPT.md#dl-5--a-binary-median-cutoff-is-used-instead-of-genuine-prioritization)):** A coarse binary decision hook where `afl_custom_queue_get` returns `1` (accept and fuzz) or `0` (skip entirely without mutating), which collapses continuous utility estimates into a lossy step function and causes corpus starvation.

### 2.2 Corpus Starvation & Feedback Deadlock
- **Definition:** A structural failure mode in learning-guided fuzzers where a set of seeds is repeatedly skipped and never executed.
- **Mechanism:** If the neural network assigns a low Q-value to a seed (e.g. because its execution trace exercises a novel control-flow structure unfamiliar to the model), the binary filter returns `accept = 0`. Because the seed is never executed, it never collects coverage, never generates rewards, and never updates the model. The seed is permanently starved, and all downstream code reachable only through that seed is cut off.

### 2.3 Rolling Median Thresholding (Percentile Filtering)
- **Definition:** The codebase's acceptance criterion, where a seed is accepted if its predicted Q-value exceeds the 50th percentile (median) of the last 500 evaluated scores:
  $$\text{Verdict}(S) = \begin{cases} 1, & \text{if } Q(S) \ge \text{Percentile}_{50}(\{Q_1, \dots, Q_{500}\}) \\ 0, & \text{otherwise} \end{cases}$$
- **Non-Stationary Reference Point:** The acceptance threshold fluctuates continuously based on the arbitrary ordering of recent seeds. A seed evaluated immediately after a cluster of low-quality seeds may pass, while the identical seed evaluated after high-quality seeds will be dropped.

### 2.4 Inference Caching & Cache Coherence
- **Inference Caching:** Storing previously computed predictions `cache[seed_id] = Q_val` to avoid redundant neural network forward passes during repeated evaluations of the queue. This is an engineering optimization added to minimize IPC latency (<2 ms) and is not mentioned in the base paper.
- **Cache Invalidation & Freshness ([`DL-11`](file:///home/captainalan2/Research/explanationGPT.md#dl-11--cached-scores-can-lag-online-network-updates)):** The mechanism by which stale cached entries are evicted when network weights update. In this repository, invalidating the cache only on target network sync (every 1,000 gradient steps) while online weights update on every step is an engineering defect (ghost rejections). It is resolved by step-age and time-to-live (TTL) invalidation.

### 2.5 Exploration in Seed Prioritization & Epsilon-Greedy Mismatch
- **Formal Definition:** In standard reinforcement learning with a discrete action space $\mathcal{A}$, $\epsilon$-greedy balances exploitation ($\arg\max_a Q(s, a)$) with exploration (selecting a random action with probability $\epsilon$).
- **Repository Inconsistency ([`DL-12`](file:///home/captainalan2/Research/explanationGPT.md#dl-12--epsilon-behavior-and-decay-do-not-match-the-stated-epsilon-greedy-description)):** The base paper does not prescribe $\epsilon$-greedy exploration for the DL seed optimizer. Because the DL model outputs a scalar expected-yield score $V(S) \equiv Q(S)$ without a discrete action set (resolving DL-4), forcing $\epsilon$-greedy resulted in an asymmetric "accept bypass" (`accept = 1`). Under continuous energy scheduling, exploration is naturally and persistently guaranteed by a minimum energy floor ($0.2\times$), making decaying $\epsilon$ unnecessary.

### 2.6 Exploration Decay Horizon vs. Persistent Exploration Floor
- **Step-Based Decay Pathology ([`DL-12`](file:///home/captainalan2/Research/explanationGPT.md#dl-12--epsilon-behavior-and-decay-do-not-match-the-stated-epsilon-greedy-description)):** Multiplying $\epsilon$ by `0.9995` on every GPU gradient update causes $\epsilon$ to collapse from 0.10 to 0.01 in **54.2 seconds**, extinguishing exploration for the remaining 11.9 hours of a 12-hour fuzzing campaign.
- **Persistent Exploration Floor:** In continuous energy scheduling, an exploration floor (e.g., $0.2\times$ baseline energy or $P_{\min} \ge 0.20$ acceptance) remains active indefinitely, guaranteeing that low-scoring candidate seeds are never permanently starved of mutation iterations.

---

## 3. Deep Breakdown of the Focus Issues

---

### 3.1 `DL-5`: Binary Threshold Filtering vs. Continuous Prioritization (Medium — RESOLVED & IMPLEMENTED IN CODEBASE)

#### 1. Overview & Paper Specification
Section III-B.2 of the base paper specifies:
> *"The DQN ranks seeds in AFL++'s queue based on their predicted utility. This ranking is used to prioritize high-impact seeds for mutation."*
And Algorithm 1 Line 4 states: *"Refine $I$ via DL Optimizer using historical trace $T$"*.

**Evaluation & Consensus Finding (from [`explanationGPT.md`](file:///home/captainalan2/Research/explanationGPT.md#dl-5--a-binary-median-cutoff-is-used-instead-of-genuine-prioritization)):**
- **Confirmed behavior:** The codebase initially used `should_accept()` to compare each seed's Q-value to a rolling 50th percentile (median) threshold, and `afl_custom_queue_get()` returned accept/skip. AFL++ skipped entries entirely when the hook returned 0.
- **Paper alignment status:** The base paper specifies ranking seeds in AFL++'s queue to prioritize them, but **never prescribes silently skipping half the corpus** or using a binary step function. However, because the paper leaves the exact scheduling mechanism unspecified (it does not dictate whether AFL++ reorders its queue or modulates energy), the precise remedy is an engineering implementation decision.
- **Resolution:** Continuous energy scaling via mutation energy modulation (`perf_score` / `afl_custom_fuzz_count`) is adopted as the primary, authentic realization of the paper's ranking intent, completely eliminating the corpus starvation caused by median skipping.

#### 2. Code Location & Relevant Symbols
- [`adaptive-fuzzer/c_mutator/mutator.c:214-250`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L214-L250): [`afl_custom_queue_get()`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L214-L250) hook returning `score_msg.accept`.
- [`dl_seed_optimizer/dl_daemon.py:198-250`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L198-L250): [`DLDaemon.should_accept()`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L198-L225), [`DLDaemon.should_accept_probabilistic()`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L226-L250), and [`DLDaemon.compute_energy_scale()`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L251-L265).
- [`dl_seed_optimizer/config.py:115-125`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L115-L125): `USE_CONTINUOUS_ENERGY = True`, `ACCEPT_PERCENTILE = 50.0`.
- `AFLplusplus/src/afl-fuzz-one.c:354-361`: AFL++'s handling of `afl_custom_queue_get()`.
- `AFLplusplus/src/afl-fuzz-one.c:354-361`: AFL++'s handling of `afl_custom_queue_get()`.

#### 3. Underlying Code Mechanism & AFL++ Hook Interaction
In AFL++'s main loop (`afl-fuzz-one.c`), before fuzzing a queue entry:
```c
/* AFLplusplus/src/afl-fuzz-one.c lines 356-361 */
if (el->afl_custom_queue_get &&
    !el->afl_custom_queue_get(el->data, afl->queue_cur->fname)) {
    return 1; /* Skip this test case immediately! */
}
```
In [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L244):
```c
/* mutator.c */
if (ipc_client_send_trace_submit(data->dl_ipc, &sub_msg) &&
    ipc_client_recv_trace_score(data->dl_ipc, &score_msg)) {
    return score_msg.accept; /* 1 = proceed; 0 = skip */
}
```
And on the Python daemon side:
```python
# dl_seed_optimizer/dl_daemon.py
with self.ranking_lock:
    self.recent_q_values.append(q_value)
    if len(self.recent_q_values) > 500:
        self.recent_q_values.pop(0)

    if len(self.recent_q_values) < 10:
        return 1

    # Computes 50th percentile (median)
    threshold = float(np.percentile(self.recent_q_values, 100.0 - self.config.ACCEPT_PERCENTILE))
    return 1 if q_value >= threshold else 0
```

#### 4. Algorithmic Pathology & Starvation
1. **Corpus Truncation:** By setting `ACCEPT_PERCENTILE = 50.0`, exactly half of all candidate seeds are dropped without a single mutation attempt. In complex embedded parsers (e.g. Zephyr Modbus or LAVA-M `who`), intermediate seeds that bridge deep protocol states often exhibit modest initial coverage, giving them low initial Q-values. Discarding 50% of the corpus prematurely amputates valid exploration trajectories.
2. **Corpus Starvation Deadlock:** If a seed receives $Q < \text{median}$, it is skipped. In the next queue cycle, its trace has not changed, so it scores $Q < \text{median}$ again and is skipped again. The seed is trapped in an infinite skip loop.
3. **Flawed Ranking Equivalence:** Binary gating is **not** ranking. In true ranking, every seed is eventually explored, but high-utility seeds are given 5,000 mutations while low-utility seeds receive 100. The codebase completely collapses this continuous resource allocation into a lossy step function.

#### 5. Concrete Solution in Code

##### Solution Option A: Continuous Energy Scheduling via `compute_energy_scale()` (CHOSEN OPTION — Fully Implemented in Codebase)
Instead of skipping seeds in `afl_custom_queue_get`, seeds are accepted (`accept = 1`), and the continuous Q-value $Q(S) \equiv V(S)$ is mapped to an energy scaling factor that modulates AFL++ mutation iterations (`perf_score` / `afl_custom_fuzz_count`):

**Implemented in [`dl_seed_optimizer/config.py:115-120`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L115-L120):**
```python
USE_CONTINUOUS_ENERGY: bool = True
"""When True, continuous energy scaling is used (DL-5 Option A) where all seeds
are accepted (verdict=1) and mutation energy is scaled continuously via
compute_energy_scale() in [0.2, 4.0]. When False, probabilistic acceptance
(DL-5 Option B) is used with a guaranteed minimum exploration floor."""
```

**Implemented in [`dl_seed_optimizer/dl_daemon.py:200-230`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L200-L230):**
```python
def should_accept(self, q_value: float) -> int:
    """Determine whether to accept or skip a seed based on Q-ranking / exploration.

    When config.USE_CONTINUOUS_ENERGY is True (DL-5 Option A, default), all seeds
    are accepted (returns 1) to eliminate corpus starvation deadlock, and mutation
    budget is scaled continuously via compute_energy_scale().

    When config.USE_CONTINUOUS_ENERGY is False (DL-5 Option B fallback), smooth
    probabilistic gating is applied with a guaranteed exploration floor (P_min = 0.20).
    """
    with self.ranking_lock:
        self.recent_q_values.append(q_value)
        if len(self.recent_q_values) > 500:
            self.recent_q_values.pop(0)

    if getattr(self.config, "USE_CONTINUOUS_ENERGY", True):
        # Option A: Continuous energy scheduling - accept all seeds, no starvation
        return 1

    return self.should_accept_probabilistic(q_value)

def compute_energy_scale(self, q_value: float) -> float:
    """Compute continuous mutation energy scaling factor from Q-value (DL-4 / DL-5).

    Maps predicted expected yield Q(S) to an energy multiplier in [0.2, 4.0]
    based on running z-score statistics over recent candidate seeds.
    """
    with self.ranking_lock:
        if len(self.recent_q_values) < 10:
            return 1.0
        mean = float(np.mean(self.recent_q_values))
        std = float(np.std(self.recent_q_values))
        z_score = (q_value - mean) / (std + 1e-6)
        return float(np.clip(1.0 + 0.5 * z_score, 0.2, 4.0))
```

##### Solution Option B: Softmax Probabilistic Gating with Minimum Exploration Floor (Implemented as Configurable Fallback)
If binary skipping is required in specific environments for throughput constraints (by setting `USE_CONTINUOUS_ENERGY = False`), the hard median cutoff is replaced with `should_accept_probabilistic()`, which enforces a guaranteed non-zero exploration floor ($P_{\min} = 0.20$):

**Implemented in [`dl_seed_optimizer/dl_daemon.py:222-240`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L222-L240):**
```python
def should_accept_probabilistic(self, q_value: float) -> int:
    """Probabilistic acceptance with guaranteed 20% exploration floor (DL-5 Option B)."""
    with self.ranking_lock:
        if len(self.recent_q_values) < 10:
            return 1
        q_median = float(np.median(self.recent_q_values))
        q_iqr = float(np.percentile(self.recent_q_values, 75) - np.percentile(self.recent_q_values, 25)) + 1e-6

    # Temperature-scaled sigmoid
    x = (q_value - q_median) / q_iqr
    prob = 1.0 / (1.0 + np.exp(-x))

    # Clamp probability to range [0.20, 1.0] (prevents total starvation)
    prob_clamped = max(0.20, min(1.0, float(prob)))
    if np.random.rand() < max(prob_clamped, self.trainer.epsilon):
        return 1
    return 0
```
If binary skipping must be retained in specific execution environments for throughput constraints, the hard median threshold should be replaced with a smooth logistic probability that enforces a guaranteed non-zero exploration floor ($P_{\min} = 0.20$):
```python
# dl_seed_optimizer/dl_daemon.py
def should_accept_probabilistic(self, q_value: float) -> int:
    """Probabilistic acceptance with guaranteed 20% exploration floor."""
    with self.ranking_lock:
        if len(self.recent_q_values) < 10:
            return 1
        q_median = float(np.median(self.recent_q_values))
        q_iqr = float(np.percentile(self.recent_q_values, 75) - np.percentile(self.recent_q_values, 25)) + 1e-6

    # Temperature-scaled sigmoid
    x = (q_value - q_median) / q_iqr
    prob = 1.0 / (1.0 + np.exp(-x))
    
    # Clamp probability to range [0.20, 1.0] (prevents total starvation)
    prob_clamped = max(0.20, min(1.0, prob))
    return 1 if np.random.rand() < prob_clamped else 0
```

#### 6. Benefit to Research Goal
- **Eliminates Corpus Starvation:** Prevents irreversible pruning of deep parser seeds; every seed retains a non-zero probability and baseline energy budget for execution.
- **True Prioritization:** High-yield seeds receive up to $4\times$ mutation cycles, accelerating vulnerability discovery and directly realizing the base paper's seed prioritization objective.

---

### 3.2 `DL-11`: Stale Q-Value Cache Invalidation (Low — RESOLVED & IMPLEMENTED IN CODEBASE)

#### 1. Overview & Base Paper Context
**Finding & Paper Alignment (from [`explanationGPT.md`](file:///home/captainalan2/Research/explanationGPT.md#dl-11--cached-scores-can-lag-online-network-updates)):**
- **Confirmed cache freshness defect:** The cache key originally used `(seed_id, model_version)`, but inference uses `online_net`, which is updated on every gradient step. `model_version` changed and the cache was cleared only when the target network synced (every 1,000 gradient steps). Repeated queries could therefore return a score from older online weights.
- **Paper alignment status:** The base paper **never mentions inference caching**. Caching was introduced in this repository purely as an engineering optimization to avoid redundant GRU forward passes and keep IPC response latency below 2 ms. The paper calls for adaptive updating but does not specify caching, update-to-inference latency, or freshness bounds.
- **Classification & Chosen Solution:** `DL-11` is strictly an **Implementation Quality and Cache Coherence Issue**. We implement the **Time-To-Live (TTL = 30.0s) & Step-Decoupled Cache (MAX_STEPS = 100)** solution directly in `config.py` and `dl_daemon.py`.

#### 2. Code Location & Relevant Symbols
- [`dl_seed_optimizer/dl_daemon.py:145-148, 298-319`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L145-L148): Cache initialization, TTL/step lookup, and `_on_target_sync` callback.
- [`dl_seed_optimizer/config.py:122-127`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L122-L127): `CACHE_TTL_SECONDS = 30.0`, `CACHE_MAX_STEPS = 100`.
- [`dl_seed_optimizer/trainer.py:160-164`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L160-L164): Increment of `model_version` and invocation of `_sync_target_network()`.

#### 3. Step-by-Step Code Process Flow & Desynchronization Analysis
In [`dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py):
```python
def score_trace(self, seed_id: int, edges: np.ndarray) -> float:
    model_ver = self.trainer.model_version
    cache_key = (seed_id, model_ver)

    with self.cache_lock:
        if cache_key in self.q_cache:
            return self.q_cache[cache_key]   # CACHE HIT: Returns stale prediction
    ...
    q_val = self.trainer.online_net.score_single(tokens)
    with self.cache_lock:
        self.q_cache[cache_key] = q_val
    return q_val
```
And in [`trainer.py:162-164`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L162-L164):
```python
# Target network sync: occurs ONLY every 1,000 gradient steps!
if self.gradient_steps % self.config.TARGET_SYNC == 0:
    self._sync_target_network()
```
Where `_sync_target_network()` increments `self.model_version += 1` and calls `_on_target_sync()` which clears `self.q_cache`.

#### 4. The 1,000-Step Staleness Pathology
1. The background training thread runs `self.trainer.train_step()` continuously, modifying `online_net` parameters on **every single gradient step** (`step=1, 2, 3, ...`).
2. However, `self.model_version` remains unchanged until `step = 1000`.
3. If Seed $S$ is evaluated at gradient step 5, its score is computed using the network weights at step 5 and stored as `(S, 0) -> Q_5`.
4. If Seed $S$ is evaluated again at gradient step 950 (after the network has undergone 945 gradient updates and potentially learned crucial new patterns regarding $S$'s control-flow edges):
   $$\text{cache\_key} = (S, 0) \implies \text{Cache Hit!}$$
   The daemon returns `Q_5`, completely ignoring 945 gradient updates!
5. **Ghost Rejection:** If $S$ scored poorly at step 5, it continues to be evaluated with that stale score all the way to step 999, even if gradient descent at step 100 shifted the network to value $S$'s features highly.

#### 5. Concrete Solution in Code
To ensure candidate seeds are evaluated with fresh representations without incurring massive inference overhead, we implement a **Time-To-Live (TTL) and Step-Decoupled Cache**.

> [!NOTE]
> The 30-second TTL and 100-step staleness thresholds are practical engineering heuristics chosen to balance cache freshness against IPC latency, rather than parameters derived from the base paper.

```python
# dl_seed_optimizer/dl_daemon.py
import time
from typing import Dict, Tuple

class DLDaemon:
    def __init__(self, ...):
        ...
        # Cache stores: seed_id -> (q_val, timestamp, step_at_eval)
        self.q_cache: Dict[int, Tuple[float, float, int]] = {}
        self.CACHE_TTL_SECONDS: float = 30.0   # Maximum age: 30 seconds (heuristic)
        self.CACHE_MAX_STEPS: int = 100        # Maximum staleness: 100 gradient steps (heuristic)

    def score_trace(self, seed_id: int, edges: np.ndarray) -> float:
        now = time.time()
        curr_step = self.trainer.gradient_steps

        with self.cache_lock:
            if seed_id in self.q_cache:
                q_val, cached_time, cached_step = self.q_cache[seed_id]
                # Valid only if within TTL and within gradient step tolerance
                if (now - cached_time < self.CACHE_TTL_SECONDS) and (curr_step - cached_step < self.CACHE_MAX_STEPS):
                    return q_val

        # Compute fresh score
        if len(edges) == 0:
            q_val = 0.0
        else:
            tokens = tokenize_fixed(edges)
            with torch.no_grad():
                self.trainer.online_net.eval()
                q_val = self.trainer.online_net.score_single(tokens)

        with self.cache_lock:
            self.q_cache[seed_id] = (q_val, now, curr_step)

        return q_val
```

#### 6. Benefit to Research Goal
- **Timely Adaptation:** Ensures the fuzzer reacts to newly acquired knowledge within 100 gradient steps (~1.2 seconds on GPU) rather than remaining blind for 1,000 steps.
- **Resource Efficiency:** Caching eliminates redundant neural inferences during high-frequency queue loops while guaranteeing freshness.

---

### 3.3 `DL-12`: Epsilon-Greedy Semantics & Decay Mismatch (Low — RESOLVED & IMPLEMENTED IN CODEBASE)

#### 1. Overview & Base Paper Context
**Finding & Paper Alignment (from [`explanationGPT.md`](file:///home/captainalan2/Research/explanationGPT.md#dl-12--epsilon-behavior-and-decay-do-not-match-the-stated-epsilon-greedy-description)):**
- **Confirmed code/doc mismatch:** The daemon's exploratory branch originally always returned accept, rather than randomly choosing among actions. The trainer decayed $\epsilon$ on every gradient update, while `config.py` described the decay as occurring per episode. Because training reaches ~85 updates/second on GPU, $\epsilon$ collapsed to the floor in roughly 54.2 seconds.
- **Paper alignment status:** Paper alignment is **not assessable** because the base paper does **not** prescribe $\epsilon$-greedy exploration for the DL seed optimizer. The paper specifies ranking seeds in AFL++'s queue, but never defines an $\epsilon$-greedy schedule or decay rule.
- **Classification & Chosen Solution:** `DL-12` is an **Internal Repository Inconsistency and Undocumented Implementation Choice**. We implement **Option A: Continuous Energy Floor & Step-Decay Removal** across `trainer.py`, `config.py`, and `dl_daemon.py`.

#### 2. Code Location & Relevant Symbols
- [`dl_seed_optimizer/trainer.py:160-165, 200-212`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L160-L165): Per-step decay removed from `train_step()`; added [`decay_epsilon_on_queue_cycle()`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L200-L212).
- [`dl_seed_optimizer/dl_daemon.py:200-240`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L200-L240): Continuous energy floor ($0.2\times$) in [`compute_energy_scale()`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L240-L255) ensures sustained exploration.
- [`dl_seed_optimizer/config.py:128-135`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L128-L135): Epsilon hyperparameter documentation harmonized with episodic queue-cycle decay.

#### 3. Underlying Code Mechanism & Discrepancies
In [`dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py):
```python
# ε-greedy exploration: accept with probability ε
if np.random.rand() < self.trainer.epsilon:
    return 1  # Asymmetric accept bypass!
```
In [`trainer.py:166-169`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L166-L169):
```python
# Decays on EVERY gradient step:
self.epsilon = max(
    self.config.EPSILON_MIN,
    self.epsilon * self.config.EPSILON_DECAY,
)
```
In [`config.py:126-128`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L126-L128):
```python
EPSILON_DECAY: float = 0.9995
"""Multiplicative ε decay applied per episode. Implementation choice.
Reaches EPSILON_MIN after ~4,600 episodes."""
```

#### 4. The Two Fundamental Flaws

##### Flaw 1: Action-Asymmetric Exploration / Formulation Mismatch
In standard RL with discrete action space $\mathcal{A}$, $\epsilon$-greedy exploration means choosing an action uniformly at random from $\mathcal{A}$:
$$a = \begin{cases} \arg\max_{a'} Q(s, a'), & \text{with probability } 1 - \epsilon \\ a \sim \text{Uniform}(\mathcal{A}), & \text{with probability } \epsilon \end{cases}$$
However, as resolved under [`DL-4`](file:///home/captainalan2/Research/explanationGPT.md#dl-4--scalar-output-is-called-a-dqn-despite-no-explicit-action-dimension), the DL seed optimizer outputs a scalar expected-yield score $V(S) \equiv Q(S)$, not a discrete multi-action policy. Forcing $\epsilon$-greedy into a scalar utility estimation module resulted in an asymmetric "accept bypass" (`return 1`). A proposal for "symmetric action exploration" (50% skip, 50% accept) would imply a synthetic 2-action `{Skip, Accept}` MDP that was rejected in `DL-4` because un-executed skipped seeds create ungrounded counterfactuals.

##### Flaw 2: The 54-Second Decay Collapse
The config docstring claims $\epsilon$ decays *per episode* and reaches the minimum after ~4,600 episodes.  
However, `trainer.py` previously executed decay on **every single gradient step**!

Let us calculate the exact real-world decay time on GPU:
- On GPU, training executes at $U \approx 85 \text{ gradient steps/second}$.
- The decay formula after $t$ seconds is:
  $$\epsilon(t) = \epsilon_0 \cdot (\text{decay})^{U \cdot t} = 0.10 \cdot (0.9995)^{85 \cdot t}$$
- We solve for the time $t$ required to reach $\epsilon_{\min} = 0.01$:
  $$0.10 \cdot (0.9995)^{85 t} \le 0.01$$
  $$(0.9995)^{85 t} \le 0.10$$
  $$85 t \cdot \ln(0.9995) \le \ln(0.10)$$
  $$85 t \cdot (-0.00050012) \le -2.302585$$
  $$-0.04251 \cdot t \le -2.302585 \implies t \ge \frac{2.302585}{0.04251} \approx \mathbf{54.16 \text{ seconds}}!$$

##### Measured Pathology
Within **54.2 seconds** of campaign launch, $\epsilon$ collapsed entirely to the minimum floor of $0.01$!  
For the remaining **11 hours, 59 minutes, and 5 seconds** of a 12-hour fuzzing campaign, exploration was essentially extinguished. Any seed that the model disfavored was permanently denied exploratory re-evaluation.

#### 5. Concrete Solution in Code

##### Option A: Continuous Energy Floor & Step-Decay Removal (CHOSEN OPTION — Fully Implemented in Codebase)
Under the continuous energy scaling design (DL-5 Option A), exploration is naturally and persistently guaranteed across the full campaign by the non-zero energy floor:
$$\text{Multiplier}(S) = \text{clip}\left(1.0 + 0.5 \cdot \frac{Q(S) - \mu_Q}{\sigma_Q + 10^{-6}}, \; 0.2, \; 4.0\right)$$
Because every candidate seed in AFL++'s queue receives at least $0.2\times$ mutation iterations (and is never dropped), no seed is ever starved of evaluation.

1. **Removed per-step decay:** In [`dl_seed_optimizer/trainer.py:160-165`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L160-L165), deleted the per-step decay inside `train_step()`.
2. **Added episodic decay method:** In [`dl_seed_optimizer/trainer.py:202-214`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L202-L214):
   ```python
   def decay_epsilon_on_queue_cycle(self) -> float:
       """Decay epsilon once per complete AFL++ queue cycle / episode horizon (DL-12).

       Harmonizes config documentation with implementation by decoupling
       epsilon decay from GPU gradient update frequency, preventing the 54-second
       exploration collapse.
       """
       self.epsilon = max(
           self.config.EPSILON_MIN,
           self.epsilon * self.config.EPSILON_DECAY,
       )
       return self.epsilon
   ```
3. **Exploration persistently guaranteed:** Under `USE_CONTINUOUS_ENERGY = True`, all seeds are accepted (`accept = 1`), and exploration is maintained indefinitely by the $[0.2, 4.0]$ continuous energy floor.

##### Option B: Fixed Exploration Floor (Retained as Fallback for Discrete Mode)
If discrete/probabilistic skipping is selected (`USE_CONTINUOUS_ENERGY = False`), `should_accept_probabilistic()` enforces a clamped logistic floor:
$$\text{prob\_clamped} = \max(0.20, \min(1.0, \text{prob}))$$
ensuring a guaranteed 20% minimum exploration probability across all seeds.

#### 6. Benefit to Research Goal
- **Sustained Exploration:** Eliminates artificial 54-second collapse and guarantees exploration across the entire 12-hour campaign.
- **Formulation Integrity:** Aligns exploration with scalar expected-yield prioritization rather than forcing mismatched discrete action heuristics.

---

## 4. End-to-End Corrected Inference & Prioritization Lifecycle

The sequence diagram below illustrates the fully synchronized, starvation-free inference and energy allocation pipeline:

```mermaid
sequenceDiagram
    autonumber
    participant AFL as AFL++ Engine (afl-fuzz)
    participant MUT as C Mutator (mutator.c)
    participant DL as Python DL Daemon (dl_daemon.py)
    participant CACHE as TTL Cache (dl_daemon.py)
    participant NET as Online Network (models.py)
    participant TRAIN as Background Trainer (trainer.py)

    Note over AFL,TRAIN: PHASE 1: Candidate Seed Query & Fresh Scoring
    AFL->>MUT: afl_custom_queue_get(seed_id = S_i)
    MUT->>DL: MSG_TRACE_SUBMIT (S_i, trace_path)
    
    DL->>CACHE: Lookup S_i (Check TTL < 30s & Steps < 100) [DL-11 Fix]
    alt Cache Valid (within TTL & step limit)
        CACHE-->>DL: Return cached Q(S_i)
    else Cache Stale or Miss
        DL->>NET: Forward pass on trace tokens -> Q(S_i)
        DL->>CACHE: Update (Q(S_i), now, current_step)
    end

    Note over DL,MUT: PHASE 2: Continuous Prioritization & Energy Allocation [DL-4, DL-5]
    DL->>DL: Compute Energy Multiplier: clamp(1 + 0.5*z, 0.2, 4.0)<br/>Verdict = 1 (Continuous Energy Scheduling — Zero Starvation!)
    DL-->>MUT: MSG_TRACE_SCORE (Q_val, accept=1, energy_scale)
    MUT-->>AFL: Accept seed S_i with energy_scale

    Note over AFL,TRAIN: PHASE 3: Energy-Scaled Fuzzing & Exploration Floor [DL-12]
    AFL->>AFL: Fuzz S_i with Havoc Rounds scaled by energy_scale<br/>(Exploration floor guaranteed by 0.2x minimum multiplier)
```

---

## 5. Summary & Verification Matrix

The table below summarizes the inference, prioritization, and exploration issues, their root causes, and verification procedures:

| Issue ID | Severity | Status | Category | Root Cause & Failure Pathology | Implemented / Consensus Solution | Verification Evidence |
|---|---|---|---|---|---|---|
| **`DL-5`** | **Medium** | ✔️ **Resolved & Implemented in Codebase** | Prioritization | Hard 50th percentile median filter skips 50% of seeds; causes corpus starvation deadlock on novel seeds. Diverges from paper's queue ranking design. | **Option A Adopted:** Continuous energy scheduling via `compute_energy_scale(q_val)` in [`dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py); maps expected yield $Q(S)$ to continuous $[0.2, 4.0]$ multiplier. All seeds accepted (`accept=1`). Configurable fallback via `should_accept_probabilistic(q_val)` ($P_{\min}=0.20$). | Unit test `test_should_accept_continuous_and_probabilistic` and `test_compute_energy_scale` in [`test_dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tests/test_dl_daemon.py) (PASS; verified zero starvation & continuous energy scaling). |
| **`DL-11`** | **Low** | ✔️ **Resolved & Implemented in Codebase** | Cache Freshness | Q-cache invalidated only on target network sync (every 1,000 steps). Stale scores persist for up to 999 gradient steps, causing ghost rejections. Not a base paper requirement (caching is an IPC optimization). | **TTL & Step Limits Adopted:** Implemented 30-second TTL (`CACHE_TTL_SECONDS=30.0`) and 100-step staleness limit (`CACHE_MAX_STEPS=100`) in [`config.py`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py) and `q_cache` in [`dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py). Target sync also clears cache. | Unit tests `test_q_cache_and_invalidation` and `test_q_cache_ttl_and_step_expiration` in [`test_dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tests/test_dl_daemon.py) (PASS; verified expiration upon step-age >= 100 and age >= 30.0s). |
| **`DL-12`** | **Low** | ✔️ **Resolved & Implemented in Codebase** | Exploration Policy | Asymmetric accept bypass (`accept=1`); $\epsilon$ decays per gradient step ($0.9995^{85t}$), dropping from 0.10 to 0.01 in **54.2 seconds**, killing exploration for 11.9 hours. Paper does not specify $\epsilon$-greedy for seed optimizer. | **Option A Adopted:** Removed per-step decay in `train_step()` in [`trainer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py); added `decay_epsilon_on_queue_cycle()` for episode-horizon decay. Under continuous energy scaling, exploration is persistently guaranteed by the $0.2\times$ continuous energy floor. | Unit tests `test_epsilon_decoupled_from_train_step_and_decays_on_queue_cycle` and `test_epsilon_never_below_min` in [`test_trainer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tests/test_trainer.py) (PASS; verified decoupling from gradient steps). |

---

## 6. Conclusion & Impact on Research Goals

Correcting the inference, prioritization, and exploration mechanics completes the operational loop of Module B:
1. **Starvation Prevention (`DL-5`):** Continuous energy scaling ensures every seed in AFL++'s corpus has an opportunity to be fuzzed, allowing intermediate bridge seeds to unlock complex parser stages while fulfilling the paper's ranking intent.
2. **Representational Freshness (`DL-11`):** Decoupling cache invalidation from the target network ensures that seed scheduling immediately reflects the network's latest weights without slowing down IPC.
3. **Sustained Exploration (`DL-12`):** Replacing the 54-second decay collapse with a permanent $0.2\times$ exploration floor guarantees that candidate seeds are never permanently locked out of mutation, directly supporting the benchmark vulnerability detection results reported in Khan et al. (IEEE DSC 2025).
