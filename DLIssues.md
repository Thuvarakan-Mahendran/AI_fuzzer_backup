# Adaptive Fuzzing Framework: Deep Learning Seed Optimizer (`DL*`) Issues & Architecture Review

> **Reference Context:** Khan, Pashiourtides, Marnerides, *"Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning"*, IEEE DSC 2025 (referred to herein as the "base paper" or "Alg. 1").  
> **Evaluation Scope:** All architectural, algorithmic, representation, MDP modeling, replay buffer, and inference issues designated under the `DL*` category (`DL-1` through `DL-14`).  
> **Status Note:** Fully aligned with the consolidated deviation register ([`architecturalIssues.md` §11](file:///home/captainalan2/Research/architecturalIssues.md#L541)) and [`rewardIssues.md`](file:///home/captainalan2/Research/rewardIssues.md). Reward-side issues **DL-8** (crash flag & seed attribution) and **DL-9** (cumulative global coverage signal) have been **✔️ Fixed and verified** in the codebase via C tests (`test_agg`, tests T7 and T8 passing, 8/8) and pytest suites (178/178 passing).  
> **Primary Source Files Audited:**
> - C Side (Extraction, Hooking & Reward): [`adaptive-fuzzer/c_mutator/mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c), [`adaptive-fuzzer/c_mutator/aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c), [`adaptive-fuzzer/c_mutator/aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h), [`adaptive-fuzzer/c_mutator/trace_collector.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c), [`adaptive-fuzzer/c_mutator/trace_collector.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.h), [`adaptive-fuzzer/c_mutator/tests/test_aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/tests/test_aggregator.c)
> - Python Side (DQN & Replay): [`dl_seed_optimizer/dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py), [`dl_seed_optimizer/models.py`](file:///home/captainalan2/Research/dl_seed_optimizer/models.py), [`dl_seed_optimizer/trainer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py), [`dl_seed_optimizer/replay_buffer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py), [`dl_seed_optimizer/reward.py`](file:///home/captainalan2/Research/dl_seed_optimizer/reward.py), [`dl_seed_optimizer/config.py`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py), [`dl_seed_optimizer/tests/test_reward.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tests/test_reward.py)

---

## 1. Executive Summary & Architecture Map

The Deep Learning (DL) Seed Optimizer constitutes **Module B** of the adaptive fuzzing architecture. Its goal in the base paper (Alg. 1, Line 4; §III-B.2) is to analyze the execution trace of each candidate seed using a recurrent neural network (GRU) and estimate its future fuzzing potential ($Q$-value) via Deep Q-Learning (Eq. 3), prioritizing high-yield seeds and filtering out unpromising paths.

```mermaid
flowchart TD
    subgraph AFL_QUEUE["AFL++ Queue & Hook Points"]
        Q_GET["afl_custom_queue_get()<br/>Called when selecting next seed"]
        FSRV["fsrv.trace_bits<br/>64KB SHM Bitmap"]
        TC["trace_collector.c<br/>trace_extract_from_bitmap()"]
        Q_GET --> FSRV
        FSRV --> TC
    end

    subgraph DL_DAEMON["DL Seed Optimizer Daemon (dl_daemon.py)"]
        IPC_IN["MSG_TRACE_SUBMIT (seed_id, trace_path)"]
        TOKEN["Tokenize Trace (1..65536)"]
        SCORE["SeedQNetwork Forward Pass<br/>Embedding -> GRU -> MLP -> Q(s)"]
        VERDICT["Threshold vs Rolling Median (500)<br/>Accept (1) or Skip (0)"]
        
        TC -- "/dev/shm/*.trace" --> IPC_IN
        IPC_IN --> TOKEN
        TOKEN --> SCORE
        SCORE --> VERDICT
        VERDICT -- "MSG_TRACE_SCORE" --> Q_GET
    end

    subgraph DL_TRAINING["Off-Policy DQN Training Loop (trainer.py)"]
        REW_IN["MSG_DL_REWARD (every execution)<br/>[✔️ DL-8 & DL-9 Fixed: Real Seed ID, Real Crash, Global Cov]"]
        R_BUF["ReplayBuffer (Capacity: 50,000)"]
        WORKER["Background DQN Worker<br/>Huber Loss on TD Error"]
        TARGET_NET["Target Network (Sync every 1,000 steps)"]
        
        REW_IN --> R_BUF
        R_BUF --> WORKER
        TARGET_NET --> WORKER
        WORKER --> SCORE
    end
```

### Comprehensive `DL*` Issue Register

The 14 issues of Module B are summarized below. Following the C mutator refactoring documented in [`architecturalIssues.md` §11](file:///home/captainalan2/Research/architecturalIssues.md#L541), **`DL-8` and `DL-9` are verified as FIXED**:

| Issue ID | Severity | Status | Category | Root Cause Summary | Impact on Reproducing Base Paper |
|---|---|---|---|---|---|
| **`DL-1`** | **High** | **Open** | Representation | Traces are extracted by scanning bitmap indices $0 \dots 65535$ in numerical order | GRU receives a sorted list of edge IDs, not true temporal control-flow sequence |
| **`DL-2`** | **Medium** | **Open** | Representation | Input tokens contain only edge indices; hit-count buckets and fault flags omitted | Diverges from paper §III-B.2 ("temporal dependencies in coverage and fault feedback") |
| **`DL-3`** | **Critical** 🧪 | **Open** | Provenance | `afl_custom_queue_get` runs *before* the candidate seed executes | The "trace" sent to the DL model is the *previous seed's final mutant*, not the candidate's path |
| **`DL-4`** | **Medium** | **Open** | MDP Modeling | Single-output network without action dimension; Bellman target is $r + \gamma Q(s')$ | Deviates from standard Q-learning Eq. 3 ($Q(s, a) \leftarrow Q + \alpha [r + \gamma \max_{a'} Q' - Q]$) |
| **`DL-5`** | **Medium** | **Open** | Prioritization | Filtering via rolling 500-sample median threshold rather than queue re-ordering | Approximates queue ranking with binary accept/skip; skips can starve corpus exploration |
| **`DL-6`** | **Medium** | **Open** | Cadence | Alg. 1 Line 17 specifies updating "every $M$ iterations", but no $M$ is implemented | DQN is compute-starved on GPU (~0.12 gradient steps per transition) and decoupled from campaign progress |
| **`DL-7`** | **Critical** | **Open** | MDP Modeling | Same-seed transitions default to `next_id = seed_id` ($s' \equiv s$) | Self-referential bootstrap collapses Q-values to immediate reward scalar $r / (1 - \gamma)$ |
| **`DL-8`** | **Critical** 🧪 | ✔️ **Fixed** 🧪 | Feedback | `found_crash` was always 0 and `seed_id` misattributed due to `REW-4` | **Resolved:** Atomic state decoupling in `aggregator.c` preserves `last_fuzzed_entry` and `last_found_crash` (Verified by unit test T8) |
| **`DL-9`** | **High** 🧪 | ✔️ **Fixed** 🧪 | Reward Quality | `delta_edges` carried the noisy `REW-2` neighbor diff signal | **Resolved:** `global_bitmap` in `aggregator.c` provides cumulative coverage delta; `reward.py` defaults to raw Paper Eq. 1 (Verified by unit test T7) |
| **`DL-10`** | **High** | **Open** | Buffer Curation | Transitions pushed on every execution, violating Alg. 1 Line 6–8 (interesting inputs only) | 50k buffer holds only ~70 seconds; rare high-yield discovery transitions ejected within 1 minute |
| **`DL-11`** | **Low** | **Open** | Inference Cache | Q-score cache invalidated only on target sync (1,000 steps) while online net updates every step | Evaluates candidate seeds against stale weights up to 1,000 gradient steps behind |
| **`DL-12`** | **Low** | **Open** | Exploration | $\epsilon$-greedy means "accept anyway" and decays per gradient step instead of per episode | Confuses random seed acceptance with exploratory action selection |
| **`DL-13`** | **Critical** 🧪 | **Open** | Robustness | Empty traces (`trace_len = 0`) pushed to replay buffer | PyTorch `pack_padded_sequence` raises unhandled `RuntimeError`, crashing ~3% of training steps |
| **`DL-14`** | **Medium** | **Open** | Correlation | Replay buffer temporal span is ~70 seconds at 700 execs/s | Minibatches sample almost exclusively from the 1 or 2 currently active seeds; violates i.i.d. assumption |

---

## 2. Deep Technical Breakdown of All Fourteen Issues

---

### 2.1 Trace Extraction & Provenance (`DL-1`, `DL-2`, `DL-3`, `DL-13`)

#### `DL-3`: Trace Provenance / Whose Trace Is Being Scored? (Critical 🧪 — OPEN)
- **Code Location:** [`adaptive-fuzzer/c_mutator/mutator.c:160-171`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L160-L171)
- **AFL++ Hook Call:** `AFLplusplus/src/afl-fuzz-one.c:350-361`

```c
/* mutator.c: afl_custom_queue_get() */
uint32_t seed_id = data->afl->current_entry;
trace_begin(&data->trace_buf, seed_id);

if (data->afl->fsrv.trace_bits) {
    size_t map_sz = data->afl->fsrv.map_size ? ... : AFL_BITMAP_BYTES;
    trace_extract_from_bitmap(&data->trace_buf, data->afl->fsrv.trace_bits, map_sz);
}
```

##### Underlying Mechanism & Bug Manifestation
In AFL++, `afl_custom_queue_get` is called at the very top of `fuzz_one_original(afl_state_t *afl)` **before the candidate seed is executed**.  
At the moment AFL++ enters `afl_custom_queue_get`:
1. `data->afl->fsrv.trace_bits` still holds the coverage bitmap from **the previous execution**!
2. That previous execution was typically the final mutant of the *preceding seed* or an internal calibration run.
3. The candidate seed `seed_id` has not yet been passed to the target binary!

##### Measured Pathology
The DL daemon scores the candidate seed based on the **previous seed's execution path**, not its own!  
- A high-quality candidate seed reaching deep parser logic is rejected if the previous seed had low coverage.
- A redundant seed is accepted if the previous seed happened to hit an interesting branch.
- This invalidates the entire premise of learned seed prioritization.

---

#### `DL-1`: Trace Ordering — Bitmap Index vs Temporal Execution Sequence (High — OPEN)
- **Code Location:** [`adaptive-fuzzer/c_mutator/trace_collector.c:67-82`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c#L67-L82)

```c
/* trace_collector.c: trace_extract_from_bitmap() */
uint32_t added = 0;
for (size_t i = 0; i < bitmap_size; i++) {
    if (trace_bits[i]) {
        trace_append_edge(buf, (uint16_t)(i & 0xFFFF));
        added++;
    }
}
return added;
```

##### Underlying Mechanism
AFL++'s `trace_bits` is a 64KB array where index $i$ corresponds to an edge hash computed by compiler instrumentation (`cur_loc ^ (prev_loc >> 1)`).  
`trace_extract_from_bitmap()` iterates through `i` from 0 to 65,535. If byte `i` is non-zero, it appends `i` to the trace buffer.  
Consequently, the token sequence fed into the GRU is **strictly sorted in ascending numerical order of edge hashes**:
$$\tau = (e_{(1)}, e_{(2)}, \dots, e_{(L)}) \quad \text{where } e_{(1)} < e_{(2)} < \dots < e_{(L)}$$

##### Pathology vs Base Paper
The paper explicitly states (§III-B.2):
> *"The Deep Learning Seed Optimizer uses an RNN over the execution trace to capture temporal and sequential dependencies..."*

A sorted sequence contains **zero temporal information**. The GRU cannot learn basic block transitions, loops, or branch sequences because the order is dictated entirely by memory layout and hash values. The network is essentially being used as a bag-of-words model through an unnecessarily expensive recurrent architecture.

---

#### `DL-2`: Trace Content Missing Hit Counts & Fault Feedback (Medium — OPEN)
- **Paper Specification:** §III-B.2 states that the trace representation encodes *"coverage and fault feedback"*.
- **Code Location:** [`adaptive-fuzzer/c_mutator/trace_collector.c:76-78`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c#L76-L78) and [`dl_seed_optimizer/tokenizer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tokenizer.py).

##### Underlying Mechanism
AFL++ bitmaps record hit counts for each edge in logarithmic buckets (`1, 2, 3, 4..7, 8..15, 16..31, 32..127, 128..255`).  
In `trace_collector.c`:
- The hit count byte `trace_bits[i]` is evaluated only as a boolean (`if (trace_bits[i])`).
- The count value is completely discarded; only the edge index `i` is stored.
- No crash or hang status flags are included in the trace tokens.

---

#### `DL-13`: Zero-Length Trace Poisoning Crash (Critical 🧪 — OPEN)
- **Code Location:** [`dl_seed_optimizer/models.py:115-120`](file:///home/captainalan2/Research/dl_seed_optimizer/models.py#L115-L120) and [`dl_seed_optimizer/dl_daemon.py:230`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L230)

```python
# models.py: SeedEncoder.forward()
packed = nn.utils.rnn.pack_padded_sequence(
    embedded,
    lengths.cpu(),
    batch_first=True,
    enforce_sorted=False,
)
```

##### Underlying Mechanism & Bug Manifestation
If a seed fails to execute, hits an early exit, or produces an unreadable trace file:
1. `dl_daemon.py:230` creates `tokens = torch.zeros(0)` and stores `trace_len = 0`.
2. This transition is pushed into the `ReplayBuffer` with `trace_len = 0`.
3. During background training, `ReplayBuffer.sample(batch_size=32)` randomly samples transitions.
4. When a batch contains a sample with `length = 0`, PyTorch's C++ RNN kernel throws:
   `RuntimeError: 'lengths' argument to pack_padded_sequence should not be greater than 0, but got 0`

##### Measured Pathology
Physical testing in [`architecturalIssues.md:611`](file:///home/captainalan2/Research/architecturalIssues.md#L611) showed that a single zero-length trace transition in a 1,000-entry buffer causes **approximately 3% of all gradient training steps to crash with an unhandled exception**, halting the background trainer thread until the ring buffer wraps around.

---

### 2.2 Reinforcement Learning & MDP Modeling (`DL-4`, `DL-7`, `DL-8`, `DL-9`)

#### `DL-8`: Crash Flag Always 0 & Seed Misattribution (Critical — ✔️ FIXED)
- **Original Code Defect:** [`adaptive-fuzzer/c_mutator/mutator.c:61-64`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L61-L64) originally read `prev_crashes` and `prev_entry` *after* `agg_compute_reward()` had already overwritten them (`REW-4`). This caused `(snap.saved_crashes > prev_crashes)` to evaluate `X > X == 0` permanently and misattributed rewards at seed switches.
- **Implemented Fix in `aggregator.c` and `mutator.c`:**
  1. In [`aggregator.c:78-81`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L78-L81), state differences are evaluated atomically *before* updating baseline records:
     ```c
     uint8_t crash_occurred = (snap && snap->saved_crashes > agg->prev_crashes) ? 1u : 0u;
     uint8_t entry_changed  = (snap && snap->current_entry != agg->prev_entry) ? 1u : 0u;
     uint32_t fuzzed_entry  = (agg->total_execs == 0 && snap) ? snap->current_entry : agg->prev_entry;

     agg->last_found_crash   = crash_occurred;
     agg->last_entry_changed = entry_changed;
     agg->last_fuzzed_entry  = fuzzed_entry;
     ```
  2. In [`mutator.c:61-63`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L61-L63), the reward message correctly uses these captured variables:
     ```c
     dl_rew.seed_id     = state->agg.last_fuzzed_entry;  /* Correct seed that actually ran */
     dl_rew.delta_edges = state->agg.last_delta_cov;
     dl_rew.found_crash = state->agg.last_found_crash;   /* 1 on crash, not 0! */
     ```
- **Current Status:** **Resolved & Verified 🧪.** Unit test T8 (`test_rew4_state_decoupling` in `test_aggregator.c`) verifies that `last_found_crash == 1` fires on crashes, `last_fuzzed_entry` attributes correctly during seed transitions, and `queue_cur_changed == 1` enables episode termination (`done=True`).

---

#### `DL-9`: DQN Trains on Corrupted `REW-2` Signal (High — ✔️ FIXED)
- **Original Code Defect:** `aggregator.c` originally diffed `cur_trace_bits & ~prev_bitmap`, where `prev_bitmap` was the immediately preceding mutant. The DL module was rewarded for path toggling between consecutive mutants rather than genuine global coverage novelty.
- **Implemented Fix in `aggregator.c` and `reward.py`:**
  1. In [`aggregator.c:83-103`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L83-L103), `delta_cov` is computed against `global_bitmap` (a persistent 64KB bitwise-OR tracking all unique campaign edges):
     ```c
     uint64_t novel = cur_word & (~global64[i]);
     if (novel) {
         delta_cov += (uint32_t)__builtin_popcountll(novel);
         global64[i] |= novel; /* Incorporate newly discovered global edges */
     }
     agg->last_delta_cov = delta_cov;
     ```
  2. In [`dl_seed_optimizer/reward.py:27-78`](file:///home/captainalan2/Research/dl_seed_optimizer/reward.py#L27-L78), time decay is disabled by default (`USE_TIME_DECAY = False`), computing raw $\Delta_{\text{coverage}}$ strictly matching paper Eq. 1:
     ```python
     decay_flag = USE_TIME_DECAY if use_time_decay is None else use_time_decay
     if decay_flag:
         norm_cov: float = delta_cov / math.log(math.e + total_execs)
     else:
         norm_cov = float(delta_cov)
     ```
- **Current Status:** **Resolved & Verified 🧪.** Unit test T7 (`test_rew2_alternating_paths` in `test_aggregator.c`) confirms that alternating between paths yields strictly $\Delta_{\text{cov}} = 0$ on repeat executions, ensuring `MSG_DL_REWARD.delta_edges` carries authentic cumulative coverage novelty across the campaign.

---

#### `DL-7`: Self-Referential Bootstrap Collapses Q-Values (Critical — OPEN)
- **Code Location:** [`dl_seed_optimizer/dl_daemon.py:263-277`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L263-L277)
- **Target Calculation:** [`dl_seed_optimizer/trainer.py:141-145`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L141-L145)

```python
# dl_daemon.py lines 263-267
curr_toks, curr_len = self.seed_traces[seed_id]
# Next trace is the most recent seed other than seed_id
next_id = self.last_seed_id if self.last_seed_id != seed_id else seed_id
next_toks, next_len = self.seed_traces.get(next_id, (curr_toks, curr_len))
```

```python
# trainer.py line 145
q_target = rewards + self.config.GAMMA * q_next * (1.0 - dones)
```

##### Underlying Mechanism
When AFL++ is fuzzing Seed $S$:
1. When Seed $S$ was selected, `self.last_seed_id` was set to $S$ (`dl_daemon.py:234`).
2. During the subsequent fuzzing round of Seed $S$, thousands of mutations execute. Each execution sends `MSG_DL_REWARD` with `seed_id = S`.
3. In line 266:
   `self.last_seed_id != seed_id` is evaluated. Because $S == S$, this condition is **False**!
4. Therefore:
   `next_id = seed_id` ($S$).
   `next_toks, next_len = curr_toks, curr_len`.
5. The transition pushed to the replay buffer is:
   $$(s = \tau(S), \ r, \ s' = \tau(S), \ \text{done} = \text{False})$$

##### Mathematical Collapse of Q-Learning
The Bellman target is:
$$y = r + \gamma Q_{\text{target}}(s')$$
Because $s' \equiv s$, the TD error is:
$$\delta = r + \gamma Q(s) - Q(s)$$
At the fixed point of gradient descent ($\delta = 0$):
$$Q(s) = r + \gamma Q(s) \implies Q(s)(1 - \gamma) = r \implies Q(s) = \frac{r}{1 - \gamma}$$
With $\gamma = 0.95$:
$$Q(s) \to \frac{\bar{r}}{1 - 0.95} = 20 \times \bar{r}$$
where $\bar{r}$ is the immediate reward of seed $S$.

##### Failure Impact
The network does NOT learn the value of state transitions or queue exploration. It is mathematically degenerated into a scalar moving-average estimator of immediate reward $r$, learning no sequential policy.

---

#### `DL-4`: DQN Network Architecture Discrepancy (Medium — OPEN)
- **Paper Specification:** Eq. 3 defines standard Q-learning with discrete actions:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\right]$$
- **Code Location:** [`dl_seed_optimizer/models.py:168`](file:///home/captainalan2/Research/dl_seed_optimizer/models.py#L168) and [`dl_seed_optimizer/trainer.py:145`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L145)

```python
# models.py
self.dqn_mlp = nn.Sequential(
    nn.Linear(hidden_size, dqn_hidden),
    nn.ReLU(),
    nn.Linear(dqn_hidden, 1),  # Single scalar output, NO ACTION DIMENSION
)
```

##### Underlying Mechanism
In the codebase, `SeedQNetwork` outputs a single scalar value $Q(s)$ representing the seed's state value $V(s)$, rather than action-value $Q(s, a)$. The target calculation omits the $\max_{a'}$ operator:
$$y = r + \gamma Q_{\text{target}}(s')$$
This is mathematically **Value Function Fitting (TD-0)** rather than Q-learning. While defensible if the implicit action is "fuzz this seed", it deviates from the formal equation in the paper.

---

### 2.3 Replay Buffer Dynamics & Dataset Curation (`DL-10`, `DL-14`)

#### `DL-10`: Replay Buffer Flooding by Zero-Reward Executions (High — OPEN)
- **Paper Specification (Alg. 1, Lines 6–8):**
  $$\textbf{if } x \text{ achieves new coverage or crash } \textbf{then}$$
  $$\quad \mathcal{D} \leftarrow \mathcal{D} \cup \{(x, r)\}$$
  $$\textbf{end if}$$
  The dataset $\mathcal{D}$ in the paper is **strictly filtered** to include only inputs that produced non-zero coverage or crashes.
- **Code Location:** [`adaptive-fuzzer/c_mutator/mutator.c:56-66`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L56-L66) and [`dl_seed_optimizer/dl_daemon.py:278`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L278)

```c
/* mutator.c: Sent on EVERY fuzz execution */
if (state->dl_ipc && ipc_client_is_connected(state->dl_ipc)) {
    ...
    ipc_client_send_dl_reward(state->dl_ipc, &dl_rew);
}
```

```python
# dl_daemon.py line 278: Pushed on EVERY execution
self.trainer.buffer.push(transition)
```

##### Measured Pathology & Buffer Dilution
At an execution rate of ~700 execs/s:
- The circular buffer of capacity 50,000 is completely overwritten every:
  $$\frac{50,000}{700} \approx 71.4 \text{ seconds}$$
- Over 99.9% of fuzzing executions yield $r = 0.0$.
- When a rare mutation discovers a critical new branch ($r > 0$), that single transition is pushed into the buffer.
- Exactly 71 seconds later, 50,000 zero-reward transitions push that discovery out of memory.
- The DQN is trained almost entirely on zero-reward noise, losing all long-term memory of seed quality.

---

#### `DL-14`: Replay Buffer Temporal Window Collapse (Medium — OPEN)
Because the replay buffer covers only the last ~71 seconds of the fuzzing campaign, all 50,000 transitions in memory belong to **the one or two seeds** that AFL++ happened to fuzz during that minute.  
- Minibatches sampled from the buffer violate the fundamental RL assumption of independent and identically distributed (i.i.d.) samples.
- The network catastrophically overfits to the local behavior of the currently active seed.

---

### 2.4 Inference, Prioritization & Exploration (`DL-5`, `DL-11`, `DL-12`)

#### `DL-5`: Binary Threshold Filtering vs Queue Re-Ordering (Medium — OPEN)
- **Paper Specification:** §III-B.2 states that the DL module *"ranks seeds in AFL++'s queue to prioritize high-potential inputs"*.
- **Code Location:** [`dl_seed_optimizer/dl_daemon.py:159-175`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L159-L175)

```python
# dl_daemon.py: should_accept()
threshold = float(np.percentile(self.recent_q_values, 100.0 - self.config.ACCEPT_PERCENTILE))
return 1 if q_value >= threshold else 0
```

##### Underlying Mechanism
The code does not re-order or rank AFL++'s queue. Instead, in `afl_custom_queue_get`, it returns a binary verdict: `1` (accept) or `0` (skip).  
- AFL++'s internal queue order remains strictly FIFO / round-robin.
- If a seed scores below the 50th percentile of the last 500 scores, AFL++ skips fuzzing it entirely in this round (`fuzz_one` returns 0).
- **Risk of Starvation:** If the model develops a bias against a cluster of seeds, those seeds are skipped repeatedly and never fuzzed, potentially cutting off valid paths into the target binary.

---

#### `DL-11`: Stale Q-Value Cache Invalidation (Low — OPEN)
- **Code Location:** [`dl_seed_optimizer/dl_daemon.py:153-157, 179-196`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L153-L157)

```python
def _on_target_sync(self) -> None:
    with self.cache_lock:
        self.q_cache.clear()
```

##### Underlying Mechanism
The inference cache `q_cache` is indexed by `(seed_id, model_version)`.  
`model_version` is bumped and the cache is cleared **only when the target network syncs** (every 1,000 gradient steps).  
However, the online network `online_net` updates its weights on **every single gradient step**!  
Consequently, candidate seeds evaluated between step 1 and step 999 are evaluated against cached scores computed with weights up to 1,000 updates old.

---

#### `DL-12`: Epsilon-Greedy Semantics & Decay Mismatch (Low — OPEN)
- **Code Location:** [`dl_seed_optimizer/dl_daemon.py:161-163`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L161-L163) and [`dl_seed_optimizer/trainer.py:166-169`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L166-L169)

```python
# dl_daemon.py
if np.random.rand() < self.trainer.epsilon:
    return 1  # "Exploration" means ACCEPT ANYWAY
```

```python
# trainer.py
self.epsilon = max(self.config.EPSILON_MIN, self.epsilon * self.config.EPSILON_DECAY)
```

##### Underlying Mechanism
1. In standard RL, $\epsilon$-greedy exploration means taking a random *action* instead of the greedy action. Here, action is binary (accept/skip). An $\epsilon$-draw simply forces `accept = 1`.
2. The config docstring states that $\epsilon$ decays per *episode*. In the code, it decays on **every gradient step** (`self.epsilon *= 0.9995`). At 85 steps/s on GPU, $\epsilon$ drops from 0.10 to the floor of 0.01 in **less than 30 seconds**, completely eliminating exploratory seed acceptance almost immediately.

---

### 2.5 Training Cadence & System Throughput (`DL-6`)

#### `DL-6`: Missing $M$-Iteration Schedule & Compute Starvation (Medium — OPEN)
- **Paper Specification (Alg. 1, Lines 17–19):**
  $$\textbf{if } \text{iterations} \pmod M == 0 \textbf{ then}$$
  $$\quad \text{Retrain DL Seed Optimizer on } \mathcal{D}$$
  $$\textbf{end if}$$
- **Code Location:** [`dl_seed_optimizer/config.py:44`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L44) (`TRAIN_INTERVAL: int = 4`, defined but never referenced) and [`dl_seed_optimizer/dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py).

##### Underlying Mechanism & Training Rate
The codebase does not implement any $M$-iteration schedule. Instead, a background thread runs an un-throttled `while True: self.trainer.train_step()` loop.  
As measured in [`architecturalIssues.md:370-380`](file:///home/captainalan2/Research/architecturalIssues.md#L370-L380):
- **On GPU (CUDA):** One `train_step` takes ~11.0 ms ($\approx 85$ steps/s). With transitions arriving at ~700/s, the worker executes only **~0.12 gradient steps per new transition** (compute-starved).
- **On CPU:** One `train_step` takes ~553 ms ($\approx 1.8$ steps/s). The worker executes **~0.003 gradient steps per transition**, meaning the network barely learns at all.

---

## 3. Concrete Implementation Solutions & Action Items

---

### 3.0 Completed & Verified Fixes (DL-8 & DL-9)

The feedback and reward pipeline feeding Module B has been completely resolved and verified:
- **DL-8 (Resolved in `c_mutator/aggregator.c` & `mutator.c`):** Differences in crash counts and queue entry index are evaluated before updating stored baseline fields. `dl_rew.seed_id` transmits `agg->last_fuzzed_entry` and `dl_rew.found_crash` transmits `agg->last_found_crash`. Verified by standalone C test T8 (`test_rew4_state_decoupling`).
- **DL-9 (Resolved in `c_mutator/aggregator.c` & `dl_seed_optimizer/reward.py`):** Coverage deltas are evaluated against the cumulative campaign `global_bitmap` rather than the preceding mutant's map, and time-decay normalization defaults to off (`USE_TIME_DECAY = False`) per Paper Eq. 1. Verified by standalone C test T7 (`test_rew2_alternating_paths`).

The subsections below outline the remaining open implementation tasks for Module B.

---

### 3.1 Solution for DL-3 & DL-1: Hook Trace Snapshotting at `queue_new_entry`

To ensure the trace evaluated by the DL optimizer belongs to the candidate seed itself (and reflects true execution paths):

#### 1. Hook `afl_custom_queue_new_entry` in `mutator.c`
In AFL++, when a seed is first added to the queue (after initial calibration runs), AFL++ calls `afl_custom_queue_new_entry()`. At this exact moment, `fsrv.trace_bits` contains **that seed's own calibrated execution trace**.

```c
/* In mutator.c: Capture trace at creation time */
void afl_custom_queue_new_entry(mutator_state_t *data,
                                const uint8_t *filename,
                                const uint8_t *first_add)
{
    (void)first_add;
    if (!data || !data->afl->fsrv.trace_bits) return;

    uint32_t seed_id = data->afl->queued_items - 1; /* Newly added entry */

    trace_begin(&data->trace_buf, seed_id);
    trace_extract_from_bitmap(&data->trace_buf,
                              data->afl->fsrv.trace_bits,
                              data->afl->fsrv.map_size);

    char trace_path[TRACE_PATH_MAX];
    if (trace_flush(&data->trace_buf, trace_path, sizeof(trace_path))) {
        /* Trace is now safely persisted on disk/shm indexed by the real seed_id */
    }
}
```

#### 2. Query DL Daemon using Persisted Seed Trace in `queue_get`
In `afl_custom_queue_get`, simply load the pre-recorded trace for `data->afl->current_entry`:
```c
uint8_t afl_custom_queue_get(mutator_state_t *data, const uint8_t *filename)
{
    uint32_t seed_id = data->afl->current_entry;
    char trace_path[TRACE_PATH_MAX];
    snprintf(trace_path, sizeof(trace_path), "%s/%u.trace", TRACE_DIR, seed_id);

    /* Submit the genuine pre-recorded trace of THIS seed */
    struct trace_submit_msg sub_msg = {
        .type = MSG_TRACE_SUBMIT,
        .seed_id = seed_id,
    };
    strncpy(sub_msg.trace_path, trace_path, sizeof(sub_msg.trace_path) - 1);

    if (ipc_client_send_trace_submit(data->dl_ipc, &sub_msg) &&
        ipc_client_recv_trace_score(data->dl_ipc, &score_msg)) {
        return score_msg.accept;
    }
    return 1;
}
```

---

### 3.2 Solution for DL-13: Robust Trace Length Guard

#### In [`dl_seed_optimizer/dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L230):
Clamp empty traces so that `trace_len` is never 0:
```python
if len(edges) == 0:
    # Use token 1 (edge 0) as dummy padding token; ensure length is at least 1
    tokens = torch.tensor([1], dtype=torch.long)
    trace_len = 1
else:
    tokens = tokenize_fixed(edges)
    trace_len = len(edges)

with self.seed_traces_lock:
    self.seed_traces[seed_id] = (tokens, trace_len)
```

#### In [`dl_seed_optimizer/models.py`](file:///home/captainalan2/Research/dl_seed_optimizer/models.py#L115):
Add defensive clamping before `pack_padded_sequence`:
```python
lengths_clamped = torch.clamp(lengths.cpu(), min=1)
packed = nn.utils.rnn.pack_padded_sequence(
    embedded,
    lengths_clamped,
    batch_first=True,
    enforce_sorted=False,
)
```

---

### 3.3 Solution for DL-7 & DL-10: Seed-Level Transitions & Paper-Aligned Filtering

#### 1. Implement Alg. 1 Line 6–8 Filtering
In `dl_daemon.py`, reject all zero-reward transitions:
```python
# Only store experience if new coverage or crash was found (Paper Alg. 1)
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
```

#### 2. Model Transitions Between Distinct Seeds (Resolving `DL-7`)
Instead of pushing per-execution self-referential transitions ($S \to S$):
1. Accumulate total fuzzing yield $R(S) = \sum_{t} r_t$ while fuzzing seed $S$.
2. When AFL++ selects next seed $S'$, record the transition:
   $$(\tau(S), \ R(S), \ \tau(S'), \ \text{done}=(\text{crash}))$$
3. This trains the DQN to predict the total expected yield of choosing to fuzz seed $S$ before switching to seed $S'$.

---

### 3.4 Solution for DL-6: Explicit $M$-Iteration Update Schedule

Implement the explicit update cadence specified in Alg. 1 Lines 17–19:
```python
# In dl_daemon.py:
class BackgroundDQNWorker:
    def __init__(self, trainer, M_interval=500, K_epochs=40):
        self.trainer = trainer
        self.M = M_interval
        self.K = K_epochs
        self.transition_counter = 0

    def on_transition_added(self):
        self.transition_counter += 1
        if self.transition_counter >= self.M:
            self.transition_counter = 0
            # Run K gradient steps
            for _ in range(self.K):
                self.trainer.train_step()
```

---

## 4. Impact on Achieving the Main Research Goal

The primary objective is reproducing the base paper (*Khan et al., IEEE DSC 2025*):
1. **Accurate Seed Prioritization (Alg. 1, Line 4):** Selecting seeds that maximize bug discovery and coverage expansion.
2. **Time-To-Exploit (TTE) Reduction (Figure 4 & Table IV):** Finding injected vulnerabilities faster through intelligent queue sorting.
3. **Training Stability & Reproducibility:** Achieving stable Bellman convergence ($Q$-loss minimization).

### Comparative Impact Analysis: Broken vs. Refactored State

| Dimension | **Original Broken State** | **Current State (With DL-8/9 Fixed)** | **Target State (All DL* Fixed)** |
|---|---|---|---|
| **Reward Signal Quality** | **Path Jitter (`DL-9`).** Relied on neighbor diffs. Crash flag always 0 (`DL-8`). | ✅ **Accurate Coverage & Crashes.** `global_bitmap` gives genuine cumulative coverage; crash flag active. | ✅ **Accurate Coverage & Crashes.** High-fidelity reward stream. |
| **Input Trace Authenticity** | **Scoring Wrong Seed (`DL-3`).** Scores candidate based on preceding seed's mutant. | ❌ **Still Scoring Wrong Seed (`DL-3`).** `queue_get` hook still reads prior execution's bitmap. | ✅ **Authentic Execution Path.** Trace captured at `queue_new_entry` reflects candidate seed's actual execution path. |
| **Q-Value Bellman Target** | **Degenerated to Constant (`DL-7`).** Self-referential bootstrap ($s'=s$) collapses $Q(s) \to 20 \times \bar{r}$. | ❌ **Still Self-Referential (`DL-7`).** Same-seed executions still push $s \to s$ transitions. | ✅ **True Value Function.** Bellman target correctly models seed yield return $R(S) + \gamma Q(S')$. |
| **Replay Buffer Quality** | **Drowned in Zeroes (`DL-10`).** 50k buffer filled with zero-reward executions in 71s. | ❌ **Buffer Still Diluted (`DL-10`).** Every execution is pushed to buffer, diluting discoveries. | ✅ **High-Density Signal.** Buffer stores only coverage/crash-yielding transitions (Alg. 1), preserving multi-hour memory. |
| **Training Robustness** | **Frequent Crashes (`DL-13`).** Zero-length traces crash PyTorch `pack_padded_sequence`. | ❌ **Vulnerable to Crash (`DL-13`).** Zero-length trace still unhandled in buffer batching. | ✅ **100% Crash-Free.** Lengths clamped to $\ge 1$; background worker runs continuously without exceptions. |

---

## 5. Recommended Implementation Order

With the reward feedback pipeline (`DL-8` and `DL-9`) now resolved, the remaining DL module refactoring follows this execution order:

```mermaid
flowchart TD
    DONE["Completed (Verified 🧪)<br/>- DL-8: Crash flag & fuzzed seed ID fixed (REW-4)<br/>- DL-9: Global cumulative coverage reward fixed (REW-2)<br/>- REW-1: Unnormalized Eq. 1 default in reward.py"]
    
    P1["Phase 1: Quick Wins & Stability (Hours)<br/>1. Clamp trace lengths to min=1 (DL-13)<br/>2. Add defensive trace checks in models.py"]
    
    P2["Phase 2: Correct Trace Provenance (C Mutator)<br/>1. Hook afl_custom_queue_new_entry() to capture calibrated trace (DL-3)<br/>2. Persist trace keyed by seed_id<br/>3. Read pre-recorded trace in queue_get()"]
    
    P3["Phase 3: Buffer Curation & MDP Alignment<br/>1. Implement Alg. 1 Line 6-8 filtering (push only if reward > 0) (DL-10)<br/>2. Accumulate seed yield to eliminate s'=s bootstrap (DL-7)"]
    
    P4["Phase 4: Training Schedule & Cadence<br/>1. Implement explicit M-iteration trigger with K gradient steps (DL-6)<br/>2. Update epsilon decay to per-episode basis (DL-12)"]

    DONE --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
```

### Verification Matrix
0. **Reward Feedback Verification (DL-8 & DL-9):**
   ```bash
   cd /home/captainalan2/Research/adaptive-fuzzer/c_mutator && make test_agg && ./test_agg
   # Verifies T7 (DL-9 global cumulative coverage) and T8 (DL-8 decoupled crash & seed ID)
   pytest /home/captainalan2/Research/dl_seed_optimizer/tests/test_reward.py
   # Verifies raw Paper Eq. 1 reward defaults and optional time decay divisor
   ```
1. **Unit Test (Trace Clamping):**
   ```bash
   pytest dl_seed_optimizer/tests/test_models.py -k "test_empty_trace_forward"
   # Must process zero-length trace without pack_padded_sequence RuntimeError.
   ```
2. **Provenance Verification:**
   Verify via `/dev/shm/*.trace` timestamps that `queue_get` reads a trace generated during that seed's own calibration run, not the previous mutant's run.
3. **Replay Buffer Inspection:**
   Inspect buffer sampling logs to confirm non-zero reward density is $>50\%$ rather than $<0.1\%$.
