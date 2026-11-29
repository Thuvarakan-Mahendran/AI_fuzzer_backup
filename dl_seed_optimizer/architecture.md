# Architecture & Implementation Specification: DL Seed Optimizer & Trace Analysis Subsystem

This document provides a comprehensive architectural and algorithmic specification of the **Deep Learning Seed Optimizer** (`dl_seed_optimizer/`) and its integration points across the C-side custom mutator (`adaptive-fuzzer/c_mutator/`), IPC transport (`adaptive-fuzzer/ipc_bridge/`), and feedback aggregator. 

It specifically details the neural model topologies, ML algorithms, training dynamics, replay synchronization, network update schedules, and co-training mechanics required when operating alongside the **PPO Mutation Strategy Scheduler** (`ppo_scheduler/`).

---

## 1. High-Level System Architecture & Inter-Module Overview

The adaptive fuzzing framework utilizes two coordinated neural learning modules running concurrently:
1. **PPO Mutation Scheduler (`ppo_scheduler/`)**: Governs **what mutation operator** to apply (action distribution over $K=14$ discrete mutation operators).
2. **DL Seed Optimizer (`dl_seed_optimizer/`)**: Governs **which candidate seed to prioritize** in AFL++'s queue using value estimates $Q(\text{seed})$ derived from full execution traces.

```mermaid
flowchart TB
    subgraph AFL_Engine ["AFL++ Native Fuzzer (c_mutator)"]
        Fuzzer["AFL++ Fuzzing Engine"]
        QueueHook["afl_custom_queue_get()"]
        FuzzHook["afl_custom_fuzz()"]
        TraceCol["Trace Collector\n(trace_collector.c)"]
        Agg["Feedback Aggregator\n(aggregator.c)"]
        
        Fuzzer --> QueueHook
        Fuzzer --> FuzzHook
        QueueHook --> TraceCol
        FuzzHook --> Agg
    end

    subgraph IPC_Transport ["Dual-Socket UNIX IPC Transport (SOCK_SEQPACKET)"]
        Bridge_PPO[("/tmp/afl_ai_bridge.sock\nPPO Socket")]
        Bridge_DL[("/tmp/afl_dl_bridge.sock\nDL Socket")]
        SHM_Trace[("/dev/shm/afl_dl_traces/\n<seed_id>.trace (tmpfs)")]
    end

    subgraph PPO_Subsystem ["PPO Mutation Scheduler (ppo_daemon.py)"]
        PPO_Daemon["ppo_daemon.py"]
        PPO_Actor["Actor Network (MLP: 192 -> 256 -> 14)"]
        PPO_Critic["Critic Network (MLP: 192 -> 256 -> 1)"]
        PPO_Buf["RolloutBuffer (T = 128)"]
        PPO_Trainer["BackgroundTrainer (GAE-lambda, 10 Epochs)"]
    end

    subgraph DL_Subsystem ["DL Seed Optimizer (dl_daemon.py)"]
        DL_Daemon["dl_daemon.py (Inference Thread)"]
        Tokenizer["EdgeTokenizer (edge_id -> token_id)"]
        SeedEnc["SeedEncoder\nEmbedding(32) -> GRU(128)"]
        DQNHead["DQNHead\nLinear(128->64) -> ReLU -> Linear(64->1)"]
        ReplayBuf["ReplayBuffer (Capacity: 50,000)"]
        DQNTrainer["DQNTrainer (Huber Loss, Adam lr=0.001)"]
        TargetNet["Target Network (Synced every 1,000 steps)"]
        QCache["Q-Value Cache (seed_id, model_ver)"]
    end

    %% Data connections
    QueueHook -->|"Write binary trace"| SHM_Trace
    QueueHook <==>|"MSG_TRACE_SUBMIT (261B)\nMSG_TRACE_SCORE (6B)"| Bridge_DL
    FuzzHook <==>|"MSG_MUT_REQ (278B)\nMSG_MUT_RESP (66B)"| Bridge_PPO
    Agg -->|"MSG_DL_REWARD (14B)"| Bridge_DL
    
    Bridge_PPO <==> PPO_Daemon
    Bridge_DL <==> DL_Daemon
    
    PPO_Daemon --> PPO_Actor
    PPO_Daemon --> PPO_Critic
    PPO_Daemon --> PPO_Buf
    PPO_Buf --> PPO_Trainer

    DL_Daemon -->|"Read trace"| SHM_Trace
    DL_Daemon --> Tokenizer
    Tokenizer --> SeedEnc
    SeedEnc --> DQNHead
    DQNHead --> QCache
    DL_Daemon --> ReplayBuf
    ReplayBuf --> DQNTrainer
    DQNTrainer <--> TargetNet
```

---

## 2. Deep Learning Model Architecture (`dl_seed_optimizer/models.py`)

The deep learning model maps raw, variable-length execution traces into scalar utility estimates $Q(\text{seed})$. Unlike PPO's 192-D fixed state summary, the DL model preserves the temporal ordering of visited basic-block transition edges.

```
Padded Edge Tokens: [batch, seq_len]
        │
        ▼
Embedding Layer (VOCAB_SIZE=65537, EMBED_DIM=32, padding_idx=0)
        │  [batch, seq_len, 32]
        ▼
pack_padded_sequence(enforce_sorted=False) (Zero truncation!)
        │
        ▼
Single-layer Unidirectional GRU (input=32, hidden=128, batch_first=True)
        │
        ▼
Final Hidden State: h_n[-1]  -->  Latent Representation: [batch, 128]
        │
        ▼
DQN MLP Head:
   Linear(128 -> 64)
   ReLU()
   Linear(64 -> 1)
        │
        ▼
Scalar Q-Value: [batch]
```

### 2.1 Detailed Component Specifications

#### A. Tokenization & Embedding (`tokenizer.py` & `models.py`)
- **Vocabulary Size (`VOCAB_SIZE`)**: `65537`
  - Index `0`: `PAD_TOKEN_ID` (reserved for padding; `nn.Embedding(padding_idx=0)` produces zero vectors with no gradient updates).
  - Indices `1` to `65536`: Direct mapping of AFL++ 16-bit edge hashes (`token_id = edge_id + 1`).
  - *No Out-of-Vocabulary (OOV)*: Edge IDs in AFL++ are bounded by `MAP_SIZE = 65536` ($2^{16}$), eliminating the need for dynamic vocabulary expansion.
- **Embedding Layer**: `nn.Embedding(65537, 32, padding_idx=0)`
  - Parameter size: $65,537 \times 32 \times 4 \approx 8.38\text{ MB}$.

#### B. Recurrent Encoder (`SeedEncoder` in `models.py#L39-L127`)
- **Cell Type**: Single-layer unidirectional Gated Recurrent Unit (`nn.GRU`).
- **Hidden Dimension**: `128` (`GRU_HIDDEN`).
- **Input Dimension**: `32` (`EMBED_DIM`).
- **Direction**: Strictly unidirectional (`bidirectional=False`). Execution traces are forward-causal sequences; reverse transitions do not reflect execution dynamics.
- **Sequence Handling**: Full traces are processed without arbitrary cutoffs (e.g., no 256/512 truncation). `torch.nn.utils.rnn.pack_padded_sequence` bypasses padding computations across variable batch lengths.
- **Latent Output**: The final layer hidden state $h_n[-1] \in \mathbb{R}^{B \times 128}$ is extracted as the latent seed embedding.

#### C. Value Head (`DQNHead` in `models.py#L129-L164`)
- **Input**: Latent vector $[B, 128]$.
- **Hidden Layer**: `nn.Linear(128, 64)` followed by `nn.ReLU()`.
- **Output Layer**: `nn.Linear(64, 1)`.
- **Squeeze**: Squeezed to $[B]$ representing $Q(\text{seed})$.

---

## 3. Machine Learning Algorithms & Training Dynamics (`trainer.py`)

### 3.1 Algorithm Family: Deep Q-Learning (DQN) with Replay Buffer & Target Network
The seed optimizer uses **Q-Learning** where the "action" selected is prioritizing a candidate seed for fuzzing.

- **Primary Network**: Online network $Q_\theta(\text{trace})$ parameterized by weights $\theta$ (Encoder + Head).
- **Target Network**: $Q_{\theta^-}(\text{trace})$ parameterized by target weights $\theta^-$.
- **Objective**: Minimize the temporal-difference (TD) error between current seed value and the post-fuzzing yield plus discounted downstream value.

### 3.2 Loss Formulation (`trainer.py#L147-L148`)
The training loss is the **Huber Loss** (`SmoothL1Loss`):

$$\mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^B \text{Huber}\left(Q_\theta(s_i) - y_i\right)$$

Where the TD target $y_i$ is computed using the target network without gradients (`torch.no_grad()`):

$$y_i = r_i + \gamma \cdot Q_{\theta^-}(s'_i) \cdot (1 - d_i)$$

$$\text{Huber}(u) = \begin{cases} 
\frac{1}{2} u^2 & \text{if } |u| < 1.0 \\
|u| - \frac{1}{2} & \text{otherwise}
\end{cases}$$

- $\gamma = 0.95$ (`GAMMA`, paper-specified).
- $d_i \in \{0, 1\}$ (`done` flag indicating crash discovery or campaign boundary).

### 3.3 Optimization & Gradient Updates (`trainer.py#L151-L157`)
- **Optimizer**: Adam (`torch.optim.Adam`).
- **Learning Rate**: $\alpha = 0.001$ (`LEARNING_RATE`, paper-specified).
- **Gradient Clipping**: `torch.nn.utils.clip_grad_norm_(online_net.parameters(), max_norm=1.0)` guards against gradient explosion on sequences of 10,000+ edges.

---

## 4. Feedback Aggregator & Reward Function (`reward.py` & `aggregator.c`)

The reward function evaluates the outcome of fuzzing a seed and is mirrored in both C and Python.

### 4.1 Mathematical Definition

$$R = \text{norm\_cov} + \lambda_{\text{crash}} \cdot I_{\text{crash}} + \lambda_{\text{novelty}} \cdot I_{\text{novel}}$$

$$\text{norm\_cov} = \frac{\Delta\text{cov\_bits}}{\ln(e + \text{total\_execs})}$$

$$I_{\text{crash}} = \begin{cases} 1.0 & \text{if new crash observed} \\ 0.0 & \text{otherwise} \end{cases}$$

$$I_{\text{novel}} = \begin{cases} 1.0 & \text{if } \Delta\text{cov\_bits} > 0 \\ 0.0 & \text{otherwise} \end{cases}$$

### 4.2 Coefficients & Constants

| Coefficient | Value | C Source | Python Source | Role |
|---|---|---|---|---|
| $\lambda_{\text{crash}}$ | `10.0` | [`aggregator.c#L22`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L22) | [`reward.py#L27`](file:///home/captainalan2/Research/dl_seed_optimizer/reward.py#L27) | High reward for discovering crashing inputs |
| $\lambda_{\text{novelty}}$ | `1.0` | [`aggregator.c#L23`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L23) | [`reward.py#L28`](file:///home/captainalan2/Research/dl_seed_optimizer/reward.py#L28) | Baseline bonus for discovering novel branches |
| $e$ | $\approx 2.71828$ | [`aggregator.c#L18`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L18) | `math.e` in `reward.py` | Stabilizes denominator so $\ln(e + \text{execs}) \ge 1.0$ |

### 4.3 C-Side Aggregation & Transmission
In [`mutator.c#L53-L67`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L53-L67), when `replenish_action_queue()` executes:
1. `agg_compute_reward()` executes 64-bit popcount diffing over the 65,536-byte bitmap:
   ```c
   delta_cov += (uint32_t)__builtin_popcountll(cur_word & (~global64[i]));
   global64[i] |= novel; /* REW-2 fix: cumulative global tracking */
   ```
2. The mutator constructs a `struct dl_reward_msg` (14 bytes) using decoupled evaluation state (REW-4 fix):
   ```c
   struct dl_reward_msg dl_rew;
   dl_rew.type        = MSG_DL_REWARD;
   dl_rew.seed_id     = state->agg.last_fuzzed_entry;  /* Correctly attributed to fuzzed seed */
   dl_rew.delta_edges = state->agg.last_delta_cov;     /* True new global edges */
   dl_rew.found_crash = state->agg.last_found_crash;   /* Evaluated before state overwrite */
   dl_rew.total_execs = (uint32_t)state->agg.total_execs;
   ipc_client_send_dl_reward(state->dl_ipc, &dl_rew);
   ```
3. `dl_daemon.py` unpacks `MSG_DL_REWARD`, computes $R$ via `compute_dl_reward()` (using raw unnormalized $\Delta_{\text{cov}}$ matching Base Paper Eq. 1, with optional time decay, REW-1 fix), and pushes a transition to `ReplayBuffer`.

---

## 5. Data Training & Network Update Mechanics

### 5.1 Replay Buffer Dynamics (`replay_buffer.py`)
- **Structure**: Thread-safe circular FIFO buffer holding up to `50,000` transitions (`BUFFER_CAPACITY`).
- **Thread Safety**: All insertions (`push`) and extractions (`sample`) are protected by `threading.Lock()`.
- **Minimum Warmup**: Updates start only when $\ge 1,000$ transitions (`MIN_BUFFER_SIZE`) are accumulated.
- **Batching**: Samples `32` transitions (`BATCH_SIZE`) uniformly at random.
- **Dynamic Batch Collation (`collate_transitions`)**:
  - Traces within a minibatch have distinct sequence lengths.
  - `torch.nn.utils.rnn.pad_sequence` pads each sample to the **batch's maximum length**, not an arbitrary fixed global length.

### 5.2 Network Update Cadence & Triggers

| Event / Update | Cadence / Trigger | Trigger Condition | Code Reference |
|---|---|---|---|
| **Gradient Step** | Continuous Background | Buffer size $\ge 1,000$ (`MIN_BUFFER_SIZE`) | [`trainer.py#L121`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L121) |
| **Step Interval** | Every 4 transitions | Worker runs iteration when transitions arrive | [`config.py#L91`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py#L91) |
| **Target Network Sync** | Every 1,000 gradient steps | `gradient_steps % TARGET_SYNC == 0` | [`trainer.py#L162`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L162) |
| **Q-Cache Invalidation** | On Target Sync | Target sync triggers `_on_target_sync()` | [`dl_daemon.py#L153-L157`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L153-L157) |
| **$\varepsilon$-Greedy Decay** | Every gradient step | $\varepsilon \leftarrow \max(\varepsilon_{\min}, \varepsilon \times 0.9995)$ | [`trainer.py#L166-L169`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L166-L169) |

### 5.3 Asynchronous Execution & Non-Blocking Design
The Python daemon architecture decouples real-time IPC serving from training:

```
Main IPC Thread (dl_daemon.py):
   AFL++ Request (MSG_TRACE_SUBMIT)
          │
          ▼
   Check Q-Cache (seed_id, model_version)
          │
     ┌────┴────┐
  [Hit]      [Miss]
     │         │
     │         ▼
     │    SeedQNetwork Inference (< 2 ms)
     │         │
     └────┬────┘
          ▼
   Pack & Send MSG_TRACE_SCORE  ──────────────> AFL++ continues fuzzing immediately!
          │
   Receive MSG_DL_REWARD
          │
          ▼
   Push Transition to ReplayBuffer (Thread-Safe Lock)

Background Worker Thread (BackgroundDQNWorker):
   Loop:
      If ReplayBuffer >= 1,000:
         Sample Batch of 32
         Forward Online & Target Nets
         Huber Loss Backprop & Adam Step (4-8 ms)
         If steps % 1,000 == 0:
            Target Net Sync & Bump model_version
            Clear Q-Cache
```

---

## 6. Co-Training & Synchronization with PPO Agent

The PPO Mutation Scheduler (`ppo_scheduler/`) and DL Seed Optimizer (`dl_seed_optimizer/`) train concurrently on the identical underlying fuzzing process.

### 6.1 Trajectory Comparison Between Modules

| Dimension | PPO Scheduler (`ppo_scheduler/`) | DL Seed Optimizer (`dl_seed_optimizer/`) |
|---|---|---|
| **Role** | Mutation Operator Selection ($a \in [0, 13]$) | Seed Queue Prioritization ($Q(\text{seed}) \in \mathbb{R}$) |
| **Observation** | 192-D feature vector (coverage hash + operator history + telemetry) | Variable-length ordered execution trace ($\text{edge}_0, \text{edge}_1, \dots$) |
| **Update Mechanism** | On-policy PPO-Clip with GAE-λ ($\epsilon=0.2$) | Off-policy DQN with Experience Replay & Target Net |
| **Trigger Step** | Discrete: Once every **128 IPC requests** (`ROLLOUT_LENGTH`) | Continuous: In background once **buffer $\ge 1,000$** |
| **Batch Size** | 128 steps (split into 4 minibatches of 32 across 10 epochs) | 32 transitions sampled from 50,000 capacity buffer |
| **Transport** | `/tmp/afl_ai_bridge.sock` | `/tmp/afl_dl_bridge.sock` + `/dev/shm` tmpfs |

### 6.2 Execution Trace & Update Synchronization

Because AFL++ operates in a single sequential execution thread, the two learning daemons observe events in strict lock-step:

```mermaid
sequenceDiagram
    autonumber
    participant AFL as AFL++ Custom Mutator
    participant PPO as PPO Daemon (/tmp/afl_ai_bridge.sock)
    participant DL as DL Daemon (/tmp/afl_dl_bridge.sock)

    Note over AFL,DL: Seed Queue Switch (Epoch Boundary)
    AFL->>AFL: Dump trace to /dev/shm/afl_dl_traces/<id>.trace
    AFL->>DL: MSG_TRACE_SUBMIT (id, path)
    DL->>DL: SeedQNetwork forward pass / cache lookup
    DL-->>AFL: MSG_TRACE_SCORE (Q-val, accept/skip)
    
    alt Seed Skipped (accept == 0)
        AFL->>AFL: Advance to next queue entry
    else Seed Accepted (accept == 1)
        Note over AFL,DL: Fuzzing Loop (Mutate & Execute)
        loop Batch of K=8 Mutations
            AFL->>PPO: MSG_MUT_REQ (192-D state, deferred reward R_(t-1))
            PPO->>PPO: Actor inference -> operator IDs
            PPO-->>AFL: MSG_MUT_RESP (batch of 8 operators)
            AFL->>AFL: Execute mutations on target
        end
        AFL->>DL: MSG_DL_REWARD (seed_id, delta_edges, crash, total_execs)
        DL->>DL: Push Transition to 50K Replay Buffer
    end

    Note over AFL,PPO: Step 128 Reached (PPO Rollout Boundary)
    par Concurrent Background Updates
        PPO->>PPO: 10 Epochs x 4 Minibatches (GAE advantage update)
    and
        DL->>DL: Samples Minibatches of 32 from ReplayBuffer (Continuous)
    end
```

### 6.3 Alignment & Synchronization Guarantees
1. **Identical Reward Formulation**: Both modules compute reward from the exact same mathematical formula ($\lambda_{\text{crash}}=10, \lambda_{\text{novelty}}=1$). High-yield mutations simultaneously credit PPO's operator choice and DL's seed prioritization choice.
2. **Lock-Step State Sampling**: When a seed produces novel coverage, `delta_edges` increases both the PPO deferred reward $R_{t-1}$ and the DL transition reward $R_{\text{DL}}$.
3. **Decoupled Update Schedules**: 
   - PPO is **on-policy**: it must wait for exactly 128 rollouts and train synchronously before collecting new policy samples.
   - DL is **off-policy**: its transitions remain valid indefinitely in the 50,000 circular replay buffer. Thus, temporary variations in AFL++ execution speed do not destabilize DQN training.

---

## 7. Hyperparameter Master Reference Table

All hyperparameters across `dl_seed_optimizer/config.py`:

```python
# dl_seed_optimizer/config.py
VOCAB_SIZE         = 65537    # AFL++ edge space (65536) + padding (0)
EMBED_DIM          = 32       # Edge token embedding dimension
GRU_HIDDEN         = 128      # GRU hidden units / latent seed vector dim
GRU_LAYERS         = 1        # Single-layer unidirectional GRU
GRU_BIDIRECTIONAL  = False    # Forward causal order only
DQN_HIDDEN         = 64       # DQN MLP hidden layer dimension
LEARNING_RATE      = 0.001    # Adam learning rate alpha (paper-specified)
GAMMA              = 0.95     # Discount factor gamma (paper-specified)
BUFFER_CAPACITY    = 50000    # Replay buffer maximum transitions
BATCH_SIZE         = 32       # Training minibatch size
TARGET_SYNC        = 1000     # Gradient steps between target network hard syncs
MIN_BUFFER_SIZE    = 1000     # Warmup buffer occupancy before training begins
TRAIN_INTERVAL     = 4        # Gradient step cadence
MAX_GRAD_NORM      = 1.0      # Gradient clipping norm
LAMBDA_CRASH       = 10.0     # Crash discovery reward coefficient
LAMBDA_NOVELTY     = 1.0      # Novel coverage reward coefficient
ACCEPT_PERCENTILE  = 50.0     # Percentile threshold for seed prioritization
EPSILON_START      = 0.10     # Exploration rate start
EPSILON_MIN        = 0.01     # Exploration rate floor
EPSILON_DECAY      = 0.9995   # Multiplicative decay per gradient step
DL_SOCKET_PATH     = "/tmp/afl_dl_bridge.sock"
TRACE_DIR          = "/dev/shm/afl_dl_traces"
```

---

## 8. Source Code Cross-Reference Map

| Component | File | Key Class / Function | Purpose |
|---|---|---|---|
| **Configuration** | [`config.py`](file:///home/captainalan2/Research/dl_seed_optimizer/config.py) | `DLConfig` | Validated hyperparameters, paths, and architecture parameters |
| **Tokenization** | [`tokenizer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/tokenizer.py) | `tokenize_fixed()`, `pad_traces()` | Maps edge IDs to tokens, pads sequences |
| **Trace File I/O** | [`trace_reader.py`](file:///home/captainalan2/Research/dl_seed_optimizer/trace_reader.py) | `read_trace()`, `write_trace()` | Fast binary parsing of `/dev/shm` trace files |
| **Neural Models** | [`models.py`](file:///home/captainalan2/Research/dl_seed_optimizer/models.py) | `SeedEncoder`, `DQNHead`, `SeedQNetwork` | PyTorch embedding, GRU sequence encoder, DQN MLP |
| **Replay Buffer** | [`replay_buffer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/replay_buffer.py) | `ReplayBuffer`, `collate_transitions()` | Thread-safe circular buffer, batch padding |
| **DQN Trainer** | [`trainer.py`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py) | `DQNTrainer.train_step()` | Huber loss computation, Adam optimization, target sync |
| **Reward Function** | [`reward.py`](file:///home/captainalan2/Research/dl_seed_optimizer/reward.py) | `compute_dl_reward()` | Python implementation of aggregator reward formula |
| **Production Daemon** | [`dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py) | `DLDaemon`, `BackgroundDQNWorker` | IPC socket server, Q-value cache, async training thread |
| **C Trace Collector** | [`trace_collector.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/trace_collector.c) | `trace_extract_from_bitmap()`, `trace_flush()` | Extracts edge sets from AFL++ bitmap and dumps to `/dev/shm` |
| **C Mutator Hooks** | [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c) | `afl_custom_queue_get()`, `replenish_action_queue()` | Queries DL daemon for seed prioritization and sends rewards |
| **IPC Protocol** | [`protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h) | `trace_submit_msg`, `trace_score_msg`, `dl_reward_msg` | Binary wire formats for UNIX SOCK_SEQPACKET IPC |
