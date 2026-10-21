# `dl_seed_optimizer/` Code Breakdown

A file-by-file walkthrough of the deep-learning seed optimizer: what each file does, how control and data flow through it, and what role it plays in the fuzzer.

**In scope:** `__init__.py`, `config.py`, `tokenizer.py`, `trace_reader.py`, `models.py`, `replay_buffer.py`, `reward.py`, `trainer.py`, `dl_daemon.py`.
**Ignored as requested:** `tests/`, `__pycache__/`, `Actions.md`, `architecture.md`, `ArchitectureDL.pdf`.
**Method:** every in-scope file was read in full. Four runtime claims in section 7 were checked by running the code (F1, F4, the CPU/GPU timings, and the checkpoint round-trip). Where a finding depends on the C mutator, it was checked against `adaptive-fuzzer/c_mutator/` source and is marked "upstream". Nothing was modified.

## Contents

1. [What this package is](#1-what-this-package-is)
2. [How the package runs](#2-how-the-package-runs)
3. [Dependency map](#3-dependency-map)
4. [File-by-file breakdown](#4-file-by-file-breakdown)
5. [End-to-end flows](#5-end-to-end-flows)
6. [Shapes, constants and measured timings](#6-shapes-constants-and-measured-timings)
7. [Findings noticed while reading](#7-findings-noticed-while-reading)

---

## 1. What this package is

`dl_seed_optimizer` is the deep-learning half of the adaptive fuzzer. It answers one question: **is this queue entry worth fuzzing now?**

- AFL++ asks at every queue switch (`afl_custom_queue_get`).
- The package turns the seed's coverage trace into a single score `Q`, using an embedding, a GRU and a small MLP.
- It replies **accept** or **skip**, based on whether `Q` is in the top half of recent scores, with some random exploration.
- It learns online with DQN. Rewards arrive from the C mutator after fuzzing, and training runs on a background thread so it never blocks AFL++.

It is independent of `ppo_scheduler`. It has its own socket (`/tmp/afl_dl_bridge.sock`) and shares no weights or state. The only link is that both use the same reward formula.

Unlike `ppo_scheduler`, there is **no offline training script, mock environment or evaluation script**. The only way this module learns is live, inside `dl_daemon.py`.

---

## 2. How the package runs

```mermaid
flowchart LR
    subgraph AFL["AFL++ process (libmutator.so)"]
        Q["afl_custom_queue_get()"]
        R["replenish_action_queue()<br/>sends rewards"]
    end
    SHM[("/dev/shm/afl_dl_traces/<br/>N.trace")]
    subgraph DAEMON["dl_daemon.py"]
        IPC["IPC thread<br/>DLDaemon.handle_client"]
        W["BackgroundDQNWorker thread"]
    end
    Q -- "write trace" --> SHM
    Q -- "MSG_TRACE_SUBMIT" --> IPC
    IPC -- "read" --> SHM
    IPC -- "MSG_TRACE_SCORE: Q, accept" --> Q
    R -- "MSG_DL_REWARD" --> IPC
    IPC -- "push Transition" --> RB["ReplayBuffer"]
    RB --> W
    W --> TR["DQNTrainer<br/>online net + target net"]
    IPC -. "forward pass" .-> TR
```

| Piece | Where | Role |
|---|---|---|
| Entry point | `python -m dl_seed_optimizer.dl_daemon` | Builds a `DLDaemon`, optionally loads a checkpoint, starts the worker thread, serves the socket |
| Data in | Trace files and socket messages from the C mutator | Seeds' coverage and the reward after fuzzing them |
| Data out | `MSG_TRACE_SCORE` replies; checkpoint file on shutdown | Accept/skip verdicts for AFL++ |

---

## 3. Dependency map

Imports inside the package, from the leaves up:

```
config.py            (no internal imports)
tokenizer.py         (no internal imports)
trace_reader.py      (no internal imports)
reward.py            (no internal imports)
  models.py          (config, tokenizer.PAD_TOKEN_ID)
  replay_buffer.py   (config)
    trainer.py       (config, models, replay_buffer)
      dl_daemon.py   (config, models, replay_buffer.Transition, reward, tokenizer, trace_reader, trainer
                      + external ipc_bridge.server_python.socket_server)
```

`dl_daemon.py` is the only file that reaches outside the package. It adds `Research/` and `adaptive-fuzzer/ipc_bridge/` to `sys.path` and imports the packet codecs and `IPCServer` from `server_python.socket_server`.

---

## 4. File-by-file breakdown

### 4.1 `__init__.py`

A docstring summarising the pipeline (trace → tokens → Embedding → GRU → MLP → Q), `__version__ = "0.1.0"`, and an `__all__` list of the submodule names. It contains no logic.

---

### 4.2 `config.py`: central hyperparameters

**Purpose.** One validated dataclass, `DLConfig`, that every module reads.

| Group | Fields (default) |
|---|---|
| Vocabulary | `VOCAB_SIZE=65537` (0 = padding, 1..65536 = edge IDs) |
| Network | `EMBED_DIM=32`, `GRU_HIDDEN=128`, `GRU_LAYERS=1`, `GRU_BIDIRECTIONAL=False`, `DQN_HIDDEN=64` |
| DQN | `LEARNING_RATE=0.001`, `GAMMA=0.95`, `BUFFER_CAPACITY=50000`, `BATCH_SIZE=32`, `TARGET_SYNC=1000`, `MIN_BUFFER_SIZE=1000`, `TRAIN_INTERVAL=4`, `MAX_GRAD_NORM=1.0` |
| Reward | `LAMBDA_CRASH=10.0`, `LAMBDA_NOVELTY=1.0` |
| Accept policy | `ACCEPT_PERCENTILE=50.0`, `EPSILON_START=0.1`, `EPSILON_MIN=0.01`, `EPSILON_DECAY=0.9995` |
| IPC | `DL_SOCKET_PATH="/tmp/afl_dl_bridge.sock"`, `TRACE_DIR="/dev/shm/afl_dl_traces"` |
| Misc | `DEVICE=None`, `CHECKPOINT_DIR="dl_checkpoints"`, `LOG_INTERVAL=100`, `SEED=42` |

**Code flow.**
1. Construction runs `__post_init__`, which calls `_validate()`.
2. `_validate()` raises `ValueError` for: `VOCAB_SIZE<2`; `EMBED_DIM`, `GRU_HIDDEN`, `GRU_LAYERS` or `DQN_HIDDEN` below 1; `LEARNING_RATE` outside `(0,1]`; `GAMMA` outside `(0,1]`; `BUFFER_CAPACITY < BATCH_SIZE`; `MIN_BUFFER_SIZE < BATCH_SIZE`; `TARGET_SYNC<1`; `ACCEPT_PERCENTILE` outside `(0,100]`; `EPSILON_START` outside `[0,1]`; `EPSILON_MIN` outside `[0,EPSILON_START]`.
3. `resolve_device()` returns `DEVICE` if set, otherwise `"cuda"` when available, else `"cpu"`.

The comments tag each value as paper-specified or an implementation choice. Only `LEARNING_RATE` (0.001) and `GAMMA` (0.95) are paper-specified.

---

### 4.3 `tokenizer.py`: edge IDs to tokens

**Purpose.** Convert AFL++ edge IDs (uint16, 0..65535) into the integer tokens the embedding table expects.

| Symbol | What it does |
|---|---|
| `PAD_TOKEN_ID = 0`, `VOCAB_SIZE = 65537` | Constants. Token 0 is padding; token = `edge_id + 1`. |
| `tokenize_fixed(edge_ids)` | Casts to int64. An empty input returns an empty `LongTensor`. Raises `ValueError` if any value is outside `[0, 65535]`. Otherwise returns `LongTensor(edge_ids + 1)`. |
| `detokenize_fixed(tokens)` | Reverse mapping (`token − 1`); padding becomes −1. |
| `pad_traces(token_lists)` | Right-pads a list of tensors to the longest and returns `(padded, lengths)`. |

The vocabulary is fixed because AFL++ edge IDs are bounded by the map size, so out-of-vocabulary tokens cannot occur.

---

### 4.4 `trace_reader.py`: reading trace files

**Purpose.** Parse the binary trace files that the C `trace_collector.c` writes to `/dev/shm`.

**File format** (little-endian): `uint32 seed_id | uint32 trace_len | uint16 edge_ids[trace_len]`.

| Function | Behaviour |
|---|---|
| `trace_path(seed_id, dir)` | `<dir>/<seed_id>.trace` |
| `read_trace(path)` | Raises `FileNotFoundError` if missing; `ValueError` if the file is smaller than the 8-byte header or the body is shorter than `2 × trace_len`. Returns `(seed_id, np.uint16 array)` (a copy). |
| `read_trace_for_seed(seed_id, dir)` | Wrapper that returns `None` if the file is absent. |
| `write_trace(path, seed_id, edges)` | Writes the same format (creates parent dirs). The C side writes the real files; this exists for tests and offline use. |
| `list_available_traces(dir)` | Sorted seed IDs with a `.trace` file. |
| `ensure_trace_dir(dir)` | `makedirs(exist_ok=True)`. |

In the live path the daemon uses only `read_trace`. The path comes from the socket message, so the module's `DEFAULT_TRACE_DIR` is not used there.

---

### 4.5 `models.py`: the neural network

**Purpose.** Map a variable-length edge-token sequence to one scalar `Q`.

```
tokens [B, L]  (0 = pad)
  → Embedding(65537, 32, padding_idx=0)           [B, L, 32]
  → pack_padded_sequence(lengths, enforce_sorted=False)
  → GRU(32 → 128, 1 layer, unidirectional)        h_n [1, B, 128]
  → h_n[-1]                                       [B, 128]
  → Linear(128→64) → ReLU → Linear(64→1) → squeeze   [B]
```

| Class | Behaviour |
|---|---|
| `SeedEncoder` | Embedding + GRU. `forward(token_ids, lengths)` moves tokens to the embedding's device, embeds, packs with `lengths.cpu()`, runs the GRU, and returns the final hidden state `h_n[-1]`. No truncation. Default PyTorch initialisation (no custom init). |
| `DQNHead` | The MLP. `forward(latent)` returns `net(latent).squeeze(-1)`, giving shape `[B]`. |
| `SeedQNetwork` | Composes the two from a `DLConfig`. `forward(token_ids, lengths)` → `[B]`. `score_single(tokens)` is the inference helper: it adds a batch dimension, builds a length tensor on the right device, runs the forward pass under `no_grad`, and returns a Python float. |

`pack_padded_sequence` requires every length to be at least 1. See F1.

There is no action dimension. `Q` is a function of the seed's trace only, so this is a state-value network trained with a DQN-style target.

---

### 4.6 `replay_buffer.py`: experience storage

**`Transition`** (dataclass): `seed_id`, `trace_tokens`, `trace_len`, `reward`, `next_trace_tokens`, `next_trace_len`, `done`. There is no action field, because choosing the seed *is* the action.

**`collate_transitions(batch)`** builds the tensors for one training step:
- Pads current traces and next traces separately to the longest in the batch (`pad_sequence`, padding 0).
- Returns `tokens`, `lengths`, `rewards`, `dones` (float 0/1), `next_tokens`, `next_lengths`.

**`ReplayBuffer`**
- A Python list used as a circular buffer. `push` appends until `capacity`, then overwrites at `_position` (FIFO).
- `sample(n)` returns `random.sample` of up to `n` entries and raises on an empty buffer.
- `is_ready(min_size)`, `__len__`, `total_pushed` and `clear()` are the other methods.
- A single `threading.Lock` guards every method, so the IPC thread can push while the worker samples.

---

### 4.7 `reward.py`: reward formula

`compute_dl_reward(prev_total_edges, curr_total_edges, prev_crashes, curr_crashes, total_execs)`:

```
delta_cov = max(0, curr_total_edges − prev_total_edges)
R = delta_cov / ln(e + total_execs)  +  10·[curr_crashes > prev_crashes]  +  1·[delta_cov > 0]
```

It raises on negative `total_execs`. The coefficients are module constants (10.0 and 1.0) that must match `aggregator.c`.

Two helpers, `compute_dl_reward_from_snapshot` (dict wrapper) and `normalize_reward` (running-stat z-score), are not used by the daemon.

---

### 4.8 `trainer.py`: DQN training

**`DQNTrainer`** owns everything that learns.

**Construction.**
- `online_net` and `target_net` are both `SeedQNetwork`s. The target starts as a copy of the online net and stays in eval mode.
- Adam optimiser (`lr=0.001`) on the online net only, `SmoothL1Loss` (Huber), and a `ReplayBuffer(50000)`.
- Counters: `gradient_steps`, `model_version`, and `epsilon` (starts at 0.1).

**`train_step()`**, called repeatedly by the worker thread:

```
if len(buffer) < MIN_BUFFER_SIZE (1000): return None
batch  = buffer.sample(32);  data = collate_transitions(batch);  move to device
q      = online_net(tokens, lengths)                          # [32]
with no_grad:
    q_next   = target_net(next_tokens, next_lengths)
    q_target = reward + 0.95 · q_next · (1 − done)
loss   = Huber(q, q_target)
zero_grad → backward → clip_grad_norm_(1.0) → Adam step
gradient_steps += 1
if gradient_steps % 1000 == 0: hard-copy online → target; model_version += 1
epsilon = max(0.01, epsilon · 0.9995)
log every 100 steps;  return metrics dict
```

`TRAIN_INTERVAL` is never read here (see F4).

**Checkpointing.** `save_checkpoint` stores online net, target net, optimiser, `gradient_steps`, `model_version` and `epsilon`. It does not store the config, so the loader must use the same `DLConfig`. `load_checkpoint` uses `weights_only=False` and restores everything. A save and load round-trip works (checked).

---

### 4.9 `dl_daemon.py`: the live service

#### `BackgroundDQNWorker`
A daemon thread that loops forever:
- Calls `trainer.train_step()`.
- If it returned metrics, checks whether `model_version` rose (a target sync) and if so calls `on_sync_callback`, then sleeps **1 ms**.
- If it returned `None` (buffer below 1000), sleeps **20 ms**.
- On any exception it logs the error and sleeps 50 ms, then keeps looping.

#### `DLDaemon`
State:
- `trainer` (the networks, buffer, ε).
- `q_cache`: `{(seed_id, model_version): Q}`, behind `cache_lock`.
- `recent_q_values`: the last 500 non-exploration scores, behind `ranking_lock`.
- `seed_traces`: `{seed_id: (tokens, length)}`, behind `seed_traces_lock`. Used to build transitions later. Never trimmed.
- `last_seed_id`, the `IPCServer`, and the optional worker thread.

Construction loads a checkpoint if one exists, starts the worker if training is enabled, and runs a warm-up forward pass.

| Method | Behaviour |
|---|---|
| `_warmup()` | One dummy forward pass on a random 16-token trace. |
| `_on_target_sync()` | Clears `q_cache`. Because cache keys already include `model_version`, this only frees memory. |
| `score_trace(seed_id, edges)` | Cache lookup by `(seed_id, model_version)`. On a miss: an empty trace gives `Q = 0.0`; otherwise tokenise and run `score_single` under `no_grad`. Stores and returns. |
| `should_accept(q)` | With probability ε, return accept (and do **not** record `q`). Otherwise append `q` to the 500-long window; if fewer than 10 samples, accept; else threshold = the `(100 − ACCEPT_PERCENTILE)`-th percentile (the median by default) and accept if `q ≥ threshold`. |
| `handle_client(conn)` | The message loop below. |
| `serve_forever()` | Start the server, then loop `accept(timeout=0.5)` and call `handle_client` **inline**, so one AFL++ client at a time. |
| `stop()` | Stop the worker, save the checkpoint if a path was given, close the server. |

**`handle_client`, per message type:**

`MSG_TRACE_SUBMIT`
1. Unpack `seed_id` and `trace_path`.
2. `read_trace(path)`. On any exception, log at debug level and use an empty array.
3. Tokenise (empty gives a zero-length tensor) and store it in `seed_traces[seed_id]`. Remember the previous `last_seed_id`, then set `last_seed_id = seed_id`.
4. `q = score_trace(...)`, `verdict = should_accept(q)`.
5. Send `MSG_TRACE_SCORE(q, verdict)`.

`MSG_DL_REWARD`
1. Unpack `seed_id`, `delta_edges`, `found_crash`, `total_execs`.
2. `reward = compute_dl_reward(prev_total_edges=0, curr_total_edges=delta_edges, prev_crashes=0, curr_crashes=found_crash, total_execs=...)`.
3. Under the lock, if `seed_id` is in `seed_traces` and there are at least 2 stored seeds: take the seed's stored trace as `s`. Choose the next trace as `seed_traces[last_seed_id]` if `last_seed_id != seed_id`, otherwise the **same** seed. Push `Transition(..., done = found_crash == 1)`.

Anything else logs an "unknown message type" warning. On disconnect the socket is closed and a summary is logged.

#### `main()`
Parses `--sock`, `--checkpoint`, `--no-train`, `-v`. It builds the daemon and installs SIGINT/SIGTERM handlers that call `daemon.stop()` and exit. Then it calls `serve_forever()`.

---

## 5. End-to-end flows

### 5.1 Scoring a seed (inference path)

```mermaid
sequenceDiagram
    participant A as AFL++ (queue_get)
    participant D as DLDaemon IPC thread
    participant C as Q-cache
    participant N as online SeedQNetwork
    A->>A: write N.trace to /dev/shm
    A->>D: MSG_TRACE_SUBMIT(seed_id, path)
    D->>D: read_trace → edges → tokenize_fixed
    D->>D: seed_traces[seed_id] = tokens; last_seed_id = seed_id
    D->>C: lookup (seed_id, model_version)
    alt hit
        C-->>D: Q
    else miss
        D->>N: score_single(tokens)  (empty trace: Q = 0.0)
        N-->>D: Q
        D->>C: store
    end
    D->>D: should_accept(Q)  [ε-accept, else Q ≥ median of last 500]
    D-->>A: MSG_TRACE_SCORE(Q, accept)
```

### 5.2 Learning from a result (training path)

```mermaid
sequenceDiagram
    participant A as AFL++ (replenish)
    participant D as DLDaemon IPC thread
    participant B as ReplayBuffer
    participant W as Worker thread
    participant T as DQNTrainer
    A->>D: MSG_DL_REWARD(seed_id, delta_edges, found_crash, execs)
    D->>D: R = compute_dl_reward(...)
    D->>B: push(Transition(trace, R, next_trace, done))
    loop forever
        W->>T: train_step()
        T->>B: sample 32 (once ≥ 1000 stored)
        T->>T: TD target from target net, Huber loss, Adam step
        opt every 1000 steps
            T->>T: target ← online; model_version++
            W->>D: on_sync_callback → clear Q-cache
        end
    end
```

### 5.3 Threads and locks

| Shared object | Written by | Read by | Protection |
|---|---|---|---|
| `ReplayBuffer` | IPC thread (`push`) | Worker (`sample`) | Internal lock |
| `q_cache` | IPC thread, sync callback (worker thread) | IPC thread | `cache_lock` |
| `recent_q_values` | IPC thread | IPC thread | `ranking_lock` |
| `seed_traces`, `last_seed_id` | IPC thread | IPC thread | `seed_traces_lock` |
| `online_net` weights | Worker (`optimizer.step`) | IPC thread (forward) | **None** |
| `trainer.epsilon`, `model_version` | Worker | IPC thread | **None** (plain attribute reads) |

---

## 6. Shapes, constants and measured timings

| Item | Value |
|---|---|
| Network input | `tokens [B, L]` int64, `lengths [B]` |
| Embedding | 65537 × 32 (about 2.1 M parameters, 8.4 MB) |
| GRU | 32 → 128, 1 layer |
| Head | 128 → 64 → 1 |
| Output | `Q [B]` |
| Replay | 50,000 transitions, batch 32, start at 1,000 |
| Target sync | every 1,000 gradient steps |
| ε | 0.1 → 0.01 by ×0.9995 per gradient step (floor after about 4,600 steps) |
| Reward range | 0 up to about 11 per transition, so Q targets can approach `r / (1 − 0.95)` |
| Messages | `MSG_TRACE_SUBMIT` / `MSG_TRACE_SCORE` / `MSG_DL_REWARD` |

**Measured on this machine** (12 cores, CUDA available, 200-edge traces, batch 32, defaults):

| Device | Time per `train_step` | Implied steps/s |
|---|---|---|
| CUDA | **11.0 ms** | about 85 (the worker adds a 1 ms sleep) |
| CPU | **553 ms** | about 2 |

With `DEVICE=None` the daemon picks CUDA when it exists. On a CPU-only host, the CPU figure applies, and the training thread would also compete with AFL++ for cores.

---

## 7. Findings noticed while reading

These are observations only. No code was changed. "Verified by running" means the behaviour was reproduced, not just read.

| ID | Sev | Where | Finding |
|---|---|---|---|
| **F1** | **High** | `dl_daemon.py` (reward handler), `models.py` | **An empty trace poisons training.** When `read_trace` fails or the C side wrote zero edges, the daemon still pushes a transition with `trace_len = 0`. Scoring tolerates this (`Q = 0.0`), but `pack_padded_sequence` raises `RuntimeError: Length of all samples has to be greater than 0` for any batch that includes it. *Verified by running:* with 1 empty-trace transition among 1,000, 10 of 300 training steps failed (about 3%, matching 32/1000). Each failure is caught by the worker, which logs an error and sleeps 50 ms. The bad entry stays in the buffer until 50,000 later pushes overwrite it, and more empty traces make it worse. Fix: skip zero-length traces when pushing (and/or guard in `collate_transitions`). |
| **F2** | High | `dl_daemon.py` reward handler | **The "next" trace is almost always the current one.** The next trace is `seed_traces[last_seed_id]`, and `last_seed_id` only changes at a queue switch. For rewards sent while fuzzing a seed, `last_seed_id == seed_id`, so the code falls back to the same trace. The TD target becomes `r + γ·Q_target(same trace)`, and Q drifts toward `r / (1 − γ)` for each seed instead of learning the value of moving to a different seed. `done` is also derived from `found_crash` (see F3). |
| **F3** | High | upstream, `mutator.c` / `aggregator.c` | **The crash flag and seed ID in `MSG_DL_REWARD` are wrong.** `agg_compute_reward` overwrites `prev_crashes` and `prev_entry` with the current snapshot, and only afterwards does `mutator.c` compute `found_crash = saved_crashes > agg.prev_crashes` and `seed_id = agg.prev_entry`. So `found_crash` is always 0 and `seed_id` is the *current* entry, not the one just fuzzed. This module therefore never sees the ×10 crash reward and never gets `done = True`. |
| **F4** | High | `trainer.py`, `dl_daemon.py` | **Training speed is not tied to incoming data.** `TRAIN_INTERVAL = 4` is defined in `config.py` and read nowhere. The worker calls `train_step()` back to back with a 1 ms sleep. *Measured:* 11 ms per step on this GPU, about 85 steps/s. If transitions arrive about once per 8 executions, roughly 25/s at 200 execs/s (an assumption from the paper's throughput, not measured), that is about 3–4 gradient steps per new transition against the intended 0.25. Each sample is reused many times, and the target-sync and ε schedules follow wall-clock time, not data. On CPU a step takes 553 ms. |
| **F5** | Med | `dl_daemon.py` `score_trace` | **Cached scores can be stale.** The cache key includes `model_version`, which changes only every 1,000 gradient steps, while the online network changes every step. A cached `Q` can be up to 1,000 updates old. Clearing the cache on sync only frees memory, since old-version keys can never be hit again. |
| **F6** | Med | `dl_daemon.py` `should_accept`, `config.py` | **ε means "accept anyway", and its schedule differs from the docs.** The config docstring says ε decays "per episode" and picks "a random seed"; the code decays per gradient step and simply accepts the current seed. Scores from ε-accepted seeds are not added to the 500-score window. ε reaches its floor after about 4,600 steps (about a minute at 85 steps/s). |
| **F7** | Med | `dl_daemon.py` | **`seed_traces` is never trimmed.** Every submitted seed keeps its token tensor (int64, 8 bytes per edge) for the life of the process, and every transition in the 50,000-entry buffer keeps references to its traces as well. Memory grows with the number of distinct seeds and trace lengths. This is a computed bound, not a measurement. |
| **F8** | Med | `trainer.py` / `dl_daemon.py` | **No lock between inference and training.** The IPC thread reads `online_net` weights while the worker updates them in place. Both threads call `.eval()` / `.train()` on the same module. The network has no dropout or batch-norm, so the mode flags are harmless, but inference can still see half-updated weights. On CUDA both threads use one module concurrently. |
| **F9** | Low | `dl_daemon.py` | **Service robustness.** One client at a time (the handler runs inline in the accept loop). `stop()` runs from the signal handler and again from `serve_forever`'s `finally`, so the checkpoint is written twice. The checkpoint is written only at shutdown, never periodically, and the config is not stored in it. The checkpoint round-trip itself works. `DLConfig` is not checked on load. |
| **F10** | Low | various | **Dead or duplicated code.** `TRAIN_INTERVAL` (unused); `detokenize_fixed`, `normalize_reward`, `compute_dl_reward_from_snapshot`, `read_trace_for_seed`, `ensure_trace_dir` (unused outside tests); `pad_traces`, `write_trace` and `list_available_traces` appear only in docstrings and tests; the `prev_seed` local in the submit handler is assigned but never used. `VOCAB_SIZE` is defined in both `config.py` and `tokenizer.py`, and the trace directory in `config.py`, `trace_reader.py` and the C side. |
| **F11** | Low | `trace_reader.py`, upstream | **"Order they were recorded" is not what the C side writes.** `trace_collector.c` builds the trace by scanning the AFL++ bitmap from index 0 upward and appending every non-zero entry. The GRU therefore receives a *sorted set of edge indices*, not an execution-ordered path. It also runs at queue-switch time, so the bitmap is from whatever input ran last, not necessarily the candidate seed. No hit counts or fault flags are included. |
| **F12** | Low | `dl_daemon.py` | **Reward call is awkward but works.** `compute_dl_reward(prev=0, curr=delta_edges, prev_crashes=0, curr_crashes=found_crash)` uses the "total edges" arguments to carry a delta and a 0/1 flag as a crash count. The result is correct only because of how the formula is written. The delta itself comes from a per-sample bitmap comparison upstream (the baseline is the previous sampled run, not cumulative coverage). |

**Where this matters for the paper comparison.** F2, F3 and F4 weaken the learning signal. F11 means the recurrent encoder is not seeing temporal order. Against the paper, the module also differs from Algorithm 1 in three places: it trains continuously instead of every M iterations on a dataset D, it filters seeds with an accept/skip threshold instead of ranking the queue, and it has no action dimension or `max` over next actions in its Q target.
