# `ppo_scheduler/` Code Breakdown

A file-by-file walkthrough of the PPO mutation-strategy scheduler: what each file does, how control and data flow through it, and what role it plays in the overall system.

**In scope:** `__init__.py`, `config.py`, `state_preprocessor.py`, `networks.py`, `buffer.py`, `losses.py`, `agent.py`, `environment.py`, `train.py`, `evaluate.py`, `ppo_daemon.py`, `checkpoints/`.
**Ignored as requested:** `tests/`, `Actions.md`, `architecture.md`, `archittecturePlan.pdf`. `__pycache__/` is build output and is ignored too.
**Method:** every in-scope file was read in full. The one runtime claim in this document, the checkpoint-load failure in finding F1, was reproduced by running it. Nothing was modified.

## Contents

1. [What this package is](#1-what-this-package-is)
2. [The two ways the package is used](#2-the-two-ways-the-package-is-used)
3. [Dependency map](#3-dependency-map)
4. [File-by-file breakdown](#4-file-by-file-breakdown)
5. [End-to-end flows](#5-end-to-end-flows)
6. [Shapes and constants cheat-sheet](#6-shapes-and-constants-cheat-sheet)
7. [Findings noticed while reading](#7-findings-noticed-while-reading)

---

## 1. What this package is

`ppo_scheduler` is the reinforcement-learning half of the adaptive fuzzer. It answers one question: **given what the fuzzer currently knows, which of K mutation operators should be applied next?**

- It implements a standard **PPO-Clip actor-critic** with GAE advantages.
- The **state** is a fixed 192-float vector: 128 coverage bits, then 64 floats of operator history and telemetry.
- The **action** is an integer in `[0, K)`, an index into the mutation operator pool.
- The **reward** is supplied from outside, either by the mock environment or by the C aggregator.

Everything is plain PyTorch and NumPy. There is no AFL++ code in the package. The only link to the fuzzer is the socket glue in `ppo_daemon.py`.

---

## 2. The two ways the package is used

```mermaid
flowchart LR
    subgraph OFFLINE["Offline / development"]
        T["train.py"] --> E["environment.py<br/>MockMutationEnvironment"]
        T --> A
        EV["evaluate.py"] --> E
        EV --> A
    end
    subgraph LIVE["Live fuzzing"]
        D["ppo_daemon.py"] --> A
        C["AFL++ + libmutator.so<br/>(unix socket)"] <--> D
    end
    A["agent.py<br/>PPOAgent"] --> N["networks.py"]
    A --> L["losses.py"]
    A --> B["buffer.py"]
    A --> S["state_preprocessor.py"]
    N --> CFG["config.py"]
    B --> CFG
    S --> CFG
    E --> S
```

| Mode | Entry point | Data source | Purpose |
|---|---|---|---|
| **Offline** | `python -m ppo_scheduler.train` / `.evaluate` | `MockMutationEnvironment` (random simulator) | Smoke-test the learning code, produce checkpoints, sanity-check behaviour with no fuzzer running |
| **Live** | `python -m ppo_scheduler.ppo_daemon` | Real `MSG_MUT_REQ` packets from the C mutator | Serve operator choices to AFL++ and learn online from real feedback |

Both modes call the same `PPOAgent`. Only the data source and the driver loop differ.

---

## 3. Dependency map

Imports inside the package, from the leaves up:

```
config.py                       (no internal imports)
  ├── state_preprocessor.py     (config)
  ├── networks.py               (config)
  ├── buffer.py                 (config)
  ├── losses.py                 (no internal imports, only torch)
  └── environment.py            (config, state_preprocessor)
        agent.py                (buffer, config, losses, networks, state_preprocessor)
          ├── train.py          (agent, buffer, config, environment, state_preprocessor)
          │     └── evaluate.py (agent, config, environment, state_preprocessor, train.seed_everything)
          └── ppo_daemon.py     (agent, buffer, config + external ipc_bridge.server_python)
```

`ppo_daemon.py` is the only file that reaches outside the package. It adds `Research/` and `adaptive-fuzzer/ipc_bridge/` to `sys.path` and imports `server_python.socket_server`.

---

## 4. File-by-file breakdown

### 4.1 `__init__.py`

One line, a docstring. It only marks the directory as a package so `from ppo_scheduler.x import ...` works.

---

### 4.2 `config.py`: central hyperparameters

**Purpose.** One validated dataclass, `PPOConfig`, that every other module reads. The docstring says no values are hard-coded elsewhere (see F8 for exceptions).

**Contents.**

| Group | Fields (default) |
|---|---|
| State | `STATE_DIM=192` |
| Actions | `ACTION_DIM=8` (the daemon overrides this to 14) |
| Returns | `GAMMA=0.95`, `GAE_LAMBDA=0.95` |
| PPO | `CLIP_EPSILON=0.2`, `ROLLOUT_LENGTH=128`, `PPO_EPOCHS=10`, `MINIBATCH_SIZE=32` |
| Optimisers | `ACTOR_LR=3e-4`, `CRITIC_LR=1e-3`, `MAX_GRAD_NORM=0.5` |
| Loss weights | `VALUE_COEF=0.5`, `ENTROPY_COEF=0.01` |
| Reward weights | `LAMBDA_CRASH=10.0`, `LAMBDA_NOVELTY=1.0` |
| Misc | `COVERAGE_WINDOW=100`, `DEVICE=None`, `LOG_INTERVAL=10`, `SEED=42`, `CHECKPOINT_DIR="checkpoints"` |

**Code flow.**
1. Construction triggers `__post_init__` → `_validate()`.
2. `_validate()` raises `ValueError` if `STATE_DIM != 192`, `ACTION_DIM` is outside `[2, 16]`, `GAMMA` is outside `(0, 1]`, `GAE_LAMBDA` is outside `[0, 1]`, or any of `CLIP_EPSILON`, `ROLLOUT_LENGTH`, `PPO_EPOCHS`, `MINIBATCH_SIZE` is not positive.
3. `resolve_device()` returns `DEVICE` if set, otherwise `"cuda"` when available, else `"cpu"`.

**Why 16 is the action cap.** The state layout reserves 16 slots per operator-indexed block, so more than 16 operators would not fit.

---

### 4.3 `state_preprocessor.py`: state contract, hashing, normalisation

**Purpose.** Defines the 192-D layout, validates states, normalises the continuous part, and provides the helpers the mock environment uses to fake coverage. This is the gatekeeper between raw state and network.

**Layout constants** (lines 35–43):

```
COVERAGE_SLICE [0:128]   binary
USAGE_SLICE    [128:144]
SUCCESS_SLICE  [144:160]
LAST_OP_SLICE  [160:176] one-hot or all zero
TELEM_SLICE    [176:192]
```

**Components.**

| Symbol | Lines | What it does |
|---|---|---|
| `_murmur3_32(key)` | 50–79 | Pure-Python MurmurHash3 for a 4-byte key with seed 0. Deterministic across processes, unlike Python's `hash()`. |
| `edge_to_bin(edge_id)` | 82–94 | `murmur3(edge) & 127`, giving a bin in `[0,127]`. Collisions are accepted. |
| `CoverageTracker` | 101–145 | Keeps a deque of per-execution edge sets (max `W=100`). `record_edge()` adds to the current execution, `commit_execution()` pushes the set and evicts the oldest, and `get_coverage_bits()` returns a 128-float vector with a 1 for every bin hit by any edge in the window. Used only by the mock environment. |
| `RunningNormalizer` | 152–209 | Welford online mean and variance for a vector. `update(x)` adds a sample. `normalize(x)` returns `(x-mean)/(std+eps)` without modifying the stats. `std` is `sqrt(M2/(n-1)+eps)`, and is 1 while `n<2`. `M2` starts at ones, so the variance has a prior of 1. `state_dict` and `load_state_dict` support checkpointing. |
| `validate_state(state, action_dim)` | 216–278 | Raises on wrong type, shape other than `(192,)`, any non-finite value, non-binary coverage, or a last-op slice that is not all-zero or a single 1.0 below `action_dim`. |
| `StatePreprocessor` | 285–357 | The object the agent uses. `process(state)` calls `validate`, then `normalize`, then `torch.from_numpy`. |

**`StatePreprocessor` behaviour.**
- Coverage `[0:128]` is never touched.
- The continuous block `[128:192]` (64 floats) goes through the `RunningNormalizer`.
- It has a `_training` flag. In `train_mode()`, `normalize()` first calls `normalizer.update(...)` on the incoming sample and then normalises. In `eval_mode()` the stats are frozen.
- The normaliser spans the whole 64-float block even though it covers four semantic slices.

---

### 4.4 `networks.py`: actor and critic

**Purpose.** The two function approximators.

```
Actor : Linear(192→256) Tanh Linear(256→256) Tanh Linear(256→K)   → logits
Critic: Linear(192→256) Tanh Linear(256→256) Tanh Linear(256→1)   → V(s)
```

**Code flow.**
- Both are `nn.Sequential` MLPs built in `__init__` from `config.STATE_DIM` and `config.ACTION_DIM`.
- `_init_weights()` applies orthogonal init with gain 1.0 and zero biases to every linear layer. The actor's last layer is then re-initialised with gain **0.01**, so the initial logits are near zero and the initial policy is near uniform. The critic's last layer keeps gain 1.0.
- `Actor.get_distribution(x)` wraps the logits in `torch.distributions.Categorical`. This is the object the agent samples from and takes `log_prob` and `entropy` from.
- `Critic.forward` returns shape `(batch, 1)`.

The actor and critic share no layers. The file's docstring lists the exclusions: no RNN, attention, DQN or UCB.

---

### 4.5 `buffer.py`: rollout storage and GAE

**Purpose.** Holds exactly one rollout (`ROLLOUT_LENGTH=128` transitions) of on-policy data and turns it into advantages and returns.

**Storage.** Seven parallel Python lists: `_states`, `_actions`, `_rewards`, `_dones`, `_values`, `_old_log_probs`, `_next_states`. It stores **raw (un-normalised)** states, so normalisation happens once per update with frozen stats.

**Methods.**

| Method | Lines | Behaviour |
|---|---|---|
| `add(...)` | 54–85 | Appends a copy of each field. Raises `RuntimeError` if already at capacity. |
| `is_full()` | 87–89 | `len == ROLLOUT_LENGTH`. |
| `compute_returns_and_advantages(next_value, gamma, λ)` | 95–144 | GAE, described below. |
| `get_minibatches(batch_size)` | 150–203 | Shuffled minibatch generator over the stored rollout. **Not used by `PPOAgent.update`**, which does its own minibatching. |
| `clear()` / `__len__` | 209–222 | Reset or size. |

**GAE algorithm** (backward over `t = n-1 … 0`):

```
not_done = 1 - done[t]
next_val = next_value                    if t is the last step
         = values[t+1]                   otherwise      # stored V(s_{t+1}) from the next transition
delta    = r[t] + γ · next_val · not_done − V[t]
gae      = delta + γ · λ · not_done · gae
A[t]     = gae
returns  = A + V
A        ← (A − mean) / (std + 1e-8)                    # normalised after returns are computed
```

- `returns` use the **un-normalised** advantages, and the normalised copy is what the policy loss sees.
- A `done` flag cuts both the bootstrap and the carried advantage, so episodes do not leak into each other.
- Results are stored as float32 tensors on CPU in `_advantages` and `_returns`.

---

### 4.6 `losses.py`: PPO math

**Purpose.** Pure functions with no state, so they can be tested alone.

| Function | Formula |
|---|---|
| `ppo_policy_loss(new_lp, old_lp, adv, ε)` | `ratio = exp(new_lp − old_lp)`; `−mean(min(ratio·A, clamp(ratio, 1−ε, 1+ε)·A))` |
| `value_loss(pred, returns)` | `mse(pred.squeeze(-1), returns)` |
| `entropy_loss(dist)` | `dist.entropy().mean()` (a positive number) |
| `combined_loss(p, v, e, vc, ec)` | `p + vc·v − ec·e` |

Despite its name, `entropy_loss` returns the entropy itself. `combined_loss` subtracts it, which gives the exploration bonus.

---

### 4.7 `agent.py`: the PPO agent

**Purpose.** Ties networks, optimisers, preprocessor and losses together. It is the only class the drivers talk to.

**Construction** (49–71). It resolves the device and uses the supplied `StatePreprocessor` or makes one. It builds the actor and critic with **separate Adam optimisers** (`ACTOR_LR=3e-4`, `CRITIC_LR=1e-3`) and starts the `_step` counter at 0.

#### `select_action(state, deterministic=False)` (77–119)

```
state (np 192) ─► preprocessor.process()   validate + (update stats if training) + normalise
              ─► tensor (1,192)
              ─► actor.get_distribution()  → Categorical
                 deterministic ? argmax(probs) : sample()
              ─► log_prob of chosen action
              ─► critic(tensor) → V(s)
returns (action:int, log_prob:float, value:float)
```

It runs under `no_grad` and toggles `.eval()`/`.train()` on the networks. There is no dropout or batch-norm, so this has no functional effect.

#### `update(buffer)` (125–229)

1. `preprocessor.eval_mode()` freezes the normaliser.
2. It bootstraps `next_value = V(normalise(buffer._next_states[-1]))`, forced to 0 if the last transition was `done`.
3. It calls `buffer.compute_returns_and_advantages(next_value, γ, λ)`.
4. It normalises all stored states **once** and builds tensors for actions, old log-probs, advantages and returns.
5. For each of `PPO_EPOCHS=10`: it draws a fresh random permutation and slices it into minibatches of `MINIBATCH_SIZE=32`. For each minibatch:
   - Forward the actor to get the new distribution, `new_log_prob` and entropy, and the critic to get values.
   - Compute `p_loss`, `v_loss` and `total = p_loss + 0.5·v_loss − 0.01·entropy`.
   - Raise `RuntimeError` if `total` is non-finite.
   - Zero both optimisers, call `total.backward()`, clip the **joint** grad norm of actor and critic parameters to 0.5, and step both optimisers.
6. It calls `preprocessor.train_mode()`, increments `_step`, and returns the mean policy loss, value loss, entropy and total loss.

With 128 transitions this is 10 × 4 = **40 gradient steps** per update.
`old_log_probs` are never recomputed, as PPO requires.

#### `save` / `load` (235–281)

- `save` writes a dict with `version`, `state_dim`, `action_dim`, `step`, both networks' state dicts, both optimiser states, the normaliser stats and a copy of the config.
- `load` calls `torch.load`, then checks `state_dim == 192` and `action_dim == config.ACTION_DIM`, then restores everything.
- The stored `version` is written but never checked on load.
- See **F1**: `load` currently fails on this PyTorch version.

---

### 4.8 `environment.py`: mock mutation environment

**Purpose.** A stand-in for AFL++ so the learner can be developed and tested with no fuzzer. It is a random simulator with fixed per-operator probabilities. It is **not** a model of real fuzzing.

**Fixed tables** (64–69), 16 entries each: `_COVERAGE_PROB`, `_CRASH_PROB`, `_NOVELTY_PROB`. For example, operator 5 has the highest coverage probability (0.9), and operators 3 and 7 have elevated crash probability.

**`reset()`** clears the tracker, usage and success arrays, the last-op marker and all counters, then returns `_build_state()`.

**`step(action)`** (140–233):

1. Reject an action outside `[0, ACTION_DIM)`.
2. Draw `num_new_edges ~ Binomial(20, cov_p[action])`. Pick that many random edge IDs from `[0, 4096)` and record them in the `CoverageTracker`, then `commit_execution()`.
3. `cov_bits_now` is the number of set bins in the rolling window. `delta_coverage = cov_bits_now − prev`. This can be **negative** when bits leave the window.
4. Draw `i_crash` and `i_novelty` as Bernoulli from the operator's probabilities.
5. **Reward** = `delta_coverage + 10·i_crash + 1·i_novelty`.
6. Update the operator stats:
   - Usage: `usage *= 0.99; usage[a] += 1`.
   - Success EMA: `s[a] = 0.99·s[a] + 0.01·signal`, where `signal = 1` if crash, novelty or positive delta.
   - Set the last op, bump the simulated queue depth and the step counter.
7. `done = step_count ≥ max_steps` (default 500).
8. Return `(next_state, reward, done, info)`. `info` carries each reward component for testing.

**`_build_state()`** (239–260) assembles the 192-D vector:

| Slice | Source |
|---|---|
| `[0:128]` | `CoverageTracker.get_coverage_bits()` |
| `[128:144]` | usage, L1-normalised (`usage / (sum+1e-8)`) |
| `[144:160]` | success EMA |
| `[160:176]` | one-hot of the last op |
| `[176:192]` | `_build_telemetry()` |

**`_build_telemetry()`** (262–306) returns 16 bounded scalars. Some are real (queue depth, crash count, elapsed fraction, recent reward, mutation efficiency). Others are constant placeholders: exec rate 0.5, seed energy 0.5, time since crash 0.5, avg exec time 0.3, seed age 0.5, timeout rate 0, reserved 0.

---

### 4.9 `train.py`: offline training driver

**Purpose.** An end-to-end PPO loop against the mock environment. It is a development and smoke-test tool.

**Code flow** (`train(config, num_rollouts)`, 63–160):

```
seed_everything(config.SEED)                     # python, numpy, torch (+cuda)
preprocessor = StatePreprocessor; train_mode()
env, agent(config, preprocessor), buffer = MockMutationEnvironment, PPOAgent, RolloutBuffer
state = env.reset()

for rollout_idx in range(num_rollouts):
    for step in range(ROLLOUT_LENGTH):           # 128
        action, log_prob, value = agent.select_action(state)
        next_state, reward, done, info = env.step(action)
        buffer.add(state, action, reward, done, value, log_prob, next_state)
        update episode stats (reward, coverage, crashes, novelties, action histogram)
        state = next_state
        if done: log the finished episode into 20-wide deques; state = env.reset()
        if buffer.is_full():
            stats = agent.update(buffer); buffer.clear()
            every LOG_INTERVAL rollouts: print mean reward, coverage, crashes, novelties, losses, entropy, action counts
    every 50 rollouts: agent.save(CHECKPOINT_DIR/step_NNNN.pt)
```

- Episodes (500 steps) are not aligned with rollouts (128 steps). A rollout that ends mid-episode is bootstrapped from the critic's value of the last next-state.
- The CLI (`parse_args`) exposes `--num_rollouts`, `--action_dim` (default **8**), `--seed`, `--log_interval` and `--checkpoint_dir`. Only those four fields go into `PPOConfig`. Every other hyperparameter stays at its default.
- `seed_everything` is also imported by `evaluate.py`.

---

### 4.10 `evaluate.py`: deterministic evaluation

**Purpose.** Load a checkpoint and measure what the policy does when it always takes its most likely action.

**Code flow** (`evaluate`, 26–107):

1. Seed everything.
2. Create a `StatePreprocessor` in `eval_mode()`.
3. Build the agent and call `agent.load(checkpoint)`. This restores the training-time normaliser stats, so no statistics leak from evaluation.
4. Create the environment with `rng_seed = SEED + 9999`, a stream different from training.
5. For each episode, loop `select_action(state, deterministic=True)` (argmax) → `env.step` until `done`. Accumulate reward, final coverage, crash and novelty counts, and an action histogram.
6. Print per-episode lines and a summary dict: total reward, mean reward, mean coverage, total crashes, total novelties, action frequencies.

CLI: `--checkpoint` (required), `--num_episodes` (10), `--action_dim` (8), `--seed` (42).

---

### 4.11 `ppo_daemon.py`: the live bridge to AFL++

**Purpose.** The production entry point. It listens on a UNIX socket for the C mutator, answers each request with a batch of operator IDs, and learns from the rewards that arrive with later requests.

#### `BackgroundTrainer` (60–101)

- Holds a `queue.Queue(maxsize=4)` and a daemon thread running `_worker_loop`.
- `submit(buffer)` is non-blocking. If the queue is full it logs a warning and **drops that rollout**.
- The worker waits up to 0.5 s for a buffer, calls `agent.update(buf)`, and logs the elapsed time, loss and entropy. Exceptions are caught and logged.
- `stop()` clears the running flag and joins the thread for 1 s.

#### `decode_192d_state(coverage_vec_bytes, history_vec_floats, action_dim)` (104–115)

- `np.unpackbits` turns the 16 packed bytes into 128 floats in `{0, 1}`.
- The 64 history floats are copied as they are. They land at state indices 128–191.
- Defensive check: `hist[32:48]` (state `[160:176]`) must be all-zero or a valid one-hot, otherwise it is zeroed.
- Returns `concat(cov_bits, hist)`, which is 192-D.

#### `handle_client(...)` (118–211): the per-connection loop

For each received message:

**`MSG_MUT_REQ`**
1. `unpack_mut_req` gives `deferred_reward`, `queue_cur_changed`, `coverage_vec` and `history_vec`.
2. Decode the state `s_t`.
3. `agent.select_action(state)` gives the primary action, log-prob and value. It is then called `batch_size − 1` more times (default 7) to fill an 8-operator batch.
4. Send `MSG_MUT_RESP` immediately (the latency-critical path).
5. If training is enabled and a previous state exists, add the transition `(s_{t-1}, a_{t-1}, R_{t-1}, s_t, V_{t-1}, logπ_{t-1}, done = queue_cur_changed==1)`.
6. If the buffer is full, call `trainer.submit(buffer)` and start a fresh `RolloutBuffer`.
7. Remember the current state, primary action, log-prob and value for the next request.

**`MSG_SEED_QUERY`**: replies with the constant `q_value=0.85, accept=1`. This is a stub. Real seed scoring is done by `dl_seed_optimizer`.

Anything else logs an "unknown message type" warning. On disconnect the socket is closed and a summary is logged.

The reward therefore lags by one request: the reward in request *t* belongs to the action chosen at request *t−1*.

#### `main()` (214–274)

1. Parse `--sock`, `--batch-size` (8), `--checkpoint`, `--no-train`, `-v`.
2. `PPOConfig(ACTION_DIM=TOTAL_OPERATORS, ROLLOUT_LENGTH=128)`, where `TOTAL_OPERATORS` is 14 from the socket module.
3. Build the agent. If `--checkpoint` exists, call `agent.load` on it.
4. Unless `--no-train`, start a `BackgroundTrainer`.
5. Run one dummy `select_action` to warm up PyTorch.
6. Start the `IPCServer`. SIGINT/SIGTERM handlers stop the trainer, save the checkpoint if a path was given, and close the server.
7. Loop forever: `server.accept(timeout=1.0)`, then call `handle_client` **synchronously**. One AFL++ client is served at a time.

---

### 4.12 `checkpoints/`

An empty directory. `train.py` writes `step_NNNN.pt` here every 50 rollouts, and `--checkpoint` on the daemon or `evaluate.py` can read them back.

---

## 5. End-to-end flows

### 5.1 Offline training (`train.py`)

```mermaid
sequenceDiagram
    participant TR as train.py
    participant EN as MockMutationEnvironment
    participant AG as PPOAgent
    participant PP as StatePreprocessor
    participant BF as RolloutBuffer
    loop every step (128 per rollout)
        TR->>AG: select_action(state)
        AG->>PP: process(state)  [validate, update stats, normalise]
        AG-->>TR: action, log_prob, value
        TR->>EN: step(action)
        EN-->>TR: next_state, reward, done, info
        TR->>BF: add(raw state, action, reward, done, value, log_prob, raw next_state)
    end
    TR->>AG: update(buffer)  [when full]
    AG->>PP: eval_mode()
    AG->>BF: compute GAE (bootstrap from critic)
    loop 10 epochs × 4 minibatches
        AG->>AG: policy + value + entropy loss, clip grads, Adam step
    end
    AG->>PP: train_mode()
    TR->>BF: clear()
```

### 5.2 Live fuzzing (`ppo_daemon.py`)

```mermaid
sequenceDiagram
    participant C as C mutator
    participant D as handle_client (main thread)
    participant AG as PPOAgent
    participant BT as BackgroundTrainer thread
    C->>D: MSG_MUT_REQ(cov, history, R_{t-1}, queue_changed)
    D->>D: decode 192-D state
    D->>AG: select_action ×8
    D-->>C: MSG_MUT_RESP(8 operator IDs)
    D->>D: buffer.add(prev transition with R_{t-1})
    alt buffer holds 128
        D->>BT: submit(buffer)
        BT->>AG: update(buffer) in background
    end
```

### 5.3 Evaluation (`evaluate.py`)

Load the checkpoint, restoring weights and normaliser. Reset the environment with a different RNG stream, run argmax-action episodes to the step limit, then print per-episode and summary metrics.

---

## 6. Shapes and constants cheat-sheet

| Item | Shape / value |
|---|---|
| State | `(192,)` float32 = 128 binary + 64 continuous |
| Network input | `(B, 192)`; hidden `256`, `256` |
| Actor output | `(B, K)` logits (K = 14 live, 8 default offline) |
| Critic output | `(B, 1)` |
| Rollout | 128 transitions; 10 epochs × 4 minibatches of 32 = 40 gradient steps |
| Bootstrap | `V(normalise(next_states[-1]))`, or 0 if the last step was `done` |
| Normalised block | `state[128:192]` only (64 floats) |
| Reward (mock) | `Δcov + 10·crash + 1·novelty`, range can dip below 0 |
| Batch size per request (daemon) | 8 operators, 1 stored transition |

---

## 7. Findings noticed while reading

These are observations only. No code was changed.

| ID | Sev | File | Finding |
|---|---|---|---|
| **F1** | **High** | `agent.py:264` | **Checkpoint loading is broken on this PyTorch.** `torch.load(path, map_location=...)` uses the default `weights_only=True`, but the checkpoint contains NumPy arrays (the normaliser's `mean` and `M2`) and a config dict. Reproduced with torch 2.12.0: a freshly saved checkpoint fails with `UnpicklingError: Weights only load failed`. This breaks `evaluate.py` and `ppo_daemon.py --checkpoint <existing file>`. Saving works, so the failure only appears the second time a checkpoint is used. |
| **F2** | High | `ppo_daemon.py:166-169` | The primary action is stored for training, but 7 further actions are sampled and executed from the same state. The reward covers all 8 executions, so 7 actions never receive credit. Each `select_action` call also updates the normaliser, so stats are updated 8× per request with an identical sample. |
| **F3** | Med | `agent.py:147,227` | `eval_mode()` and `train_mode()` toggle a flag on the **shared** preprocessor, with no `try/finally`. If `update()` raises (for example the non-finite-loss `RuntimeError`), the normaliser stays frozen for the rest of the run. While `update()` runs in the background thread, the inference thread also sees the frozen flag, so the stats pause during each update. |
| **F4** | Med | `ppo_daemon.py` | There is no lock between the background `update()`, which mutates the weights in place, and `select_action`, which reads them. Reads can see half-updated weights, and runs are not reproducible. |
| **F5** | Med | `environment.py` vs the C side | The mock environment populates all four history blocks (L1-normalised usage with decay 0.99, success EMA, last-op one-hot, telemetry). The live C aggregator fills only raw usage EMA (decay 0.95) in slots 0–13 of the 64 history floats. A policy trained offline sees a different state distribution than the live one. Also, offline `ACTION_DIM` defaults to 8 while live uses 14, so offline checkpoints cannot be loaded by the daemon (`action_dim` mismatch). |
| **F6** | Low | `environment.py` | Likely signal weakness. With 4,096 edges, about 20 edges per step, and a 100-execution window, all 128 bins saturate quickly (the smoke test in `Actions.md` shows `coverage_bits=128`). The coverage term then goes near zero and the reward is dominated by crash and novelty draws that depend only on the action and not on the state. The task is close to a contextless bandit, and `delta_coverage` can be negative when bits leave the window. |
| **F7** | Low | `buffer.py` | `get_minibatches` and the `device` constructor argument are used only by that method and are bypassed by `PPOAgent.update`. The `add` docstring says "pre-processed" states, but raw states are stored. |
| **F8** | Low | `config.py` / `environment.py` | The docstring says all hyperparameters live in config, but `USAGE_DECAY`, `SUCCESS_DECAY`, `NUM_EDGES`, `max_steps` and the per-operator probability tables are hard-coded in `environment.py`. The `train.py` checkpoint cadence (every 50 rollouts) is hard-coded too. |
| **F9** | Low | `ppo_daemon.py` | `handle_client` runs inline in the accept loop, so only one AFL++ instance can be served at a time. `MSG_SEED_QUERY` is a constant stub (`0.85`, accept). `BackgroundTrainer.submit` silently drops a rollout when 4 are already queued. |
| **F10** | Low | `state_preprocessor.py` | `RunningNormalizer` initialises `M2` to ones, a prior variance of 1, so early std values are inflated. In the live path, 50 of the 64 continuous features are always 0, which normalises to 0 and wastes input width. |
| **F11** | Low | `agent.py` | `CHECKPOINT_VERSION` is saved but never checked in `load`. The saved `config` is not compared to the live config except for `state_dim` and `action_dim`. |
