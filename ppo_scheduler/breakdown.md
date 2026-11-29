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

---

# Codebase-Only Analysis: Mock Environment & Mock Testing vs. Live Fuzzing Execution

> **Methodology Note:** Every classification, call-graph edge, and behavioral observation below is derived **strictly from direct source-code inspection** of the Python modules in [`ppo_scheduler/`](file:///home/captainalan2/Research/ppo_scheduler) (and their direct IPC/launcher counterparts in [`socket_server.py`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py), [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c), [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh), and [`run_ppo_daemon.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_ppo_daemon.sh)), without relying on any existing Markdown documentation.

---

## 1. Architectural Split Overview

Inspecting the actual `import` statements and entrypoints across all **19 Python files** in [`ppo_scheduler/`](file:///home/captainalan2/Research/ppo_scheduler) (11 top-level modules and 8 files in [`tests/`](file:///home/captainalan2/Research/ppo_scheduler/tests)) reveals **two completely separate execution pipelines** built around a **shared core PPO library**:

1. **Mock / Offline Simulation & Manual-Data Testing Pipeline** — Driven by [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py) (`MockMutationEnvironment`), [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py), [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py), and the [`tests/`](file:///home/captainalan2/Research/ppo_scheduler/tests) suite. Feeds synthetic/simulated transitions or hand-crafted manual NumPy/struct payloads to the PPO agent entirely in-process, with **zero AFL++ or UNIX socket involvement**.
2. **Live Production Fuzzing Pipeline** — Driven exclusively by [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py) (launched by [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L136-L139) and [`run_ppo_daemon.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_ppo_daemon.sh#L5)). Communicates over a `SOCK_SEQPACKET` UNIX domain socket (`/tmp/afl_ai_bridge.sock`) with the live AFL++ C custom mutator (`libmutator.so`) and runs PPO updates asynchronously on a background thread.
3. **Shared Core PPO Agent Library** — [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py), [`networks.py`](file:///home/captainalan2/Research/ppo_scheduler/networks.py), [`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py), [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py), [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py), [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py), and [`__init__.py`](file:///home/captainalan2/Research/ppo_scheduler/__init__.py). Imported by **both** mock and live pipelines—though source inspection reveals several specific classes, functions, and config fields inside these shared files that are **only ever called by the mock/test path** and remain unused in live execution.

```mermaid
flowchart TD
    subgraph MOCK["Mock Environment & Mock/Unit Testing Only (Offline)"]
        ENV["environment.py<br/>(MockMutationEnvironment)"]
        TRAIN["train.py<br/>(Offline CLI Training Loop)"]
        EVAL["evaluate.py<br/>(Offline CLI Checkpoint Eval)"]
        TESTS_CORE["tests/test_environment.py<br/>tests/test_state.py<br/>tests/test_networks.py<br/>tests/test_buffer.py<br/>tests/test_gae.py<br/>tests/test_ppo_update.py"]
        TEST_DAEMON["tests/test_ppo_daemon.py<br/>(MockConnection, MockTrainer,<br/>make_raw_mut_req)"]
    end

    subgraph SHARED["Shared Core PPO Modules (Used by Both Mock & Live)"]
        AGENT["agent.py<br/>(PPOAgent)"]
        NETS["networks.py<br/>(Actor, Critic)"]
        LOSSES["losses.py<br/>(ppo_policy_loss, value_loss,<br/>entropy_loss, combined_loss)"]
        BUF["buffer.py<br/>(RolloutBuffer)"]
        CFG["config.py<br/>(PPOConfig)"]
        PRE_SHARED["state_preprocessor.py [Lines 35-44, 152-357]<br/>(StatePreprocessor, RunningNormalizer, validate_state)"]
        PRE_MOCK["state_preprocessor.py [Lines 50-146 — MOCK ONLY]<br/>(CoverageTracker, edge_to_bin, _murmur3_32)"]
    end

    subgraph LIVE["Live Fuzzing Execution Only (Production)"]
        DAEMON["ppo_daemon.py<br/>(main, handle_client, decode_192d_state,<br/>BackgroundTrainer)"]
        IPC["adaptive-fuzzer/ipc_bridge/<br/>socket_server.py (IPCServer)"]
        AFL["Live AFL++ + C Mutator<br/>(mutator.c / aggregator.c)"]
    end

    TRAIN --> ENV
    EVAL --> ENV
    EVAL --> TRAIN
    TESTS_CORE --> ENV
    ENV --> PRE_MOCK

    TRAIN --> AGENT
    TRAIN --> BUF
    EVAL --> AGENT
    TESTS_CORE --> AGENT
    TESTS_CORE --> BUF
    TEST_DAEMON --> DAEMON

    AFL <-->|"SOCK_SEQPACKET<br/>MSG_MUT_REQ / MSG_MUT_RESP"| IPC
    IPC <--> DAEMON
    DAEMON --> AGENT
    DAEMON --> BUF
    DAEMON --> CFG

    AGENT --> NETS
    AGENT --> LOSSES
    AGENT --> PRE_SHARED
    AGENT --> BUF
    AGENT --> CFG
```

---

## 2. File-by-File Classification Matrix

| File in `ppo_scheduler/` | Execution Role | Data / Feedback Source | Used in Live Campaign? |
|---|---|---|---|
| [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py) | **Mock Environment Only** | Pseudo-random binomial edge simulation (`0..4096`), Bernoulli crash/novelty draws, hard-coded placeholder telemetry | **No** |
| [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py) | **Mock Training CLI Only** | Synchronous `MockMutationEnvironment` rollouts (`ACTION_DIM=8` default) | **No** |
| [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py) | **Mock Evaluation CLI Only** | Deterministic rollouts on `MockMutationEnvironment` (`rng_seed = SEED + 9999`) | **No** |
| [`tests/__init__.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/__init__.py) | **Test Suite Package** | N/A | **No** |
| [`tests/test_environment.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_environment.py) | **Mock Testing Only** | `MockMutationEnvironment` (`ACTION_DIM=4`, `max_steps=20`) | **No** |
| [`tests/test_state.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_state.py) | **Mock/Manual Testing Only** | Hand-crafted 192-D NumPy vectors (`make_valid_state()`) & manual `NaN`/`Inf`/shape corruptions | **No** |
| [`tests/test_networks.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_networks.py) | **Mock/Manual Testing Only** | Synthetic `torch.zeros` and `torch.randn` input tensors | **No** |
| [`tests/test_buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_buffer.py) | **Mock/Manual Testing Only** | Hand-crafted 192-D states (`make_state()`) & synthetic transitions (`fill_buffer()`) | **No** |
| [`tests/test_gae.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_gae.py) | **Mock/Manual Testing Only** | Hard-coded manual reward/value lists (e.g., `[100.0, 0.0, 0.0, 0.0]`) + `make_state()` | **No** |
| [`tests/test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py) | **Mock/Manual Testing Only** | Hand-crafted 192-D states (`make_valid_state()`) & constant `1.0` rewards | **No** |
| [`tests/test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py) | **Mock IPC Testing Only** | `MockConnection` fake socket, `MockTrainer` stub, and manual `struct.pack` `MSG_MUT_REQ` frames (`make_raw_mut_req()`) | **No** (tests live handler offline) |
| [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py) | **Live Execution Only** | Live `MSG_MUT_REQ` / `MSG_SEED_QUERY` packets from AFL++ C mutator over UNIX socket (`/tmp/afl_ai_bridge.sock`) | **Yes (Sole Live Entrypoint)** |
| [`__init__.py`](file:///home/captainalan2/Research/ppo_scheduler/__init__.py) | **Shared Core Package** | Package root | **Yes** |
| [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py) | **Shared Core (with Mock-Only Fields)** | Hyperparameter dataclass (`PPOConfig`); several fields only read by mock scripts | **Yes** (with `ACTION_DIM=14`) |
| [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py) | **Hybrid: Shared + Mock-Only** | Validation & Welford normalization used in both; `CoverageTracker` & MurmurHash3 used **only** in mock env | **Partially** (lines 50–146 unused live) |
| [`networks.py`](file:///home/captainalan2/Research/ppo_scheduler/networks.py) | **Shared Core** | 192-D normalized state tensors → `Actor` logits & `Critic` $V(s)$ | **Yes** |
| [`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py) | **Shared Core** | Clipped surrogate policy loss, value MSE loss, categorical entropy bonus | **Yes** |
| [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py) | **Shared Core (1 Test-Only Method)** | Stores `ROLLOUT_LENGTH` transitions & computes GAE (`get_minibatches()` only called in tests) | **Yes** |
| [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py) | **Shared Core** | Wraps `Actor`, `Critic`, `StatePreprocessor`, Adam optimizers, `select_action()`, `update()`, `save()`, `load()` | **Yes** |

---

## 3. Detailed Codebase Breakdown by Role

### 3.1 Mock Environment & Offline Simulation Files (Never Used Live)

1. **[`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L72-L306) (`MockMutationEnvironment`)**
   - Serves as an in-memory, deterministic stand-in for AFL++ with no process execution, shared memory, or socket I/O.
   - Defines static per-operator probability lookup tables ([`_COVERAGE_PROB`, `_CRASH_PROB`, `_NOVELTY_PROB`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L64-L69)) across 16 operator slots so synthetic operators exhibit distinct coverage/crash yields (e.g., indices `3` and `7` have elevated crash probabilities `0.05` and `0.04`).
   - On `step(action)` ([lines 140–233](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L140-L233)):
     - Draws `binomial(20, cov_p)` random edge IDs in `[0, 4096)` and feeds them into `CoverageTracker` (imported from [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L101-L146)).
     - Samples synthetic crash (`i_crash`) and novelty (`i_novelty`) indicators and computes `reward = delta_coverage + LAMBDA_CRASH * i_crash + LAMBDA_NOVELTY * i_novelty`.
     - Updates internal EMA arrays (`_usage`, `_success`) and builds a synthetic 192-D state vector (`_build_state()`, `_build_telemetry()`), filling unsimulated telemetry slots with fixed constants (`TELEM_EXEC_RATE = 0.5`, `TELEM_SEED_ENERGY = 0.5`, `TELEM_TIMEOUT_RATE = 0.0`, `TELEM_TIME_SINCE_CRASH = 0.5`, `TELEM_AVG_EXEC_TIME = 0.3`, `TELEM_SEED_AGE = 0.5`).

2. **[`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L63-L185)**
   - Standalone CLI entrypoint (`python -m ppo_scheduler.train`) for training `PPOAgent` strictly against `MockMutationEnvironment` ([line 79](file:///home/captainalan2/Research/ppo_scheduler/train.py#L79)).
   - Defaults to `--action_dim 8` ([line 170](file:///home/captainalan2/Research/ppo_scheduler/train.py#L170))—which differs from the 14 mutation operators used in live fuzzing—so checkpoints produced with default `train.py` flags cannot be loaded into [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L225) without a `ValueError` on `ACTION_DIM` ([`agent.py:270-274`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L270-L274)) unless `--action_dim 14` is explicitly passed.
   - Runs **synchronous** rollouts: when `buffer.is_full()` is reached, `agent.update(buffer)` runs inline on the main thread, and checkpoints are written every 50 rollouts to `checkpoints/step_XXXX.pt`.

3. **[`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py#L26-L126)**
   - Standalone CLI entrypoint (`python -m ppo_scheduler.evaluate --checkpoint ...`) that loads a saved checkpoint, freezes `StatePreprocessor` via `eval_mode()`, and evaluates `agent.select_action(state, deterministic=True)` exclusively against `MockMutationEnvironment(config, rng_seed=config.SEED + 9999)` ([line 57](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py#L57)).
   - Imports `seed_everything` from [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L45-L56). Never interacts with live fuzzing targets.

---

### 3.2 Manual-Data & Mock-Object Test Suite (`tests/`)

All files in [`tests/`](file:///home/captainalan2/Research/ppo_scheduler/tests) feed manual sample vectors or mock objects to validate agent components offline:

- **Manual 192-D State & Tensor Fixtures** ([`test_state.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_state.py#L19-L31), [`test_buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_buffer.py#L18-L37), [`test_gae.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_gae.py#L13-L36), [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py#L24-L41), [`test_networks.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_networks.py#L17-L75)):
  - Construct synthetic 192-D NumPy arrays manually (`make_valid_state()` / `make_state()` setting e.g. `s[0:10] = 1.0`, `s[128] = 0.5`, `s[162] = 1.0`, `s[176:192] = 0.3`) and synthetic reward sequences to test validation constraints, network forward passes, GAE math, and PPO weight updates in isolation.
- **Mock Environment Integration** ([`test_environment.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_environment.py#L19-L111)):
  - Exercises `MockMutationEnvironment.reset()` and `step()` to verify deterministic seeding, reward equation consistency, and 192-D binary/one-hot state invariants.
- **Mock IPC Harness for the Live Daemon** ([`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L24-L111)):
  - Imports `decode_192d_state` and `handle_client` from [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py), but replaces both the OS socket and background thread with manual test doubles:
    - `MockConnection` ([lines 24–42](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L24-L42)): Pops pre-built byte payloads from a Python list on `recv()` and appends outgoing packets to `self.responses` on `send()`.
    - `make_raw_mut_req()` ([lines 45–51](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L45-L51)): Packs manual `0xAA` coverage bytes and synthetic 64-float history arrays into binary `MSG_MUT_REQ` frames via `struct.pack`.
    - `MockTrainer` ([lines 93–98](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L93-L98)): Captures submitted `RolloutBuffer` instances synchronously after 129 simulated requests (128 transitions) without spawning `BackgroundTrainer`'s worker thread.

---

### 3.3 Live Fuzzing Execution File (`ppo_daemon.py`)

[`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py) is the **sole module in `ppo_scheduler/` that runs in live campaigns** (invoked directly by [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L136-L139) and [`run_ppo_daemon.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_ppo_daemon.sh#L5)):

1. **IPC Transport Binding:** Imports `IPCServer`, `unpack_mut_req`, `pack_mut_resp`, and `TOTAL_OPERATORS` (`14`) from [`socket_server.py`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py) and listens on `/tmp/afl_ai_bridge.sock`.
2. **Live Binary State Decoding (`decode_192d_state`, [lines 104–115](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L104-L115)):**
   - Unpacks the 16-byte `coverage_vec` sent by the C mutator ([`aggregator.c:agg_build_mut_request`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L163-L183)) via `np.unpackbits` into 128 binary floats (`state[0:128]`), concatenates the 64-float `history_vec` (`state[128:192]`), and defensively zeroes `hist[32:48]` (`last_op`) if it is not a valid one-hot within `[0, action_dim)` so `StatePreprocessor.validate()` will not raise during live fuzzing.
3. **Delayed Single-Step Credit Assignment (`handle_client`, [lines 118–204](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L118-L204)):**
   - Unlike the mock loop in `train.py` (where `env.step(action)` returns `(next_state, reward, done)` immediately), live AFL++ executes mutations *after* receiving `MSG_MUT_RESP`. Therefore, `handle_client` caches `(last_state, last_action, last_log_prob, last_value)` and pushes the transition to `RolloutBuffer` on the **subsequent** `MSG_MUT_REQ` using `deferred_reward` and `done=(queue_cur_changed == 1)`.
   - Also handles fallback `MSG_SEED_QUERY` messages ([lines 190–194](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L190-L194)) by returning a static `pack_seed_verd(q_value=0.85, accept=1)`.
4. **Non-Blocking Asynchronous Optimization (`BackgroundTrainer`, [lines 60–101](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L60-L101)):**
   - When `RolloutBuffer` reaches 128 transitions, `handle_client` enqueues it to `BackgroundTrainer` (`queue.Queue(maxsize=4)`) and allocates a fresh `RolloutBuffer(config)` so socket responses stay sub-millisecond while PyTorch backpropagation runs on a daemon thread (unless `--no-train` is passed for live inference-only mode).

---

### 3.4 Shared Core Modules & Subtle Intra-File Divergences

While [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py), [`networks.py`](file:///home/captainalan2/Research/ppo_scheduler/networks.py), [`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py), [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py), [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py), and [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py) are imported by both mock and live paths, source inspection exposes **four critical intra-file distinctions**:

1. **Half of [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py) is Mock-Only:**
   - **Shared (Live + Mock):** `StatePreprocessor`, `RunningNormalizer`, `validate_state()`, and slice constants ([lines 35–44, 152–357](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L152-L357)) run on every `PPOAgent.select_action()` and `PPOAgent.update()` call in both mock and live modes (`PPOAgent.__init__` instantiates `StatePreprocessor(config)` by default at [`agent.py:57`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L57)).
   - **Mock-Only (Unused Live):** `_murmur3_32()`, `edge_to_bin()`, and `CoverageTracker` ([lines 50–146](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L50-L146)) are **only imported by [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L34-L37)**. In live fuzzing, coverage bit-folding is performed in C by [`agg_fold_bitmap()`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L43-L56) using simple modulo projection (`i % 128`) over `trace_bits`, bypassing `CoverageTracker` and MurmurHash3 completely.
2. **Mock-Only Fields Inside [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py) (`PPOConfig`):**
   - `LAMBDA_CRASH` (`10.0`), `LAMBDA_NOVELTY` (`1.0`), and `COVERAGE_WINDOW` (`100`) ([lines 75–84](file:///home/captainalan2/Research/ppo_scheduler/config.py#L75-L84)) are **never read by `ppo_daemon.py`**; in live mode, reward computation (`agg_compute_reward`) and bitmap folding happen in C ([`aggregator.c:21-23`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L21-L23)). In Python, those `PPOConfig` attributes are only read by `MockMutationEnvironment`.
   - `LOG_INTERVAL` and `CHECKPOINT_DIR` ([lines 89–96](file:///home/captainalan2/Research/ppo_scheduler/config.py#L89-L96)) are only read by [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L133-L158); `ppo_daemon.py` uses its `--checkpoint` CLI argument on `SIGINT`/`SIGTERM` shutdown.
   - `ACTION_DIM` defaults to `8` in `PPOConfig` ([line 32](file:///home/captainalan2/Research/ppo_scheduler/config.py#L32)) (used by mock `train.py` and `evaluate.py`), whereas live `ppo_daemon.py` explicitly overrides `ACTION_DIM=TOTAL_OPERATORS` (`14`) ([line 225](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L225)).
3. **`RolloutBuffer.get_minibatches()` in [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py#L150-L204) is Test-Only:**
   - Although `RolloutBuffer` (`add`, `is_full`, `compute_returns_and_advantages`, `clear`) is used in both mock and live training, `get_minibatches()` is **only called in [`tests/test_buffer.py:115`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_buffer.py#L115)**. [`PPOAgent.update()`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L171-L225) bypasses `get_minibatches()` so it can normalize raw `buffer._states` via `_norm_batch()` before running its own `np.random.permutation(n)` minibatch loop.
4. **Live Logging Key Mismatch Between [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L91) and [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L224):**
   - `PPOAgent.update()` returns dictionary keys `{"policy_loss", "value_loss", "entropy", "total_loss"}` (consumed properly by mock `train.py`), whereas `BackgroundTrainer._worker_loop()` in `ppo_daemon.py` queries `metrics.get("combined_loss", 0.0)`, causing live background update logs to always display `Loss: 0.0000`.

---

## 4. Side-by-Side Comparison: Mock Setup vs. Live Setup

| Dimension | Mock Environment & Mock Testing (`environment.py`, `train.py`, `evaluate.py`, `tests/*`) | Live Execution (`ppo_daemon.py` + AFL++ C Mutator) |
|---|---|---|
| **Process & Transport** | Single Python process; direct method calls (`env.reset()`, `env.step(action)`) or `MockConnection` list | Multi-process IPC over UNIX `SOCK_SEQPACKET` (`/tmp/afl_ai_bridge.sock`) via `IPCServer` |
| **128-D Coverage Vector (`state[0:128]`)** | Simulated edge IDs hashed via MurmurHash3 (`_murmur3_32` / `edge_to_bin`) over a 100-step rolling `CoverageTracker` window | AFL++ `trace_bits` folded in C via modulo `i % 128` (`agg_fold_bitmap`), sent as 16 bytes, unpacked via `np.unpackbits` |
| **64-D History & Telemetry (`state[128:192]`)** | Simulated in `MockMutationEnvironment` (`_usage`, `_success`, `_last_op`, plus hard-coded telemetry placeholders like `0.5`, `0.3`) | Copied verbatim from C `agg->history[64]` in `MSG_MUT_REQ`; `last_op` slice sanitized in `decode_192d_state()` |
| **Reward Calculation** | Computed in Python inside `MockMutationEnvironment.step()` using `PPOConfig.LAMBDA_CRASH` & `LAMBDA_NOVELTY` | Computed in C (`agg_compute_reward` in `aggregator.c`) and delivered on the next request as `deferred_reward` |
| **Transition Timing** | Immediate synchronous tuple `(state, action, reward, next_state, done)` on each `step()` | Delayed by 1 step: `(last_state, last_action)` paired with next request's `(deferred_reward, state, queue_cur_changed)` |
| **Action Space (`ACTION_DIM`)** | Defaults to `8` in `PPOConfig`, `train.py`, `evaluate.py` (`2`, `4`, or `8` in unit tests; `14` in `test_ppo_daemon.py`) | Hard-configured to `TOTAL_OPERATORS = 14` in `ppo_daemon.py` |
| **PPO Optimization Concurrency** | Synchronous inline `agent.update(buffer)` (blocks rollout loop during epochs) | Asynchronous `BackgroundTrainer` thread reading from `queue.Queue(maxsize=4)` (never blocks IPC responses) |
| **Inference-Only / Evaluation Mode** | `evaluate.py`: `deterministic=True` (`argmax` over `Categorical.probs`) with `preprocessor.eval_mode()` | `ppo_daemon.py --no-train`: disables `BackgroundTrainer`, but still samples stochastically (`deterministic=False`) |
