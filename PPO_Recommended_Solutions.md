# PPO-1 — Recommended Solution

retain PPO mutation scheduling and neglect the UCB scheduling implementation plan

> **Codebase Analysis — Relevant Files & Lines (Retained / No Change Required):**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L77-L119) (`PPOAgent.select_action`, specifically lines `105–110`): Retains `dist = self.actor.get_distribution(tensor)` and stochastic `action_t = dist.sample()` (with `torch.argmax(dist.probs, dim=-1)` only when `deterministic=True`).
> - [`networks.py`](file:///home/captainalan2/Research/ppo_scheduler/networks.py#L71-L81) (`Actor.get_distribution`): Retains `Categorical(logits=logits)` over `ACTION_DIM` outputs.
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L162) (`handle_client`): Retains `agent.select_action(state, deterministic=False)` for live operator selection. No UCB counters or configuration flags are added to [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py).

---

# PPO-5 & PPO-6 — Combined Recommended Solution

## Objective

Replace asynchronous PPO training with fully synchronous PPO training. Collect each rollout using a fixed actor, critic and state normalizer, complete network optimization before collecting the next rollout, and eliminate rollout dropping caused by training queue overflow.

## Implementation steps

### Step 1 — Remove asynchronous training infrastructure
**File:** `ppo_scheduler/ppo_daemon.py`

Remove the `BackgroundTrainer`, its four-slot `update_queue`, worker-thread lifecycle and `trainer.submit()` calls, assuming synchronous training is the only supported mode. Retain the `RolloutBuffer` with its existing capacity of 128 transitions.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L23-L27): Remove `import queue` (`L23`) and `import threading` (`L26`) once `BackgroundTrainer` is deleted.
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L60-L101): Delete the entire `BackgroundTrainer` class (`__init__` with `self.update_queue = queue.Queue(maxsize=4)` at `L65`, `submit()` at `L70–76`, `_worker_loop()` at `L78–96`, and `stop()` at `L98–101`).
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L118-L130): In `handle_client(...)`, replace `trainer: Optional[BackgroundTrainer]` (`L122`) with `enable_training: bool = True`, and initialize `buffer = RolloutBuffer(config)` (`L130`) when `enable_training` is `True` (preserving `--no-train` inference-only mode at `L212`).
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L180-L182): Remove `trainer.submit(buffer)` (`L181`) and buffer replacement (`L182`).
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L232-L235) & [`L246-L247`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L246-L247) & [`L266`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L266): Remove `trainer = BackgroundTrainer(agent)`, `trainer.stop()`, and passing `trainer` into `handle_client(...)` (pass `enable_training=not args.no_train` instead).
> - [`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L13) & [`L88-L111`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L88-L111): Remove `BackgroundTrainer` import (`L13`) and update `test_handle_client_rollout_submission()` (`L88–111`, which currently injects `MockTrainer`) to verify synchronous `agent.update()` execution at transition 128.

### Step 2 — Freeze the collection policy and preprocessing statistics
**Files:** `ppo_scheduler/agent.py` and the state preprocessor implementation

Keep actor and critic weights unchanged throughout rollout collection. Freeze the normalization statistics used for inference during each rollout; accumulate any new statistics separately and activate them only at the next rollout boundary. Store the exact normalized observations, sampled actions, old log probabilities, critic values, rewards and done flags for training.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L285-L357) (`StatePreprocessor`) & [`L152-L210`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L152-L210) (`RunningNormalizer`):
>   - Currently `StatePreprocessor.__init__` (`L300–303`) holds a single `self._normalizer = RunningNormalizer(dim=64)`, and `normalize()` (`L317–336`) mutates `self._normalizer.update(continuous)` (`L334`) immediately before normalizing (`L335`) on every `select_action()` call when `self._training` is `True`.
>   - Add a second staging estimator (e.g., `self._staging_normalizer = RunningNormalizer(dim=64)`) in `StatePreprocessor.__init__` (`L300–304`). During rollout collection (`normalize()`, `L330–336`), update **only** `self._staging_normalizer.update(continuous)` when `self._training` is `True`, while computing Z-scores strictly from the frozen `self._normalizer.normalize(continuous)`. Add a `commit_normalizer_snapshot()` method on `StatePreprocessor` (`L350`) that copies `self._staging_normalizer.state_dict()` into `self._normalizer` at rollout boundaries (and ensure `load_state_dict()` at `L355–357` initializes both `_normalizer` and `_staging_normalizer` to identical stats).
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L77-L119) (`PPOAgent.select_action`):
>   - At `L99`, `processed = self._preprocessor.process(state)` produces the normalized `(192,)` `torch.float32` tensor used by `self.actor` and `self.critic` (`L105–111`). Return or expose `processed.numpy()` alongside `(action, log_prob, value)` (or store it via a helper) so the exact normalized 192-D state fed to the actor/critic is recorded in `RolloutBuffer`.
> - [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py#L54-L86) (`RolloutBuffer.add`) & [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L144-L178) (`PPOAgent.update`):
>   - **Critical double-normalization guard:** Currently `ppo_daemon.py:171` and `train.py:102` pass **raw** states into `buffer.add()`, and `PPOAgent.update()` (`agent.py:149–159, 172`) re-normalizes `buffer._states` and `buffer._next_states[-1]` via `_norm_batch()`. When `RolloutBuffer` stores **already-normalized** `state` and `next_state` (`buffer.py:79, 85`), remove `_norm_batch()` re-normalization at `agent.py:149–159` and `L172` and convert `buffer._states` / `buffer._next_states[-1]` directly to tensors so observations are not Z-scored twice. (Also update `train.py:98–109` and `test_ppo_update.py:33–41` if `select_action` / `buffer.add` contract changes.)

### Step 3 — Collect and finalize the complete rollout
**File:** `ppo_scheduler/ppo_daemon.py`

Collect 128 completed transitions using the fixed policy. Preserve the existing action–reward correspondence and seed-switch termination handling. Record the final action's feedback before training and calculate the bootstrap value using the collection critic and frozen normalizer (zero if the final transition is terminal).

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L133-L136) & [`L152-L189`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L152-L189) (`handle_client`):
>   - **Handler ordering fix required:** Currently, on receiving `MSG_MUT_REQ` (`L152`), `handle_client()` decodes `state` (`L159`), immediately calls `agent.select_action(state)` (`L162`) and `conn.send(resp)` (`L166`), and only *afterwards* appends `(last_state, last_action, deferred_reward, state, ...)` to `buffer` (`L169–178`).
>   - Reorder `L158–189` so that upon receiving `MSG_MUT_REQ`: (1) decode raw `state` via `decode_192d_state()` (`L159`) and normalize it through the frozen `StatePreprocessor` (`state_preprocessor.py:338–349`), (2) if `last_norm_state is not None`, call `buffer.add(state=last_norm_state, action=last_action, reward=deferred_reward, done=(queue_cur_changed == 1), value=last_value, log_prob=last_log_prob, next_state=norm_state)` (`L170–178`) — finalizing transition #128 *before* choosing the next action.
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L156-L169) (`PPOAgent.update`):
>   - Bootstrap calculation occurs at `L157–163`: `next_value = float(self.critic(last_tensor).item())`, masked to `0.0` if `buffer._dones[-1]` is `True` (`L162–163`), then passed to `buffer.compute_returns_and_advantages(...)` (`L165–169`). Because `buffer._next_states[-1]` was normalized with the frozen collection normalizer and `self.critic` has not yet been updated, this uses the exact collection critic and frozen normalizer.

### Step 4 — Pause fuzzing at the rollout boundary
**Components:** PPO daemon and AFL++ C mutator

Prevent the next mutation action from being issued until PPO optimization completes. Ensure the C mutator waits for the daemon rather than executing fallback mutations during training. Review the UNIX socket timeout and request–response ordering so the synchronization is reliable even when training takes longer than expected.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L164-L183) (`handle_client`):
>   - Withhold `resp = pack_mut_resp(action); conn.send(resp)` (`L165–166`) whenever `buffer.is_full()` (`L180`) triggers at transition 128 until synchronous `agent.update(buffer)` finishes. Because `afl_custom_fuzz()` (`mutator.c:294`) blocks inside `select_next_action()` (`mutator.c:79–80`), withholding `MSG_MUT_RESP` automatically pauses AFL++ fuzzing at the rollout boundary.
> - [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L125-L126) (`afl_custom_init`) & [`L75-L89`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L75-L89) (`select_next_action`):
>   - **CRITICAL C TIMEOUT FIX:** `mutator.c:126` currently initializes `state->ipc = ipc_client_init(DEFAULT_SOCKET_PATH, 100, 5);` with a **100 ms receive timeout** (`SO_RCVTIMEO`). Synchronous 10-epoch PPO updates take ~148 ms on GPU and >500 ms on CPU, which will exceed 100 ms on **every rollout boundary**, causing `ipc_client_recv_mut_resp()` (`mutator.c:80`) to return `0` and `select_next_action()` (`mutator.c:88`) to execute `fallback_action()`! Increase `timeout_ms` at `mutator.c:126` (e.g., to `5000`–`10000` ms, or make it configurable via an env var/constant in `mutator.h`).
> - [`socket_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L25), [`L48-L55`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L48-L55) & [`L151-L168`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L151-L168) (`ipc_client_recv_mut_resp`):
>   - **CRITICAL DESYNC BUG:** At `socket_client.c:156–162`, when `recv()` times out (`recvd < 0` with `errno == EAGAIN` or `EWOULDBLOCK`), `handle_transport_error(client)` (`L159`) is **not** called (it only triggers on `ECONNRESET` or `ENOTCONN`). Consequently, the socket stays connected while Python later writes the delayed `MSG_MUT_RESP` into the socket buffer, permanently shifting all subsequent `MSG_MUT_REQ` $\leftrightarrow$ `MSG_MUT_RESP` pairs off by 1 step! In `socket_client.c:158`, either retry `recv()` on `EINTR` with a sufficiently large `SO_RCVTIMEO` (`>= 5000` ms) AND invoke `handle_transport_error(client)` (forcing clean reconnect or explicit error) if `EAGAIN`/`EWOULDBLOCK` ever occurs so late responses can never desynchronize the stream.

### Step 5 — Execute PPO training synchronously
**Files:** `ppo_scheduler/ppo_daemon.py`, `ppo_scheduler/agent.py`

Replace the asynchronous submission with a direct, blocking `agent.update(rollout_buffer)` call. Calculate advantages and returns, then optimize the actor and critic using the collected observations and fixed old log probabilities. Retain the current rollout size of 128, minibatch size of 32 and maximum of 10 epochs. Do not introduce queue-dependent epoch reduction.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L180-L183) (`handle_client`): When `buffer.is_full()` is `True`, invoke `metrics = agent.update(buffer)` synchronously in-line on the request-handling thread before selecting the action for the current `state`.
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L125-L229) (`PPOAgent.update`): Computes bootstrap `next_value` (`L157–163`), calls `buffer.compute_returns_and_advantages(...)` (`L165–169`, implemented in [`buffer.py:95-145`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py#L95-L145)), and executes the outer `for _ in range(cfg.PPO_EPOCHS):` loop (`L185`, default `10` in [`config.py:58`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L58)) and inner `for start in range(0, n, cfg.MINIBATCH_SIZE):` loop (`L187`, default `32` in [`config.py:61`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L61)) over `ROLLOUT_LENGTH = 128` transitions ([`config.py:55`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L55)). `all_log_probs_t` (`L175–176`) remains unmodified throughout all epochs.

### Step 6 — Activate the updated policy and resume fuzzing
**File:** `ppo_scheduler/ppo_daemon.py`

After a successful update, record training metrics, increment the policy version, activate the next rollout's normalization snapshot and reset the rollout buffer. Select the next mutation operator using the updated actor. If training fails, retain the completed rollout and stop or explicitly handle recovery rather than silently discarding it or continuing with partially updated weights.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L71) & [`L208-L229`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L208-L229):
>   - `self._step` (`L71`, incremented at `L228`) already counts completed rollout updates and can serve as (or be paired with) `self.policy_version`.
>   - **Failure atomicity guard:** Currently, if `not torch.isfinite(total): raise RuntimeError(...)` triggers at `L208–209` on minibatch $k > 0$, earlier minibatches in that rollout have already mutated `self.actor`, `self.critic`, `self._actor_opt`, and `self._critic_opt` in place (`L218–219`). Snapshot `actor`, `critic`, and optimizer `state_dict()`s at the start of `PPOAgent.update()` (`L143`) so that on `RuntimeError`, weights can be rolled back cleanly before re-raising to `ppo_daemon.py`.
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L161-L189) (`handle_client`):
>   - After `agent.update(buffer)` succeeds: (1) log/persist `metrics`, (2) call `agent._preprocessor.commit_normalizer_snapshot()` (`state_preprocessor.py`), (3) call `buffer.clear()` ([`buffer.py:209-219`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py#L209-L219)) instead of allocating a new `RolloutBuffer` before confirming success, (4) re-normalize the current request's raw `state` under the newly activated normalizer snapshot, call `agent.select_action(...)` with updated policy $V_1$, send `MSG_MUT_RESP`, and store `(norm_state, action, log_prob, value)` as the first pending decision of the new rollout. If `agent.update(buffer)` raises an exception, keep `buffer` intact (do not call `buffer.clear()`), log the failure, and terminate `handle_client()` cleanly.

### Step 7 — Verify both fixes

- Confirm that all 128 transitions in a rollout use the same actor, critic and normalization versions.
- Confirm that probability ratios are approximately 1 before the first optimizer step, using the stored normalized observations.
- Confirm that no new PPO-guided executions occur during optimization and that socket timeouts do not trigger fallback mutations.
- Log completed rollouts, successful updates, failed updates, training duration and fuzzing throughput. After a clean run, completed rollouts must equal successful updates, with zero queue-overflow drops.
- Measure the throughput and coverage impact against the previous asynchronous implementation.

> **Codebase Analysis — Exact Target Files & Lines for Verification:**
> - [`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L66-L111): Extend `test_handle_client_rollout_submission()` (`L88–111`) with 129 sequential `make_raw_mut_req()` messages over `MockConnection` (`L24–42`) to assert: (a) transitions `0..127` share identical policy/normalizer version `0`, (b) `exp(new_lp - old_lp) == 1.0` (`atol=1e-6`) prior to optimizer step 1, and (c) response #129 is generated after `agent._step == 1` using policy version `1`.
> - [`test_ipc_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/tests/test_ipc_client.c#L56) & [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L79-L88): Add a simulated >200 ms server-side training pause test to confirm `ipc_client_recv_mut_resp()` waits cleanly without triggering `fallback_action()` (`mutator.c:88`).

## Revised execution flow

```text
Collect 128 transitions using policy V0
    ↓
Finalize feedback and bootstrap value
    ↓
Pause fuzzing / withhold next mutation action
    ↓
Calculate advantages and returns
    ↓
Train actor and critic synchronously
    ↓
Activate policy V1 and reset rollout buffer
    ↓
Resume fuzzing and collect the next rollout
    ↓
Repeat
```

## Expected resolution

| Issue | Resolution |
|---|---|
| PPO-5 — Weight staleness | Fixed collection policy; no concurrent optimization or policy lag between rollouts. |
| PPO-6 — Rollout dropping | No training queue or concurrent rollout production; queue-overflow dropping is eliminated. |

**Trade-off:** Fuzzing pauses during training, potentially reducing execution throughput. Both issues remain pending until implementation and verification are complete.

**Implementation note:** This is the recommended synchronous reference design, not an explicit synchronization requirement of the base paper. File locations are based on the supplied issue documents; the actual socket timeout, preprocessing implementation and request-handler ordering have not been independently verified against the complete source code.


---

# PPO-7 — Implement KL-Based Early Stopping

## Objective
Prevent excessive policy changes when repeatedly training on the same rollout. Retain the existing clipped surrogate loss and introduce KL divergence as a separate stopping criterion for each PPO update.

## Implementation steps

### Step 1 — Establish synchronous PPO training
**Location:** `ppo_scheduler/ppo_daemon.py`

Apply the agreed PPO-5 and PPO-6 solution first. Collect all 128 transitions using a fixed actor, critic and normalization snapshot. Complete optimization before collecting the next rollout. Preserve the exact normalized states and old action log probabilities throughout training.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L118-L204) (`handle_client`): Relies on synchronous `agent.update(buffer)` at `L180–183` (replacing `BackgroundTrainer` at `L60–101`) and frozen per-rollout normalization in [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L285-L357) so that `all_states_t` and `all_log_probs_t` in [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L172-L176) originate from a single fixed policy/normalizer version.

### Step 2 — Add early stopping configuration
**Location:** `ppo_scheduler/config.py`

```python
ENABLE_KL_EARLY_STOPPING: bool = True
TARGET_KL: float = 0.02
PPO_EPOCHS: int = 10
```

Treat 10 epochs as the maximum rather than a mandatory count. Use 0.02 as the direct KL stopping threshold, without the 1.5 multiplier in the original proposed fix. Retain the existing clipping epsilon and entropy coefficient.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L54-L70) (`PPOConfig`):
>   - `PPO_EPOCHS: int = 10` already exists at `L58`, `CLIP_EPSILON: float = 0.2` at `L43`, and `ENTROPY_COEF: float = 0.01` at `L68`.
>   - Add `ENABLE_KL_EARLY_STOPPING: bool = True` and `TARGET_KL: float = 0.02` right below `PPO_EPOCHS` (`L58–60`).
> - [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L101-L136) (`PPOConfig._validate`):
>   - Add validation right after `L131`: `if self.TARGET_KL <= 0: raise ValueError(f"TARGET_KL must be > 0, got {self.TARGET_KL}")`.

### Step 3 — Implement KL divergence calculation
**Location:** `ppo_scheduler/agent.py`

Evaluate all 128 stored states using the current actor. Calculate the new log probabilities of the recorded actions and compare them with their original log probabilities. Use the nonnegative sampled KL estimator:

```python
with torch.no_grad():
    dist = self.actor.get_distribution(all_states_t)
    new_lp = dist.log_prob(all_actions_t)
    log_ratio = new_lp - all_log_probs_t
    approx_kl = (torch.expm1(log_ratio) - log_ratio).mean().item()
```

Ensure both log-probability tensors have matching shapes. KL is a monitoring metric, not an additional loss or backpropagation term.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L121-L124) (immediately above `PPOAgent.update()` at `L125`):
>   - Add helper method `calculate_approx_kl(self, all_states_t: torch.Tensor, all_actions_t: torch.Tensor, all_log_probs_t: torch.Tensor) -> float`.
>   - Shape verification against [`networks.py`](file:///home/captainalan2/Research/ppo_scheduler/networks.py#L71-L81) & [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L172-L176): `all_states_t` has shape `(128, 192)`, `all_actions_t` has shape `(128,)` (`torch.long`), and `all_log_probs_t` has shape `(128,)` (`torch.float32`). `self.actor.get_distribution(all_states_t).log_prob(all_actions_t)` returns shape `(128,)`, matching `all_log_probs_t` without broadcasting bugs; add an explicit `assert new_lp.shape == all_log_probs_t.shape`.

### Step 4 — Check KL before optimization
**Location:** `ppo_scheduler/agent.py`, `update()`

Measure and log the initial KL before the first optimizer step. It should be approximately zero under synchronous PPO. Investigate unexpected divergence before proceeding, as it may indicate inconsistent policy weights or preprocessing. Handle non-finite KL values explicitly.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L171-L185) (`PPOAgent.update`):
>   - Right after constructing `all_states_t`, `all_actions_t`, and `all_log_probs_t` (`L172–176`) and **before** entering `for _ in range(cfg.PPO_EPOCHS):` (`L185`), compute `initial_kl = self.calculate_approx_kl(all_states_t, all_actions_t, all_log_probs_t)`.
>   - Check `if not np.isfinite(initial_kl): raise RuntimeError(f"Non-finite initial_kl: {initial_kl}")`, and warn/raise if `abs(initial_kl) > 1e-5` (which catches any regression in Step 2's frozen normalizer or stored state handling).

### Step 5 — Retain the existing loss and optimization process
**Location:** `ppo_scheduler/agent.py`, `update()`

For each minibatch of 32 transitions, retain the clipped surrogate policy loss, value loss, entropy regularization, backpropagation and actor/critic optimizer steps. Do not change the stored old log probabilities or advantages during the update.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L186-L225) (`PPOAgent.update`) & [`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py#L17-L100):
>   - Retain the inner minibatch loop `for start in range(0, n, cfg.MINIBATCH_SIZE):` (`agent.py:187–225`), `ppo_policy_loss()` (`losses.py:17–44`, called at `agent.py:203`), `value_loss()` (`losses.py:47–62`, called at `agent.py:204`), `entropy_loss()` (`losses.py:65–76`, called at `agent.py:200`), `combined_loss()` (`losses.py:79–100`, called at `agent.py:205–206`), gradient norm clipping (`agent.py:214–217`), and `self._actor_opt.step()` / `self._critic_opt.step()` (`agent.py:218–219`).

### Step 6 — Evaluate KL after every completed epoch
**Location:** `ppo_scheduler/agent.py`, outer epoch loop

After completing all four minibatches, recalculate KL across the entire rollout using the updated actor. If KL exceeds 0.02, break the outer epoch loop; otherwise, continue until the maximum of 10 epochs is reached.

```python
# After all minibatch optimizer steps in the epoch
approx_kl = self.calculate_approx_kl(
    all_states_t, all_actions_t, all_log_probs_t
)

if cfg.ENABLE_KL_EARLY_STOPPING and approx_kl > cfg.TARGET_KL:
    break
```

This initially stops both actor and critic optimization together. Retain completed weight updates; early stopping does not roll them back or guarantee a hard KL bound.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L185-L226) (`PPOAgent.update`):
>   - Change `for _ in range(cfg.PPO_EPOCHS):` (`L185`) to `for epoch_idx in range(cfg.PPO_EPOCHS):`.
>   - Insert the `self.calculate_approx_kl(...)` call and `if cfg.ENABLE_KL_EARLY_STOPPING and approx_kl > cfg.TARGET_KL:` check at `L225` (dedented outside `for start in range(0, n, cfg.MINIBATCH_SIZE):` so it runs once after all 4 minibatches of that epoch complete). Also guard `if not np.isfinite(approx_kl): raise RuntimeError(...)`.

### Step 7 — Record early stopping metrics
**Location:** `ppo_scheduler/agent.py` and `ppo_scheduler/ppo_daemon.py`

Return and log `initial_kl`, `final_kl`, `epochs_completed`, `optimizer_steps`, `early_stopped` and `stop_reason`. Record per-epoch KL for research analysis. Distinguish threshold-triggered termination from reaching the maximum epoch count or numerical failure.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L180-L183) & [`L229`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L229) (`PPOAgent.update`):
>   - Currently `update()` returns `{k: float(np.mean(v)) for k, v in stats.items()}` (`L229`) with only 4 keys (`"policy_loss"`, `"value_loss"`, `"entropy"`, `"total_loss"`).
>   - Extend the returned dictionary at `L229` with `"initial_kl"`, `"final_kl"`, `"epoch_kls"` (list of per-epoch floats), `"epochs_completed"` (`int`), `"optimizer_steps"` (`int`), `"early_stopped"` (`bool`), and `"stop_reason"` (`"kl_exceeded"` vs. `"max_epochs"`).
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L89-L92) (or the new synchronous update handler at `L180–183`): Log `epochs_completed`, `final_kl`, and `stop_reason` on every completed rollout update.

### Step 8 — Resume fuzzing with the updated policy
**Location:** `ppo_scheduler/ppo_daemon.py`

Once optimization finishes, activate the updated actor and critic and begin collecting the next rollout. Early stopping ends only the current PPO update, not the fuzzing campaign or future training.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L161-L189) (`handle_client`): Whether `agent.update(buffer)` stopped early at epoch $k < 10$ or completed all 10 epochs, execution returns normally to `handle_client()`, which commits the staged normalizer snapshot, clears `buffer`, selects the next operator via `agent.select_action()`, and sends `MSG_MUT_RESP` (`L165–166`) to resume AFL++.

### Step 9 — Verify the implementation
- Confirm initial KL is approximately zero for a consistent collection policy.
- Confirm a KL threshold breach prevents further optimizer steps.
- Confirm an update can complete all 10 epochs if KL remains within the threshold.
- Confirm the next rollout uses the updated policy and training resumes normally.
- Compare early stopping enabled versus disabled using coverage, mutation efficiency, entropy and throughput under matched campaign conditions.

> **Codebase Analysis — Exact Target Files & Lines for Verification:**
> - [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py#L86-L140): Add unit tests using high `ACTOR_LR` (e.g., `1e-1`) + tight `TARGET_KL = 1e-4` to verify `stats["early_stopped"] is True`, `stats["epochs_completed"] < cfg.PPO_EPOCHS`, and `stats["stop_reason"] == "kl_exceeded"`, alongside a tiny `ACTOR_LR = 1e-6` + `TARGET_KL = 1.0` test verifying `stats["epochs_completed"] == cfg.PPO_EPOCHS` and `stats["initial_kl"] == pytest.approx(0.0, abs=1e-6)`.

## Expected outcome
Clipped surrogate loss continues to guide actor learning, while KL-based early stopping supervises cumulative policy movement and prevents unnecessary further optimization of the same rollout.

## Research and implementation notes
- The base paper specifies clipping in Section III-B.1, Equation 2, and mentions early stopping in Section IV-G, but does not specify its criterion or scope.
- The direct 0.02 threshold, full-rollout epoch-end monitoring, alternative KL estimator and joint actor/critic stopping are recommended implementation choices, not paper-mandated settings.
- KL early stopping does not guarantee prevention of long-term entropy collapse; PPO-9 remains a separate investigation.
- Code snippets are integration guidance, not tested patches. The complete source code has not been executed or independently validated.


---

# PPO-8 — Correct Loss Logging and Training Metrics

## Objective
Fix the incorrect `0.0000` loss reported by the PPO daemon and retain epoch-level training metrics for reproducing the training-dynamics evaluation in Figure 5 of the base paper.

## Implementation steps

### Step 1 — Correct the metric key
**File:** `ppo_scheduler/ppo_daemon.py` — `BackgroundTrainer._worker_loop()`

Replace `combined_loss` with `total_loss`, matching the dictionary returned by `PPOAgent.update()`. Log `policy_loss`, `value_loss`, `entropy` and `total_loss` separately.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L89-L92): Currently `BackgroundTrainer._worker_loop()` (`L91`) calls `metrics.get("combined_loss", 0.0)`, while [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L180-L182) & [`L224`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L224) populate key `"total_loss"` (`stats = {"policy_loss": [], "value_loss": [], "entropy": [], "total_loss": []}`).
> - **Cross-fix call-site note:** Once `BackgroundTrainer` (`ppo_daemon.py:60–101`) is removed by `PPO-5 & PPO-6` Step 1, place this corrected `logger.info(...)` call (logging `policy_loss`, `value_loss`, `entropy`, and `total_loss`) inside the synchronous rollout update block in `handle_client()` (`ppo_daemon.py:180–183`).

### Step 2 — Validate returned metrics
**File:** `ppo_scheduler/ppo_daemon.py`

Remove misleading zero defaults for required metrics. Validate that all four keys exist and contain finite numerical values. Report missing or invalid metrics explicitly without presenting them as successful measurements.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L87-L94) (or the synchronous update handler in `handle_client()` at `L180–183`):
>   - Add a helper `_validate_update_metrics(metrics: Dict[str, Any]) -> None` right above `handle_client()` (`L118`) that checks `REQUIRED_KEYS = ("policy_loss", "value_loss", "entropy", "total_loss")`, raises `KeyError` if any key is missing (eliminating `.get(..., 0.0)`), and raises `ValueError` if `not math.isfinite(float(metrics[k]))`.

### Step 3 — Collect epoch-level metrics
**File:** `ppo_scheduler/agent.py` — `PPOAgent.update()`

Initialize an epoch-specific metrics container at the beginning of each epoch. Record the four existing scalar metrics after each successful minibatch update and calculate their averages at the end of the epoch. Weight averages by minibatch size if sizes differ.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L180-L225) (`PPOAgent.update`):
>   - Currently `stats` (`L180–182`) is a single flat dictionary across all `PPO_EPOCHS × 4` minibatches (`L221–224`).
>   - Inside `for epoch_idx in range(cfg.PPO_EPOCHS):` (`L185`), initialize per-epoch accumulators weighted by `batch_len = len(idx)` (`L188–190`). At `L221–224` (after `self._actor_opt.step()` and `self._critic_opt.step()` at `L218–219`), accumulate `p_loss.item() * batch_len`, `v_loss.item() * batch_len`, `ent_b.item() * batch_len`, and `total.item() * batch_len`, then divide by total samples `n` (`L184`) at the end of the inner minibatch loop (`L225`).

### Step 4 — Extend the returned training metrics
**File:** `ppo_scheduler/agent.py`

Retain the existing rollout-level averages and additionally return `epoch_history`, `epochs_completed` and the actual optimizer-step count. Mark incomplete or failed epochs explicitly. If PPO-7 is implemented, include KL divergence and the stopping reason; do not count skipped epochs.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L125) & [`L228-L229`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L228-L229) (`PPOAgent.update`):
>   - Change return type annotation at `L125` from `Dict[str, float]` to `Dict[str, Any]` (importing `Any` at `L16`).
>   - At `L229`, preserve top-level float keys `"policy_loss"`, `"value_loss"`, `"entropy"`, and `"total_loss"` (so existing callers [`train.py:145-147`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L145-L147) and [`test_ppo_update.py:112-123`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py#L112-L123) remain compatible; note `test_ppo_update.py:113` iterates `for k, v in stats.items(): assert np.isfinite(v)`—update `test_ppo_update.py:113` to check scalar numeric keys specifically!), and add `"epoch_history"` (`List[Dict[str, Any]]`), `"epochs_completed"`, `"optimizer_steps"`, `"initial_kl"`, `"final_kl"`, `"early_stopped"`, and `"stop_reason"`.

### Step 5 — Maintain training identifiers
**File:** `ppo_scheduler/agent.py` or the training coordinator

Assign each rollout update an identifier and maintain a global epoch counter that advances only for completed epochs. Retain both local and global epoch indices. Reset counters for fresh campaigns and restore them for intentional checkpoint resumes when PPO-11 is implemented.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L71), [`L228`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L228), [`L246`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L246) & [`L281`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L281) (`PPOAgent`):
>   - `self._step = 0` (`L71`) already serves as the monotonic rollout update counter (`rollout_id`, incremented at `L228`, saved at `L246`, restored at `L281`).
>   - Initialize `self._global_epoch = 0` alongside `self._step = 0` at `L71`. Increment `self._global_epoch += 1` at the end of each completed outer epoch (`L225`), record both `local_epoch` (`0..epochs_completed-1`) and `global_epoch` in each `epoch_history` entry, and include `"global_epoch": self._global_epoch` in `save()` (`L246`) and `load()` (`L281`).

### Step 6 — Persist structured metrics
**File:** `ppo_scheduler/ppo_daemon.py` and campaign output configuration

Write epoch-level and rollout-level records to separate CSV files within each campaign's output directory. Keep human-readable daemon logs for monitoring.

- `ppo_epoch_metrics.csv`: rollout ID, local epoch, global epoch, policy loss, value loss, total loss, entropy, optimizer steps and KL divergence (when available).
- `ppo_rollout_metrics.csv`: rollout ID, average losses, entropy, completed epochs, optimizer steps, update duration and stopping reason (when available).

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L207-L222) (`main` CLI args) & [`L118-L204`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L118-L204) (`handle_client`):
>   - Currently `ppo_daemon.py` has no knowledge of the campaign's `OUT_DIR` (only `--sock` and `--checkpoint` at `L209–211`). Add `--metrics-dir` to `argparse.ArgumentParser` at `L211` (import `csv` at `L20`), open/append `ppo_epoch_metrics.csv` and `ppo_rollout_metrics.csv` with `flush()` after every synchronous `agent.update()` in `handle_client()` (`L180–183`).
> - [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L35) & [`L136-L139`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L136-L139):
>   - Create `mkdir -p "${OUT_DIR}/metrics"` before launching daemons and pass `--metrics-dir "${OUT_DIR}/metrics"` to `ppo_daemon.py` at `L136–138`.

### Step 7 — Generate the training-dynamics graph
**Component:** Research evaluation/plotting script

Plot epoch-level `policy_loss` against the global epoch index for a Figure 5-style comparison. Label the sign convention explicitly: the minimized policy loss is the negative of the maximized clipped surrogate objective. Plot value loss and entropy separately; do not substitute total loss for policy loss.

> **Codebase Analysis — Exact Target Files & Lines:**
> - Sign convention source in [`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py#L40-L44): `ppo_policy_loss()` computes `policy_loss = -torch.min(surr1, surr2).mean()` (`L43`).
> - Create a dedicated plotting utility (e.g., `adaptive-fuzzer/scripts/plot_ppo_metrics.py` or `ppo_scheduler/plot_metrics.py` — no plotting script currently exists in the repository) reading `ppo_epoch_metrics.csv` (`global_epoch` vs. `policy_loss`, `value_loss`, `entropy`).

### Step 8 — Verify the correction
**Component:** Unit tests and a new controlled campaign

- Check that known returned metric values appear correctly in the daemon log.
- Check that missing or non-finite metrics are flagged rather than replaced with zero.
- Verify that a normal 10-epoch update produces 10 epoch records and one rollout summary, and that early stopping records only actual completed epochs.
- Run a short new campaign and generate the loss graph from the recorded CSV data.

> **Codebase Analysis — Exact Target Files & Lines for Verification:**
> - [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py#L106-L124): Update `test_ppo_update_returns_finite_losses()` (`L106–115`) to check scalar keys + verify `len(stats["epoch_history"]) == stats["epochs_completed"]` and `global_epoch` monotonicity across two consecutive `agent.update()` calls.
> - [`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L88-L111): Verify `ppo_epoch_metrics.csv` (10 rows for 1 full rollout) and `ppo_rollout_metrics.csv` (1 row) are written to `tmp_path` and that corrupted/NaN metric dicts raise an explicit validation error.

## Expected outcome

Accurate live loss logging, separate actor and critic metrics, and an epoch-indexed training history suitable for research evaluation. These changes are telemetry-only: retain the existing loss calculations, backpropagation and optimizer behaviour.

## Scope and limitations

The metric-key correction comes from the supplied technical issue guide (§3.1). Epoch-level aggregation, explicit counters, validation and CSV persistence are recommended implementation refinements; the base paper (§IV-D, Figure 5) does not specify the exact aggregation or storage method. Historical losses cannot be recovered from the defective zero-loss logs alone. A stable policy-loss curve alone does not establish PPO convergence. This plan is based on the supplied code excerpts, not a tested patch to the full repository.


---

# PPO-9 — Policy Entropy Verification and Action Monitoring

## Objective

Prepare the PPO scheduler to diagnose premature policy concentration during future integrated fuzzing campaigns. Retain the existing learning behaviour and entropy coefficient (`0.01`). Defer coefficient tuning and campaign-based evaluation until the complete framework is ready for integration.

## Step-by-step implementation

### Step 1 — Verify prerequisite fixes
**Affected components:** PPO-2 to PPO-8 (excluding PPO-1).

Retain the implemented action–reward attribution, episode termination and cumulative coverage fixes (PPO-2–4). Ensure policy consistency, rollout handling, KL early stopping and loss telemetry (PPO-5–8) are addressed in their respective implementations. Do not reimplement completed fixes as part of PPO-9.

> **Codebase Analysis — Exact Locations of Prerequisite Fixes:**
> - **PPO-2 (1:1 single-action exchange):** [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L41-L89) (`select_next_action`), [`socket_server.py`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py#L43-L45) (`MUT_RESP_FMT = "<B H"`, 3 bytes), and [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L162-L188) (`last_state` / `last_action` delayed pairing).
> - **PPO-3 (Seed-switch `done` flag):** [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L80-L81), [`L107`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L107), [`L169-L171`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L169-L171) (`last_entry_changed` $\to$ `out_msg->queue_cur_changed`) and [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L177) (`done=(queue_cur_changed == 1)`).
> - **PPO-4 (Cumulative global coverage novelty):** [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L61) (`global_bitmap[AFL_BITMAP_BYTES]`) and [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L85-L101) (`cur_word & (~global64[i])`).

### Step 2 — Retain the current entropy coefficient
**File:** `ppo_scheduler/config.py`

Keep `ENTROPY_COEF = 0.01`. Ensure the coefficient remains configurable for future evaluation and record the active value in the campaign configuration. Do not introduce coefficient schedules, adaptive adjustment or parameter sweeps at this stage.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L68-L70) (`PPOConfig`): `ENTROPY_COEF: float = 0.01` is already defined at `L68`; add validation `if self.ENTROPY_COEF < 0: raise ValueError(...)` in `_validate()` (`L101–136`).
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L208-L226) (`main`): Optionally expose `--entropy-coef` in `argparse` (`L213`, defaulting to `0.01`) and pass `ENTROPY_COEF=args.entropy_coef` into `PPOConfig(...)` at `L225`, logging the active value at startup.

### Step 3 — Verify entropy calculation and gradients
**File:** `ppo_scheduler/agent.py`

Ensure entropy is calculated from the complete categorical distribution over all 14 operators and averaged across the minibatch. Verify the existing loss formulation:

`total_loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy`

Ensure entropy remains differentiable during backpropagation; detach only monitoring values. Verify that a uniform distribution produces entropy close to `ln(14) = 2.6391`. Correct the implementation only if a defect is found.

> **Codebase Analysis — Exact Target Files & Lines (Verified Correct in Codebase):**
> - [`networks.py`](file:///home/captainalan2/Research/ppo_scheduler/networks.py#L71-L81) (`Actor.get_distribution`): Constructs `torch.distributions.Categorical(logits=logits)` over all `config.ACTION_DIM` (`14`) logits (`L48`).
> - [`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py#L65-L100): `entropy_loss(distribution)` (`L65–76`) returns `distribution.entropy().mean()` with gradients intact, and `combined_loss(...)` (`L79–100`) computes `policy_l + value_coef * value_l - entropy_coef * entropy_l` (`L100`).
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L198-L223) (`PPOAgent.update`): Calls `dist_b = self.actor.get_distribution(states_b)` (`L198`), `ent_b = entropy_loss(dist_b)` (`L200`), `total = combined_loss(...)` (`L205–206`), `total.backward()` (`L213`), and detaches only for logging via `ent_b.item()` (`L223`). No defect exists here; add a uniform-logits unit check (`torch.zeros(1, 14)` $\to$ `entropy == ln(14)`) in [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py#L117-L124).

### Step 4 — Implement action distribution monitoring
**Files:** `ppo_scheduler/agent.py`, `ppo_scheduler/ppo_daemon.py`

Maintain separate histograms for sampled actions and confirmed executed actions across all 14 operators. Accumulate the actor's probabilities and collection-time entropy to identify policy concentration. Keep monitoring outside the gradient computation and avoid unnecessary per-request GPU transfers.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L77-L119) (`PPOAgent.select_action`):
>   - Currently `select_action()` runs inside `with torch.no_grad():` (`L104–112`) and extracts only `action`, `log_prob`, and `value` (`L113–115`), discarding `dist.probs` and `dist.entropy()`.
>   - To avoid per-request `.cpu().numpy()` overhead on CUDA while keeping existing 3-tuple return compatibility (`train.py:98`, `evaluate.py:74`, `test_ppo_update.py:37`), maintain pre-allocated device-resident accumulators on `PPOAgent` (`self._mon_prob_sum = torch.zeros(config.ACTION_DIM, device=self._device)`, `self._mon_ent_sum = torch.zeros(1, device=self._device)`, `self._mon_count = 0`), accumulate `self._mon_prob_sum += dist.probs.squeeze(0)` and `self._mon_ent_sum += dist.entropy().squeeze(0)` inside `with torch.no_grad():` at `L112`, and transfer to CPU **only once every 1,280 decisions** via a `pop_collection_monitoring()` helper!
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L127-L189) (`handle_client`):
>   - Initialize `sampled_hist = np.zeros(config.ACTION_DIM, dtype=np.int64)` and `executed_hist = np.zeros(config.ACTION_DIM, dtype=np.int64)` at `L129`.
>   - Increment `sampled_hist[action] += 1` when `action` is selected (`L162`), and increment `executed_hist[last_action] += 1` **only** when the subsequent `MSG_MUT_REQ` arrives confirming `last_action` completed (`L169–170`).

### Step 5 — Record per-operator execution outcomes
**File:** `ppo_scheduler/ppo_daemon.py`

Associate each received execution feedback with the operator that actually produced it. Accumulate execution counts, rewards, new-coverage successes and crash feedback per operator. Calculate mean reward and coverage success rate; report unavailable statistics for operators with no confirmed executions rather than substituting zero.

> **Codebase Analysis — Exact Target Files & Lines (CRITICAL IPC PROTOCOL FINDING):**
> - [`protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L138-L144) (`struct mut_request_msg`), [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L163-L183) (`agg_build_mut_request`), & [`socket_server.py`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py#L40-L41) / [`L72-L90`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py#L72-L90) (`unpack_mut_req`):
>   - **Protocol limitation discovered in source:** Currently `MSG_MUT_REQ` (`278` bytes, `MUT_REQ_FMT = "<B f 16s 64f B"`) sends **only** scalar `float deferred_reward` (`L140`) — it does **not** transmit `delta_edges` or `found_crash` separately! Because `R = delta_cov + 10.0 * I_crash + 1.0 * I_novel` (`aggregator.c:121–123`), `deferred_reward == 10.0` is ambiguous between `9` new edges with `0` crashes (`9 + 0 + 1 = 10.0`) and `0` new edges with `1` crash (`0 + 10 + 0 = 10.0`). Meanwhile, `aggregator.c:105–106` **already** stores `agg->last_delta_cov` and `agg->last_found_crash`!
>   - **Required IPC extension:** Append `uint32_t delta_edges;` and `uint8_t found_crash;` to `struct mut_request_msg` at [`protocol.h:143-144`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L143-L144) (`278` $\to$ `283` bytes), populate `out_msg->delta_edges = agg->last_delta_cov; out_msg->found_crash = agg->last_found_crash;` in [`aggregator.c:171`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L171), update `MUT_REQ_FMT = "<B f 16s 64f B I B"` and `unpack_mut_req()` in [`socket_server.py:40, 77-90`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py#L77-L90), and update `make_raw_mut_req()` in [`test_ppo_daemon.py:45-51`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L45-L51).
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L169-L179) (`handle_client`):
>   - When `last_action is not None`, attribute `deferred_reward`, `cov_success = int(req["delta_edges"] > 0)`, and `crash = int(req["found_crash"] > 0)` to `last_action`, computing `mean_reward = reward_sum[i] / exec_cnt[i] if exec_cnt[i] > 0 else None` (`None` / `"N/A"` when `exec_cnt[i] == 0`).

### Step 6 — Persist monitoring metrics
**File:** `ppo_scheduler/ppo_daemon.py`

Write structured CSV or JSON Lines records every 1,280 sampled decisions. Include operator IDs, sampled and confirmed execution counts, selection frequencies, mean probabilities, collection entropy, per-operator outcomes, completed PPO updates and elapsed time. Keep training entropy separately labelled.

Reset interval counters after recording them, preserve correct attribution of delayed feedback, and flush remaining observations during orderly shutdown. The 1,280-decision interval is a monitoring window, not necessarily ten completed PPO updates.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L127-L204) (`handle_client`):
>   - Track `n_mut_reqs` (`L127`, incremented at `L153`). Every `n_mut_reqs % 1280 == 0`, call `agent.pop_collection_monitoring()`, write a structured JSONL/CSV record (e.g., `${metrics_dir}/ppo_action_monitoring.jsonl`) containing `sampled_hist`, `executed_hist`, `mean_probs`, `collection_entropy` (distinct from `training_entropy` returned by `agent.update()`), per-operator outcomes (`None` where `executed_hist[i] == 0`), `agent._step`, and `time.time() - start_time`.
>   - Reset only the interval accumulators (`sampled_hist.fill(0)`, `executed_hist.fill(0)`, per-op interval sums), while **preserving `last_state` / `last_action`** (`L185–188`) across the 1,280 boundary so decision #1,280's delayed feedback arriving on request #1,281 is attributed cleanly to the next window.
>   - In the `finally:` block of `handle_client()` (`L199–204`), flush any partial window (`n_mut_reqs % 1280 != 0`) before closing.

### Step 7 — Verify the implementation locally
**Affected components:** PPO agent, daemon and monitoring tests.

Use unit tests and simulated feedback to verify entropy values, gradient propagation, histogram counts, action–reward attribution, interval resets and structured logging. Confirm that monitoring does not alter action sampling, rewards or optimizer updates. No integrated fuzzing campaign or coefficient comparison is required at this stage.

> **Codebase Analysis — Exact Target Files & Lines for Verification:**
> - [`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L45-L111): Add a test sending `1,281` synthetic `MSG_MUT_REQ` frames with known operator-dependent rewards/coverage/crashes via `MockConnection` (`L24–42`) to verify: (a) `sum(sampled_hist) == 1280` and `sum(executed_hist) == 1279` on the first flush (since request #1 has no preceding action), (b) unexecuted operators report `None` rather than `0.0`, (c) RNG state / sampled actions match an unmonitored agent given identical `seed_everything()`, and (d) the trailing observation flushes on disconnect (`L199`).

## Completion criteria

- [ ] Existing entropy coefficient remains `0.01` and is configurable.
- [ ] Entropy calculation and gradient propagation are verified.
- [ ] Sampled and confirmed executed actions are monitored across all 14 operators.
- [ ] Actor probabilities and per-operator outcomes are recorded with correct attribution.
- [ ] Structured monitoring records are produced and validated locally.
- [ ] Existing PPO learning behaviour is preserved unless a correctness defect is identified.

## Deferred work

Postpone reference fuzzing campaigns, entropy coefficient ablation, exploration–exploitation evaluation and final coefficient selection until the complete framework is ready for integrated testing.

## Expected outcome and limitations

PPO-9's implementation and monitoring changes will be ready for integration once the completion criteria are satisfied. Whether the historical entropy reduction (2.6220 to 0.7527) represents harmful policy collapse remains unverified and must be assessed later through measured fuzzing outcomes.

The action histogram originates from the uploaded PPO-9 technical guide (§3.5). The additional telemetry and local verification are recommended refinements. The base paper specifies no minimum entropy or entropy coefficient. This document is an implementation plan, not a report of completed code changes or tests.


---

# PPO-10 — Recommended Solution

## Objective

Resolve checkpoint loading failures on PyTorch 2.6+ by storing tensors and simple metadata, allowing the restricted loader (`weights_only=True`) to restore the complete PPO agent. Reserve unrestricted loading for trusted legacy checkpoint migration only.

## Implementation steps

- [ ] **Step 1 — Inspect the existing checkpoint schema.**
  In `ppo_scheduler/agent.py` (`save()`, approximately lines 242–253), inspect the types returned by the state normalizer and configuration dictionary. Identify NumPy arrays, NumPy scalars and other unsupported objects.
  > **Codebase Analysis — Exact Schema & Types Found in Source:**
  > - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L33) & [`L242-L254`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L242-L254): `CHECKPOINT_VERSION = 1` (`L33`); `save()` packs keys `"version"`, `"state_dim"`, `"action_dim"`, `"step"`, `"actor_state"`, `"critic_state"`, `"actor_opt"`, `"critic_opt"`, `"normalizer"`, and `"config"`.
  > - [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L164-L170), [`L197-L203`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L197-L203) & [`L351-L353`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L351-L353): `StatePreprocessor.state_dict()` delegates to `RunningNormalizer.state_dict()` (`L197–203`), which returns `{"n": int, "mean": np.ndarray(dtype=float64, shape=(64,)), "M2": np.ndarray(dtype=float64, shape=(64,)), "dim": int}`. The two `np.ndarray` objects (`"mean"` and `"M2"`) are the exact culprits rejected by PyTorch 2.6+ `weights_only=True`.
  > - [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L28-L97): `self._config.__dict__.copy()` (`agent.py:252`) contains 16 fields of primitive types (`int`, `float`, `str`, `None`, plus `bool` once `ENABLE_KL_EARLY_STOPPING` is added), though any NumPy scalar passed into `PPOConfig(...)` by callers would persist unless explicitly cast to Python primitives.

- [ ] **Step 2 — Convert unsupported objects before saving.**
  Convert numerical NumPy arrays into PyTorch tensors using `torch.from_numpy(array.copy())` and NumPy scalars into Python primitives using `.item()`. Store configuration metadata using supported primitive types and containers. Preserve the original numerical values and dtypes; reject unsupported types explicitly.
  > **Codebase Analysis — Exact Target Files & Lines:**
  > - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L235-L254) (or helper `_encode_normalizer_state()` / `_encode_config_dict()` above `save()` at `L234`):
  >   - Convert `norm_dict["mean"]` and `norm_dict["M2"]` (`state_preprocessor.py:200–201`) via `torch.from_numpy(arr.copy())` — **preserving `torch.float64` (`np.float64`)** so Welford online variance in `RunningNormalizer` (`state_preprocessor.py:168–169`) loses zero precision! Convert `"n"` and `"dim"` via `int(...)`.
  >   - Sanitize `dataclasses.asdict(self._config)` (converting `np.generic` scalars via `.item()` and raising `TypeError` on any value not in `(int, float, bool, str, type(None))`).

- [ ] **Step 3 — Update `PPOAgent.save()`.**
  Add `checkpoint_version: 2` to identify the new format. Retain actor weights, critic weights, both optimizer states, encoded normalizer statistics, configuration metadata, state/action dimensions and the training step. Save the resulting dictionary using `torch.save()`.
  > **Codebase Analysis — Exact Target Files & Lines:**
  > - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L33) & [`L235-L254`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L235-L254):
  >   - Bump `CHECKPOINT_VERSION = 2` at `L33`. Note that existing `save()` at `L243` uses key `"version": CHECKPOINT_VERSION` (and `test_ppo_update.py` / `evaluate.py` load via `agent.load()`); store `"checkpoint_version": CHECKPOINT_VERSION` (and optionally `"version": CHECKPOINT_VERSION` for consistent naming) alongside `"state_dim"`, `"action_dim"`, `"step"`, `"actor_state"`, `"critic_state"`, `"actor_opt"`, `"critic_opt"`, tensor-encoded `"normalizer"`, and primitive-sanitized `"config"` at `L242–254`.

- [ ] **Step 4 — Update `PPOAgent.load()`.**
  In `ppo_scheduler/agent.py` (approximately lines 264–281), explicitly use:
  ```python
  ckpt = torch.load(path, map_location=self._device, weights_only=True)
  ```
  Do not automatically fall back to `weights_only=False` if loading fails.
  > **Codebase Analysis — Exact Target Files & Lines:**
  > - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L264): Replace `ckpt = torch.load(path, map_location=self._device)` at `L264` with `ckpt = torch.load(path, map_location=self._device, weights_only=True)`.

- [ ] **Step 5 — Validate checkpoint compatibility.**
  Before restoring the active agent, validate the checkpoint version, required keys, tensor shapes and normalization statistics. Retain the existing state dimension check (192) and action dimension check against `self._config.ACTION_DIM` (14 for the live agent).
  > **Codebase Analysis — Exact Target Files & Lines:**
  > - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L266-L275):
  >   - Currently `load()` only checks `ckpt.get("state_dim") != 192` (`L266`) and `ckpt.get("action_dim") != self._config.ACTION_DIM` (`L270`), and never validates `"version"` / `"checkpoint_version"` or normalizer shapes before mutating `self.actor` at `L276`!
  >   - Insert full validation at `L266–275` **before** any `load_state_dict()` call: check `isinstance(ckpt, dict)`, verify version `== 2`, verify all required top-level keys exist, retain `state_dim == 192` and `action_dim == self._config.ACTION_DIM`, and verify `ckpt["normalizer"]["mean"]` and `["M2"]` are finite 1-D `torch.Tensor`s of shape `(64,)` (`StatePreprocessor.CONTINUOUS_DIM` at `state_preprocessor.py:298`) with `n >= 0` and `dim == 64`.

- [ ] **Step 6 — Restore the complete training state.**
  Convert tensor-encoded normalizer arrays back into NumPy arrays where required by the preprocessor, using `tensor.detach().cpu().numpy().copy()`. Restore the actor, critic, both optimizers, normalizer and training counter through their existing restoration mechanisms. Validate relevant configuration metadata and reject incompatible checkpoints explicitly.
  > **Codebase Analysis — Exact Target Files & Lines:**
  > - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L276-L281) & [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L205-L209):
  >   - Decode `ckpt["normalizer"]` into `{"n": int(nd["n"]), "mean": nd["mean"].detach().cpu().numpy().astype(np.float64, copy=True), "M2": nd["M2"].detach().cpu().numpy().astype(np.float64, copy=True), "dim": int(nd["dim"])}` and pass it to `self._preprocessor.load_state_dict(...)` (`agent.py:280`, which calls `RunningNormalizer.load_state_dict()` at `state_preprocessor.py:205–209`). If `StatePreprocessor` also holds `_staging_normalizer` (`PPO-5 & PPO-6` Step 2), synchronize both normalizers inside `StatePreprocessor.load_state_dict()` (`state_preprocessor.py:355–357`).
  >   - Restore `self.actor`, `self.critic`, `self._actor_opt`, `self._critic_opt`, and `self._step` (plus `self._global_epoch` from `PPO-8`) at `agent.py:276–281`.

- [ ] **Step 7 — Migrate existing trusted checkpoints.**
  Create a separate one-time migration utility that loads only trusted legacy files with `weights_only=False`, converts unsupported objects, adds the new format version and saves to a different path. Verify the migrated file using `weights_only=True` before replacing any original file. Never use unrestricted loading for untrusted checkpoints.
  > **Codebase Analysis — Exact Target Files & Lines:**
  > - Create standalone CLI script `ppo_scheduler/migrate_checkpoint.py` (currently `ppo_scheduler/checkpoints/` is empty on disk, so no legacy `.pt` files are checked into Git, making this utility strictly for any external/archived v1 checkpoints). Load v1 dict (`ckpt.get("version") == 1`), encode `ckpt["normalizer"]["mean"]` and `["M2"]` to `torch.float64` tensors, set `"checkpoint_version": 2` / `"version": 2`, save to `<output>.pt`, and immediately test `torch.load(output_path, weights_only=True)`.

- [ ] **Step 8 — Perform checkpoint round-trip testing.**
  Save a trained agent, load it into a newly initialized compatible agent and compare network weights, optimizer states, normalization values and dtypes, training counter, actor probabilities and critic predictions for identical fixed observations. Freeze normalization updates during the comparison. Test rejection of invalid versions, missing keys and incompatible dimensions, then confirm that training can resume.
  > **Codebase Analysis — Exact Target Files & Lines for Verification:**
  > - [`ppo_scheduler/tests/`](file:///home/captainalan2/Research/ppo_scheduler/tests): Currently **no checkpoint test exists anywhere in `ppo_scheduler/tests/`**! Add `TestPPOCheckpoint` in [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py#L130-L140) (or a new `ppo_scheduler/tests/test_checkpoint.py`) that runs `agent.update(buf)`, saves to `tmp_path / "ckpt.pt"`, loads into a fresh `PPOAgent`, sets `eval_mode()` (`state_preprocessor.py:309–311`), asserts `mean.dtype == np.float64` and `M2.dtype == np.float64`, compares `dist.probs` and `critic(x)`, tests `ValueError` on wrong version/missing keys/`ACTION_DIM` mismatch, and executes a post-load `agent.update()` step.

## Acceptance criteria

- New and migrated compatible checkpoints load successfully with `weights_only=True` on PyTorch 2.6+.
- Restored agents preserve their learned parameters, optimizer history and preprocessing behaviour.
- Invalid or incompatible checkpoints fail explicitly without activating a partially restored agent.
- Unrestricted loading is confined to explicit, trusted legacy migration.

## Scope and implementation notes

- No changes are required to PPO rewards, losses, backpropagation or network architecture for this issue.
- PPO-11 (campaign checkpoint persistence) and PPO-12 (offline/live model compatibility) remain separate issues.
- The version number and migration utility are recommended design choices, not requirements of the base paper. Exact normalizer keys and types must be confirmed against the source code before implementation. This plan has not been executed against the repository.

**Basis:** Supplied PPO issue assessment (PPO-10) and technical breakdown (§2.2 and §3.2), refined to retain restricted checkpoint loading by default.


---

# PPO-11 — Recommended Solution Implementation Steps

**Objective:** Preserve the trained PPO agent during and after fuzzing campaigns, support intentional training resumption, and maintain experimental independence.

The original proposed solution adds a checkpoint path to the campaign launcher. The following steps extend that solution to provide reliable checkpoint persistence.

### Step 1 — Separate checkpoint loading and saving

**File:** `ppo_scheduler/ppo_daemon.py`

Replace the existing combined `--checkpoint` argument with two independent arguments:

- `--load-checkpoint`: Specifies an existing checkpoint to restore.
- `--save-checkpoint`: Specifies where the trained model should be saved.

This prevents accidentally loading a previous model when starting an independent campaign.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L208-L214) (`main` CLI parser): Replace `parser.add_argument("--checkpoint", type=str, default="", help="Path to model checkpoint to load/save")` at `L211` with `--load-checkpoint` (`default=""`) and `--save-checkpoint` (`default=""`).

### Step 2 — Implement explicit initialization behaviour

**File:** `ppo_scheduler/ppo_daemon.py`

During daemon initialization, determine whether to initialize a fresh agent or restore a previously trained agent.

| Condition | Behaviour |
|---|---|
| No load checkpoint supplied | Initialize a fresh PPO agent |
| Valid load checkpoint supplied | Restore the saved training state |
| Invalid load checkpoint supplied | Report an error and terminate startup |

Fresh training should remain the default behaviour.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L225-L231) (`main`):
>   - Currently `if args.checkpoint and os.path.exists(args.checkpoint): agent.load(args.checkpoint)` (`L228–230`) silently ignores a missing `--checkpoint` file and starts fresh!
>   - Replace `L228–230`: if `args.load_checkpoint` is non-empty, check `if not os.path.isfile(args.load_checkpoint): logger.error(...); sys.exit(1)` and wrap `agent.load(args.load_checkpoint)` in `try ... except Exception as e: logger.error(...); sys.exit(1)` so invalid/missing load checkpoints fail fast before `server.start()` (`L258`).

### Step 3 — Create campaign-specific checkpoint directories

**File:** `adaptive-fuzzer/scripts/run_campaign.sh`

Create a unique checkpoint directory for each independent fuzzing campaign and pass the save destination to the PPO daemon.

```bash
CKPT_DIR="${OUT_DIR}/checkpoints"
mkdir -p "$CKPT_DIR"
```

Ensure `OUT_DIR` is unique for each independent trial.

Add the following argument to the daemon launch command:

```bash
--save-checkpoint "${CKPT_DIR}/ppo_final.pt"
```

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L33-L36):
>   - Currently `OUT_DIR="${3:-${PROJECT_DIR}/fuzzing_out/campaign_${TARGET}}"` (`L35`) reuses the **same static path** across repeated runs when `$3` is omitted! Change default `L35` to include a timestamp/trial suffix, e.g., `RUN_ID="$(date +%Y%m%d_%H%M%S)"` and `OUT_DIR="${3:-${PROJECT_DIR}/fuzzing_out/campaign_${TARGET}_${RUN_ID}}"`.
> - [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L134-L140) & [`L176`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L176):
>   - Move directory creation (`L176`) **above** Step 1 (`L134`), add `CKPT_DIR="${OUT_DIR}/checkpoints"` and `mkdir -p "$CKPT_DIR"`, and append `--save-checkpoint "${CKPT_DIR}/ppo_final.pt"` to the `python3 "${RESEARCH_DIR}/ppo_scheduler/ppo_daemon.py"` invocation at `L136–138` (plus optional env/CLI pass-through if resuming via `--load-checkpoint`).

### Step 4 — Ensure complete PPO training state is saved

**File:** `ppo_scheduler/agent.py`

Ensure the checkpoint contains:

- Actor and critic network weights.
- Actor and critic optimizer states.
- State normalization statistics.
- Configuration and architecture metadata.
- Training update, global epoch and policy version counters, where implemented.

Use the tensor-based checkpoint representation recommended in PPO-10.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L235-L281) (`PPOAgent.save` at `L235–254`, `PPOAgent.load` at `L256–281`):
>   - `L242–253` already serializes `"state_dim"`, `"action_dim"`, `"step"` (`self._step`), `"actor_state"`, `"critic_state"`, `"actor_opt"`, `"critic_opt"`, `"normalizer"`, and `"config"`.
>   - Add `"global_epoch": self._global_epoch` (from `PPO-8` Step 5), `"policy_version": self._step` (from `PPO-5 & PPO-6` Step 6), and `"checkpoint_version": 2` using the `torch.Tensor` + Python-primitive format from `PPO-10` Steps 2–3, and restore them in `load()` (`L276–281`).

### Step 5 — Introduce periodic checkpointing

**Files:** `ppo_scheduler/config.py`, `ppo_scheduler/ppo_daemon.py`

Introduce a configurable checkpoint interval:

```python
CHECKPOINT_INTERVAL_SECONDS = 300
```

Save the latest training state approximately every five minutes as `ppo_latest.pt`. This minimizes the loss of learned parameters during unexpected campaign termination.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L95-L97) (`PPOConfig`) & [`L101-L136`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L101-L136) (`_validate`):
>   - Right below `CHECKPOINT_DIR: str = "checkpoints"` (`L95–96`), add `CHECKPOINT_INTERVAL_SECONDS: float = 300.0` and `CHECKPOINT_RETENTION_COUNT: int = 3`, validating `CHECKPOINT_INTERVAL_SECONDS > 0` and `CHECKPOINT_RETENTION_COUNT >= 1` in `_validate()`.
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L118-L204) (`handle_client`):
>   - Pass `save_checkpoint_path: str` into `handle_client()` (`L118–125`), initialize `last_ckpt_time = time.monotonic()` before the loop (`L137`), and check `(time.monotonic() - last_ckpt_time) >= config.CHECKPOINT_INTERVAL_SECONDS` after each completed `agent.update()`, saving `ppo_latest.pt` into `os.path.dirname(os.path.abspath(save_checkpoint_path))`.

### Step 6 — Save checkpoints at safe training boundaries

**File:** `ppo_scheduler/ppo_daemon.py`

Perform checkpoint saving after a complete PPO rollout optimization.

Ensure the actor, critic, optimizers and normalizer are not being modified during serialization. If asynchronous training is retained, use appropriate synchronization or a consistent snapshot.

This prevents saving inconsistent training states.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L180-L183) (`handle_client`) & [`L244-L256`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L244-L256) (`_shutdown`):
>   - Under synchronous PPO (`PPO-5 & PPO-6`), execute periodic saves (`ppo_latest.pt` + versioned snapshot) **immediately after** `agent.update(buffer)` and `commit_normalizer_snapshot()` complete (`L180–183`) and **before** `agent.select_action()` resumes collection.
>   - **CRITICAL SIGNAL-HANDLER HAZARD:** Currently `_shutdown(signum, frame)` (`L244–253`) calls `agent.save(args.checkpoint)` (`L250`) and `sys.exit(0)` (`L253`) **directly inside the `SIGINT`/`SIGTERM` signal handler**! If `SIGTERM` arrives while `agent.update()` is mid-way through minibatch backpropagation (`agent.py:211–219`), `_shutdown` interrupts Python mid-epoch and writes **partially updated actor/critic/optimizer weights**! Refactor `_shutdown()` at `L244–256` to only set a module/closure flag `shutdown_requested = True` (avoiding `agent.save()` and `sys.exit()` inside the handler) so any active `agent.update()` finishes cleanly first.

### Step 7 — Implement atomic checkpoint saving

**File:** `ppo_scheduler/agent.py`

Modify the saving mechanism to write the checkpoint into a temporary file before replacing the existing checkpoint.

```python
torch.save(checkpoint, temporary_path)
os.replace(temporary_path, final_path)
```

Keep both paths on the same filesystem.

This protects the previous valid checkpoint if the process terminates during serialization.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L235-L255) (`PPOAgent.save`):
>   - Currently `save()` calls `torch.save(checkpoint, path)` directly at `L254`.
>   - Replace `L241` & `L254` with: `abs_path = os.path.abspath(path); dir_name = os.path.dirname(abs_path); os.makedirs(dir_name, exist_ok=True); tmp_path = f"{abs_path}.tmp.{os.getpid()}"`, then `torch.save(checkpoint, tmp_path)` followed by `os.replace(tmp_path, abs_path)` (cleaning up `tmp_path` in an `except:` block on write failure). Placing `tmp_path` in `dir_name` guarantees same-filesystem atomic `rename(2)`.

### Step 8 — Implement orderly shutdown checkpointing

**Files:** `ppo_scheduler/ppo_daemon.py`, `run_campaign.sh`

When the campaign terminates normally:

1. Stop collecting new experiences.
2. Finish any active training update and drain accepted rollouts.
3. Save the final PPO checkpoint.
4. Release resources and terminate the daemon.

Ensure the campaign launcher waits for the daemon to finish saving before completing its cleanup process.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L139-L149), [`L199-L204`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L199-L204) & [`L244-L267`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L244-L267):
>   - Check `while not shutdown_requested:` in both `handle_client()` (`L139`) and `main()` (`L261`), and set a short socket timeout on `conn` (e.g., `conn.settimeout(0.5)`) inside `handle_client()` (`L138`, handling `socket.timeout` with `continue` at `L142`) so an idle client connection wakes within 0.5 s when `SIGTERM` sets `shutdown_requested = True`.
>   - Once the `while` loops exit (after any in-progress synchronous `agent.update()` finishes), execute final `agent.save(args.save_checkpoint)`, `server.close()`, and exit cleanly in `main()`'s `finally:` block (`L261–267`).
> - [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L115-L130) (`cleanup`):
>   - Verify `cleanup()` (`L118–122`): it already executes `kill -TERM "$PPO_PID"` (`L119`) followed by blocking `wait "$PPO_PID"` (`L120`) **before** `rm -f "$AI_SOCK"` (`L128`), which will now wait cleanly for `ppo_daemon.py` to finish any active rollout update and atomic `ppo_final.pt` write.

### Step 9 — Implement checkpoint retention

**File:** `ppo_scheduler/ppo_daemon.py`

Retain the latest three periodic checkpoint versions alongside the final model.

Example directory structure:

```text
checkpoints/
├── ppo_update_0100.pt
├── ppo_update_0200.pt
├── ppo_update_0300.pt
├── ppo_latest.pt
└── ppo_final.pt
```

This provides alternative recovery points if the latest checkpoint becomes corrupted.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L118-L204) (helper `_save_periodic_checkpoints()` called from `handle_client()`):
>   - Maintain a `collections.deque(maxlen=config.CHECKPOINT_RETENTION_COUNT)` (or glob sorted `ppo_update_*.pt` files in `ckpt_dir`). On each periodic interval: (1) save `ppo_update_{agent._step:04d}.pt` atomically via `agent.save()`, (2) save/update `ppo_latest.pt` atomically via `agent.save()`, and (3) `os.unlink()` any older `ppo_update_*.pt` beyond the newest `3`, never touching `ppo_latest.pt` or `ppo_final.pt`.

### Step 10 — Introduce checkpoint logging

**File:** `ppo_scheduler/ppo_daemon.py`

Record the initialization mode, loaded checkpoint path, saved checkpoint path, training counters, saving duration and any checkpoint failures.

This improves experimental traceability and simplifies debugging.

> **Codebase Analysis — Exact Target Files & Lines:**
> - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L226-L231) & [`L248-L252`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L248-L252):
>   - At startup (`L226–231`), log either `"Initialized fresh PPOAgent (step=0, global_epoch=0)"` or `"Restored PPOAgent from %s (step=%d, global_epoch=%d) in %.1f ms"`.
>   - Around every periodic and final `agent.save(...)` call, measure `(time.monotonic() - t0) * 1000.0` and log path, `agent._step`, `agent._global_epoch`, duration in ms, and `logger.exception(...)` on any I/O error.

### Step 11 — Verify the implementation

- [ ] Fresh campaigns initialize without loading previous weights.
- [ ] Periodic checkpoints are saved successfully.
- [ ] Normal campaign termination produces a final checkpoint.
- [ ] Previous valid checkpoints survive interrupted writes.
- [ ] Explicit resumption restores the saved training state.
- [ ] Independent campaigns maintain separate checkpoint files.
- [ ] Restored actor probabilities match the original actor probabilities for identical observations.

> **Codebase Analysis — Exact Target Files & Lines for Verification:**
> - [`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py#L88-L111) & [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py#L130-L140): Add unit tests verifying (a) `CHECKPOINT_INTERVAL_SECONDS=0.01` creates `ppo_latest.pt` and prunes `ppo_update_*.pt` to at most 3 files across 5 rollout updates, (b) simulated `OSError` during `torch.save()` leaves the prior `ppo_latest.pt` intact via `os.replace()` atomicity, and (c) deferred `shutdown_requested` saves `ppo_final.pt` only after completing an active update.

## Final recommended process flow

1. **Campaign initialization** — Fresh training or explicit checkpoint restoration.
2. **Collect rollout** — 128 transitions.
3. **Perform PPO optimization** — Update actor and critic weights.
4. **Complete training update** — Reach a consistent training boundary.
5. **Check periodic saving interval** — Save atomically if the interval has elapsed.
6. **Continue fuzzing and training** — Repeat the rollout cycle.
7. **Campaign termination** — Finish pending training and save final checkpoint.
8. **Terminate PPO daemon** — Preserve learned training state.

## Files requiring modifications

| File | Required modifications |
|---|---|
| `run_campaign.sh` | Checkpoint destinations and orderly shutdown |
| `ppo_daemon.py` | CLI arguments, initialization, periodic saving, synchronization, retention and logging |
| `agent.py` | Complete training-state serialization and atomic saving |
| `config.py` | Checkpoint interval and retention configuration |

**Recommended defaults:** Fresh initialization, five-minute periodic checkpointing, three retained periodic checkpoints, atomic saving and final shutdown checkpointing.

These are proposed engineering defaults rather than requirements of the base paper. The implementation steps have been derived from the issue documents and PPO-11 discussion; the complete source code and shutdown behaviour still require verification.


---

# PPO-12 and DOC-1 — Recommended Solutions

## 1. PPO-12 — Mock and Live Action Dimension Mismatch

**Classification:** Test configuration alignment and preventive checkpoint isolation; not a live PPO learning defect.

The mock environment remains exclusively for development and regression testing. Align its default action dimension with the 14-action live configuration so that isolated PPO tests exercise the same output size. Synthetic actions and rewards remain test-only and do not imply transferable policy knowledge.

| Step | Change | Description |
|---|---|---|
| 1 | Align action dimensions | Change the default `--action_dim` in `train.py` from 8 to 14, preferably referencing a shared configuration constant. Retain the live action dimension at 14. Check `evaluate.py` for any inconsistent defaults. |
| 2 | Extend mock action support | Update `environment.py` so all 14 synthetic actions have valid reward probability entries (`_COVERAGE_PROB`, `_CRASH_PROB`, `_NOVELTY_PROB`) and valid history indexing. Keep probabilities synthetic and documented; reserve two entries in each 16-slot operator feature block. |
| 3 | Update mock tests | Verify 14-action actor outputs, valid sampled IDs (0–13), environment transitions, finite losses and learning behaviour. Retain explicitly configured smaller action spaces where useful for unit tests. Generate new mock checkpoints rather than reusing eight-action weights. |
| 4 | Separate checkpoint destinations | Store mock-generated checkpoints separately from live campaign checkpoints. Never use mock weights or normalization statistics to initialize live campaigns. |
| 5 | Add checkpoint environment validation | Tag checkpoints with their originating environment (`mock` or `live_afl`). Reject mock checkpoints in the live loader even when their dimensions match. Retain existing dimension checks and handle legacy checkpoints through explicit provenance verification or migration. |
| 6 | Verify alignment and isolation | Confirm that mock and live agents both default to 14 actions, mock training and evaluation work, matching-dimension mock checkpoints are rejected by live loading, and valid compatible live checkpoints can be restored. |

> **Codebase Analysis — Exact Target Files & Lines per Step (PPO-12):**
> - **Step 1 (`Align action dimensions`):**
>   - [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L31-L34): Change `ACTION_DIM: int = 8` (`L32`) to `DEFAULT_ACTION_DIM = 14` / `ACTION_DIM: int = 14` (matching `TOTAL_OPERATORS = 14` in [`operators.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.h#L37) and [`socket_server.py`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py#L37)).
>   - [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L170): Change `p.add_argument("--action_dim", type=int, default=8)` (`L170`) to default to `PPOConfig.ACTION_DIM` (`14`).
>   - [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py#L118): **Inconsistency confirmed in codebase** — `evaluate.py:118` also hard-codes `p.add_argument("--action_dim", type=int, default=8)`; change to `PPOConfig.ACTION_DIM` (`14`).
>   - [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L225): Already initializes `PPOConfig(ACTION_DIM=TOTAL_OPERATORS, ROLLOUT_LENGTH=128)` (`14`).
> - **Step 2 (`Extend mock action support`):**
>   - [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L64-L69), [`L101-L103`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L101-L103) & [`L246-L256`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L246-L256): `_COVERAGE_PROB` (`L64–65`), `_CRASH_PROB` (`L66–67`), and `_NOVELTY_PROB` (`L68–69`) **already contain 16 entries**, and `_usage` / `_success` (`L101–102`) allocate `NUM_OPERATOR_SLOTS = 16` ([`state_preprocessor.py:41`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L41)). Under `ACTION_DIM = 14`, actions `0..13` index directly into slots `0..13` while indices `14..15` stay `0.0` across `[128:144]`, `[144:160]`, and `[160:176]` (`L247–255`); document this 14-active + 2-reserved convention at `environment.py:60–70`.
> - **Step 3 (`Update mock tests`):**
>   - [`test_environment.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_environment.py#L14-L15), [`test_networks.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_networks.py#L13-L14), [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py#L18-L21), & [`test_state.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_state.py#L19): Existing tests pass explicit small `ACTION_DIM` (`2`, `4`, `8`) and remain unaffected; add default `PPOConfig()` (`ACTION_DIM=14`) tests verifying `(batch, 14)` logits, valid `0..13` sampling, and zeroed `14..15` operator slots. (`ppo_scheduler/checkpoints/` is empty on disk, so no stale 8-action `.pt` files exist.)
> - **Step 4 (`Separate checkpoint destinations`):**
>   - [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L95-L96) & [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L153-L157) / [`L173`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L173): Change mock default `CHECKPOINT_DIR` / `--checkpoint_dir` from `"checkpoints"` to `"mock_checkpoints"` so offline mock runs are isolated from live `${OUT_DIR}/checkpoints` ([`run_campaign.sh:35`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L35)).
> - **Step 5 (`Add checkpoint environment validation`):**
>   - [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L235-L281): Add `environment: str = "live_afl"` to `PPOAgent.save()` (`L235`, stored as `"environment"` in `checkpoint` at `L243`) and `expected_environment: Optional[str] = None` to `PPOAgent.load()` (`L256`), raising `ValueError` at `L275` when `expected_environment is not None and ckpt.get("environment") != expected_environment`. Pass `environment="mock"` in [`train.py:157`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L157), and pass `environment="live_afl"` / `expected_environment="live_afl"` in [`ppo_daemon.py:230, 250`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L230).
> - **Step 6 (`Verify alignment and isolation`):**
>   - [`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py) & [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py): Add unit tests asserting `PPOConfig().ACTION_DIM == 14`, confirming a 14-action `"mock"` checkpoint raises `ValueError` when loaded with `expected_environment="live_afl"`, and confirming a 14-action `"live_afl"` checkpoint loads cleanly.

**Expected outcome:** Both environments default to 14 actions, enabling representative action-shape testing without changing the live PPO learning algorithm or introducing mock-to-live pre-training.

## 2. DOC-1 — Incomplete Live PPO State Representation

**Classification:** Required architectural enhancement for the intended project design.

Extend the live feedback aggregator to follow the richer mock state layout using actual execution feedback. Keep the total state dimension at 192 and the live action dimension at 14.

### Target state layout

| State indices (inclusive) | Dimensions | Feature group |
|---|---:|---|
| 0–127 | 128 | Binary coverage |
| 128–143 | 16 | Operator usage EMA |
| 144–159 | 16 | Operator success EMA |
| 160–175 | 16 | Last executed operator one-hot encoding |
| 176–191 | 16 | Campaign telemetry |
| **Total** | **192** | |

Use 14 operator entries and two zero-valued reserved entries in each operator-specific block.

### Implementation steps

| Step | Change | Description |
|---|---|---|
| 1 | Define the live state schema | Inspect the mock feature definitions and establish explicit offsets, feature meanings, scaling, decay factors and reset rules in `aggregator.h` and the corresponding Python configuration. |
| 2 | Retain binary coverage encoding | Preserve the existing live 128-dimensional coverage folding initially. Keep the full cumulative coverage bitmap separate for novelty reward calculation (PPO-4). |
| 3 | Extend operator usage tracking | In `aggregator.c`, replace the unbounded decayed usage count with a bounded EMA: `u[i] = beta * u[i] + (1 - beta) * indicator(i == executed_op)`. Update all valid operator entries after confirmed execution. |
| 4 | Add operator success tracking | Maintain a per-operator success EMA using actual new-coverage feedback: `q[a] = beta_s * q[a] + (1 - beta_s) * success`, where success is 1 for new coverage and 0 otherwise. Update only the executed operator; retain execution counts internally to distinguish untested operators from failures. |
| 5 | Add last-operator encoding | Clear the 16-element block and set the entry for the last confirmed executed operator to 1. Leave the block zero before any valid action has completed. |
| 6 | Add campaign telemetry | Inspect the mock telemetry definitions and available live metadata. Populate the 16-slot block with documented real measurements, prioritizing coverage density, recent coverage gains, novelty/crash rates, reward and stagnation. Add seed size, execution timing and corpus statistics only where reliably available. Define scaling and reserve unavailable slots explicitly rather than inventing values. |
| 7 | Assemble the observation | Update the state construction function in `aggregator.c` to concatenate the five feature groups at the specified offsets. Verify the daemon receives the correct 192-element float vector. Update `mutator.c` only if additional feedback metadata is required. |
| 8 | Preserve feedback chronology | Attribute completed execution feedback to the actual preceding action, calculate novelty/reward before committing coverage updates, update history and telemetry, then construct the next observation. Preserve PPO-2 action–reward pairing and PPO-3 episode boundaries; reset seed-local features appropriately. |
| 9 | Verify preprocessing and checkpoint compatibility | Check normalization of the new features and handling of reserved slots. Introduce a new live state schema version and reject incompatible old-schema checkpoints. Start the first new-schema campaign with fresh actor, critic, optimizers and normalizer. |
| 10 | Test and evaluate | Add deterministic tests for feature offsets, EMA calculations, one-hot encoding, reserved slots, reset behaviour and feedback ordering. Run live integration tests and compare the original and enriched states under matched campaigns using coverage, mutation efficiency, vulnerability discovery and throughput. |

> **Codebase Analysis — Exact Target Files & Lines per Step (DOC-1):**
> - **Step 1 (`Define the live state schema`):**
>   - [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L25-L30), [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L35-L44), & [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L42-L57): Define explicit sub-slice offsets inside `history[64]` (`aggregator.h:26–30`): `HIST_USAGE_OFFSET 0` (`0..15` $\to$ state `128..143`), `HIST_SUCCESS_OFFSET 16` (`16..31` $\to$ state `144..159`), `HIST_LAST_OP_OFFSET 32` (`32..47` $\to$ state `160..175`), `HIST_TELEM_OFFSET 48` (`48..63` $\to$ state `176..191`), active operator count `14` ([`operators.h:37`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/operators.h#L37)) with `2` reserved zero slots per block (`14..15`, `30..31`, `46..47`), plus `USAGE_EMA_BETA` and `SUCCESS_EMA_BETA`, matching `USAGE_SLICE`, `SUCCESS_SLICE`, `LAST_OP_SLICE`, and `TELEM_SLICE` in `state_preprocessor.py:36–39`.
> - **Step 2 (`Retain binary coverage encoding`):**
>   - [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L43-L56) (`agg_fold_bitmap`), [`L84-L102`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L84-L102) (`global_bitmap`), & [`L173-L178`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L173-L178) (`agg_build_mut_request`): Retain `agg_fold_bitmap(snap->trace_bits, snap->bitmap_size, out_msg->coverage_vec)` (`L175–176`, unpacked via `np.unpackbits` into `state[0:128]` at [`ppo_daemon.py:106`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L106)) and keep `agg->global_bitmap` (`aggregator.h:61`) dedicated to novelty rewards (`L96–99`).
> - **Step 3 (`Extend operator usage tracking`):**
>   - [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L147-L154) (`agg_update_history`) & [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L29): Currently `agg_update_history()` (`L149–153`) decays all 64 slots (`agg->history[i] *= HISTORY_DECAY`) and adds `+ 1.0f` unbounded (growing up to `20.0`). Restrict the loop to `i in [0, 14)`, replacing it with bounded EMA `agg->history[HIST_USAGE_OFFSET + i] = beta * agg->history[HIST_USAGE_OFFSET + i] + (1.0f - beta) * (i == executed_op ? 1.0f : 0.0f)` and keeping `agg->history[14..15] = 0.0f`.
> - **Step 4 (`Add operator success tracking`):**
>   - [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L59-L71) (`aggregator_t`) & [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L140-L155): Add `uint64_t op_exec_counts[16];` to `aggregator_t` (`aggregator.h:70`). For confirmed `executed_op < 14`, increment `agg->op_exec_counts[executed_op]++` and update `agg->history[HIST_SUCCESS_OFFSET + executed_op] = beta_s * agg->history[16 + executed_op] + (1.0f - beta_s) * (agg->last_delta_cov > 0 ? 1.0f : 0.0f)` while leaving non-executed operators unchanged and `agg->history[30..31] = 0.0f`.
> - **Step 5 (`Add last-operator encoding`):**
>   - [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L140-L155), [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L258-L267) (`validate_state`), & [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L109-L114): Clear `memset(&agg->history[HIST_LAST_OP_OFFSET], 0, 16 * sizeof(float))`, and after any confirmed execution with `executed_op < 14`, set `agg->history[HIST_LAST_OP_OFFSET + executed_op] = 1.0f` (remaining all-zero before the first completed mutation). This satisfies `validate_state()` (`state_preprocessor.py:258–267`) natively without triggering the silent zero-out workaround in `ppo_daemon.py:110–113`.
> - **Step 6 (`Add campaign telemetry`):**
>   - [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L46-L71) (`afl_snapshot_t` & `aggregator_t`), [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L44-L52), [`AFLplusplus/include/afl-fuzz.h`](file:///home/captainalan2/Research/AFLplusplus/include/afl-fuzz.h#L153-L208) / [`L561-L648`](file:///home/captainalan2/Research/AFLplusplus/include/afl-fuzz.h#L561-L648), & [`forkserver.h`](file:///home/captainalan2/Research/AFLplusplus/include/forkserver.h#L117-L132):
>     - Mock telemetry reference indices live at [`environment.py:42-57, 262-306`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L42-L57).
>     - Currently `afl_snapshot_t` (`aggregator.h:46–52`) only passes `trace_bits`, `bitmap_size`, `saved_crashes`, `saved_hangs`, and `current_entry`.
>     - Real telemetry directly available in `aggregator_t` (`aggregator.h:59–71`): cumulative `global_edges_count / 65536.0f` (maintain incremental counter at `aggregator.c:98`), `last_delta_cov`, `execs_since_last_cov` stagnation counter, `novel_exec_count / total_execs`, `saved_crashes`, `last_reward`, and `execs_on_current_seed`.
>     - Real AFL++ metadata available via `state->afl` in `mutator.c:44–52` (by adding optional fields to `afl_snapshot_t` in `aggregator.h:46–52`): `afl->queued_items` (`afl-fuzz.h:561`), `afl->pending_not_fuzzed` (`L568`), `afl->queue_cycle` (`L585`), `afl->cycles_wo_finds` (`L586`), `afl->total_tmouts` (`L581`), `afl->fsrv.last_run_timed_out` (`forkserver.h:132`), and when `afl->queue_cur != NULL` (`afl-fuzz.h:647`): seed length `queue_cur->len` (`L156`), `queue_cur->exec_us` (`L184`), `queue_cur->depth` (`L186`), `queue_cur->perf_score` (`L198`). Keep any unused slots in `agg->history[48..63]` explicitly `0.0f`.
> - **Step 7 (`Assemble the observation`):**
>   - [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L163-L183) (`agg_build_mut_request`), [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L44-L73), & [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L104-L115) (`decode_192d_state`): `agg_build_mut_request()` (`aggregator.c:180–182`) already copies `agg->history[0..63]` verbatim into `out_msg->history_vec[64]`, and `decode_192d_state()` (`ppo_daemon.py:115`) concatenates `[cov_bits (128), hist (64)]` into the `(192,)` float32 array. Populate telemetry slots `agg->history[48..63]` inside `aggregator.c` before `memcpy` (`L181`) and pass extended `afl_snapshot_t` fields from `mutator.c:44–52`.
> - **Step 8 (`Preserve feedback chronology`):**
>   - [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L28-L38) (`mutator_state_t`) & [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L41-L89), [`L141-L143`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L141-L143), & [`L293-L306`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L293-L306):
>     - **CRITICAL C CHRONOLOGY FIX:** Currently `afl_custom_fuzz()` calls `agg_update_history(&data->agg, chosen_op)` at `mutator.c:298` **before** AFL++ executes the mutated buffer (`L302–308`), and `select_next_action()` (`L55`) calls `agg_compute_reward(&state->agg, &snap)` without `state->last_action` (furthermore, on the very first `afl_custom_fuzz()` call, `snap` contains the unmutated seed's dry-run, not a custom operator execution!).
>     - Add `uint8_t has_pending_action;` to `mutator_state_t` (`mutator.h:37`, initialized to `0` at `mutator.c:142`). Remove `agg_update_history()` from `mutator.c:298` (setting `data->last_action = chosen_op; data->has_pending_action = 1;` at `L295`), and in `select_next_action()` (`mutator.c:55–73`): (1) call `agg_compute_reward(&state->agg, &snap)` (`L55`), (2) if `state->has_pending_action`, credit `state->last_action` in `aggregator.c` (usage EMA `0..13`, success EMA `16..29` using `agg->last_delta_cov`, last-op one-hot `32..45`), (3) update telemetry `48..63` (resetting seed-local counters when `agg->last_entry_changed == 1`), and (4) call `agg_build_mut_request(&state->agg, &snap, r_deferred, &req)` (`L72`).
> - **Step 9 (`Verify preprocessing and checkpoint compatibility`):**
>   - [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L164-L196) (`RunningNormalizer`), [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py), & [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L33) / [`L242-L281`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L242-L281): `RunningNormalizer` initializes `self._M2 = np.ones(dim, dtype=np.float64)` (`state_preprocessor.py:169`) and divides by `self.std + self._eps` (`L195`), so constant-zero reserved slots normalize cleanly to `0.0` without `NaN`s. Add `STATE_SCHEMA_VERSION = 2` in `config.py` / `agent.py:33`, persist `"state_schema_version": 2` in `PPOAgent.save()` (`agent.py:243`), and reject mismatched `state_schema_version` in `PPOAgent.load()` (`agent.py:266`).
> - **Step 10 (`Test and evaluate`):**
>   - [`test_aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/tests/test_aggregator.c#L166-L236) (`make -C adaptive-fuzzer/c_mutator test_agg`), [`test_state.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_state.py), & [`test_ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_daemon.py): Update `test_history_decay()` (`test_aggregator.c:166–191`) for bounded `[0, 1]` usage EMA and add deterministic C unit tests verifying `history[16..29]` success EMA updates, `history[32..45]` one-hot transitions (including all-zero initial dry-run state), `0.0f` invariants on reserved slots (`14..15`, `30..31`, `46..47`), seed-switch local resets, and end-to-end `decode_192d_state()` + `validate_state(..., action_dim=14)` acceptance in `test_ppo_daemon.py`.

**Expected outcome:** A richer live PPO observation containing actual operator usage, operator effectiveness, previous-action context and campaign conditions. Actor/critic dimensions, action count, PPO loss and GAE remain unchanged; the benefit of the richer representation must be measured experimentally.

## Implementation notes

- PPO-12 checkpoint isolation can be implemented alongside PPO-10 and PPO-11; it is not a prerequisite for changing the live state layout.
- DOC-1 should be implemented incrementally: usage and success tracking, last-operator encoding, essential telemetry, then remaining telemetry.
- The base paper specifies a 128-dimensional binary coverage vector and a 64-dimensional mutation history vector (Section III-B.1). The four 16-dimensional history blocks are a project-specific design choice.
- This plan reflects the agreed discussion, not a verified source-code patch. Exact mock telemetry fields, live metadata availability, import dependencies and update ordering must be checked in the repository before implementation. EMA definitions and checkpoint metadata are proposed implementation choices.
