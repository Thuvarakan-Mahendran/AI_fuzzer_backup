# Adaptive Fuzzing Framework: Comprehensive PPO Mutation Scheduler (`PPO*`) Issues Breakdown

> **Reference Context:** Khan, Pashiourtides, Marnerides, *"Adaptive Fuzzing Framework for Embedded Systems Vulnerability Detection Using Reinforcement and Deep Learning"*, IEEE DSC 2025 (referred to herein as the "base paper" or "Alg. 1").  
> **Evaluation Scope:** All algorithmic, structural, training, logging, checkpointing, and integration issues designated under the `PPO*` category within Module A (PPO Mutation Scheduler).  
> **Primary Source Files Audited & Updated:**
> - PPO Core & Utilities: [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py), [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py), [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py), [`losses.py`](file:///home/captainalan2/Research/ppo_scheduler/losses.py), [`networks.py`](file:///home/captainalan2/Research/ppo_scheduler/networks.py), [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py), [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py), [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py), [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py), [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py), [`migrate_checkpoint.py`](file:///home/captainalan2/Research/ppo_scheduler/migrate_checkpoint.py), [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py)
> - C Mutator & IPC Bridge: [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c), [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h), [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c), [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h), [`protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h), [`socket_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c), [`socket_server.py`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py), [`test_aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/tests/test_aggregator.c)
> - Campaign Orchestration: [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh)
>
> **Status Notice (Rev. 4 Alignment — All Recommended Code Solutions Implemented & Verified):** Building on the Rev. 3 reward/truncation fixes (`PPO-3`, `PPO-4`), all recommended engineering solutions from [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md) have now been implemented and verified across the C mutator, binary IPC bridge, Python PPO scheduler, and campaign scripts:
> - **Fully Resolved & Verified (`PPO-1` through `PPO-8`, `PPO-10` through `PPO-12`, and `DOC-1`):** Verified by standalone C aggregator tests (`test_agg`, **11/11 passing**), IPC bridge round-trip & fault-resilience checks (`run_ipc_check.sh`, **5000/5000 passing**), and Python PPO unit tests (**62/62 passing** across all 7 test modules).
> - **Monitoring & Verification Implemented (`PPO-9`):** Entropy bonus (`ENTROPY_COEF = 0.01`), uniform initial entropy ($\ln 14 \approx 2.6391$), actor entropy gradient flow, 1,280-step sampled/executed histograms, detached probability/entropy tracking, and disaggregated per-operator coverage (`delta_edges`) & crash (`found_crash`) telemetry are **implemented and verified**; campaign-level `ENTROPY_COEF` ablation (`{0.005, 0.01, 0.02, 0.05}`) is intentionally deferred until integrated live campaign benchmarking.

---

## 1. Executive Summary & Register of All PPO Issues

Module A implements an On-Policy Actor-Critic PPO agent (with Clipped Surrogate Loss and Generalized Advantage Estimation, GAE-$\lambda$) that selects the next mutation operator $a_t \in \{0, \dots, 13\}$ given a 192-dimensional state vector $s_t = [s_{\text{cov}}, s_{\text{hist}}]$ (`PPO_STATE_SCHEMA_VERSION = 2`).

With Rev. 4 complete, the live PPO pipeline operates as a strictly on-policy synchronous 1:1 MDP (`initial_kl == 0.0`, zero rollout drops), enriches all 64 history/telemetry floats in C (`DOC-1`), enforces target-KL early stopping (`PPO-7`), records Figure 5 epoch/rollout CSVs and per-operator outcome JSONL (`PPO-8`, `PPO-9`), and persists PyTorch 2.6+ `weights_only=True` v2 checkpoints (`PPO-10`, `PPO-11`, `PPO-12`).

```mermaid
flowchart TD
    subgraph AFL_MUTATOR["AFL++ C Mutator (Synchronous 1:1 MDP, 10s IPC Timeout)"]
        F["afl_custom_fuzz() per execution"]
        AGG["aggregator.c: cumulative global_bitmap reward (PPO-4), seed truncation (PPO-3), and 4x16 enriched history/telemetry (DOC-1)"]
        REQ["MSG_MUT_REQ (283 B): cov128, hist64, R_{t-1}, done, delta_edges, found_crash"]
        F --> AGG --> REQ
    end

    subgraph PPO_DAEMON["ppo_daemon.py Synchronous Loop (/tmp/afl_ai_bridge.sock)"]
        DEC["decode_192d_state() + frozen rollout RunningNormalizer"]
        BUF["RolloutBuffer (N = 128, states_normalized=True)"]
        UPD["Synchronous PPO Update before step 129 (PPO-5/6 Fixed, initial_kl=0.0) + KL Early Stopping TARGET_KL=0.02 (PPO-7 Fixed)"]
        ACT["Actor MLP (192->256->256->14): Categorical sample a_t (PPO-1)"]

        REQ --> DEC --> BUF
        BUF -- "When len == 128" --> UPD
        UPD --> ACT
        BUF -- "When len < 128" --> ACT
        ACT -- "MSG_MUT_RESP (3 B): action a_t" --> F
    end

    subgraph TELEMETRY_AND_CKPT["Verified Telemetry & Persistence"]
        LOG["PPOMetricsRecorder + plot_metrics.py: CSV epoch/rollout logs for Fig. 5 (PPO-8 Fixed)"]
        MON["ActionOutcomeMonitor: 1280-step histograms, probs, delta_edges & crash rates (PPO-9 Implemented)"]
        CKPT["Atomic v2 Checkpoints: weights_only=True, schema=2, env provenance, 5-min rotation (PPO-10/11/12 Fixed)"]

        UPD --> LOG
        ACT --> MON
        UPD --> CKPT
    end
```

### Comprehensive `PPO*` Register

| Issue ID | Severity | Status | Area | Summary | Implemented Resolution (Rev. 4) |
|---|---|---|---|---|---|
| **PPO-1** | Medium | ✔️ **Resolved** 🧪 | Policy Selection | Code samples from categorical policy; Alg. 1 L12–13 specifies $\operatorname{argmax}_i \text{UCB}_i$ | Retained pure categorical PPO sampling (`dist.sample()`) to preserve valid Eq. 2 importance ratios; rejected inline UCB inside `PPOAgent` |
| **PPO-2** | — | ✔️ **Resolved** | Action Alignment | Batched actions removed; single-step 1:1 MDP implemented (one action per request) | Exact credit assignment: the stored action is the executed action |
| **PPO-3** | Medium | ✔️ **Resolved** 🧪 | Episode Boundary | `done` flag fires on seed transitions via `queue_cur_changed` (REW-4 fix) | GAE-$\lambda$ resets advantage discounting across seed switches; verified by `test_agg` T8 |
| **PPO-4** | High | ✔️ **Resolved** 🧪 | Reward Baseline | PPO reward measures cumulative global coverage novelty via `global_bitmap` (REW-2 fix) | Eliminates path jitter reinforcement; verified by `test_agg` T7 |
| **PPO-5** | Low | ✔️ **Resolved** 🧪 | Asynchrony | Background worker previously mutated weights mid-rollout | Replaced `BackgroundTrainer` with synchronous rollout training + frozen rollout normalizer (`initial_kl == 0.0`) & rollback atomicity |
| **PPO-6** | Medium | ✔️ **Resolved** 🧪 | Buffer Throughput | `update_queue` (`maxsize=4`) previously dropped rollouts above ~865 execs/s | Eliminated bounded queue completely; AFL++ pauses ~150 ms per 128 execs (`PPO_IPC_TIMEOUT_MS=10000` + `EAGAIN` disconnect safety), 0% rollout loss |
| **PPO-7** | Medium | ✔️ **Resolved** 🧪 | Optimization | Missing early stopping criteria during the 10 PPO gradient epochs | Added nonnegative Bregman KL (`(expm1(log_ratio) - log_ratio).mean()`) with epoch-end early stopping at `TARGET_KL = 0.02` |
| **PPO-8** | Medium | ✔️ **Resolved** 🧪 | Metric Logging | `ppo_daemon.py` previously logged missing `"combined_loss"` as `0.0000` | Mapped `"total_loss"` + `validate_update_metrics()`, minibatch-weighted `epoch_history`, CSV persistence, and [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py) |
| **PPO-9** | Medium | ✔️ **Monitoring Implemented** 🧪 *(Ablation Deferred)* | Entropy Stability | Policy entropy previously lacked per-operator distribution & outcome observability | Retained configurable `ENTROPY_COEF = 0.01`, verified $\ln(14)$ & gradient flow, added 1,280-step histograms, detached probs, and `delta_edges`/`found_crash` JSONL telemetry; campaign coefficient tuning deferred |
| **PPO-10** | High | ✔️ **Resolved** 🧪 | Checkpoint I/O | `PPOAgent.load()` previously failed with `UnpicklingError` on PyTorch $\ge 2.6$ | Implemented v2 tensor/primitive checkpoints loaded exclusively with `weights_only=True`, atomic `os.replace()`, rollback-safe `load()`, and [`migrate_checkpoint.py`](file:///home/captainalan2/Research/ppo_scheduler/migrate_checkpoint.py) |
| **PPO-11** | Low | ✔️ **Resolved** 🧪 | Campaign Script | `run_campaign.sh` previously launched `ppo_daemon.py` without checkpoint flags | Added `--load-checkpoint` / `--save-checkpoint`, `PeriodicCheckpointManager` (5-min `ppo_latest.pt` + 3 rotating `ppo_update_XXXX.pt` + `ppo_final.pt`), and wired [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh) |
| **PPO-12** | Low | ✔️ **Resolved** 🧪 | Pre-training | Offline `train.py` defaulted to `ACTION_DIM = 8`, conflicting with live 14 | Unified `DEFAULT_ACTION_DIM = 14` across [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py), [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py), [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py), [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py), and tagged mock vs. live checkpoint provenance (`--allow-mock-checkpoint`) |
| **DOC-1** | Low | ✔️ **Resolved** 🧪 | State Layout | Live C mutator previously populated only `[128:142]`, leaving `[142:192]` zeroed | Implemented `PPO_STATE_SCHEMA_VERSION = 2` in [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c) populating all four 16-float blocks (usage EMA, coverage-success EMA, last-op one-hot, 15 live telemetry features) with post-execution attribution |

---

## 2. Deep Technical Breakdown of All Issues

---

### 2.1 PPO-8: Logged Loss is Permanently 0.0000 in Live Campaigns (RESOLVED)

#### Pre-Fix Code Location
- Logging site: [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py) (historical `BackgroundTrainer._worker_loop()`)
- Dictionary generation: [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L311-L539)

```python
# Historical pre-fix ppo_daemon.py: BackgroundTrainer._worker_loop()
metrics = self.agent.update(buf)
logger.info(
    "Background PPO update completed in %.1f ms | Loss: %.4f | Entropy: %.4f",
    elapsed, metrics.get("combined_loss", 0.0), metrics.get("entropy", 0.0)
)
```

```python
# Historical pre-fix agent.py: update()
stats: Dict[str, list] = {
    "policy_loss": [], "value_loss": [], "entropy": [], "total_loss": [],
}
...
return {k: float(np.mean(v)) for k, v in stats.items()}
```

#### Underlying Mechanism
`agent.update()` returned a dictionary containing keys `"policy_loss"`, `"value_loss"`, `"entropy"`, and `"total_loss"`.  
However, `ppo_daemon.py` attempted to extract `metrics.get("combined_loss", 0.0)`. Because `"combined_loss"` did not exist in the returned dictionary, `.get()` defaulted to `0.0`.

#### Measured Impact & Pathology
1. **Broken Telemetry:** Every single log line in `logs/ppo_daemon_base64.log` output:
   ```text
   [ppo_daemon 13:28:44] INFO: Background PPO update completed in 148.2 ms | Loss: 0.0000 | Entropy: 2.1450
   ```
2. **Figure 5 Blocked:** Figure 5 of the base paper shows the convergence curve of the PPO clipped surrogate loss across training epochs. Because the live logs recorded exclusively `0.0000`, Figure 5 could not be plotted or verified from campaign output.
3. **Rev. 4 Resolution:** Resolved via strict schema validation (`validate_update_metrics()`), minibatch-weighted `epoch_history` + monotonic `_global_epoch`, structured CSV telemetry (`PPOMetricsRecorder`), and [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py) (see §3.4).

---

### 2.2 PPO-10: `PPOAgent.load()` Fails with `UnpicklingError` on PyTorch $\ge 2.6$ (RESOLVED)

#### Pre-Fix Code Location
[`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L541-L652)

```python
# Historical pre-fix agent.py
def load(self, path: str) -> None:
    ckpt = torch.load(path, map_location=self._device)
    ...
```

#### Underlying Mechanism
Starting with PyTorch 2.6+, the security default for `torch.load` was changed from `weights_only=False` to `weights_only=True`.  
Previously, `agent.save()` packed:
- `"normalizer": self._preprocessor.state_dict()` (storing NumPy arrays and normalizer metadata).
- `"config": self._config.__dict__.copy()` (storing Python object attributes).

When `torch.load(path)` was invoked under PyTorch 2.6+, PyTorch's security scanner encountered non-tensor objects and threw:
```text
torch.serialization.UnpicklingError: Weights only load failed. Re-running torch.load with weights_only=False will likely succeed...
```

#### Measured Impact & Pathology
1. **Checkpointing Broken:** Warm-starting `ppo_daemon.py` crashed immediately on startup.
2. **Security Tradeoff Avoided in Rev. 4:** Rather than weakening deserialization security with `weights_only=False` on runtime paths, Rev. 4 redesigned checkpoint serialization (`CHECKPOINT_VERSION = 2`) to store exclusively `torch.Tensor` objects and Python primitives so `torch.load(..., weights_only=True)` succeeds natively, paired with atomic `os.replace()`, rollback-safe `load()`, and an explicit offline [`migrate_checkpoint.py`](file:///home/captainalan2/Research/ppo_scheduler/migrate_checkpoint.py) utility (see §3.6).

---

### 2.3 PPO-6: Rollout Dropping Under High Execution Throughput (RESOLVED)

#### Pre-Fix Code Location
[`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L379-L539) (historical `BackgroundTrainer` removed in Rev. 4)

```python
# Historical pre-fix ppo_daemon.py
class BackgroundTrainer:
    def __init__(self, agent: PPOAgent) -> None:
        self.update_queue: queue.Queue[RolloutBuffer] = queue.Queue(maxsize=4)
        ...

    def submit(self, buffer: RolloutBuffer) -> bool:
        try:
            self.update_queue.put_nowait(buffer)
            return True
        except queue.Full:
            logger.warning("Trainer queue full; skipping rollout update.")
            return False
```

#### Underlying Mechanism
Previously, the background trainer ran asynchronously in a worker thread with a bounded 4-slot queue:
- Each PPO update performs:
  $$\text{Steps} = \text{PPO\_EPOCHS} \times \left\lceil \frac{N}{\text{MINIBATCH\_SIZE}} \right\rceil = 10 \times \left\lceil \frac{128}{32} \right\rceil = 40 \text{ gradient steps}$$
- Profiling in [`architecturalIssues.md`](file:///home/captainalan2/Research/architecturalIssues.md) showed 40 gradient steps take **~148 ms** on CUDA (and >500 ms on CPU).
- Above $R_{\text{crit}} = 128 / 0.148 \text{ s} \approx 865 \text{ execs/s}$, rollouts arrived faster than the worker drained them, filling `update_queue` and silently dropping entire 128-step rollouts.

#### Measured Impact & Pathology
Under high fuzzing speeds, up to 50% of rollouts were discarded.  
**Rev. 4 Resolution:** Replaced `BackgroundTrainer` and `update_queue` completely with synchronous rollout updates inside `handle_client()`, paired with a 10-second C socket timeout (`PPO_IPC_TIMEOUT_MS = 10000` in [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L47-L56)) and `EAGAIN` disconnect safety in [`socket_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L151-L178), guaranteeing **zero dropped rollouts** at any fuzzing speed (see §3.2).

---

### 2.4 PPO-7: Missing Early Stopping in Policy Optimization (RESOLVED)

#### Pre-Fix Code Location
[`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L283-L485)

```python
# Historical pre-fix agent.py
for _ in range(cfg.PPO_EPOCHS):
    indices = np.random.permutation(n)
    for start in range(0, n, cfg.MINIBATCH_SIZE):
        ...
        self._actor_opt.step()
        self._critic_opt.step()
```

#### Discrepancy with Base Paper
Section IV-G of the paper explicitly states:
> *"During PPO optimization, early stopping criteria are employed to prevent policy collapse and avoid overfitting to specific mutation operators."*

#### Measured Impact & Pathology
Previously, `agent.py` executed all 10 epochs (40 gradient passes per rollout) unconditionally, pushing policy logits to extremes after high-reward mutations.  
**Rev. 4 Resolution:** Implemented nonnegative Bregman approximate KL tracking (`calculate_approx_kl()` using `(torch.expm1(log_ratio) - log_ratio).mean()`) with configurable epoch-end early stopping at `TARGET_KL = 0.02` (`ENABLE_KL_EARLY_STOPPING = True`) in [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L75-L83) and [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L283-L485) (see §3.3).

---

### 2.5 PPO-9: Policy Entropy Collapse & Action Observability (MONITORING & VERIFICATION IMPLEMENTED; ABLATION DEFERRED)

#### Code Location
[`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L204-L281), [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L72-L75), and [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L208-L300)

#### Measured Phenomenon
In earlier live runs on `base64` ([`architecturalIssues.md`](file:///home/captainalan2/Research/architecturalIssues.md#L307)):
- At step 0: Entropy = $2.62$ (Uniform distribution over 14 operators has maximum entropy $H = \ln(14) \approx 2.6391$).
- After 54 updates (~7,000 executions, prior to the `REW-2`, `PPO-5/6`, and `PPO-7` fixes): Entropy fell to **~0.75**.

#### Root Cause Analysis & Rev. 4 Status
1. **Confounding Bugs Removed:** Path-jitter reward noise (`REW-2` / `PPO-4`), off-policy background weight staleness (`PPO-5`), and unbounded 10-epoch updates (`PPO-7`) were primary drivers of premature collapse and are now fixed.
2. **Entropy Bonus Verified (`ENTROPY_COEF = 0.01` Retained):** Per [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md#L380-L441), `ENTROPY_COEF = 0.01` is intentionally retained as a configurable baseline rather than blindly raised before clean re-measurement; unit tests verify uniform initial entropy $\ln(14) \approx 2.6391$ and non-zero actor entropy gradients.
3. **Full Operator & Outcome Telemetry Implemented:** Rev. 4 extended `MSG_MUT_REQ` (`278` $\to$ `283` bytes) with `delta_edges` and `found_crash` and added `ActionOutcomeMonitor` (`ppo_action_monitoring.jsonl`) logging 1,280-decision sampled/executed histograms, detached mean probabilities, collection entropy, and per-operator coverage/crash rates (reporting `None` for unexecuted operators). Long-horizon `ENTROPY_COEF` ablation (`{0.005, 0.01, 0.02, 0.05}`) is deferred to integrated campaign benchmarking (see §3.5).

---

### 2.6 PPO-1: Policy Sampling vs. Paper Alg. 1 $\operatorname{argmax} \text{UCB}$ (RESOLVED)

#### Code Location
[`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L204-L254)

```python
dist = self.actor.get_distribution(tensor)
if deterministic:
    action_t = torch.argmax(dist.probs, dim=-1)
else:
    action_t = dist.sample()
```

#### Discrepancy with Base Paper & Rev. 4 Decision
- **Algorithm 1 (Lines 12–13):** Mentions $\arg\max_i \text{UCB}_i$, whereas **§III-B.1 & Eq. 2** specify a stochastic PPO policy $\pi_\theta(a_t \mid s_t)$ trained via importance-sampling ratios $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ with entropy regularization.
- **Rev. 4 Resolution:** Retained pure categorical sampling (`dist.sample()`) inside `PPOAgent` and explicitly rejected mixing deterministic $\arg\max \text{UCB}$ into `select_action()`, because deterministic UCB actions are not drawn from $\pi_{\theta_{\text{old}}}$ and would invalidate Eq. 2 importance ratios (see §3.1).

---

### 2.7 PPO-5: Weight Staleness in Asynchronous Background Updates (RESOLVED)

#### Pre-Fix Code Location
[`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L379-L539) (historical `BackgroundTrainer` removed in Rev. 4)

#### Underlying Mechanism
Previously, `BackgroundTrainer` mutated `agent.actor`, `agent.critic`, and normalizer statistics in-place in a background thread while the main IPC thread concurrently collected the next rollout, causing `old_log_probs` to represent a stale/mixed policy ($\text{initial\_kl} > 0$).

#### Rev. 4 Resolution
Eliminated `BackgroundTrainer` completely. Rollout collection now uses a frozen normalizer snapshot (`StatePreprocessor._normalizer` vs. `_staging_normalizer` in [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L307-L444)) and pauses synchronously after finalizing transition #128 to run `agent.update()` *before* selecting action #129, guaranteeing strict on-policy invariants (`initial_kl == 0.0`) and full actor/critic/optimizer rollback on update failure (see §3.2).

---

### 2.8 PPO-11: Absence of Checkpoint Persistence in Campaign Orchestration (RESOLVED)

#### Pre-Fix Code Location
[`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L137-L154)

```bash
# Historical pre-fix run_campaign.sh
python3 "${RESEARCH_DIR}/ppo_scheduler/ppo_daemon.py" \
    --sock "$AI_SOCK" \
    > "${PROJECT_DIR}/logs/ppo_daemon_${TARGET}.log" 2>&1 &
```

#### Underlying Mechanism & Rev. 4 Resolution
Previously, `run_campaign.sh` omitted checkpoint arguments and `ppo_daemon.py` saved only at shutdown, risking total loss of learned weights on unexpected termination.  
**Rev. 4 Resolution:** Split CLI flags into `--load-checkpoint` and `--save-checkpoint` (keeping `--checkpoint` as a deprecated compatibility alias), added `PeriodicCheckpointManager` (5-minute atomic `ppo_latest.pt`, latest 3 rotating `ppo_update_XXXX.pt`, and clean-shutdown `ppo_final.pt`), deferred `SIGTERM`/`SIGINT` via `stop_event`, and wired timestamped `${OUT_DIR}/checkpoints` and `${OUT_DIR}/metrics` into [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L33-L154) (see §3.7).

---

### 2.9 PPO-12 & DOC-1: Pre-training Incompatibilities and State Mismatch (RESOLVED)

#### Pre-Fix Code Location
- Offline training entry point: [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L168-L195)
- Mock environment state layout: [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L18-L45)
- Live C mutator state layout: [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L176-L300)

#### Underlying Mechanism & Rev. 4 Resolution
1. **Dimension & Provenance Mismatch (`PPO-12` — Resolved):** Unified `DEFAULT_ACTION_DIM = 14` across [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L13-L29), [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L39-L55), [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L168-L185), and [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py#L136-L155); isolated default mock outputs to `mock_checkpoints/`; and tagged checkpoints with `environment` (`"live_afl"` vs. `"mock"`), blocking accidental mock-checkpoint loading in `ppo_daemon.py` unless `--allow-mock-checkpoint` is explicitly supplied (see §3.8).
2. **State Distribution Mismatch (`DOC-1` — Resolved):** Upgraded the live C state builder (`PPO_STATE_SCHEMA_VERSION = 2`) in [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L27-L115), [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L80-L300), and [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L44-L85) to populate all four 16-float blocks in `history[64]` (`[0..15]` bounded usage EMA, `[16..31]` coverage-success EMA, `[32..47]` last confirmed operator one-hot, `[48..63]` 15 real AFL++ campaign/seed-local telemetry features + reserved `0.0f` slot) with post-execution operator attribution (see §3.9).

---

### 2.10 PPO-3 & PPO-4: Verification of Rev. 3 Fixes (RESOLVED)

#### PPO-3: Episode Termination (`done = True`) at Seed Switches (RESOLVED)
- **Previous Defect:** In Rev. 2, `aggregator.c` overwrote `prev_entry` before evaluating `current_entry != prev_entry`, causing `queue_cur_changed` to be permanently 0. PPO never received a `done` signal, preventing GAE from resetting across unrelated seeds.
- **Fix:** [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L80-L174) evaluates `entry_changed` *before* state commitment and saves it in `agg->last_entry_changed`. `agg_build_mut_request()` sets `out_msg->queue_cur_changed = 1u`.
- **Verification:** Unit test T8 (`test_rew4_state_decoupling` in [`test_aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/tests/test_aggregator.c)) asserts `m3.queue_cur_changed == 1` upon seed transition.

#### PPO-4: Cumulative Global Coverage Novelty (RESOLVED)
- **Previous Defect:** In Rev. 2, `agg_compute_reward()` diffed against the previous execution's bitmap (`cur & ~prev`), rewarding path jitter between known branches.
- **Fix:** [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L80-L125) diffs against `global_bitmap` (a persistent 64KB cumulative bitwise-OR map).
- **Verification:** Unit test T7 (`test_rew2_alternating_paths` in [`test_aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/tests/test_aggregator.c)) asserts that alternating paths yield $\Delta_{\text{cov}} = 0$ on repeat executions.

---

## 3. Implemented Solutions & Code Verification (Rev. 4)

All recommended solutions from [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md) have been implemented and verified in the codebase.

---

### 3.1 Implemented Solution for PPO-1: Pure Categorical Policy Sampling Preserved

- **Files:** [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L204-L254)
- **Implementation:** Retained categorical sampling (`action_t = dist.sample()`) for live and offline training, with `torch.argmax(dist.probs, dim=-1)` reserved strictly for `deterministic=True` evaluation. Inline deterministic UCB selection inside `PPOAgent` was intentionally rejected so that every sampled action $a_t$ matches the behavior distribution $\pi_{\theta_{\text{old}}}(a_t \mid s_t)$ assumed by the PPO clipped surrogate ratio $r_t(\theta)$ (Eq. 2).

---

### 3.2 Implemented Solution for PPO-5 & PPO-6: Synchronous Rollout Training & Transport Safety

- **Files:** [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L379-L539), [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L307-L444), [`buffer.py`](file:///home/captainalan2/Research/ppo_scheduler/buffer.py#L24-L165), [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L311-L539), [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L47-L56), [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L85-L152), [`socket_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L151-L178)
- **Implementation:**
  1. **Removed `BackgroundTrainer` & Queue Dropping (`PPO-6`):** `handle_client()` in [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L438-L515) finalizes transition #128, computes bootstrap `last_value` under the pre-update Critic + frozen rollout normalizer, and executes `agent.update(buf)` **synchronously before selecting action #129**. Zero rollouts are ever dropped regardless of target execution speed.
  2. **Frozen Rollout Normalizer & Strict On-Policy Invariant (`PPO-5`):** [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L307-L444) separates the frozen rollout `_normalizer` from `_staging_normalizer`, committing updated running statistics only after `agent.update()` succeeds. [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L384-L398) asserts `initial_kl <= 1e-5` before step 0 of every update and rolls back actor, critic, optimizer, and staging normalizer states on any update exception.
  3. **10s C IPC Timeout & Stream Desynchronization Guard:** [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L47-L56) sets `PPO_IPC_TIMEOUT_MS = 10000` (overridable via `AFL_PPO_TIMEOUT_MS`), and `ipc_client_recv_mut_resp()` in [`socket_client.c`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L151-L178) retries `EINTR` and closes the socket via `handle_transport_error()` on `EAGAIN`/`EWOULDBLOCK` or malformed frames so delayed responses can never shift subsequent request–response pairs by one step.

---

### 3.3 Implemented Solution for PPO-7: Nonnegative Bregman KL Early Stopping

- **Files:** [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L75-L83), [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L283-L485)
- **Implementation:**
  - Added `ENABLE_KL_EARLY_STOPPING: bool = True` and `TARGET_KL: float = 0.02` in [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L75-L83) with positivity validation.
  - Added `PPOAgent.calculate_approx_kl()` in [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L283-L309) using the nonnegative Schulman Bregman estimator:
    ```python
    log_ratio = new_log_probs - old_log_probs
    approx_kl = (torch.expm1(log_ratio) - log_ratio).mean()
    ```
  - Evaluated minibatch-size-weighted `mean_epoch_kl` at the **end of each full epoch** and stopped early when `cfg.ENABLE_KL_EARLY_STOPPING and mean_epoch_kl > cfg.TARGET_KL`, returning `epochs_completed`, `early_stopped`, `initial_kl`, `final_approx_kl`, and `max_approx_kl`.

---

### 3.4 Implemented Solution for PPO-8: Validated Loss Telemetry, CSV Persistence & Figure 5 Plotting

- **Files:** [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L399-L539), [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L70-L206), [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py)
- **Implementation:**
  - Fixed the `"combined_loss"` $\to$ `"total_loss"` key mismatch and added `validate_update_metrics()` in [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L70-L82) to enforce presence and finiteness of all scalar metrics and per-epoch records.
  - Added minibatch-weighted `epoch_history` and monotonic `_global_epoch` tracking in [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L399-L539).
  - Implemented `PPOMetricsRecorder` in [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L106-L206) writing line-buffered `ppo_epoch_metrics.csv` and `ppo_rollout_metrics.csv` under `--metrics-dir`.
  - Created [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py) to generate multi-panel Figure 5 convergence plots (`policy_loss`, `value_loss`, `entropy`, `approx_kl` vs. `global_epoch`, with early-stopped epochs highlighted and a zero-dependency SVG fallback).

---

### 3.5 Implemented Solution for PPO-9: Entropy Verification & Disaggregated Per-Operator Outcome Telemetry

- **Files:** [`protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L138-L155), [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L276-L300), [`socket_server.py`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py#L43-L108), [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L204-L281), [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L208-L300)
- **Implementation:**
  1. **Configurable `ENTROPY_COEF = 0.01` Retained & Verified:** Unit tests in [`test_ppo_update.py`](file:///home/captainalan2/Research/ppo_scheduler/tests/test_ppo_update.py) verify uniform initial entropy $\ln(14) \approx 2.6391$ and non-zero actor parameter gradients from the entropy bonus.
  2. **Low-Overhead Collection Monitoring:** `PPOAgent.select_action()` accumulates detached device-resident `_mon_prob_sum` and `_mon_ent_sum` tensors without per-step GPU$\to$CPU sync, materialized once per window via `pop_collection_monitoring()`.
  3. **Disaggregated IPC Outcome Fields:** Extended `struct mut_request_msg` (`278` $\to$ `283` bytes) with `uint32_t delta_edges;` and `uint8_t found_crash;` so Python receives exact per-step coverage and crash outcomes alongside scalar `reward`.
  4. **1,280-Step Windowed JSONL Telemetry:** `ActionOutcomeMonitor` in [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L208-L300) emits `ppo_action_monitoring.jsonl` every 1,280 decisions (10 rollouts) and flushes partial windows on disconnect/shutdown, recording `sampled_action_counts`, `executed_action_counts`, `mean_action_probs`, `mean_collection_entropy`, and per-operator reward/coverage/crash attribution (`None` for unexecuted operators). Campaign-level `ENTROPY_COEF` ablation (`{0.005, 0.01, 0.02, 0.05}`) is intentionally deferred to live benchmark runs.

---

### 3.6 Implemented Solution for PPO-10: PyTorch 2.6+ Safe `weights_only=True` Checkpointing

- **Files:** [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L41-L126), [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L541-L652), [`migrate_checkpoint.py`](file:///home/captainalan2/Research/ppo_scheduler/migrate_checkpoint.py)
- **Implementation:**
  - Upgraded `PPOAgent.save()` to `CHECKPOINT_VERSION = 2`, serializing normalizer statistics strictly as `float64` `torch.Tensor` objects (`_encode_normalizer_tensors()`) and config fields strictly as Python `int`/`float`/`bool`/`str` primitives (`_encode_config_primitives()`), written atomically via temporary file + `fsync()` + `os.replace()`.
  - Updated `PPOAgent.load()` to call `torch.load(path, map_location=self._device, weights_only=True)` **exclusively** (never falling back to `weights_only=False` at runtime), validating schema version (`state_schema_version == 2`), dimensions, environment provenance, and normalizer tensor finiteness/positivity before atomically swapping state (with full snapshot rollback on failure).
  - Created [`migrate_checkpoint.py`](file:///home/captainalan2/Research/ppo_scheduler/migrate_checkpoint.py) (`--i-trust-this-checkpoint`) for explicit one-off offline migration of legacy v1 checkpoints.

---

### 3.7 Implemented Solution for PPO-11: Periodic Atomic Checkpointing & Campaign Orchestration

- **Files:** [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L91-L102), [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L302-L377), [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L612-L735), [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L33-L154)
- **Implementation:**
  - Split daemon checkpoint arguments into `--load-checkpoint` and `--save-checkpoint` (keeping `--checkpoint` as a deprecated alias).
  - Implemented `PeriodicCheckpointManager` (`CHECKPOINT_INTERVAL_SECONDS = 300.0`, `CHECKPOINT_RETENTION_COUNT = 3`) writing atomic `ppo_latest.pt`, retaining the latest 3 `ppo_update_XXXX.pt` snapshots, and writing `ppo_final.pt` on clean exit.
  - Deferred `SIGINT`/`SIGTERM` handling via `stop_event` so active rollout updates and atomic saves finish cleanly without partial writes.
  - Updated [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L33-L154) to default to timestamped campaign output directories (`outputs/${TARGET}_${RUN_TS}`), create `${OUT_DIR}/checkpoints` and `${OUT_DIR}/metrics`, and pass `--save-checkpoint "${CKPT_DIR}/ppo_final.pt"` and `--metrics-dir "${METRICS_DIR}"` (plus optional `PPO_LOAD_CHECKPOINT`).

---

### 3.8 Implemented Solution for PPO-12: Unified 14-Operator Action Space & Mock/Live Provenance Guard

- **Files:** [`config.py`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L13-L29), [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L39-L55), [`train.py`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L112-L190), [`evaluate.py`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py#L136-L155), [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L612-L695)
- **Implementation:**
  - Set `DEFAULT_ACTION_DIM = 14` across `PPOConfig`, `MockMutationEnvironment`, `train.py`, and `evaluate.py`.
  - Changed default offline mock checkpoint directory to `"mock_checkpoints"` and tagged mock saves with `agent.save(..., environment="mock")` vs. live saves with `environment="live_afl"`.
  - `ppo_daemon.py` rejects `environment="mock"` checkpoints by default unless `--allow-mock-checkpoint` is explicitly passed.

---

### 3.9 Implemented Solution for DOC-1: Enriched 192-D Live C State (`PPO_STATE_SCHEMA_VERSION = 2`)

- **Files:** [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L27-L115), [`aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L80-L300), [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L50-L72), [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L44-L85), [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L27-L48), [`test_aggregator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/tests/test_aggregator.c#L315-L410)
- **Implementation:**
  - Populated all four 16-float blocks in `agg->history[64]` (`[128:192]` of the 192-D state vector):
    1. `history[0..15]`: Bounded operator usage EMA ($\beta = 0.99$, `+(1 - \beta)` on executed operator; slots `14..15 = 0.0f`).
    2. `history[16..31]`: Per-operator coverage-success EMA ($\beta_s = 0.99$, updated for `executed_op` based on `last_delta_cov > 0`; slots `30..31 = 0.0f`).
    3. `history[32..47]`: Last confirmed executed operator one-hot encoding (slots `46..47 = 0.0f`).
    4. `history[48..63]`: 15 bounded live AFL++ campaign & seed-local telemetry scalars (`norm_execs`, `cov_density`, `stag_norm`, `crash_rate`, `hang_rate`, `queue_norm`, `cycles_norm`, `seed_execs`, `seed_stag`, `seed_len`, `exec_speed`, `recent_cov`, `recent_cr`, `op_entropy`, `active_ops`) + reserved slot `63 = 0.0f`.
  - Moved `agg_update_history(&state->agg, state->last_action)` from pre-execution in `afl_custom_fuzz()` to post-execution inside `select_next_action()` right after `agg_compute_reward()` (guarded by `state->has_pending_action`), and reset seed-local counters on `entry_changed`.

---

## 4. Impact on Achieving the Main Research Goal (Replicating IEEE DSC 2025)

The primary goal of this research project is reproducing the published empirical findings of Khan et al. (IEEE DSC 2025). The following table summarizes the progression from pre-fix status to the verified Rev. 4 implementation:

| Paper Goal / Publication Metric | Pre-Fix Status Quo | Status After Reward Fixes (Rev. 3) | Verified State After Rev. 4 `PPO*` Fixes |
|---|---|---|---|
| **Figure 5: PPO Clipped Loss vs. Epochs** | **Broken.** Logged loss was always `0.0000` (`PPO-8`). | **Unlogged.** Active in memory, still logged as `0.0000`. | **Verified & Automated.** Validated epoch/rollout CSVs + [`plot_metrics.py`](file:///home/captainalan2/Research/ppo_scheduler/plot_metrics.py) reproduce Figure 5 directly. |
| **PPO Policy Convergence in 60 Epochs** | **Corrupted.** Neighbor diffs (`PPO-4`); no seed `done` (`PPO-3`). | **Sound Reward/GAE.** Missing early stopping (`PPO-7`) & async drift (`PPO-5`). | **Strictly On-Policy & Bounded.** Synchronous updates (`initial_kl == 0.0`) + Bregman KL early stopping (`TARGET_KL = 0.02`). |
| **High-Throughput Campaign Training** | **Data Loss.** Dropped rollouts $>865$ execs/s (`PPO-6`). | **Data Loss.** Queue drops remained under burst speeds. | **Zero Rollout Loss.** Synchronous IPC pause (~150 ms / 128 execs) + 10s socket timeout trains 100% of transitions. |
| **Model Persistence & Pre-training Transfer** | **Broken.** `UnpicklingError` (`PPO-10`), `ACTION_DIM=8` (`PPO-12`), no CLI flags (`PPO-11`). | **Broken.** PyTorch 2.6+ load still failed. | **Hardened & Seamless.** v2 `weights_only=True` atomic checkpoints, 5-min rotation, 14-action parity, and provenance guards. |
| **192-D State Fidelity & Operator Telemetry** | **Sparse.** Live C state left 50/64 history floats zeroed (`DOC-1`); no action outcome logs (`PPO-9`). | **Sparse.** Covariate mismatch and blind operator stats remained. | **Full 192-D Live Telemetry.** Enriched 4×16 C history/telemetry (`DOC-1`) + 1,280-step per-operator coverage/crash JSONL (`PPO-9`). |

---

## 5. Executed Verification Matrix & Regression Commands

All C, IPC, shell, and Python verification suites were executed and passed:

| Verification Target | Command | Result |
|---|---|---|
| **C Aggregator & Enriched State (`PPO-3`, `PPO-4`, `PPO-9`, `DOC-1`)** | `make -C adaptive-fuzzer/c_mutator clean all && ./adaptive-fuzzer/c_mutator/test_agg` | **11/11 PASSED** (0 compiler warnings; includes T9 `DOC-1` blocks, T10 telemetry/seed reset, T11 `MSG_MUT_REQ` outcome fields) |
| **283-Byte Binary IPC & Fault Resilience (`PPO-5/6`, `PPO-9`)** | `cd adaptive-fuzzer/ipc_bridge/tests && ./run_ipc_check.sh` | **5000/5000 PASSED** (6.34 µs mean RTT + timeout/disconnect fault resilience passed) |
| **Campaign Script Syntax & Wiring (`PPO-8`, `PPO-11`)** | `bash -n adaptive-fuzzer/scripts/run_campaign.sh` | **PASSED** |
| **Python PPO Scheduler Suite (`PPO-1`..`PPO-12`, `DOC-1`)** | `pytest ppo_scheduler/tests` | **62/62 PASSED** across all 7 test modules (`test_ppo_daemon.py`, `test_ppo_update.py`, `test_environment.py`, `test_networks.py`, `test_state.py`, `test_buffer.py`, `test_losses.py`) |
| **14-Operator Offline Mock Train/Eval Round-Trip (`PPO-10`, `PPO-12`)** | `python3 -m ppo_scheduler.train --rollouts 50 && python3 -m ppo_scheduler.evaluate --checkpoint mock_checkpoints/step_0050.pt` | **PASSED** (`weights_only=True` v2 load + `environment="mock"` provenance verified) |
| **Deferred Experimental Item (`PPO-9` Ablation)** | Run integrated live campaigns comparing `ENTROPY_COEF` $\in \{0.005, 0.01, 0.02, 0.05\}$ using `ppo_action_monitoring.jsonl` | **Deferred to live campaign benchmarking** per [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md#L434-L441) |

## 4 December 2026 — What the one-hour base64 run shows about PPO

**PPO kept training throughout the hour. What became scarce was feedback that distinguished the operators.** Of 1,682,240 confirmed executions in the operator monitor, 59 had a positive coverage delta according to the mutator, and zero had a recorded fault. The actor briefly favored splice, then returned close to a uniform distribution for much of the run. A late reward outlier interrupted that plateau. The measurements below come from the saved run with 18 actions, 198 state features, schema version 3 and generalized-fault rewards. Older 14-action, 192-feature descriptions in this document refer to another revision. [Run manifest](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/manifest.json) · [Action monitor](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/metrics/ppo_action_monitoring.jsonl)

### Why did the plot look flat from the beginning?

The first saved plot row is at 61 seconds and 30,764 executions. By then AFL++ had already recorded 143 of 1,087 edges. Its plotting function suppresses ordinary writes during the first minute. Eight saved queue filenames carry the new-edge marker `+cov`, from 23 ms at execution 83 through 2,489 ms at execution 1,635. This explains how a real early increase disappears from the chart. The supplied dry-run figure of 115/1,087 would equal 10.58%, but the plotted series has no time-zero observation to independently establish that starting value. The eight entries count inputs that added edges, so one entry can account for several edges. [Plot data](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/default/plot_data) · [Queue](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/default/queue) · [AFL++ plot writer](AFLplusplus/src/afl-fuzz-stats.c)

The run ended with 143 edges, zero saved crashes and zero saved hangs. The bug harvester found zero validated IDs among the 59 retained files it replayed. These facts establish an observed plateau and a sparse fault signal. They do not establish a hard reachability ceiling, how the other 944 edges divide among CLI and library paths, or independent uniform 32-bit trials from which to calculate a bug probability. Those stronger claims would require different evidence. [Final AFL++ statistics](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/default/fuzzer_stats) · [Harvester results](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/lava_harvest_summary.json)

### Did PPO learn a splice preference and then lose it?

The JSONL records both how often an operator was selected and its **mean assigned probability** across states in a window. The table uses the latter. Collection entropy summarizes how spread out the actor's decisions were during collection. With 18 equally probable actions, each gets 5.56% and entropy reaches ln(18), approximately 2.8904.

| Window ending | Mean splice probability | Collection entropy | Confirmed splice executions with positive mutator delta |
|---|---:|---:|---:|
| 1 at 3.579 s | 10.24% | 2.8140 | 13 |
| 2 at 5.697 s | 32.03% | 2.3978 | 3 |
| 3 at 7.932 s | 8.11% | 2.7957 | 1 |
| 5 at 13.551 s | 5.32% | 2.8860 | 0 |
| 6 at 16.439 s | 5.56% | 2.8878 | 0 |

A preference appeared and faded quickly. The first-window 13 counts executions with a positive mutator delta, not 13 distinct paths. The quoted 5.6% starting point is the uniform reference, whereas the first measured window averaged 10.24%. Window means also mix different observed states. Their movement supports a change in behavior, but attributing the entire change to weight updates requires scoring the same states across policy snapshots. Later windows include departures from uniformity. [Action monitor](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/metrics/ppo_action_monitoring.jsonl) · [Monitoring implementation](ppo_scheduler/ppo_daemon.py)

### Why does the actor still change when rewards dry up?

1. **The buffer computes advantages.** Each transition starts with an error based on reward, the next state's discounted value and the current value estimate. Even with reward zero, those value terms can differ. The buffer first computes returns for the critic. Only when *every* reward in the rollout equals zero **and** the standard deviation of the raw advantages is below 0.05 does it replace the actor's advantages with zeros. [Rollout calculation](ppo_scheduler/buffer.py)
2. **The trainer still optimizes three terms.** The default total loss is clipped policy loss plus 0.5 times value loss minus 0.01 times entropy. With zero actor advantages, the clipped term has zero gradient. The entropy term can still move the actor toward a broader distribution, and the critic still fits its returns. For example, rollout 12,589 reports policy loss 0, value loss 0.00001428, entropy 2.89037180 and total loss −0.02889658, consistent with that arithmetic. At an already uniform policy, entropy has essentially no further preference to flatten. [Losses](ppo_scheduler/losses.py) · [Optimizer](ppo_scheduler/agent.py) · [Rollout CSV](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/metrics/ppo_rollout_metrics.csv)
3. **The observed pattern fits this mechanism.** When one operator recently received an unusually good outcome, its probability could rise. During prolonged sparse feedback, repeated entropy updates favor spreading probability back across actions. Other contributors include the states being sampled, evolving normalization statistics and the optimizer's accumulated momentum. The artifacts do not isolate the effect of each contributor. [Agent](ppo_scheduler/agent.py) · [State preprocessing](ppo_scheduler/state_preprocessor.py)

### How much of the hour was spent updating, and was it all wasted?

| Quantity recomputed from the rollout CSV | One-hour result |
|---|---:|
| Completed PPO rollout updates | 13,142 |
| Updates with policy loss equal to zero at CSV precision | 13,104 (99.71%) |
| Updates with nonzero recorded policy loss | 38 |
| Zero-loss rows completing all ten epochs | 13,058 of 13,104 |
| Time inside all PPO updates | 1,475.95 s (41.00% of 3,600 s) |
| Time inside updates whose recorded policy loss was zero | 1,474.27 s (40.95% of 3,600 s) |

The daemon times the synchronous call to `agent.update()` before replying at a rollout boundary, so this is real elapsed time on the fuzzing path. It includes value fitting, entropy optimization and associated update work. A zero mean loss rounded to eight decimals cannot identify every reward or gradient in that rollout. The 38 nonzero rows include updates 12,590–12,594. They are **not** 38 consecutive early learning updates. PPO records parameter-update activity, but these aggregate measures cannot count how many updates improved future outcomes. [Rollout CSV](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/metrics/ppo_rollout_metrics.csv) · [Timed call](ppo_scheduler/ppo_daemon.py)

**Decision on skipping plateau updates.** Treat the 41% as observed cost, not promised savings. To evaluate a skip rule, record the zero-reward guard, advantage spread and critic error per rollout. Distinguish a rollout where the actor has no advantage signal from one where the critic still has a substantial error to correct. Compare those cases with the existing schedule under a matched time budget. A skipped optimizer call also needs explicit accounting for rollout completion, normalization snapshots and policy versions. The current code advances those at the update boundary. [Agent update and versioning](ppo_scheduler/agent.py)

### What actually happened at rollout 12,590?

At 3,448.825 s, window 1,259 recorded 78 confirmed splice executions, **one** positive-delta event, and mean splice reward 12.85897436. Multiplying by 78 reconstructs a window total of **1,003**. With no fault and the default coverage formula, this is consistent with one reported delta of 1,002 new bitmap bits plus the one-point novelty bonus. AFL++ recorded no corresponding new-edge queue entry then. The monitor closed that window after 12,589 completed updates. The next update's value loss jumped from **0.00001428 to 42,040.60087**, then fell to **10.11357** on update 12,591. Update 12,590 stopped after three epochs on its KL limit. A large reward changes the return targets for preceding decisions through GAE, and squared value error amplifies that change. The value loss is a mean across training examples and optimizer passes, so it should not equal the reward itself. [Window totals](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/metrics/ppo_action_monitoring.jsonl) · [Update metrics](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/metrics/ppo_rollout_metrics.csv) · [Reward formula](adaptive-fuzzer/c_mutator/aggregator.c)

**The metric mismatch is confirmed. The timeout attribution is plausible but unproven.** The aggregator counts set bits in the current shared bitmap that have never appeared in its private cumulative bitmap. For example, a previously seen byte changing from binary 00000001 to 00000010 contributes one new bit at the same location. AFL++ edge discovery and the aggregator's bit count therefore answer different questions. In this run, the PPO monitor counted 59 positive-delta executions, AFL++ counted 58 productive mutations, and eight retained inputs carried `+cov`. These counters have different definitions and should keep different labels. [Aggregator](adaptive-fuzzer/c_mutator/aggregator.c) · [Operator counter](ppo_scheduler/ppo_daemon.py) · [AFL++ statistics](adaptive-fuzzer/fuzzing_out/campaign_base64_adaptive_1h_20261204/default/fuzzer_stats)

The bundled AFL++ timeout path can simplify the shared trace in place, writing 0x01 into unvisited bytes. Some branches return with that representation present. Other branches rerun the target with a longer timeout and replace the trace. C later reads the shared trace for PPO feedback. If it sees the simplified representation, many bits can enter the private cumulative bitmap at once and stay marked for the lifetime of that aggregator. The saved rollout and window rows contain neither a fault status for that particular execution nor a before/after bitmap. Even a campaign-wide timeout count cannot tie a timeout to this update. Zero *saved hangs* also cannot rule out transient timeouts. The exact event and extent of bitmap contamination remain unresolved. [AFL++ timeout branches](AFLplusplus/src/afl-fuzz-bitmap.c) · [Trace simplification](AFLplusplus/include/coverage-64.h) · [Snapshot consumer](adaptive-fuzzer/c_mutator/mutator.c)

**Decision on reward attribution.** Define whether the PPO coverage term means first-seen edge locations or new hit-count information. If the intended measure is newly covered locations, use an execution-attributed count of those locations and keep fault feedback separate. A change in the cumulative timeout count alone cannot tell which representation is currently in the shared buffer. An event record linking execution ID, operator, execution status, coverage delta and reward would distinguish a real coverage gain from fault-map contamination at the next outlier.

### Did the DL module's lack of updates cause PPO to stop?

The DL log reports 4,873 trace queries, 59 reward messages and a final checkpoint at step 0. Its daemon aggregates qualifying outcomes by seed round and admits a completed round only when it qualifies and has a valid trace. Even if each of the 59 messages produced its own admitted round, that would still be below the configured warm-up of 128 for an initially empty buffer. The exact number of stored rounds is not the message count. This explains DL's lack of gradient updates independently of PPO's 13,142 updates. A lower warm-up might start DL sooner, but the available evidence cannot establish that 32 valid, diverse rounds existed. Positive-only admission also makes the observed training examples conditional on success, which matters if the desired prediction is expected yield across **all** seed rounds. [DL session log](adaptive-fuzzer/logs/dl_daemon_base64_20261204_061527_798566.log) · [Round admission](dl_seed_optimizer/dl_daemon.py) · [Warm-up configuration](dl_seed_optimizer/config.py)
