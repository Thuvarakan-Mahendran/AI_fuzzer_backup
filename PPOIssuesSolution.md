# PPO-11 — Recommended Solution Implementation Steps

**Objective:** Preserve the trained PPO agent during and after fuzzing campaigns, support intentional training resumption, and maintain experimental independence.

The original proposed solution adds a checkpoint path to the campaign launcher. The following steps extend that solution to provide reliable checkpoint persistence.

### Step 1 — Separate checkpoint loading and saving

**File:** `ppo_scheduler/ppo_daemon.py`

Replace the existing combined `--checkpoint` argument with two independent arguments:

- `--load-checkpoint`: Specifies an existing checkpoint to restore.
- `--save-checkpoint`: Specifies where the trained model should be saved.

This prevents accidentally loading a previous model when starting an independent campaign.

### Step 2 — Implement explicit initialization behaviour

**File:** `ppo_scheduler/ppo_daemon.py`

During daemon initialization, determine whether to initialize a fresh agent or restore a previously trained agent.

| Condition | Behaviour |
|---|---|
| No load checkpoint supplied | Initialize a fresh PPO agent |
| Valid load checkpoint supplied | Restore the saved training state |
| Invalid load checkpoint supplied | Report an error and terminate startup |

Fresh training should remain the default behaviour.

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

### Step 4 — Ensure complete PPO training state is saved

**File:** `ppo_scheduler/agent.py`

Ensure the checkpoint contains:

- Actor and critic network weights.
- Actor and critic optimizer states.
- State normalization statistics.
- Configuration and architecture metadata.
- Training update, global epoch and policy version counters, where implemented.

Use the tensor-based checkpoint representation recommended in PPO-10.

### Step 5 — Introduce periodic checkpointing

**Files:** `ppo_scheduler/config.py`, `ppo_scheduler/ppo_daemon.py`

Introduce a configurable checkpoint interval:

```python
CHECKPOINT_INTERVAL_SECONDS = 300
```

Save the latest training state approximately every five minutes as `ppo_latest.pt`. This minimizes the loss of learned parameters during unexpected campaign termination.

### Step 6 — Save checkpoints at safe training boundaries

**File:** `ppo_scheduler/ppo_daemon.py`

Perform checkpoint saving after a complete PPO rollout optimization.

Ensure the actor, critic, optimizers and normalizer are not being modified during serialization. If asynchronous training is retained, use appropriate synchronization or a consistent snapshot.

This prevents saving inconsistent training states.

### Step 7 — Implement atomic checkpoint saving

**File:** `ppo_scheduler/agent.py`

Modify the saving mechanism to write the checkpoint into a temporary file before replacing the existing checkpoint.

```python
torch.save(checkpoint, temporary_path)
os.replace(temporary_path, final_path)
```

Keep both paths on the same filesystem.

This protects the previous valid checkpoint if the process terminates during serialization.

### Step 8 — Implement orderly shutdown checkpointing

**Files:** `ppo_scheduler/ppo_daemon.py`, `run_campaign.sh`

When the campaign terminates normally:

1. Stop collecting new experiences.
2. Finish any active training update and drain accepted rollouts.
3. Save the final PPO checkpoint.
4. Release resources and terminate the daemon.

Ensure the campaign launcher waits for the daemon to finish saving before completing its cleanup process.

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

### Step 10 — Introduce checkpoint logging

**File:** `ppo_scheduler/ppo_daemon.py`

Record the initialization mode, loaded checkpoint path, saved checkpoint path, training counters, saving duration and any checkpoint failures.

This improves experimental traceability and simplifies debugging.

### Step 11 — Verify the implementation

- [ ] Fresh campaigns initialize without loading previous weights.
- [ ] Periodic checkpoints are saved successfully.
- [ ] Normal campaign termination produces a final checkpoint.
- [ ] Previous valid checkpoints survive interrupted writes.
- [ ] Explicit resumption restores the saved training state.
- [ ] Independent campaigns maintain separate checkpoint files.
- [ ] Restored actor probabilities match the original actor probabilities for identical observations.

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

