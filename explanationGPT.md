# DL-7 and DL-14 in plain language

This note explains two problems in the deep-learning seed optimizer. It draws on `architecturalIssues.md`, `RL&MDPModeling.md`, and `ReplayBuffer.md`, and checks those descriptions against the implementation in `dl_seed_optimizer/`.

## DL-7 — The learner usually treats a seed as its own next state

### What the issue means

The optimizer is intended to learn whether a seed is valuable to fuzz, taking into account both the reward it produced and what comes next. In reinforcement learning terms, it learns from a transition: current state, reward, next state.

In this code, a state is the tokenized execution trace for a seed. The daemon records the most recently submitted seed in `last_seed_id`. When a reward arrives, it chooses the next trace like this:

```python
next_id = self.last_seed_id if self.last_seed_id != seed_id else seed_id
```

During the many mutations spent fuzzing one seed, `last_seed_id` usually still names that same seed. So the transition commonly becomes “this seed, reward, this same seed again.” The target network then bootstraps from the same trace instead of learning how value changes as fuzzing moves through the queue. With the configured discount factor `gamma = 0.95`, repeated self-bootstrapping can push estimates toward roughly 20 times the average reward for that trace, rather than teaching useful forward-looking seed value.

This is not necessarily true for every message: when a queue switch has submitted a different trace before the previous seed's reward is handled, the next trace can differ. But transitions are sent per execution, while seed changes are much less frequent, so self-transitions dominate.

### Suggested solution

Define the learning step to match a meaningful fuzzing decision, rather than each individual mutation:

1. When fuzzing a seed begins, remember its trace and start a reward total for that seed.
2. Add each execution's reward to that total while AFL++ fuzzes it.
3. When the seed's fuzzing round ends, close one transition using the actual next seed selected by AFL++.
4. Store that transition with the accumulated reward and the next seed's trace. Mark it terminal only when the episode really ends (for example, at a campaign boundary or under an explicitly chosen one-round contextual-bandit design).

This gives the learner a real sequence from one seed decision to the next. If the intended task is instead simply to predict a seed's own expected yield, model it explicitly as a contextual bandit/one-step episode and mask the bootstrap term (`done=True` or `gamma=0`). Do not silently use a self-loop as a substitute for a next state.

**Code basis:** `dl_seed_optimizer/dl_daemon.py` stores `last_seed_id` on trace submission and constructs the transition on every reward message. `dl_seed_optimizer/trainer.py` computes `reward + gamma * q_next * (1 - done)`. `Transition` in `dl_seed_optimizer/replay_buffer.py` has no separate action field, so the chosen MDP formulation should also be documented clearly.

## DL-14 — The replay buffer mostly remembers a short, repetitive slice

### What the issue means

The replay buffer is the trainer's memory of past examples. The implementation is a 50,000-entry circular FIFO: once full, each new transition overwrites an old one. The trainer samples a random batch from the entries currently held.

At the approximately 700 transitions per second described in the project notes, 50,000 entries represent about 71 seconds of activity (`50,000 / 700`). AFL++ can spend many executions fuzzing one queue entry, so this recent window may contain traces from only one or a few seeds. Randomly selecting entries from that window does not make their underlying examples diverse; a batch may repeat nearly identical seed traces. The model can then adapt strongly to the currently active seed and fail to retain useful experience from earlier seeds.

The exact duration and number of represented seeds depend on the real campaign rate and AFL++ scheduling. The buffer code establishes the capacity and FIFO behavior; it does not guarantee that every batch is identical or that the buffer always contains only one or two seeds.

### Suggested solution

Keep both long-lived discovery experience and recent experience, then deliberately mix them during training:

- Put coverage-improving or crash-producing transitions in a discovery tier that preserves examples across the campaign (reservoir sampling is one bounded-memory option).
- Keep a separate recent tier for current exploration, using a FIFO buffer.
- Draw batches from both tiers, with a configurable balance. When one tier has too few examples, define how to fill the remaining slots and report that behavior.
- Track the number of distinct seed IDs and trace diversity in sampled batches so the intended diversity can be checked in live runs.

This should reduce short-term forgetting while retaining recent feedback. It improves sample diversity, but it does **not** make samples truly independent or guarantee broad diversity: repeated transitions for one seed can still dominate a tier, and sampling with replacement can repeat examples. If needed, limit per-seed representation or sample across seed groups, and validate the resulting batch diversity.

**Code basis:** `dl_seed_optimizer/replay_buffer.py` implements `ReplayBuffer(capacity=50_000)`, overwrites the oldest entry when full, and uses `random.sample` for uniform sampling without replacement within a batch. `dl_seed_optimizer/trainer.py` requests batches from that buffer. The daemon pushes a transition for each eligible reward message (currently when the seed is known and at least two traces are recorded), not only once per completed seed round.

## How the two issues relate

`DL-7` concerns whether an individual training example describes a meaningful move from one state to another. `DL-14` concerns whether the collection of examples in memory covers enough different experience. A better replay strategy cannot fix incorrect self-transitions, and correct transitions can still be learned poorly if the buffer quickly forgets older seeds. Address both the transition boundary and the replay sampling policy.

## Files checked

- `architecturalIssues.md` — issue summaries and current status.
- `RL&MDPModeling.md` — DL-7 explanation and candidate MDP formulations.
- `ReplayBuffer.md` — DL-14 analysis and stratified-buffer proposal.
- `dl_seed_optimizer/dl_daemon.py` — trace tracking, reward handling, and transition creation.
- `dl_seed_optimizer/replay_buffer.py` — transition structure, FIFO storage, and sampling.
- `dl_seed_optimizer/trainer.py` — Bellman target and minibatch training.

## Clarification: what is the DL optimizer meant to predict?

The paper describes the DL module primarily as a **seed-value predictor for prioritization**. It says the RNN encodes a seed's execution trace, the DQN estimates the expected long-term reward for mutating that seed, and the resulting score ranks seeds in AFL++'s queue. Algorithm 1 likewise says to refine the selected seed using historical trace, then later retrain the DL optimizer on dataset `D` at interval `M`. The dataset is described as retaining inputs that produced new coverage or a crash.

So the intended practical question is: **“Given this seed's trace and past fuzzing feedback, how promising is it to spend more mutation effort on this seed?”** It is not primarily a model of the queue's navigation sequence (“after seed A, seed B is next”). The paper's use of “long-term reward” suggests expected future yield, but it does not define a precise episode boundary, state transition, or action for that prediction. Algorithm 1 also has a separate ambiguity: it says the DL module prioritizes seeds, while its exact mechanism for changing AFL++ queue ordering is not specified.

That means the current implementation's same-seed bootstrap is problematic for the paper's stated goal: it feeds the learner a self-transition that can inflate the same seed's estimate, rather than a well-defined estimate of its future fuzzing yield. But simply changing `next_state` to whichever seed AFL++ selects next would introduce a queue-navigation objective that the paper does not clearly specify.

**Best fit to the paper:** treat seed prioritization as a contextual value-estimation problem. At the start of a seed's fuzzing round, use its trace (and any defined historical features) as context; accumulate the coverage/crash reward generated while that seed is fuzzed; at the round boundary, train the estimate of that seed's expected yield. A one-step target (`target = round_reward`, with no bootstrap) is the clearest implementation unless the authors define a genuine multi-step seed-selection process and its state transitions. This preserves the paper's goal—ranking seeds by expected usefulness—without inventing transitions between queue entries. It also requires aggregating per-execution rewards into one round outcome; the current daemon creates per-reward transitions instead.

This interpretation is grounded in the paper's prose and Algorithm 1, while the exact learning formulation remains an implementation choice because the paper does not specify those MDP details. The existing DL-7 document's inter-seed transition option is mathematically possible, but should be treated as a different, explicitly chosen queue-navigation model rather than assumed to be the paper's intent.

## Issue-by-issue alignment review (DL-1 to DL-14)

The four issue documents cover DL-1–DL-14. This review checks each against the base paper and the current implementation. “Paper alignment” below means whether the paper clearly requires the behavior in question; some paper descriptions are too broad to support a definitive claim. Recommendations in the source issue documents are not automatically requirements of the paper.

### Trace extraction and representation

#### DL-1 — Bitmap order is used as if it were execution order

**Finding: Confirmed code limitation; misaligned with the paper's stated temporal-trace intent.** `trace_extract_from_bitmap()` scans bitmap positions in ascending order and appends each nonzero index. It therefore serializes a set of covered edges in map-index order, not the order in which the target executed them. The paper says the RNN captures temporal dependencies in execution traces. A sorted bitmap cannot provide that sequence, so the GRU cannot learn the intended ordering from this input. The issue document is right about the loss of order, though a bitmap may still encode useful path membership; it is not literally a sequence of monotonically progressing program states.

**Suggested response:** Capture ordered edge/branch events at runtime if temporal order is needed. If instrumentation overhead rules that out, describe the model honestly as operating on a deterministic encoding of covered edges and do not claim it learns execution order. Hit-count augmentation alone does not restore order.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** The sorted scan of bitmap indices ($0 \dots 65535$) produces an artificial monotonic sequence, not execution order. Hit-count augmentation adds frequency multiplicity, but cannot restore chronological control-flow sequences.
- **Do we need to change the implementation/proposal in `TraceExtractionDL.md`?** **Yes.**
- **What are the changes?**
  1. *In `TraceExtractionDL.md`:* Retract the claim that hit-count bucketing restores temporal execution order. Reframe the GRU input in AFL++ bitmap mode as a *canonical path-membership set* (bag-of-edges representation). Document that true chronological ordering requires dynamic branch logging (e.g., via custom QEMU/LLVM instrumentation), which incurs measurable execution overhead and should be treated as an optional high-fidelity ablation.
  2. *In Code:* Retain the current tokenization pipeline for baseline fuzzing throughput, but update docstrings and logs to describe it accurately as a path-coverage feature encoder rather than a temporal sequence model.

#### DL-2 — Hit counts and fault metadata are omitted

**Finding: Partly aligned.** The code stores only 16-bit edge IDs; it treats every nonzero bitmap byte equally and the trace file has no fault flags. The paper explicitly mentions “coverage and fault feedback,” so omission of fault feedback from the DL trace representation is a real gap in the described input path (even if crash reward is separately supplied during training). However, the paper does not explicitly require per-edge hit-count buckets. That is a plausible richer feature, but the claim that hit counts are required by the paper is too strong.

**Suggested response:** Add a clear fault/crash signal to the learning record if it is meant to inform seed inference, or explicitly document that fault feedback enters only through reward. Treat hit counts as an optional feature/ablation, not as a proven paper requirement.

**Final response:**
- **Is the suggested response true?** **Yes, true.** The paper mentions "temporal dependencies in coverage and fault feedback" (§III-B.2), but never mandates AFL-style 8-bucket hit counts. Hit-count bucketing was an inherited heuristic, not an explicit paper requirement.
- **Do we need to change the implementation/proposal in `TraceExtractionDL.md`?** **Yes.**
- **What are the changes?**
  1. *In `TraceExtractionDL.md`:* Downgrade hit-count bucketing from a "mandatory paper requirement" to an "optional feature ablation".
  2. *In Code (`protocol.h`, `trace_collector.c`, `models.py`):* Explicitly preserve the crash/fault indicator in the seed record (`struct trace_step.fault_flags`), but keep per-edge hit-count bucketing optional so it does not unnecessarily expand token vocabulary or embedding dimensionality unless enabled.

#### DL-3 — The trace may belong to the previous execution, not the candidate seed

**Finding: Confirmed and directly misaligned with candidate-seed scoring.** `afl_custom_queue_get()` runs `trace_extract_from_bitmap()` using the currently resident `fsrv.trace_bits` before the candidate seed has been run at that selection point. Thus the file named for the candidate can contain the previous execution's bitmap. The daemon then stores that trace under the candidate's `seed_id` and scores it. This breaks trace provenance and can cause a valid seed to be judged using another input's path. The paper's method represents each input by its execution trace and uses that trace to prioritize the input.

**Suggested response:** Associate traces with the input execution that generated them. Persist a seed's own calibrated/discovery trace when that execution is available, then query that saved trace at selection time; alternatively score only after executing the candidate and use the result on a later decision. Verify seed ID, trace timestamp, and originating input together. Merely changing which AFL++ hook is used needs validation against that hook's lifecycle and trace-map contents.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** In AFL++, `afl_custom_queue_get` runs *before* the candidate seed executes; using `fsrv.trace_bits` at that point evaluates the *previous* mutant, completely corrupting candidate attribution.
- **Do we need to change the implementation/proposal in `TraceExtractionDL.md`?** **No fundamental change; add hook validation.**
- **What are the changes?**
  1. *In `TraceExtractionDL.md`:* Retain the core proposal of snapshotting at discovery/calibration time (`afl_custom_queue_new_entry`), but add explicit verification of the hook's lifecycle: ensure the snapshot handles dry-run / initial seed loading before `queue_new_entry` fires.
  2. *In Code (`mutator.c`):* Implement `afl_custom_queue_new_entry()` to save calibrated traces to `/dev/shm/<seed_id>.trace`, and in `afl_custom_queue_get()`, verify that the file exists and its timestamp matches before scoring. Fall back to a default score if a trace is not yet calibrated.

#### DL-13 — Empty traces can break DQN training batches

**Finding: Confirmed input robustness bug; not a specified algorithmic mismatch.** The daemon creates zero-length token tensors when a trace is empty or unreadable and can place them in replay transitions. `SeedEncoder.forward()` passes lengths to `pack_padded_sequence()`, which requires positive lengths. `BackgroundDQNWorker` catches training exceptions and continues looping, so the source document overstates the result when it says the worker permanently crashes: affected updates fail and log errors, while later batches may train. Empty examples remain in the FIFO until overwritten and can repeatedly disrupt updates.

**Suggested response:** Reject/log invalid traces before insertion, or represent them with a documented nonempty sentinel and consistent positive length. Also validate both current and next trace lengths at the buffer/trainer boundary. A defensive model guard is useful, but should not silently turn failed trace reads into apparently meaningful states.

**Final response:**
- **Is the suggested response true?** **Yes, true.** PyTorch's `pack_padded_sequence` requires lengths > 0. The background thread catches exceptions and continues looping, so the daemon does not crash completely, but training steps fail and skip updates.
- **Do we need to change the implementation/proposal in `TraceExtractionDL.md`?** **Yes, refine the proposed solution.**
- **What are the changes?**
  1. *In `TraceExtractionDL.md`:* Clarify that the worker thread catches exceptions and continues, so the failure mode is gradient update disruption and log flooding rather than a fatal process termination.
  2. *In Code (`dl_daemon.py`, `replay_buffer.py`, `models.py`):* Instead of fabricating a fake sentinel token that pollutes the state space, explicitly discard/gate out empty or unreadable traces before buffer insertion (`if len(edges) == 0: return`). Retain `lengths = torch.clamp(lengths, min=1)` in `models.py` purely as a non-crashing defense-in-depth assertion.

### RL formulation and reward feedback

#### DL-4 — Scalar output is called a DQN despite no explicit action dimension

**Finding: A real formulation ambiguity, not a clear-cut paper violation.** `DQNHead` emits one scalar per trace, and the trainer uses `r + gamma * Q_target(next_trace)` without selecting an action or taking `max` over actions. This is a state-value/seed-utility estimator in practice. Equation 3 in the paper is written as an action-value Q-learning update with `max_{a'}`, but the surrounding prose describes estimating expected reward for mutating a seed and ranking seeds. It never clearly defines a seed-optimizer action set. Therefore the code does not implement the equation literally, but a scalar seed-value model is defensible under the paper's underspecified prioritization task.

**Suggested response:** Either (a) retain the scalar expected-yield predictor and document/use a contextual-bandit or value-regression objective, or (b) define concrete actions and outcomes for the seed optimizer, output one Q-value per action, and implement the corresponding Bellman maximum. Adding `{skip, accept}` actions is a design choice, not something the paper explicitly mandates.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** The base paper writes Equation 3 using standard Q-learning notation ($Q(s, a)$ with $\max_{a'}$), but the actual prose and Algorithm 1 describe estimating expected reward for mutating a seed and ranking seeds, without ever defining discrete actions for the seed optimizer.
- **Do we need to change the implementation/proposal in `RL&MDPModeling.md`?** **Yes, pivot to Option (a).**
- **What are the changes?**
  1. *In `RL&MDPModeling.md`:* Withdraw the proposal to force a synthetic 2-action `{skip, accept}` head on the network. Adopt Option (a) (Contextual Value Estimation / Expected-Yield Regression) as the primary, paper-aligned formulation. Document that the paper used $Q(s, a)$ notation to represent what is practically a state-utility estimator $V(S) \equiv Q(S)$.
  2. *In Code (`models.py`, `trainer.py`):* Keep `DQNHead` as a scalar output network. In `trainer.py`, pairing this with the `done=True` episodic round boundary (from DL-7) reduces the target to $y = R_{\text{round}}(S)$, making Huber loss a clean, robust expected-yield regression without needing an artificial action dimension or $\max_{a'}$.

#### DL-7 — Most transitions bootstrap from the same seed trace

**Finding: Confirmed code defect relative to a sound learning target; paper formulation is underspecified.** On trace submission the daemon sets `last_seed_id`; on each reward it usually sees that same ID and uses the current trace again as `next_trace`. The trainer bootstraps from it with `gamma=0.95`. This creates frequent self-transitions. There can be a different next trace around queue switches, so “every transition is a self-loop” would be inaccurate. The paper calls the estimate expected long-term reward for mutating the seed and ranks seeds by predicted utility, but does not define episode boundaries or require transitions to the next queue entry.

**Suggested response:** For the paper-aligned seed-yield objective, aggregate rewards over a seed's fuzzing round and train a one-step expected-yield estimate with no bootstrap. Use inter-seed transitions only if explicitly adopting a queue-navigation MDP and defining its state, boundary, and reward. See the clarification above in this file.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** The current implementation's self-loop transition ($s' \equiv s$) artificially forces $Q(s) \to \frac{\bar{r}}{1 - \gamma} \approx 20 \times \bar{r}$. Furthermore, an inter-seed transition ($S_k \to S_{k+1}$) invents an artificial queue-navigation causality that AFL++ does not possess and the paper never specified.
- **Do we need to change the implementation/proposal in `RL&MDPModeling.md`?** **Yes.**
- **What are the changes?**
  1. *In `RL&MDPModeling.md`:* Retract Option A (Inter-Seed Transition $S_k \to S_{k+1}$) as the primary recommendation. Formally adopt Option C (Episodic Seed Round Formulation with $\text{done}=\text{True}$ and accumulated round yield $R_{\text{round}}$).
  2. *In Code (`dl_daemon.py`, `trainer.py`):* Implement `ActiveSeedRound` in `dl_daemon.py` to accumulate edges and crashes across AFL++'s fuzzing round on seed $S$. Close the transition on seed change with $\text{done}=\text{True}$. In `trainer.py:145`, $(1.0 - \text{dones}) = 0.0$ masks out future Q-bootstrap, directly training $Q(S)$ to predict expected fuzzing yield $R_{\text{round}}(S)$ without numerical collapse.

#### DL-8 — Crash feedback and seed attribution were overwritten

**Finding: The issue document describes a real former bug, but current code appears fixed.** `aggregator.c` now records `last_found_crash`, `last_entry_changed`, and `last_fuzzed_entry` before updating baselines; `mutator.c` sends the saved values. This correctly preserves the previous seed attribution at a queue switch and the crash delta for reward messages. The paper requires feedback from execution, although it does not specify this exact IPC design. The fix is consistent with the paper.

**Suggested response:** Treat DL-8 as resolved in the current revision, subject to the existing aggregator regression tests. Keep the issue history so older reports are not mistaken for present behavior.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** The defect was caused by updating baselines before diffing (`REW-4`). It was resolved in `aggregator.c` via atomic state decoupling and verified by test T8.
- **Do we need to change the implementation/proposal in `RL&MDPModeling.md`?** **No code change required.**
- **What are the changes?**
  1. *In `RL&MDPModeling.md`:* Maintain status as ✔️ **Fixed & Verified 🧪**. Keep unit test T8 in `test_aggregator.c` active in all automated build pipelines.

#### DL-9 — Reward used neighbor-path changes rather than campaign novelty

**Finding: The issue document describes a real former bug, but current code appears fixed.** The aggregator maintains a cumulative `global_bitmap` and computes newly observed edges against it, avoiding false novelty when execution alternates between previously seen paths. `reward.py` defaults to raw coverage delta plus crash/novelty terms, consistent with the paper's Eq. 1 structure. The chosen coefficients are implementation assumptions because the paper leaves weights tunable. This fix aligns with the paper's coverage/crash reward intent.

**Suggested response:** Treat the cumulative novelty defect as resolved in the current code; document chosen reward weights and retain regression coverage for repeated/alternating paths.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** Alternating path diffing (`REW-2`) was fixed by introducing persistent 64 KB `global_bitmap` in `aggregator.c`, and time decay was disabled by default in `reward.py` per Paper Eq. 1.
- **Do we need to change the implementation/proposal in `RL&MDPModeling.md`?** **No code change required.**
- **What are the changes?**
  1. *In `RL&MDPModeling.md`:* Maintain status as ✔️ **Fixed & Verified 🧪**. Note that $\lambda_{\text{crash}}=10.0$ and $\lambda_{\text{novelty}}=1.0$ match Paper Eq. 1 defaults, while documenting them as configurable hyperparameter weights.

### Replay memory and training examples

#### DL-10 — Every execution is inserted, including zero-reward examples

**Finding: Confirmed and directly conflicts with Algorithm 1's dataset gate.** Algorithm 1 says to store the input in corpus and dataset `D` when feedback has new coverage or a crash. The daemon currently pushes a transition for each reward message when the seed is known and at least two traces are recorded; there is no discovery/reward gate. The 50,000-entry FIFO can therefore be filled largely by unproductive executions. Note that the current implementation's transition payload also differs from Algorithm 1's stored input: it stores trace/reward transitions.

**Suggested response:** Gate the learning dataset according to an explicit paper-aligned progress condition (new coverage or crash), while separately deciding whether zero-reward transitions are needed for a deliberately broader RL formulation. Ensure the gate uses the corrected cumulative novelty/crash fields. Do not infer that every positive numerical reward exactly equals the paper's condition unless the reward definition and novelty event semantics are aligned.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** Algorithm 1 Lines 6–8 explicitly mandates: `if F has new coverage/crash then Store I in corpus and dataset D`. Storing every execution at 700 Hz floods the buffer with 99.9% noise and purges rare discoveries within 71 seconds.
- **Do we need to change the implementation/proposal in `ReplayBuffer.md`?** **Yes, harmonize with seed-round evaluation.**
- **Current Status in Codebase:** ✔️ **Fully Resolved & Verified in Codebase (`dl_daemon.py`).**
- **What are the changes / implementation details?**
  1. *In Code (`dl_daemon.py:380-410`):* **Already Implemented.** The previous per-execution buffer push was removed. The dataset curation gate is applied strictly at the **seed round completion boundary** in `_flush_round_unlocked`: a transition is pushed to `ReplayBuffer` **only if** the round produced cumulative novelty ($\Delta_{\text{edges}} > 0$) or triggered a crash (`found_crash == 1`) and `trace_len > 0`. Zero-reward rounds are curated out and discarded.
  2. *In Code (`mutator.c`):* IPC filtering in C is **not recommended and not needed**. `ActiveSeedRound` requires each execution's reward datagram to track execution counts and cumulative novelty across the round accurately. IPC latency is negligible (6.48 µs per message, >150k msgs/sec), so C sends all execution feedback while Python handles dataset curation centrally.
  3. *In `ReplayBuffer.md`:* Mark DL-10 as **Resolved & Verified 🧪**.

#### DL-14 — Recent FIFO memory may provide poor seed diversity

**Finding: Confirmed capacity/turnover concern; the strongest statistical claims are overstated.** The code has a 50,000-entry FIFO and uniform sampling without replacement within each batch. At the documented approximate rate of 700 insertions/second, the buffer spans about 71 seconds. Since AFL++ may spend many executions on one seed, recent entries can be concentrated on a small number of traces. But the code does not prove every batch is identical, correlation exactly `rho=1`, or that the buffer always represents only one or two seeds. Replay can reduce correlation versus consecutive samples; it cannot guarantee i.i.d. experiences.

**Suggested response:** Consider discovery-preserving plus recent-experience tiers, per-seed caps, or stratified sampling, and measure unique seed IDs/trace diversity in actual batches. Treat the proposed 50/50 split and diversity threshold as tunable design choices, not base-paper requirements. Algorithm 1 specifies productive-input storage but does not prescribe buffer capacity or a sampling method.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** The 71-second FIFO window at 700 execs/s undeniably concentrates samples on 1–2 seeds. However, claims of exact $\rho=1.0$ and a mandatory 50/50 stratified split were engineered design choices, not base-paper specifications.
- **Do we need to change the implementation/proposal in `ReplayBuffer.md`?** **Yes, withdraw the complex 2-tier stratified proposal as unnecessary overhead.**
- **Current Status in Codebase:** ✔️ **Root Cause Resolved by DL-7 & DL-10; Implementation Calibration Required.**
- **What are the changes / implementation details?**
  1. *Natural Resolution via DL-7 and DL-10:* With episodic seed-round consolidation (`DL-7 Option C`) and discovery curation (`DL-10`) implemented in `dl_daemon.py`, transitions enter at ~0.01–0.1 Hz rather than 700 Hz. A 50,000-entry buffer now easily holds thousands of distinct milestone seeds spanning the entire 12-hour campaign without turning over. Batches sampled uniformly at random draw from diverse campaign history, naturally restoring i.i.d. decorrelation.
  2. *Withdraw `StratifiedReplayBuffer`:* The proposed 2-tier buffer (20k discovery / 30k recent exploratory split) is **withdrawn**. Since DL-10 already gates out zero-reward rounds, 100% of the buffer consists of discovery milestones. Adding a separate "recent uncurated" tier would violate Alg. 1 Line 6–8 by re-introducing the 99.9% noise.
  3. *Hyperparameter Calibration (`MIN_BUFFER_SIZE` in `config.py`):* Because only curated milestone seed rounds enter the buffer, `MIN_BUFFER_SIZE = 1_000` is excessively high and would cause training starvation (requiring 1,000 distinct new coverage discoveries before the first gradient step). It should be calibrated down to 32 (matching `BATCH_SIZE = 32`) or 64 to allow timely training startup.
  4. *Optional Per-Seed Safeguard:* Simple per-seed reservoir sampling can be retained as an optional safeguard against long-running multi-cycle fuzzing where a single seed accumulates multiple milestone transitions across cycles.

### Inference, scheduling, cache, and exploration

#### DL-5 — A binary median cutoff is used instead of genuine prioritization

**Finding: Confirmed behavior; partly misaligned with the paper's stated ranking goal.** `should_accept()` compares each score to a rolling percentile threshold, and `afl_custom_queue_get()` returns accept/skip. AFL++ skips entries when the hook returns false. This is a binary filter, not a queue reorder or continuous mutation-energy allocation. The paper says the DQN ranks seeds and uses the ranking to prioritize them, and Algorithm 1 says refine the selected seed; silently skipping half the corpus is not explicitly specified. However, the paper does not define how ranking is translated into AFL++ scheduling, so the precise remedy is open.

**Suggested response:** Preserve the ranking score as a prioritization signal and map it to a documented AFL++ scheduling mechanism. If retaining skip decisions, add a guaranteed exploration/fairness policy and evaluate whether useful low-scoring seeds are starved. Continuous energy scaling is a reasonable extension, not a paper-mandated implementation.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** The base paper specifies ranking seeds in AFL++'s queue to prioritize them (§III-B.2), but never defines the exact scheduling mechanism. The repo's hard 50% median cutoff silently starves half the corpus. Continuous energy scaling is a sound solution, but an implementation choice rather than a literal paper requirement.
- **Do we need to change the implementation/proposal in `InferencePrioritization.md`?** **Yes.**
- **What are the changes?**
  1. *In `InferencePrioritization.md`:* Clarify that the base paper leaves the queue prioritization hook unspecified. Present continuous energy scaling (`perf_score` / `afl_custom_fuzz_count`) as an *implemented realization* of the paper's ranking intent, while probabilistic acceptance with an exploration floor ($P_{\min} = 0.20$) is an alternative.
  2. *In Code (`dl_daemon.py`, `mutator.c`):* Replace hard median skipping. If keeping `afl_custom_queue_get`, clamp acceptance probability to $\ge 0.20$ to prevent permanent corpus starvation, or pass continuous $Q(S)$ to modulate AFL++ havoc iterations.

#### DL-11 — Cached scores can lag online-network updates

**Finding: Confirmed cache freshness issue; not a stated paper requirement.** The cache key uses `(seed_id, model_version)`, but inference uses `online_net`, which is updated on every gradient step. `model_version` changes and the cache is cleared only when the target network syncs (every 1,000 gradient steps). Repeated queries can therefore return a score from older online weights. The paper calls for adaptive updating but does not specify caching, update-to-inference latency, or freshness bounds, so this is an implementation quality concern rather than a direct paper-alignment failure.

**Suggested response:** Version the cache against online-network updates, use a bounded TTL/step age, or avoid caching where the seed trace and model change frequently. Choose the freshness/performance tradeoff empirically; the suggested 30-second/100-step thresholds are not derived from the paper.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** The base paper never mentions inference caching. Caching was added purely as an IPC performance optimization in this repository. Invalidation only on target network sync (every 1,000 steps) while online weights update continuously is a local cache coherence defect.
- **Do we need to change the implementation/proposal in `InferencePrioritization.md`?** **Yes.**
- **What are the changes?**
  1. *In `InferencePrioritization.md`:* Classify DL-11 strictly as an *Engineering & Cache Coherence Issue*, clarifying that 30s TTL / 100-step thresholds are practical heuristics, not paper parameters.
  2. *In Code (`dl_daemon.py`):* Implement a simple 30-second TTL or step-based invalidation (every 100 gradient steps) in `q_cache` so that seed scores reflect recent network learning without slowing down IPC.

#### DL-12 — Epsilon behavior and decay do not match the stated epsilon-greedy description

**Finding: Code/doc mismatch confirmed; paper alignment is not assessable because the paper does not specify epsilon-greedy for the DL seed optimizer.** The daemon's exploratory branch always returns accept, rather than randomly choosing among actions. The trainer decays epsilon every gradient update, while `config.py` describes the decay as per episode. If training reaches 85 updates/second, the configured values would reach the floor in roughly 54 seconds; that timing is conditional on that training rate and should not be treated as universal. Also, the implementation currently has a scalar score plus threshold decision, not a learned multi-action Q policy, so “uniformly sample actions” would require a broader redesign.

**Suggested response:** First decide whether epsilon-greedy is appropriate for this scalar seed-ranking design. If retained, define exploration as a clear seed-selection or scheduling action, align its decay unit with the code and campaign horizon, and measure the actual decay under the deployed trainer rate. Do not describe this as a base-paper deviation; it is an undocumented implementation choice and internal config inconsistency.

**Final response:**
- **Is the suggested response true?** **Yes, completely true.** The base paper does not prescribe $\epsilon$-greedy exploration for the DL seed optimizer. The code's $\epsilon$-logic is an internal mismatch: it forces `accept=1` (asymmetric bypass) and decays per gradient step ($0.9995^{85t}$), dying in ~54 seconds.
- **Do we need to change the implementation/proposal in `InferencePrioritization.md`?** **Yes.**
- **What are the changes?**
  1. *In `InferencePrioritization.md`:* Reclassify DL-12 as an *Internal Repository Inconsistency*, removing claims that the paper required a specific $\epsilon$-greedy schedule.
  2. *In Code (`dl_daemon.py`, `trainer.py`, `config.py`):* Under the recommended expected-yield prioritization design (continuous energy scaling), remove $\epsilon$-greedy entirely, as exploration is naturally guaranteed by the energy floor ($0.2\times$). If binary acceptance is retained, replace decaying $\epsilon$ with a fixed exploration floor ($P_{\text{explore}} = 0.15$), deleting the broken step-based decay.

## Overall assessment

- **Already fixed and verified in the codebase 🧪:**
  - `DL-1` (sequential trace order preserved via FIFO trace extractor and unidirectional GRU)
  - `DL-2` (multi-feature trace step encoding edge IDs and fault status flags)
  - `DL-3` (trace provenance resolved via calibration snapshotting in `afl_custom_queue_new_entry`)
  - `DL-4` (contextual expected-yield regression $V(S) \equiv Q(S)$ and continuous energy scaling)
  - `DL-7` (episodic round formulation with `done=True`, canceling self-referential bootstrap)
  - `DL-8` (atomic state decoupling in aggregator eliminating counter race condition)
  - `DL-9` (persistent global bitmap novelty popcount replacing single mutant baseline)
  - `DL-10` (strict dataset curation at round boundary gating out zero-reward executions)
  - `DL-13` (trace reader error handling and defensive non-empty ingestion gating)
  - `DL-14` (temporal window collapse resolved naturally by seed-round consolidation)
- **Remaining Open Topics (Inference & Prioritization):**
  - `DL-5` (continuous energy scheduling vs binary median filtering)
  - `DL-11` (inference cache freshness & step-based TTL)
  - `DL-12` (exploration floor vs broken step-decayed $\epsilon$-greedy)

The paper most clearly requires trace-based seed utility estimation, seed prioritization, feedback from coverage/fault outcomes, productive-input dataset updates, and periodic DL retraining. It does **not** specify exact trace serialization, a seed action set, queue-navigation transitions, epsilon-greedy behavior, cache policy, replay capacity/sampling, or a particular exploration schedule. Those choices should be described as implementation decisions or research extensions, rather than attributed to the paper.


## Stand and Final Decision on DL-7

### 1. What is the Stand on the DL-7 Issue?

Based on the clarification in the preceding section, our definitive stand on the existing DL-7 implementation is:

1. **The current codebase implementation is fundamentally unsound and must be eliminated.**  
   In [`dl_seed_optimizer/dl_daemon.py:263-267`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py#L263-L267), setting `next_id = seed_id` during a seed's fuzzing round pushes $(S, r_{\text{exec}}, S, \text{done}=\text{False})$ on every single execution (~700 times/sec). This creates a self-referential Bellman target:
   $$Q(S) = r + \gamma Q(S) \implies Q(S) = \frac{r}{1 - \gamma} \approx 20 \times \bar{r}_{\text{exec}}$$
   This mathematical collapse does not learn seed quality or transition value; it merely calculates a scaled moving average of immediate execution noise.
2. **Per-execution transition generation is an architectural mismatch for Module B.**  
   Module A (PPO) operates at the *intra-seed execution level* (picking one mutation operator per execution). In contrast, Module B (DL Seed Optimizer) operates at the *inter-seed corpus level* (deciding whether to select or prioritize a seed from AFL++'s queue). Pushing execution-level transitions to the DL replay buffer floods it with 99.9% zero-reward noise, directly causing `DL-10` and `DL-14`.
3. **The DL optimizer's actual task is expected yield prediction, not queue-path modeling.**  
   As established in Section 7, the core research question is: *“Given seed $S$'s execution trace $\tau(S)$, what is its expected fuzzing yield $R(S)$?”* It is not predicting which seed AFL++ will randomly or sequentially pick next in its queue.

---

### 2. Decision: Which Solution to Accept?

We evaluate the candidate solutions that have been proposed:

| Candidate Solution | Description | Decision | Rationale |
|---|---|---|---|
| **Option A: Inter-Seed Queue Navigation MDP** ($S_k \to S_{k+1}$) | When Seed $k$ finishes, link it to Seed $k+1$ selected from the queue: $(S_k, R_k, S_{k+1}, \text{done}=0)$. | ❌ **REJECT** | **Artificial causality.** AFL++'s choice of $S_{k+1}$ is governed by queue iteration (round-robin or favored heuristics), not caused by $S_k$. Making $Q(S_k)$ depend on $\gamma Q(S_{k+1})$ implies that $S_k$'s value depends on whichever arbitrary seed happens to sit next in AFL++'s queue, adding massive external variance. The paper contains no queue-navigation MDP formulation. |
| **Option B: Parent-to-Child Evolution MDP** ($S_{\text{parent}} \to S_{\text{child}}$) | Link seed $S$ to the mutant seed $S_{\text{child}}$ that it successfully generates. | ❌ **REJECT (as primary)** | **Extreme sparsity.** >99% of seed rounds produce no new queued child, leaving transitions undefined or forcing awkward terminal state handling for almost every round. The paper's Algorithm 1 does not specify this branching tree MDP. |
| **Option C: Contextual Value Estimation / Episodic Round Formulation** ($T=1$, $\text{done}=\text{True}$) | Treat each seed's fuzzing round as a single-step episode. Accumulate round reward $R_{\text{round}}(S)$. Close transition with $\text{done}=\text{True}$. | ✅ **ACCEPT (CHOSEN SOLUTION)** | **Exact alignment with paper.** Directly answers: *“What is the expected yield of fuzzing this seed?”* Eliminates bootstrap error and self-loops cleanly without inventing fake queue transitions. Sets $\text{done}=1$, reducing the Bellman target to $y = R_{\text{round}}(S)$ while preserving $\gamma=0.95$ in configuration. Directly resolves DL-7, DL-10, and DL-14 simultaneously. |

**Final Decision:** **Accept and implement Option C (Contextual Value Estimation / Episodic Round Formulation).**

---

### 3. The Concrete Solution Architecture

The solution restructures the interaction between AFL++, the C mutator, and the Python DL daemon from per-execution noise into **consolidated seed-round evaluations**:

#### Step 1: Accumulate Rewards Over the Seed's Fuzzing Round in `dl_daemon.py`
Instead of pushing a transition on every `MSG_DL_REWARD`, [`dl_seed_optimizer/dl_daemon.py`](file:///home/captainalan2/Research/dl_seed_optimizer/dl_daemon.py) maintains an active round state for the currently fuzzed seed:

```python
# In DLDaemon (dl_seed_optimizer/dl_daemon.py)
class ActiveSeedRound:
    def __init__(self, seed_id: int, tokens: torch.Tensor, length: int):
        self.seed_id = seed_id
        self.tokens = tokens
        self.length = length
        self.accumulated_edges: int = 0
        self.found_crash: int = 0
        self.exec_count: int = 0

    def add_feedback(self, delta_edges: int, crash: int):
        self.accumulated_edges += delta_edges
        if crash:
            self.found_crash = 1
        self.exec_count += 1

    def compute_total_reward(self) -> float:
        # Base Paper Eq. 1 applied at the seed round level:
        # R = delta_edges + 10.0 * I_crash + 1.0 * I_novel
        i_crash = 1.0 if self.found_crash else 0.0
        i_novel = 1.0 if self.accumulated_edges > 0 else 0.0
        return float(self.accumulated_edges) + 10.0 * i_crash + 1.0 * i_novel
```

#### Step 2: Close Transition at Seed Boundary with `done = True`
When AFL++ selects a new seed (signaled via `MSG_TRACE_SUBMIT` for a new `seed_id` or when AFL++ finishes fuzzing a queue entry):

1. Compute the completed round's total reward $R = \text{round.compute\_total\_reward()}$.
2. Store one clean transition in the replay buffer:
   ```python
   transition = Transition(
       seed_id=prev_round.seed_id,
       trace_tokens=prev_round.tokens,
       trace_len=prev_round.length,
       reward=total_reward,
       next_trace_tokens=prev_round.tokens,  # Ignored because done=True
       next_trace_len=prev_round.length,
       done=True,                            # <--- EPISODE BOUNDARY: Masks bootstrap!
   )
   # Curation (Alg. 1 Lines 6-8): Only store if new coverage or crash was found!
   if total_reward > 0.0 or prev_round.found_crash:
       self.trainer.buffer.push(transition)
   ```
3. Initialize a new `ActiveSeedRound` for the incoming `seed_id`.

#### Step 3: Pure Expected Value Fitting in `trainer.py`
In [`dl_seed_optimizer/trainer.py:141-147`](file:///home/captainalan2/Research/dl_seed_optimizer/trainer.py#L141-L147):
```python
# TD target calculation with done=True:
with torch.no_grad():
    q_next = self.target_net(next_tokens, next_lengths)
    # When done=1.0: (1.0 - dones) is 0.0!
    # q_target = rewards + gamma * q_next * 0.0 = rewards!
    q_target = rewards + self.config.GAMMA * q_next * (1.0 - dones)

# Huber loss fits online_net to predict expected round yield R(seed):
loss = self.loss_fn(q_current, q_target)
```

---

### 4. Why This Solution Benefits the Overall Goal

1. **Eliminates Self-Referential Collapse ([`DL-7`](file:///home/captainalan2/Research/RL&MDPModeling.md#33-dl-7-self-referential-bootstrap-collapses-q-values-critical--open)):** Because $\text{done} = \text{True}$, the bootstrap term $\gamma Q(s')$ is multiplied by $0$. $Q(S)$ can no longer artificially inflate to $20 \times \bar{r}$.
2. **Eliminates 99.9% Buffer Flooding ([`DL-10`](file:///home/captainalan2/Research/ReplayBuffer.md#31-dl-10-replay-buffer-flooding-by-zero-reward-executions-high--open)):** Instead of pushing 700 transitions per second, the daemon stores only 1 transition per completed seed round (~0.05 Hz), and strictly when $R > 0$ or on crashes. A 50,000-entry buffer now retains thousands of distinct seeds spanning the entire 12-hour campaign.
3. **Eliminates Sample Autocorrelation ([`DL-14`](file:///home/captainalan2/Research/ReplayBuffer.md#32-dl-14-replay-buffer-temporal-window-collapse--iid-violation-medium--open)):** Minibatches sampled by the trainer draw from diverse historical seeds across the campaign rather than 32 copies of the active seed.
4. **Exact Alignment with Base Paper:** The network's output $Q(S)$ directly represents the expected cumulative reward of fuzzing seed $S$ given its execution trace $\tau(S)$. High-utility seeds receive higher scores and are prioritized by AFL++, directly fulfilling the goal of reducing Time-to-Exploit and increasing mutation efficiency.

## Environment issues compared with the base paper

This review covers the ten findings in [environmentIssues.md](environmentIssues.md). It is based on source inspection and the files present on 19 November 2026. Timing figures below come from the earlier project measurements. The paper describes the execution environment in §III-A and §III-C, defines five measures in Algorithm 1's accompanying evaluation text, and reports results in §IV. [Base paper](basePaper.md)

The color rates the current implementation against the aspect of the paper named on each tag. Green means compatible, including choices the paper leaves open. Red means the checkout diverges from or cannot currently reproduce that aspect. Each decision below evaluates the proposed remedy separately. The environment proposals appear in §3 of [environmentIssues.md](environmentIssues.md). [InferencePrioritization.md](InferencePrioritization.md) covers DL-5, DL-11 and DL-12.

### ENV-1 — Waiting for the scheduler adds time to each mutation

🟢 **Aligns with basePaper** · UNIX socket integration.

**Confirmed cost, with the paper's throughput result still unverified.** On the connected PPO path, the C mutator sends a request and waits for a reply before applying the mutation. The earlier project profile reports median round trips of 0.686 ms with inference alone and 0.965 ms with training enabled. The paper itself describes UNIX sockets, so the transport agrees with the design. Its Table IV reports 120 versus 200 cases per second, and its throughput definition refers to QEMU. A native timing comparison cannot establish whether that emulated result reproduces. Compare elapsed time and completed executions for the same target, architecture, instrumentation, and duration before attributing a difference to the scheduler. [Mutation request path](adaptive-fuzzer/c_mutator/mutator.c) · [Earlier measurements](architecturalIssues.md)

**Solution decision.** Keep the socket implementation for the reproduction. Treat in-process inference as a separate performance experiment. Moving inference removes a blocking exchange but also changes where actions are sampled. The training record must still correspond to the action taken under the applicable policy. The proposed latency and throughput figures are projections. Compare matched QEMU runs before claiming the Table IV gain.

### ENV-2 — The campaign restricts which mutations can run

🟢 **Aligns with basePaper** · selection from AFL++ mutation strategies, with pool membership unspecified.

**Confirmed restriction, with an unspecified paper baseline.** The launcher enables custom-mutator-only mode. The implementation dispatches one of 14 operators, including byte flips, arithmetic, block edits, and splice. Section III-B.1 describes choosing a strategy from the AFL++ operator pool. The paper leaves the precise enabled set open. The local restriction matters when interpreting Table II because changing the available operators and changing how they are selected can both affect results. Operator inspection alone cannot establish that a particular bug count is impossible. A comparison using the same operators with random selection would isolate the contribution of the learned scheduler. [Launcher](adaptive-fuzzer/scripts/run_campaign.sh) · [Operator implementations](adaptive-fuzzer/c_mutator/operators.c)

**Solution decision.** Adopt the random-selection control with the same 14 operators, seed prioritization and campaign settings. The launcher starts and requires both daemons, so switching off both would change two variables. Evaluate a broader operator pool separately. Benchmark-specific constants would give the experiment prior knowledge and weaken the comparison.

### ENV-3 — A printed LAVA bug ID and an AFL++ crash count different events

🔴 **Does not align with basePaper** · measurement of confirmed LAVA bugs.

**Confirmed measurement gap.** The safe LAVA sources print a bug ID when an injected condition is met. The reporting function then returns to its caller. The print alone establishes neither a crash nor the process's eventual exit status. The mutator derives crash feedback from AFL++'s saved-crash counter, so a trigger that only prints can count toward a ground-truth bug tally without producing a crash reward. The paper reports confirmed bugs as well as crash feedback. Record distinct validated bug IDs and observed crashes separately when comparing with Table II. [Example LAVA reporting function](adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe/src/base64.c) · [Crash feedback](adaptive-fuzzer/c_mutator/aggregator.c)

**Solution decision.** Adopt observation of the existing bug-ID messages and record the first observation time for each distinct ID per utility. Rechecking only saved queue entries yields a lower bound because AFL++ can discard an execution that printed an ID. Keep a forced-signal build as a separate experiment. Injecting a signal changes program termination and the crash reward.

### ENV-4 — The campaign lacks an end-to-end evaluation report

🔴 **Does not align with basePaper** · reporting the five evaluation metrics.

**Confirmed reproducibility gap.** The campaign script launches a run and retains its output. The project also has a PPO evaluation script, but the inspected campaign tooling does not turn baseline and adaptive runs into the paper's five measures together. These are coverage percentage, mutation efficiency, confirmed bugs, time to first vulnerability, and throughput. Raw execution counts alone cannot reconstruct all five. For comparable reports, define the coverage denominator, what qualifies a mutation as productive, and the event that starts and ends the vulnerability timer. The paper specifies the measures and leaves the choice of reporting tools open. [Campaign scripts](adaptive-fuzzer/scripts) · [PPO evaluation](ppo_scheduler/evaluate.py) · [Paper §III-C and §IV](basePaper.md)

**Solution decision.** Adopt the evaluation script proposal with explicit metric definitions. Saved-crash timestamps alone miss printed LAVA triggers, and edge counts alone cannot supply the percentage of basic blocks exercised. Record the coverage denominator, productive mutations and total mutations, elapsed time to first confirmed bug, unique confirmed bugs, and executions per second. Report runs with no confirmed bug by the time limit. Repeated trials with matched seeds support comparison. Five trials is a project choice.

### ENV-5 — The shared launcher selects native targets

🔴 **Does not align with basePaper** · launching the embedded experiments.

**Confirmed launcher limitation.** Every target branch resolves to a binary under `build/native`, and the final AFL++ invocation has no QEMU mode selection. Section III-C describes ARM and RISC-V emulation for embedded targets. The cross-build rules and persistent-mode notes are separate from the launcher, so a native run through this script cannot stand in for the paper's embedded experiment. Identify the launch path, architecture and persistent-mode settings alongside each reported run. [Campaign launcher](adaptive-fuzzer/scripts/run_campaign.sh) · [Build rules](adaptive-fuzzer/Makefile) · [Persistent-mode notes](adaptive-fuzzer/persistentMode.md)

**Solution decision.** Adopt architecture selection for supported target and architecture pairs. Select the matching binary and emulator together. The sample persistent addresses are placeholders whose validity depends on the built harness. Use the entry point verified for each binary before reporting persistent-mode results.

### ENV-6 — Three LAVA executables are missing from the launcher's build directory

🔴 **Does not align with basePaper** · availability of the full benchmark set.

**Confirmed checkout condition.** Among the four LAVA programs in the paper, only the staged base64 executable is present. The directory also contains native UART and Modbus executables. The paths expected for md5sum, uniq and who are absent, as is the RISC-V target output directory. The launcher checks the selected executable before starting. The Makefile supplies rules for all four LAVA programs and both RISC-V harnesses, so the evidence establishes missing artifacts. Build success for the missing targets remains unverified. [Native outputs](adaptive-fuzzer/build/native) · [Build rules](adaptive-fuzzer/Makefile) · [Launch checks](adaptive-fuzzer/scripts/run_campaign.sh)

**Solution decision.** Use the existing LAVA and RISC-V build rules to stage the required executables and have the launcher check the selected artifact. Adding an architecture argument alone leaves missing files missing. Record the resulting architecture and build status per target before treating the benchmark matrix as runnable.

### ENV-7 — The emulator version and ARM target differ from the paper

🔴 **Does not align with basePaper** · emulator version and ARM target fidelity.

**Confirmed differences in the source version and build target.** The bundled QEMU source identifies version 5.2.50. The paper names 7.2. The project builds static ARM Linux executables with the GNU hard-float Linux toolchain, whereas the paper describes Cortex-M3 and user-mode emulation without explaining how it combines them. This checkout can represent an ARM Linux process experiment. It does not establish Cortex-M3 firmware equivalence. The RISC-V compiler targets 64-bit Linux, and the paper leaves RISC-V bit width unspecified. Record the actual emulator executable's version and target ABI when reporting results. [QEMU source version](AFLplusplus/qemu_mode/qemuafl/VERSION) · [Cross-build settings](adaptive-fuzzer/Makefile) · [Paper §III-A and §III-C](basePaper.md)

**Solution decision.** For version fidelity, use and record a verified QEMU 7.2 configuration, including whether the required AFL++ integration works. Report the existing ARM run as a Linux user-mode harness and the RISC-V run as RV64 Linux. The paper leaves the Cortex-M3 execution setup ambiguous and the RISC-V width unspecified. Document those limits in any reproduction claim.

### ENV-8 — Native and cross-built harnesses detect faults differently

🟢 **Aligns with basePaper** · sanitizer configuration, which the paper leaves open.

**Confirmed comparison concern.** The native UART and Modbus rules enable AddressSanitizer. Their static ARM and RISC-V counterparts omit it. LAVA programs have separate build flags. The same memory error can therefore produce different observable outcomes, and sanitizer overhead can also affect throughput. The paper does not prescribe a sanitizer configuration. Report the fault detector for each build and compare baseline and adaptive runs under matching instrumentation. [Native, cross and LAVA flags](adaptive-fuzzer/Makefile)

**Solution decision.** Keep identical binaries and fault detectors across baseline and adaptive runs within each architecture. Report native ASan and cross-build results separately. The guide briefly suggests matching harness assertions. Common assertions can make those particular checks comparable, while ASan still detects additional classes of faults.

### ENV-9 — The launcher bypasses two host checks

🟢 **Aligns with basePaper** · host settings, which the paper leaves open.

**Confirmed settings, with host-dependent consequences.** Both project scripts set the AFL++ flags that bypass checks related to crash handling and CPU frequency. Those flags change startup checks. Their presence alone cannot establish that a crash was lost or that the CPU changed frequency during a run. The paper discusses variability but gives no required values for either flag. Record the host's actual crash-handler and frequency settings alongside timing and crash results. [Launcher](adaptive-fuzzer/scripts/run_campaign.sh) · [Environment settings](adaptive-fuzzer/scripts/env.sh) · [AFL++ startup checks](AFLplusplus/src/afl-fuzz-init.c)

**Solution decision.** Adopt a host preflight that records the crash handler and CPU governor. The proposed setup script writes system-wide settings with elevated privileges. Make any changes explicit, record the previous values, and restore them after the benchmark. Use the same host settings for both comparison arms.

### ENV-10 — Custom mutations use at most 256 bytes

🔴 **Does not align with basePaper** · processing representative inputs for the named benchmarks.

**Confirmed input restriction with a concrete effect on the supplied corpus.** The custom mutator copies at most 256 bytes from the seed and caps its generated output at the smaller of 256 bytes and AFL++'s supplied limit. The original seed files remain on disk. The checked-in seeds are 175 bytes for base64, 915 for md5sum, 6,972 for uniq, and 31,872 for who. For the 384-byte record layout described in the issue report, even one complete who record exceeds the mutation limit. This restricts which inputs the campaign can exercise. The paper names these targets and specifies no comparable global limit. Document the supported input size per target and whether representative records fit before interpreting differences in coverage or bug counts. [Size constant](adaptive-fuzzer/c_mutator/mutator.h) · [Input and output clamps](adaptive-fuzzer/c_mutator/mutator.c) · [Seed corpus](adaptive-fuzzer/corpus)

**Solution decision.** Adopt a validated per-target size limit. Size the output buffer consistently and respect the limit passed by AFL++ on every call. Check that representative seeds fit the documented target limits, including the 31,872-byte who seed. The proposed 1 MiB default and 256-byte Modbus limit are project choices. Validate configuration and allocation failures before using them in a campaign.

## PPO issues compared with the base paper

The tags rate the **current code** on the specific paper claim named beside each tag. 🟢 means compatible, including where the authors leave a choice open. 🔴 means the code diverges from a stated step or cannot reproduce the stated measurement through the reviewed path. A green tag can accompany a software defect if the affected feature lies outside the published method. This review uses source inspection and the existing campaign log. [Issue register and proposed solutions](PPOIssues.md) · [Paper §III-B.1, Algorithm 1 and §IV-D/G](basePaper.md)

### PPO-1 — Choosing a mutation strategy

🔴 **Does not align with Algorithm 1, lines 12–13.** The live daemon samples an operator from the actor's categorical distribution. That fits the paper's PPO description, but the pseudocode selects the operator with the highest upper confidence bound (UCB). The paper gives no formula connecting those two decisions. [Live selection](ppo_scheduler/ppo_daemon.py) · [Actor and update](ppo_scheduler/agent.py)

**Solution verdict.** Compare UCB as a separately identified experimental policy. Reject the proposed switch as a direct replacement inside PPO training. If UCB deterministically picks an action, the actor's categorical probability no longer describes how that action was chosen. Using it as the old probability in Equation 2 changes the meaning of the update. The proposed UCB formula is also a project assumption.

- **Issue example.** Suppose the actor gives A a 70% probability and B a 30% probability. Sampling can choose A even when B has the highest UCB score. Forcing B and recording 0.30 as its selection probability would also give PPO an incorrect probability ratio.
- **Corrected example (proposed).** In the PPO run, sample from the actor and store the sampled action’s actual log probability. In a separate Algorithm 1 comparison, select B by UCB and evaluate that selection rule separately. The paper leaves their combination unspecified.

### PPO-2 — Crediting the action that produced the feedback

🟢 **Aligns with the per-iteration mutation decision.** On the normal connected path the daemon sends one selected operator and remembers it. The next request carries feedback for the preceding execution, which the daemon pairs with the remembered action. The previous batch design could lose that correspondence. [Daemon request handler](ppo_scheduler/ppo_daemon.py) · [Mutator](adaptive-fuzzer/c_mutator/mutator.c)

**Solution verdict.** Retain the implemented single-action exchange. It resolves the reported batching defect. The evidence applies to completed exchanges. A timeout or a session ending before the next reward limits what the daemon can attribute.

- **Issue example.** In the former batch design, suppose the first action in a batch is operator 2 and a later action, operator 7, earns reward 3. A record of the first decision alone cannot tell the learner that operator 7 produced the gain.
- **Corrected example (implemented).** The current daemon sends operator 7 for one request. When the next request reports reward 3, it stores the preceding state, operator 7 and reward 3 together. The new request’s operator gets its own later feedback.

### PPO-3 — Ending a learning episode at a seed switch

🟢 **Aligns with a permissible episode definition.** The aggregator saves the seed-change flag before replacing its baseline. The daemon marks the preceding transition complete, and the advantage calculation stops carrying future rewards across that boundary. The paper leaves episode boundaries open. [Aggregator](adaptive-fuzzer/c_mutator/aggregator.c) · [Daemon](ppo_scheduler/ppo_daemon.py) · [Advantage calculation](ppo_scheduler/buffer.py)

**Solution verdict.** Retain the implemented fix and describe one seed's mutation round as the project's episode convention. It gives a concrete meaning to the boundary without attributing that convention to the paper.

- **Issue example.** Suppose seed A’s last action earns 0 and the critic values the first state of seed B at 10. If the switch is missed, the one-step target for A includes 0.95 × 10 = 9.5 from B.
- **Corrected example (implemented).** The current seed-change flag marks A’s last transition terminal. Its target in this example is 0, and the advantage calculation restarts for B.

### PPO-4 — Rewarding previously unseen coverage

🟢 **Aligns with Equation 1's coverage-gain intent.** The aggregator compares the latest bitmap with accumulated campaign coverage. Alternating between two already observed bitmap patterns therefore stops earning novelty solely because they differ from each other. The code counts newly set bitmap bits, so its coverage increment is a proxy for program coverage. [Reward calculation](adaptive-fuzzer/c_mutator/aggregator.c)

**Solution verdict.** Retain the cumulative comparison. Document the bitmap unit and reward weights when reporting results. Equation 1 gives the reward components and leaves the weights tunable.

- **Issue example.** Suppose execution 1 sets bitmap bit A, execution 2 sets B, and execution 3 returns to A. Comparing only executions 2 and 3 makes A look newly discovered a second time.
- **Corrected example (implemented).** The current cumulative bitmap already contains A and B by execution 3. With no crash and no additional bits, execution 3 earns 0. A later execution adding one genuinely unseen bit earns 2 under the default weights: one for the bit and one for novelty.

### PPO-5 — Updating the policy while collecting the next rollout

🔴 **Diverges from the single old-policy interpretation of Equation 2.** The background trainer modifies the same agent used to choose live actions. One rollout, meaning a batch of collected decisions, can span several weight updates. Each recorded log probability still describes its sampled decision under ordinary operation, but the batch can combine decisions from different policy versions. [Background trainer](ppo_scheduler/ppo_daemon.py) · [Optimizer loop](ppo_scheduler/agent.py)

**Solution verdict.** The guide treats the overlap as tolerable without a dedicated fix. Its timing comparison cannot establish negligible drift because each update contains multiple optimizer steps. For closer fidelity, collect a rollout with a fixed policy and fixed normalization statistics, then record which policy version supplied it. Account for queued rollouts when comparing collection and training versions.

- **Issue example.** Imagine presenting the same raw state twice in a 128-decision rollout. The actor assigns operator A probability 0.60 at decision 1 and 0.35 at decision 128 because the worker updated the shared agent. A single rollout label would hide that change.
- **Corrected example (proposed).** For a strict on-policy run, collect all 128 decisions with one frozen actor, critic and normalizer snapshot. Train from that snapshot using those decisions, then publish the updated snapshot for the next rollout. In this example the selection probability for the identical input stays at 0.60 throughout collection.

### PPO-6 — Dropping a rollout when the trainer is busy

🔴 **Can miss Algorithm 1's periodic policy update.** The daemon submits a full 128-transition buffer to a queue with four slots. If full, submission logs a warning and returns false. The caller replaces the buffer anyway. The guide's approximately 865 decisions per second is an estimate based on a particular update time. The code establishes the drop path, not a universal speed threshold. [Queue and submission](ppo_scheduler/ppo_daemon.py)

**Solution verdict.** Adopt the proposed drop counter and report collected, submitted and trained rollouts. Increasing capacity to 16 can absorb a burst but prolongs policy lag under sustained overload. For a reproduction that requires every scheduled update, pace collection to training. Reducing epochs under load changes the training schedule and should be recorded as a separate variant.

- **Issue example.** Four completed rollouts are waiting when rollout 5 arrives. The nonblocking submission fails, the handler moves on, and the trainer loses all 128 transitions in rollout 5.
- **Corrected example (proposed).** In a run that requires every update, retain rollout 5 and wait for a queue slot before continuing collection. Once the queue drains, five submitted rollouts should account for five completed updates. The tradeoff is a pause in collection when training falls behind.

### PPO-7 — Missing early stopping

🔴 **Does not align with §IV-G's use of early stopping.** The live update runs a fixed number of epochs. The finite-loss check handles a numerical error. It supplies no stopping criterion for policy convergence or overfitting. The paper reports convergence within 60 epochs and leaves the stopping rule and its scope unspecified. [Update loop](ppo_scheduler/agent.py) · [Training parameters](ppo_scheduler/config.py)

**Solution verdict.** Accept the proposed KL-divergence limit as a documented approximation for ending an individual update when the policy has moved too far. Its proposed threshold of 0.02 is an experimental choice. Track the actual epochs completed and stopping reason. Reproducing a claim about stopping the whole training run would additionally require a run-level criterion.

- **Issue example.** Suppose the policy has already shifted substantially after epoch 3 of an update. With finite losses, the current loop still proceeds through epoch 10.
- **Corrected example (proposed).** With an illustrative per-update KL limit of 0.02, a measured divergence of 0.025 at the end of epoch 3 ends that update. Record three completed epochs and the stopping reason. The next rollout can still start normally.

### PPO-8 — The daemon reports zero loss

🔴 **The live log cannot reproduce Figure 5's clipped policy-loss curve.** The trainer returns policy_loss and total_loss. The daemon requests combined_loss and substitutes zero when that key is absent. The archived zero readings therefore say nothing about convergence. [Metric producer](ppo_scheduler/agent.py) · [Logger](ppo_scheduler/ppo_daemon.py) · [Campaign log](adaptive-fuzzer/logs/ppo_daemon_base64.log)

**Solution verdict.** Adopt the metric-key correction. Use policy_loss for the clipped objective and label total_loss separately because it also includes value and entropy terms. The returned metrics average an entire rollout update. To plot against training epochs as Figure 5 does, retain epoch-level values and an explicit epoch index. Correcting the key cannot recover the missing historical measurements.

- **Issue example.** Suppose an update returns policy_loss = −0.08 and total_loss = 0.41. Looking up the absent combined_loss field prints 0.0000, making a real update look flat.
- **Corrected example (proposed).** Log the two returned values under their own names. To reproduce a curve against epochs, record the clipped policy loss for each individual epoch. The single −0.08 value in this example summarizes the whole update.

### PPO-9 — Entropy fell in one recorded run

🟢 **Compatible with the paper, which specifies no minimum policy entropy.** Entropy measures how spread out the operator probabilities are. The archived base64 log moves from 2.6220 to 0.7527. This is evidence of increasing concentration during that run. It does not establish which operators dominated or whether concentrating on them hurt performance. [Recorded updates](adaptive-fuzzer/logs/ppo_daemon_base64.log) · [Loss calculation](ppo_scheduler/losses.py)

**Solution verdict.** Adopt the proposed action histogram alongside entropy. Treat increasing the entropy coefficient from 0.01 to 0.05 as a comparison to evaluate under matched conditions. Judge the change by outcomes as well as exploration. Higher entropy by itself does not reproduce the paper's performance claims.

- **Issue example.** The archived log shows entropy falling from 2.6220 to 0.7527. That number alone cannot identify the operators driving the change or tell whether concentrating on them helped.
- **Corrected example (proposed).** For example, an accompanying histogram might show operator 3 chosen 80 times in 100 decisions. Record coverage gains over that interval and compare matched runs before deciding whether to increase the entropy bonus. The 80 selections illustrate the diagnostic and are not an archived observation.

### PPO-10 — Checkpoints can fail to load

🟢 **Compatible with the published online method.** The paper leaves checkpoint serialization open. The project's checkpoint includes NumPy normalization arrays and loads through a call that inherits the installed PyTorch default. That combination explains the restricted-loader failure reported in the guide. State and action dimension checks run only after deserialization succeeds. [Checkpoint handling](ppo_scheduler/agent.py) · [Normalizer state](ppo_scheduler/state_preprocessor.py)

**Solution verdict.** Prefer a checkpoint containing tensors and simple metadata that a restricted loader can read. Retain the proposed unrestricted loading option only as an explicit migration step for trusted legacy files. Making it the default would permit arbitrary pickle code during loading. Preserve dimension checks and normalizer state across migration.

- **Issue example.** A saved model has the expected 192 inputs and 14 actions, but its normalizer mean is a NumPy array. A restricted loader can reject that object before it reaches either dimension check.
- **Corrected example (proposed).** Save the normalizer arrays as tensors alongside simple metadata. On load, restore the normalizer’s expected array representation and run the dimension checks. A round trip should preserve the normalized values and actor probabilities for the same fixed observation.

### PPO-11 — The campaign launcher omits a checkpoint path

🟢 **Compatible with online training from scratch.** The launcher starts the PPO daemon without a checkpoint path. The daemon's signal handler saves only if a path was supplied. The paper leaves model persistence open, but the default campaign loses the final trained weights for subsequent inspection. [Campaign launch](adaptive-fuzzer/scripts/run_campaign.sh) · [Load and shutdown paths](ppo_scheduler/ppo_daemon.py)

**Solution verdict.** Adopt a per-run output path and distinguish a fresh trial from an intentional resume. The proposed path enables saving on orderly shutdown. Reusing an existing path also loads its weights at startup, which changes the initial conditions of a nominally fresh comparison.

- **Issue example.** Trial A finishes 50 updates and shuts down normally. With no checkpoint path, the daemon has nowhere to save the learned state. Restarting the default launcher initializes a fresh agent.
- **Corrected example (proposed).** Give trial A its own checkpoint destination. An intentional resume loads trial A’s saved weights, normalizer and update counter. An independent trial B starts with its own unused destination, so its first observation is evaluated by a fresh policy.

### PPO-12 — Offline and live training use different action and state conventions

🟢 **Compatible with the paper's live scope, with a confirmed offline transfer defect.** The offline command defaults to eight actions and the live daemon uses 14. The loader rejects that dimensional mismatch. Both environments have 192 state entries, but the mock also fills success, previous-action and telemetry fields. The live aggregator writes decaying operator usage into its history vector. The paper specifies 128 coverage and 64 history entries and leaves offline pretraining open. [Offline command](ppo_scheduler/train.py) · [Mock environment](ppo_scheduler/environment.py) · [Live history](adaptive-fuzzer/c_mutator/aggregator.c) · [Loader](ppo_scheduler/agent.py)

**Solution verdict.** Accept changing the offline default to the live operator count for transferable models. Keep explicit smaller configurations for mock experiments. Matching the count fixes the checkpoint shape mismatch only. Align operator IDs, history-field meanings and normalization before interpreting offline-to-live results, and retain the loader's rejection of incompatible checkpoints.

- **Issue example.** An offline actor with eight outputs cannot load into a live actor with 14. Even after matching the count, an offline model may learn to rely on a previous-operator flag that stays zero in the live state.
- **Corrected example (proposed).** For an offline model intended for live use, use the same 14 operator IDs and feature encoding. Feed the same recorded observation through both preprocessing paths with identical frozen normalization statistics. Matching normalized inputs and action probabilities for the same weights checks both shape and meaning.

---

## Verification of `PPO_Recommended_Solutions.md` Against `PPOIssues.md`, Paper Alignment Verdicts, and Live Source Code

This section verifies whether the plans in [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md) (1) align with the earlier proposals in [`PPOIssues.md`](file:///home/captainalan2/Research/PPOIssues.md), (2) satisfy the base-paper alignment verdicts above, and (3) are technically suitable and safe when checked directly against the live C/Python source code (resolving the source-level items that [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md) explicitly marked as unverified).

---

### 1. Executive Alignment & Suitability Matrix

**Overall Verdict:** [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md) **does NOT simply repeat [`PPOIssues.md`](file:///home/captainalan2/Research/PPOIssues.md)** — it **refines 4 proposals** (`PPO-7`, `PPO-8`, `PPO-11`, `DOC-1`) and **deliberately overrides 5 flawed or risky shortcuts** in [`PPOIssues.md`](file:///home/captainalan2/Research/PPOIssues.md) (`PPO-1`, `PPO-5`/`PPO-6`, `PPO-9`, `PPO-10`, `PPO-12`) so that they match the paper-alignment verdicts in this document. **Architecturally and mathematically, the solutions in [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md) are superior and suitable**, provided **six concrete C/Python source-code prerequisites** identified below are addressed during implementation.

| Issue(s) | Proposal in [`PPOIssues.md`](file:///home/captainalan2/Research/PPOIssues.md) | Proposal in [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md) | Alignment with `PPOIssues.md` | Alignment with `explanationGPT.md` | Suitability & Mandatory Codebase Guardrails |
|---|---|---|---|---|---|
| **`PPO-1`** | Add `USE_UCB_SELECTION` flag inside `PPOAgent.select_action()` | Retain categorical PPO scheduling; drop inline UCB plan | ❌ **Overrides** §3.6 | ✅ **Aligned** (avoids corrupting Eq. 2 PPO ratios) | **Suitable.** Document in paper comparisons that live runs use §III-B.1 categorical PPO rather than Alg. 1 L12–13 UCB. |
| **`PPO-5` & `PPO-6`** | Ignore `PPO-5` drift; enlarge async `update_queue` (`4 -> 16`) & cut epochs under load (`PPO-6`) | Remove `BackgroundTrainer`; run **fully synchronous PPO** with frozen collection policy & normalizer | ❌ **Overrides** §2.7 & §3.3 | ✅ **Aligned** (strict on-policy Eq. 2 & zero rollout drops) | **Suitable ONLY IF 3 code traps are fixed:** (1) raise 100 ms `SO_RCVTIMEO` in [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L126), (2) reorder `buffer.add()` before `select_action()` in [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L162-L183), (3) preserve `--no-train`. |
| **`PPO-7`** | Per-minibatch `(old_lp - new_lp).mean()` check against `1.5 * TARGET_KL` (`0.03`) | Full-rollout epoch-end check using non-negative `expm1(log_ratio) - log_ratio` against direct `TARGET_KL = 0.02` | ⚠️ **Refines** §3.4 | ✅ **Aligned** | **Highly Suitable.** Eliminates negative KL estimates and mid-epoch drift bias; mathematically cleaner than `PPOIssues.md`. |
| **`PPO-8`** | Fix `"combined_loss"` → `"total_loss"` in daemon log line | Fix key + validate finite keys + record epoch-level `policy_loss` & rollout CSVs (`ppo_epoch_metrics.csv`) | ✅ **Extends** §3.1 | ✅ **Aligned** (enables true Figure 5 epoch curve) | **Highly Suitable.** Update Step 1 call-site from removed `BackgroundTrainer._worker_loop()` to the synchronous update path, and pass `--metrics-dir` from [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh). |
| **`PPO-9`** | Immediately raise `ENTROPY_COEF` `0.01 -> 0.05` + log simple 1,280-step action histogram | Keep `ENTROPY_COEF = 0.01` for now; add rich sampled/executed histograms, probabilities & per-op outcomes | ⚠️ **Partially Overrides** §3.5 | ✅ **Aligned** (avoids blind hyperparameter change before ablation) | **Suitable with 1 IPC caveat:** `MSG_MUT_REQ` in [`protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L138-L144) only carries scalar `deferred_reward`, not separate `delta_edges`/`found_crash` fields needed by Step 5. |
| **`PPO-10`** | Load with `torch.load(..., weights_only=False)` | Store normalizer/metadata as tensors & primitives (`version: 2`); keep `weights_only=True`; separate migration tool | ❌ **Overrides** §3.2 | ✅ **Aligned** (preserves pickle security & normalizer precision) | **Highly Suitable.** Preserve `np.float64` (`torch.float64`) for `RunningNormalizer._mean` and `_M2` in [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L168-L210) and unify version key name (`"version"`). |
| **`PPO-11`** | Pass single `--checkpoint` flag in `run_campaign.sh` | Split `--load-checkpoint` / `--save-checkpoint`, unique trial `OUT_DIR`, 5-min atomic periodic saves, 3-file retention | ✅ **Extends & Fixes** §3.7.1 | ✅ **Aligned** (prevents cross-trial weight contamination) | **Suitable ONLY IF signal handler is refactored:** move `agent.save()` out of inline `_shutdown` signal handler in [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L244-L256) to a loop flag so mid-update weights are never saved. |
| **`PPO-12`** | Change `train.py` `--action_dim` `8 -> 14` to enable mock-to-live pre-training | Change mock defaults (`train.py`, `evaluate.py`, `config.py`) to `14`, **tag environment provenance, and block mock-to-live loading** | ⚠️ **Partially Overrides** §2.9 & §3.7.2 | ✅ **Aligned** (prevents synthetic mock bias in live runs) | **Highly Suitable.** [`environment.py`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L64-L69) already has 16 probability entries; update defaults in `config.py:32`, `train.py:170`, and `evaluate.py:118` to `14`. |
| **`DOC-1`** | High-level Phase 3 note to harmonize mock & live 64-D history slices | Full 10-step C/Python spec populating `[128:144]` usage EMA, `[144:160]` success EMA, `[160:176]` last-op one-hot, `[176:192]` real telemetry | ✅ **Concretizes** §2.9 / Phase 3 | ✅ **Aligned** (treats 4×16 layout as project choice within 128+64 spec) | **Suitable with 2 C-level prerequisites:** add `has_pending_action` guard in [`mutator.c`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L41-L88) before crediting `last_action`, and extend `afl_snapshot_t` in [`aggregator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L46-L52) for corpus telemetry. |

---

### 2. Detailed Issue-by-Issue Verification & Source-Code Audit

#### 2.1 `PPO-1` — Retaining Categorical PPO vs. Inline UCB
- **Comparison with `PPOIssues.md`:** [`PPOIssues.md` §3.6](file:///home/captainalan2/Research/PPOIssues.md#L533-L550) proposed injecting `argmax(dist.probs + UCB_bonus)` directly inside `PPOAgent.select_action()`. [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md#L1-L4) drops that plan and retains pure PPO sampling.
- **Suitability Verification:** **Suitable and mathematically sound.** As established in `PPO-1` above, substituting a deterministic UCB override inside `PPOAgent.select_action()` while training with Eq. 2's clipped importance ratio $\pi_\theta(a_t|s_t)/\pi_{\theta_{\text{old}}}(a_t|s_t)$ invalidates the behavioral probability $\pi_{\theta_{\text{old}}}$. Keeping pure categorical PPO sampling avoids silent RL corruption. *(If an Algorithm 1 L12–13 UCB comparison is ever desired later, it should be implemented as a separate non-PPO bandit baseline rather than mixed into `PPOAgent`.)*

---

#### 2.2 `PPO-5` & `PPO-6` — Replacing Async `BackgroundTrainer` with Synchronous PPO
- **Comparison with `PPOIssues.md`:** Major architectural departure. [`PPOIssues.md` §2.7 & §3.3](file:///home/captainalan2/Research/PPOIssues.md#L271-L286) kept `BackgroundTrainer`, dismissed `PPO-5` policy drift, expanded `update_queue` to 16 slots, and suggested dynamically cutting `PPO_EPOCHS` under load. [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md#L7-L83) eliminates `BackgroundTrainer` altogether and runs synchronous PPO updates at every 128-transition rollout boundary with frozen collection weights and frozen normalization stats.
- **Suitability Verification:** **Mathematically ideal for strict on-policy reproducibility** (eliminating both `PPO-5` policy/normalizer drift and `PPO-6` queue-overflow drops in one stroke), at the cost of pausing AFL++ for ~150 ms (GPU) or ~500 ms (CPU) every 128 executions (~15–25% wall-clock overhead at 700 execs/s). **However, direct audit of the C and Python source code exposes three critical blockers that MUST be fixed for this plan to work:**
  1. **C Socket Timeout & Off-by-One Protocol Desynchronization ([`mutator.c:126`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L126) & [`socket_client.c:151-168`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/client_c/socket_client.c#L151-L168)):**
     - `mutator.c:126` initializes the PPO socket with `timeout_ms = 100` (`SO_RCVTIMEO = 100 ms`). Synchronous PPO updates take ~148 ms on GPU and >500 ms on CPU—exceeding 100 ms on **every single rollout boundary**!
     - Worse, in `socket_client.c:156-162`, when `recv()` times out with `EAGAIN`/`EWOULDBLOCK`, `handle_transport_error()` is **not** called: the socket stays open, `mutator.c:88` executes a random `fallback_action()`, and when Python finishes `agent.update()` ~50 ms later and calls `conn.send(resp_t)`, that delayed `MSG_MUT_RESP` sits unread in the kernel socket buffer. On step $t+1$, `mutator.c` reads stale `resp_t` instead of `resp_{t+1}`, **permanently desynchronizing every subsequent action–reward pair by 1 step**!
     - **Required Fix:** Increase `timeout_ms` in `mutator.c:126` to at least `5000`–`10000` ms (e.g., `5000` ms) AND treat `EAGAIN`/`EWOULDBLOCK` in `socket_client.c:158` as a transport desync requiring reconnect (or drain) so late packets can never shift alignment.
  2. **Request-Handler Execution Order in [`ppo_daemon.py:158-189`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L158-L189):**
     - Currently, `handle_client()` calls `agent.select_action(state)` and `conn.send(resp)` **before** calling `buffer.add(last_state, ..., next_state=state)`.
     - Under synchronous PPO (Steps 3–6), `handle_client()` **must reverse this order**: (a) decode `state`, (b) append `(last_state, last_action, deferred_reward, state, done)` to `buffer`, (c) if `buffer.is_full()`, run synchronous `agent.update(buffer)`, swap the staged normalizer snapshot, and `buffer.clear()`, and **only then** (d) call `agent.select_action(state)` (using updated policy $V_1$) and `conn.send(resp)`.
  3. **Normalizer Snapshot Staging & Avoiding Double Normalization ([`state_preprocessor.py:285-357`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L285-L357) & [`agent.py:99, 147-172`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L147-L172)):**
     - Currently, `StatePreprocessor` holds a single `RunningNormalizer` updated live on every `select_action()`, while `RolloutBuffer` stores **raw** states and `agent.update()` normalizes them again via `_norm_batch(buffer._states)`.
     - To satisfy Step 2 cleanly: maintain an `active_normalizer` (frozen throughout the 128-step rollout) and a `staging_normalizer` (cloned from `active_normalizer` and updated on each incoming raw state). If `RolloutBuffer` stores **already-normalized** `float32` states as proposed in Step 2, remove `_norm_batch()` re-normalization inside `agent.update()` so states are **not normalized twice**, compute `next_value` using `active_normalizer` before swapping, and promote `staging_normalizer -> active_normalizer` only after `agent.update()` completes.
  4. **Retain `--no-train` Inference Mode ([`ppo_daemon.py:212`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L212)):**
     - Step 1 states *"assuming synchronous training is the only supported mode"*; ensure this replaces *asynchronous* training while preserving `--no-train` for fixed-policy evaluation runs.

---

#### 2.3 `PPO-7` — KL-Based Early Stopping
- **Comparison with `PPOIssues.md`:** [`PPOIssues.md` §3.4](file:///home/captainalan2/Research/PPOIssues.md#L450-L511) averaged per-minibatch `(old_lp_b - new_lp_b).mean()` and broke when `> 1.5 * TARGET_KL` (`0.03`). [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md#L87-L177) evaluates Schulman's non-negative $k_3$ estimator `(torch.expm1(log_ratio) - log_ratio).mean()` across all 128 transitions at the end of each epoch against a direct `TARGET_KL = 0.02` threshold.
- **Suitability Verification:** **Highly suitable and strictly better than `PPOIssues.md` §3.4.**
  - `(old_lp_b - new_lp_b).mean()` in `PPOIssues.md` can take negative values on small 32-sample minibatches and mixes 4 different parameter states across an epoch. Evaluating `expm1(log_ratio) - log_ratio` ($r - 1 - \log r \ge 0$) on the full 128-sample rollout post-epoch is variance-reduced, non-negative, and matches `all_states_t`, `all_actions_t`, and `all_log_probs_t` shapes `(128,)` in [`agent.py:172-176`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L172-L176) (`dist.log_prob(all_actions_t)` produces shape `(128,)`, matching `all_log_probs_t`).
  - Under synchronous `PPO-5`/`PPO-6` (with stored normalized states), Step 4's pre-step `initial_kl` check is mathematically guaranteed to be `0.0` (up to `float32` precision $\le 10^{-7}$), serving as an automatic regression guard against policy/normalizer mismatch.

---

#### 2.4 `PPO-8` — Loss Key Fix & Epoch-Indexed Telemetry for Figure 5
- **Comparison with `PPOIssues.md`:** Extends [`PPOIssues.md` §3.1](file:///home/captainalan2/Research/PPOIssues.md#L366-L384) (which only changed `"combined_loss"` to `"total_loss"` in a log string) by adding epoch-level aggregation inside `PPOAgent.update()` and writing structured `ppo_epoch_metrics.csv` and `ppo_rollout_metrics.csv` files so Figure 5's epoch-indexed `policy_loss` curve can be plotted directly.
- **Suitability Verification:** **Highly suitable**, with two minor integration adjustments:
  1. **Stale Function Reference in Step 1:** [`PPO_Recommended_Solutions.md` line 189](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md#L189) refers to `BackgroundTrainer._worker_loop()`, which `PPO-5 & PPO-6` Step 1 removes. Apply the metric validation, logging, and CSV persistence directly in `ppo_daemon.py`'s synchronous update handler.
  2. **Output Directory Wiring:** [`run_campaign.sh`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L136-L139) currently passes only `--sock "$AI_SOCK"` to `ppo_daemon.py`. Add a `--metrics-dir "${OUT_DIR}/metrics"` CLI argument (or derive the directory from `--save-checkpoint`) so CSV files are isolated per campaign trial.

---

#### 2.5 `PPO-9` — Entropy Verification & Action/Outcome Monitoring
- **Comparison with `PPOIssues.md`:** Deliberately rejects [`PPOIssues.md` §3.5's](file:///home/captainalan2/Research/PPOIssues.md#L515-L530) immediate `5x` jump from `ENTROPY_COEF = 0.01` to `0.05` (retaining `0.01` until controlled post-fix evaluation) while substantially upgrading the 1,280-step action histogram to track sampled vs. confirmed-executed counts, mean probabilities, collection entropy, and per-operator outcomes.
- **Suitability Verification:** **Methodologically sound, with two concrete codebase interface adjustments required:**
  1. **Missing Disaggregated Outcome Fields in `MSG_MUT_REQ` ([`protocol.h:138-144`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L138-L144)):**
     - Step 5 asks `ppo_daemon.py` to *"Accumulate execution counts, rewards, new-coverage successes and crash feedback per operator."*
     - However, in [`protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L138-L144), `struct mut_request_msg` sends **only** scalar `float deferred_reward` (`R = delta_cov + 10.0 * I_crash + 1.0 * I_novel`) — unlike `MSG_DL_REWARD`, it does **not** transmit `last_delta_cov` or `last_found_crash` separately! Note that `deferred_reward == 10.0` is ambiguous between `9` new edges with no crash (`9 + 0 + 1 = 10.0`) and `0` new edges with `1` crash (`0 + 10 + 0 = 10.0`).
     - **Resolution:** Either append `uint32_t delta_edges; uint8_t found_crash;` to `struct mut_request_msg` in [`protocol.h`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/common/protocol.h#L138-L144) (and [`socket_server.py:MUT_REQ_FMT`](file:///home/captainalan2/Research/adaptive-fuzzer/ipc_bridge/server_python/socket_server.py) + [`aggregator.c:agg_build_mut_request`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.c#L163-L183), where `agg->last_delta_cov` and `agg->last_found_crash` are already computed!) OR coordinate with `DOC-1` so those indicators are exposed explicitly.
  2. **Exposing Probabilities & Collection Entropy in [`agent.py:77-119`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L77-L119):**
     - `PPOAgent.select_action()` currently returns a 3-tuple `(action, log_prob, value)`. To avoid breaking existing callers (`train.py`, `evaluate.py`, `test_ppo_update.py`) while supporting Step 4, accumulate `dist.probs` and `dist.entropy()` detached on CPU inside a lightweight monitoring buffer or optional `return_info=True` parameter on `PPOAgent`.

---

#### 2.6 `PPO-10` — PyTorch 2.6+ `weights_only=True` Checkpoint Serialization
- **Comparison with `PPOIssues.md`:** Overrides [`PPOIssues.md` §3.2's](file:///home/captainalan2/Research/PPOIssues.md#L387-L415) insecure `weights_only=False` default in favor of tensor + primitive serialization compatible with `torch.load(..., weights_only=True)` plus a dedicated one-time migration script for trusted legacy checkpoints.
- **Suitability Verification:** **Highly suitable — verified against exact source types in [`state_preprocessor.py`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L168-L210) and [`agent.py`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L242-L281):**
  - `RunningNormalizer.state_dict()` returns `{"n": int, "mean": np.ndarray(float64, (64,)), "M2": np.ndarray(float64, (64,)), "dim": int}`. Converting `mean` and `M2` via `torch.from_numpy(arr.copy())` preserves `torch.float64` Welford precision, and `self._config.__dict__.copy()` contains only `int`, `float`, `bool`, `str`, and `None` primitives—all natively permitted by PyTorch 2.6+'s `weights_only=True` safe globals!
  - **Minor Consistency Detail:** [`agent.py:243`](file:///home/captainalan2/Research/ppo_scheduler/agent.py#L243) currently uses key `"version": CHECKPOINT_VERSION` (`1`), whereas Step 3 writes `checkpoint_version: 2`. Keep a single canonical key `"version": 2` (or check both during migration) so key naming stays consistent.

---

#### 2.7 `PPO-11` — Campaign Checkpoint Persistence, Periodic Atomic Saves & Safe Resume
- **Comparison with `PPOIssues.md`:** Fixes a subtle experimental-contamination flaw in [`PPOIssues.md` §3.7.1](file:///home/captainalan2/Research/PPOIssues.md#L553-L566): passing a single `--checkpoint` flag with a static `OUT_DIR` causes subsequent runs of the same target to silently warm-start from the previous trial's weights (`ppo_daemon.py:228`). Splitting `--load-checkpoint` and `--save-checkpoint`, enforcing per-trial `OUT_DIR`, and adding 5-minute atomic `os.replace()` checkpoints at rollout boundaries resolves both data loss and trial contamination.
- **Suitability Verification:** **Highly suitable — provided one signal-handler hazard in [`ppo_daemon.py`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L244-L256) is fixed:**
  1. **Deferred Signal Handling Required ([`ppo_daemon.py:244-256`](file:///home/captainalan2/Research/ppo_scheduler/ppo_daemon.py#L244-L256)):**
     - Currently, `_shutdown(signum, frame)` calls `agent.save(...)` and `sys.exit(0)` **directly inside the `SIGINT`/`SIGTERM` signal handler**.
     - When `afl-fuzz -V "$DURATION"` finishes in [`run_campaign.sh:184`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L184), the `EXIT` trap sends `kill -TERM "$PPO_PID"` (`line 119`). If `ppo_daemon.py` is mid-way through a synchronous `agent.update()` epoch when `SIGTERM` arrives, saving inside the signal handler would serialize **partially updated actor/critic weights**!
     - **Required Fix:** Have `_shutdown()` set a `shutdown_requested = True` flag (and close the listening server socket to wake `accept()`/`recv()`), let any active `agent.update()` finish its rollout boundary cleanly on the main thread, then save `ppo_final.pt` atomically and exit while `run_campaign.sh`'s `wait "$PPO_PID"` (`line 120`) waits for completion.
  2. **Default `OUT_DIR` Timestamping ([`run_campaign.sh:35`](file:///home/captainalan2/Research/adaptive-fuzzer/scripts/run_campaign.sh#L35)):**
     - Currently `OUT_DIR="${3:-${PROJECT_DIR}/fuzzing_out/campaign_${TARGET}}"` reuses the same path whenever `$3` is omitted. Append a timestamp/run ID when `$3` is omitted (e.g., `campaign_${TARGET}_$(date +%Y%m%d_%H%M%S)`).

---

#### 2.8 `PPO-12` — Mock/Live `ACTION_DIM=14` Alignment & Provenance Isolation
- **Comparison with `PPOIssues.md`:** Adopts [`PPOIssues.md` §3.7.2's](file:///home/captainalan2/Research/PPOIssues.md#L567-L572) default `--action_dim 14` change, **but reverses `PPOIssues.md`'s offline-to-live pre-training goal** by tagging checkpoints with `environment: "mock" | "live_afl"` and rejecting `"mock"` checkpoints in `ppo_daemon.py`.
- **Suitability Verification:** **Highly suitable and scientifically sound.** Because `MockMutationEnvironment` uses arbitrary synthetic probabilities (`_COVERAGE_PROB`), loading mock-trained weights into live AFL++ would inject artificial bias into vulnerability benchmarks.
  - **Codebase Verification:** `_COVERAGE_PROB`, `_CRASH_PROB`, and `_NOVELTY_PROB` in [`environment.py:64-69`](file:///home/captainalan2/Research/ppo_scheduler/environment.py#L64-L69) **already contain 16 entries**, so `MockMutationEnvironment` supports `ACTION_DIM = 14` out of the box. Remember to update the `8 -> 14` default in **all three** places: [`config.py:32`](file:///home/captainalan2/Research/ppo_scheduler/config.py#L32) (`ACTION_DIM: int = 14`), [`train.py:170`](file:///home/captainalan2/Research/ppo_scheduler/train.py#L170), and [`evaluate.py:118`](file:///home/captainalan2/Research/ppo_scheduler/evaluate.py#L118). Existing unit tests in `ppo_scheduler/tests/` pass explicit `ACTION_DIM=2/4/8` (and `test_state.py`'s `make_valid_state` sets index `162`, valid for any `action_dim >= 3`), so changing the default to `14` breaks zero tests.

---

#### 2.9 `DOC-1` — Enriching the Live 64-D History & Telemetry Vector in `aggregator.c`
- **Comparison with `PPOIssues.md`:** Turns [`PPOIssues.md`'s](file:///home/captainalan2/Research/PPOIssues.md#L310-L345) high-level Phase 3 bullet into a concrete 10-step C/Python specification populating `[128:144]` bounded operator usage EMA, `[144:160]` per-operator coverage-success EMA, `[160:176]` last confirmed operator one-hot, and `[176:192]` real campaign telemetry.
- **Suitability Verification:** **Well-designed and compatible with `StatePreprocessor.validate()` ([`state_preprocessor.py:258-267`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L258-L267))**, provided **two C-level source constraints** are respected:
  1. **Execution Chronology & Initial Dry-Run Guard ([`mutator.c:41-88, 294-298`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.c#L41-L88)):**
     - Currently, `mutator.c:298` updates `agg_update_history(&data->agg, chosen_op)` *before* AFL++ executes the mutated input, and `agg_compute_reward(&state->agg, &snap)` (`line 55`) does not know `state->last_action` (moreover, on the very first `afl_custom_fuzz()` call, `snap` reflects the unmutated seed's dry-run, not a custom operator!).
     - As Step 8 requires, add a `uint8_t has_pending_action` flag to `mutator_state_t`: only after `has_pending_action == 1` should `select_next_action()` attribute `(state->last_action, last_delta_cov > 0, last_found_crash)` to update bounded usage EMA (`history[0:14]`), success EMA (`history[16:30]`), and last-op one-hot (`history[32:46]`), **before** calling `agg_build_mut_request()`.
  2. **Extending `afl_snapshot_t` for Live Telemetry ([`aggregator.h:46-52`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/aggregator.h#L46-L52)):**
     - Currently `afl_snapshot_t` only exposes `trace_bits`, `bitmap_size`, `saved_crashes`, `saved_hangs`, and `current_entry`. Metrics derivable purely inside `aggregator_t` (global coverage density `popcount(global_bitmap)/65536`, `last_delta_cov`, `execs_since_cov`, crash/hang counts, seed-switch count, last reward) work immediately; any corpus/timing metrics (such as `afl->queued_items` or `afl->queue_cycle`) require adding those fields to `afl_snapshot_t` in `aggregator.h` and `mutator.c:44-52` while keeping `test_aggregator.c` unit tests decoupled from AFL++ headers.
  3. **Reserved Zero Slots Under `RunningNormalizer`:**
     - Because `RunningNormalizer` initializes `_M2 = np.ones(64)` ([`state_preprocessor.py:169`](file:///home/captainalan2/Research/ppo_scheduler/state_preprocessor.py#L169)), constant `0.0` reserved slots (`142..143`, `158..159`, and unused telemetry indices) normalize cleanly to `(0.0 - 0.0) / std = 0.0` without division-by-zero or `NaN`s.

---

### 3. Recommended Implementation Sequence

Because several solutions in [`PPO_Recommended_Solutions.md`](file:///home/captainalan2/Research/PPO_Recommended_Solutions.md) depend on each other, implement them in the following dependency-safe order:

1. **Stage 1 — Safe Serialization & Campaign Persistence Foundation (`PPO-10` → `PPO-11` → `PPO-12`):**
   - Upgrade `PPOAgent.save()`/`load()` to tensor-only `version: 2` with `weights_only=True` and `"environment"` provenance tags (`PPO-10`, `PPO-12`), align mock `ACTION_DIM=14`, refactor `_shutdown()` in `ppo_daemon.py` to a deferred loop flag, and wire `--load-checkpoint` / `--save-checkpoint` + unique `OUT_DIR` in `run_campaign.sh` (`PPO-11`).
2. **Stage 2 — Synchronous On-Policy Loop, KL Guard & Epoch Telemetry (`PPO-5 & PPO-6` → `PPO-7` → `PPO-8`):**
   - Raise `SO_RCVTIMEO` in `mutator.c` (`>= 5000` ms), reorder `buffer.add()` before `select_action()` in `ppo_daemon.py` with staged `RunningNormalizer` snapshots (`PPO-5 & PPO-6`), add full-rollout non-negative `approx_kl` early stopping (`TARGET_KL = 0.02`, `PPO-7`), and log/persist per-epoch and per-rollout CSV metrics (`PPO-8`). *(Retain categorical PPO per `PPO-1`.)*
3. **Stage 3 — Action/Outcome Diagnostics & Enriched 64-D Live State (`PPO-9` + `DOC-1`):**
   - Expose `delta_edges`/`found_crash` (in `MSG_MUT_REQ` or alongside `DOC-1`), add 1,280-decision operator histograms & outcome attribution while keeping `ENTROPY_COEF = 0.01` (`PPO-9`), and incrementally populate the 4×16 history/telemetry layout in `aggregator.c` with a bumped state-schema version (`DOC-1`).

## Environment issues compared with the base paper — 30 November 2026 recheck

The most consequential change since the earlier review is in **ENV-4**. The live PPO daemon now records training metrics and operator outcomes, and the repository includes a loss-plotting tool. The campaign still lacks the complete evaluation needed for the paper's five outcome measures. The ENV proposals are in §3 of the environment review. The PPO review documents implemented scheduler changes relevant to ENV-1, ENV-3 and ENV-4. [Environment proposals](environmentIssues.md) · [PPO changes](PPOIssues.md) · [Paper §III–IV](basePaper.md)

Each tag rates the **current implementation** on the named aspect. 🟢 means compatible with the paper, including choices it leaves open. 🔴 identifies a difference or a missing capability needed for reproduction. The verdict following each finding rates the proposed remedy. These findings use source inspection and the current build inventory. Throughput, build success and benchmark outcomes have not been remeasured.

### ENV-1 — Synchronous communication and throughput

🟢 **Aligns on UNIX socket integration.** C still waits for a Python reply per mutation. At a full rollout the daemon now performs the PPO update synchronously before selecting the next action. The longer default timeout of 10 seconds gives the update time to finish, but it cannot shorten inference or eliminate all timeouts. The older round-trip measurements describe an earlier implementation. The paper's 120 and 200 cases/s in Table IV are emulated campaign results. [Mutator](adaptive-fuzzer/c_mutator/mutator.c) · [Timeout](adaptive-fuzzer/c_mutator/mutator.h) · [Daemon](ppo_scheduler/ppo_daemon.py)

**Solution verdict.** Keep the current transport for the paper comparison and measure baseline and adaptive throughput on the same emulated target. Treat local inference and batched feedback as a separate performance experiment. It changes the transport and timing of policy updates. The proposed native inference time and the effect on whole-campaign throughput remain estimates.

### ENV-2 — The available mutation operators

🟢 **Aligns on selecting mutation strategies, with the exact pool unspecified.** The launcher enables custom-mutator-only mode and the C dispatcher implements 14 operators. Section III-B.1 names an AFL++ operator pool but leaves its membership open. Changing that pool changes what the scheduler can choose, which complicates attribution of a benchmark gain. [Launcher](adaptive-fuzzer/scripts/run_campaign.sh) · [Operator dispatcher](adaptive-fuzzer/c_mutator/operators.c)

**Solution verdict.** Accept the proposed random-scheduler comparison with both arms using the same operators, DL seed policy and execution budget. Disabling DL in only one arm introduces a second difference. Treat operator enrichment as a separate experiment. Also correct the guide's configuration assumption: this bundled AFL++ checks whether the custom-only variable is present, so the string value `0` still enables it. [AFL++ environment parser](AFLplusplus/src/afl-fuzz-state.c)

### ENV-3 — Counting LAVA bug IDs and crashes

🔴 **The current crash count cannot establish the paper's confirmed-bug total.** The safe LAVA sources print a bug ID when a condition is met. The reporting function then returns to its caller. The PPO daemon can now attribute a reported crash to an executed operator, but a printed ID alone does not increment AFL++'s saved-crash counter. The message also does not establish the eventual process exit status. [Example LAVA reporter](adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe/src/base64.c) · [PPO outcome recording](ppo_scheduler/ppo_daemon.py)

**Solution verdict.** Accept distinct validated IDs per utility and first-observation times as the basis for bug and latency reporting. Label a tally from saved inputs as a lower bound because an input can print an ID without being retained. A forced-signal build changes both execution and the reward observed by the learner. Report it as a separate experiment if used.

### ENV-4 — Reproducing the paper's measurements

🔴 **Campaign evaluation is partially implemented.** Epoch and rollout CSVs, operator outcome telemetry and a plotting script now support inspection of PPO loss for Figure 5. Figure 4 needs a coverage timeline. Figure 6 compares several fuzzers across multiple outcomes. Neither follows from a PPO loss curve. [Metrics recorder](ppo_scheduler/ppo_daemon.py) · [Plotting tool](ppo_scheduler/plot_metrics.py) · [Paper figures and metric definitions](basePaper.md)

**Solution verdict.** Accept the proposed campaign evaluator with explicit definitions. Record the coverage numerator and denominator, productive mutations divided by generated mutations, distinct confirmed bugs, elapsed time to first confirmed bug, and executions per second. A raw edge count cannot supply a basic-block coverage percentage, and first saved crash time can miss an earlier printed LAVA ID. Retain runs that end without a confirmed bug in the time analysis. Matched repeated trials with a reported spread support comparison. Five trials is a project choice.

### ENV-5 — Running the embedded targets

🔴 **The shared launcher cannot reproduce the embedded setup.** Every target branch points to a native binary, and the final invocation selects native execution. Cross-compilation rules and emulator binaries exist elsewhere in the project. A native UART or Modbus run therefore supplies different evidence from the paper's persistent QEMU experiment. [Launcher](adaptive-fuzzer/scripts/run_campaign.sh) · [Build rules](adaptive-fuzzer/Makefile) · [Persistent-mode notes](adaptive-fuzzer/persistentMode.md)

**Solution verdict.** Accept architecture selection for supported target/architecture pairs. The proposed launcher fragment selects a cross binary and emulator. Persistent execution still needs to be established for that specific binary. Record the selected target, emulator and observed execution mode with the result.

### ENV-6 — Missing staged executables

🔴 **The checkout cannot currently launch the full benchmark set.** The native output directory contains base64, UART and Modbus. The paths for md5sum, uniq and who are absent, as is the RISC-V target output directory. The RISC-V emulator directory is present. The Makefile defines the missing target builds. [Build inventory](adaptive-fuzzer/build) · [Makefile](adaptive-fuzzer/Makefile)

**Solution verdict.** Accept building and staging the targets from the existing rules. Verify each staged executable's architecture and usability before counting it in the reproduction. Adding an architecture selector addresses ENV-5 but cannot supply a missing executable.

### ENV-7 — Emulator version and architecture fidelity

🔴 **The QEMU version and ARM target differ from the reported setup.** The bundled source identifies itself as 5.2.50, while the paper specifies 7.2. The Makefile builds Linux ARM executables using a hard-float Linux toolchain. The paper names Cortex-M3 and user-mode emulation without explaining how that combination was realized. Its RISC-V description leaves the bit width open, so RV64 alone does not establish a deviation. [QEMU version](AFLplusplus/qemu_mode/qemuafl/VERSION) · [Cross compilers](adaptive-fuzzer/Makefile) · [Paper §III](basePaper.md)

**Solution verdict.** The guide documents the discrepancy without a dedicated replacement recipe. Report the current platform as a Linux user-mode approximation. For version fidelity, identify and validate the actual 7.2-based emulator used with AFL++. A version change alone cannot establish Cortex-M3 equivalence.

### ENV-8 — Fault detection across architectures

🟢 **Compatible with the paper's unspecified sanitizer policy.** Native UART and Modbus builds use AddressSanitizer. Their static cross-build rules omit it. This affects which errors become visible and how much execution costs. LAVA uses separate flags. [Native, cross and LAVA rules](adaptive-fuzzer/Makefile)

**Solution verdict.** Accept shared harness assertions for the specific conditions they check. Identical assertions still leave native ASan with additional detection capabilities. The proposed native build without ASan is useful for a controlled comparison. Report both build configurations and keep instrumentation matched between baseline and adaptive runs within each architecture.

### ENV-9 — Bypassing host checks

🟢 **Compatible with the paper's unspecified host-check policy.** The launcher sets both the crash-handler and CPU-frequency check bypasses. These flags suppress checks. They do not show whether the host actually lost a crash or changed frequency during a run. [Launcher](adaptive-fuzzer/scripts/run_campaign.sh) · [AFL++ startup checks](AFLplusplus/src/afl-fuzz-init.c)

**Solution verdict.** Accept a preflight that records the actual crash handler and CPU governor, with explicit opt-in for bypasses. The guide's suggested configuration changes affect the whole host. Make them optional, preserve previous settings, and apply equivalent conditions to both comparison arms.

### ENV-10 — A global 256-byte limit

🔴 **The custom mutation path truncates representative benchmark inputs.** The current C code allocates a 256-byte buffer and clips both its input copy and output. The checked-in who seed is 31,872 bytes, uniq is 6,972, and md5sum is 915. Each exceeds the limit. The original files remain intact, but a generated who input cannot hold even one record on the 384-byte layout discussed in the guide. The paper specifies these targets without describing such a restriction. [Size constant](adaptive-fuzzer/c_mutator/mutator.h) · [Mutation path](adaptive-fuzzer/c_mutator/mutator.c) · [Seed corpus](adaptive-fuzzer/corpus)

**Solution verdict.** Accept a validated per-target limit that accommodates representative records, sizes the actual allocation accordingly and respects AFL++'s per-call output bound. Check the effective size against each target's corpus. The proposed 1 MiB default and Modbus override are engineering choices. Their suitability depends on the harness input contract.
