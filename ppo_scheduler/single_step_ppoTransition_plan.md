# Plan: Transitioning to Single-Step PPO Mutation Scheduling (Base Paper Alignment)

This plan details the complete set of architectural and code modifications required to remove the batch-caching mechanism ($K=8$) and align the system strictly with the **single-step 1:1 Markov Decision Process (MDP)** specified in the base paper (*Algorithm 1*, IEEE DSN 2025).

---

## 1. Executive Summary & Objective

In the base paper (*Algorithm 1*), the mutation decision loop is formulated as a direct, step-by-step reinforcement learning process:
$$\text{Select Seed } I \longrightarrow \text{PPO selects action } a_t \sim \pi_\theta(s_t) \longrightarrow \text{Mutate } I' \leftarrow \text{Mutator}(I, a_t) \longrightarrow \text{Execute } I' \longrightarrow \text{Receive } R_t \longrightarrow \text{Update every } N \text{ iterations}$$

Currently, the implementation includes an **IPC batching layer** (`MUTATOR_BATCH_SIZE = 8`, up to `MUT_BATCH_MAX = 32`) that amortizes socket latency by pre-sampling $K$ actions. While effective for throughput, this diverges from the strict step-by-step model of the paper where **every single execution** reflects a fresh policy evaluation on the immediate preceding coverage state.

### Core Objective
Remove all action-batching buffers and batch replenishment logic so that:
1. Every call to `afl_custom_fuzz()` performs a real-time policy query to the PPO agent.
2. The PPO agent selects **exactly one mutation action** $a_t$ for that specific test case.
3. The seed is mutated with $a_t$ and executed against the target by AFL++.
4. The execution outcome of that single mutated input is immediately evaluated to compute the reward $R_t$.
5. If the mutated input discovers new branch coverage, AFL++ automatically enrolls it into the queue (matching Algorithm 1, Line 15).
6. Transitions $(s_t, a_t, R_t, s_{t+1})$ accumulate in the `RolloutBuffer` until $N$ iterations ($N = 128$) are reached, triggering the PPO policy update.

---

## 2. Architecture Comparison: Current (Batch) vs. Target (Single-Step)

```mermaid
flowchart TD
    subgraph Current["Current Architecture (Batch K=8)"]
        Fuzz1["afl_custom_fuzz()"] --> CheckCache{"action_idx < 8?"}
        CheckCache -- Yes --> PopCache["Pop from local cache (0 IPC)"]
        CheckCache -- No --> IPC1["Replenish batch of 8 actions via IPC"]
        IPC1 --> PopCache
        PopCache --> Mutate1["Mutate & Run"]
        Mutate1 --> Rew1["Reward computed only every 8 executions"]
    end

    subgraph Target["Target Architecture (Base Paper Single-Step)"]
        Fuzz2["afl_custom_fuzz()"] --> DiffCov["Diff live bitmap from previous single execution"]
        DiffCov --> CompRew["Compute R_{t-1} for single action a_{t-1}"]
        CompRew --> StateEnc["Fold live bitmap into 192-D state s_t"]
        StateEnc --> IPCSend["Send MSG_MUT_REQ (s_t, R_{t-1})"]
        IPCSend --> PPOInf["PPO Agent: a_t ~ π_θ(s_t)"]
        PPOInf --> TransAdd["RolloutBuffer.add(s_{t-1}, a_{t-1}, R_{t-1}, s_t)"]
        TransAdd --> CheckN{"buffer length == N (128)?"}
        CheckN -- Yes --> PPOUp["Trigger Async PPO Policy Update"]
        CheckN -- No --> IPCResp["Send MSG_MUT_RESP (single action a_t)"]
        PPOUp --> IPCResp
        IPCResp --> Mutate2["Mutate seed buffer with a_t"]
        Mutate2 --> AFLExec["AFL++ executes target with mutant I'"]
        AFLExec --> CheckCov{"New coverage?"}
        CheckCov -- Yes --> Enqueue["AFL++ saves I' to queue"]
        CheckCov -- No --> Next["Next fuzz iteration"]
    end
```

---

## 3. Detailed Component Modification Plan

### Component 1: Binary Wire Protocol (`adaptive-fuzzer/ipc_bridge/common/protocol.h`)

#### Changes Required:
1. **Remove Batch Constants**:
   - Remove `#define MUT_BATCH_MAX 32`.
2. **Redesign `struct mut_response_msg`**:
   - Replace the array of 32 actions with a single `uint16_t action`:
   ```c
   /* -------------------------------------------------------------------------
    * MSG_MUT_RESP – Python → C (Single-step action response)
    *
    * Python PPO agent replies with exactly one scheduled operator ID.
    * Total size: 1 + 2 = 3 bytes.
    * ------------------------------------------------------------------------- */
   struct mut_response_msg {
       uint8_t  type;    /* MSG_MUT_RESP (0x02)                        */
       uint16_t action;  /* Selected Operator ID (mutator_op_t value)  */
   } __attribute__((packed));
   ```
   - Wire payload shrinks from 66 bytes to **3 bytes**, minimizing socket transmission time.

---

### Component 2: Python IPC Codecs (`adaptive-fuzzer/ipc_bridge/server_python/socket_server.py`)

#### Changes Required:
1. **Update Format String and Packet Size**:
   ```python
   MUT_RESP_FMT  = "<B H"
   MUT_RESP_SIZE = struct.calcsize(MUT_RESP_FMT)  # Exactly 3 bytes
   ```
2. **Update Codec Functions**:
   ```python
   def pack_mut_resp(action_id: int) -> bytes:
       """Pack single scheduled operator ID into a 3-byte MSG_MUT_RESP datagram."""
       return struct.pack(MUT_RESP_FMT, MSG_MUT_RESP, int(action_id))

   def unpack_mut_resp(data: bytes) -> Dict[str, Any]:
       """Unpack 3-byte MSG_MUT_RESP datagram."""
       msg_type, action = struct.unpack_from(MUT_RESP_FMT, data)
       return {"msg_type": msg_type, "action": action}
   ```

---

### Component 3: C IPC Client (`adaptive-fuzzer/ipc_bridge/client_c/socket_client.c` & `.h`)

#### Changes Required:
1. In `socket_client.c`:
   - `ipc_client_recv_mut_resp(ipc_client_t *client, struct mut_response_msg *resp)`:
     Ensure the validation check matches the new 3-byte `sizeof(struct mut_response_msg)`.

---

### Component 4: AFL++ Custom Mutator (`adaptive-fuzzer/c_mutator/mutator.h` & `mutator.c`)

#### Changes in `mutator.h`:
1. Remove `MUTATOR_BATCH_SIZE 8`.
2. In `mutator_state_t`:
   - Remove `action_queue[MUT_BATCH_MAX]`.
   - Remove `action_count`.
   - Remove `action_idx`.
   - Add tracking field: `uint16_t last_action;` to track the operator applied on the previous step.

#### Changes in `mutator.c`:
1. **Remove `replenish_action_queue()`**: The batch-replenishment function is completely eliminated.
2. **Refactor `afl_custom_fuzz()` into a 1:1 Synchronous Query Hook**:
   Every time AFL++ invokes `afl_custom_fuzz()`:
   ```c
   size_t afl_custom_fuzz(mutator_state_t *data, uint8_t *buf, size_t buf_size,
                          uint8_t **out_buf, uint8_t *add_buf,
                          size_t add_buf_size, size_t max_size)
   {
       if (!data || !buf || buf_size == 0) return 0;

       /* 1. Clamp input to hard cap (256 bytes for Modbus RTU) */
       size_t cur_len = (buf_size > data->max_size) ? data->max_size : buf_size;
       memcpy(data->out_buf, buf, cur_len);

       /* 2. Capture live snapshot of AFL++ execution feedback from preceding execution */
       afl_snapshot_t snap = {
           .trace_bits    = data->afl->fsrv.trace_bits,
           .bitmap_size   = data->afl->fsrv.map_size ? data->afl->fsrv.map_size : AFL_BITMAP_BYTES,
           .saved_crashes = data->afl->saved_crashes,
           .saved_hangs   = data->afl->saved_hangs,
           .current_entry = data->afl->current_entry,
       };

       /* 3. Compute deferred reward R_{t-1} for the PREVIOUS single execution */
       float r_deferred = agg_compute_reward(&data->agg, &snap);

       /* 4. Real-time reward feedback to DL daemon if connected */
       if (data->dl_ipc && ipc_client_is_connected(data->dl_ipc)) {
           struct dl_reward_msg dl_rew = {
               .type        = MSG_DL_REWARD,
               .seed_id     = data->agg.prev_entry,
               .delta_edges = data->agg.last_delta_cov,
               .found_crash = (snap.saved_crashes > data->agg.prev_crashes) ? 1 : 0,
               .total_execs = (uint32_t)data->agg.total_execs,
           };
           ipc_client_send_dl_reward(data->dl_ipc, &dl_rew);
       }

       /* 5. Assemble 192-D state request MSG_MUT_REQ */
       struct mut_request_msg req;
       memset(&req, 0, sizeof(req));
       agg_build_mut_request(&data->agg, &snap, r_deferred, &req);

       /* 6. Query PPO daemon for exactly ONE action */
       uint16_t chosen_op = fallback_action();
       if (ipc_client_is_connected(data->ipc)) {
           struct mut_response_msg resp;
           memset(&resp, 0, sizeof(resp));
           if (ipc_client_send_mut_req(data->ipc, &req) &&
               ipc_client_recv_mut_resp(data->ipc, &resp)) {
               chosen_op = resp.action;
           }
       }

       /* 7. Update decaying history for this single operator */
       agg_update_history(&data->agg, chosen_op);
       data->last_action = chosen_op;

       /* 8. Apply selected mutation to the seed buffer */
       size_t effective_max = (max_size < data->max_size) ? max_size : data->max_size;
       size_t mutated_len = mutate_apply(chosen_op, data->out_buf, cur_len,
                                         add_buf, add_buf_size, effective_max);

       *out_buf = data->out_buf;
       return mutated_len;
   }
   ```

---

### Component 5: Feedback Aggregator (`adaptive-fuzzer/c_mutator/aggregator.c` & `.h`)

#### Impact on Aggregator:
1. **Bitmap Fidelity**: Because `agg_compute_reward()` is called on *every single execution*, `snap.trace_bits` now reflects **100% strictly the branch coverage of the single mutated test case that just executed**.
2. **Mathematical Precision**:
   $$\Delta_{\text{coverage}} = \text{\_\_builtin\_popcountll}(\text{cur\_execution\_bitmap} \ \& \sim\text{prev\_execution\_bitmap})$$
   The reward $R_t$ is now an exact, uncompromised signal of whether action $a_t$ discovered novel paths or crashes.

---

### Component 6: Python PPO Daemon (`ppo_scheduler/ppo_daemon.py`)

#### Changes Required:
1. **Remove Batching CLI Argument**:
   - Deprecate `--batch-size`.
2. **Refactor `handle_client()` in `ppo_daemon.py`**:
   - For every incoming `MSG_MUT_REQ`:
     ```python
     # 1. Decode current 192-D state s_t
     state = decode_192d_state(req["coverage_vec"], req["history_vec"], config.ACTION_DIM)
     deferred_reward = req["deferred_reward"]
     queue_cur_changed = req["queue_cur_changed"]

     # 2. Add previous transition (s_{t-1}, a_{t-1}, R_{t-1}, s_t) to RolloutBuffer
     if trainer and buffer is not None and last_state is not None:
         buffer.add(
             state=last_state,
             action=last_action,
             reward=deferred_reward,
             next_state=state,
             value=last_value,
             log_prob=last_log_prob,
             done=(queue_cur_changed == 1),
         )

         # Check if N transitions have been collected (N = 128)
         if buffer.is_full():
             trainer.submit(buffer)
             buffer = RolloutBuffer(config)

     # 3. Select ONE action a_t from policy π_θ(s_t)
     action, log_prob, value = agent.select_action(state, deterministic=False)

     # 4. Transmit single-action response MSG_MUT_RESP (3 bytes)
     resp = pack_mut_resp(action)
     conn.send(resp)

     # 5. Update tracking variables for next step
     last_state = state
     last_action = action
     last_log_prob = log_prob
     last_value = value
     ```

---

### Component 7: Test Suites & Verification

1. **`adaptive-fuzzer/ipc_bridge/server_python/mock_server.py`**:
   - Update to send single-action responses: `resp = pack_mut_resp(random.randrange(TOTAL_OPERATORS))`.
2. **`adaptive-fuzzer/ipc_bridge/tests/test_ipc_client.c`**:
   - Update `mut_resp` assertions to check `mut_resp.type == MSG_MUT_RESP` and `mut_resp.action < TOTAL_OPERATORS`.
3. **`adaptive-fuzzer/c_mutator/tests/test_aggregator.c`**:
   - Run `test_agg` to verify aggregator behavior remains 100% compliant.
4. **Pytest Suites**:
   - Run `pytest ppo_scheduler/tests/` (50 unit tests).
   - Run `pytest dl_seed_optimizer/tests/` (123 unit tests).

---

## 4. Algorithmic Alignment with Base Paper

| Base Paper Specification | Algorithm 1 Line | Implementation in New Single-Step Architecture |
| :--- | :--- | :--- |
| **Seed Selection** | Line 3: `Select seed I from AFL++ queue` | AFL++ selects queue seed; DL optimizer evaluates via `afl_custom_queue_get()`. |
| **Mutation Strategy Selection** | Line 12–13: `Mutate seed I' <- Mutator(I, a_t)` | PPO daemon samples single action $a_t \sim \pi_\theta(s_t)$; `mutate_apply(a_t)` applies it. |
| **Target Execution** | Line 5: `Execute I' on target and collect feedback F` | AFL++ executes mutated buffer on native/QEMU target. |
| **New Coverage Enqueueing** | Line 6–8 & 14–16: `if F has new coverage then Enqueue I'` | AFL++ core engine detects new coverage bits via `has_new_bits` and automatically enqueues $I'$ to the queue. |
| **Reward Computation** | Eq. (1): $R_t = \Delta_{\text{cov}} + 10 \mathbb{I}_{\text{crash}} + 1 \mathbb{I}_{\text{novel}}$ | `agg_compute_reward()` evaluates immediate execution outcome on next call. |
| **PPO Retraining Interval** | Line 9–11: `if iteration mod N == 0 then Update RL policy` | When `RolloutBuffer` reaches $N = 128$ transitions, `BackgroundTrainer` updates policy weights. |

---

## 5. Execution Roadmap & Verification Steps

1. **Phase 1: Wire Protocol & IPC Codecs**
   - Edit `ipc_bridge/common/protocol.h`.
   - Edit `ipc_bridge/server_python/socket_server.py`.
   - Edit `ipc_bridge/client_c/socket_client.c`.
   - Compile `ipc_bridge` (`make -C adaptive-fuzzer/ipc_bridge`).
   - Run `tests/test_ipc_client` to verify 3-byte loopback datagrams.

2. **Phase 2: Custom Mutator C Library**
   - Edit `c_mutator/mutator.h` and `c_mutator/mutator.c`.
   - Compile `c_mutator` (`make -C adaptive-fuzzer/c_mutator clean all`).
   - Run `./test_agg` to confirm aggregator unit tests pass (6/6).

3. **Phase 3: Python PPO Daemon**
   - Edit `ppo_scheduler/ppo_daemon.py`.
   - Edit `ipc_bridge/server_python/mock_server.py`.
   - Run `pytest ppo_scheduler/tests/` to confirm all 50 tests pass.

4. **Phase 4: Live Fuzzing Dry-Run & End-to-End Validation**
   - Launch `ppo_daemon.py` in background.
   - Run AFL++ for 15 seconds against `fuzzer_base64` or `fuzzer_modbus_native`.
   - Verify that:
     - Every execution triggers a 1:1 `MSG_MUT_REQ` $\rightarrow$ `MSG_MUT_RESP` round-trip.
     - New coverage triggers queue enrollment in AFL++.
     - PPO rollout buffer logs updates every $N = 128$ steps.

