/*
 * mutator.c – AFL++ Custom Mutator entry points with decoupled IPC integration.
 *
 * Implements the four AFL++ custom mutator hooks:
 *   afl_custom_init()       – allocate state, initialize IPC client
 *   afl_custom_queue_get()  – seed prioritization via MSG_SEED_QUERY
 *   afl_custom_fuzz()       – PPO-scheduled mutation via MSG_MUT_REQ
 *   afl_custom_deinit()     – cleanup
 *
 * All POSIX socket logic has been completely decoupled into the
 * socket_client API (from ipc_bridge).
 *
 * Resilience policy:
 *   If the socket client is disconnected or experiences a timeout/error,
 *   the mutator immediately falls back to a random operator from the local pool.
 */

#include "mutator.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <sys/stat.h>

/* -------------------------------------------------------------------------
 * Internal helpers
 * ------------------------------------------------------------------------- */

/**
 * fallback_action – Pick one random action when the daemon is unavailable.
 */
static uint16_t fallback_action(void)
{
    return (uint16_t)((unsigned)rand() % TOTAL_OPERATORS);
}

/**
 * select_next_action – Send MSG_MUT_REQ to PPO agent with 1:1 deferred reward
 *                      and state, receive exactly one scheduled operator action.
 */
static uint16_t select_next_action(mutator_state_t *state)
{
    /* Build the current AFL++ snapshot from immediate preceding execution */
    afl_snapshot_t snap = {
        .trace_bits       = state->afl->fsrv.trace_bits,
        .bitmap_size      = state->afl->fsrv.map_size
                            ? (size_t)state->afl->fsrv.map_size
                            : AFL_BITMAP_BYTES,
        .saved_crashes    = state->afl->saved_crashes,
        .saved_hangs      = state->afl->saved_hangs,
        .current_entry    = state->afl->current_entry,
        .queued_items     = state->afl->queued_items,
        .cycles_wo_finds  = state->afl->cycles_wo_finds,
        .cur_seed_len     = state->afl->queue_cur ? state->afl->queue_cur->len : 0u,
        .cur_seed_exec_us = state->afl->queue_cur ? state->afl->queue_cur->exec_us : 0ULL,
    };

    /* Compute deferred reward from previous single execution */
    float r_deferred = agg_compute_reward(&state->agg, &snap);

    /* DOC-1 Step 8: Attribute completed execution feedback to the actual
     * preceding operator BEFORE building the next observation (and skip
     * attribution on step 0 where snap reflects only the dry-run seed). */
    if (state->has_pending_action) {
        agg_update_history(&state->agg, state->last_action);
    }

    /* Send real-time reward feedback to DL daemon if connected */
    if (state->dl_ipc && ipc_client_is_connected(state->dl_ipc)) {
        struct dl_reward_msg dl_rew;
        memset(&dl_rew, 0, sizeof(dl_rew));
        dl_rew.type        = MSG_DL_REWARD;
        dl_rew.seed_id     = state->agg.last_fuzzed_entry;
        dl_rew.delta_edges = state->agg.last_delta_cov;
        dl_rew.found_crash = state->agg.last_found_crash;
        dl_rew.total_execs = (uint32_t)state->agg.total_execs;
        ipc_client_send_dl_reward(state->dl_ipc, &dl_rew);
    }

    /* Assemble the request message (refreshes telemetry [48..63] internally) */
    struct mut_request_msg req;
    memset(&req, 0, sizeof(req));
    agg_build_mut_request(&state->agg, &snap, r_deferred, &req);

    /* Attempt synchronous IPC round-trip (blocks cleanly during PPO rollout updates) */
    if (ipc_client_is_connected(state->ipc)) {
        struct mut_response_msg resp;
        memset(&resp, 0, sizeof(resp));

        if (ipc_client_send_mut_req(state->ipc, &req) &&
            ipc_client_recv_mut_resp(state->ipc, &resp)) {
            if (resp.action < TOTAL_OPERATORS) {
                return resp.action;
            }
        }
    }

    /* Fallback: single random operator */
    return fallback_action();
}

/* -------------------------------------------------------------------------
 * AFL++ Custom Mutator hooks
 * ------------------------------------------------------------------------- */

/**
 * afl_custom_init – Allocate and initialise the mutator.
 *
 * Called once when AFL++ loads libmutator.so.
 */
mutator_state_t *afl_custom_init(afl_state_t *afl, unsigned int seed)
{
    srand(seed);

    mutator_state_t *state = (mutator_state_t *)calloc(1, sizeof(mutator_state_t));
    if (!state) {
        perror("[mutator] calloc failed");
        return NULL;
    }

    state->afl      = afl;
    state->max_size = MUTATOR_MAX_SIZE;
    state->out_buf  = (uint8_t *)malloc(state->max_size);
    if (!state->out_buf) {
        perror("[mutator] malloc out_buf failed");
        free(state);
        return NULL;
    }

    agg_init(&state->agg);

    /* Initialize trace collector */
    trace_collector_init();
    trace_begin(&state->trace_buf, 0);

    /* Initialize decoupled IPC client for synchronous PPO (default 10s timeout) */
    uint32_t ppo_timeout_ms = PPO_IPC_TIMEOUT_MS;
    const char *timeout_env = getenv("AFL_PPO_TIMEOUT_MS");
    if (timeout_env) {
        unsigned long parsed = strtoul(timeout_env, NULL, 10);
        if (parsed > 0 && parsed <= 600000UL) {
            ppo_timeout_ms = (uint32_t)parsed;
        }
    }
    state->ipc = ipc_client_init(DEFAULT_SOCKET_PATH, ppo_timeout_ms, 5);
    if (!ipc_client_is_connected(state->ipc)) {
        fprintf(stderr, "[mutator] ppo daemon not found — running in fallback mode\n");
    } else {
        fprintf(stderr, "[mutator] connected to ppo daemon at %s (timeout=%ums)\n",
                DEFAULT_SOCKET_PATH, ppo_timeout_ms);
    }

    /* Initialize decoupled IPC client for DL seed prioritization daemon */
    state->dl_ipc = ipc_client_init(DL_SOCKET_PATH, 100, 5);
    if (!ipc_client_is_connected(state->dl_ipc)) {
        fprintf(stderr, "[mutator] dl daemon not found — running in fallback mode\n");
    } else {
        fprintf(stderr, "[mutator] connected to dl daemon at %s\n", DL_SOCKET_PATH);
    }

    /* Initialise pending action tracking (DOC-1 Step 8) */
    state->last_action        = 0;
    state->has_pending_action = 0;

    return state;
}

/**
 * afl_custom_queue_new_entry – Invoked immediately after a new seed is
 *                               added and calibrated.
 *
 * At this exact moment, data->afl->fsrv.trace_bits genuinely represents
 * THIS candidate seed's calibrated execution trace (resolving DL-3 trace
 * provenance misattribution).
 *
 * Parameters:
 *   data:                Mutator state pointer
 *   filename_new_queue:  File path of the newly enqueued seed
 *   filename_orig_queue: File path of the seed that produced it (or NULL)
 *
 * Returns:
 *   0 (no file modification needed)
 */
uint8_t afl_custom_queue_new_entry(mutator_state_t *data,
                                   const uint8_t *filename_new_queue,
                                   const uint8_t *filename_orig_queue)
{
    (void)filename_orig_queue;

    if (!data || !data->afl || !data->afl->fsrv.trace_bits)
        return 0;

    /* Extract seed ID from filename if possible, e.g. "id:000005" or "id_000005" */
    uint32_t seed_id = 0;
    if (filename_new_queue) {
        const char *id_ptr = strstr((const char *)filename_new_queue, "id:");
        if (!id_ptr) {
            id_ptr = strstr((const char *)filename_new_queue, "id_");
        }
        if (id_ptr) {
            seed_id = (uint32_t)strtoul(id_ptr + 3, NULL, 10);
        } else if (data->afl->queued_items > 0) {
            seed_id = (uint32_t)(data->afl->queued_items - 1);
        }
    } else if (data->afl->queued_items > 0) {
        seed_id = (uint32_t)(data->afl->queued_items - 1);
    }

    size_t map_sz = data->afl->fsrv.map_size
                    ? (size_t)data->afl->fsrv.map_size
                    : AFL_BITMAP_BYTES;

    /* Snapshot the calibrated trace belonging specifically to this seed */
    trace_begin(&data->trace_buf, seed_id);
    trace_extract_from_bitmap(&data->trace_buf, data->afl->fsrv.trace_bits, map_sz);

    char trace_path[TRACE_PATH_MAX];
    trace_flush(&data->trace_buf, trace_path, sizeof(trace_path));

    return 0;
}

/**
 * afl_custom_queue_get – Seed prioritization hook.
 *
 * Called by AFL++ when it is about to switch to a new queue entry.
 * Note (DL-3 Fix): The candidate seed has NOT been executed yet in this cycle.
 * We must NEVER extract fsrv.trace_bits here, as it contains the previous mutant.
 * Instead, we query the pre-saved calibrated trace written during
 * afl_custom_queue_new_entry().
 *
 * First queries the DL seed prioritization daemon (MSG_TRACE_SUBMIT).
 * Falls back to PPO MSG_SEED_QUERY or accept=1 if disconnected/missing.
 */
uint8_t afl_custom_queue_get(mutator_state_t *data, const uint8_t *filename)
{
    (void)filename;   /* Not used; seed is identified by queue index */

    if (!data || !data->afl)
        return 1;

    /* 1. Primary: DL Seed Prioritization Daemon */
    if (ipc_client_is_connected(data->dl_ipc)) {
        uint32_t seed_id = data->afl->current_entry;

        char trace_path[TRACE_PATH_MAX];
        snprintf(trace_path, sizeof(trace_path), "%s/%u.trace", TRACE_DIR, seed_id);

        /* Hook lifecycle validation (DL-3):
         * Ensure calibrated trace file exists and has valid header before scoring.
         * If missing (e.g. cold start / dry-run initial seed), accept by default. */
        struct stat st;
        if (stat(trace_path, &st) == 0 && st.st_size >= (off_t)(2 * sizeof(uint32_t))) {
            struct trace_submit_msg sub_msg;
            memset(&sub_msg, 0, sizeof(sub_msg));
            sub_msg.type    = MSG_TRACE_SUBMIT;
            sub_msg.seed_id = seed_id;
            strncpy(sub_msg.trace_path, trace_path, sizeof(sub_msg.trace_path) - 1);

            struct trace_score_msg score_msg;
            memset(&score_msg, 0, sizeof(score_msg));

            if (ipc_client_send_trace_submit(data->dl_ipc, &sub_msg) &&
                ipc_client_recv_trace_score(data->dl_ipc, &score_msg)) {
                return score_msg.accept;
            }
        } else {
            /* Trace file not yet calibrated or missing: accept seed by default */
            return 1;
        }
    }

    /* 2. Fallback: Legacy MSG_SEED_QUERY via PPO IPC client */
    if (ipc_client_is_connected(data->ipc)) {
        struct seed_query_msg query;
        memset(&query, 0, sizeof(query));
        query.type      = MSG_SEED_QUERY;
        query.seed_id   = data->afl->current_entry;
        query.trace_len = 1;
        query.steps[0].edge_id       = 0x0001;
        query.steps[0].hit_count_bin = 1;
        query.steps[0].fault_flags   = 0;

        struct seed_verdict_msg verd;
        memset(&verd, 0, sizeof(verd));

        if (ipc_client_send_seed_query(data->ipc, &query) &&
            ipc_client_recv_seed_verd(data->ipc, &verd)) {
            return verd.accept;
        }
    }

    return 1;   /* Accept on malformed/timeout response */
}

/**
 * afl_custom_fuzz – Main mutation hook.
 *
 * Called by AFL++ once per fuzz iteration.  Consumes one operator ID from
 * the action batch cache (replenishing via IPC when the cache is empty),
 * then applies the selected operator to the input buffer.
 */
size_t afl_custom_fuzz(mutator_state_t *data, uint8_t *buf, size_t buf_size,
                       uint8_t **out_buf, uint8_t *add_buf,
                       size_t add_buf_size, size_t max_size)
{
    if (!data || !buf || buf_size == 0)
        return 0;

    /* Clamp input to our hard cap */
    size_t cur_len = (buf_size > data->max_size) ? data->max_size : buf_size;
    memcpy(data->out_buf, buf, cur_len);

    /* Query PPO daemon synchronously for the single next scheduled operator */
    uint16_t chosen_op        = select_next_action(data);
    data->last_action         = chosen_op;
    data->has_pending_action  = 1u;

    /* Note (DOC-1 Step 8): agg_update_history() is invoked inside the NEXT
     * select_next_action() call after AFL++ finishes executing this mutant,
     * ensuring operator usage/success/last-op reflect confirmed execution. */

    /* Apply the selected mutation */
    size_t effective_max = (max_size < data->max_size) ? max_size : data->max_size;
    size_t mutated_len   = mutate_apply(chosen_op,
                                        data->out_buf, cur_len,
                                        add_buf, add_buf_size,
                                        effective_max);

    *out_buf = data->out_buf;
    return mutated_len;
}

/**
 * afl_custom_deinit – Release all resources.
 *
 * Called by AFL++ when the fuzzing session ends.
 */
void afl_custom_deinit(mutator_state_t *data)
{
    if (!data)
        return;
    if (data->ipc)
        ipc_client_close(data->ipc);
    if (data->dl_ipc)
        ipc_client_close(data->dl_ipc);
    trace_free(&data->trace_buf);
    free(data->out_buf);
    free(data);
}
