/*
 * aggregator.c – Feedback Aggregator implementation (Schema v2 / DOC-1).
 *
 * Implements snapshot diffing, 128-bit bitmap projection, deferred reward
 * computation (R_{t-1}), and the enriched 64-D PPO state suffix:
 *   [0..15]  bounded operator usage EMA    (14 active + 2 reserved)
 *   [16..31] operator coverage-success EMA (14 active + 2 reserved)
 *   [32..47] last confirmed operator one-hot (14 active + 2 reserved)
 *   [48..63] real campaign & seed-local telemetry (15 metrics + 1 reserved)
 */

#include "aggregator.h"

#include <string.h>
#include <math.h>

#ifndef M_E
#  define M_E 2.71828182845904523536
#endif

/* Reward coefficients — must match ppo_scheduler/config.py */
#define LAMBDA_CRASH   10.0f
#define LAMBDA_NOVELTY  1.0f

static float clamp_unit(float x)
{
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

static float clamp_signed_unit(float x)
{
    if (x < -1.0f) return -1.0f;
    if (x >  1.0f) return  1.0f;
    return x;
}

/* -------------------------------------------------------------------------
 * agg_init
 * ------------------------------------------------------------------------- */
void agg_init(aggregator_t *agg)
{
    if (!agg)
        return;
    memset(agg, 0, sizeof(aggregator_t));
}

/* -------------------------------------------------------------------------
 * agg_fold_bitmap
 *
 * Maps each set byte in trace_bits to a bit position in out_cov[16]:
 *   bit_idx  = index_of_byte % 128
 *   out_cov[bit_idx / 8] |= (1 << (bit_idx % 8))
 * ------------------------------------------------------------------------- */
void agg_fold_bitmap(const uint8_t *trace_bits, size_t size,
                     uint8_t out_cov[16])
{
    memset(out_cov, 0, 16);
    if (!trace_bits || size == 0)
        return;

    for (size_t i = 0; i < size; i++) {
        if (trace_bits[i]) {
            uint8_t bit_idx = (uint8_t)(i % 128);
            out_cov[bit_idx >> 3] |= (uint8_t)(1u << (bit_idx & 7u));
        }
    }
}

/* -------------------------------------------------------------------------
 * agg_compute_reward
 *
 * Reward formula (Base paper Eq. 1):
 *   R = norm_cov + LAMBDA_CRASH*I_crash + LAMBDA_NOVELTY*I_novel
 *
 * Evaluates crash differences, entry change, and fuzzed seed ID BEFORE
 * overwriting stored baseline fields (REW-4 / PPO-3 / PPO-4).
 * ------------------------------------------------------------------------- */
float agg_compute_reward(aggregator_t *agg, const afl_snapshot_t *snap)
{
    if (!agg)
        return 0.0f;

    uint32_t delta_cov = 0;

    /* REW-4: Evaluate state differences BEFORE updating stored baseline */
    uint8_t crash_occurred = (snap && snap->saved_crashes > agg->prev_crashes) ? 1u : 0u;
    uint8_t entry_changed  = (agg->total_execs > 0 && snap &&
                              snap->current_entry != agg->prev_entry) ? 1u : 0u;
    uint32_t fuzzed_entry  = (agg->total_execs == 0 && snap)
                             ? snap->current_entry
                             : agg->prev_entry;

    /* REW-2 / PPO-4: Compare against cumulative campaign-wide global_bitmap */
    if (snap && snap->trace_bits) {
        uint64_t *global64    = (uint64_t *)agg->global_bitmap;
        const uint64_t *cur64 = (const uint64_t *)snap->trace_bits;
        size_t words = (snap->bitmap_size < AFL_BITMAP_BYTES)
                       ? snap->bitmap_size / 8
                       : AFL_BITMAP_BYTES / 8;

        for (size_t i = 0; i < words; i++) {
            uint64_t cur_word = cur64[i];
            if (!cur_word)
                continue;

            uint64_t novel = cur_word & (~global64[i]);
            if (novel) {
                delta_cov += (uint32_t)__builtin_popcountll(novel);
                global64[i] |= novel;
            }
        }
    }

    agg->total_execs++;
    agg->global_edges_count += (uint64_t)delta_cov;
    agg->last_delta_cov      = delta_cov;
    agg->last_found_crash    = crash_occurred;
    agg->last_entry_changed  = entry_changed;
    agg->last_fuzzed_entry   = fuzzed_entry;

    if (delta_cov > 0) {
        agg->execs_since_cov = 0;
    } else {
        agg->execs_since_cov++;
    }

    agg->cov_gain_ema = TELEM_COV_EMA_BETA * agg->cov_gain_ema
                        + (1.0f - TELEM_COV_EMA_BETA) * (delta_cov > 0 ? 1.0f : 0.0f);

    /* Reset seed-local counters when AFL++ advances to a new queue entry (DOC-1 Step 8) */
    if (entry_changed) {
        agg->seed_execs       = 0;
        agg->seed_novel_execs = 0;
    }

#if REWARD_USE_TIME_DECAY
    float norm_cov = (float)delta_cov
                     / logf((float)(M_E + (double)agg->total_execs));
#else
    float norm_cov = (float)delta_cov;
#endif

    float i_crash  = crash_occurred ? 1.0f : 0.0f;
    float i_novel  = (delta_cov > 0) ? 1.0f : 0.0f;

    float reward = norm_cov
                   + LAMBDA_CRASH   * i_crash
                   + LAMBDA_NOVELTY * i_novel;

    /* Update baseline snapshot */
    if (snap && snap->trace_bits) {
        size_t copy_bytes = (snap->bitmap_size < AFL_BITMAP_BYTES)
                            ? snap->bitmap_size : AFL_BITMAP_BYTES;
        memcpy(agg->prev_bitmap, snap->trace_bits, copy_bytes);
    }
    if (snap) {
        agg->prev_crashes = snap->saved_crashes;
        agg->prev_hangs   = snap->saved_hangs;
        agg->prev_entry   = snap->current_entry;
    }

    return reward;
}

/* -------------------------------------------------------------------------
 * agg_update_history (DOC-1 Steps 3, 4, 5, 8)
 *
 * Attributes confirmed execution outcome to executed_op (< ACTIVE_OPERATORS):
 *   1. Usage EMA   [0..13]:  u[i] = beta * u[i] + (1 - beta) * I(i == op)
 *   2. Success EMA [16..29]: q[op] = beta_s * q[op] + (1 - beta_s) * I(delta_cov > 0)
 *   3. Last-op     [32..45]: cleared to 0.0, with 1.0 at [32 + op]
 *   Reserved entries (14..15, 30..31, 46..47) remain strictly 0.0f.
 * ------------------------------------------------------------------------- */
void agg_update_history(aggregator_t *agg, uint16_t executed_op)
{
    if (!agg || executed_op >= ACTIVE_OPERATORS)
        return;

    /* 1. Bounded operator usage EMA across all 14 active operators */
    for (uint16_t i = 0; i < ACTIVE_OPERATORS; i++) {
        float ind = (i == executed_op) ? 1.0f : 0.0f;
        agg->history[HIST_USAGE_OFFSET + i] =
            USAGE_EMA_BETA * agg->history[HIST_USAGE_OFFSET + i]
            + (1.0f - USAGE_EMA_BETA) * ind;
    }
    agg->history[HIST_USAGE_OFFSET + 14] = 0.0f;
    agg->history[HIST_USAGE_OFFSET + 15] = 0.0f;

    /* 2. Per-operator coverage-success EMA (updated only for executed_op) */
    float success = (agg->last_delta_cov > 0) ? 1.0f : 0.0f;
    agg->op_exec_counts[executed_op]++;
    if (agg->last_delta_cov > 0)
        agg->op_success_counts[executed_op]++;

    agg->history[HIST_SUCCESS_OFFSET + executed_op] =
        SUCCESS_EMA_BETA * agg->history[HIST_SUCCESS_OFFSET + executed_op]
        + (1.0f - SUCCESS_EMA_BETA) * success;
    agg->history[HIST_SUCCESS_OFFSET + 14] = 0.0f;
    agg->history[HIST_SUCCESS_OFFSET + 15] = 0.0f;

    /* 3. Last confirmed executed operator one-hot encoding */
    memset(&agg->history[HIST_LAST_OP_OFFSET], 0, OPERATOR_BLOCK_SLOTS * sizeof(float));
    agg->history[HIST_LAST_OP_OFFSET + executed_op] = 1.0f;

    agg->last_executed_op = executed_op;
    agg->has_completed_op = 1u;

    /* Global & seed-local operator outcome counters */
    agg->completed_op_execs++;
    if (agg->last_delta_cov > 0)
        agg->novel_op_execs++;
    if (agg->last_found_crash)
        agg->crash_op_execs++;

    if (!agg->last_entry_changed) {
        agg->seed_execs++;
        if (agg->last_delta_cov > 0)
            agg->seed_novel_execs++;
    }
}

/* -------------------------------------------------------------------------
 * agg_update_telemetry (DOC-1 Step 6)
 *
 * Populates history[48..63] strictly from real campaign & seed measurements.
 * Unavailable metadata evaluates to 0.0f; slot 15 is explicitly reserved (0.0f).
 * ------------------------------------------------------------------------- */
void agg_update_telemetry(aggregator_t *agg, const afl_snapshot_t *snap,
                          float deferred_reward)
{
    if (!agg)
        return;

    float *t = &agg->history[HIST_TELEM_OFFSET];
    memset(t, 0, TELEMETRY_SLOTS * sizeof(float));

    size_t eff_bytes = (snap && snap->bitmap_size > 0 && snap->bitmap_size <= AFL_BITMAP_BYTES)
                       ? snap->bitmap_size
                       : AFL_BITMAP_BYTES;
    float total_bits_cap = (float)(eff_bytes * 8u);
    float op_denom       = (agg->completed_op_execs > 0)
                           ? (float)agg->completed_op_execs
                           : (agg->total_execs > 0 ? (float)agg->total_execs : 1.0f);

    t[LIVE_TELEM_COV_DENSITY]       = clamp_unit((float)agg->global_edges_count / total_bits_cap);
    t[LIVE_TELEM_RECENT_COV_GAIN]   = clamp_unit((float)agg->last_delta_cov / 64.0f);
    t[LIVE_TELEM_COV_GAIN_EMA]      = clamp_unit(agg->cov_gain_ema);
    t[LIVE_TELEM_NOVELTY_RATE]      = clamp_unit((float)agg->novel_op_execs / op_denom);
    t[LIVE_TELEM_CRASH_COUNT_NORM]  = clamp_unit((float)(snap ? snap->saved_crashes : agg->prev_crashes) / 20.0f);
    t[LIVE_TELEM_CRASH_RATE]        = clamp_unit((float)agg->crash_op_execs / op_denom);
    t[LIVE_TELEM_RECENT_REWARD]     = clamp_signed_unit(deferred_reward / 20.0f);
    t[LIVE_TELEM_EXECS_SINCE_COV]   = clamp_unit((float)agg->execs_since_cov / 1000.0f);
    t[LIVE_TELEM_SEED_EXEC_PROG]    = clamp_unit((float)agg->seed_execs / 512.0f);
    t[LIVE_TELEM_SEED_NOVELTY_RATE] = (agg->seed_execs > 0)
                                      ? clamp_unit((float)agg->seed_novel_execs / (float)agg->seed_execs)
                                      : 0.0f;

    if (snap) {
        t[LIVE_TELEM_QUEUE_DEPTH]     = clamp_unit((float)snap->queued_items / 1000.0f);
        t[LIVE_TELEM_CYCLES_WO_FINDS] = clamp_unit((float)snap->cycles_wo_finds / 20.0f);
        t[LIVE_TELEM_HANG_COUNT_NORM] = clamp_unit((float)snap->saved_hangs / 20.0f);
        t[LIVE_TELEM_SEED_LEN_NORM]   = clamp_unit((float)snap->cur_seed_len / 4096.0f);
        t[LIVE_TELEM_SEED_EXEC_US]    = clamp_unit((float)snap->cur_seed_exec_us / 10000.0f);
    }

    t[LIVE_TELEM_RESERVED] = 0.0f;
}

/* -------------------------------------------------------------------------
 * agg_build_mut_request (DOC-1 Step 7 & PPO-9 Step 5)
 *
 * Assembles a 283-byte struct mut_request_msg ready to be sent over the socket.
 * ------------------------------------------------------------------------- */
void agg_build_mut_request(aggregator_t *agg, const afl_snapshot_t *snap,
                            float deferred_reward,
                            struct mut_request_msg *out_msg)
{
    if (!agg || !out_msg)
        return;

    /* Refresh real campaign telemetry block [48..63] before serialization */
    agg_update_telemetry(agg, snap, deferred_reward);

    out_msg->type              = MSG_MUT_REQ;
    out_msg->deferred_reward   = deferred_reward;
    out_msg->queue_cur_changed = (agg->last_entry_changed ||
                                  (snap && snap->current_entry != agg->prev_entry))
                                 ? 1u : 0u;
    out_msg->delta_edges       = agg->last_delta_cov;
    out_msg->found_crash       = agg->last_found_crash;

    /* Pack 128-bit folded coverage into coverage_vec[16] */
    if (snap && snap->trace_bits)
        agg_fold_bitmap(snap->trace_bits, snap->bitmap_size,
                        out_msg->coverage_vec);
    else
        memset(out_msg->coverage_vec, 0, sizeof(out_msg->coverage_vec));

    /* Copy 64-D structured history + telemetry blocks verbatim into history_vec */
    memcpy(out_msg->history_vec, agg->history,
           HISTORY_DIM * sizeof(float));
}
