/*
 * aggregator.h – Feedback Aggregator interface (Schema v2 / DOC-1 Enriched State).
 *
 * The aggregator decouples raw AFL++ engine telemetry from the PPO state
 * construction.  It maintains a snapshot of the previous execution so it
 * can compute the deferred reward R_{t-1}, project the AFL++ bitmap onto
 * the 128-bit coverage representation, and populate the 64-D live PPO
 * observation suffix (state[128:192]):
 *   - history[0..15]  (state[128:144]): Bounded operator usage EMA (14 ops + 2 reserved)
 *   - history[16..31] (state[144:160]): Operator coverage-success EMA (14 ops + 2 reserved)
 *   - history[32..47] (state[160:176]): Last confirmed executed operator one-hot
 *   - history[48..63] (state[176:192]): Real campaign & seed-local telemetry (16 slots)
 *
 * No AFL++ headers are required here; callers fill an afl_snapshot_t from
 * live afl_state_t fields and pass it in.  This keeps the aggregator unit-
 * testable without a running fuzzer.
 */

#ifndef AGGREGATOR_H
#define AGGREGATOR_H

#include "protocol.h"
#include <stdint.h>
#include <stddef.h>

/* Live PPO state schema version (DOC-1 Step 9) */
#define PPO_STATE_SCHEMA_VERSION 2

/* AFL++ standard bitmap size in bytes (64 KB = 65 536 bytes = 524 288 bits) */
#define AFL_BITMAP_BYTES 65536

/* Number of history float slots (matches protocol.h history_vec[64]) */
#define HISTORY_DIM 64

/* Operator feature block geometry (14 active operators + 2 zero-reserved slots) */
#define ACTIVE_OPERATORS      14
#define OPERATOR_BLOCK_SLOTS  16
#define TELEMETRY_SLOTS       16

/* Explicit 16-slot feature group offsets within history[64] (DOC-1 Step 1) */
#define HIST_USAGE_OFFSET     0   /* state[128:144] */
#define HIST_SUCCESS_OFFSET   16  /* state[144:160] */
#define HIST_LAST_OP_OFFSET   32  /* state[160:176] */
#define HIST_TELEM_OFFSET     48  /* state[176:192] */

/* Bounded EMA decay factors (DOC-1 Steps 3, 4, 6; matches environment.py) */
#define USAGE_EMA_BETA        0.99f
#define SUCCESS_EMA_BETA      0.99f
#define TELEM_COV_EMA_BETA    0.99f
#define HISTORY_DECAY         USAGE_EMA_BETA

/* Telemetry slot indices within history[48..63] (DOC-1 Step 6) */
#define LIVE_TELEM_COV_DENSITY       0  /* Cumulative bitmap bit density [0..1]     */
#define LIVE_TELEM_RECENT_COV_GAIN   1  /* Last step delta_cov / 64.0 [0..1]        */
#define LIVE_TELEM_COV_GAIN_EMA      2  /* EMA of coverage-gaining steps [0..1]     */
#define LIVE_TELEM_NOVELTY_RATE      3  /* Cumulative novelty rate [0..1]           */
#define LIVE_TELEM_CRASH_COUNT_NORM  4  /* Saved crashes / 20.0 [0..1]              */
#define LIVE_TELEM_CRASH_RATE        5  /* Cumulative crash step rate [0..1]        */
#define LIVE_TELEM_RECENT_REWARD     6  /* Clipped deferred_reward / 20.0 [-1..1]   */
#define LIVE_TELEM_EXECS_SINCE_COV   7  /* Stagnation: execs since cov / 1000 [0..1]*/
#define LIVE_TELEM_SEED_EXEC_PROG    8  /* Seed-local execs / 512.0 [0..1]          */
#define LIVE_TELEM_SEED_NOVELTY_RATE 9  /* Seed-local novelty rate [0..1]           */
#define LIVE_TELEM_QUEUE_DEPTH      10  /* Queued items / 1000.0 [0..1]             */
#define LIVE_TELEM_CYCLES_WO_FINDS  11  /* Cycles w/o finds / 20.0 [0..1]           */
#define LIVE_TELEM_HANG_COUNT_NORM  12  /* Saved hangs / 20.0 [0..1]                */
#define LIVE_TELEM_SEED_LEN_NORM    13  /* Current seed length / 4096.0 [0..1]      */
#define LIVE_TELEM_SEED_EXEC_US     14  /* Current seed exec_us / 10000.0 [0..1]    */
#define LIVE_TELEM_RESERVED         15  /* Explicitly reserved zero slot (0.0f)     */

/* REWARD_USE_TIME_DECAY:
 * 0 = Paper Eq. 1 faithful: R = delta_cov + lambda_crash*I_crash + lambda_novelty*I_novel
 * 1 = Logarithmic time decay: delta_cov / ln(e + total_execs)
 */
#ifndef REWARD_USE_TIME_DECAY
#define REWARD_USE_TIME_DECAY 0
#endif

/* -------------------------------------------------------------------------
 * afl_snapshot_t – Decoupled abstraction of one point-in-time AFL++ state.
 *
 * Callers construct this from live afl_state_t / fsrv fields and pass a
 * const pointer to aggregator functions.  Optional corpus/seed telemetry
 * fields default to 0 when omitted in standalone C unit tests.
 * ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *trace_bits;      /* Pointer to AFL++ SHM coverage bitmap     */
    size_t         bitmap_size;     /* Actual bitmap size in bytes (≤65536)     */
    uint64_t       saved_crashes;   /* afl->saved_crashes at snapshot time      */
    uint64_t       saved_hangs;     /* afl->saved_hangs at snapshot time        */
    uint32_t       current_entry;   /* afl->current_entry (seed queue index)    */
    uint32_t       queued_items;    /* afl->queued_items (0 if unavailable)     */
    uint64_t       cycles_wo_finds; /* afl->cycles_wo_finds (0 if unavailable)  */
    uint32_t       cur_seed_len;    /* queue_cur->len in bytes (0 if unavail.)  */
    uint64_t       cur_seed_exec_us;/* queue_cur->exec_us in us (0 if unavail.) */
} afl_snapshot_t;

/* -------------------------------------------------------------------------
 * aggregator_t – Persistent aggregator state between executions.
 *
 * One instance lives in mutator_state_t for the lifetime of a campaign.
 * ------------------------------------------------------------------------- */
typedef struct {
    uint8_t  prev_bitmap[AFL_BITMAP_BYTES];   /* Bitmap at last snapshot (for telemetry) */
    uint8_t  global_bitmap[AFL_BITMAP_BYTES]; /* Running OR of all seen edges (REW-2)   */
    uint64_t prev_crashes;                    /* Crash count at last snapshot            */
    uint64_t prev_hangs;                      /* Hang count at last snapshot             */
    uint32_t prev_entry;                      /* Queue index at last snapshot            */
    float    history[HISTORY_DIM];            /* 64-D structured PPO feature blocks      */
    uint64_t total_execs;                     /* Monotonic snapshot counter              */
    uint32_t last_delta_cov;                  /* Coverage delta from last step           */
    uint8_t  last_found_crash;                /* 1 if last snapshot was a new crash (REW-4) */
    uint8_t  last_entry_changed;              /* 1 if seed changed on last snapshot (REW-4) */
    uint32_t last_fuzzed_entry;               /* Seed queue index that actually ran (REW-4) */

    /* DOC-1 per-operator & campaign telemetry tracking */
    uint64_t op_exec_counts[OPERATOR_BLOCK_SLOTS];    /* Confirmed executions per op     */
    uint64_t op_success_counts[OPERATOR_BLOCK_SLOTS]; /* New-cov executions per op       */
    uint64_t completed_op_execs;              /* Total confirmed custom mutator execs    */
    uint64_t novel_op_execs;                  /* Confirmed execs with delta_cov > 0      */
    uint64_t crash_op_execs;                  /* Confirmed execs with new crash          */
    uint64_t global_edges_count;              /* Total cumulative set bits in global map */
    uint64_t execs_since_cov;                 /* Execs elapsed since last delta_cov > 0  */
    uint64_t seed_execs;                      /* Confirmed execs on current queue seed   */
    uint64_t seed_novel_execs;                /* Coverage-gaining execs on current seed  */
    float    cov_gain_ema;                    /* Bounded EMA of step novelty indicator   */
    uint16_t last_executed_op;                /* Last confirmed operator ID              */
    uint8_t  has_completed_op;                /* 1 once >= 1 operator execution finished */
} aggregator_t;

/* -------------------------------------------------------------------------
 * Public API
 * ------------------------------------------------------------------------- */

/**
 * agg_init – Zero-initialise an aggregator.
 */
void agg_init(aggregator_t *agg);

/**
 * agg_fold_bitmap – Project a full AFL++ bitmap onto 16 bytes (128 bits).
 */
void agg_fold_bitmap(const uint8_t *trace_bits, size_t size,
                     uint8_t out_cov[16]);

/**
 * agg_compute_reward – Compute the deferred reward R_{t-1} and update
 *                      the stored snapshot baseline.
 */
float agg_compute_reward(aggregator_t *agg, const afl_snapshot_t *snap);

/**
 * agg_update_history – Attribute completed execution feedback to executed_op
 *                      (DOC-1 Steps 3, 4, 5, 8).
 *
 * Updates bounded operator usage EMA [0..13], operator coverage-success EMA
 * [16..29] (using agg->last_delta_cov), and last-operator one-hot [32..45],
 * while keeping reserved slots (14..15, 30..31, 46..47) strictly 0.0f.
 * Call ONLY after executed_op has actually completed execution and
 * agg_compute_reward() has evaluated its snapshot outcome.
 */
void agg_update_history(aggregator_t *agg, uint16_t executed_op);

/**
 * agg_update_telemetry – Populate history[48..63] with real campaign and
 *                        seed-local telemetry (DOC-1 Steps 6, 8).
 */
void agg_update_telemetry(aggregator_t *agg, const afl_snapshot_t *snap,
                          float deferred_reward);

/**
 * agg_build_mut_request – Populate a mut_request_msg from current state.
 *
 * Updates telemetry block history[48..63], folds the 128-bit coverage bitmap,
 * copies the 64-D history vector, and attaches deferred_reward,
 * queue_cur_changed, delta_edges, and found_crash (PPO-9 Step 5 & DOC-1 Step 7).
 */
void agg_build_mut_request(aggregator_t *agg, const afl_snapshot_t *snap,
                            float deferred_reward,
                            struct mut_request_msg *out_msg);

#endif /* AGGREGATOR_H */
