/*
 * tests/test_aggregator.c – Synthetic out-of-band unit tests for the
 *                            Feedback Aggregator submodule.
 *
 * Compile and run independently (no AFL++ required):
 *   make test_agg && ./test_agg
 *
 * Tests:
 *   T1: Zero bitmap → zero delta coverage → novelty=0 → reward=0
 *   T2: New edges + crash → reward >= LAMBDA_CRASH + LAMBDA_NOVELTY
 *   T3: bitmap fold output is non-zero when active edges present
 *   T4: Consecutive calls use correct baseline (no double-counting)
 *   T5: History vector decays and accumulates correctly
 *   T6: agg_build_mut_request populates all fields correctly
 */

#include "../aggregator.h"

#include <stdio.h>
#include <assert.h>
#include <string.h>
#include <math.h>

/* ---- Helpers ---------------------------------------------------------- */

#define PASS(name) do { printf("[PASS] %s\n", (name)); } while (0)
#define FAIL(name, msg) do { \
    fprintf(stderr, "[FAIL] %s: %s\n", (name), (msg)); \
    return 1; \
} while (0)

static int floats_close(float a, float b, float eps)
{
    float diff = a - b;
    return (diff < eps && diff > -eps);
}

/* ---- Test 1: Zero bitmap reward --------------------------------------- */

static int test_zero_reward(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t zero_bitmap[AFL_BITMAP_BYTES];
    memset(zero_bitmap, 0, sizeof(zero_bitmap));

    afl_snapshot_t snap = {
        .trace_bits    = zero_bitmap,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 0,
        .saved_hangs   = 0,
        .current_entry = 0,
    };

    float r = agg_compute_reward(&agg, &snap);

    /* No coverage, no crash, no novelty → R should be 0 */
    if (!floats_close(r, 0.0f, 1e-5f))
        FAIL("test_zero_reward", "Expected reward=0 for zero bitmap");

    PASS("test_zero_reward");
    return 0;
}

/* ---- Test 2: Crash + novelty reward ----------------------------------- */

static int test_crash_novelty_reward(void)
{
    aggregator_t agg;
    agg_init(&agg);

    /* Step 0: prime the baseline with the zero bitmap */
    uint8_t bitmap_t0[AFL_BITMAP_BYTES];
    memset(bitmap_t0, 0, sizeof(bitmap_t0));
    afl_snapshot_t snap0 = {
        .trace_bits    = bitmap_t0,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 0,
    };
    agg_compute_reward(&agg, &snap0);

    /* Step 1: 5 new edges + crash */
    uint8_t bitmap_t1[AFL_BITMAP_BYTES];
    memset(bitmap_t1, 0, sizeof(bitmap_t1));
    for (int i = 0; i < 5; i++)
        bitmap_t1[i * 100] = 1;   /* 5 non-zero bytes at offsets 0,100,...400 */

    afl_snapshot_t snap1 = {
        .trace_bits    = bitmap_t1,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 1,        /* New crash detected */
        .saved_hangs   = 0,
        .current_entry = 0,
    };

    float r1 = agg_compute_reward(&agg, &snap1);

    /* R >= LAMBDA_CRASH(10) + LAMBDA_NOVELTY(1) = 11, plus norm_cov >= 0 */
    if (r1 < 11.0f)
        FAIL("test_crash_novelty_reward",
             "Expected reward >= 11.0 (crash=10 + novelty=1)");

    PASS("test_crash_novelty_reward");
    return 0;
}

/* ---- Test 3: Bitmap fold non-zero ------------------------------------- */

static int test_fold_nonzero(void)
{
    uint8_t bitmap[AFL_BITMAP_BYTES];
    memset(bitmap, 0, sizeof(bitmap));
    bitmap[0]   = 1;    /* Bit 0 → bin 0 → out_cov[0] bit 0 */
    bitmap[100] = 1;    /* Bit 100 → bin 100 → out_cov[12] bit 4 */
    bitmap[127] = 1;    /* Bit 127 → bin 127 → out_cov[15] bit 7 */

    uint8_t folded[16];
    agg_fold_bitmap(bitmap, AFL_BITMAP_BYTES, folded);

    /* At least some folded bits must be set */
    int any_set = 0;
    for (int i = 0; i < 16; i++)
        if (folded[i]) any_set = 1;

    if (!any_set)
        FAIL("test_fold_nonzero", "Expected non-zero folded output");

    /* Byte 0 must have bit 0 set (bitmap[0]=1 → index 0 % 128 = 0) */
    if (!(folded[0] & 0x01))
        FAIL("test_fold_nonzero", "Bit 0 not set in folded[0]");

    PASS("test_fold_nonzero");
    return 0;
}

/* ---- Test 4: No double-counting across consecutive calls -------------- */

static int test_no_double_count(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm0[AFL_BITMAP_BYTES], bm1[AFL_BITMAP_BYTES];
    memset(bm0, 0, sizeof(bm0));
    memset(bm1, 0, sizeof(bm1));
    bm1[42] = 1;   /* One new edge in step 1 */

    afl_snapshot_t s0 = { .trace_bits = bm0, .bitmap_size = AFL_BITMAP_BYTES };
    afl_snapshot_t s1 = { .trace_bits = bm1, .bitmap_size = AFL_BITMAP_BYTES };

    agg_compute_reward(&agg, &s0);
    float r1 = agg_compute_reward(&agg, &s1);  /* 1 new edge */
    float r2 = agg_compute_reward(&agg, &s1);  /* Same bitmap again → 0 new */

    if (r2 >= r1 && r2 > 0.01f)
        FAIL("test_no_double_count",
             "Second call with same bitmap should not produce novelty reward");

    PASS("test_no_double_count");
    return 0;
}

/* ---- Test 5: History decay -------------------------------------------- */

static int test_history_decay(void)
{
    aggregator_t agg;
    agg_init(&agg);

    /* Credit operator 3 once */
    agg_update_history(&agg, 3);
    float after_first = agg.history[3];

    /* Decay once without crediting */
    agg_update_history(&agg, 0);   /* Credits op 0, decays all */
    float after_decay = agg.history[3];

    if (after_first <= 0.0f)
        FAIL("test_history_decay", "History[3] should be > 0 after credit");

    if (after_decay >= after_first)
        FAIL("test_history_decay", "History[3] should decay after next call");

    /* Op 0 should now be > 0 */
    if (agg.history[0] <= 0.0f)
        FAIL("test_history_decay", "History[0] should be > 0 after credit");

    PASS("test_history_decay");
    return 0;
}

/* ---- Test 6: agg_build_mut_request fields ----------------------------- */

static int test_build_mut_request(void)
{
    aggregator_t agg;
    agg_init(&agg);

    /* Prime baseline */
    uint8_t bm0[AFL_BITMAP_BYTES];
    memset(bm0, 0, sizeof(bm0));
    afl_snapshot_t s0 = { .trace_bits = bm0, .bitmap_size = AFL_BITMAP_BYTES,
                           .current_entry = 0 };
    agg_compute_reward(&agg, &s0);

    /* Build request for a new snapshot */
    uint8_t bm1[AFL_BITMAP_BYTES];
    memset(bm1, 0, sizeof(bm1));
    bm1[10] = 1;
    afl_snapshot_t s1 = { .trace_bits = bm1, .bitmap_size = AFL_BITMAP_BYTES,
                           .current_entry = 5 };

    struct mut_request_msg msg;
    memset(&msg, 0, sizeof(msg));
    agg_build_mut_request(&agg, &s1, 1.0f, &msg);

    if (msg.type != MSG_MUT_REQ)
        FAIL("test_build_mut_request", "msg.type != MSG_MUT_REQ");

    if (msg.deferred_reward != 1.0f)
        FAIL("test_build_mut_request", "deferred_reward mismatch");

    /* current_entry changed from 0 → 5, so queue_cur_changed must be 1 */
    if (msg.queue_cur_changed != 1)
        FAIL("test_build_mut_request", "queue_cur_changed should be 1");

    /* coverage_vec must have at least one non-zero byte */
    int cov_set = 0;
    for (int i = 0; i < 16; i++) if (msg.coverage_vec[i]) cov_set = 1;
    if (!cov_set)
        FAIL("test_build_mut_request", "coverage_vec is all zero unexpectedly");

    PASS("test_build_mut_request");
    return 0;
}

/* ---- Test 7: REW-2 Global coverage prevents alternating path churn ---- */

static int test_rew2_alternating_paths(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t pathA[AFL_BITMAP_BYTES], pathB[AFL_BITMAP_BYTES];
    memset(pathA, 0, sizeof(pathA));
    memset(pathB, 0, sizeof(pathB));
    pathA[100] = 1;  /* Path A covers edge 100 */
    pathB[200] = 1;  /* Path B covers edge 200 */

    afl_snapshot_t sA = { .trace_bits = pathA, .bitmap_size = AFL_BITMAP_BYTES };
    afl_snapshot_t sB = { .trace_bits = pathB, .bitmap_size = AFL_BITMAP_BYTES };

    /* Exec 1: Path A (first time) -> should get novelty reward */
    float r1 = agg_compute_reward(&agg, &sA);
    if (r1 <= 0.0f || agg.last_delta_cov != 1)
        FAIL("test_rew2_alternating_paths", "Exec 1 (Path A) should have delta_cov=1");

    /* Exec 2: Path B (first time) -> should get novelty reward */
    float r2 = agg_compute_reward(&agg, &sB);
    if (r2 <= 0.0f || agg.last_delta_cov != 1)
        FAIL("test_rew2_alternating_paths", "Exec 2 (Path B) should have delta_cov=1");

    /* Exec 3: Path A again -> ALREADY in global_bitmap, must produce 0 novelty! */
    float r3 = agg_compute_reward(&agg, &sA);
    if (agg.last_delta_cov != 0 || !floats_close(r3, 0.0f, 1e-5f))
        FAIL("test_rew2_alternating_paths",
             "Exec 3 (Path A repeat) must yield delta_cov=0 and reward=0 (REW-2)");

    /* Exec 4: Path B again -> ALREADY in global_bitmap, must produce 0 novelty! */
    float r4 = agg_compute_reward(&agg, &sB);
    if (agg.last_delta_cov != 0 || !floats_close(r4, 0.0f, 1e-5f))
        FAIL("test_rew2_alternating_paths",
             "Exec 4 (Path B repeat) must yield delta_cov=0 and reward=0 (REW-2)");

    PASS("test_rew2_alternating_paths");
    return 0;
}

/* ---- Test 8: REW-4 State decoupling & seed transition attribution ------ */

static int test_rew4_state_decoupling(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm[AFL_BITMAP_BYTES];
    memset(bm, 0, sizeof(bm));

    /* Step 1: Normal execution of Seed 0 */
    afl_snapshot_t s1 = {
        .trace_bits    = bm,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 0,
        .current_entry = 0,
    };
    float r1 = agg_compute_reward(&agg, &s1);
    (void)r1;
    if (agg.last_fuzzed_entry != 0 || agg.last_entry_changed != 0 || agg.last_found_crash != 0)
        FAIL("test_rew4_state_decoupling", "Step 1: Expected fuzzed_entry=0, changed=0, crash=0");

    struct mut_request_msg m1;
    agg_build_mut_request(&agg, &s1, 0.0f, &m1);
    if (m1.queue_cur_changed != 0)
        FAIL("test_rew4_state_decoupling", "Step 1: queue_cur_changed should be 0");

    /* Step 2: Seed 0 execution triggers a crash */
    afl_snapshot_t s2 = {
        .trace_bits    = bm,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 1,
        .current_entry = 0,
    };
    agg_compute_reward(&agg, &s2);
    if (agg.last_found_crash != 1)
        FAIL("test_rew4_state_decoupling", "Step 2: last_found_crash should be 1 (REW-4)");
    if (agg.last_fuzzed_entry != 0)
        FAIL("test_rew4_state_decoupling", "Step 2: last_fuzzed_entry should be 0");

    /* Step 3: AFL++ switches to Seed 1 */
    afl_snapshot_t s3 = {
        .trace_bits    = bm,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 1,
        .current_entry = 1,
    };
    agg_compute_reward(&agg, &s3);
    if (agg.last_fuzzed_entry != 0)
        FAIL("test_rew4_state_decoupling", "Step 3: last_fuzzed_entry must attribute to Seed 0 (REW-4)");
    if (agg.last_entry_changed != 1)
        FAIL("test_rew4_state_decoupling", "Step 3: last_entry_changed should be 1 (REW-4)");

    struct mut_request_msg m3;
    agg_build_mut_request(&agg, &s3, 0.0f, &m3);
    if (m3.queue_cur_changed != 1)
        FAIL("test_rew4_state_decoupling", "Step 3: queue_cur_changed must be 1 for PPO done flag (REW-4)");

    /* Step 4: Continued execution on Seed 1 */
    afl_snapshot_t s4 = {
        .trace_bits    = bm,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 1,
        .current_entry = 1,
    };
    agg_compute_reward(&agg, &s4);
    if (agg.last_fuzzed_entry != 1)
        FAIL("test_rew4_state_decoupling", "Step 4: last_fuzzed_entry must be Seed 1");
    if (agg.last_entry_changed != 0)
        FAIL("test_rew4_state_decoupling", "Step 4: last_entry_changed should be 0");

    struct mut_request_msg m4;
    agg_build_mut_request(&agg, &s4, 0.0f, &m4);
    if (m4.queue_cur_changed != 0)
        FAIL("test_rew4_state_decoupling", "Step 4: queue_cur_changed should be 0");

    PASS("test_rew4_state_decoupling");
    return 0;
}

/* ---- Test 9: DOC-1 Enriched 64-D operator blocks & reserved slots ----- */

static int test_doc1_enriched_state_blocks(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm0[AFL_BITMAP_BYTES], bm1[AFL_BITMAP_BYTES];
    memset(bm0, 0, sizeof(bm0));
    memset(bm1, 0, sizeof(bm1));
    bm1[50] = 1; /* 1 new bit */

    afl_snapshot_t s0 = { .trace_bits = bm0, .bitmap_size = AFL_BITMAP_BYTES, .current_entry = 0 };
    afl_snapshot_t s1 = { .trace_bits = bm1, .bitmap_size = AFL_BITMAP_BYTES, .current_entry = 0 };

    /* Step 0 (dry-run before any operator completed): last-op block must be all-zero */
    float r0 = agg_compute_reward(&agg, &s0);
    struct mut_request_msg m0;
    agg_build_mut_request(&agg, &s0, r0, &m0);
    for (int i = 0; i < 16; i++) {
        if (m0.history_vec[HIST_LAST_OP_OFFSET + i] != 0.0f)
            FAIL("test_doc1_enriched_state_blocks", "Initial last-op slice must be all-zero");
    }

    /* Step 1: Operator 5 executes and discovers new coverage (bm1) */
    float r1 = agg_compute_reward(&agg, &s1);
    (void)r1;
    agg_update_history(&agg, 5);
    if (!floats_close(agg.history[HIST_USAGE_OFFSET + 5], 1.0f - USAGE_EMA_BETA, 1e-6f))
        FAIL("test_doc1_enriched_state_blocks", "Bounded usage EMA mismatch after 1st op");
    if (!floats_close(agg.history[HIST_SUCCESS_OFFSET + 5], 1.0f - SUCCESS_EMA_BETA, 1e-6f))
        FAIL("test_doc1_enriched_state_blocks", "Success EMA mismatch on coverage gain");
    if (agg.op_exec_counts[5] != 1 || agg.op_exec_counts[2] != 0)
        FAIL("test_doc1_enriched_state_blocks", "op_exec_counts must distinguish tested vs untested");
    if (agg.history[HIST_LAST_OP_OFFSET + 5] != 1.0f)
        FAIL("test_doc1_enriched_state_blocks", "last-op one-hot not set at index 5");

    /* Step 2: Operator 5 executes again with 0 new coverage -> success EMA decays, last-op stays 5;
     * then Operator 2 executes with 0 new coverage -> op 5 success EMA unchanged, last-op moves to 2 */
    float r2 = agg_compute_reward(&agg, &s1);
    (void)r2;
    agg_update_history(&agg, 5);
    float op5_succ_after_fail = agg.history[HIST_SUCCESS_OFFSET + 5];
    if (op5_succ_after_fail >= (1.0f - SUCCESS_EMA_BETA))
        FAIL("test_doc1_enriched_state_blocks", "Op 5 success EMA must decay on zero-coverage step");

    agg_compute_reward(&agg, &s1);
    agg_update_history(&agg, 2);
    if (!floats_close(agg.history[HIST_SUCCESS_OFFSET + 5], op5_succ_after_fail, 1e-7f))
        FAIL("test_doc1_enriched_state_blocks", "Non-executed operator success EMA must stay unchanged");
    if (agg.history[HIST_LAST_OP_OFFSET + 5] != 0.0f || agg.history[HIST_LAST_OP_OFFSET + 2] != 1.0f)
        FAIL("test_doc1_enriched_state_blocks", "last-op one-hot must move cleanly from 5 to 2");

    /* Verify reserved slots across all blocks stay strictly 0.0f */
    if (agg.history[14] != 0.0f || agg.history[15] != 0.0f ||
        agg.history[30] != 0.0f || agg.history[31] != 0.0f ||
        agg.history[46] != 0.0f || agg.history[47] != 0.0f ||
        agg.history[HIST_TELEM_OFFSET + LIVE_TELEM_RESERVED] != 0.0f)
        FAIL("test_doc1_enriched_state_blocks", "Reserved slots must remain 0.0f");

    PASS("test_doc1_enriched_state_blocks");
    return 0;
}

/* ---- Test 10: DOC-1 Real campaign telemetry & seed-local reset -------- */

static int test_doc1_telemetry_and_seed_reset(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm[AFL_BITMAP_BYTES];
    memset(bm, 0, sizeof(bm));
    bm[7] = 0x0F; /* 4 bits set */

    afl_snapshot_t s1 = {
        .trace_bits       = bm,
        .bitmap_size      = AFL_BITMAP_BYTES,
        .saved_crashes    = 2,
        .saved_hangs      = 1,
        .current_entry    = 0,
        .queued_items     = 250,
        .cycles_wo_finds  = 5,
        .cur_seed_len     = 1024,
        .cur_seed_exec_us = 2500,
    };

    float r1 = agg_compute_reward(&agg, &s1);
    agg_update_history(&agg, 1);

    struct mut_request_msg m1;
    agg_build_mut_request(&agg, &s1, r1, &m1);

    const float *telem = &m1.history_vec[HIST_TELEM_OFFSET];
    if (telem[LIVE_TELEM_COV_DENSITY] <= 0.0f || telem[LIVE_TELEM_COV_DENSITY] > 1.0f)
        FAIL("test_doc1_telemetry_and_seed_reset", "COV_DENSITY out of (0, 1]");
    if (!floats_close(telem[LIVE_TELEM_QUEUE_DEPTH], 0.25f, 1e-5f))
        FAIL("test_doc1_telemetry_and_seed_reset", "QUEUE_DEPTH scaling mismatch");
    if (!floats_close(telem[LIVE_TELEM_SEED_LEN_NORM], 0.25f, 1e-5f))
        FAIL("test_doc1_telemetry_and_seed_reset", "SEED_LEN_NORM scaling mismatch");
    if (telem[LIVE_TELEM_SEED_EXEC_PROG] <= 0.0f)
        FAIL("test_doc1_telemetry_and_seed_reset", "SEED_EXEC_PROG should be > 0 after op on seed 0");

    /* Switch to seed 1 -> seed-local progress must reset to 0.0f */
    afl_snapshot_t s2 = s1;
    s2.current_entry = 1;
    float r2 = agg_compute_reward(&agg, &s2);
    agg_update_history(&agg, 3);
    struct mut_request_msg m2;
    agg_build_mut_request(&agg, &s2, r2, &m2);
    if (m2.history_vec[HIST_TELEM_OFFSET + LIVE_TELEM_SEED_EXEC_PROG] != 0.0f)
        FAIL("test_doc1_telemetry_and_seed_reset", "Seed-local progress must reset to 0 on seed switch");

    PASS("test_doc1_telemetry_and_seed_reset");
    return 0;
}

/* ---- Test 11: PPO-9 Disaggregated outcome fields in MSG_MUT_REQ ------- */

static int test_ppo9_mut_req_outcome_fields(void)
{
    if (sizeof(struct mut_request_msg) != 283)
        FAIL("test_ppo9_mut_req_outcome_fields", "sizeof(struct mut_request_msg) must be 283 bytes");

    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm0[AFL_BITMAP_BYTES], bm1[AFL_BITMAP_BYTES];
    memset(bm0, 0, sizeof(bm0));
    memset(bm1, 0, sizeof(bm1));
    bm1[0] = 0x07; /* 3 novel bits */

    afl_snapshot_t s0 = { .trace_bits = bm0, .bitmap_size = AFL_BITMAP_BYTES, .saved_crashes = 0 };
    afl_snapshot_t s1 = { .trace_bits = bm1, .bitmap_size = AFL_BITMAP_BYTES, .saved_crashes = 1 };

    agg_compute_reward(&agg, &s0);
    float r1 = agg_compute_reward(&agg, &s1);

    struct mut_request_msg msg;
    agg_build_mut_request(&agg, &s1, r1, &msg);
    if (msg.delta_edges != 3 || msg.found_crash != 1)
        FAIL("test_ppo9_mut_req_outcome_fields", "delta_edges=3 and found_crash=1 expected in MSG_MUT_REQ");

    PASS("test_ppo9_mut_req_outcome_fields");
    return 0;
}

/* ---- Main ------------------------------------------------------------- */

int main(void)
{
    int failures = 0;

    failures += test_zero_reward();
    failures += test_crash_novelty_reward();
    failures += test_fold_nonzero();
    failures += test_no_double_count();
    failures += test_history_decay();
    failures += test_build_mut_request();
    failures += test_rew2_alternating_paths();
    failures += test_rew4_state_decoupling();
    failures += test_doc1_enriched_state_blocks();
    failures += test_doc1_telemetry_and_seed_reset();
    failures += test_ppo9_mut_req_outcome_fields();

    if (failures == 0) {
        printf("\n[PASS] Aggregator synthetic unit tests succeeded. (%d/11)\n",
               11 - failures);
        return 0;
    } else {
        fprintf(stderr, "\n[FAIL] %d test(s) failed.\n", failures);
        return 1;
    }
}
