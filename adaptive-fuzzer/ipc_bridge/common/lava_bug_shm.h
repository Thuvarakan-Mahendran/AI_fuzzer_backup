/*
 * lava_bug_shm.h – Shared-memory bug-event observation channel (ENV-3).
 *
 * Enables LAVA-M target processes (inside AFL++ forkserver children) to
 * report triggered bug IDs directly into a MAP_SHARED memory region owned
 * by the custom mutator, without altering target termination semantics
 * (no artificial raise(SIGSEGV) or forced exit).
 *
 * Lifecycle:
 *   1. Mutator creates and mmaps file at path in LAVA_BUG_SHM_PATH before
 *      AFL++ launches the forkserver.
 *   2. Target attaches once in a __attribute__((constructor)) initializer
 *      (via lava_compat.h) before the forkserver freezes at main().
 *   3. Before each mutated execution, mutator clears count/overflow and
 *      increments exec_seq.
 *   4. During execution, lava_get() calls lava_shm_record_bug(bug_num),
 *      atomically recording distinct bug IDs in shared memory (surviving
 *      both clean exit(0) and downstream natural crashes).
 */

#ifndef LAVA_BUG_SHM_H
#define LAVA_BUG_SHM_H

#include <stdint.h>

#define LAVA_BUG_SHM_MAGIC     0x4C415641U /* "LAVA" */
#define LAVA_BUG_SHM_VERSION   1U
#define LAVA_BUG_MAX_PER_EXEC  64U
#define LAVA_BUG_SHM_ENV       "LAVA_BUG_SHM_PATH"

typedef struct {
    uint32_t magic;                          /* LAVA_BUG_SHM_MAGIC            */
    uint32_t version;                        /* LAVA_BUG_SHM_VERSION          */
    uint64_t exec_seq;                       /* Monotonic execution sequence  */
    uint32_t count;                          /* Distinct bug IDs in bug_ids[] */
    uint8_t  overflow;                       /* 1 if >64 distinct bugs hit    */
    uint8_t  reserved[3];
    uint32_t bug_ids[LAVA_BUG_MAX_PER_EXEC]; /* Distinct triggered bug IDs    */
    uint64_t total_events;                   /* Cumulative raw trigger count  */
} lava_bug_shm_t;

#endif /* LAVA_BUG_SHM_H */
