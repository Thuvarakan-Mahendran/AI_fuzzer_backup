/*
 * mutator.h – AFL++ custom mutator state structure.
 *
 * One mutator_state_t is allocated in afl_custom_init() and freed in
 * afl_custom_deinit().  It persists across the entire fuzzing campaign.
 *
 * Networking is fully decoupled into ipc_client_t from ipc_bridge.
 */

#ifndef MUTATOR_H
#define MUTATOR_H

#include "../../AFLplusplus/include/afl-fuzz.h"
#include "protocol.h"
#include "aggregator.h"
#include "operators.h"
#include "socket_client.h"
#include "trace_collector.h"

/* Maximum frame size passed to the mutator.
 * Set to 256 to match the Modbus RTU frame cap used in this project.
 * Increase if targeting larger protocols. */
#define MUTATOR_MAX_SIZE 256

/* Default receive timeout (ms) for synchronous PPO updates (PPO-5 & PPO-6 Step 4).
 * Overridable at runtime via AFL_PPO_TIMEOUT_MS environment variable. */
#define PPO_IPC_TIMEOUT_MS 10000

/* -------------------------------------------------------------------------
 * mutator_state_t – Persistent per-campaign mutator state
 * ------------------------------------------------------------------------- */
typedef struct {
    afl_state_t   *afl;                /* Pointer to live AFL++ state (not owned)   */
    aggregator_t   agg;                /* Feedback aggregator (snapshot + history)  */
    ipc_client_t  *ipc;                /* Decoupled IPC client handle for PPO       */
    ipc_client_t  *dl_ipc;             /* Decoupled IPC client handle for DL daemon */
    trace_buffer_t trace_buf;          /* Buffer for storing execution traces       */

    uint8_t       *out_buf;            /* Heap buffer for the mutated output frame  */
    size_t         max_size;           /* Hard cap on output size (MUTATOR_MAX_SIZE)*/
    uint16_t       last_action;        /* Last scheduled and applied operator ID    */
    uint8_t        has_pending_action; /* 1 once at least one mutation was scheduled*/
} mutator_state_t;

/* -------------------------------------------------------------------------
 * AFL++ Custom Mutator API entry points
 * ------------------------------------------------------------------------- */
mutator_state_t *afl_custom_init(afl_state_t *afl, unsigned int seed);

/* Hook invoked upon adding and calibrating a new queue entry (DL-3 fix) */
uint8_t afl_custom_queue_new_entry(mutator_state_t *data,
                                   const uint8_t *filename_new_queue,
                                   const uint8_t *filename_orig_queue);

/* Hook invoked before fuzzing a selected seed */
uint8_t afl_custom_queue_get(mutator_state_t *data, const uint8_t *filename);

size_t afl_custom_fuzz(mutator_state_t *data, uint8_t *buf, size_t buf_size,
                       uint8_t **out_buf, uint8_t *add_buf,
                       size_t add_buf_size, size_t max_size);

void afl_custom_deinit(mutator_state_t *data);

#endif /* MUTATOR_H */
