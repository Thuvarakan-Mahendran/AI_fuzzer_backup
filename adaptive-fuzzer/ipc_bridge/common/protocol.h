/*
 * protocol.h – Binary IPC wire protocol between the C mutator and the
 *              Python PPO / DL daemons (Schema v3: ENV-2 + ENV-3).
 *
 * All structs are __attribute__((packed)) to guarantee zero-copy
 * serialization compatible with Python's struct.unpack / np.frombuffer.
 *
 * Transport: UNIX domain socket, SOCK_SEQPACKET
 * Socket paths:
 *   PPO: DEFAULT_SOCKET_PATH (/tmp/afl_ai_bridge.sock)
 *   DL : DL_SOCKET_PATH      (/tmp/afl_dl_bridge.sock)
 *
 * Message flow:
 *   C → Python : MSG_MUT_REQ      (198-D PPO state + outcomes, 308 bytes)
 *   Python → C : MSG_MUT_RESP     (single operator ID 0..17, 3 bytes)
 *   C → Python : MSG_SEED_QUERY   (execution trace for seed query, 2057 bytes)
 *   Python → C : MSG_SEED_VERD    (accept/skip verdict + Q-value, 6 bytes)
 *   C → Python : MSG_TRACE_SUBMIT (seed_id + /dev/shm trace path, 261 bytes)
 *   Python → C : MSG_TRACE_SCORE  (Q-value + accept verdict, 6 bytes)
 *   C → Python : MSG_DL_REWARD    (seed outcome feedback + bug indicator, 15 bytes)
 */

#ifndef PROTOCOL_H
#define PROTOCOL_H

#include <stdint.h>

#define IPC_PROTOCOL_SCHEMA_VERSION 3

/* -------------------------------------------------------------------------
 * Socket paths & limits
 * ------------------------------------------------------------------------- */
#define DEFAULT_SOCKET_PATH "/tmp/afl_ai_bridge.sock"
#define DL_SOCKET_PATH      "/tmp/afl_dl_bridge.sock"
#define TRACE_PATH_MAX      256
#define TRACE_STEPS_MAX     512

/* PPO Schema v3 dimensions (ENV-2: 18 operators -> 3*18 + 16 = 70 history floats) */
#define IPC_HISTORY_FLOATS  70

/* -------------------------------------------------------------------------
 * Message type tag (first byte of every message)
 * ------------------------------------------------------------------------- */
typedef enum {
    MSG_MUT_REQ      = 0x01,   /* C → Python: PPO state + deferred reward   */
    MSG_MUT_RESP     = 0x02,   /* Python → C: scheduled operator ID         */
    MSG_SEED_QUERY   = 0x03,   /* C → Python: execution trace for DL scorer */
    MSG_SEED_VERD    = 0x04,   /* Python → C: seed prioritization verdict   */
    MSG_TRACE_SUBMIT = 0x05,   /* C → Python: seed_id + trace path          */
    MSG_TRACE_SCORE  = 0x06,   /* Python → C: Q-value + accept verdict      */
    MSG_DL_REWARD    = 0x07    /* C → Python: seed outcome reward feedback  */
} msg_type_t;

/* -------------------------------------------------------------------------
 * Trace step — one branch/edge sample within an execution trace
 * ------------------------------------------------------------------------- */
struct trace_step {
    uint16_t edge_id;        /* Branch identifier (AFL++ XOR-hash of src/dst) */
    uint8_t  hit_count_bin;  /* Logarithmic hit-count bucket [0..7]           */
    uint8_t  fault_flags;    /* Bit 0: crash, Bit 1: hang, Bit 2: timeout     */
} __attribute__((packed));

/* -------------------------------------------------------------------------
 * MSG_SEED_QUERY – C → Python (Total size: 2057 bytes)
 * ------------------------------------------------------------------------- */
struct seed_query_msg {
    uint8_t           type;                       /* MSG_SEED_QUERY (0x03)   */
    uint32_t          seed_id;                    /* Monotonic queue ID      */
    uint32_t          trace_len;                  /* Valid entries in steps[] */
    struct trace_step steps[TRACE_STEPS_MAX];     /* Execution trace buffer  */
} __attribute__((packed));

/* -------------------------------------------------------------------------
 * MSG_SEED_VERD – Python → C (Total size: 6 bytes)
 * ------------------------------------------------------------------------- */
struct seed_verdict_msg {
    uint8_t  type;      /* MSG_SEED_VERD (0x04)                              */
    float    q_value;   /* Estimated long-term utility Q(s,a); for logging   */
    uint8_t  accept;    /* 1 = proceed with fuzzing; 0 = skip/deprioritize   */
} __attribute__((packed));

/* -------------------------------------------------------------------------
 * MSG_TRACE_SUBMIT – C → Python (Total size: 261 bytes)
 * ------------------------------------------------------------------------- */
struct trace_submit_msg {
    uint8_t  type;                        /* MSG_TRACE_SUBMIT (0x05)         */
    uint32_t seed_id;                     /* Monotonic queue ID / entry idx  */
    char     trace_path[TRACE_PATH_MAX];  /* Path to trace file in /dev/shm  */
} __attribute__((packed));

/* -------------------------------------------------------------------------
 * MSG_TRACE_SCORE – Python → C (Total size: 6 bytes)
 * ------------------------------------------------------------------------- */
struct trace_score_msg {
    uint8_t  type;      /* MSG_TRACE_SCORE (0x06)                            */
    float    q_value;   /* Estimated Q(seed) utility for queue ranking       */
    uint8_t  accept;    /* 1 = proceed with fuzzing; 0 = skip/deprioritize   */
} __attribute__((packed));

/* -------------------------------------------------------------------------
 * MSG_DL_REWARD – C → Python (ENV-3 extended)
 *
 * Total size: 1 + 4 + 4 + 1 + 1 + 4 = 15 bytes.
 * ------------------------------------------------------------------------- */
struct dl_reward_msg {
    uint8_t  type;           /* MSG_DL_REWARD (0x07)                        */
    uint32_t seed_id;        /* Seed queue index that was fuzzed            */
    uint32_t delta_edges;    /* New coverage bitmap edges discovered        */
    uint8_t  found_crash;    /* 1 if newly saved AFL++ crash observed       */
    uint8_t  found_new_bug;  /* 1 if first sighting of validated bug ID     */
    uint32_t total_execs;    /* Cumulative campaign executions counter      */
} __attribute__((packed));

/* -------------------------------------------------------------------------
 * MSG_MUT_REQ – C → Python (Schema v3: ENV-2 198-D + ENV-3 bug outcome)
 *
 *   coverage_vec[16]  = 128 binary bits packed into 16 bytes (state[0:128])
 *   history_vec[70]   = 70 float32 values covering:
 *                         [0:18]  operator usage   (state[128:146])
 *                         [18:36] operator success (state[146:164])
 *                         [36:54] last-op one-hot  (state[164:182])
 *                         [54:70] campaign telem.  (state[182:198])
 * Total size: 1 + 4 + 16 + 280 + 1 + 4 + 1 + 1 = 308 bytes.
 * ------------------------------------------------------------------------- */
struct mut_request_msg {
    uint8_t  type;                            /* MSG_MUT_REQ (0x01)               */
    float    deferred_reward;                 /* R_{t-1} from aggregator          */
    uint8_t  coverage_vec[16];                /* 128 coverage bits (16 bytes)     */
    float    history_vec[IPC_HISTORY_FLOATS]; /* 70-D mutation history + telem    */
    uint8_t  queue_cur_changed;               /* 1 if AFL++ switched queue seed   */
    uint32_t delta_edges;                     /* New cumulative edges from R_{t-1}*/
    uint8_t  found_crash;                     /* 1 if preceding exec saved crash  */
    uint8_t  found_new_bug;                   /* 1 if preceding exec hit new bug  */
} __attribute__((packed));

/* -------------------------------------------------------------------------
 * MSG_MUT_RESP – Python → C (Total size: 3 bytes)
 * ------------------------------------------------------------------------- */
struct mut_response_msg {
    uint8_t  type;    /* MSG_MUT_RESP (0x02)                        */
    uint16_t action;  /* Selected Operator ID (0..17)               */
} __attribute__((packed));

#endif /* PROTOCOL_H */
