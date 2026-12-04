/*
 * operators.h – Expanded 18-operator C mutation pool (ENV-2 & ENV-10).
 *
 * Operators 0..13 preserve their original IDs; operators 14..17 add general-
 * purpose 32-bit arithmetic and 16/32-bit interesting-value mutations.
 *
 * ACTION_DIM in ppo_scheduler/config.py defaults to TOTAL_OPERATORS (18).
 */

#ifndef OPERATORS_H
#define OPERATORS_H

#include <stdint.h>
#include <stddef.h>

/* -------------------------------------------------------------------------
 * Operator enumeration (18-action PPO space, ENV-2)
 * ------------------------------------------------------------------------- */
typedef enum {
    OP_BITFLIP_1_1    =  0,  /* Flip 1 bit at a random byte offset            */
    OP_BITFLIP_2_1    =  1,  /* Flip 2 consecutive bits                       */
    OP_BITFLIP_4_1    =  2,  /* Flip 4 consecutive bits (nybble)              */
    OP_BYTEFLIP_1     =  3,  /* XOR one byte with 0xFF                        */
    OP_BYTEFLIP_2     =  4,  /* XOR two consecutive bytes with 0xFF           */
    OP_BYTEFLIP_4     =  5,  /* XOR four consecutive bytes with 0xFF          */
    OP_ARITH_INC_8    =  6,  /* Add 1 to a random byte (uint8 wrap)           */
    OP_ARITH_DEC_8    =  7,  /* Subtract 1 from a random byte                 */
    OP_ARITH_INC_16   =  8,  /* Add 1 to a random uint16                      */
    OP_ARITH_DEC_16   =  9,  /* Subtract 1 from a random uint16               */
    OP_INTERESTING_8  = 10,  /* Replace a byte with an 8-bit interesting val  */
    OP_BLOCK_DEL      = 11,  /* Delete a random-length byte block             */
    OP_BLOCK_INS      = 12,  /* Insert a random byte at a random offset       */
    OP_SPLICE         = 13,  /* Append bytes from add_buf (cross-seed splice) */
    OP_ARITH_INC_32   = 14,  /* Add 1 to a random uint32 (ENV-2)              */
    OP_ARITH_DEC_32   = 15,  /* Subtract 1 to a random uint32 (ENV-2)         */
    OP_INTERESTING_16 = 16,  /* Replace 2 bytes with 16-bit interesting val   */
    OP_INTERESTING_32 = 17,  /* Replace 4 bytes with 32-bit interesting val   */
    TOTAL_OPERATORS   = 18   /* Sentinel — do not use as an action ID         */
} mutator_op_t;

/* General-purpose interesting values (standard boundary integers only;
 * no benchmark-specific magic constants per ENV-2 Step 2). */
static const int8_t MUT_INTERESTING_8[] = {
    -128, -1, 0, 1, 16, 32, 64, 100, 127
};
#define MUT_INTERESTING_8_LEN \
    ((int)(sizeof(MUT_INTERESTING_8) / sizeof(MUT_INTERESTING_8[0])))

static const int16_t MUT_INTERESTING_16[] = {
    -32768, -129, 128, 255, 256, 512, 1000, 1024, 4096, 32767
};
#define MUT_INTERESTING_16_LEN \
    ((int)(sizeof(MUT_INTERESTING_16) / sizeof(MUT_INTERESTING_16[0])))

static const int32_t MUT_INTERESTING_32[] = {
    (int32_t)0x80000000U, -100663046, -32769, 32768, 65535, 65536,
    100663045, 2147483647
};
#define MUT_INTERESTING_32_LEN \
    ((int)(sizeof(MUT_INTERESTING_32) / sizeof(MUT_INTERESTING_32[0])))

const char *mutator_op_name(uint16_t op);

size_t mutate_apply(uint16_t op, uint8_t *buf, size_t size,
                    const uint8_t *add_buf, size_t add_size,
                    size_t max_size);

#endif /* OPERATORS_H */
