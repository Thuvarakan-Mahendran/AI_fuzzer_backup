/*
 * operators.c – 18-operator C mutation pool implementation (ENV-2 & ENV-10).
 *
 * Strategy (which operator) is chosen by PPO; offset and endianness choices
 * use rand() inside this module.  All multi-byte reads/writes use unaligned-
 * safe memcpy() and strict length/max_size bounds checks.
 */

#include "operators.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static const char *const k_op_names[TOTAL_OPERATORS] = {
    "bitflip_1",
    "bitflip_2",
    "bitflip_4",
    "byteflip_1",
    "byteflip_2",
    "byteflip_4",
    "arith_inc_8",
    "arith_dec_8",
    "arith_inc_16",
    "arith_dec_16",
    "interesting_8",
    "block_del",
    "block_ins",
    "splice",
    "arith_inc_32",
    "arith_dec_32",
    "interesting_16",
    "interesting_32",
};

const char *mutator_op_name(uint16_t op)
{
    if (op < TOTAL_OPERATORS)
        return k_op_names[op];
    return "unknown_op";
}

/* Safe random offset within [0, limit) */
static inline size_t rand_off(size_t limit)
{
    return (limit > 1U) ? ((size_t)rand() % limit) : 0U;
}

static inline uint16_t bswap16_u(uint16_t v)
{
    return (uint16_t)((v >> 8) | (v << 8));
}

static inline uint32_t bswap32_u(uint32_t v)
{
    return ((v & 0xFF000000U) >> 24) |
           ((v & 0x00FF0000U) >> 8)  |
           ((v & 0x0000FF00U) << 8)  |
           ((v & 0x000000FFU) << 24);
}

/* XOR a window of bytes with mask, clamped to buffer bounds */
static inline void xor_window(uint8_t *buf, size_t off, size_t len,
                               size_t size, uint8_t mask)
{
    size_t max_len = (off < size) ? (size - off) : 0U;
    if (len > max_len)
        len = max_len;
    for (size_t i = 0; i < len; i++)
        buf[off + i] ^= mask;
}

/* Flip `nbits` consecutive bits starting at byte `byte_off`, bit `bit_start` */
static inline void flip_bits(uint8_t *buf, size_t size, int nbits)
{
    if (size == 0U)
        return;
    size_t byte_off  = rand_off(size);
    int    bit_start = rand() % 8;
    for (int b = 0; b < nbits; b++) {
        size_t bi = byte_off + (size_t)((bit_start + b) / 8);
        if (bi >= size)
            break;
        buf[bi] ^= (uint8_t)(1u << ((bit_start + b) % 8));
    }
}

size_t mutate_apply(uint16_t op, uint8_t *buf, size_t size,
                    const uint8_t *add_buf, size_t add_size,
                    size_t max_size)
{
    if (!buf || size == 0U || max_size == 0U)
        return 0U;

    if (size > max_size)
        size = max_size;

    size_t off;

    switch ((mutator_op_t)op) {

    /* ---- Bit flips --------------------------------------------------- */
    case OP_BITFLIP_1_1:
        flip_bits(buf, size, 1);
        return size;

    case OP_BITFLIP_2_1:
        flip_bits(buf, size, 2);
        return size;

    case OP_BITFLIP_4_1:
        flip_bits(buf, size, 4);
        return size;

    /* ---- Byte flips -------------------------------------------------- */
    case OP_BYTEFLIP_1:
        buf[rand_off(size)] ^= 0xFFU;
        return size;

    case OP_BYTEFLIP_2:
        off = rand_off(size);
        xor_window(buf, off, 2U, size, 0xFFU);
        return size;

    case OP_BYTEFLIP_4:
        off = rand_off(size);
        xor_window(buf, off, 4U, size, 0xFFU);
        return size;

    /* ---- 8-bit & 16-bit Arithmetic ----------------------------------- */
    case OP_ARITH_INC_8:
        buf[rand_off(size)] += 1U;
        return size;

    case OP_ARITH_DEC_8:
        buf[rand_off(size)] -= 1U;
        return size;

    case OP_ARITH_INC_16:
        if (size >= 2U) {
            off = rand_off(size - 1U);
            uint16_t val;
            memcpy(&val, buf + off, sizeof(val));
            if (rand() & 1)
                val = bswap16_u((uint16_t)(bswap16_u(val) + 1U));
            else
                val = (uint16_t)(val + 1U);
            memcpy(buf + off, &val, sizeof(val));
        } else {
            buf[0] += 1U;
        }
        return size;

    case OP_ARITH_DEC_16:
        if (size >= 2U) {
            off = rand_off(size - 1U);
            uint16_t val;
            memcpy(&val, buf + off, sizeof(val));
            if (rand() & 1)
                val = bswap16_u((uint16_t)(bswap16_u(val) - 1U));
            else
                val = (uint16_t)(val - 1U);
            memcpy(buf + off, &val, sizeof(val));
        } else {
            buf[0] -= 1U;
        }
        return size;

    /* ---- 8-bit Interesting values ------------------------------------ */
    case OP_INTERESTING_8:
        buf[rand_off(size)] =
            (uint8_t)MUT_INTERESTING_8[rand() % MUT_INTERESTING_8_LEN];
        return size;

    /* ---- Block operations -------------------------------------------- */
    case OP_BLOCK_DEL:
        if (size > 2U) {
            off = rand_off(size - 1U);
            size_t max_del = size - off - 1U; /* always leave >= 1 byte */
            if (max_del == 0U)
                max_del = 1U;
            size_t del_len = 1U + ((size_t)rand() % max_del);
            if (off + del_len > size)
                del_len = size - off;
            if (del_len < size) {
                memmove(buf + off, buf + off + del_len, size - (off + del_len));
                return size - del_len;
            }
        }
        return size;

    case OP_BLOCK_INS:
        if (size < max_size) {
            off = rand_off(size + 1U);
            if (off < size)
                memmove(buf + off + 1U, buf + off, size - off);
            buf[off] = (uint8_t)rand();
            return size + 1U;
        }
        buf[rand_off(size)] ^= (uint8_t)(1U + (rand() % 255));
        return size;

    /* ---- Splice ------------------------------------------------------- */
    case OP_SPLICE:
        if (add_buf && add_size > 0U && size < max_size) {
            size_t room     = max_size - size;
            size_t copy_len = (add_size < room) ? add_size : room;
            memcpy(buf + size, add_buf, copy_len);
            return size + copy_len;
        }
        buf[rand_off(size)] ^= 0x55U;
        return size;

    /* ---- 32-bit Arithmetic (ENV-2) ----------------------------------- */
    case OP_ARITH_INC_32:
        if (size >= 4U) {
            off = rand_off(size - 3U);
            uint32_t val;
            memcpy(&val, buf + off, sizeof(val));
            if (rand() & 1)
                val = bswap32_u(bswap32_u(val) + 1U);
            else
                val = val + 1U;
            memcpy(buf + off, &val, sizeof(val));
        } else if (size >= 2U) {
            off = rand_off(size - 1U);
            uint16_t val;
            memcpy(&val, buf + off, sizeof(val));
            val = (uint16_t)(val + 1U);
            memcpy(buf + off, &val, sizeof(val));
        } else {
            buf[0] += 1U;
        }
        return size;

    case OP_ARITH_DEC_32:
        if (size >= 4U) {
            off = rand_off(size - 3U);
            uint32_t val;
            memcpy(&val, buf + off, sizeof(val));
            if (rand() & 1)
                val = bswap32_u(bswap32_u(val) - 1U);
            else
                val = val - 1U;
            memcpy(buf + off, &val, sizeof(val));
        } else if (size >= 2U) {
            off = rand_off(size - 1U);
            uint16_t val;
            memcpy(&val, buf + off, sizeof(val));
            val = (uint16_t)(val - 1U);
            memcpy(buf + off, &val, sizeof(val));
        } else {
            buf[0] -= 1U;
        }
        return size;

    /* ---- 16-bit & 32-bit Interesting values (ENV-2) ------------------ */
    case OP_INTERESTING_16:
        if (size >= 2U) {
            off = rand_off(size - 1U);
            uint16_t val = (uint16_t)MUT_INTERESTING_16[rand() % MUT_INTERESTING_16_LEN];
            if (rand() & 1)
                val = bswap16_u(val);
            memcpy(buf + off, &val, sizeof(val));
        } else {
            buf[0] = (uint8_t)MUT_INTERESTING_8[rand() % MUT_INTERESTING_8_LEN];
        }
        return size;

    case OP_INTERESTING_32:
        if (size >= 4U) {
            off = rand_off(size - 3U);
            uint32_t val = (uint32_t)MUT_INTERESTING_32[rand() % MUT_INTERESTING_32_LEN];
            if (rand() & 1)
                val = bswap32_u(val);
            memcpy(buf + off, &val, sizeof(val));
        } else if (size >= 2U) {
            off = rand_off(size - 1U);
            uint16_t val = (uint16_t)MUT_INTERESTING_16[rand() % MUT_INTERESTING_16_LEN];
            if (rand() & 1)
                val = bswap16_u(val);
            memcpy(buf + off, &val, sizeof(val));
        } else {
            buf[0] = (uint8_t)MUT_INTERESTING_8[rand() % MUT_INTERESTING_8_LEN];
        }
        return size;

    default:
        buf[rand_off(size)] ^= 0x55U;
        return size;
    }
}
