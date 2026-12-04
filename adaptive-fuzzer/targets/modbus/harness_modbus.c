/*
 * harness_modbus.c – AFL++ fuzzing harness for the Modbus RTU parser
 *
 * Connects the fuzzer's mutated byte stream to the standalone Modbus RTU
 * frame-processing logic exposed by modbus_rtu.c.
 *
 * Supports both:
 *   1. AFL++ persistent stdin mode (argc <= 1, __AFL_LOOP(1000))
 *   2. Direct file argument mode (argc > 1, e.g. smoke tests or @@ replay)
 *
 * Enforces NDEBUG-immune cross-architecture safety invariants (ENV-8).
 */

#include <unistd.h>
#include <fcntl.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* Local Zephyr compatibility shim */
#include "include/zephyr_compat.h"

/* AddressSanitizer options: disable leak detection for AFL++ persistent loop */
const char *__asan_default_options(void)
{
    return "detect_leaks=0";
}

extern void modbus_rtu_fuzz_inject(const uint8_t *data, size_t len);

#define HARNESS_BUF_SIZE  512U

#define HARNESS_INVARIANT(cond)                                               \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "[MODBUS_HARNESS_INVARIANT] %s:%d: %s\n",         \
                    __FILE__, __LINE__, #cond);                               \
            abort();                                                          \
        }                                                                     \
    } while (0)

static void verify_modbus_post_invariants(void)
{
    const struct modbus_context *ctx = modbus_rtu_get_context();
    HARNESS_INVARIANT(ctx != NULL);
    HARNESS_INVARIANT(ctx->cfg != NULL);
    HARNESS_INVARIANT(ctx->cfg->uart_buf_ctr <= MODBUS_MAX_FRAME_SIZE);
    HARNESS_INVARIANT(ctx->rx_adu.length <= sizeof(ctx->rx_adu.data));
    HARNESS_INVARIANT(ctx->tx_adu.length <= sizeof(ctx->tx_adu.data));
}

void fuzz_target_entry_fd(int fd)
{
    static uint8_t input_buf[HARNESS_BUF_SIZE];

    ssize_t n = read(fd, input_buf, sizeof(input_buf));
    if (n <= 0) {
        modbus_rtu_fuzz_inject(input_buf, 0U);
        return;
    }

    modbus_rtu_fuzz_inject(input_buf, (size_t)n);
    verify_modbus_post_invariants();
}

int main(int argc, char **argv)
{
#ifdef __AFL_HAVE_MANUAL_CONTROL
    __AFL_INIT();
    while (__AFL_LOOP(1000)) {
        if (argc > 1 && argv[1] != NULL) {
            int fd = open(argv[1], O_RDONLY);
            if (fd >= 0) {
                fuzz_target_entry_fd(fd);
                close(fd);
            }
        } else {
            fuzz_target_entry_fd(STDIN_FILENO);
        }
    }
#else
    if (argc > 1 && argv[1] != NULL) {
        int fd = open(argv[1], O_RDONLY);
        if (fd < 0)
            return 1;
        fuzz_target_entry_fd(fd);
        close(fd);
    } else {
        fuzz_target_entry_fd(STDIN_FILENO);
    }
#endif
    return 0;
}
