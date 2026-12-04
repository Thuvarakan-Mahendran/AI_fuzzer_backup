/*
 * harness_uart.c – AFL++ fuzzing harness for the async UART RX driver
 *
 * Supports both AFL++ persistent stdin mode (argc <= 1, __AFL_LOOP(1000))
 * and direct file argument mode (argc > 1).
 *
 * Enforces NDEBUG-immune cross-architecture safety invariants (ENV-8) while
 * keeping recoverable slab-starvation conditions non-crashing.
 */

#include <unistd.h>
#include <fcntl.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "include/zephyr_compat.h"

/* AddressSanitizer options: disable leak detection for AFL++ persistent loop */
const char *__asan_default_options(void)
{
    return "detect_leaks=0";
}

extern void   uart_mock_inject(const uint8_t *data, size_t len);
extern void   uart_mock_process(void);
extern size_t uart_mock_claimed_total(void);
extern bool   uart_mock_all_consumed(void);

#define HARNESS_BUF_SIZE   640U

#define HARNESS_INVARIANT(cond)                                               \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "[UART_HARNESS_INVARIANT] %s:%d: %s\n",           \
                    __FILE__, __LINE__, #cond);                               \
            abort();                                                          \
        }                                                                     \
    } while (0)

static void check_post_conditions(size_t injected)
{
    size_t claimed = uart_mock_claimed_total();
    bool   consumed = uart_mock_all_consumed();

    /* ENV-8: Genuine internal accounting corruption invariants:
     * 1. After the bounded 4096-iteration drain loop in uart_mock_process(),
     *    pending_bytes across sub-buffers MUST reach 0.
     * 2. Total claimed bytes can never exceed total injected bytes.
     * Note: claimed < injected (due to recoverable slab starvation when all 4
     * sub-buffers fill before a 0xFF poll) is normal and must NOT abort. */
    HARNESS_INVARIANT(consumed);
    HARNESS_INVARIANT(claimed <= injected);
}

void fuzz_uart_entry_fd(int fd)
{
    static uint8_t input_buf[HARNESS_BUF_SIZE];

    ssize_t n = read(fd, input_buf, sizeof(input_buf));
    if (n < 0) {
        uart_mock_inject(input_buf, 0U);
        uart_mock_process();
        check_post_conditions(0U);
        return;
    }

    uart_mock_inject(input_buf, (size_t)n);
    uart_mock_process();
    check_post_conditions((size_t)n);
}

int main(int argc, char **argv)
{
#ifdef __AFL_HAVE_MANUAL_CONTROL
    __AFL_INIT();
    while (__AFL_LOOP(1000)) {
        if (argc > 1 && argv[1] != NULL) {
            int fd = open(argv[1], O_RDONLY);
            if (fd >= 0) {
                fuzz_uart_entry_fd(fd);
                close(fd);
            }
        } else {
            fuzz_uart_entry_fd(STDIN_FILENO);
        }
    }
#else
    if (argc > 1 && argv[1] != NULL) {
        int fd = open(argv[1], O_RDONLY);
        if (fd < 0)
            return 1;
        fuzz_uart_entry_fd(fd);
        close(fd);
    } else {
        fuzz_uart_entry_fd(STDIN_FILENO);
    }
#endif
    return 0;
}
