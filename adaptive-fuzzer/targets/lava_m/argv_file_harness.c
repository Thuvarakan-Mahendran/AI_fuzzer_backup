/*
 * argv_file_harness.c – command-line + file fuzzing harness for LAVA-M utilities.
 *
 * Lets the fuzzer mutate the utility's options as well as its input file.
 * Invoked by AFL++ as:   fuzzer_<util>_argv @@
 *
 * Fuzzed input format:
 *
 *     arg1 \0 arg2 \0 ... argN \0 \0 <file bytes...>
 *     └──────── options ────────┘    └─ file content ─┘
 *
 *   - The first "\0\0" separates the options from the file content.
 *   - "\0\0" at offset 0 means "no options".
 *   - No "\0\0" at all: the whole input is file content and DEFAULT_ARGS are
 *     used (for base64: "-d", i.e. the standard LAVA-M invocation).
 *
 * The file content is written to a private temp file whose path is appended as
 * the last argument, then control passes to the utility's real main(), which
 * is renamed to lava_real_main at link time (objcopy --redefine-sym).
 *
 * This file is compiled WITHOUT AFL instrumentation so the harness itself adds
 * no edges to the coverage map; only the utility's code is measured.
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef UTIL_NAME
#define UTIL_NAME "base64"
#endif
#ifndef DEFAULT_ARG
#define DEFAULT_ARG "-d"
#endif

#define MAX_INPUT  (1u << 20)
#define MAX_ARGS   16

extern int lava_real_main(int argc, char **argv);

static char g_tmp_path[64];

static void cleanup_tmp(void)
{
    if (g_tmp_path[0])
        unlink(g_tmp_path);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <fuzzed-input-file>\n", argv[0]);
        return 2;
    }

    static unsigned char buf[MAX_INPUT + 1];
    size_t len = 0;
    int in = open(argv[1], O_RDONLY);
    if (in < 0)
        return 2;
    ssize_t r;
    while (len < MAX_INPUT && (r = read(in, buf + len, MAX_INPUT - len)) > 0)
        len += (size_t)r;
    close(in);
    buf[len] = 0;

    /* Locate the "\0\0" options/content separator. */
    size_t sep = len;
    for (size_t i = 0; i + 1 < len; i++) {
        if (buf[i] == 0 && buf[i + 1] == 0) {
            sep = i;
            break;
        }
    }

    char *new_argv[MAX_ARGS + 3];
    int n = 0;
    new_argv[n++] = (char *)UTIL_NAME;

    const unsigned char *content;
    size_t content_len;

    if (sep == len) {
        /* No separator: standard invocation, whole input is the file. */
        new_argv[n++] = (char *)DEFAULT_ARG;
        content = buf;
        content_len = len;
    } else {
        /* Options are NUL-terminated strings in buf[0 .. sep]. */
        size_t p = 0;
        while (p < sep && n < MAX_ARGS + 1) {
            new_argv[n++] = (char *)buf + p;
            p += strlen((char *)buf + p) + 1;
        }
        content = buf + sep + 2;
        content_len = len - (sep + 2);
    }

    snprintf(g_tmp_path, sizeof(g_tmp_path), "/dev/shm/afl_argv_%d", (int)getpid());
    int out = open(g_tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out < 0)
        return 2;
    size_t off = 0;
    while (off < content_len) {
        ssize_t w = write(out, content + off, content_len - off);
        if (w <= 0)
            break;
        off += (size_t)w;
    }
    close(out);
    atexit(cleanup_tmp);

    new_argv[n++] = g_tmp_path;
    new_argv[n] = NULL;

    return lava_real_main(n, new_argv);
}
