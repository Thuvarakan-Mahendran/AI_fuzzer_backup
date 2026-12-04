/*
 * lava_bug_hook.h – Target-side shared-memory LAVA bug event hook (ENV-3).
 *
 * Included exclusively in the main LAVA-M utility translation units
 * (base64.c, md5sum.c, uniq.c, who.c) so that:
 *   1. __lava_bug_shm_init() runs once before AFL++ forkserver startup.
 *   2. lava_shm_record_bug() records triggered bug IDs into MAP_SHARED memory
 *      without forcing artificial crashes (no raise(SIGSEGV) or exit(0)).
 */

#ifndef LAVA_BUG_HOOK_H
#define LAVA_BUG_HOOK_H

#include <config.h>
#include <stdint.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include "../../ipc_bridge/common/lava_bug_shm.h"

static volatile lava_bug_shm_t *__lava_shm_region = (volatile lava_bug_shm_t *)0;
static int __lava_shm_init_done = 0;

static void __attribute__((constructor, unused)) __lava_bug_shm_init(void)
{
    if (__lava_shm_init_done)
        return;
    __lava_shm_init_done = 1;

    const char *shm_path = getenv(LAVA_BUG_SHM_ENV);
    if (!shm_path || !shm_path[0])
        return;

    int fd = open(shm_path, O_RDWR);
    if (fd < 0)
        return;

    void *addr = mmap((void *)0, sizeof(lava_bug_shm_t),
                      PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (addr == MAP_FAILED)
        return;

    volatile lava_bug_shm_t *hdr = (volatile lava_bug_shm_t *)addr;
    if (hdr->magic != LAVA_BUG_SHM_MAGIC || hdr->version != LAVA_BUG_SHM_VERSION) {
        munmap(addr, sizeof(lava_bug_shm_t));
        return;
    }
    __lava_shm_region = hdr;
}

static inline void __attribute__((unused)) lava_shm_record_bug(unsigned int bug_num)
{
    if (!__lava_shm_init_done)
        __lava_bug_shm_init();

    volatile lava_bug_shm_t *shm = __lava_shm_region;
    if (!shm)
        return;

    __atomic_fetch_add(&shm->total_events, 1ULL, __ATOMIC_RELAXED);

    uint32_t cur_cnt = __atomic_load_n(&shm->count, __ATOMIC_ACQUIRE);
    if (cur_cnt > LAVA_BUG_MAX_PER_EXEC)
        cur_cnt = LAVA_BUG_MAX_PER_EXEC;

    for (uint32_t i = 0; i < cur_cnt; i++) {
        if (shm->bug_ids[i] == (uint32_t)bug_num)
            return;
    }

    if (cur_cnt < LAVA_BUG_MAX_PER_EXEC) {
        shm->bug_ids[cur_cnt] = (uint32_t)bug_num;
        __atomic_store_n(&shm->count, cur_cnt + 1U, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&shm->overflow, 1U, __ATOMIC_RELEASE);
    }
}

#endif /* LAVA_BUG_HOOK_H */
