# Technical Audit and Operational Guide: LAVA-M Corpus Modifications and Framework Integration

This document provides a comprehensive technical audit of the files inside [`lava_corpus/LAVA-M/`](file:///home/captainalan2/Research/lava_corpus/LAVA-M), specifically across the four GNU Coreutils 8.24 benchmark utilities:
* [`lava_corpus/LAVA-M/base64/coreutils-8.24-lava-safe/`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/base64/coreutils-8.24-lava-safe)
* [`lava_corpus/LAVA-M/md5sum/coreutils-8.24-lava-safe/`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/md5sum/coreutils-8.24-lava-safe)
* [`lava_corpus/LAVA-M/uniq/coreutils-8.24-lava-safe/`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/uniq/coreutils-8.24-lava-safe)
* [`lava_corpus/LAVA-M/who/coreutils-8.24-lava-safe/`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/who/coreutils-8.24-lava-safe)

It answers in detail **why those changes exist**, **whether they were made explicitly by us**, **how they benefit the baseline adaptive fuzzing framework**, and **where and when these files are used (compilation vs. fuzzing vs. bug evaluation)**.

---

## Executive Summary Matrix

| Question | Forensic Finding & Technical Answer |
| :--- | :--- |
| **What are the changes inside `coreutils-8.24-lava-safe`?** | The changes consist of **synthetic vulnerability injections**, **dynamic taint-collection hooks**, and **Autotools header deletions/regenerations**. |
| **Why were those changes made?** | To transform standard GNU Coreutils 8.24 into the **LAVA-M benchmark corpus** by injecting thousands of verifiable synthetic vulnerabilities guarded by magic-byte comparison constraints. |
| **Were those changes made explicitly by us?** | **NO.** These changes were **never made by us**. They are the original, official benchmark artifacts created and distributed uncommitted by Tim Leek and Brendan Dolan-Gavitt (MIT Lincoln Laboratory & NYU) in **November 2015 / June 2016**. |
| **How are those changes useful for the framework?** | They provide a **ground-truth synthetic bug benchmark** with 2,265 known, numbered vulnerabilities. This stress-tests the adaptive fuzzer’s Reinforcement Learning (PPO) mutation strategy and Deep Learning branch distance optimizer against hard multi-byte comparisons. |
| **Where are these folders used: fuzzing or compiling?** | **Compiling & Evaluation:** Pristine source files in [`lava_corpus/`](file:///home/captainalan2/Research/lava_corpus) were copied into [`adaptive-fuzzer/targets/lava_m/`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m) where they are compiled by `afl-clang-fast` into `fuzzer_*` binaries. During **fuzzing**, AFL++ executes strictly against the compiled ELF binaries in `build/native/`; the source directory is not accessed. Post-fuzzing, `validated_bugs` is used to grade bug discovery rates. |

---

## Part 1: Detailed Breakdown of the Changes Inside `coreutils-8.24-lava-safe`

Running `git status` or `git diff` inside any of the four `coreutils-8.24-lava-safe` directories reveals four distinct categories of uncommitted changes against commit `9bc156b9`:

```
coreutils-8.24-lava-safe/
├── src/
│   ├── base64.c, md5sum.c, uniq.c, who.c  ← Category 1: Bug trigger & payload injection
├── lib/
│   ├── readutmp.c, linebuffer.c, md5.c   ← Category 2: Input taint collection hooks
│   ├── config.h                          ← Category 3: Host ./configure regenerated settings
│   └── stdio.h, unistd.h, alloca.h ...   ← Category 3: Autotools clean header deletions
└── btrace.log, Makefile, config.status   ← Category 4: MIT Lincoln Lab build & taint logs
```

### Category 1: Injected Synthetic Vulnerabilities and Magic Payloads

In the main utility source files ([`src/base64.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/base64/coreutils-8.24-lava-safe/src/base64.c), [`src/md5sum.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/md5sum/coreutils-8.24-lava-safe/src/md5sum.c), [`src/uniq.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/uniq/coreutils-8.24-lava-safe/src/uniq.c), [`src/who.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/who/coreutils-8.24-lava-safe/src/who.c)), LAVA injected:

1. **Bug Query and Notification Functions (`lava_get`)**:
   ```c
   #define SWAP_UINT32(x) (((x) >> 24) | (((x) & 0x00FF0000) >> 8) | (((x) & 0x0000FF00) << 8) | ((x) << 24))

   unsigned int lava_get(unsigned int bug_num) {
       if (0x6c617661 - bug_num == lava_val[bug_num] ||
           SWAP_UINT32(0x6c617661 - bug_num) == lava_val[bug_num]) {
           dprintf(1, "Successfully triggered bug %d, crashing now!\n", bug_num);
       }
       return lava_val[bug_num];
   }
   ```
   * Notice the magic constant `0x6c617661`: In ASCII hexadecimal, `0x6c 0x61 0x76 0x61` spells `"lava"`.
   * When an input testcase successfully injects the required magic bytes corresponding to `0x6c617661 - bug_num`, the program prints the success notification and deliberately crashes.

2. **Controlled Vulnerability Sites**:
   In [`src/base64.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/base64/coreutils-8.24-lava-safe/src/base64.c#L242):
   ```c
   // Original:
   ok = base64_decode_ctx (&ctx, inbuf, (k == 0 ? sum : 0), outbuf, &n);

   // LAVA modified:
   ok = base64_decode_ctx (&ctx + (lava_get(253)) * (0x6c617564 == (lava_get(253)) || 0x6475616c == (lava_get(253))),
                           inbuf + (lava_get(255)) * (0x6c617562 == (lava_get(255)) || 0x6275616c == (lava_get(255))),
                           (k == 0 ? sum : 0), outbuf, &n);
   ```
   * If bug 253 is triggered (`lava_get(253)` matches `0x6c617564` / `"laud"`), the context pointer is corrupted with an out-of-bounds offset, crashing the process.
   * If bug 255 is triggered (`lava_get(255)` matches `0x6c617562` / `"laub"`), the input buffer pointer is corrupted.

---

### Category 2: Input Taint-Collection Harvesters

For synthetic bugs to be triggerable by input files, the program must copy bytes from the input stream into the global array `lava_val[1000000]`. LAVA injected hundreds of taint harvesters into Gnulib helper modules:

* In [`lib/readutmp.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/who/coreutils-8.24-lava-safe/lib/readutmp.c#L105-L140) (used by `who`):
  ```c
  if (((u))) {
      int lava_3954 = 0;
      lava_3954 |= ((unsigned char *) &((u)->ut_addr_v6))[0] << (0*8);
      lava_3954 |= ((unsigned char *) &((u)->ut_addr_v6))[1] << (1*8);
      lava_3954 |= ((unsigned char *) &((u)->ut_addr_v6))[2] << (2*8);
      lava_3954 |= ((unsigned char *) &((u)->ut_addr_v6))[3] << (3*8);
      lava_set(3954, lava_3954);
  }
  ```
* In [`lib/linebuffer.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/uniq/coreutils-8.24-lava-safe/lib/linebuffer.c#L85-L105) (used by `uniq`):
  Harvests input line buffer bytes and sets `lava_set(130, lava_130)`, `lava_set(112, lava_112)`, etc.
* In [`lib/md5.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/md5sum/coreutils-8.24-lava-safe/lib/md5.c#L93-L105) (used by `md5sum`):
  Corrupts `memcpy` offsets in `set_uint32()` and `md5_read_ctx()` when bugs 356, 359, 362, 365, or 368 are triggered.

---

### Category 3: Gnulib Header Deletions and Configuration Sync

Running `git status` shows dozens of `deleted: lib/stdio.h`, `deleted: lib/unistd.h`, `deleted: lib/alloca.h`, and `modified: lib/config.h`.

* **Why they are marked deleted:** In November 2015, Tim Leek ran a build on his machine and committed the resulting working tree to Git (`commit 9bc156b9`). This commit mistakenly included autogenerated Gnulib header files.
* When the authors prepared the distribution archive by running `make clean` / `make distclean`, Autotools removed those generated headers.
* Because those generated headers had been tracked in Git, removing them left them in a `deleted:` state in the repository working tree. When `./configure` is run during compilation, Autotools automatically regenerates only the specific headers required by the host operating system.

---

### Category 4: Untracked MIT Lincoln Laboratory Build Logs

In the root of each utility directory sits an untracked file named `btrace.log`. Inspecting it reveals:
```json
{"cwd":"/nas/tleek/lava/base64/base64/bugs/0/coreutils-8.24-lava-safe","pidlist":[31748,...],"argv":["make"]}
{"cwd":"/nas/tleek/lava/base64/base64/bugs/0/coreutils-8.24-lava-safe","pidlist":[31748,...],"argv":["gzip","--help"]}
```
This is the build-trace log produced by the PANDA dynamic analysis toolchain running on the `/nas/tleek/` network storage at MIT Lincoln Laboratory during the original bug injection process in 2015.

---

## Part 2: Attribution Analysis: Did We Make These Changes?

**NO. We did NOT make any of these changes in `lava_corpus/`.**

Forensic evidence confirms that `lava_corpus/` is the verbatim upstream benchmark package:

1. **File Modification Timestamps:**
   Checking filesystem metadata on [`src/base64.c`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/base64/coreutils-8.24-lava-safe/src/base64.c):
   ```text
   Modify: 2015-11-13 03:41:58.000000000 +0530
   Birth:  2026-10-01 16:13:04.830147405 +0530  (Date cloned/unpacked on this machine)
   ```
   The source files have remained completely untouched since November 13, 2015.

2. **Git Commit History:**
   The last commit in each repository is:
   ```text
   commit 9bc156b9f768284e793dbf68b29e5c926e6b53a7
   Author: Tim Leek <tleek@ll.mit.edu>
   Date:   Wed Nov 4 13:14:42 2015 -0500
   Subject: Add compile_commands.json and instrument main.
   ```

3. **Explicit Project Policy:**
   As documented in [`adaptive-fuzzer/Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L183-L186) and [`adaptive-fuzzer/targets/lava_m/Actions.md`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/Actions.md#L59-L60):
   > *"Source trees live in targets/lava_m/\<util\>/coreutils-8.24-lava-safe/ and are copies of the originals; the upstream corpus is never modified."*

4. **Where Our Changes Actually Live:**
   When we ported LAVA-M to build with Modern Clang and glibc 2.35+ (Ubuntu 22.04), we did not modify `lava_corpus/`. Instead, we:
   * Copied the trees into [`adaptive-fuzzer/targets/lava_m/`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m).
   * Applied the Ubuntu 22.04 portability header [`adaptive-fuzzer/targets/lava_m/lava_compat.h`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/lava_compat.h).
   * Injected `-DSLOW_BUT_NO_HACKS=1` into `adaptive-fuzzer/Makefile` to bypass glibc 2.35+ `_IO_ftrylockfile` removals.
   * Patched [`lib/fseeko.c`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/base64/coreutils-8.24-lava-safe/lib/fseeko.c) inside the target build copy only.

---

## Part 3: Why These Changes Are Useful for the Framework

The baseline adaptive fuzzer is designed to solve difficult branch conditions using Reinforcement Learning (PPO) and Deep Learning gradient guidance. The LAVA-M modifications provide the essential benchmark criteria:

```
+-------------------------------------------------------------------------------------------------+
|                                 LAVA-M BENCHMARK VALIDATION                                      |
|                                                                                                 |
|   +-------------------+        Mutated Input         +---------------------------------------+  |
|   |    PPO Mutator    | ===========================> |         fuzzer_base64 (ELF)           |  |
|   |  & DL Optimizer   |   Satisfies "lava" - bug_id  |  (Injected Bugs: 44 Validated Sites)  |  |
|   +-------------------+                              +---------------------------------------+  |
|                                                                          |                      |
|                                                                          v Crash Triggered      |
|   +-------------------+                              +---------------------------------------+  |
|   | Ground-Truth Bug  | <=========================== | "Successfully triggered bug 253,      |  |
|   |   Scorecard       |   Matched against            |  crashing now!"                       |  |
|   |  (e.g., 42/44)    |   validated_bugs             +---------------------------------------+  |
|   +-------------------+                                                                         |
+-------------------------------------------------------------------------------------------------+
```

### 1. Known Ground-Truth Vulnerabilities
Unlike real-world software where the total number of bugs is unknown, LAVA-M provides an exact mathematical ground truth. The files [`validated_bugs`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/base64/validated_bugs) catalog exactly how many bugs exist:
* **`base64`**: 44 injected bugs
* **`md5sum`**: 57 injected bugs
* **`uniq`**: 28 injected bugs
* **`who`**: 2,136 injected bugs
* **Total**: **2,265 ground-truth bugs** across the benchmark suite.

### 2. Rigorous Stress-Testing of RL/DL Mutation Policies
Each bug is guarded by a multi-byte constraint check:
$$\text{input\_bytes} = \text{0x6c617661} - \text{bug\_num}$$
Standard random mutation (e.g. AFL++ havoc) has a very low probability of guessing a specific 4-byte integer in a large input stream ($1 \text{ in } 2^{32}$).
* The **PPO Mutator** learns which sequence of byte-replacement and dictionary insertions yields highest reward.
* The **Deep Learning Branch Optimizer** calculates distance gradients toward the branch target.
* Fuzzing LAVA-M provides empirical proof that the RL/DL modules outperform random mutation.

### 3. Automated Bug Attribution
When a bug is triggered, `dprintf` outputs `Successfully triggered bug X`. This eliminates ambiguity between distinct bugs and false positives, allowing automated scoring of fuzzer performance over 24-hour campaigns.

---

## Part 4: Where and When Are These Folders Used: Compiling vs. Fuzzing

The files and folders in [`lava_corpus/`](file:///home/captainalan2/Research/lava_corpus) and [`adaptive-fuzzer/targets/lava_m/`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m) participate in specific stages of the pipeline:

```
[ lava_corpus/LAVA-M/ ] (Upstream Source Archive & Evaluation Oracle)
       |
       |  1. One-time copy & seed staging
       v
[ adaptive-fuzzer/targets/lava_m/ ] (Build Workspace)
       |
       |  2. COMPILATION: make lava (afl-clang-fast + Autotools)
       v
[ adaptive-fuzzer/build/native/fuzzer_* ] (Instrumented ELF Binaries)
       |
       |  3. FUZZING CAMPAIGN: afl-fuzz -i corpus/ -o fuzzing_out/ -- ./fuzzer_*
       v
[ adaptive-fuzzer/fuzzing_out/crashes/ ] (Discovered Crash Testcases)
       |
       |  4. POST-FUZZING VALIDATION: validate.sh & validated_bugs
       v
[ Final Benchmark Score: Bugs Found / Total Injected ]
```

### 1. During Compilation (`make lava`)
* **What is used:** The source tree copies inside [`adaptive-fuzzer/targets/lava_m/`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m) and the compatibility header [`lava_compat.h`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m/lava_compat.h).
* **How it works:** [`adaptive-fuzzer/Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/Makefile#L190-L295) runs `./configure` and `make` using `afl-clang-fast` to compile:
  * `build/native/fuzzer_base64`
  * `build/native/fuzzer_md5sum`
  * `build/native/fuzzer_uniq`
  * `build/native/fuzzer_who`
* [`lava_corpus/`](file:///home/captainalan2/Research/lava_corpus) is **not touched** during compilation; it serves only as the pristine upstream backup.

### 2. During Fuzzing Campaigns (`make fuzz_lava_*`)
* **What is used:** **Only the compiled binary** in [`adaptive-fuzzer/build/native/fuzzer_*`](file:///home/captainalan2/Research/adaptive-fuzzer/build/native) and the seed inputs in [`adaptive-fuzzer/corpus/lava_*`](file:///home/captainalan2/Research/adaptive-fuzzer/corpus).
* **How it works:** `afl-fuzz` starts the binary in native forkserver mode.
* **The source trees ([`lava_corpus/`](file:///home/captainalan2/Research/lava_corpus) and [`adaptive-fuzzer/targets/lava_m/`](file:///home/captainalan2/Research/adaptive-fuzzer/targets/lava_m)) are NOT accessed or executed during fuzzing.** The binary runs as a standalone ELF process.

### 3. Post-Fuzzing Bug Evaluation
* **What is used:**
  * [`lava_corpus/LAVA-M/<util>/validated_bugs`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/base64/validated_bugs): The ground-truth reference list of bug IDs.
  * [`lava_corpus/LAVA-M/<util>/validate.sh`](file:///home/captainalan2/Research/lava_corpus/LAVA-M/base64/validate.sh): The validation harness script.
* **How it works:** After a campaign finishes, crashing inputs in `fuzzing_out/test_lava_<util>/default/crashes/` are executed against the binary to extract triggered bug numbers and calculate the final benchmark score (e.g. `Validated 42 / 44 bugs`).

---

## Summary

1. The changes inside `lava_corpus/LAVA-M/*/coreutils-8.24-lava-safe` are **synthetic vulnerability injections (`lava_get`), taint harvesters (`lava_set`), and Gnulib Autotools cleanup deletions**.
2. **We did not make those changes.** They are the authentic, uncommitted 2015/2016 benchmark files published by MIT Lincoln Laboratory.
3. They are critical to the research because they provide **2,265 verifiable ground-truth bugs guarded by magic-byte checks** that rigorously measure the efficiency of our RL and DL mutation models.
4. **Usage:**
   * **Compilation:** Source code is compiled once into `build/native/fuzzer_*`.
   * **Fuzzing:** Fuzzing runs strictly against the compiled binaries; source folders are idle.
   * **Evaluation:** Reference files (`validated_bugs`) are used post-fuzzing to grade bug detection performance.
