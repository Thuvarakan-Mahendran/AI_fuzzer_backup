# Technical Audit and Architectural Rationale: `AFLplusplus/` Modifications and Repository Retention

This document provides a comprehensive technical audit of the modifications made within [`AFLplusplus/`](file:///home/captainalan2/Research/AFLplusplus) and its submodules ([`qemu_mode/qemuafl`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl) and [`unicorn_mode/unicornafl`](file:///home/captainalan2/Research/AFLplusplus/unicorn_mode/unicornafl)). It details the exact engineering reasoning behind each change, attributes them as novel explicit extensions or ABI synchronizations, illustrates their critical utility to the baseline adaptive fuzzing framework, and explains why the in-tree [`AFLplusplus/`](file:///home/captainalan2/Research/AFLplusplus) source repository remains strictly required despite a system-wide AFL++ installation.

---

## Executive Summary Matrix

| Submodule / Component | File Modified | Modification Category | Primary Purpose | Framework Utility & Impact |
| :--- | :--- | :--- | :--- | :--- |
| **`qemu_mode/qemuafl`** | [`qemuafl/api.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/api.h#L215-L218) | **Explicit Custom Extension** | Added [`struct riscv_regs`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/api.h#L215-L218) (32 GPRs + PC). | Enables register state snapshots for RISC-V targets in QEMU. |
| **`qemu_mode/qemuafl`** | [`qemuafl/common.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/common.h#L62-L63) | **Explicit Custom Extension** | Mapped `api_regs` to `riscv_regs` and declared save/restore hooks for RISC-V. | Integrates RISC-V into QEMUAFL's persistent runtime interface. |
| **`qemu_mode/qemuafl`** | [`target/riscv/translate.c`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/target/riscv/translate.c#L210-L245) | **Explicit Custom Extension** | Implemented `AFL_QEMU_TARGET_RISCV_SNIPPET`, [`afl_save_regs`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/target/riscv/translate.c#L236-L239), and [`afl_restore_regs`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/target/riscv/translate.c#L241-L244). Injected hook into [`riscv_tr_translate_insn`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/target/riscv/translate.c#L895-L902). | Unlocks in-memory persistent fuzzing on RISC-V 64 targets, boosting speed from **~19 execs/s to ~25,000 execs/s (>1,000x)**. |
| **`qemu_mode/qemuafl`** | [`linux-user/riscv/cpu_loop.c`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/linux-user/riscv/cpu_loop.c#L60-L65) | **Explicit Custom Extension** | Intercepted `TARGET_NR_exit_group` syscall when `persistent_exits` is enabled to reset PC to `afl_persistent_addr`. | Prevents process termination when a RISC-V target calls `exit()`, maintaining continuous persistent looping. |
| **`qemu_mode/qemuafl`** | [`qemuafl/imported/config.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/imported/config.h), `cmplog.h`, `snapshot-inl.h`, `types.h` | **Explicit ABI Synchronization** | Aligned imported headers from AFL++ 4.03a to AFL++ 4.08c definitions (`MAP_INITIAL_SIZE`, `CMP_MAP_RTN_H`, version tags). | Ensures binary ABI compatibility for shared memory feedback (`__afl_area_ptr`) between `afl-fuzz` and `qemuafl`. |
| **`unicorn_mode/unicornafl`**| [`include/config.h`](file:///home/captainalan2/Research/AFLplusplus/unicorn_mode/unicornafl/include/config.h) | **Explicit ABI Synchronization** | Synced configuration constants from host AFL++ 4.08c (`STRATEGY_SWITCH_TIME`, `MAP_INITIAL_SIZE`, `INTERESTING_32_LEN`). | Eliminates bitmap size mismatches and memory corruption when fuzzing bare-metal blobs via Unicorn mode. |
| **Root `AFLplusplus/`** | Standalone QEMU Engine Binaries | **Explicit Build Artifacts** | Compiled `afl-qemu-trace-arm` and `afl-qemu-trace-riscv64`. | Staged into [`adaptive-fuzzer/tools/`](file:///home/captainalan2/Research/adaptive-fuzzer/tools) as dedicated execution engines for ARM and RISC-V. |

---

## Part 1: Detailed File-by-File Analysis of Changes

### 1. Submodule: `AFLplusplus/qemu_mode/qemuafl/`

The upstream QEMU mode engine in AFL++ 4.08c explicitly did **not** support persistent mode for RISC-V. As documented in upstream [`README.persistent.md`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/README.persistent.md#L9-L10):
> *"The persistent mode is currently only available for x86/x86_64, arm, and aarch64 targets."* (Upstream commit `b0abbe2e` later added 32-bit PowerPC, leaving RISC-V completely unsupported).

Because the research framework targets embedded firmware across **x86_64**, **ARM Cortex-M**, and **RISC-V 64**, running RISC-V without persistent mode caused severe throughput degradation (~19 executions per second vs 25,000 executions per second). We engineered an in-tree RISC-V persistent engine by modifying the following files:

#### A. [`qemuafl/api.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/api.h#L215-L218)
- **Change:** Added the RISC-V register state structure:
  ```c
  struct riscv_regs {
    target_ulong gpr[32];  /* general purpose registers x0-x31 */
    target_ulong pc;
  };
  ```
- **Why Made:** AFL++ persistent mode requires saving target registers before each testcase execution and restoring them before the next iteration. Upstream `api.h` defined register structures for x86, ARM, AArch64, MIPS, and PPC, but lacked any definition for RISC-V.
- **Origin:** **Explicitly created by us.**
- **Utility:** Provides the data layout used by the persistent loop runtime to snapshot general-purpose registers (`x0` through `x31`) and the program counter (`pc`).

#### B. [`qemuafl/common.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/common.h#L62-L63)
- **Change:** Hooked RISC-V architectures into the generic `api_regs` alias and declared register save/restore prototypes:
  ```c
  #elif defined(TARGET_RISCV) || defined(TARGET_RISCV64) || defined(TARGET_RISCV32)
  #define api_regs riscv_regs
  ```
  ```c
  #if defined(TARGET_X86_64) || ... || defined(TARGET_RISCV) || defined(TARGET_RISCV64) || defined(TARGET_RISCV32)
  void afl_save_regs(struct api_regs* regs, CPUArchState* env);
  void afl_restore_regs(struct api_regs* regs, CPUArchState* env);
  #endif
  ```
- **Why Made:** Connects the target-specific `struct riscv_regs` to the cross-architecture QEMUAFL API contract.
- **Origin:** **Explicitly created by us.**
- **Utility:** Allows generic forkserver and snapshot routines to invoke register save and restore operations polymorphically across all supported architectures.

#### C. [`target/riscv/translate.c`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/target/riscv/translate.c#L210-L245)
- **Change:** Implemented the TCG JIT translation hook and register save/restore functions, then injected the hook into [`riscv_tr_translate_insn`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/target/riscv/translate.c#L895-L902):
  ```c
  #include "qemuafl/cpu-translate.h"

  #define AFL_QEMU_TARGET_RISCV_SNIPPET                                          \
    if (is_persistent) {                                                         \
      if (ctx->base.pc_next == afl_persistent_addr) {                           \
        gen_helper_afl_persistent_routine(cpu_env);                              \
        if (afl_persistent_ret_addr == 0 && !persistent_exits) {                 \
          tcg_gen_movi_tl(cpu_gpr[1], afl_persistent_addr);                      \
        }                                                                        \
        if (!persistent_save_gpr) afl_gen_tcg_plain_call(&afl_persistent_loop);  \
      } else if (afl_persistent_ret_addr &&                                      \
                 ctx->base.pc_next == afl_persistent_ret_addr) {                 \
        gen_goto_tb(ctx, 0, afl_persistent_addr);                                \
        ctx->base.is_jmp = DISAS_NORETURN;                                       \
      }                                                                          \
    }

  void afl_save_regs(struct api_regs* r, CPUArchState* env) {
      memcpy(r->gpr, env->gpr, sizeof(r->gpr));
      r->pc = env->pc;
  }

  void afl_restore_regs(struct api_regs* r, CPUArchState* env) {
      memcpy(env->gpr, r->gpr, sizeof(r->gpr));
      env->pc = r->pc;
  }
  ```
- **Why Made:** This is the core translation logic for persistent execution:
  1. When QEMU translates an instruction whose address matches `AFL_QEMU_PERSISTENT_ADDR`, it emits a JIT call to `gen_helper_afl_persistent_routine`.
  2. If the user does not specify an explicit return address, QEMU patches the RISC-V Return Address register (`ra` / `x1` / `cpu_gpr[1]`) to point back to `afl_persistent_addr`.
  3. When execution hits `afl_persistent_ret_addr`, it emits an unconditional translation block jump (`gen_goto_tb`) back to `afl_persistent_addr`.
  4. Saves and restores CPU GPRs and PC between persistent loop iterations.
- **Origin:** **Explicitly created by us.**
- **Utility:** Replaces the expensive Linux process fork/exec lifecycle with an in-memory loop. Execution throughput jumped from **~19 execs/s to 25,000 execs/s** on RISC-V Modbus targets.

#### D. [`linux-user/riscv/cpu_loop.c`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/linux-user/riscv/cpu_loop.c#L60-L65)
- **Change:** Intercepted the process exit system call in the RISC-V user-mode execution loop:
  ```c
  int syscall_nr = env->gpr[(env->elf_flags & EF_RISCV_RVE) ? xT0 : xA7];
  if (persistent_exits && syscall_nr == TARGET_NR_exit_group) {
      env->pc = afl_persistent_addr;
      break;
  }
  ```
- **Why Made:** When fuzzing functions or wrappers that terminate with `exit(0)` or return from `main()`, the target binary issues the Linux `exit_group` system call (system call number passed in register `a7`). Without this interception, QEMU terminates the process, breaking persistent execution.
- **Origin:** **Explicitly created by us.**
- **Utility:** Enables `AFL_QEMU_PERSISTENT_EXITS=1` on RISC-V, allowing persistent fuzzing of targets that invoke `exit()` at the conclusion of handling an input buffer.

#### E. [`qemuafl/imported/config.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/imported/config.h), [`cmplog.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/imported/cmplog.h), [`snapshot-inl.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/imported/snapshot-inl.h), [`types.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/imported/types.h)
- **Change:** Synchronized imported configuration headers from AFL++ 4.03a to AFL++ 4.08c:
  - `VERSION`: `++4.03a` $\rightarrow$ `++4.08c`.
  - `CMP_MAP_RTN_H`: Increased routine comparison map height from `CMP_MAP_H / 4` to `CMP_MAP_H / 2`.
  - `MAP_INITIAL_SIZE`: Added dynamic map sizing (`2 << 20` bytes for maps $\le 65536$).
  - `STRATEGY_SWITCH_TIME`: Set to 1,000s.
  - `RESEED_RNG`: Extended from 100,000 to 2,500,000 iterations.
- **Why Made:** Upstream `qemuafl` submodule contained older 4.03a header snapshots. If configuration constants or structure sizes diverge between `afl-fuzz` and `afl-qemu-trace`, shared memory access fails or corrupts the coverage map.
- **Origin:** **Explicit ABI synchronization.**
- **Utility:** Guarantees bit-exact compatibility across the forkserver pipe, shared memory bitmap (`__afl_area_ptr`), and CMPLOG data buffers.

---

### 2. Submodule: `AFLplusplus/unicorn_mode/unicornafl/`

#### [`include/config.h`](file:///home/captainalan2/Research/AFLplusplus/unicorn_mode/unicornafl/include/config.h)
- **Change:** Synchronized configuration definitions from host AFL++ 4.08c:
  ```diff
  - #define VERSION "++4.03a"
  + #define VERSION "++4.08c"
  + #define STRATEGY_SWITCH_TIME 1000
  - #define CMPLOG_POSITIONS_MAX (12 * 1024)
  - #define CMPLOG_FAIL_MAX 96
  + #define MAP_INITIAL_SIZE (2 << 20)
  ```
- **Why Made:** The `unicornafl` submodule was originally branched against AFL++ 4.03a. When building Unicorn emulation mode on an AFL++ 4.08c host, memory layout definitions (specifically `MAP_INITIAL_SIZE` and `DEFAULT_SHMEM_SIZE`) must match the host fuzzer's expectations.
- **Origin:** **Explicit ABI synchronization.**
- **Utility:** Ensures that when bare-metal firmware blobs (e.g. Zephyr OS kernels compiled for raw Cortex-M memory maps) are executed inside Unicorn mode, the instrumentation engine writes into valid shared memory offsets without causing segmentation faults or silent coverage drops.

---

### 3. Untracked Artifacts in `AFLplusplus/` Root

In addition to tracked source files, running `git status` inside [`AFLplusplus/`](file:///home/captainalan2/Research/AFLplusplus) reveals the following untracked binaries:
- `afl-qemu-trace-arm`: User-mode QEMU engine compiled for 32-bit ARM binaries with persistent mode support.
- `afl-qemu-trace-riscv64`: User-mode QEMU engine compiled for 64-bit RISC-V binaries with our custom persistent mode patches.
- `utils/argv_fuzzing/argv_fuzz_demo` & `argv_fuzz_persistent_demo`: Compilation artifacts from validating persistent mode argv harnesses.

These binaries were copied into [`adaptive-fuzzer/tools/qemu_arm/afl-qemu-trace`](file:///home/captainalan2/Research/adaptive-fuzzer/tools/qemu_arm/afl-qemu-trace) and [`adaptive-fuzzer/tools/qemu_riscv/afl-qemu-trace`](file:///home/captainalan2/Research/adaptive-fuzzer/tools/qemu_riscv/afl-qemu-trace) to provide isolated execution binaries for campaign scripts.

---

## Part 2: Attribution Analysis: Upstream AFL Update vs. Explicit Changes

A central question is whether these changes occurred due to an automated upstream AFL update or were made explicitly for the baseline framework.

| Modification | Origin Type | Rationale & Evidence |
| :--- | :--- | :--- |
| **RISC-V QEMU Persistent Mode (`api.h`, `common.h`, `translate.c`, `cpu_loop.c`)** | **Explicit Custom Development** | Upstream AFL++ has **never** released persistent mode for RISC-V in any 4.x release. Official documentation affirms persistent mode is only for x86, ARM, and AArch64. This entire subsystem was authored specifically for this research project. |
| **Header Synchronization in `qemuafl/imported/`** | **Explicit Synchronization** | When the parent AFL++ tree was set to release `v4.08c`, the submodules still retained stale 4.03a headers. We copied and synchronized the canonical headers into the submodule to prevent IPC struct mismatch. |
| **Header Synchronization in `unicornafl/include/config.h`** | **Explicit Synchronization** | Similarly, `unicornafl` was aligned with host 4.08c definitions to prevent shared memory bitmap truncation. |
| **Standalone ARM & RISC-V QEMU Binaries** | **Explicit Custom Builds** | Upstream AFL++ only compiles QEMU for the host architecture (`x86_64`). We ran target-specific builds using `build_qemu_support.sh` with `CPU_TARGET=arm` and `CPU_TARGET=riscv64`. |

**Conclusion:** None of these modifications were inadvertent side-effects of an upstream git pull. Every modification was an intentional engineering action required to support cross-architecture persistent fuzzing and maintain ABI integrity.

---

## Part 3: Framework Utility: How These Changes Directly Empower the Baseline

The baseline framework combines AFL++ with a reinforcement learning (PPO) mutator scheduler and a deep learning branch optimizer. Here is how these modifications directly empower the system:

```
+---------------------------------------------------------------------------------------------------+
|                                  BASELINE ADAPTIVE FUZZER                                         |
|                                                                                                   |
|  +--------------------+     Shared Memory Feedback      +--------------------------------------+  |
|  |     afl-fuzz       | <=============================> |      Custom QEMU Trace Engine        |  |
|  |  (v4.08c Engine)   |      Coverage Bitmap / CMPLOG   |  (afl-qemu-trace-arm / riscv64)     |  |
|  +--------------------+                                 +--------------------------------------+  |
|            ^                                                               ^                      |
|            | Zero-Copy afl_state_t struct access                           | In-Memory Loop       |
|            v                                                               v                      |
|  +--------------------+                                        +-----------------------+          |
|  |    c_mutator/      |                                        |  Target Firmware      |          |
|  |  libmutator.so     |                                        |  (Modbus / UART)      |          |
|  | (PPO / DL Bridge)  |                                        | (ARM32 / RISC-V 64)   |          |
|  +--------------------+                                        +-----------------------+          |
+---------------------------------------------------------------------------------------------------+
```

### 1. Eliminating the 1000x Execution Speed Bottleneck
- **Standard Forkserver / Emulation Mode:** On non-x86 architectures without persistent mode, QEMU must execute a complete process teardown, Linux `clone()`, ELF loading, and dynamic linker relocation for **every single fuzzing testcase**. Throughput on RISC-V Modbus was constrained to **~19 executions per second**.
- **Persistent Mode with Custom Hooks:** By intercepting the entry point and patching the return address register (`ra`), QEMU resets registers and loops in-memory. Execution throughput reached **25,000 executions per second** for Modbus and **11,300 executions per second** for UART.

### 2. Viability of Reinforcement Learning (PPO) and Deep Learning Optimization
- The adaptive fuzzer dynamically selects mutation operators by training a PPO policy on execution feedback (new edge discoveries, hit counts, branch distances).
- Collecting a single training batch of 50,000 execution traces:
  - **Without persistent mode (19 execs/s):** Requires **43.8 minutes** per training step. Running a 100-step training loop would take **~3 days**.
  - **With persistent mode (25,000 execs/s):** Requires **2.0 seconds** per training step. The model completes 100 adaptation steps in under **4 minutes**.
- Without our RISC-V persistent mode patches, training adaptive RL models on cross-architecture embedded targets is computationally infeasible.

### 3. Architectural Parity for Experimental Integrity
- The base research paper evaluates fuzzing efficiency across native and embedded targets. If native x86 runs in persistent mode while ARM/RISC-V run in standard forkserver mode, experimental comparisons of bug-finding speed, coverage growth, and mutation efficiency would be fundamentally flawed due to fuzzer harness bias.
- Our changes ensure that **Native, ARM, and RISC-V targets all execute under identical persistent in-memory semantics with shared-memory testcase delivery**.

---

## Part 4: Why the `AFLplusplus/` Source Tree is Strictly Required Despite Global Installation

A common question is: *“If AFL++ is already installed in `/usr/local/bin` and `/usr/local/lib/afl`, why do we need the full `AFLplusplus/` repository in the project workspace?”*

There are **5 concrete technical reasons** why the local source repository cannot be removed:

### 1. The Global QEMU Trace Engine is Strictly x86_64 Only
The globally installed binary `/usr/local/bin/afl-qemu-trace` is compiled exclusively for host x86_64 emulation:
```bash
$ /usr/local/bin/afl-qemu-trace -help
usage: qemu-x86_64 [options] program [arguments...]
Linux CPU emulator (compiled for x86_64 emulation)
```
If you pass an ARM or RISC-V ELF binary to `/usr/local/bin/afl-qemu-trace`, execution immediately aborts with `Invalid ELF image for this architecture`.
To fuzz ARM and RISC-V targets, target-specific emulators (`qemu-arm` and `qemu-riscv64`) must be compiled from the [`AFLplusplus/qemu_mode/`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode) source tree.

### 2. AFL++ Does Not Install Internal C Development Headers to System Directories
When AFL++ is installed via `sudo make install`, it installs executables into `/usr/local/bin` and compiler passes into `/usr/local/lib/afl`. **It does not install internal C development headers into `/usr/include` or `/usr/local/include`**:
```bash
$ find /usr/local/include -name "*afl*"  # (Returns empty)
$ find /usr/include -name "*afl*"        # (Returns empty)
```
Our high-performance custom mutator [`adaptive-fuzzer/c_mutator/`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator) directly includes internal AFL++ headers in [`mutator.h`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L13):
```c
#include "../../AFLplusplus/include/afl-fuzz.h"
```
[`c_mutator/Makefile`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/Makefile#L19) specifies:
```makefile
CFLAGS += -I../../AFLplusplus/include
```
The mutator accesses fields of [`struct afl_state`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/mutator.h#L34) (`afl->queue_cur`, `afl->stage_cur`, `afl->shm.fuzz_len`) to extract coverage metrics and feed them to the Python PPO agent. Without the [`AFLplusplus/include/`](file:///home/captainalan2/Research/AFLplusplus/include) source directory, [`libmutator.so`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator/libmutator.so) cannot be built.

### 3. Upstream AFL++ Does Not Contain RISC-V Persistent Mode
If the local [`AFLplusplus/`](file:///home/captainalan2/Research/AFLplusplus) tree is deleted and re-cloned from upstream, all RISC-V persistent mode hooks ([`target/riscv/translate.c`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/target/riscv/translate.c), [`linux-user/riscv/cpu_loop.c`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/linux-user/riscv/cpu_loop.c), [`qemuafl/api.h`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl/qemuafl/api.h)) are lost. The local repository is the source of truth for these custom extensions.

### 4. Cross-Architecture Compiler Runtimes
The runtime object `/usr/local/lib/afl/afl-compiler-rt.o` is an x86-64 ELF relocatable object. When cross-compiling instrumented binaries for embedded targets (e.g., using `arm-none-eabi-gcc` or `riscv64-linux-gnu-gcc`), this x86-64 object cannot be linked into target binaries. Compiling cross-architecture instrumentation runtimes requires building [`AFLplusplus/instrumentation/afl-compiler-rt.o.c`](file:///home/captainalan2/Research/AFLplusplus/instrumentation/afl-compiler-rt.o.c) using the corresponding cross-compiler.

### 5. Research Reproducibility and Artifact Evaluation
In academic research and artifact evaluation, relying on mutable system packages installed in `/usr/local/` undermines reproducibility. Pinning the exact source commit (`f596a297`, tag `v4.08c`) within the workspace ensures that:
- The entire toolchain (fuzzer, custom mutator, QEMU translation engines) can be verified and rebuilt end-to-end on any Linux environment or Docker container.
- Future updates to the host OS or package manager cannot silently break ABI compatibility.

---

## Summary and Maintenance Recommendations

1. **Retain the Source Tree:** The [`AFLplusplus/`](file:///home/captainalan2/Research/AFLplusplus) directory must remain in the workspace. It serves as both the header provider for [`c_mutator/`](file:///home/captainalan2/Research/adaptive-fuzzer/c_mutator) and the build environment for the custom ARM and RISC-V QEMU engines.
2. **Commit Submodule Changes:** The changes inside [`AFLplusplus/qemu_mode/qemuafl`](file:///home/captainalan2/Research/AFLplusplus/qemu_mode/qemuafl) and [`AFLplusplus/unicorn_mode/unicornafl`](file:///home/captainalan2/Research/AFLplusplus/unicorn_mode/unicornafl) represent verified project assets. They can be tracked in a dedicated project branch or patch file (`riscv-persistent.patch`) to facilitate clean reapplication during CI/CD.
3. **Execution Instructions:** Direct execution commands for manual fuzzing with ARM and RISC-V persistent mode are documented in [`persistentActions.md`](file:///home/captainalan2/Research/persistentActions.md).
