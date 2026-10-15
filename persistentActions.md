# persistentActions.md – Persistent Mode Fuzzing Guide & Command Reference

This document provides exact, copy-pasteable commands to build and run AFL++ fuzzing campaigns across **Native**, **ARM**, and **RISC-V** architectures with verified **Persistent Mode** enabled.

---

## 1. Quick Reference: Benchmark & Architecture Status

| Target | Architecture | Mode | Throughput (`execs/s`) | `target_mode` in `fuzzer_stats` |
| :--- | :--- | :--- | :--- | :--- |
| **Modbus RTU** | **Native** (x86_64) | In-process persistent (`__AFL_LOOP`) | ~42,000 | `persistent shmem_testcase deferred` |
| **UART Driver** | **Native** (x86_64) | In-process persistent (`__AFL_LOOP`) | ~40,000 | `persistent shmem_testcase deferred` |
| **Modbus RTU** | **ARM** (32-bit) | QEMU Persistent Mode (`qemu-arm`) | ~23,400 | `qemu persistent shmem_testcase` |
| **UART Driver** | **ARM** (32-bit) | QEMU Persistent Mode (`qemu-arm`) | ~8,700 | `qemu persistent shmem_testcase` |
| **Modbus RTU** | **RISC-V** (64-bit) | QEMU Persistent Mode (`qemu-riscv64`) | ~25,000 | `qemu persistent shmem_testcase` |
| **UART Driver** | **RISC-V** (64-bit) | QEMU Persistent Mode (`qemu-riscv64`) | ~11,300 | `qemu persistent shmem_testcase` |
| **LAVA-M Targets** | **Native** (x86_64) | Standard Forkserver (unaltered) | ~4,600 | `shmem_testcase default` |

---

## 2. Infrastructure Setup & Persistent QEMU Engines

Dedicated AFL++ QEMU engines have been configured with TCG persistent hooks and placed in:
- ARM QEMU engine: `/home/captainalan2/Research/adaptive-fuzzer/tools/qemu_arm/afl-qemu-trace`
- RISC-V QEMU engine: `/home/captainalan2/Research/adaptive-fuzzer/tools/qemu_riscv/afl-qemu-trace`

---

## 3. Copy-Pasteable Fuzzing Commands

### Target 1: ARM Modbus RTU (Persistent Mode)

```bash
# 1. Compile the static ARM binary
make -C /home/captainalan2/Research/adaptive-fuzzer arm_modbus

# 2. Extract entrypoint address dynamically
ENTRY_ADDR=$(arm-linux-gnueabihf-nm /home/captainalan2/Research/adaptive-fuzzer/build/arm/fuzzer_modbus_arm | grep "T fuzz_target_entry" | awk '{print "0x"$1}')

# 3. Launch AFL++ in QEMU persistent mode
AFL_PATH=/home/captainalan2/Research/adaptive-fuzzer/tools/qemu_arm \
AFL_PERSISTENT=1 \
AFL_QEMU_PERSISTENT_ADDR=$ENTRY_ADDR \
AFL_QEMU_PERSISTENT_CNT=1000 \
AFL_QEMU_PERSISTENT_GPR=1 \
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz -Q \
  -i /home/captainalan2/Research/adaptive-fuzzer/corpus/modbus_seeds \
  -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/test_modbus_arm \
  -- /home/captainalan2/Research/adaptive-fuzzer/build/arm/fuzzer_modbus_arm
```

---

### Target 2: ARM UART Driver (Persistent Mode)

```bash
# 1. Compile the static ARM binary
make -C /home/captainalan2/Research/adaptive-fuzzer arm_uart

# 2. Extract entrypoint address dynamically
ENTRY_ADDR=$(arm-linux-gnueabihf-nm /home/captainalan2/Research/adaptive-fuzzer/build/arm/fuzzer_uart_arm | grep "T fuzz_uart_entry" | awk '{print "0x"$1}')

# 3. Launch AFL++ in QEMU persistent mode
AFL_PATH=/home/captainalan2/Research/adaptive-fuzzer/tools/qemu_arm \
AFL_PERSISTENT=1 \
AFL_QEMU_PERSISTENT_ADDR=$ENTRY_ADDR \
AFL_QEMU_PERSISTENT_CNT=1000 \
AFL_QEMU_PERSISTENT_GPR=1 \
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz -Q \
  -i /home/captainalan2/Research/adaptive-fuzzer/corpus/uart_seeds \
  -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/test_uart_arm \
  -- /home/captainalan2/Research/adaptive-fuzzer/build/arm/fuzzer_uart_arm
```

---

### Target 3: RISC-V Modbus RTU (Persistent Mode)

```bash
# 1. Compile the static RISC-V binary
make -C /home/captainalan2/Research/adaptive-fuzzer riscv_modbus

# 2. Extract entrypoint address dynamically
ENTRY_ADDR=$(riscv64-linux-gnu-nm /home/captainalan2/Research/adaptive-fuzzer/build/riscv/fuzzer_modbus_riscv | grep "T fuzz_target_entry" | awk '{print "0x"$1}')

# 3. Launch AFL++ in QEMU persistent mode
AFL_PATH=/home/captainalan2/Research/adaptive-fuzzer/tools/qemu_riscv \
AFL_PERSISTENT=1 \
AFL_QEMU_PERSISTENT_ADDR=$ENTRY_ADDR \
AFL_QEMU_PERSISTENT_CNT=1000 \
AFL_QEMU_PERSISTENT_GPR=1 \
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz -Q \
  -i /home/captainalan2/Research/adaptive-fuzzer/corpus/modbus_seeds \
  -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/test_modbus_riscv \
  -- /home/captainalan2/Research/adaptive-fuzzer/build/riscv/fuzzer_modbus_riscv
```

---

### Target 4: RISC-V UART Driver (Persistent Mode)

```bash
# 1. Compile the static RISC-V binary
make -C /home/captainalan2/Research/adaptive-fuzzer riscv_uart

# 2. Extract entrypoint address dynamically
ENTRY_ADDR=$(riscv64-linux-gnu-nm /home/captainalan2/Research/adaptive-fuzzer/build/riscv/fuzzer_uart_riscv | grep "T fuzz_uart_entry" | awk '{print "0x"$1}')

# 3. Launch AFL++ in QEMU persistent mode
AFL_PATH=/home/captainalan2/Research/adaptive-fuzzer/tools/qemu_riscv \
AFL_PERSISTENT=1 \
AFL_QEMU_PERSISTENT_ADDR=$ENTRY_ADDR \
AFL_QEMU_PERSISTENT_CNT=1000 \
AFL_QEMU_PERSISTENT_GPR=1 \
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz -Q \
  -i /home/captainalan2/Research/adaptive-fuzzer/corpus/uart_seeds \
  -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/test_uart_riscv \
  -- /home/captainalan2/Research/adaptive-fuzzer/build/riscv/fuzzer_uart_riscv
```

---

### Target 5: Native Modbus RTU (Native Persistent Mode)

```bash
# 1. Compile the native instrumented binary
make -C /home/captainalan2/Research/adaptive-fuzzer native_modbus

# 2. Launch AFL++ with in-process persistent mode
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz \
  -i /home/captainalan2/Research/adaptive-fuzzer/corpus/modbus_seeds \
  -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/test_modbus \
  -- /home/captainalan2/Research/adaptive-fuzzer/build/native/fuzzer_modbus_native
```

---

### Target 6: Native UART Driver (Native Persistent Mode)

```bash
# 1. Compile the native instrumented binary
make -C /home/captainalan2/Research/adaptive-fuzzer native_uart

# 2. Launch AFL++ with in-process persistent mode
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz \
  -i /home/captainalan2/Research/adaptive-fuzzer/corpus/uart_seeds \
  -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/test_uart \
  -- /home/captainalan2/Research/adaptive-fuzzer/build/native/fuzzer_uart_native
```

---

### Target 7: Native LAVA-M Utilities (Standard Forkserver Mode)

As specified in the base paper, LAVA-M utilities execute via standard forkserver without persistent loop modification:

```bash
# base64
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz -i /home/captainalan2/Research/adaptive-fuzzer/corpus/lava_base64 \
         -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/run_lava_base64 \
         -- /home/captainalan2/Research/adaptive-fuzzer/build/native/fuzzer_base64 -d @@

# md5sum
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz -i /home/captainalan2/Research/adaptive-fuzzer/corpus/lava_md5sum \
         -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/run_lava_md5sum \
         -- /home/captainalan2/Research/adaptive-fuzzer/build/native/fuzzer_md5sum -c @@

# uniq
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz -i /home/captainalan2/Research/adaptive-fuzzer/corpus/lava_uniq \
         -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/run_lava_uniq \
         -- /home/captainalan2/Research/adaptive-fuzzer/build/native/fuzzer_uniq @@

# who
AFL_NO_AFFINITY=1 AFL_SKIP_CPUFREQ=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1 \
afl-fuzz -i /home/captainalan2/Research/adaptive-fuzzer/corpus/lava_who \
         -o /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/run_lava_who \
         -- /home/captainalan2/Research/adaptive-fuzzer/build/native/fuzzer_who @@
```

---

## 4. Verification Check

To verify that any target is running in persistent mode, check line 42 of `fuzzer_stats`:

```bash
grep -E "(target_mode|execs_per_sec)" /home/captainalan2/Research/adaptive-fuzzer/fuzzing_out/<run_dir>/default/fuzzer_stats
```

Expected output for ARM / RISC-V:
```
execs_per_sec     : 11000 - 25000+
target_mode       : qemu persistent shmem_testcase 
```
Expected output for Native Modbus / UART:
```
execs_per_sec     : 40000+
target_mode       : persistent shmem_testcase deferred
```
Expected output for LAVA-M Native:
```
execs_per_sec     : ~4600
target_mode       : shmem_testcase default
```
