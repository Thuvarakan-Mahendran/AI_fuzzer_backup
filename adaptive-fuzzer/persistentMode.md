### Comparison of Observed Target Modes

   Target & Architecture  │ Compiler Used       │ Fuzzing Invocation            │ target_mode in fuzzer… │ Throughp… │ Per…
  ────────────────────────┼─────────────────────┼───────────────────────────────┼────────────────────────┼───────────┼──────
   Native Modbus / UART   │ afl-clang-fast      │ afl-fuzz --                   │ persistent             │ 42,776.91 │ YES
                          │                     │ ./build/native/fuzzer_*       │ shmem_testcase         │           │
                          │                     │                               │ deferred               │           │
   ARM Modbus / UART      │ arm-linux-          │ afl-fuzz -Q -- qemu-arm-      │ qemu shmem_testcase    │ 19.97     │ NO
                          │ gnueabihf-gcc       │ static ./build/arm/fuzzer_*   │                        │           │
   RISC-V Modbus / UART   │ riscv64-linux-gnu-  │ afl-fuzz -Q ...               │ qemu shmem_testcase    │ < 20.00   │ NO
                          │ gcc                 │                               │                        │           │
   Native LAVA-M (base64) │ afl-clang-fast      │ afl-fuzz --                   │ shmem_testcase default │ 4,606.65  │ NO
                          │                     │ ./build/native/fuzzer_base64  │                        │           │
                          │                     │ -d @@                         │                        │           │
  ──────
  ## 1. Why Persistent Mode is Missing in Other Architectures (ARM & RISC-V)

  The missing persistent mode in ARM and RISC-V stems from three interrelated causes across compile time, AFL++ QEMU runtime
  configuration, and architecture support:

  ### Cause 1A: The Macro Guard #ifdef __AFL_HAVE_MANUAL_CONTROL Fails Under Cross-GCC

  In harness_modbus.c:111-127 and harness_uart.c:124-135, persistent mode is written as:

    int main(void)
    {
    #ifdef __AFL_HAVE_MANUAL_CONTROL
        __AFL_INIT();
        while (__AFL_LOOP(1000)) {
            fuzz_target_entry();
        }
    #else
        fuzz_target_entry();
    #endif
        return 0;
    }

  • In Native (Tier A in the Makefile:54), the compiler is afl-clang-fast. AFL's wrapper automatically defines
  __AFL_HAVE_MANUAL_CONTROL=1 and links afl-compiler-rt.o, building the in-binary __AFL_LOOP() loop.
  • In ARM & RISC-V (Tier B in the Makefile:71-106), the compilers are standard GNU cross-compilers:
    ARM_CC   := arm-linux-gnueabihf-gcc
    RISCV_CC := riscv64-linux-gnu-gcc
  Standard GCC never defines __AFL_HAVE_MANUAL_CONTROL.
  • During cross-compilation, the preprocessor evaluates the #ifdef as false and silently strips out __AFL_INIT() and while
  (__AFL_LOOP(1000)), compiling only the single-run #else fallback.
  • Disassembly of main in fuzzer_modbus_arm confirms that the binary contains zero loops—it is literally a 4-instruction
  single-shot function:
    00010338 <main>:
       10338: push  {r3, lr}
       1033a: bl    11490 <fuzz_target_entry>
       1033e: movs  r0, #0
       10340: pop   {r3, pc}


  ### Cause 1B: AFL++ QEMU Mode was Not Provided the Persistent Entrypoint Address

  Look at the command line recorded in fuzzer_stats:43:

    command_line : afl-fuzz -Q -i corpus/modbus_seeds -o fuzzing_out/test_modbus_arm -- qemu-arm-static .
  /build/arm/fuzzer_modbus_arm
    target_mode  : qemu shmem_testcase

  • In AFL++ QEMU mode (-Q), AFL++ executes dynamic binary translation (JIT). Because the target is an uninstrumented binary
  without AFL's LLVM compiler runtime, QEMU cannot detect where to loop unless explicitly configured with environment
  variables:
      • AFL_QEMU_PERSISTENT_ADDR=<hex_address_of_fuzz_target_entry>
      • AFL_QEMU_PERSISTENT_CNT=1000
      • AFL_QEMU_PERSISTENT_GPR=1
  • Without AFL_QEMU_PERSISTENT_ADDR, AFL++ defaults to single-shot QEMU fork mode (target_mode: qemu shmem_testcase). In
  this mode, AFL forks the entire QEMU emulator process on every testcase, causing throughput to collapse from ~40,000
  execs/sec down to 19.97 execs/sec.
  • Furthermore, passing qemu-arm-static ./build/arm/fuzzer_modbus_arm under afl-fuzz -Q resulted in nested emulation (afl-
  qemu-trace tracing qemu-arm-static). In AFL++ QEMU mode, AFL runs its own internal emulator; only .
  /build/arm/fuzzer_modbus_arm should be passed.

  ### Cause 1C: Architectural Limitation for RISC-V in AFL++ QEMU Mode

  As documented in AFL++ official docs (README.persistent.md:9-10):

  │ "The persistent mode is currently only available for x86/x86_64, arm, and aarch64 targets."

  AFL++ 4.08c's QEMU patch does not implement persistent JIT translation hooks for RISC-V. For RISC-V to run in persistent
  mode, it cannot use binary-only QEMU mode (-Q); it must be cross-compiled with AFL's compiler runtime (e.g. afl-clang-fast
  --target=riscv64-linux-gnu).
  ──────
  ## 2. Why Persistent Mode is Missing in Native LAVA-M Targets

  In native LAVA-M (fuzzer_base64, fuzzer_md5sum, fuzzer_uniq, fuzzer_who), AFL++ reports:

    target_mode : shmem_testcase default

  This is standard forkserver mode, not persistent mode. The reasons are:

  ### Cause 2A: Coreutils Source Code Has No Persistent Loop Hooks

  • base64, md5sum, uniq, and who are standard GNU Coreutils 8.24 utilities built from source in
  targets/lava_m/<util>/coreutils-8.24-lava-safe/src/*.c.
  • Unlike the custom harnesses harness_modbus.c and harness_uart.c, which were specifically created with __AFL_INIT() and
  while (__AFL_LOOP(1000)), GNU Coreutils is written as a conventional CLI tool.
  • In base64.c:258-320, main() parses command line arguments with getopt_long(), opens the input file or stdin, calls
  base64_decode(), and exits with exit(EXIT_SUCCESS).
  • There is no __AFL_INIT() and no __AFL_LOOP() anywhere in base64.c, md5sum.c, uniq.c, or who.c.

  ### Cause 2B: AFL++ Fallback Behavior

  When a program is compiled with afl-clang-fast without __AFL_LOOP(), AFL++ injects its basic edge instrumentation and a
  standard forkserver at main().

  • The parent process initializes once and pauses before main().
  • For each testcase, the forkserver calls fork(), runs the program once to exit(), and destroys the child process.
  • AFL++ detects that no __afl_persistent_loop hook was hit, designating the mode as shmem_testcase default.

  ### Cause 2C: Global State Pollution in Coreutils Prevents Trivial Persistent Looping

  Persistent mode requires strict re-entrancy and zero cross-iteration state pollution. Coreutils utilities rely on process
  termination for cleanup:

  1. getopt_long() alters global parser state (optind, optarg, opterr).
  2. Stream pointers (stdin, FILE *input_fh) and file descriptors remain open or EOF.
  3. Heap buffers allocated via xmalloc() in gnulib are never free()'d.
  4. Handlers registered with atexit(close_stdout) only run on process termination.

  If one blindly wraps main() in while (__AFL_LOOP(1000)) without resetting optind = 1, rewinding files, and clearing heap
  tables, subsequent iterations immediately fail or leak memory. In the original LAVA-M evaluation (Dolan-Gavitt et al.
  2016) and subsequent papers, LAVA-M is evaluated in standard forkserver mode (shmem_testcase default), whereas the paper
  explicitly reserves persistent mode for the embedded RTOS components (Modbus & UART).
  ──────
  ## 3. How to Enable Persistent Mode

  ### For ARM (Modbus & UART):

  To enable persistent mode in QEMU mode without changing the compiler:

  1. Locate the entry function address in the ARM binary:
    ADDR=$(arm-linux-gnueabihf-nm build/arm/fuzzer_modbus_arm | grep "T fuzz_target_entry" | awk '{print "0x"$1}')
    # e.g., 0x11490

  2. Run AFL++ with the QEMU persistent environment variables (and without the redundant qemu-arm-static wrapper):
    AFL_QEMU_PERSISTENT_ADDR=$ADDR \
    AFL_QEMU_PERSISTENT_CNT=1000 \
    AFL_QEMU_PERSISTENT_GPR=1 \
    afl-fuzz -Q -i corpus/modbus_seeds -o fuzzing_out/test_modbus_arm -- \
      ./build/arm/fuzzer_modbus_arm
  Result: AFL++ will report target_mode: persistent qemu shmem_testcase, increasing throughput from ~20 to 1,500–3,000+
  execs/sec.

  ### For RISC-V (Modbus & UART):

  Because AFL++'s QEMU mode does not support persistent hooks on RISC-V, you must compile with AFL's cross-compiler so the
  binary contains the in-binary __AFL_LOOP:

    RISCV_CC := afl-clang-fast --target=riscv64-linux-gnu -static

  ### For Native LAVA-M:

  • Baseline Alignment: In academic benchmarks (including the base paper's 12-hour LAVA-M campaigns), LAVA-M utilities are
  normally executed via the standard forkserver (fuzzer_base64 -d @@), achieving ~4,600 execs/sec.
  • If Persistent Mode is Desired: A custom harness function must be created for each tool (e.g. base64_decode_fuzz(buf,
  len)) that isolates the decode logic and is called inside while (__AFL_LOOP(1000)) with optind and file descriptors reset
  between iterations.
