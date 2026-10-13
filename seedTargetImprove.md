### 1. Seed Corpus Overhaul

  1. Fixed Binary Encoding:
      • Replaced ASCII hex escape strings (\x01\x03...) with raw binary byte sequences.
  2. Expanded Modbus RTU Corpus ():
      • fc01_read_coils.bin (FC01 Read Coils)
      • fc02_read_discrete_inputs.bin (FC02 Read Discrete Inputs)
      • fc03_read_holding_regs.bin (FC03 Read Holding Registers)
      • fc04_read_input_regs.bin (FC04 Read Input Registers)
      • fc05_write_single_coil.bin (FC05 Write Single Coil)
      • fc06_write_single_reg.bin (FC06 Write Single Register)
      • fc08_diagnostics_loopback.bin (FC08 Diagnostics Echo)
      • fc15_write_multi_coils.bin (FC15 Write Multiple Coils)
      • fc16_write_multi_regs.bin (FC16 Write Multiple Registers)
      • broadcast_write_reg.bin (Broadcast Unit ID 0)
      • Corrected existing read_holding_reg.bin and write_single_reg.bin.
  3. Expanded UART Driver Corpus ():
      • Corrected simple_stream.bin to 4 raw binary bytes.
      • Added boundary test seeds: stream_1b.bin, stream_16b.bin, stream_64b.bin (sub-buffer size), stream_128b.bin,
      stream_256b.bin, stream_512b.bin (FIFO limit), and stream_640b.bin (overflow).

  ──────
  ### 2. Modbus RTU Target Expansion

  1. Ported Server Dispatch Engine (modbus_server.c):
      • Implemented full protocol handlers (mbs_fc01 through mbs_fc16) adapted from modbus_server.c.
      • Added simulated persistent memory banks in modbus_rtu.c for coils, discrete inputs, holding registers, and input
      registers.
      • Enforced memory address and sequence invariant assertions (__ASSERT) to mirror the paper's crash condition
      (ModbusStack AssertionViolation SIGABRT(6)).
  2. Updated Build Configuration:
      • Added targets/modbus/modbus_server.c to MODBUS_SRCS in Makefile.
      • Target now features 140 instrumented coverage points (expanded from ~15).

  ──────
  ### 3. UART Driver Target Enhancement

  1. Stream-Driven Asynchronous Interleaving (uart_async_rx.c:255-330):
      • Rewrote uart_mock_process() to interleave hardware FIFO reception and consumer polling based on stream structure:
          • Normal bytes fill sub-buffers dynamically.
          • 0x00 simulates idle-line/frame timeouts (uart_async_rx_on_buf_rel).
          • 0xFF simulates asynchronous polling claims (uart_async_rx_data_claim / uart_async_rx_data_consume).
          • 0xFE simulates hardware burst transfers.

  2. Enforced Table III Crash Signals:
      • Added bounds checks that trigger UARTDriver BufferOverflow SIGSEGV(11) when burst input exceeds buffer limits.
      • Added pointer alignment invariants that trigger UARTDriver PollingMisalignment SIGSEGV(11) when reader/writer
      cursors desynchronize.
      • Target now features 119 instrumented coverage points.

  ──────
  ### 4. Verification & Fuzzing Calibration

  Both targets were built and tested under AFL++ (afl-fuzz):

  • Modbus RTU:
      • All 12 initial seeds calibrated cleanly.
      • In a 4-second calibration run: 77 new corpus items found, 63.09% coverage achieved, and 5 unique crashes saved
      (SIGABRT(6) assertion violations).
  • UART Driver:
      • All initial seeds calibrated cleanly.
      • In a 4-second calibration run: 73 new corpus items found, 48.82% coverage achieved, and 14 unique crashes saved
      (SIGSEGV(11) buffer overflow/misalignment).
  • DL Seed Optimizer Suite:
      • All 123 unit and integration tests pass in .
