# Architectures

Measured with Binary Ninja 6.0. Twelve targets are compared with real execution: x86-64, AArch64, Arm and Thumb-2 (ARMv7), i386, MIPS32 and MIPS64 in both byte orders, and PowerPC 32-bit and 64-bit (big-endian and ELFv2 little-endian).

## How the results were checked

[`tests/fixtures/cross/`](../tests/fixtures/README.md) has the same C programs for the 12 targets, each built at `-O0` and `-O2`. They cover shifts, rotates, multiplication, division, 64-bit arithmetic, extension, byte swaps, mixed-width and unaligned memory, a jump table, loops, recursion, function pointers, stack arguments, structures, a CRC-32 and a tail call.

- **Concrete emulation is compared with QEMU.** QEMU user mode produced the expected results for 44 functions with 24 inputs each. The tests read the recorded results, so they need neither QEMU nor a compiler. They run one or two inputs for each function; set `CROSS_ALL_INPUTS=1` to run all of them.
- **The UART password is checked by concrete replay.** Symbolic execution at LLIL starts at the entry point, knows only the UART address and the two replies, and finds the password. The framework's own concrete emulator then accepts it. QEMU does not check this answer. The tests run the `-O2` builds. The `-O0` builds were run once: all succeed except `ppc64le`, which stores comparison results with `mfocrf`, an instruction that is not lifted.
- **Taint is compared with hand-written expectations.** The expected sets come from the C source. They say which arguments of an inner call depend on the caller's arguments, including arguments on the stack.

## Results

The number in a cell is how many of the 44 functions give the QEMU result for all 24 inputs, with nothing reported as skipped, unmodeled or suspect. Each function that is not counted has a named input in [`test_cross_architecture.py`](../tests/integration/test_cross_architecture.py) that still fails.

| Target | LLIL -O0 | LLIL -O2 | MLIL -O0 | MLIL -O2 |
|---|---|---|---|---|
| x86-64 | 44 | 44 | 43 | 43 |
| AArch64 | 44 | 44 | 43 | 41 |
| Arm | 43 | 43 | 30 | 37 |
| Thumb-2 | 43 | 43 | 32 | 40 |
| i386 | 44 | 43 | 32 | 43 |
| MIPS32, big-endian | 43 | 42 | 29 | 40 |
| MIPS32, little-endian | 43 | 42 | 31 | 40 |
| MIPS64, big-endian | 43 | 42 | 29 | 37 |
| MIPS64, little-endian | 43 | 42 | 38 | 37 |
| PowerPC 32-bit, big-endian | 41 | 42 | 36 | 39 |
| PowerPC 64-bit, big-endian | 40 | 39 | 4 | 35 |
| PowerPC 64-bit, little-endian | 36 | 41 | 23 | 35 |

**Use LLIL when you can.** It is the most accurate level, and every wrong LLIL result in this comparison came with a report. At MLIL some results are wrong with no report, mostly in 32-bit and big-endian `-O0` code. Use MLIL there only when you can check the result.

The big-endian PowerPC 64-bit programs in this comparison use the ELFv2 ABI. PowerPC ELFv1 is not compared.

## Limits of MLIL

`emulate_function(..., il_level=ILLevel.MLIL, enter_calls=True)` runs local callees at MLIL.

### Reported

- A call has one result. If the caller uses a second return register, for example for a 64-bit value on a 32-bit target, `unimplemented` lists "MLIL_RET without a value that the caller uses".
- Binary Ninja omits the arguments of some calls, mainly indirect calls and calls in 64-bit PowerPC code. Such a call does not run, and `skipped_calls` lists its target.

### Not reported

These give a wrong or missing result, and nothing in the diagnostics says so.

- Binary Ninja decides that some functions return nothing, for example `remainder_unsigned` in `arm-O2`. `return_value` is then `None`.
- On big-endian targets, Binary Ninja can turn a load of a whole stack variable into a load of its first bytes when only the low bytes are used. Most of `ppc64-O0` is affected. An example is `lw $at, 0x10($fp)` at `0x1225c` in `mips-O0`, which becomes `var_10:0.w`.
- In `mips64-O0`, Binary Ninja gives some 64-bit parameters a 32-bit type.
- `dmult` becomes a 32-bit multiplication on both MIPS64 targets.
- MLIL has variables instead of registers, so most of the corrections below do not apply. A corrected instruction is listed in `suspect_lifts` only if Binary Ninja's lift is wrong for nearly all values, as for `sxtb`. It is not listed if the lift is right for most values: `sraw`, `cmpw`, and the 64-bit PowerPC `addi` to `isel` row below.

## Wrong Binary Ninja lifts

Binary Ninja lifts some instructions wrongly. The framework recognizes the known cases from the machine code during a run. It does not do so for big-endian Arm and Thumb, where the same defects are neither corrected nor reported. These lists come from the test programs and single instructions. Other instructions can have defects that nobody has found yet.

### Corrected at LLIL

These instructions only write one register from registers and constants, so the framework computes the right value. Except for the AArch64 shifts and the overflow flag, it does so only when the IL has exactly the known wrong form. If Binary Ninja gives other IL, that IL runs and the instruction is listed in `suspect_lifts`. [`instructions.json`](../tests/fixtures/cross/instructions.json) has QEMU results for them, except for the last two rows.

| Target | Instruction | Defect |
|---|---|---|
| AArch64 | `lsl`, `lsr`, `asr`, `ror` with a register count | The count is not reduced modulo the register width. |
| Arm | `sxtb` | Shifts left by `0xfffffffc`. |
| Arm | `smmul`, `smmulr` | Shifts the 64-bit product with a 32-bit operation. |
| MIPS64 | `dsrlv`, `drotrv` | Decoded as vector instructions such as `paddw`. |
| PowerPC | `sraw` | Uses 5 bits of the count instead of 6. |
| PowerPC | `cntlzw` | Source and destination are exchanged. |
| PowerPC 64 | `srdi` | The count is 64 minus the right one. |
| PowerPC 64 | `addi`, `addis`, `lis`, `mulli`, `mullw`, `neg`, `and`, `slw`, `srw`, `srawi`, `rlwinm`, `rotlw`, `isel` | Uses only 32 bits of a register or constant, or keeps old upper bits. |
| PowerPC 64 | `stdu` | The base register is not updated. |
| All | Overflow flag of a subtraction | Wrong when the subtrahend is the smallest signed value. |

The AArch64 shifts and the overflow flag are also corrected at MLIL, and the shifts at HLIL.

### Listed in `suspect_lifts`

An entry has the name and address of the instruction, such as `sbcs at 0x11364`. Results that depend on it can be wrong. Strict replay does not support it or stops at it.

| Target | Instruction | Defect |
|---|---|---|
| Arm, Thumb | `sbcs` | Wrong overflow flag. |
| i386, x86-64 | Unsigned condition after `add` with a constant | The carry is inverted. |
| MIPS | `clz`, `clo`, `dclz`, `dclo` | The result does not reach the destination. |
| MIPS32 | `dsrlv`, `drotrv` | Lifted as vector instructions; a 32-bit processor does not have them. |
| PowerPC | Forms with a dot of the corrected instructions, such as `cntlzw.` and `sraw.` | The comparison with zero uses the wrong result or is missing. |
| PowerPC | `subfe.`, `adde.`, `addze.`, `addme.` | The comparison with zero has no sign. |
| PowerPC | `subfe`, `subfze`, `subfme`, `adde`, `addze`, `addme` | The carry is inverted after the other kind of operation. |
| PowerPC 64 | `cmpw`, `cmplw`, `cmpwi`, `cmplwi` | Some forms compare 64 bits. Listed only if the result differs. |
| PowerPC 64 | `ld`, `ldx`, `stdx`, `lbzu` | Address arithmetic uses 32 bits. Listed only above 4 GB. |
| PowerPC 64 | `nand`, `andc`, `rlwnm` except `rotlw`, `srad` | Wrong for some operand values. Listed only when it matters. |
| PowerPC 64 | `ldu`, `ldux`, `stdux` | The base register is not updated, or only 32 bits are stored. |
| PowerPC | `lwzux`, `lbzux`, `lhzux`, `lhaux` | The base register is not updated. |
| All | Overflow flag of a comparison with the smallest signed constant | The IL is the same as for an addition. On x86, a real addition is not listed. |

### Listed elsewhere

`mulld`, `lwa`, `mfocrf`, `mtocrf` and `popcntw` on 64-bit PowerPC are not lifted and appear in `unimplemented`. `swl` and `swr` on MIPS are opaque intrinsics that store the whole word; they appear in `unmodeled_intrinsics`.

## Calls, returns and code

LLIL enters calls and tail calls, saves return addresses and follows a changed return address or reports it. [Architecture](architecture.md#calls-and-returns) has the rules.

The framework runs Binary Ninja's view of the original bytes. Self-modifying code is not covered and is not reported.

The simulated stack, data and heap of 64-bit PowerPC are below 4 GB because of the address arithmetic above.

## Other targets

- **RISC-V 64** has only the older basic tests: a small program loads and its calling convention is read correctly. It has no comparison with real execution. Windows x86-64 and i386 programs are checked the same way.
- **RISC-V 32, big-endian Arm, MIPS III, PlayStation 2 (R5900), MSP430, embedded PowerPC and 16-bit x86** have register or pointer definitions but no test program.
- **Floating-point and vector instructions** are not covered on any target.

Check `unimplemented`, `unmodeled_intrinsics`, `skipped_calls` and `suspect_lifts` in every result.
