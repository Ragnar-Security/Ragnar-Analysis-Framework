# Test fixtures

Small native binaries used by the BN-required integration tests under
`tests/integration/`. Binaries are committed alongside their sources so
CI and contributors without a compiler can still run the integration
tests against real Binary Ninja output.

## Contents

### Native (arm64 Mach-O, built on Apple silicon)

- `hello` — single-function executable that calls `puts("hello, framework")`.
  Exercises the trivial path: one function, one outgoing string xref, one
  callee.
- `branchy` — exercises CFG complexity: a static helper `classify(int)`
  with a chain of branches plus a `while` loop, called from `main()` in a
  `for` loop. `main` also calls `printf` so the binary has at least one
  external callee.
- `sources/` — C sources and a `Makefile` for rebuilding the binaries on
  the host toolchain.

### `raw-aarch64/` (Raspberry Pi 3, no header)

`uart_lock.img` is a flat bare-metal AArch64 image built from
`sources/uart_lock/`. It loads at `0x80000` and uses the PL011 UART at
`0x3F201000`. Only core 0 runs; it prints a prompt, reads a line, compares it
with an 8-character code stored XOR-encoded, and prints `Open` or `Denied`.
`tests/integration/test_bare_metal_aarch64.py` compares its emulated output
with the transcript from QEMU's `raspi3b` and solves for the code.

Rebuild with an AArch64 cross-compiler (`gcc-aarch64-linux-gnu`):

```bash
make -C tests/fixtures/sources uart-lock
```

To run it in QEMU:

```bash
qemu-system-aarch64 -M raspi3b -kernel tests/fixtures/raw-aarch64/uart_lock.img \
    -display none -serial stdio -monitor none
```

### `cross/` (12 architectures, -O0 and -O2)

Static ELF programs built from `sources/cross/`: `functions.c` has the test
functions, `firmware.c` a password check on a PL011-style UART, and `runner.c`
the code that runs the functions under QEMU. They have symbols and no debug
information.

`expected.json` has the results from QEMU user mode. For each function it lists
`[arguments, result]`, and a third item with the programs whose result differs
because of their byte order. `instructions.json` has QEMU results for single
instructions that Binary Ninja lifts wrongly and the framework corrects. The
tests need neither QEMU nor a compiler.

To rebuild on Linux with clang 18 and `ld.lld`:

```bash
python3 tests/fixtures/sources/cross/build.py            # programs only
python3 tests/fixtures/sources/cross/build.py --record   # also run QEMU
python3 tests/fixtures/sources/cross/instructions.py     # single instructions
```

Set `CLANG`, `LLD`, `OBJCOPY` and `QEMU_DIR` if the tools are not on the search
path. Set `CROSS_ALL_INPUTS=1` to make the tests compare all 24 inputs.
`tests/integration/test_cross_architecture.py` contains the password.

### `elf-x86-64/` (Linux x86_64 ELF, not stripped)

`calendar_class` is built from the local `sources/calendar_class.c`. On Linux
x86-64, rebuild with `make -C tests/fixtures/sources calendar-x86-64`. This is
a freestanding analysis artifact, not a runnable process. The calendar example
checks the bundled artifact's SHA-256; reviewed rebuilds with a different
toolchain may produce different bytes and require updating the pin.

`tests/integration/test_symbex_run.py` (licensed BN and Z3 required) checks the generated Wednesday witness, replays each unsigned byte, and distinguishes the two-byte tag `00e3` from mutations at
the same address. Use pytest's `--junitxml=...` to retain the BN version,
fixture identity, normalized requests and replay outcomes. A skipped run does
not count as a pass. Neither function is executed natively.

The small samples are linked against glibc and built from the matching C files
in `sources/` with `gcc -O0 -fno-stack-protector -no-pie`, not stripped:

- `sample_registers` — keeps several values live across argument registers, the
  return register and the stack.
- `sample_decode` — `main` calls `check`, a loop that XOR-decodes a stored
  string byte by byte and compares it with the argument.
- `sample_args` — calls a function with eight integer arguments, so two are
  passed on the stack under the System V AMD64 ABI.

Rebuild them on x86_64 Linux with
`make -C tests/fixtures/sources samples-x86-64`.

### `pe-x86-64/` (Windows x86_64 PE32+)

- `hello.exe`, `branchy.exe` — cross-compiled from the `sources/hello.c`
  and `sources/branchy.c` sources using `x86_64-w64-mingw32-gcc -O0`.
  The C sources are arch-neutral; the same `.c` produces an arm64
  Mach-O (default `make all`), a Linux x86_64 ELF (`make elf-x86-64`),
  and a Windows x86_64 PE (`make pe-x86-64`).

These files and the ones in `pe-i386/` contain parts of the MinGW-w64 runtime. See
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

### `elf-i386/` (Linux i386 ELF, not stripped)

- `hello`, `branchy` — 32-bit x86 Linux ELFs, cross-compiled inside a
  `debian:bookworm` Docker container using `i686-linux-gnu-gcc -O0
  -fno-stack-protector -no-pie`. BN reports `arch.name == "x86"` for
  these binaries. Validates the cdecl stack-args path (`arg_regs == ()`).

### `elf-armv7/` (Linux ARMv7 ELF, EABI5 hard-float, not stripped)

- `hello`, `branchy` — ARMv7 (EABI5 hard-float) Linux ELFs, cross-compiled
  inside `debian:bookworm` using `arm-linux-gnueabihf-gcc -O0
  -fno-stack-protector -no-pie`. BN lifts these as `thumb2` (`arch.name ==
  "thumb2"`). Validates AAPCS `r0-r3` argument registers.

### `elf-mips/` (Linux MIPS big-endian ELF, not stripped)

- `hello`, `branchy` — **big-endian** MIPS Linux ELFs, cross-compiled
  inside `debian:bookworm` using `mips-linux-gnu-gcc -O0 -fno-stack-protector
  -no-pie`. `mips-linux-gnu-gcc` defaults to big-endian (MSB). BN reports
  `arch.name == "mips32"` and `arch.endianness == BigEndian`. **This is the
  primary endianness-path validation target**: `endianness_of(state)` must
  return `"big"` for these binaries. MIPS o32 ABI: `$a0-$a3` arg regs,
  16-byte argument-save shadow space.

### `elf-mipsel/` (Linux MIPS little-endian ELF, not stripped)

- `hello`, `branchy` — little-endian MIPS Linux ELFs, cross-compiled
  inside `debian:bookworm` using `mipsel-linux-gnu-gcc -O0 -fno-stack-protector
  -no-pie`. BN reports `arch.name == "mipsel32"`. Confirms the little-endian
  complement.

### `pe-i386/` (Windows i386 PE32)

- `hello.exe`, `branchy.exe` — 32-bit Windows PE binaries, cross-compiled
  on the host using `i686-w64-mingw32-gcc -O0 -fno-stack-protector -no-pie`.
  BN reports `arch.name == "x86"`, `platform.name` contains `"windows"`.
  Validates Windows cdecl/stdcall: `arg_regs == ()`, `ret_reg == "eax"`.

### `elf-riscv64/` (Linux RISC-V 64-bit ELF, not stripped)

- `hello`, `branchy` — RISC-V 64-bit Linux ELFs, cross-compiled inside
  `debian:bookworm` using `riscv64-linux-gnu-gcc -O0 -fno-stack-protector -no-pie`.
  BN reports `arch.name == "rv64gc"` and `arch.endianness == LittleEndian`.
  RISC-V psABI: `a0`-`a7` arg regs, `a0` return reg, `sp` stack pointer, `ptr_size=8`.
  Built on arm64 host using the native Debian cross-compiler (no `--platform` needed).

### `elf-ppc/` (Linux PowerPC 32-bit big-endian ELF, not stripped)

- `hello`, `branchy` — **big-endian** PowerPC 32-bit Linux ELFs, cross-compiled
  inside `debian:bookworm` (amd64) using `powerpc-linux-gnu-gcc -O0
  -fno-stack-protector -no-pie`. BN reports `arch.name == "ppc"` and
  `arch.endianness == BigEndian`. SVR4 PPC 32-bit EABI: `r3`-`r10` arg regs,
  `r3` return reg, `r1` stack pointer, `ptr_size=4`.
  **This is the second big-endian family** (alongside `elf-mips`) for
  endianness-path validation: `endianness_of(state)` must return `"big"` for
  these binaries, confirming the BE path is wired correctly for a non-MIPS ISA.
  Note: `gcc-powerpc-linux-gnu` is only available in the amd64 Debian image,
  so this target uses `--platform linux/amd64` in the Makefile.

### `elf-ppc64le/` (Linux PowerPC 64-bit little-endian ELF, not stripped)

- `hello`, `branchy` — little-endian 64-bit PowerPC Linux ELFs (OpenPOWER
  ELFv2 ABI), cross-compiled inside `debian:bookworm` (amd64) using
  `powerpc64le-linux-gnu-gcc -O0 -fno-stack-protector -no-pie`.
  BN reports `arch.name == "ppc64_le"` and `arch.endianness == LittleEndian`.
  SVR4 ELFv2 ABI: `r3`-`r10` arg regs, `r3` return reg, `r1` stack pointer,
  `ptr_size=8`. Confirms the little-endian complement of the PowerPC big-endian case.

### `elf-ppc64/` (Linux PowerPC 64-bit big-endian ELF, not stripped)

- `hello`, `branchy` — **big-endian** 64-bit PowerPC Linux ELFs (ELFv1 ABI),
  cross-compiled inside `debian:bookworm` (amd64) using
  `powerpc64-linux-gnu-gcc -O0 -fno-stack-protector -no-pie`.
  BN reports `arch.name == "ppc64"` and `arch.endianness == BigEndian`.
  **ELFv1 ABI note:** BN names entry-point functions with a leading dot
  (`.main`, `.frame_dummy`, etc.) — the ELFv1 ABI has separate "function
  descriptor" symbols (no dot, in `.opd`) and code entry-point symbols
  (dot-prefixed). The smoke test accepts `.main` as a valid candidate.
  SVR4 ELFv1 ABI: `r3`-`r10` arg regs, `r3` return reg, `ptr_size=8`,
  endianness `BigEndian`.

### `elf-armv7eb/` (Linux big-endian ARMv7 ELF)

- `hello`, `branchy` — **big-endian** ARMv7 Linux ELFs intended to be
  cross-compiled with `armeb-linux-gnueabi-gcc -mbig-endian -O0
  -fno-stack-protector -no-pie`.

  **Build status: toolchain unavailable in standard Debian bookworm.**
  The `gcc-arm-linux-gnueabi` package is a little-endian-only toolchain:
  its precompiled `libc.a` and `libgcc` are LE objects that the linker
  refuses to merge with a big-endian output binary, even for static links.
  A dedicated `armeb-linux-gnueabi` toolchain (e.g. from
  [musl-cross-make](https://github.com/richfelker/musl-cross-make) or
  buildroot) is required.

  **These binaries are NOT committed** — the fixture directory is created by
  the build.  The tests in `test_cross_arch_fixtures.py` and
  `test_arch_abi_real.py` skip automatically when the files are absent.
  The big-endian endianness path is already validated end-to-end by the
  `elf-mips/` fixtures (MIPS BE).

  To build when a working toolchain is available:

  ```bash
  ARMEB_CC=armeb-linux-gnueabi-gcc make -C tests/fixtures/sources elf-armv7eb
  ```

## Rebuilding

The default `make` target builds the arm64 Mach-O fixtures using the
host `clang`. Additional targets cross-compile the Linux and Windows
variants:

```bash
make -C tests/fixtures/sources              # rebuild hello, branchy (host arch)
make -C tests/fixtures/sources elf-x86-64   # rebuild elf-x86-64/ via Docker
make -C tests/fixtures/sources samples-x86-64  # rebuild the sample_* ELFs
make -C tests/fixtures/sources uart-lock    # rebuild raw-aarch64/uart_lock.img
make -C tests/fixtures/sources pe-x86-64    # rebuild pe-x86-64/ via mingw-w64
make -C tests/fixtures/sources elf-i386     # rebuild elf-i386/ via Docker
make -C tests/fixtures/sources elf-armv7    # rebuild elf-armv7/ via Docker
make -C tests/fixtures/sources elf-mips     # rebuild elf-mips/ (BE) via Docker
make -C tests/fixtures/sources elf-mipsel   # rebuild elf-mipsel/ (LE) via Docker
make -C tests/fixtures/sources pe-i386      # rebuild pe-i386/ via i686-w64-mingw32-gcc
make -C tests/fixtures/sources elf-riscv64  # rebuild elf-riscv64/ via Docker
make -C tests/fixtures/sources elf-ppc      # rebuild elf-ppc/ BE via Docker amd64
make -C tests/fixtures/sources elf-ppc64le  # rebuild elf-ppc64le/ LE via Docker amd64
make -C tests/fixtures/sources elf-ppc64    # rebuild elf-ppc64/ BE via Docker amd64
ARMEB_CC=armeb-linux-gnueabi-gcc \
  make -C tests/fixtures/sources elf-armv7eb  # rebuild elf-armv7eb/ (needs armeb toolchain)
make -C tests/fixtures/sources clean        # remove all generated binaries
```

Each `elf-*` target spins up a `debian:bookworm` Docker container, installs the
relevant cross-GCC package, and writes binaries into the fixture subdirectory.
The `pe-i386` target runs directly on the host using `i686-w64-mingw32-gcc`;
it prints an install hint and exits 0 if the compiler is absent.

The `elf-x86-64` and `pe-x86-64` targets only rebuild fixtures under
those subdirectories; the `sample_*` binaries have their own
`samples-x86-64` target.

### Toolchain requirements

Native (arm64 Mach-O):

- `clang` (Apple clang on Darwin or system clang on Linux). Default
  `make` uses `-Os` for tiny output (~33 KB each).

Linux x86_64 ELF (`elf-x86-64`):

- Docker (`gcc:13-bookworm` image, pulled on first run), with
  `-O0 -fno-stack-protector -no-pie`, not stripped.

Windows x86_64 PE (`pe-x86-64`):

- `x86_64-w64-mingw32-gcc`. Install on macOS with:

  ```bash
  brew install mingw-w64
  ```

  On Debian/Ubuntu: `sudo apt install mingw-w64`. If the cross-compiler
  is missing, the `pe-x86-64` target prints an install hint and exits
  cleanly (it does NOT fail the rest of the build).

Cross-arch Linux ELFs (`elf-i386`, `elf-armv7`, `elf-mips`, `elf-mipsel`):

- Docker (`debian:bookworm` image, pulled on first run). Each target
  installs the relevant cross-compiler via `apt` inside the container:

  | Target | Package installed |
  |---|---|
  | `elf-i386` | `gcc-i686-linux-gnu` |
  | `elf-armv7` | `gcc-arm-linux-gnueabihf` |
  | `elf-mips` | `gcc-mips-linux-gnu` (big-endian) |
  | `elf-mipsel` | `gcc-mipsel-linux-gnu` (little-endian) |

  The `elf-armv7eb` target is NOT Docker-based; it requires a host-installed
  `armeb-linux-gnueabi-gcc` (set via `ARMEB_CC=...`) — Debian does not ship
  a big-endian ARM Linux cross-toolchain in its standard repos.

  All four use `-O0 -fno-stack-protector -no-pie`, not stripped, matching
  the `elf-x86-64` build pattern.

RISC-V and PowerPC Linux ELFs (`elf-riscv64`, `elf-ppc`, `elf-ppc64le`, `elf-ppc64`):

- Docker (`debian:bookworm` image). RISC-V uses the native arm64 image;
  all three PowerPC targets require `--platform linux/amd64` because the
  `gcc-powerpc-linux-gnu` and `gcc-powerpc64-linux-gnu` packages are only
  available in the amd64 Debian image (the arm64 image ships only
  `gcc-powerpc64le-linux-gnu`):

  | Target | Package installed | Docker platform |
  |---|---|---|
  | `elf-riscv64` | `gcc-riscv64-linux-gnu` | arm64 (default) |
  | `elf-ppc` | `gcc-powerpc-linux-gnu` | amd64 |
  | `elf-ppc64le` | `gcc-powerpc64le-linux-gnu` | amd64 |
  | `elf-ppc64` | `gcc-powerpc64-linux-gnu` | amd64 |

  Not built (explicitly excluded from scope):
  - **riscv32** (`rv32gc`): Debian bookworm's `gcc-riscv64-linux-gnu` is a
    64-bit-only toolchain; `rv32` requires a multilib build or a dedicated
    `riscv32-unknown-elf-gcc` (bare-metal). No standard Debian cross-package
    for Linux rv32 exists.
  - **msp430**: bare-metal microcontroller; no Linux C ABI, no dynamic linker,
    no libc. Standard `gcc-msp430` produces bare-metal TI `.out` files, not
    Linux ELFs. Out of scope for integration fixture testing.

Windows i386 PE (`pe-i386`):

- `i686-w64-mingw32-gcc` (part of the `mingw-w64` package, same install as
  above). No Docker needed. Prints a hint and exits 0 if absent.

## Why commit binaries?

Integration tests need real Binary Ninja output to be meaningful, and
not every CI environment has a working C toolchain (let alone a Docker
daemon or a mingw cross-compiler). Committing the binaries lets the
test suite stay self-contained while still documenting (via `sources/`
+ this README) exactly what produced them.
