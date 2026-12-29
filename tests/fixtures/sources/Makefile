# Rebuild the fixture binaries committed alongside this Makefile.
#
# Goals:
#   * Tiny outputs (target < 50 KB each) for repo size.
#   * Real native executables that Binary Ninja loads cleanly.
#   * Reproducible-ish across host toolchains (Apple clang or Linux clang/gcc).
#
# The binaries are committed next to this Makefile's parent dir (tests/fixtures/).
# `make` rebuilds them in place; `make clean` removes them.
#
# Toolchain assumptions:
#   * macOS:  Apple clang (Xcode CLT). Produces a Mach-O for the host arch.
#   * Linux:  clang or gcc, glibc. Produces an ELF for the host arch.
# Compiler flags target small output: -Os, no PIE/PIC where the platform
# allows it, strip after link. On macOS, -no_pie linker flag is required to
# disable PIE because clang's -fno-pie alone doesn't propagate to ld.

CC      ?= clang
CFLAGS  ?= -Os -fno-stack-protector -fomit-frame-pointer -Wall -Wextra

UNAME_S := $(shell uname -s)

# Platform-specific link flags to keep the binary small.
ifeq ($(UNAME_S),Darwin)
    LDFLAGS ?= -Wl,-no_pie -Wl,-dead_strip
    STRIP   ?= strip -x
else
    LDFLAGS ?= -no-pie -Wl,--gc-sections -Wl,-s
    STRIP   ?= strip --strip-all
endif

FIXDIR := ..

BINS := $(FIXDIR)/hello $(FIXDIR)/branchy

# x86_64 ELF fixtures: built inside the gcc:13-bookworm Docker image so
# that contributors on any host arch can produce byte-similar Linux x86_64
# ELFs. The flags (O0, no stack protector, no PIE) keep symbols and call
# sites easy to follow in BN.
ELF_X86_64_DIR := $(FIXDIR)/elf-x86-64
ELF_X86_64_BINS := $(ELF_X86_64_DIR)/hello $(ELF_X86_64_DIR)/branchy
DOCKER ?= docker
GCC_IMAGE ?= gcc:13-bookworm
ELF_X86_64_CFLAGS := -O0 -fno-stack-protector -no-pie

# Windows PE x86_64 fixtures: built on the host using mingw-w64.
# On macOS install via `brew install mingw-w64`; on Debian/Ubuntu use
# `apt install mingw-w64`. The target gracefully no-ops (exit 0 with a
# hint) when the cross-compiler is missing so `make all` keeps working.
PE_X86_64_DIR := $(FIXDIR)/pe-x86-64
PE_X86_64_BINS := $(PE_X86_64_DIR)/hello.exe $(PE_X86_64_DIR)/branchy.exe
MINGW_CC ?= x86_64-w64-mingw32-gcc

# i386 Linux ELF fixtures: gcc-i686-linux-gnu inside Debian bookworm.
ELF_I386_DIR  := $(FIXDIR)/elf-i386
ELF_I386_BINS := $(ELF_I386_DIR)/hello $(ELF_I386_DIR)/branchy

# ARMv7 (EABI hard-float) Linux ELF fixtures: gcc-arm-linux-gnueabihf inside
# Debian bookworm. BN lifts these as thumb2.
ELF_ARMV7_DIR  := $(FIXDIR)/elf-armv7
ELF_ARMV7_BINS := $(ELF_ARMV7_DIR)/hello $(ELF_ARMV7_DIR)/branchy

# MIPS big-endian Linux ELF fixtures: gcc-mips-linux-gnu inside Debian bookworm.
# mips-linux-gnu defaults to big-endian (MSB). Exercises the big-endian paths.
ELF_MIPS_DIR  := $(FIXDIR)/elf-mips
ELF_MIPS_BINS := $(ELF_MIPS_DIR)/hello $(ELF_MIPS_DIR)/branchy

# MIPS little-endian Linux ELF fixtures: gcc-mipsel-linux-gnu inside Debian bookworm.
ELF_MIPSEL_DIR  := $(FIXDIR)/elf-mipsel
ELF_MIPSEL_BINS := $(ELF_MIPSEL_DIR)/hello $(ELF_MIPSEL_DIR)/branchy

# Big-endian ARMv7 Linux ELF fixtures.
# NOTE: Debian bookworm's gcc-arm-linux-gnueabi is a LE-only toolchain.
# Its libc.a and libgcc are compiled LE; -mbig-endian only affects code gen,
# not the precompiled libraries.  Dynamic linking fails (LE .so vs BE binary)
# AND static linking fails (LE .a objects refuse to merge with a BE output).
# A dedicated armeb cross-toolchain (e.g. from buildroot or MUSL cross) is
# required.  This target documents the intended build but exits 0 with a note
# when the toolchain is unavailable so `make all` is unaffected.
ELF_ARMV7EB_DIR  := $(FIXDIR)/elf-armv7eb
ELF_ARMV7EB_BINS := $(ELF_ARMV7EB_DIR)/hello $(ELF_ARMV7EB_DIR)/branchy
ARMEB_CC ?= armeb-linux-gnueabi-gcc

# Windows PE i386 fixtures: i686-w64-mingw32-gcc (host build, no Docker).
# On macOS: brew install mingw-w64. On Debian/Ubuntu: apt install mingw-w64.
PE_I386_DIR  := $(FIXDIR)/pe-i386
PE_I386_BINS := $(PE_I386_DIR)/hello.exe $(PE_I386_DIR)/branchy.exe
MINGW32_CC ?= i686-w64-mingw32-gcc

DEBIAN_IMAGE ?= debian:bookworm
ELF_CROSS_CFLAGS := -O0 -fno-stack-protector -no-pie

# RISC-V 64-bit Linux ELF fixtures: gcc-riscv64-linux-gnu inside Debian bookworm.
# BN lifts these as rv64gc (or similar); LE; a0-a7 arg regs; a0 return reg.
ELF_RISCV64_DIR  := $(FIXDIR)/elf-riscv64
ELF_RISCV64_BINS := $(ELF_RISCV64_DIR)/hello $(ELF_RISCV64_DIR)/branchy

# PowerPC 32-bit big-endian Linux ELF fixtures: gcc-powerpc-linux-gnu inside
# Debian bookworm.  powerpc-linux-gnu-gcc defaults to big-endian (MSB).
# This is the second big-endian family, alongside elf-mips.
ELF_PPC_DIR  := $(FIXDIR)/elf-ppc
ELF_PPC_BINS := $(ELF_PPC_DIR)/hello $(ELF_PPC_DIR)/branchy

# PowerPC 64-bit little-endian Linux ELF fixtures: gcc-powerpc64le-linux-gnu.
# BN reports arch.name == 'ppc64_le' (or similar); LE; r3-r10 arg regs; r3 return.
ELF_PPC64LE_DIR  := $(FIXDIR)/elf-ppc64le
ELF_PPC64LE_BINS := $(ELF_PPC64LE_DIR)/hello $(ELF_PPC64LE_DIR)/branchy

# PowerPC 64-bit big-endian Linux ELF fixtures: gcc-powerpc64-linux-gnu.
# Big-endian PPC64 (ELFv2 ABI).  Attempt once; skip if toolchain unavailable.
ELF_PPC64_DIR  := $(FIXDIR)/elf-ppc64
ELF_PPC64_BINS := $(ELF_PPC64_DIR)/hello $(ELF_PPC64_DIR)/branchy
PPC64BE_CC ?= powerpc64-linux-gnu-gcc

.PHONY: all clean elf-x86-64 pe-x86-64 elf-i386 elf-armv7 elf-armv7eb elf-mips elf-mipsel pe-i386 elf-riscv64 elf-ppc elf-ppc64le elf-ppc64
all: $(BINS)

$(FIXDIR)/hello: hello.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<
	-$(STRIP) $@ 2>/dev/null || true

$(FIXDIR)/branchy: branchy.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<
	-$(STRIP) $@ 2>/dev/null || true

# Build hello + branchy as x86_64 ELFs via Docker (gcc:13-bookworm).
# The container mounts the sources dir at /src and writes outputs next to
# the host fixtures via a relative volume mount. Not stripped — keeps
# `main` and helper symbols visible to BN.
elf-x86-64:
	mkdir -p $(ELF_X86_64_DIR)
	$(DOCKER) run --rm \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_X86_64_DIR)):/out" \
		-w /src \
		$(GCC_IMAGE) \
		bash -c " \
			gcc $(ELF_X86_64_CFLAGS) -o /out/hello hello.c && \
			gcc $(ELF_X86_64_CFLAGS) -o /out/branchy branchy.c \
		"

# Freestanding analysis fixture: no startup code, libc, PIE or generated build ID.
.PHONY: calendar-x86-64
calendar-x86-64: $(ELF_X86_64_DIR)/calendar_class

$(ELF_X86_64_DIR)/calendar_class: calendar_class.c
	mkdir -p $(ELF_X86_64_DIR)
	$(CC) -m64 -std=c11 -Wall -Wextra -Wpedantic -Werror -O0 -fomit-frame-pointer \
		-fno-stack-protector -fno-pie -no-pie -nostdlib -static -Wl,--build-id=none \
		-Wl,-e,calendar_classify -o "$@" "$<"

# Small x86_64 ELF samples built with a Linux gcc. They are linked against
# glibc, so build them on x86_64 Linux (or override X86_CC).
X86_CC ?= gcc
ELF_X86_64_SAMPLES := $(ELF_X86_64_DIR)/sample_registers \
	$(ELF_X86_64_DIR)/sample_decode $(ELF_X86_64_DIR)/sample_args

.PHONY: samples-x86-64
samples-x86-64: $(ELF_X86_64_SAMPLES)

$(ELF_X86_64_DIR)/sample_%: sample_%.c
	mkdir -p $(ELF_X86_64_DIR)
	$(X86_CC) -std=c11 -Wall -Wextra -Wpedantic -Werror $(ELF_X86_64_CFLAGS) -o "$@" "$<"

# Bare-metal AArch64 image for the Raspberry Pi 3: a flat binary loaded at
# 0x80000 that talks to the PL011 UART.
AARCH64_CC ?= aarch64-linux-gnu-gcc
AARCH64_OBJCOPY ?= aarch64-linux-gnu-objcopy
RAW_AARCH64_DIR := $(FIXDIR)/raw-aarch64
UART_LOCK_SOURCES := uart_lock/start.S uart_lock/uart_lock.c

.PHONY: uart-lock
uart-lock: $(RAW_AARCH64_DIR)/uart_lock.img

$(RAW_AARCH64_DIR)/uart_lock.img: $(UART_LOCK_SOURCES) uart_lock/uart_lock.ld
	mkdir -p $(RAW_AARCH64_DIR)
	$(AARCH64_CC) -std=c11 -Wall -Wextra -Wpedantic -Werror -O1 -mcpu=cortex-a53 \
		-mgeneral-regs-only -mstrict-align -ffreestanding -fno-pic -fno-stack-protector \
		-fno-asynchronous-unwind-tables -nostdlib -static -no-pie -Wl,--build-id=none \
		-T uart_lock/uart_lock.ld -o uart_lock.elf $(UART_LOCK_SOURCES)
	$(AARCH64_OBJCOPY) -O binary uart_lock.elf "$@"
	rm -f uart_lock.elf

# Build hello + branchy as x86_64 PE binaries via mingw-w64. If the
# cross-compiler isn't installed, print an install hint and exit 0 so
# the target doesn't block `make all` on hosts without mingw.
pe-x86-64:
	@mkdir -p $(PE_X86_64_DIR)
	@if ! command -v $(MINGW_CC) >/dev/null 2>&1; then \
		echo "pe-x86-64: $(MINGW_CC) not found; skipping."; \
		echo "  macOS:   brew install mingw-w64"; \
		echo "  Debian:  apt install mingw-w64"; \
		exit 0; \
	fi
	$(MINGW_CC) -O0 -o $(PE_X86_64_DIR)/hello.exe hello.c
	$(MINGW_CC) -O0 -o $(PE_X86_64_DIR)/branchy.exe branchy.c

# Build hello + branchy as i386 ELFs via Docker (debian:bookworm).
elf-i386:
	mkdir -p $(ELF_I386_DIR)
	$(DOCKER) run --rm \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_I386_DIR)):/out" \
		$(DEBIAN_IMAGE) \
		bash -c " \
			apt-get update -qq && apt-get install -y -qq gcc-i686-linux-gnu && \
			i686-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/hello /src/hello.c && \
			i686-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/branchy /src/branchy.c \
		"

# Build hello + branchy as ARMv7 (EABI hard-float) ELFs via Docker.
# BN lifts these as thumb2; EABI5 LE. Exercises the AAPCS argument registers.
elf-armv7:
	mkdir -p $(ELF_ARMV7_DIR)
	$(DOCKER) run --rm \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_ARMV7_DIR)):/out" \
		$(DEBIAN_IMAGE) \
		bash -c " \
			apt-get update -qq && apt-get install -y -qq gcc-arm-linux-gnueabihf && \
			arm-linux-gnueabihf-gcc $(ELF_CROSS_CFLAGS) -o /out/hello /src/hello.c && \
			arm-linux-gnueabihf-gcc $(ELF_CROSS_CFLAGS) -o /out/branchy /src/branchy.c \
		"

# Build hello + branchy as big-endian ARMv7 Linux ELFs.
#
# Requires a dedicated armeb (big-endian ARM) Linux cross-toolchain.
# The standard Debian/Ubuntu gcc-arm-linux-gnueabi is LE-only; its
# precompiled libc.a / libgcc are LE objects and cannot link against
# a BE binary even with -mbig-endian.  Set ARMEB_CC to a working
# armeb-linux-gnueabi-gcc (e.g. from buildroot or musl-cross-make).
# This target exits 0 with an informative message when the compiler
# is absent, so `make all` is unaffected.
elf-armv7eb:
	@mkdir -p $(ELF_ARMV7EB_DIR)
	@if ! command -v $(ARMEB_CC) >/dev/null 2>&1; then \
		echo "elf-armv7eb: $(ARMEB_CC) not found; skipping."; \
		echo "  Requires a dedicated big-endian ARM Linux cross-toolchain."; \
		echo "  Debian gcc-arm-linux-gnueabi is LE-only and cannot build BE binaries."; \
		echo "  See https://github.com/richfelker/musl-cross-make for armeb builds."; \
		exit 0; \
	fi
	$(ARMEB_CC) -mbig-endian -O0 -fno-stack-protector -no-pie \
		-o $(ELF_ARMV7EB_DIR)/hello $(CURDIR)/hello.c
	$(ARMEB_CC) -mbig-endian -O0 -fno-stack-protector -no-pie \
		-o $(ELF_ARMV7EB_DIR)/branchy $(CURDIR)/branchy.c

# Build hello + branchy as MIPS big-endian ELFs via Docker.
# mips-linux-gnu-gcc defaults to big-endian (MSB).
elf-mips:
	mkdir -p $(ELF_MIPS_DIR)
	$(DOCKER) run --rm \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_MIPS_DIR)):/out" \
		$(DEBIAN_IMAGE) \
		bash -c " \
			apt-get update -qq && apt-get install -y -qq gcc-mips-linux-gnu && \
			mips-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/hello /src/hello.c && \
			mips-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/branchy /src/branchy.c \
		"

# Build hello + branchy as MIPS little-endian ELFs via Docker.
elf-mipsel:
	mkdir -p $(ELF_MIPSEL_DIR)
	$(DOCKER) run --rm \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_MIPSEL_DIR)):/out" \
		$(DEBIAN_IMAGE) \
		bash -c " \
			apt-get update -qq && apt-get install -y -qq gcc-mipsel-linux-gnu && \
			mipsel-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/hello /src/hello.c && \
			mipsel-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/branchy /src/branchy.c \
		"

# Build hello + branchy as Windows PE i386 via i686-w64-mingw32-gcc (host build).
# No Docker needed. Prints a hint and exits 0 if the cross-compiler is missing.
pe-i386:
	@mkdir -p $(PE_I386_DIR)
	@if ! command -v $(MINGW32_CC) >/dev/null 2>&1; then \
		echo "pe-i386: $(MINGW32_CC) not found; skipping."; \
		echo "  macOS:   brew install mingw-w64"; \
		echo "  Debian:  apt install mingw-w64"; \
		exit 0; \
	fi
	$(MINGW32_CC) -O0 -fno-stack-protector -no-pie -o $(PE_I386_DIR)/hello.exe hello.c
	$(MINGW32_CC) -O0 -fno-stack-protector -no-pie -o $(PE_I386_DIR)/branchy.exe branchy.c

# Build hello + branchy as RISC-V 64-bit Linux ELFs via Docker.
# gcc-riscv64-linux-gnu defaults to RV64GC; LE.
# BN arch.name is expected to be 'rv64gc' or similar (verify after build).
elf-riscv64:
	mkdir -p $(ELF_RISCV64_DIR)
	$(DOCKER) run --rm \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_RISCV64_DIR)):/out" \
		$(DEBIAN_IMAGE) \
		bash -c " \
			apt-get update -qq && apt-get install -y -qq gcc-riscv64-linux-gnu && \
			riscv64-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/hello /src/hello.c && \
			riscv64-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/branchy /src/branchy.c \
		"

# Build hello + branchy as PowerPC 32-bit big-endian Linux ELFs via Docker.
# gcc-powerpc-linux-gnu defaults to big-endian (MSB, ELF 32-bit).
# This is the second big-endian family, alongside elf-mips.
# NOTE: requires --platform linux/amd64; the arm64 Debian image does not ship
# gcc-powerpc-linux-gnu (only powerpc64le is available there).
elf-ppc:
	mkdir -p $(ELF_PPC_DIR)
	$(DOCKER) run --rm --platform linux/amd64 \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_PPC_DIR)):/out" \
		$(DEBIAN_IMAGE) \
		bash -c " \
			apt-get update -qq && apt-get install -y -qq gcc-powerpc-linux-gnu && \
			powerpc-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/hello /src/hello.c && \
			powerpc-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/branchy /src/branchy.c \
		"

# Build hello + branchy as PowerPC 64-bit little-endian Linux ELFs via Docker.
# gcc-powerpc64le-linux-gnu targets LE PPC64 (ELFv2 ABI).
# Available on both arm64 and amd64 Debian images; uses --platform linux/amd64
# for consistency with the other PPC targets.
elf-ppc64le:
	mkdir -p $(ELF_PPC64LE_DIR)
	$(DOCKER) run --rm --platform linux/amd64 \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_PPC64LE_DIR)):/out" \
		$(DEBIAN_IMAGE) \
		bash -c " \
			apt-get update -qq && apt-get install -y -qq gcc-powerpc64le-linux-gnu && \
			powerpc64le-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/hello /src/hello.c && \
			powerpc64le-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/branchy /src/branchy.c \
		"

# Build hello + branchy as PowerPC 64-bit big-endian Linux ELFs via Docker.
# gcc-powerpc64-linux-gnu targets BE PPC64 (ELFv1/ELFv2 ABI).
# Requires --platform linux/amd64 (same reason as elf-ppc above).
# Attempt once; exit 0 with a note if the toolchain is unavailable in the image.
elf-ppc64:
	mkdir -p $(ELF_PPC64_DIR)
	$(DOCKER) run --rm --platform linux/amd64 \
		-v "$(CURDIR):/src:ro" \
		-v "$(abspath $(ELF_PPC64_DIR)):/out" \
		$(DEBIAN_IMAGE) \
		bash -c " \
			apt-get update -qq && apt-get install -y -qq gcc-powerpc64-linux-gnu 2>&1 | tail -3 && \
			if ! command -v powerpc64-linux-gnu-gcc >/dev/null 2>&1; then \
				echo 'elf-ppc64: powerpc64-linux-gnu-gcc not available in this image; skipping.'; \
				exit 0; \
			fi && \
			powerpc64-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/hello /src/hello.c && \
			powerpc64-linux-gnu-gcc $(ELF_CROSS_CFLAGS) -o /out/branchy /src/branchy.c \
		"

clean:
	rm -f $(BINS) $(ELF_X86_64_BINS) $(PE_X86_64_BINS) \
		$(ELF_I386_BINS) $(ELF_ARMV7_BINS) $(ELF_ARMV7EB_BINS) \
		$(ELF_MIPS_BINS) $(ELF_MIPSEL_BINS) \
		$(PE_I386_BINS) \
		$(ELF_RISCV64_BINS) \
		$(ELF_PPC_BINS) $(ELF_PPC64LE_BINS) $(ELF_PPC64_BINS)
	rm -f $(ELF_X86_64_DIR)/calendar_class
	rm -f $(ELF_X86_64_SAMPLES) $(RAW_AARCH64_DIR)/uart_lock.img
