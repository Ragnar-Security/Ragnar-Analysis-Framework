"""BN-required smoke tests for the cross-arch fixture binaries.

These exercise the x86_64 fixtures built under
`tests/fixtures/elf-x86-64/` (Linux ELF, from `tests/fixtures/sources/`)
and `tests/fixtures/pe-x86-64/` (Windows PE32+, cross-compiled with
mingw-w64). The native suite (`test_features.py` et al.) leans arm64
Mach-O; this file is the thin guarantee that the x86_64 / PE binaries
actually load through a real Binary Ninja and expose a sane function set,
so the rest of the integration suite can rely on them.

Assertions are deliberately structural and loose (a function table exists,
`main` is present) so toolchain / BN-version differences don't make the
suite brittle. Each case skips automatically when its fixture hasn't been
committed or `binaryninja` isn't importable.

PPC64 BE (ELFv1 ABI) note: BN names functions with a leading dot
(`.main`, `.frame_dummy`, etc.) — the ELFv1 ABI has separate "function
descriptor" symbols (no dot) and code entry-point symbols (dot-prefixed).
The cross-arch list uses `func=".main"` for this target; the `_function_names`
helper also checks `_main` / `._main` variants, so the skip-guard logic
handles both dot-prefixed and bare names uniformly.
"""

from __future__ import annotations

import os

import pytest

binaryninja = pytest.importorskip("binaryninja")


_FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "fixtures",
)


def _load(path: str):
    """Load `path` via `binaryninja.load`; caller is responsible for cleanup."""
    return binaryninja.load(path)


def _close(bv) -> None:
    """Best-effort `bv.file.close()` — BN's API is liberal on teardown."""
    if bv is None:
        return
    file_obj = getattr(bv, "file", None)
    closer = getattr(file_obj, "close", None) if file_obj is not None else None
    if closer is None:
        return
    try:
        closer()
    except Exception:
        pass


def _function_names(bv) -> set[str]:
    """Collect symbol names for every function BN discovered.

    Accepts both bare (`main`) and underscore-mangled (`_main`) forms so the
    same assertion holds across ELF / PE / Mach-O symbol conventions.
    Also accepts dot-prefixed names (`.main`) used by PPC64 BE ELFv1 ABI.
    """
    return {getattr(fn, "name", "") for fn in bv.functions}


# (subdir, filename, function that must be present) — one row per fixture.
_ELF_CASES = [
    ("elf-x86-64", "sample_registers", "main"),
    ("elf-x86-64", "sample_decode", "main"),
    ("elf-x86-64", "sample_args", "main"),
]

_PE_CASES = [
    ("pe-x86-64", "hello.exe", "main"),
    ("pe-x86-64", "branchy.exe", "main"),
]

# Cross-arch fixtures.  Each must expose a `main` (or `_main`)
# symbol after BN analysis.  Tests skip automatically when the binary hasn't
# been committed / built yet.
_NEW_CROSS_ARCH_CASES = [
    # 32-bit x86 Linux ELF (i686-linux-gnu-gcc, cdecl ABI)
    ("elf-i386", "hello", "main"),
    ("elf-i386", "branchy", "main"),
    # ARMv7 (EABI5 hard-float) Linux ELF — BN lifts as thumb2
    ("elf-armv7", "hello", "main"),
    ("elf-armv7", "branchy", "main"),
    # MIPS big-endian Linux ELF (mips32, the big-endian validation target)
    ("elf-mips", "hello", "main"),
    ("elf-mips", "branchy", "main"),
    # MIPS little-endian Linux ELF (mipsel32)
    ("elf-mipsel", "hello", "main"),
    ("elf-mipsel", "branchy", "main"),
    # 32-bit Windows PE (i686-w64-mingw32-gcc, stdcall/cdecl)
    ("pe-i386", "hello.exe", "main"),
    ("pe-i386", "branchy.exe", "main"),
    # Big-endian ARMv7 Linux ELF (armeb-linux-gnueabi-gcc, -mbig-endian).
    # These skip automatically when the fixture hasn't been built; see
    # tests/fixtures/sources/Makefile target `elf-armv7eb` for build notes
    # (requires a dedicated armeb cross-toolchain — not available in
    # standard Debian bookworm).
    ("elf-armv7eb", "hello", "main"),
    ("elf-armv7eb", "branchy", "main"),
    # RISC-V 64-bit Linux ELF (riscv64-linux-gnu-gcc, LE).
    # BN reports arch.name == 'rv64gc', endianness == LittleEndian.
    # Arg regs: a0-a7; ret: a0; ptr: 8 bytes.
    ("elf-riscv64", "hello", "main"),
    ("elf-riscv64", "branchy", "main"),
    # PowerPC 32-bit big-endian Linux ELF (powerpc-linux-gnu-gcc, MSB).
    # BN reports arch.name == 'ppc', endianness == BigEndian.
    # Second BE family (alongside elf-mips) for endianness-path validation.
    # Arg regs: r3-r10; ret: r3; ptr: 4 bytes.
    ("elf-ppc", "hello", "main"),
    ("elf-ppc", "branchy", "main"),
    # PowerPC 64-bit little-endian Linux ELF (powerpc64le-linux-gnu-gcc, LSB).
    # BN reports arch.name == 'ppc64_le', endianness == LittleEndian.
    # Arg regs: r3-r10; ret: r3; ptr: 8 bytes.
    ("elf-ppc64le", "hello", "main"),
    ("elf-ppc64le", "branchy", "main"),
    # PowerPC 64-bit big-endian Linux ELF (powerpc64-linux-gnu-gcc, MSB, ELFv1).
    # BN reports arch.name == 'ppc64', endianness == BigEndian.
    # ELFv1 ABI: BN names entry points with a leading dot (.main, .frame_dummy).
    # The smoke test uses func="main" and accepts ".main" as a valid candidate.
    ("elf-ppc64", "hello", "main"),
    ("elf-ppc64", "branchy", "main"),
]


@pytest.mark.parametrize(
    ("subdir", "name", "func"),
    _ELF_CASES + _PE_CASES + _NEW_CROSS_ARCH_CASES,
)
def test_cross_arch_fixture_loads(subdir: str, name: str, func: str):
    path = os.path.join(_FIXTURE_DIR, subdir, name)
    if not os.path.exists(path):
        pytest.skip(f"requires {path} -- see tests/fixtures/README.md")

    bv = _load(path)
    try:
        assert bv is not None, f"BN failed to load {path}"
        names = _function_names(bv)
        assert names, f"expected at least one discovered function in {name}"
        # Accept bare name, underscore-mangled, and dot-prefixed (PPC64 ELFv1).
        candidates = {func, f"_{func}", f".{func}", f"._{func}"}
        assert candidates & names, (
            f"expected a `{func}` function in {name}; got {sorted(names)}"
        )
    finally:
        _close(bv)
