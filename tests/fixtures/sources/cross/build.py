"""Build the cross-architecture fixtures and record their expected results.

Run this on Linux, from any directory:

    python3 build.py            # rebuild the programs in tests/fixtures/cross
    python3 build.py --record   # also run them under QEMU and write expected.json

It needs clang and ld.lld, and QEMU user mode for ``--record``.  Set ``CLANG``,
``LLD`` and ``QEMU_DIR`` when they are not on the search path.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent.parent / "cross"
CLANG = os.environ.get("CLANG", "clang")
LLD = os.environ.get("LLD", "ld.lld")
QEMU_DIR = os.environ.get("QEMU_DIR", "")

# name: (target triple, QEMU program, extra compiler options)
TARGETS = {
    "arm": ("armv7a-linux-gnueabi", "arm", ["-marm", "-mcpu=cortex-a15", "-mfpu=none"]),
    "thumb": ("thumbv7a-linux-gnueabi", "arm", ["-mthumb", "-mcpu=cortex-a15", "-mfpu=none"]),
    "i386": ("i686-linux-gnu", "i386", ["-mgeneral-regs-only"]),
    "mips": ("mips-linux-gnu", "mips", ["-msoft-float"]),
    "mipsel": ("mipsel-linux-gnu", "mipsel", ["-msoft-float"]),
    "mips64": ("mips64-linux-gnuabi64", "mips64", ["-msoft-float"]),
    "mips64el": ("mips64el-linux-gnuabi64", "mips64el", ["-msoft-float"]),
    "ppc": ("powerpc-linux-gnu", "ppc", ["-msoft-float"]),
    # ld.lld supports only version 2 of the 64-bit PowerPC ABI.
    "ppc64": ("powerpc64-linux-gnu", "ppc64", ["-mabi=elfv2", "-msoft-float"]),
    "ppc64le": ("powerpc64le-linux-gnu", "ppc64le", ["-mabi=elfv2", "-msoft-float"]),
    "x86-64": ("x86_64-linux-gnu", "x86_64", ["-mgeneral-regs-only"]),
    "aarch64": ("aarch64-linux-gnu", "aarch64", ["-mgeneral-regs-only"]),
}
LEVELS = ("O0", "O2")

COMMON = [
    "-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-ffreestanding",
    "-fno-stack-protector", "-fno-asynchronous-unwind-tables", "-fno-unwind-tables",
    "-fno-vectorize", "-fno-slp-vectorize", "-ffunction-sections", "-fno-ident", "-c",
]
LINK = ["-static", "--build-id=none", "-z", "max-page-size=4096", "-z", "noseparate-code",
        "-z", "norelro", "--strip-debug"]

EDGE_VALUES = (0, 1, 2, 7, 31, 32, 63, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x10000,
               0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF, 0x12345678)
EDGE_INPUTS = 14
RANDOM_INPUTS = 10


def functions() -> list[tuple[str, int]]:
    """Return the name and argument count of every tested function."""
    text = (HERE / "functions.def").read_text()
    return [(name, int(count)) for count, name in re.findall(r"^FUNCTION\((\d), (\w+)\)", text, re.M)]


def position_options(target: str, level: str, source: str) -> list[str]:
    """MIPS is position independent at -O2, which uses $gp and $t9 in every function."""
    if target.startswith("mips"):
        if level == "O2" and source != "runner":
            return ["-fPIC"]
        return ["-fno-pic", "-mno-abicalls", "-G0"]
    return ["-fno-pic"]


def compile_source(target: str, level: str, source: str, directory: Path) -> Path:
    triple, _, options = TARGETS[target]
    output = directory / f"{source}.o"
    subprocess.run(
        [CLANG, f"--target={triple}", *options, *COMMON, f"-{level}",
         *position_options(target, level, source), f"{source}.c", "-o", str(output)],
        check=True, cwd=HERE,
    )
    return output


def link(objects: list[Path], entry: str, output: Path) -> None:
    # Relative names keep the command usable when the linker is a Windows program.
    names = [item.name for item in objects]
    subprocess.run([LLD, *LINK, "-e", entry, *names, "-o", output.name],
                   check=True, cwd=output.parent)


def inputs(name: str, count: int) -> list[list[int]]:
    """Return the edge and random arguments for one function.  They never change."""
    source = random.Random(f"cross:{name}")
    rows = [[source.choice(EDGE_VALUES) for _ in range(count)] for _ in range(EDGE_INPUTS)]
    rows += [[source.getrandbits(32) for _ in range(count)] for _ in range(RANDOM_INPUTS)]
    return rows


def run(target: str, program: Path, rows: list[tuple[int, list[int]]]) -> list[int]:
    """Run every row under QEMU and return the results."""
    data = b"".join(struct.pack(">5I", index, *(args + [0] * (4 - len(args)))) for index, args in rows)
    qemu = os.path.join(QEMU_DIR, f"qemu-{TARGETS[target][1]}")
    program.chmod(0o755)
    output = subprocess.run([qemu, str(program)], input=data, stdout=subprocess.PIPE, check=True).stdout
    if len(output) != 4 * len(rows):
        raise RuntimeError(f"{program.name}: {len(output) // 4} results for {len(rows)} rows")
    return list(struct.unpack(f">{len(rows)}I", output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="run QEMU and write expected.json")
    options = parser.parse_args()

    names = functions()
    rows = [(index, args) for index, (name, count) in enumerate(names) for args in inputs(name, count)]
    results: dict[str, list[int]] = {}
    OUTPUT.mkdir(exist_ok=True)
    # The linker writes next to its inputs, so the work directory is beside the output.
    with tempfile.TemporaryDirectory(dir=OUTPUT) as work:
        directory = Path(work)
        for target in TARGETS:
            for level in LEVELS:
                objects = [compile_source(target, level, source, directory)
                           for source in ("functions", "firmware", "runner")]
                program = directory / f"{target}-{level}.elf"
                link(objects[:2], "firmware_entry", program)
                if options.record:
                    runner = directory / "runner.elf"
                    link([objects[0], objects[2]], "runner_entry", runner)
                    results[f"{target}-{level}"] = run(target, runner, rows)
                (OUTPUT / program.name).write_bytes(program.read_bytes())
                print(f"{program.name}: {program.stat().st_size} bytes")
    if options.record:
        write_expected(names, rows, results)


def write_expected(
    names: list[tuple[str, int]], rows: list[tuple[int, list[int]]], results: dict[str, list[int]]
) -> None:
    """Write one line for each input.  Targets that agree share an entry."""
    lines = []
    for index, (name, _) in enumerate(names):
        cases = []
        for row, (function, args) in enumerate(rows):
            if function != index:
                continue
            groups: dict[int, list[str]] = {}
            for program, values in results.items():
                groups.setdefault(values[row], []).append(program)
            common = max(groups, key=lambda value: len(groups[value]))
            others = {program: value for value, programs in groups.items() if value != common
                      for program in programs}
            cases.append([args, common, others] if others else [args, common])
        body = ",\n  ".join(json.dumps(case) for case in cases)
        lines.append(f' "{name}": [\n  {body}\n ]')
    (OUTPUT / "expected.json").write_text("{\n" + ",\n".join(lines) + "\n}\n")


if __name__ == "__main__":
    main()
