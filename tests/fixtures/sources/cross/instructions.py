"""Record what QEMU computes for the instructions that the framework corrects.

Run this on Linux.  It uses the same tools and variables as ``build.py``:

    python3 instructions.py

It writes ``tests/fixtures/cross/instructions.json``.  For each target there is
a list of ``[assembly, machine code, rows]``.  A row has the values of the two
source registers, the old value of the destination register, and the result.
"""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from build import CLANG, OUTPUT, QEMU_DIR, TARGETS, link

EDGES = (0, 1, 7, 8, 31, 32, 33, 63, 64, 65, 0x7F, 0x80, 0xFF, 0x8000, 0x7FFFFFFF, 0x80000000,
         0xFFFFFFFF, 0x100000000, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF)
ROWS = 12

POWERPC_64 = [
    "cntlzw 3, 4", "sraw 3, 4, 5", "srdi 3, 4, 8", "srdi 3, 4, 63", "clrldi 3, 4, 32",
    "rldicl 3, 4, 8, 40", "neg 3, 4", "addi 3, 4, -4", "addis 3, 4, 1", "li 3, -1",
    "addi 3, 4, 0", "addis 3, 4, -1", "lis 3, -1", "srawi 3, 4, 5",
    "srawi 3, 4, 5; addze 3, 3", "mr 3, 4; srawi 3, 3, 5; addze 3, 3", "slwi 3, 4, 8",
    "srwi 3, 4, 8", "clrlwi 3, 4, 24", "rotlwi 3, 4, 8", "rlwinm 3, 4, 8, 4, 19",
    "rlwinm 3, 4, 8, 4, 31", "rlwinm 3, 4, 31, 27, 27",
    "rlwinm 3, 4, 8, 1, 0", "rlwinm 3, 4, 8, 24, 7", "rlwinm 3, 4, 0, 24, 7", "rotlw 3, 4, 5",
    "mulli 3, 4, -7", "mullw 3, 4, 5", "and 3, 4, 5", "slw 3, 4, 5", "srw 3, 4, 5",
    "cmpd 4, 5; isel 3, 4, 5, 0", "cmpd 4, 5; isel 3, 0, 5, 1",
]
MIPS_64 = ["dsrlv $2, $4, $5", "drotrv $2, $4, $5", "dsrlv $2, $4, $0", "dsrlv $2, $0, $5"]
# target: (instructions, load three registers, store the result, write and exit)
PROGRAMS = {
    "aarch64": (
        ["lsl x0, x1, x2", "lsr x0, x1, x2", "asr x0, x1, x2", "ror x0, x1, x2",
         "lsl w0, w1, w2", "lsr w0, w1, w2", "asr w0, w1, w2", "ror w0, w1, w2"],
        "ldp x1, x2, [x9], #16\nldr x0, [x9], #8", "str x0, [x10], #8",
        "adrp x9, rows\nadd x9, x9, :lo12:rows\nadrp x10, results\nadd x10, x10, :lo12:results",
        "mov x8, #64\nmov x0, #1\nadrp x1, results\nadd x1, x1, :lo12:results\nldr x2, =SIZE\n"
        "svc #0\nmov x8, #93\nmov x0, #0\nsvc #0\n.ltorg",
    ),
    "arm": (
        ["sxtb r0, r1", "sxtb r0, r1, ror #8", "sxtb r0, r1, ror #24", "smmul r0, r1, r2",
         "smmulr r0, r1, r2", "cmp r1, r2; sxtblt r0, r1", "cmp r1, r2; smmulne r0, r1, r2"],
        "ldr r1, [r9], #4\nldr r2, [r9], #4\nldr r0, [r9], #4", "str r0, [r10], #4",
        "movw r9, #:lower16:rows\nmovt r9, #:upper16:rows\n"
        "movw r10, #:lower16:results\nmovt r10, #:upper16:results",
        "mov r7, #4\nmov r0, #1\nmovw r1, #:lower16:results\nmovt r1, #:upper16:results\n"
        "movw r2, #SIZE\nsvc #0\nmov r7, #1\nmov r0, #0\nsvc #0",
    ),
    **{target: (
        MIPS_64,
        "ld $4, 0($16)\nld $5, 8($16)\nld $2, 16($16)\ndaddiu $16, $16, 24",
        "sd $2, 0($17)\ndaddiu $17, $17, 8",
        "lui $16, %hi(rows)\ndaddiu $16, $16, %lo(rows)\n"
        "lui $17, %hi(results)\ndaddiu $17, $17, %lo(results)",
        "li $2, 5001\nli $4, 1\nlui $5, %hi(results)\ndaddiu $5, $5, %lo(results)\n"
        "li $6, SIZE\nsyscall\nli $2, 5058\nli $4, 0\nsyscall",
    ) for target in ("mips64", "mips64el")},
    "ppc": (
        ["cntlzw 3, 4", "sraw 3, 4, 5"],
        "lwz 4, 0(14)\nlwz 5, 4(14)\nlwz 3, 8(14)\naddi 14, 14, 12",
        "stw 3, 0(15)\naddi 15, 15, 4",
        "lis 14, rows@ha\naddi 14, 14, rows@l\nlis 15, results@ha\naddi 15, 15, results@l",
        "li 0, 4\nli 3, 1\nlis 4, results@ha\naddi 4, 4, results@l\nli 5, SIZE\nsc\n"
        "li 0, 1\nli 3, 0\nsc",
    ),
    **{target: (
        POWERPC_64,
        "ld 4, 0(14)\nld 5, 8(14)\nld 3, 16(14)\naddi 14, 14, 24",
        "std 3, 0(15)\naddi 15, 15, 8",
        "lis 14, rows@ha\naddi 14, 14, rows@l\nlis 15, results@ha\naddi 15, 15, results@l",
        "li 0, 4\nli 3, 1\nlis 4, results@ha\naddi 4, 4, results@l\nli 5, SIZE\nsc\n"
        "li 0, 1\nli 3, 0\nsc",
    ) for target in ("ppc64", "ppc64le")},
}


def rows_for(instruction: str, bits: int) -> list[list[int]]:
    source = random.Random(f"instruction:{instruction}")
    mask = (1 << bits) - 1
    rows = [[source.choice(EDGES) & mask for _ in range(3)] for _ in range(ROWS - 4)]
    return rows + [[source.getrandbits(bits) for _ in range(3)] for _ in range(4)]


def assemble(target: str, text: str, directory: Path, name: str) -> Path:
    triple, _, options = TARGETS[target]
    source = directory / f"{name}.S"
    source.write_text(text + "\n")
    output = directory / f"{name}.o"
    # The assembler inserts nothing: MIPS delay slots do not matter here.
    extra = ["-mips64r2", "-fno-pic", "-mno-abicalls"] if target.startswith("mips64") else []
    subprocess.run([CLANG, f"--target={triple}", *options, *extra, "-c", str(source),
                    "-o", str(output)], check=True)
    return output


def machine_code(target: str, instruction: str, directory: Path) -> str:
    item = assemble(target, instruction.replace(";", "\n"), directory, "one")
    text = directory / "one.bin"
    tool = os.environ.get("OBJCOPY", "llvm-objcopy")
    subprocess.run([tool, "-O", "binary", "-j", ".text", str(item), str(text)], check=True)
    return text.read_bytes().hex()


def main() -> None:
    recorded = {}
    with tempfile.TemporaryDirectory(dir=OUTPUT) as work:
        directory = Path(work)
        for target, (instructions, load, store, begin, end) in PROGRAMS.items():
            size = 8 if "64" in target else 4
            is_big = target in ("mips64", "ppc", "ppc64")
            order, unit = ">" if is_big else "<", "Q" if size == 8 else "I"
            table = [(text, rows_for(text, size * 8)) for text in instructions]
            count = sum(len(rows) for _, rows in table)
            body = "\n".join(
                f"{load}\n{text.replace(';', chr(10))}\n{store}"
                for text, rows in table for _ in rows
            )
            data = "\n".join(
                f".{size}byte {value:#x}" for _, rows in table for row in rows for value in row
            )
            program = assemble(
                target,
                f".text\n.globl _start\n_start:\n{begin}\n{body}\n"
                f"{end.replace('SIZE', str(count * size))}\n"
                f".data\n.balign 8\nrows:\n{data}\n.bss\n.balign 8\nresults:\n"
                f".skip {count * size}",
                directory, "all",
            )
            link([program], "_start", directory / "all.elf")
            (directory / "all.elf").chmod(0o755)
            output = subprocess.run(
                [os.path.join(QEMU_DIR, f"qemu-{TARGETS[target][1]}"), str(directory / "all.elf")],
                stdout=subprocess.PIPE, check=True,
            ).stdout
            results = iter(struct.unpack(f"{order}{count}{unit}", output))
            recorded[target] = [
                [text, machine_code(target, text, directory), [[*row, next(results)] for row in rows]]
                for text, rows in table
            ]
            print(target, count, "results")
    lines = [
        f"{json.dumps(target)}: [\n" + ",\n".join(json.dumps(entry) for entry in entries) + "\n]"
        for target, entries in recorded.items()
    ]
    path = OUTPUT / "instructions.json"
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", newline="\n")


if __name__ == "__main__":
    main()
