"""Build the frozen arithmetic retrieval corpus on Linux x86-64.

corpus.json assigns labels and source lineages before retrieval is measured.
Each split/role has its own C translation unit. The linker orders functions by
per-build hashed symbols; labels never enter those hashes or the generated C.
Use the unstripped symbol table only for ground truth, then publish stripped ELFs
with unwind entries intact so their functions can still be discovered statically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple, TypedDict

HERE = Path(__file__).resolve().parent
SPLITS = ("dev", "holdout")
ROLES = ("gallery", "query")
COMMON_FLAGS = (
    "-std=c11",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Werror",
    "-m64",
    "-march=x86-64",
    "-ffreestanding",
    "-ffunction-sections",
    "-fno-pie",
    "-fno-stack-protector",
    "-fasynchronous-unwind-tables",
    "-nostdlib",
    "-static",
    "-fuse-ld=bfd",
    "-Wl,--eh-frame-hdr,--sort-section=name,--build-id=none",
)


class Build(TypedDict):
    split: str
    role: str
    compiler: str
    optimization: str


class SemanticClass(TypedDict):
    split: str
    family: str
    label: str
    lineages: dict[str, str]


class Corpus(TypedDict):
    builds: list[Build]
    classes: list[SemanticClass]


class Identity(TypedDict):
    lineage: str
    label: str


class FunctionRecord(Identity):
    rva: int


class BuildRecord(TypedDict):
    path: str
    sha256: str
    compiler: str
    compiler_version: str
    flags: list[str]
    split: str
    role: str
    functions: list[FunctionRecord]


class LoadSegment(NamedTuple):
    offset: int
    start: int
    file_size: int
    executable: bool


def _load_corpus(path: Path) -> Corpus:
    spec: Corpus = json.loads(path.read_text(encoding="utf-8"))
    matrix = [
        (build["split"], build["role"], build["optimization"], build["compiler"])
        for build in spec["builds"]
    ]
    expected = {
        (split, role, optimization, "clang" if (split, role) == ("holdout", "query") else "gcc")
        for split in SPLITS
        for role in ROLES
        for optimization in ("-O0", "-O2")
    }
    if len(matrix) != len(expected) or set(matrix) != expected:
        raise ValueError("corpus must have one build for each frozen split/role/optimization")

    labels: set[str] = set()
    lineages: set[str] = set()
    family_splits: dict[str, str] = {}
    counts = dict.fromkeys(SPLITS, 0)
    for item in spec["classes"]:
        split, label, family = item["split"], item["label"], item["family"]
        if split not in counts or not label or not family:
            raise ValueError(f"invalid semantic class: {item!r}")
        if label in labels:
            raise ValueError(f"duplicate label: {label}")
        if family_splits.setdefault(family, split) != split:
            raise ValueError(f"family crosses splits: {family}")
        if set(item["lineages"]) != set(ROLES):
            raise ValueError(f"expected a gallery and query lineage for {label}")
        for lineage in item["lineages"].values():
            if not re.fullmatch(r"[0-9a-f]{8}", lineage):
                raise ValueError(f"invalid lineage ID: {lineage}")
            if lineage in lineages:
                raise ValueError(f"duplicate lineage: {lineage}")
            lineages.add(lineage)
        labels.add(label)
        counts[split] += 1
    if counts["dev"] < 4 or counts["holdout"] < 12:
        raise ValueError("corpus requires at least 4 dev and 12 holdout classes")
    return spec


def _build_name(build: Build) -> str:
    return f"{build['split']}-{build['role']}{build['optimization']}"


def _symbols(build: Build, classes: list[SemanticClass]) -> dict[str, Identity]:
    namespace = f"retrieval-v1:{_build_name(build)}:{build['compiler']}"
    symbols: dict[str, Identity] = {}
    for item in classes:
        if item["split"] != build["split"]:
            continue
        lineage = item["lineages"][build["role"]]
        digest = hashlib.sha256(f"{namespace}:{lineage}".encode("ascii")).hexdigest()
        symbol = f"f_{digest[:24]}"
        if symbol in symbols:
            raise ValueError(f"fixture symbol collision in {_build_name(build)}")
        symbols[symbol] = {"lineage": lineage, "label": item["label"]}
    return dict(sorted(symbols.items()))


def _render_source(root: Path, build: Build, symbols: dict[str, Identity]) -> str:
    path = root / "sources" / f"{build['split']}_{build['role']}.c"
    source = path.read_text(encoding="utf-8")
    definitions = re.findall(r"^uint32_t (fixture_[0-9a-f]{8})\(", source, re.MULTILINE)
    aliases = {f"fixture_{item['lineage']}": symbol for symbol, item in symbols.items()}
    if len(definitions) != len(aliases) or set(definitions) != set(aliases):
        raise ValueError(f"source definitions do not match frozen lineages in {path.name}")
    # The independent source stays readable. Only the generated symbol reaches the ELF.
    renames = "".join(f"#define {name} {hashed}\n" for name, hashed in aliases.items())
    return renames + "\n" + source


def _run(args: tuple[str, ...], cwd: Path) -> str:
    return subprocess.run(
        args,
        cwd=cwd,
        env={**os.environ, "LC_ALL": "C"},
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    ).stdout


def _load_segments(headers: str) -> list[LoadSegment]:
    segments = []
    for line in headers.splitlines():
        fields = line.split()
        if fields and fields[0] == "LOAD":
            segments.append(
                LoadSegment(
                    offset=int(fields[1], 16),
                    start=int(fields[2], 16),
                    file_size=int(fields[4], 16),
                    executable="E" in "".join(fields[6:-1]),
                )
            )
    if not segments or not any(segment.executable for segment in segments):
        raise ValueError("ELF has no executable PT_LOAD segment")
    return segments


def _function_records(
    listing: str,
    loads: list[LoadSegment],
    symbols: dict[str, Identity],
) -> list[FunctionRecord]:
    ranges: dict[str, tuple[int, int]] = {}
    for line in listing.splitlines():
        fields = line.split()
        if not fields or not fields[0].startswith("f_"):
            continue
        name = fields[0]
        if name not in symbols or name in ranges or len(fields) != 4 or fields[1] != "T":
            raise ValueError(f"unexpected fixture symbol: {line}")
        start, size = (int(field, 16) for field in fields[2:])
        ranges[name] = (start, start + size)
    if missing := symbols.keys() - ranges.keys():
        raise ValueError(f"missing fixture symbols: {', '.join(sorted(missing))}")

    base = min(segment.start for segment in loads)
    records: list[FunctionRecord] = []
    past_end = base
    for name, identity in symbols.items():
        start, end = ranges[name]
        if end <= start or not any(
            segment.executable
            and segment.start <= start <= end <= segment.start + segment.file_size
            for segment in loads
        ):
            raise ValueError(f"fixture symbol outside executable file-backed range: {name}")
        if start < past_end:
            raise ValueError(f"unexpected fixture order or overlap: {name}")
        past_end = end
        records.append(
            {"rva": start - base, "lineage": identity["lineage"], "label": identity["label"]}
        )
    return records


def _validate_stripped(
    image: Path,
    loads: list[LoadSegment],
    functions: list[FunctionRecord],
) -> None:
    cwd = image.parent
    headers = _run(("readelf", "-lW", image.name), cwd)
    if _load_segments(headers) != loads:
        raise ValueError(f"load segments changed during stripping: {image.name}")
    sections = _run(("readelf", "-SW", image.name), cwd)
    names = set(re.findall(r"^\s*\[\s*\d+\]\s+(\.\S+)", sections, re.MULTILINE))
    if names & {".symtab", ".dynsym", ".comment"}:
        raise ValueError(f"unexpected symbol or compiler metadata section: {image.name}")
    if not {".eh_frame", ".eh_frame_hdr"} <= names:
        raise ValueError(f"missing unwind sections: {image.name}")

    # FDEs expose function ranges to a static analyzer without exposing symbol names.
    frames = _run(("readelf", "--debug-dump=frames", image.name), cwd)
    starts = {int(pc, 16) for pc in re.findall(r"\bFDE\b.*\bpc=([0-9a-f]+)\.\.", frames)}
    base = min(segment.start for segment in loads)
    if any(base + item["rva"] not in starts for item in functions):
        raise ValueError(f"missing fixture unwind entry: {image.name}")


def _build(
    build: Build,
    classes: list[SemanticClass],
    compiler_version: str,
    stage: Path,
) -> BuildRecord:
    name = _build_name(build)
    scratch = stage / name
    scratch.mkdir()
    symbols = _symbols(build, classes)
    (scratch / "fixture.c").write_text(_render_source(HERE, build, symbols), encoding="utf-8")

    # GCC and Clang emit .text.<symbol> with -ffunction-sections. GNU ld sorts those
    # sections by name, so source order and compiler reordering cannot leak label order.
    # Choose an entry symbol to avoid linking a runtime or adding a callable driver.
    flags = [*COMMON_FLAGS, build["optimization"], f"-Wl,-e,{next(iter(symbols))}"]
    unstripped = "unstripped.elf"
    _run((build["compiler"], *flags, "fixture.c", "-o", unstripped), scratch)
    header = _run(("readelf", "-hW", unstripped), scratch)
    for field in ("Class:\\s+ELF64", "Type:\\s+EXEC", "Machine:\\s+Advanced Micro Devices X86-64"):
        if not re.search(field, header):
            raise ValueError(f"expected a linked Linux x86-64 ELF: {name}")
    loads = _load_segments(_run(("readelf", "-lW", unstripped), scratch))
    listing = _run(("nm", "--defined-only", "--format=posix", "--radix=x", unstripped), scratch)
    functions = _function_records(listing, loads, symbols)

    image = stage / f"{name}.elf"
    _run(
        ("strip", "--strip-all", "--remove-section=.comment", "-o", str(image), unstripped), scratch
    )
    _validate_stripped(image, loads, functions)
    # These are analysis images, not programs to run.
    image.chmod(0o644)
    return {
        "path": image.name,
        "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "compiler": build["compiler"],
        "compiler_version": compiler_version,
        "flags": flags,
        "split": build["split"],
        "role": build["role"],
        "functions": functions,
    }


def build_corpus(output: Path) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"output directory must be empty: {output}")
    spec = _load_corpus(HERE / "corpus.json")
    versions: dict[str, str] = {}
    for build in spec["builds"]:
        compiler = build["compiler"]
        if compiler not in versions:
            versions[compiler] = _run((compiler, "--version"), output).splitlines()[0]

    # Nothing becomes visible as a corpus until all images and their records are checked.
    with tempfile.TemporaryDirectory(prefix=".build-", dir=output) as work:
        stage = Path(work)
        records = [
            _build(build, spec["classes"], versions[build["compiler"]], stage)
            for build in spec["builds"]
        ]
        if len({item["sha256"] for item in records}) != len(records):
            raise ValueError("fixture builds produced duplicate stripped ELF hashes")
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps({"builds": records}, indent=2) + "\n", encoding="utf-8")
        for item in records:
            (stage / item["path"]).replace(output / item["path"])
        manifest.replace(output / manifest.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "output_dir", type=Path, help="new or empty directory for the analysis corpus"
    )
    args = parser.parse_args()
    if sys.platform != "linux" or platform.machine() != "x86_64":
        parser.error("the corpus requires Linux x86-64 with GCC, Clang, and GNU binutils")
    try:
        build_corpus(args.output_dir)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"build_corpus: {exc}\n")


if __name__ == "__main__":
    main()
