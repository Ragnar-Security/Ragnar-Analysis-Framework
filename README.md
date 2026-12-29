# Ragnar Analysis Framework

A Python library and Binary Ninja plugin for program analysis over Binary Ninja
IL: concrete emulation, taint tracking, symbolic execution, and feature
extraction for machine learning.

It is for reverse engineers, security researchers and tool authors who want to
script these analyses, run them headlessly, or start them from the Binary Ninja
UI. It can also run raw firmware against modeled hardware.

## Status

**Alpha.** The API can change between releases. The analyses model a subset of
what a real processor and operating system do, and some IL operations are not
implemented. Check the diagnostics in a result before you rely on it. A search
that finds nothing is not proof that nothing exists.

## Requirements

* Binary Ninja. It is not installed from PyPI, and this project does not include
  it. The Free edition has no API, so it cannot run this.
* Running outside the UI (command line, scripts, tests) needs a headless-capable
  license: Commercial, Ultimate or a headless license. Non-Commercial (formerly
  Personal) licenses gained headless use in development build 6.1.11379, and
  stable releases older than that do not have it. See
  [Vector 35's announcement](https://binary.ninja/2026/12/24/headless-for-non-commercial.html)
  and [purchase page](https://binary.ninja/purchase/). The plugin inside the UI
  works with any paid edition.
* Python 3.10 and [uv](https://docs.astral.sh/uv/).

Tested with Binary Ninja 6.0. Older releases are not tested.

## Install

Clone the repository and create the environment. `symbex` adds z3 for symbolic
execution. `ml` adds torch, scikit-learn and pyarrow. Leave out what you do not
need.

```bash
git clone https://github.com/Ragnar-Security/Ragnar-Analysis-Framework.git
cd Ragnar-Analysis-Framework
uv sync --group dev --extra symbex --extra ml
```

Then add Binary Ninja's Python API to the environment with the script that ships
with Binary Ninja:

```bash
# macOS
uv run python "/Applications/Binary Ninja.app/Contents/Resources/scripts/install_api.py"
# Linux (use the directory where you unpacked Binary Ninja)
uv run python ~/binaryninja/scripts/install_api.py
# Windows (PowerShell)
uv run python "C:\Program Files\Vector35\BinaryNinja\scripts\install_api.py"
```

Check it:

```bash
uv run python -c "import binaryninja, ragnar_analysis_framework; print('ok')"
```

### Plugin

Link the repository root into Binary Ninja's plugin folder, then restart Binary
Ninja.

macOS:

```bash
ln -s "$PWD" "$HOME/Library/Application Support/Binary Ninja/plugins/RagnarAnalysisFramework"
```

Linux:

```bash
ln -s "$PWD" ~/.binaryninja/plugins/RagnarAnalysisFramework
```

Windows (Command Prompt):

```bat
mklink /J "%APPDATA%\Binary Ninja\plugins\RagnarAnalysisFramework" "%CD%"
```

The UI uses its own Python, so it also needs `numpy`, and `z3-solver` for
symbolic execution. Install them with **Install python3 module** in the command
palette, or point the `python.virtualenv` setting at the `site-packages` folder
of a matching virtual environment. See [docs/setup.md](docs/setup.md).

## Concrete emulation

Run from the repository root:

```python
from ragnar_analysis_framework.analyses.emulator import emulate_function, format_result
from ragnar_analysis_framework.headless import load_binary

bv = load_binary("tests/fixtures/branchy")
function = bv.get_functions_by_name("_main")[0]
result = emulate_function(bv, function)
print(format_result(result))
```

The same from the command line:

```bash
uv run python -m ragnar_analysis_framework emulate tests/fixtures/branchy --function _main
```

## Symbolic input through a UART

`tests/fixtures/raw-aarch64/uart_lock.img` is a raw AArch64 image that reads a
code from a PL011 UART and prints `Open` or `Denied`. This feeds it symbolic
bytes and solves for the code:

```python
import binaryninja

from ragnar_analysis_framework import ILLevel, Project
from ragnar_analysis_framework.core.sim.mmio import PL011

BASE = 0x80000
bv = binaryninja.load(
    "tests/fixtures/raw-aarch64/uart_lock.img",
    options={"loader.imageBase": BASE, "loader.platform": "aarch64"},
)
if bv.get_function_at(BASE) is None:  # a raw image has no symbols
    bv.create_user_function(BASE)
    bv.update_analysis_and_wait()

project = Project(bv)
state = project.factory.blank_state(il=ILLevel.LLIL)
rx = project.factory.symbolic_bytes("rx", 16)
state.mmio.map(PL011(0x3F201000, rx=rx))

manager = project.factory.simulation_manager(
    state, bv.get_function_at(BASE), max_loop_iters=200, max_depth=256
)
manager.explore(
    find=lambda s: b"Open" in s.state.mmio.devices[0].output,
    avoid=lambda s: b"Denied" in s.state.mmio.devices[0].output,
)
found = manager.found[0].state
used = len(rx) - len(found.mmio.devices[0].rx)
print(found.solver.eval_bytes(rx[:used]))
```

[`examples/uart_lock.py`](examples/uart_lock.py) also checks the answer with a
concrete run. More scripts are listed in [examples/README.md](examples/README.md).

## Command line

`uv run python -m ragnar_analysis_framework <command> --help` lists the options.

| Command | What it does |
|---|---|
| `features` | Write per-function features as JSON lines or parquet. |
| `index` | Embed functions and save a nearest-neighbor index. |
| `classify` | Train or evaluate a function or binary classifier. |
| `emulate` | Emulate one function concretely. |
| `taint` | Track register sources to sink calls. |
| `symbex` | Replay one supplied input on an x86-64 Linux ELF function. |
| `analysis` | List or run registered analyses, including extensions. |

The target binary is analyzed, never executed.

## Plugin commands

| Menu path | What it does |
|---|---|
| `Ragnar Analysis Framework\Run Emulator\Entry` | Emulate from the entry point. |
| `Ragnar Analysis Framework\Run Emulator\At Function` | Emulate a function you name. |
| `Ragnar Analysis Framework\Run Taint Analysis\At Function` | Run taint analysis with your sources and sinks. |
| `Ragnar Analysis Framework\Find Dangerous Flows\At Function` | Run the command injection, format string and buffer overflow presets. |
| `Ragnar Analysis Framework\Open Analysis Report` | Open a JSON report written by `emulate` or `taint`. |
| `Ragnar Analysis Framework\Run Registered Analysis` | Run a registered analysis on the current function. |
| `Ragnar Analysis Framework\Find Similar Functions` | Search a saved index for functions like the current one. |
| `Ragnar Analysis Framework\Classify\Function` | Classify the current function with your model. |
| `Ragnar Analysis Framework\Classify\Binary` | Classify the whole binary with your model. |

The **Symbolic Analysis** sidebar replays a case exported by
`symbex --export-request`. See [docs/plugin.md](docs/plugin.md).

## Features and limits

| Area | Supported | Limits |
|---|---|---|
| Concrete emulation | LLIL and MLIL, calls and tail calls, built-in libc summaries, memory-mapped devices | No OS model beyond the summaries. Self-modifying code is not covered. MLIL can be wrong without a report. |
| Symbolic execution | LLIL, MLIL and HLIL, z3, `find` and `avoid`, state merging | Experimental. Bounded by fork, loop and depth budgets, plus a step limit if you pass one. Modeled syscalls cover Linux only. |
| Concolic execution | Library API | Experimental. |
| Input replay (`symbex`, sidebar) | Strict LLIL, explicit inputs | x86-64 Linux ELF, System V ABI only. It does not search for inputs. |
| Devices | PL011 UART | Data path only: no interrupts, timing or FIFO configuration. |
| Taint | Registers, stack arguments, stores and loads, libc copy functions, vulnerability presets | Not through `sprintf`/`snprintf` formatted arguments. |
| Machine learning | Static features, hashed embeddings, similarity search, scikit-learn and torch classifiers | Static features only. This is not learned semantic similarity. |

### Architectures

The framework works on Binary Ninja's intermediate language. How well each
architecture is tested differs:

| Level | Architectures |
|---|---|
| Compared with QEMU (44 functions, 24 inputs, `-O0` and `-O2`) | x86-64, AArch64, Arm, Thumb-2, i386, MIPS32 and MIPS64 (both byte orders), PowerPC 32-bit and 64-bit |
| Basic tests only | RISC-V 64 |
| Recognized, no test program | RISC-V 32, big-endian Arm, MSP430, PlayStation 2 (R5900), embedded PowerPC, 16-bit x86 |

LLIL is the most accurate level; MLIL can give wrong results without a report.
Check `unimplemented`, `unmodeled_intrinsics`, `skipped_calls` and
`suspect_lifts` in a result before you trust it. See
[docs/architectures.md](docs/architectures.md) for results per target and known
limits.

## Tests

```bash
uv run pytest tests/unit          # no Binary Ninja license needed
uv run pytest tests/integration   # needs a headless Binary Ninja
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Layout

```
src/ragnar_analysis_framework/
  core/       state, engine, value domains, IL adapters, memory, device models
  analyses/   emulator, taint, machine learning, extension registry
  symbex/     projects, simulation manager, symbolic and concolic execution, replay
  headless/   command line and binary loading
plugin/       Binary Ninja commands and sidebar (the only UI code)
examples/     runnable scripts and a sample extension
benchmarks/   function retrieval benchmark
tests/        unit and integration tests
```

## Documentation

Start at [docs/README.md](docs/README.md).

* [Setup](docs/setup.md), [command line](docs/cli.md),
  [headless use](docs/headless.md), [plugin](docs/plugin.md)
* [Symbolic execution](docs/symbolic-execution.md), [taint](docs/taint.md),
  [similarity](docs/similarity.md)
* [Architectures](docs/architectures.md), [API](docs/api.md),
  [architecture](docs/architecture.md), [extending](docs/extending.md)
* [Troubleshooting](docs/troubleshooting.md), [glossary](docs/glossary.md)

## Security

Report vulnerabilities privately. See [SECURITY.md](SECURITY.md).

## License

Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
