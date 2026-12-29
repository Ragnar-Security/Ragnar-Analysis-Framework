# Examples

Runnable scripts for the public API. Run them from the repository root, for
example:

```bash
uv run --extra symbex python examples/uart_lock.py
```

They use the binaries in `tests/fixtures`. Scripts that load a binary need a
headless-capable Binary Ninja (see the [README](../README.md#requirements)).
Symbolic scripts need the `symbex` extra. A script skips with a message when
something it needs is missing, except `calendar_witness.py`, which fails.

| Script | Shows | Binary Ninja |
|---|---|---|
| `emulate_demo.py` | Concrete emulation with an execution trace. | Required |
| `uart_lock.py` | Recover the code of a bare-metal image through a modeled PL011 UART, then confirm it concretely. | Required |
| `symbex_demo.py` | Every path of a function and an input for each, at MLIL or LLIL. | Required |
| `explore_demo.py` | Goal-directed search with `explore(find=, avoid=)`. | Required |
| `project_demo.py` | The `Project` and `factory` API. | Required |
| `symbex_hlil_demo.py` | HLIL symbolic execution with loop unrolling, compared with MLIL. | Required |
| `merge_demo.py` | State merging to limit path explosion. | Second part only |
| `symbex_symbolic_memory_demo.py` | Symbolic values and addresses in memory. | Second part only |
| `simprocedure_demo.py` | Custom models for library calls. | Second part only |
| `simos_demo.py` | argv, stdin and per-descriptor I/O. | Not needed |
| `taint_demo.py` | Vulnerability presets and their report. | Second part only |
| `calendar_witness.py` | Solve for an input and replay it concretely. | Required |
| `classify_demo.py` | scikit-learn and torch classifiers on synthetic data. Needs the `ml` extra. | Not needed |

`calendar_witness.py` checks the SHA-256 of `calendar_class` before it loads the
file. A rebuilt fixture needs a new digest in the script.

[`complexity_extension/`](complexity_extension/README.md) is a sample package
that adds an analysis through the `raf.analysis` entry point.
