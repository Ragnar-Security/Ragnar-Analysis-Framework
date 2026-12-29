# Command line

```bash
uv run python -m ragnar_analysis_framework <command> [options]
```

| Command | Purpose |
|---|---|
| `features` | Write one feature record per function. |
| `index` | Embed functions and save a similarity index. |
| `classify` | Train or evaluate a classifier. |
| `emulate` | Emulate one function concretely. |
| `taint` | Report configured taint observations in one function. |
| `symbex` | Replay one supplied argument assignment. |
| `analysis` | List or run registered function analyses. |

Run `<command> --help` for every option. Help works without Binary Ninja. Commands that load a binary need the [headless API](setup.md). `features` and `index` accept several paths and globs. The other commands take one binary. None of them executes the binary.

Warnings go to stderr.

## features

```bash
uv run python -m ragnar_analysis_framework features tests/fixtures/hello tests/fixtures/branchy \
    --output features.jsonl
```

| Option | Meaning |
|---|---|
| `--output`, `-o` | Output file. For JSONL, `-` (the default) is stdout. |
| `--format`, `-f` | `jsonl` (default) or `parquet`. |

Each record has `binary`, `function_name`, `function_start`, `cfg_nodes`, `cfg_edges`, `cyclomatic_complexity`, `callee_count`, `string_ref_count`, the `llil_op_histogram`, `mlil_op_histogram` and `hlil_op_histogram` objects, and source identity (`binary_sha256`, `function_rva`). JSONL keys are sorted so that diffs are stable.

Parquet needs the `ml` extra. All rows are buffered in memory before the write. If the write fails, the command tries to save the rows to `<output>.jsonl` and exits with code 1.

Exit code 0 means at least one binary produced rows. Exit code 1 means none did, or the parquet write failed.

## index

```bash
uv run python -m ragnar_analysis_framework index tests/fixtures/hello tests/fixtures/branchy \
    --save index.jsonl --dim 128
```

| Option | Meaning |
|---|---|
| `--save`, `-s` | Write the index here. Without it, nothing is kept. |
| `--dim` | Vector width (default 128). |
| `--seed` | Feature-hash seed (default `0x42`, which the plugin expects). |
| `--model` | Registered embedding model (default `feature-hash`). |

The first line of the file is a header that identifies the vector space. See [Similarity](similarity.md). There is no command-line query; use [the library](headless.md#similarity) or [the plugin](plugin.md#find-similar-functions).

Exit code 1 means no embeddings were produced or the save failed.

## classify

```bash
# No binaries needed: a generated dataset
uv run python -m ragnar_analysis_framework classify train --synthetic --backend logreg

# A labeled corpus
uv run python -m ragnar_analysis_framework classify train --backend logreg \
    --corpus 'corpus/*' --labels labels.json --level function --model-out model.zip

uv run python -m ragnar_analysis_framework classify eval --model model.zip \
    --corpus 'corpus/*' --labels labels.json --level function --trust-local-model
```

Needs the `ml` extra.

| Option | `train` | `eval` | Meaning |
|---|---|---|---|
| `--synthetic` | yes | yes | Use a generated dataset. Give this or `--corpus`, not both. |
| `--corpus`, `--labels` | yes | yes | Binaries, and a JSON object mapping `binary` or `binary::function` to a label. |
| `--level` | yes | yes | `function` (default) or `binary`. |
| `--backend` | yes | | `random_forest` (default), `gradient_boosting`, `logreg`, `svm` or `torch_mlp`. |
| `--model-out` | yes | | Save the trained model. |
| `--test-size` | yes | | Held-out fraction (default 0.25). |
| `--seed`, `--dim` | yes | yes | Random seed and embedding width. |
| `--model` | | yes | Saved model to load (required). |
| `--trust-local-model` | | yes | Allow loading a scikit-learn model. |

Loading a scikit-learn model unpickles data, which can run code. Use `--trust-local-model` only for files you made or reviewed.

## emulate

```bash
uv run python -m ragnar_analysis_framework emulate tests/fixtures/elf-x86-64/calendar_class \
    --function calendar_classify --report emulator.json
```

| Option | Meaning |
|---|---|
| `--function`, `-f` | Function name or `0x` start address. |
| `--entry` | Start at the entry point (the default). |
| `--il-level` | `llil` (default) or `mlil`. |
| `--max-steps` | Step budget (default 100000). |
| `--show-regs` | Print the final registers. |
| `--report` | Write a JSON report with the instruction trace. |

At `mlil`, called functions are not entered. The output and report list what was skipped or suspect; see [Architectures](architectures.md).

## taint

```bash
uv run python -m ragnar_analysis_framework taint tests/fixtures/elf-x86-64/calendar_class \
    --function calendar_classify --source rdi:day --sink calendar_other:rdi --report taint.json
```

| Option | Meaning |
|---|---|
| `--function`, `-f` | Function name or `0x` start address (required). |
| `--source` | `REGISTER:LABEL`, or `stack:N:LABEL` for a stack argument. Repeatable, required. |
| `--sink` | `SYMBOL` or `SYMBOL:PLACE[,PLACE...]`, where a place is a register or `stack:N`. Repeatable, required. |
| `--max-steps` | LLIL step budget. |
| `--report` | Write a JSON report. |

See [Taint analysis](taint.md).

### Reports and exit codes of emulate and taint

Open a report in Binary Ninja with **Ragnar Analysis Framework\Open Analysis Report**. The report records the binary's SHA-256 and image base, and import checks both.

Exit code 0 is a completed run, 1 is an error or an exhausted step budget, and 4 is cancellation (Ctrl+C). Partial trace and results are kept.

## symbex

`symbex` replays one supplied argument assignment through one function in a strict LLIL model. It does not generate inputs, try other assignments or launch the binary. It supports only x86-64 Linux ELF with the System V ABI and the six register argument slots. It does not need the solver extra.

```bash
uv run python -m ragnar_analysis_framework symbex tests/fixtures/elf-x86-64/calendar_class \
    --function calendar_classify --find 0x401029 --avoid 0x401030 \
    --arg 0:scalar:day:8:3 --export-request calendar-case.json --json

uv run python -m ragnar_analysis_framework symbex tests/fixtures/elf-x86-64/calendar_class \
    --request calendar-case.json --json
```

Give either `--function` (an exact name or start address, with at least one `--find`) or `--request` (a saved case). A saved case keeps its digest, image base, Binary Ninja build, targets, budgets and inputs, and cannot be combined with direct input or budget options.

`--find` and `--avoid` are machine instruction addresses and can be repeated. Replay stops before the first one reached. Avoid wins a tie.

| `--arg` form | Example | Meaning |
|---|---|---|
| `SLOT:int:VALUE` | `0:int:3` | Integer in a slot. |
| `SLOT:scalar:NAME:BITS:VALUE` | `0:scalar:day:8:3` | Named integer with a width. |
| `SLOT:buffer:NAME:ADDRESS:HEX` | `1:buffer:tag:0x60000000:00e3` | Bytes in address order; the slot gets the address. |

Slots start at zero.

Budgets: `--max-steps`, `--max-loop-iters`, `--max-call-depth`. The options `--max-forks`, `--max-depth`, `--max-solver-queries` and `--solver-timeout-ms` are recorded in the case but replay neither forks nor calls a solver.

`--export-request FILE` writes the case, including input values, to a new file. `--json` prints one versioned result on stdout.

| Exit code | Meaning |
|---|---|
| 0 | The input reached a find address, confirmed in modeled LLIL (not by native execution). |
| 1 | Search completed without a witness. Replay of one assignment does not return this. |
| 2 | Invalid request, execution error or export error. |
| 3 | Approximate finding, miss or incomplete run. A miss applies only to this input. |
| 4 | Cancelled. |

## analysis

```bash
uv run python -m ragnar_analysis_framework analysis list --json
uv run python -m ragnar_analysis_framework analysis run block-count \
    tests/fixtures/elf-x86-64/calendar_class --function calendar_classify --json
```

`list` opens no binary. `run` needs `--function`. Exit code 4 is cancellation and 1 is a selection, load or analysis error. Installed extensions are ordinary Python code that runs in your process, so install only ones you trust. See [Extending](extending.md#function-analysis-extension).
