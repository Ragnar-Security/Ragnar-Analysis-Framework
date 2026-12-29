# Headless use

The library needs Binary Ninja only when an analysis runs. Modules import without it. Set up the API as described in [Setup](setup.md).

`ragnar_analysis_framework.headless.load_binary(path)` wraps `binaryninja.load` and returns `None`, with a warning, instead of raising.

## Concrete emulation

```python
import binaryninja
from ragnar_analysis_framework.analyses.emulator import emulate_function, format_result

with binaryninja.load("tests/fixtures/branchy") as bv:
    fn = bv.get_function_at(bv.entry_point)
    result = emulate_function(bv, fn, trace=True)
    print(format_result(result))
```

`emulate_entry(bv)` starts at the entry point. Keyword arguments include `max_steps`, `il_level` (`ILLevel.LLIL` by default), `registry`, `trace`, `is_cancelled`, `args`, `enter_calls` and `devices` for [memory-mapped peripherals](symbolic-execution.md#bare-metal-firmware-statemmio).

`args` are integers passed as the calling convention requires, in registers and then on the stack. Each fills one register or stack slot, so split a 64-bit value on a 32-bit target as its ABI does. `enter_calls=True` makes MLIL run local callees; LLIL always does. `result.return_value` is the return register, or `None` if the function did not return.

```python
import binaryninja
from ragnar_analysis_framework.analyses.emulator import emulate_function

with binaryninja.load("tests/fixtures/cross/i386-O2.elf") as bv:
    fn = bv.get_functions_by_name("many_arguments")[0]
    result = emulate_function(bv, fn, args=[5, 7])
    print(result.return_value, result.skipped_calls, result.suspect_lifts)
```

Check these before trusting a result:

| Field | Meaning |
|---|---|
| `halted_at_step_budget` | The run was cut off. |
| `unimplemented` | Skipped opcodes. The final state is unreliable. |
| `unmodeled_intrinsics` | Their outputs read as zero. |
| `skipped_calls` | Calls and jumps whose target did not run. The final state is incomplete. |
| `suspect_lifts` | Instructions that Binary Ninja lifts wrongly. The result can be wrong. |
| `halted_at_unknown_target` | A jump or return went to an address without known code. |

Empty fields do not guarantee a right result at MLIL. See [Architectures](architectures.md#limits-of-mlil).

## Features

```python
import binaryninja
from ragnar_analysis_framework.analyses.ml.features import extract_binary_features

with binaryninja.load("tests/fixtures/branchy") as bv:
    for record in extract_binary_features(bv):
        print(record.function_name, record.cyclomatic_complexity)
```

`extract_function_features(function)` handles one function. A function that fails to extract is logged and skipped.

## Taint

```python
import binaryninja
from ragnar_analysis_framework.analyses.taint import TaintSink, TaintSource, analyze_function

with binaryninja.load("/path/to/binary") as bv:
    fn = bv.get_functions_by_name("main")[0]
    report = analyze_function(
        bv, fn,
        sources=[TaintSource(register="rdi", label="argv")],
        sinks=[TaintSink(symbol="system", arg_registers=("rdi",))],
    )
    for hit in report.hits:
        print(hit.callee_name, hit.tainted_args)
```

See [Taint analysis](taint.md).

## Symbolic execution

Requires the `symbex` extra. The higher-level `Project` interface is described in [Symbolic execution](symbolic-execution.md). The lower-level worklist driver enumerates paths:

```python
import binaryninja
from ragnar_analysis_framework.symbex.driver import symbex_function

with binaryninja.load("tests/fixtures/branchy") as bv:
    fn = bv.get_functions_by_name("_classify")[0]
    report = symbex_function(bv, fn, max_depth=8, fork_budget=128)
    print(len(report.completed_paths), "paths,", report.fork_count, "forks")
```

The limits are `max_depth` (forks per path), `max_loop_iters` (visits per instruction per path) and `fork_budget` (forks per run). Check `pruned_paths`, `budget_exhausted_paths`, `errored_paths`, `unconstrained_paths`, `incomplete_paths` (paths that went to an address without known code), `skipped_calls` and `suspect_lifts` too.

By default every register starts as a fresh symbolic value. Pass `seed_state=` to control the input layout.

## Concolic execution

Requires the `symbex` extra.

```python
import binaryninja
from ragnar_analysis_framework.symbex.concolic import ConcolicSeed, concolic_function

with binaryninja.load("tests/fixtures/branchy") as bv:
    fn = bv.get_functions_by_name("_classify")[0]
    report = concolic_function(
        bv, fn,
        seeds=[ConcolicSeed(register="x0", symbolic_name="input", concrete_value=42)],
        max_iterations=8,
    )
    for path in report.paths:
        print(path.seeds, path.completed)
```

Each iteration runs one concrete path, then asks the solver for inputs that flip a branch. Name the seed register for your architecture (`x0` for the arm64 fixture above, `rdi` on x86-64).

## Similarity

Requires no extra for the default model.

```python
import binaryninja
from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
from ragnar_analysis_framework.analyses.ml.pipelines import Pipeline

pipeline = Pipeline(model=FeatureHashEmbedding(dim=128))
for path in ("tests/fixtures/hello", "tests/fixtures/branchy"):
    with binaryninja.load(path) as bv:
        pipeline.process_binary(bv)
pipeline.save_index("index.jsonl")

loaded = Pipeline(model=FeatureHashEmbedding(dim=128))
loaded.load_index("index.jsonl")
target = loaded.index[0]
for neighbor, score in loaded.query(target, k=5):
    print(f"{score:.3f}  {neighbor.function_name}  {neighbor.binary}")
```

See [Similarity and classification](similarity.md).

## Examples

Runnable scripts are in [`examples/`](../examples/README.md).
