# Taint analysis

Taint analysis seeds labels on registers at function entry, runs the function, and reports calls where a labeled argument reaches a configured sink. It follows one concrete path: labels never change which branch is taken.

## Use it

- CLI: [`taint`](cli.md#taint)
- Plugin: [Run Taint Analysis](plugin.md#taint-analysis) and [Find Dangerous Flows](plugin.md#find-dangerous-flows)
- Library: [`analyze_function`](headless.md#taint)
- Example: [`examples/taint_demo.py`](../examples/taint_demo.py)

## Sources and sinks

`TaintSource(register, label)` labels a register or a stack argument. Only the label matters. At LLIL use a register name or `stack:N`, where `stack:0` is the first argument on the stack. At MLIL and HLIL you can also use the variable name Binary Ninja assigns.

`TaintSink(symbol, arg_registers=())` watches calls and tail calls to `symbol`. A leading underscore on the callee name is ignored. `arg_registers` takes register names and `stack:N`. Without it, the arguments come from the callee's calling convention: registers first, then `stack:N`. At MLIL and HLIL, without `arg_registers`, the arguments of the call itself are checked.

`argument_names(bv, function, count)` returns those places for a function. i386 passes all arguments on the stack:

```python
import binaryninja
from ragnar_analysis_framework.analyses.taint import (
    TaintSink, TaintSource, analyze_function, argument_names,
)

with binaryninja.load("tests/fixtures/cross/i386-O0.elf") as bv:
    caller = bv.get_functions_by_name("tail_call")[0]
    callee = bv.get_functions_by_name("finish")[0]
    report = analyze_function(
        bv, caller,
        sources=[TaintSource(argument_names(bv, caller, 2)[0], "first")],
        sinks=[TaintSink("finish", argument_names(bv, callee, 2))],
    )
    for hit in report.hits:
        print(hit.tainted_args)  # the label arrives in stack:1
```

In the command line and the plugin, write a source as `register:label` or `stack:N:label`.

## Results

A `TaintReport` lists a `TaintHit` for each call where at least one watched argument carries a label. A hit records the sink, the callee name and start, the calling function, the call's machine address and IL index, and the labels per argument. The report also has step counts, budget and cancellation flags, diagnostics and an optional trace. A partial run keeps its hits.

An empty report is not clean if any of these is not empty:

- `skipped_calls`: calls and jumps whose target did not run.
- `unchecked_sinks`: sinks that were called with no argument place to check.
- `suspect_lifts`: instructions that ran and that Binary Ninja lifts wrongly.

## What is tracked

- Register and variable flows through arithmetic and copies.
- Direct stores and loads, such as stack spills and `*p = x`.
- Copies made by the `strcpy`, `strncpy`, `strcat` and `memcpy` summaries, when the pointers are concrete.

## What is not tracked

- Format arguments expanded by `sprintf` and `snprintf`.
- Return values of summarized functions, which come back without labels.
- Sources other than registers and variables, such as file or network reads.
- Paths the run does not take.
- At MLIL and HLIL, anything inside called functions.
- Self-modified code. The run uses Binary Ninja's view of the original bytes.

An empty report is not proof that no flow exists.

## Presets

`analyses.taint_presets.find_dangerous_flows` runs these checks and `format_findings` renders them.

| Preset | Sinks (watched argument) |
|---|---|
| `command-injection` | `system`, `popen`, `execve`, `execl`, `execlp`, `execvp` (first) |
| `format-string` | `printf` (first), `fprintf`, `sprintf`, `syslog` (second), `snprintf` (third) |
| `buffer-overflow` | `strcpy`, `strcat`, `memcpy` (source, the second) |

The function's parameters are seeded with the label `input`. Calls that are dangerous regardless of taint, such as `gets`, are not reported. The lists are not exhaustive.
