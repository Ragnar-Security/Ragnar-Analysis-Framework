# Cyclomatic complexity extension

A standalone example wheel for the Ragnar Analysis Framework. Its
`cyclomatic-complexity` analysis counts native basic blocks (`N`) and their
reported outgoing edges (`E`), then reports the per-function McCabe metric
`E - N + 2` (one connected component). A function without blocks reports zero.
It reads Binary Ninja analysis results; it does not execute the binary.

## Build, install, and remove

From the framework repository root, build the wheel and install it into the
Python 3.10 environment that already has the framework and Binary Ninja API:

```sh
uv build --wheel examples/complexity_extension --out-dir dist/complexity_extension
uv pip install --python path/to/analysis-python dist/complexity_extension/raf_complexity_extension-0.1.0-py3-none-any.whl
```

In a **fresh** process using that interpreter, `list_analyses()` includes
`cyclomatic-complexity` alongside `block-count`. For an already analyzed
Binary Ninja view `bv` and its selected `function`:

```python
from ragnar_analysis_framework.analyses.extensions import list_analyses, run_analysis

print(list_analyses())
print(run_analysis("cyclomatic-complexity", bv, function).to_dict())
```

Remove the example with:

```sh
uv pip uninstall --python path/to/analysis-python raf-complexity-extension
```

Start a fresh process after installing or uninstalling (restart Binary Ninja
if using its UI and make sure the wheel is installed in its Python
environment). The registry discovers entry points once per process; there is
no hot loading or unloading. After removal, `block-count` is still available.

## Write your own extension

The key under `[project.entry-points."raf.analysis"]` is the public
analysis name. Point it to a callable with the signature
`run(bv, function, *, is_cancelled) -> ExtensionResult`. Return an
`ExtensionResult` with that name, a text summary, and a tuple of optional
`ExtensionRow` values. Each row contains text and can include the caller
function's start and a machine address for navigation. Poll `is_cancelled()`
during long-running work and return a result with `cancelled=True` if asked
to stop. Cancellation is cooperative, not an execution limit.

Install only code you trust. Discovery imports the entry point module and
running it executes arbitrary Python with the host's privileges. A broken
entry point is logged and skipped during discovery when it fails to import,
is not callable, or conflicts with an already-registered name. This is not a
sandbox.
