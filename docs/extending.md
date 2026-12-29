# Extending the framework

See [Architecture](architecture.md) first.

## Function analysis extension

The simplest extension is a separate package that reads one function and returns text rows. No framework changes are needed. The CLI and the plugin discover it through the `raf.analysis` entry-point group.

```toml
[project.entry-points."raf.analysis"]
my-analysis = "my_package:run"
```

```python
from ragnar_analysis_framework.analyses.extensions import ExtensionResult, ExtensionRow


def run(bv, function, *, is_cancelled):
    summary = f"Basic blocks: {len(function.basic_blocks)}"
    row = ExtensionRow(summary, function.start, function.start)
    return ExtensionResult("my-analysis", summary, (row,))
```

The result's name must match the entry-point name. Poll `is_cancelled()` in long work. Discovery happens once per process, so restart after installing. Extensions are not sandboxed. A complete package is in [`examples/complexity_extension/`](../examples/complexity_extension/README.md).

## In-tree analysis

1. Choose a domain. Use `ConcreteDomain` to observe one path, a tagged domain such as `TaintDomain` to carry extra data, or the symbolic domains.
2. Add `src/ragnar_analysis_framework/analyses/<name>.py` with a function like `analyze_function(bv, function, *, max_steps=..., il_level=..., registry=...)` that returns a report dataclass with step and budget flags.
3. Get the adapter and IL function from `build_adapter_and_il`.
4. To react to certain opcodes, wrap the adapter in an object with a `step(state, function, index)` method that delegates to the inner one. `analyses/taint.py` is an example.
5. Run it with `Engine`, or call `step` in your own worklist.

```python
from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
from ragnar_analysis_framework.core.engine import Engine
from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il
from ragnar_analysis_framework.core.il_adapter.base import ILLevel
from ragnar_analysis_framework.core.state import State


def run(bv, function):
    adapter, il_function = build_adapter_and_il(function, ILLevel.LLIL)
    state = State(bv=bv, domain=ConcreteDomain())
    state.curr_function = il_function
    state.curr_index = 0
    return Engine(state=state, adapter=adapter).run_function(il_function)
```

Add unit tests with fake IL and an integration test against a fixture. Optionally add a [plugin command](#plugin-command) or a CLI subcommand in `headless/cli.py`.

## Value domain

Add `core/domain/<name>.py` with a frozen value dataclass and a class implementing every method of `Domain[V]` (see `core/domain/base.py`).

- If values have a concrete part, delegate arithmetic to `ConcreteDomain`, as `TaintDomain` does.
- Comparisons take the operand size. It matters for signed comparisons.
- `value_to_bytes` and `bytes_to_value` are how values cross byte memory. Extra information is lost there unless you also provide a memory backend (see `core/memory/tainted.py`).
- `is_true` returns `None` when the value cannot be decided.
- Import heavy dependencies inside methods, with an error that names the extra.

Test every operation family, sign boundaries at several widths and the memory round trip.

## IL opcodes

The LLIL, MLIL and HLIL adapters live in `core/il_adapter/`. To support a new opcode, add `visit_<level>_<opcode in lowercase>` to the adapter. Value visitors return a domain value. Statement visitors change the state and may return a `StepResult`. Add tests with fake instructions.

## Procedure summary

A summary is `apply(state, bv, callee)` returning the value for the return register, or `None` to leave it alone.

```python
from ragnar_analysis_framework.core.procedures import ProcedureSummary, default_registry

registry = default_registry()
registry.register(ProcedureSummary("getpid", 0, lambda state, bv, callee: 1234))
```

Pass `registry=registry` to `emulate_function`, `analyze_function`, `symbex_function` or `concolic_function`. An empty `ProcedureRegistry()` disables interception. To make a summary available everywhere, add it to `_BUILTINS` in `core/procedures.py`. Register the bare name; a leading underscore on the callee is handled.

A summary's return value is a plain constant in tagged domains, so taint and symbolic shadows do not pass through it. For symbolic models, subclass `SimProcedure` and register it with `register_into(registry)` or `Project.hook_symbol`. It reads arguments positionally through the resolved calling convention. See [Symbolic execution](symbolic-execution.md#hook-a-function).

## MMIO device

Write a class with `base`, `size`, `read(state, offset, size)`, `write(state, offset, value, size)`, `copy()` and `snapshot()`, then `state.mmio.map(device)`. `copy` must give each fork its own state. `snapshot` must be equal for devices in the same condition; merging uses it. See `PL011` in `core/sim/mmio.py`.

## Plugin command

All UI code belongs in `plugin/`.

1. Add a handler to `plugin/commands.py`: `handler(bv)` for a global command or `handler(bv, function)` for a function command.
2. Import `binaryninja` inside the handler so the module stays importable in tests.
3. Put input parsing in plain functions and raise `ValueError` on bad input. Report errors with `log_error`.
4. Run long work in a background task. `plugin/analysis_reports.py` shows the report pattern.
5. Register it in `register_commands` in `plugin/__init__.py`, with `PluginCommand.register` or `register_for_function`, under `Ragnar Analysis Framework\`.

## Embedding model

An `EmbeddingModel` has `name`, `dim`, `embed_one(features)` returning a tuple of floats, and `embed_many(features)` returning `FunctionEmbedding` records.

`TorchEmbedding(model=my_module, dim=256)` wraps a torch module. To save or load an index, a model other than `FeatureHashEmbedding` must also provide `artifact_manifest()`:

```python
from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
from ragnar_analysis_framework.analyses.ml.embeddings import FunctionEmbedding


class LengthEmbedding:
    name = "cfg-size"
    dim = 2

    def embed_one(self, features):
        return (float(features.cfg_nodes), float(features.cfg_edges))

    def embed_many(self, features):
        return [FunctionEmbedding.from_features(f, self.embed_one(f)) for f in features]

    def artifact_manifest(self):
        return FeatureManifest(
            feature_schema="function-features-v1",
            representation="vector",
            preprocessing="cfg-counts-v1",
            model=self.name,
            model_version="1",
            seed=None,
            dim=self.dim,
        )
```

Use `Pipeline(model=LengthEmbedding())`. The same input must give the same vector in every process. Change `model_version` when the weights change, for example to their digest. Register the factory with `@register("model", "<name>")` or an entry point to use it from `index --model`; the CLI calls it with `dim=`.
