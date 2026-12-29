# Architecture

## Layers

```text
src/ragnar_analysis_framework/
  core/      State, Engine, domains, memory, IL adapters, procedure summaries, ABI
  symbex/    Project, simulation manager, symbolic and concolic drivers, replay
  analyses/  emulator, taint, extensions, ml
  headless/  command line and binaryninja.load() wrapper
  registry.py
plugin/      Binary Ninja commands, sidebar and widgets (the only UI code)
```

`core/`, `analyses/` and `headless/` never import `binaryninjaui` or Qt. Binary Ninja imports are lazy or type-only, so the library imports without Binary Ninja. Keep it that way: unit tests run without a license.

## State, domain, engine, adapter

The core is abstract interpretation with a pluggable value domain.

- A `Domain[V]` defines constants, arithmetic, comparisons, byte conversion, `is_true` and `join` for values of type `V`. Concrete values are integers. Tainted values carry labels. Symbolic values are z3 bit-vectors. Concolic values carry both a concrete value and an optional symbolic shadow. Concrete domains decide `is_true`; the symbolic domain returns `None`, which means "fork".
- `State[V]` holds registers, byte-addressed memory, the call stack, the current position and per-state plugins (solver, globals, POSIX files, MMIO devices).
- An IL adapter turns one instruction into effects on the state and a `StepResult` (next index, call target, tail call or return). LLIL, MLIL and HLIL adapters dispatch on the opcode name to `visit_*` methods. Unknown opcodes are skipped and counted, and results that skipped any are unreliable. Known wrong lifts are corrected or listed in `suspect_lifts` (see [Architectures](architectures.md#wrong-binary-ninja-lifts)).
- `Engine` runs the adapter until return, exit, cancellation or the step limit.

Analyses that need more than a single path wrap an adapter. Taint intercepts calls. The symbolic driver turns undecided branches into forks. The concolic driver records the branch predicates and follows the concrete edge.

## Calls and returns

Before entering a callee, adapters look for a procedure summary (a model of a library function). If there is one, it changes the state and no frame is pushed. Otherwise LLIL enters the callee. MLIL enters it only with `enter_calls=True` in `emulate_function`. HLIL does not.

At LLIL:

- A call saves its return address in the link register, or pushes it on x86 and x86-64. A summary, a hook or a skipped call runs with the stack as it is at the call, and nothing is pushed.
- A tail call runs the callee in place of the current function. Summaries, goals, taint sinks and call limits treat it as a call.
- A return goes to the address that the IL gives. The saved address continues in the caller. An outer caller's address drops the frames in between if the stack pointer shows that they have returned. The start of a function runs that function. An address inside an active function continues there.
- Any other address ends the path. It is listed in `skipped_calls`, the path does not count as completed, and strict replay is inconclusive.
- A symbolic return address with one possible value goes there. Otherwise the path forks between the saved address and the rest.

A call, tail call or jump whose target cannot run is listed in `skipped_calls`. A target with no single known value is listed as "unknown target". Address 0 is an ordinary target.

Code always comes from Binary Ninja's analysis of the original bytes. If the program changes its own code, the run still uses the old code and does not report it.

`core/arch.py` resolves the calling convention from the callee's convention, then the platform default, then a fallback table. Stack-passed arguments and endianness follow from it. Register overlap (for example `eax` and `rax`) is derived from Binary Ninja's register metadata.

## Symbolic execution and replay

`SimulationManager` owns forking, stashes and exploration techniques. Each fork copies registers, memory, call frames, solver constraints and devices.

Replay is a separate path. The CLI and sidebar build a `ReplayCase` (a normalized request plus input values) and call `symbex.runner.run_symbex`. It checks the image identity, ABI and buffer layout, then runs a concrete state through a strict LLIL adapter that rejects anything it has not audited.

## Machine learning

Feature extraction produces records from Binary Ninja analysis. Embedding models turn records into vectors. `Pipeline` indexes vectors and persists them with a manifest of the vector space. Classifiers store the same kind of input description and check it on load. Models, representations, datasets and indexes can be registered through `registry.py`.

## Extension points

`registry.py` maps a category and name to a factory or callable, with in-tree decorators and `raf.<category>` entry points. A duplicate name is an error. A broken entry point is logged and skipped. See [Extending](extending.md).

## Tests

`tests/unit/` runs without Binary Ninja. `tests/integration/` needs the API and uses the binaries in [`tests/fixtures/`](../tests/fixtures/README.md). The plugin's action helpers are plain functions so they can be tested without a UI.

## Roadmap

1. Cache register aliases and decoded instructions, so that concrete emulation does less repeated work per step.
2. Then add an optional native core for concrete emulation. Python remains the interface and the fallback.
