# Binary Ninja plugin

[Setup](setup.md) describes installation. The plugin adds commands under `Ragnar Analysis Framework` and, in the desktop UI, a **Symbolic Analysis** sidebar. Commands marked "function" act on the selected function and appear in its context menu.

| Command | Scope | What it does |
|---|---|---|
| `Ragnar Analysis Framework\Run Emulator\Entry` | binary | Emulate from the entry point. |
| `Ragnar Analysis Framework\Run Emulator\At Function` | binary | Prompt for a function and emulate it. |
| `Ragnar Analysis Framework\Run Taint Analysis\At Function` | binary | Prompt for a function and a source/sink spec. |
| `Ragnar Analysis Framework\Open Analysis Report` | binary | Open a saved emulator or taint report. |
| `Ragnar Analysis Framework\Run Registered Analysis` | function | Choose an installed analysis. |
| `Ragnar Analysis Framework\Find Similar Functions` | function | Search a saved embedding index. |
| `Ragnar Analysis Framework\Find Dangerous Flows\At Function` | function | Run the preset taint checks. |
| `Ragnar Analysis Framework\Classify\Function` | function | Predict a class for the function. |
| `Ragnar Analysis Framework\Classify\Binary` | binary | Predict a class for the binary. |

Results go to the log pane or a report view. Emulator and taint runs happen in cancellable background tasks.

## Symbolic Analysis sidebar

The sidebar replays one supplied argument assignment, like [`symbex`](cli.md#symbex). It supports function-level LLIL on x86-64 Linux ELF with System V arguments in slots 0 to 5 (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`). It never launches the binary.

1. Open an analyzed binary and select **Symbolic Analysis** in the right sidebar.
2. Set **Function** (name or start address), or click **Use current function**.
3. Enter one argument per line: `SLOT:int:VALUE`, `SLOT:scalar:NAME:BITS:VALUE` or `SLOT:buffer:NAME:ADDRESS:HEX`. Every input needs a concrete value.
4. Enter **Find VAs** and optional **Avoid VAs**, separated by commas or spaces. Adjust the budgets if needed.
5. Click **Run replay**. Click an address in the results to jump to it. **Cancel** shows as pending until the worker reports the outcome.

Switching views or closing the sidebar cancels the run and discards its output. **Import case…** and **Export case…** exchange JSON cases with the CLI. An imported case stays bound to its binary digest, image base and Binary Ninja build.

To try it, open `tests/fixtures/elf-x86-64/calendar_class`, use function `calendar_classify`, argument `0:scalar:day:8:3`, find `0x401029` and avoid `0x401030`. The result is `FOUND` and `CONFIRMED` with an incomplete search, because only one input was tried. With **Max steps** set to `1` the result is `INCOMPLETE`, which does not mean the target is unreachable.

## Emulation

The **At Function** prompt takes an exact function name or a `0x` start address. An ambiguous name is rejected.

To open a saved report, choose **Open Analysis Report** with the original binary open. The digest and image base must match. Select a row that has a recorded caller and machine address to navigate to it.

## Taint analysis

The command asks for the function and then for a spec of the form `SOURCES|SINKS`:

- Sources are comma-separated `register:label`.
- Sinks are `symbol[:place,place]`, where a place is a register or `stack:N`. A bare symbol uses the argument places of the callee's calling convention. For a source on the stack, write `stack:N:label`.
- If the right side contains `;`, sinks are separated by `;`. Otherwise, if it contains `:`, the whole right side is one sink. Otherwise, sinks are separated by `,`.

```text
rdi:user_input|system
rdi:user_input|system:rdi;execl:rdi
x0:argv,x1:envp|system,execl
```

A malformed spec logs one error and nothing runs. See [Taint analysis](taint.md).

## Find Dangerous Flows

Runs the command-injection, format-string and buffer-overflow presets. The function's parameters are treated as attacker-controlled. Each finding lists the source registers, why the call is dangerous and a suggested fix. A clean result is not proof of safety. See [presets](taint.md#presets).

## Find Similar Functions

The command asks for an index file (default `<binary>.embeddings.jsonl` if it exists) and a neighbor count (default 5). Build the index with [`index --save`](cli.md#index) using the default model and seed. An index with a different feature schema, model, preprocessing or seed is rejected. The width is taken from the index.

## Classify

Both commands load a classifier from `RAF_CLASSIFIER_MODEL`, or `~/.ragnar_analysis_framework/classifier.zip` if the variable is not set. Without a model they log how to train one. They need the `ml` extra in Binary Ninja's Python.

```bash
uv run python -m ragnar_analysis_framework classify train --backend logreg \
    --corpus 'corpus/*' --labels labels.json --level function \
    --model-out ~/.ragnar_analysis_framework/classifier.zip
```

A model trained with `--level function` does not serve **Classify\Binary**, and the reverse. A scikit-learn model loads only if `RAF_CLASSIFIER_TRUST_LOCAL=1` is set before Binary Ninja starts. Loading it can run code, so set this only for models you trust.
