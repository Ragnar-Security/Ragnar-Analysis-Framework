# Troubleshooting

## `No module named 'binaryninja'`

The API is not installed in the environment you are using. Run `install_api.py` with that environment ([Setup](setup.md#2-add-the-binary-ninja-api)), then check with `uv run python -c "import binaryninja"`.

## Python version errors

The project requires Python 3.10. Recreate the environment and run `install_api.py` again:

```bash
rm -rf .venv
uv sync --python 3.10 --group dev
```

## The plugin does not appear

1. The link in the plugin directory must point at the repository root, not `src/` or `plugin/`.
2. Restart Binary Ninja after linking.
3. Read the startup log for a registration error.
4. Check that your Binary Ninja build meets the minimum in `plugin.json`.

## The sidebar is missing

It is registered only in the desktop UI, and needs the Qt binding that ships with Binary Ninja. The log says why it was unavailable.

## `No module named 'z3'`

Install the extra: `uv sync --extra symbex`. Inside the UI, `z3-solver` must be in Binary Ninja's Python.

## Parquet output fails

`--format parquet` needs `uv sync --extra ml`. If the write itself fails, the command tries to save the rows to `<output>.jsonl`, exits with code 1 and prints the reason. If that second write fails too, the rows are lost.

## Symbolic execution finds no forks

Every branch condition was concrete. Seed at least one value that reaches the condition with a symbolic value, for example through `seed_state=`.

## Concolic execution finds no new paths

The branches do not depend on the seeded registers. Seed registers that reach the conditions. A `None` path condition means no symbolic branch was seen.

## Exploration finds nothing

Print the simulation manager. Dropped paths, skipped opcodes, unmodeled intrinsics, skipped calls, suspect lifts, errored or unconstrained states all mean the search can be incomplete or wrong. Raise `max_loop_iters`, `max_depth` or `fork_budget`. At MLIL or HLIL, called functions are not entered.

## Similar-function search returns nothing useful

Check the index header. An index from a different model, seed or preprocessing is rejected and must be rebuilt. The default model also ignores constants and CFG shape, so weak matches can be expected ([limits](similarity.md#embeddings)).

## Taint reports no hits

- At LLIL a source is a register (`rdi`); at MLIL and HLIL it can be a variable name (often `arg1`).
- On i386 the arguments are on the stack. Use `stack:0` for the first one, for example the source `stack:0:len`.
- Check `skipped_calls`, `unchecked_sinks` and `suspect_lifts`.
- Check [what is not tracked](taint.md#what-is-not-tracked).
- Check whether the run hit its step budget or was cancelled.

## The classifier will not load

A scikit-learn model needs `--trust-local-model` on the command line, or `RAF_CLASSIFIER_TRUST_LOCAL=1` in the plugin. An input or feature mismatch means the model must be retrained with the current settings.
