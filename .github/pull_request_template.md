## What changes

<!-- One or two sentences: the problem and the fix. Link issues with "Closes #N". -->

## How it was verified

<!-- Tests added or run, and what you exercised by hand. -->

## Checklist

- [ ] `uv run pytest tests/unit` and `uv run ruff check .` pass locally
- [ ] If this touches IL handling, loading or the plugin: `uv run pytest tests/integration` passes with a licensed Binary Ninja (CI cannot run it). Version used:
- [ ] Docs and `CHANGELOG.md` updated if users will notice the change

Merging needs both CI checks (Unit Tests, Lint) to pass and an approval from a maintainer. Use **Merge when ready** to join the merge queue.
