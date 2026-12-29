# Contributing

Bug reports and pull requests are welcome. For a security problem, follow
[SECURITY.md](SECURITY.md) instead of opening an issue.

## Setup

You need Python 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Ragnar-Security/Ragnar-Analysis-Framework.git
cd Ragnar-Analysis-Framework
uv sync --group dev --extra symbex
```

Add `--extra ml` to work on the machine learning code. To run anything that
loads a binary, install the Binary Ninja API as described in the
[README](README.md#install).

## Tests

```bash
uv run pytest tests/unit
```

Unit tests need no Binary Ninja license. They use small fake objects in place of
Binary Ninja, and CI runs them. Tests that need z3 skip when the `symbex` extra
is missing.

```bash
uv run pytest tests/integration
```

Integration tests load the binaries in `tests/fixtures` with a real Binary
Ninja, so they need a headless-capable license. They skip when `binaryninja`
cannot be imported. CI does not run them, so run them yourself when you change
IL handling, loading or the plugin, and say in the pull request which Binary
Ninja version you used. See [tests/fixtures/README.md](tests/fixtures/README.md)
for how the fixtures are built.

## Lint

```bash
uv run ruff check .
```

The line length is 100.

## Layering rules

* `core`, `analyses` and `symbex` never import the UI: no `binaryninjaui`, no
  Qt, and nothing from `plugin/`.
* Only `plugin/` contains UI code and command registration.
* Modules must import without Binary Ninja. Import `binaryninja` inside the
  function that needs it, or under `TYPE_CHECKING`.
* Optional dependencies (z3, torch, scikit-learn, pyarrow) are imported only
  where they are used.

[docs/architecture.md](docs/architecture.md) describes the design, and
[docs/extending.md](docs/extending.md) shows how to add to it.

## Pull requests

* Keep each pull request to one change.
* Add a test for new behavior and for bug fixes.
* Update the documentation and `CHANGELOG.md` when users will notice.
* Two checks must pass, **Unit Tests** and **Lint**, and one maintainer must
  approve.
* Use **Merge when ready** to put your pull request in the merge queue. The queue
  tests it on top of `main` and the pull requests ahead of it, then squashes it.
  If it has a merge conflict it leaves the queue, and you update it by hand.

By contributing, you agree that your contribution is licensed under the
[Apache License, Version 2.0](LICENSE), like the rest of the project.
