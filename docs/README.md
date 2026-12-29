# Documentation

The Ragnar Analysis Framework is a Python library and Binary Ninja plugin for concrete emulation, taint, symbolic execution and machine-learning features over Binary Ninja IL. It is alpha software. APIs may change.

## Start here

- [Setup](setup.md): install the library and the plugin.
- [Command line](cli.md): the `python -m ragnar_analysis_framework` commands.
- [Binary Ninja plugin](plugin.md): menu commands and the Symbolic Analysis sidebar.
- [Headless use](headless.md): the library from scripts and notebooks.

## Topics

- [Symbolic execution](symbolic-execution.md): replay, exploration and bare-metal devices.
- [Taint analysis](taint.md): sources, sinks and what is tracked.
- [Similarity and classification](similarity.md): features, embedding indexes and classifiers.

## Reference

- [Architectures](architectures.md): tested targets, measured results and known limits.
- [API](api.md)
- [Architecture](architecture.md)
- [Extending the framework](extending.md)
- [Troubleshooting](troubleshooting.md)
- [Glossary](glossary.md)

## Limits to know first

- Strict function replay (the `symbex` command and the sidebar) supports only Linux x86-64 ELF with the System V calling convention.
- LLIL enters called functions. MLIL and HLIL skip them by default and list them in `skipped_calls`; `emulate_function` can enter them at MLIL with `enter_calls=True`.
- MLIL can give wrong results without a report on some targets. See [Architectures](architectures.md#limits-of-mlil).
- A run that is cut off, cancelled or approximate is not a negative result. An empty result list does not prove that something is unreachable or safe.
