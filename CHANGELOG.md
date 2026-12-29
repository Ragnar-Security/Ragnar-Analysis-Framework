# Changelog

## 0.1.0 (unreleased)

First public release. The project is alpha: the API can change.

### Analyses

* Concrete emulation of functions at LLIL and MLIL, with arguments and return
  values, libc summaries, execution traces, step budgets and cancellation.
* Calls, tail calls and return addresses at LLIL. A changed return address is
  followed or reported, and calls and jumps that did not run are listed.
* Known wrong Binary Ninja lifts are corrected where the exact wrong form is
  recognized, and reported otherwise.
* Taint analysis from register and stack sources to sink calls, through memory
  and libc copy functions, with presets for command injection, format strings and
  buffer overflows. Argument places come from the calling convention.
* x86-64, AArch64, Arm, Thumb-2, i386, MIPS32 and MIPS64 in both byte orders and
  PowerPC 32-bit and 64-bit are compared with QEMU. See
  [docs/architectures.md](docs/architectures.md).
* Symbolic execution at LLIL, MLIL and HLIL with z3: a simulation manager with
  `find` and `avoid`, exploration techniques, state merging, symbolic memory,
  a `Project` and factory API, custom `SimProcedure` hooks, and a simple OS
  model for argv, stdin and file descriptors. Experimental.
* Concolic execution. Experimental.
* Replay of one explicit input on an x86-64 Linux function with strict LLIL,
  with a versioned case file shared by the command line and the plugin.
* Memory-mapped device models for bare-metal images, including a PL011 UART.
* Feature extraction, hashed embeddings, similarity search and function or
  binary classification with scikit-learn or torch.

### Interfaces

* Python library that runs inside Binary Ninja or headlessly.
* Command line: `features`, `index`, `classify`, `emulate`, `taint`, `symbex`
  and `analysis`.
* Binary Ninja plugin commands, a Symbolic Analysis sidebar and analysis report
  import.
* Extension entry point (`raf.analysis`) for third-party analyses.

### Known limits

See the features and limits table in the [README](README.md) and
[docs/architectures.md](docs/architectures.md).
