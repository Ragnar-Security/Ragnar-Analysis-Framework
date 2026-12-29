# Symbolic execution

There are two ways to use it:

- **Replay** takes one concrete argument assignment and reports whether it reaches a target. It is strict, needs no solver, and runs on Linux x86-64 only. Use [`symbex`](cli.md#symbex), the [sidebar](plugin.md#symbolic-analysis-sidebar) or `ragnar_analysis_framework.symbex.runner.run_symbex`.
- **Exploration** searches paths with symbolic input. It is experimental and needs the `symbex` extra (`uv sync --extra symbex`). It is described below.

## Replay results

The status is `FOUND`, `EXHAUSTED`, `INCOMPLETE`, `CANCELLED` or `ERROR`. A finding is confirmed only in the modeled LLIL under the given inputs. It is not observed native behavior. A miss says nothing about other inputs.

Strict replay rejects statements and operands it has not audited instead of approximating them.

## Solve for an input

```python
from ragnar_analysis_framework import ILLevel, Project

proj = Project.from_path("./crackme")
state = proj.factory.entry_state(
    il=ILLevel.MLIL,
    args=["./crackme", proj.factory.symbolic_arg("password", 16)],
    stdin=proj.factory.symbolic_stdin(64),
)

simgr = proj.factory.simulation_manager(state)
simgr.explore(find=0x401337, avoid=[proj.symbol("fail")])

if simgr.found:
    found = simgr.found[0]
    password = found.state.globals["password"]
    print(found.state.solver.eval(password, cast_to=bytes)[0])
else:
    print(simgr)
```

[`examples/project_demo.py`](../examples/project_demo.py) and [`examples/explore_demo.py`](../examples/explore_demo.py) run against the bundled fixtures.

## Build a state

`proj.factory` provides:

- `entry_state(il=, args=, env=, stdin=)`: models process entry, lays out `argv` and `envp`, and seeds stdin. `args` entries are strings, bytes, `symbolic_arg(...)` markers or integers (already placed pointers).
- `call_state(addr, *args, il=)`: arguments go in the calling-convention registers and a stack pointer is set.
- `blank_state(il=)`: an empty symbolic state with paged symbolic memory.

`symbolic_arg` is for pointer buffers. To make an integer parameter symbolic at MLIL, write it by variable name:

```python
import z3

from ragnar_analysis_framework import ILLevel, Project
from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue

proj = Project.from_path("tests/fixtures/branchy")
fn = proj.function("_classify")
state = proj.factory.blank_state(il=ILLevel.MLIL)
param = list(fn.parameter_vars)[0]
state.set_scoped_reg(param.name, SymbolicValue(expr=z3.BitVec("n", 32), size=4))
simgr = proj.factory.simulation_manager(state, function=fn)
```

## Explore

`simulation_manager(state, function=None, *, il=None, fork_budget=256, max_loop_iters=32, max_depth=64, start_index=None)` returns a `SimulationManager`. `function` defaults to the entry function.

- `explore(find=, avoid=, num_find=1, n=None)` steps until enough states reach `find`, and moves states that reach `avoid` aside. A goal is an address, a list of addresses or a callable taking a `SimState`. A state matches an address when its current instruction has that address.
- `step()` advances once. `run()` steps until no state is active.
- Stashes are `active`, `deadended`, `found`, `avoided`, `unsat`, `errored` and `unconstrained`. `unconstrained` has paths that went to an address without known code; they are incomplete. `print(simgr)` also reports dropped paths, skipped opcodes, unmodeled intrinsics, `skipped_calls` and `suspect_lifts`.
- A jump through a table forks once for each feasible target when the IL lists the targets, and each extra path uses one unit of `fork_budget`. If other targets are possible, one more path ends in `unconstrained`.
- `use_technique(...)` adds `DFS`, `BFS`, `LoopSeer`, `LengthLimiter` or `MergePoint` from `symbex.sim_techniques`.

The fork, depth and loop limits stop most searches that have no solution. The loop limit counts visits to one instruction within one function call, so a program that keeps making calls can still run for a long time. Pass `n=` to `explore()` or `run()` to set a total step limit. There is none by default.

## Read the answer

Each state has a solver:

```python
s = simgr.found[0].state
x = s.solver.BVS("x", 32)
s.solver.add(x == 0x1337)
print(s.solver.satisfiable())
print(s.solver.eval(x, n=1, cast_to=int))
```

`eval` returns a list. `BVS(name, bits)` and `BVV(value, bits)` make symbols and constants.

## Hook a function

Replace a library call or local helper with a model:

```python
from ragnar_analysis_framework import Project, SimProcedure


class FakeStrcmp(SimProcedure):
    name = "strcmp"
    arity = 2

    def run(self, a, b):
        return self.ret(self.state.solver.BVS("strcmp_ret", 32))


proj = Project.from_path("tests/fixtures/branchy")
proj.hook_symbol("strcmp", FakeStrcmp())
```

Hooks apply at every IL level. The project's default registry also models common libc calls such as `puts`, `printf`, `malloc`, `memcpy`, `strlen`, `strcmp` and `scanf`. Raw `syscall` instructions are dispatched at LLIL and MLIL for the supported Linux syscall tables.

## IL level and called functions

`il=` selects `LLIL`, `MLIL` (the factory default) or `HLIL`.

| IL level | Call to a local function with no model |
|---|---|
| LLIL | Enters the function. Its paths are included. |
| MLIL | Treats it as opaque and continues after the call. |
| HLIL | Treats it as opaque and continues after the call. |

Tail calls follow the same rules, and a call that is treated as opaque is listed in `skipped_calls`. [Architecture](architecture.md#calls-and-returns) describes return addresses.

MLIL names arguments by variable, so seeding does not depend on the architecture. LLIL needs the physical argument register. If you need a helper's behavior at MLIL or HLIL, use LLIL or hook the helper. LLIL is also the more accurate level on most targets; see [Architectures](architectures.md).

## Bare-metal firmware: `state.mmio`

Firmware reads its input from hardware registers. Map a device, give it symbolic input and search on what the firmware prints:

```python
from ragnar_analysis_framework import ILLevel, Project
from ragnar_analysis_framework.core.sim.mmio import PL011

proj = Project.from_path("firmware.elf")
entry = proj.entry_function

state = proj.factory.blank_state(il=ILLevel.LLIL)
rx = proj.factory.symbolic_bytes("rx", 32)
state.mmio.map(PL011(0x3F201000, rx=rx))  # UART base address for your board


def printed(text):
    return lambda s: text in s.state.mmio.devices[0].output


simgr = proj.factory.simulation_manager(state, entry, max_loop_iters=200, max_depth=256)
simgr.explore(find=printed(b"OK"), avoid=printed(b"ERROR"))

if simgr.found:
    found = simgr.found[0].state
    used = len(rx) - len(found.mmio.devices[0].rx)
    print(found.solver.eval_bytes(rx[:used]))
else:
    print(simgr)
```

- Raise `max_loop_iters` above the longest loop the firmware runs, including delay loops. A path that exceeds it is dropped and counted in the summary.
- Use LLIL. MLIL and HLIL do not enter called functions.
- An empty `found` list does not prove that the goal is unreachable. Check the summary for dropped paths, skipped opcodes and errored states first.
- A symbolic address that could reach a device ends its path as `errored`.
- `PL011` models only the data path: no error bits, FIFO limits, interrupts or timing.
- For another device, write a class with `base`, `size`, `read`, `write`, `copy` and `snapshot`.
- Pass `devices=[PL011(...)]` to `emulate_function` for a concrete run.

## Memory

Symbolic states use `PagedSymbolicMemory`, which keeps symbolic bytes across stores and loads. Symbolic addresses are resolved by a concretization strategy. A concretized address does not cover the other addresses it could have had.

## Lower-level drivers

- `symbex.driver.symbex_function`: worklist path enumeration.
- `symbex.concolic.concolic_function`: concolic execution.
- `symbex.driver.build_strict_simulation_manager`: exploration with the strict LLIL adapter and a shared solver budget. [`examples/calendar_witness.py`](../examples/calendar_witness.py) uses it to generate an input and then replays it.

See [Headless use](headless.md#symbolic-execution). There is no command for input synthesis or concolic execution.
