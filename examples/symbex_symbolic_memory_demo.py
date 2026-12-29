#!/usr/bin/env python
"""Symbolic values in memory, at concrete and symbolic addresses.

    uv run --extra symbex python examples/symbex_symbolic_memory_demo.py

**Concrete address.** A symbolic register spilled to a stack slot and
reloaded is still the same z3 expression, because ``PagedSymbolicMemory``
keeps symbolic bytes. This part needs Binary Ninja and runs ``_main`` in the
bundled ``branchy`` fixture.

**Symbolic address.** When a store or load address is symbolic, the adapter
picks a concrete cell, adds ``address == chosen`` to the path condition, and
uses that cell. This part builds a few IL instructions by hand and needs only
z3.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# BN-availability guard — skip gracefully (exit 0) when BN is unimportable.
# ---------------------------------------------------------------------------
def _check_binaryninja_available() -> bool:
    try:
        import binaryninja  # noqa: F401  # type: ignore[import-not-found]

        return True
    except Exception:
        return False


def _check_z3_available() -> bool:
    try:
        import z3  # noqa: F401  # type: ignore[import-not-found]

        return True
    except Exception:
        return False


def _demo_symbolic_address_routing() -> bool:
    """Symbolic-address STORE and LOAD routing, without Binary Ninja.

    Uses fake IL instructions and ``PagedSymbolicMemory`` directly.  Builds
    a 2-instruction "function":

        0: LLIL_STORE [sym_addr] = CONST(0xCAFE)     (symbolic address)
        1: LLIL_SET_REG x0 = LLIL_LOAD [sym_addr]    (same symbolic address)
        2: LLIL_RET

    The any strategy pins ``sym_addr`` to a concrete cell.  The subsequent
    load from the same symbolic address (now constrained by the pin) reads
    back the stored value.

    Returns True iff both assertions hold.
    """
    # Late imports — keep module importable without z3 at load time.
    import z3
    from types import SimpleNamespace

    from ragnar_analysis_framework.symbex.driver import (
        _SymbexAdapter,
    )
    from ragnar_analysis_framework.symbex.domain.symbolic import (
        SymbolicDomain,
        SymbolicValue,
    )
    from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter
    from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
    from ragnar_analysis_framework.core.procedures import ProcedureRegistry
    from ragnar_analysis_framework.core.state import State

    def _op(name):
        return SimpleNamespace(name=name)

    def _inst(op_name, **fields):
        ns = SimpleNamespace(operation=_op(op_name))
        for k, v in fields.items():
            setattr(ns, k, v)
        return ns

    STORED_VALUE = 0xCAFE

    domain = SymbolicDomain()
    sym_addr = z3.BitVec("sym_addr", 64)
    addr_sv = SymbolicValue(expr=sym_addr, size=8)

    # --- STORE test ---
    bv_fake = SimpleNamespace(arch=SimpleNamespace(name="aarch64", regs={}))
    state1: State[SymbolicValue] = State(bv=bv_fake, domain=domain)
    state1.mem = PagedSymbolicMemory()
    state1.set_reg("x1", addr_sv)

    reg_x1 = SimpleNamespace(name="x1")
    dest_inst = _inst("LLIL_REG", src=reg_x1, size=8)
    src_inst = _inst("LLIL_CONST", constant=STORED_VALUE, size=8)
    store_inst = _inst("LLIL_STORE", dest=dest_inst, src=src_inst, size=8)

    inner = LLILAdapter(registry=ProcedureRegistry())
    adapter = _SymbexAdapter(inner)

    class _Fn:
        def __init__(self, instrs):
            self._instrs = instrs

        def __getitem__(self, i):
            return self._instrs[i]

        def __len__(self):
            return len(self._instrs)

        def __iter__(self):
            return iter(self._instrs)

    fn1 = _Fn([store_inst])
    adapter.step(state1, fn1, 0)
    pin_ok = bool(adapter.pending_constraints)
    print(f"[address] symbolic STORE -> pin in path condition: {'YES' if pin_ok else 'NO'}")

    # --- LOAD test ---
    # Build state with pre-stored value at the STORE-resolved cell.
    # The pin constraint from the STORE is now in pending_constraints; we fold
    # it into the memory's constraint context so the LOAD strategy resolves
    # to the same cell.
    if adapter.pending_constraints:
        state1.mem.set_constraints(adapter.pending_constraints)

    reg_x1_load = SimpleNamespace(name="x1")
    load_src_inst = _inst("LLIL_REG", src=reg_x1_load, size=8)
    load_inst = _inst("LLIL_LOAD", src=load_src_inst, size=8)
    reg_x0 = SimpleNamespace(name="x0", full_width_reg="x0", offset=0, size=8)
    set_reg_inst = _inst("LLIL_SET_REG", dest=reg_x0, src=load_inst, size=8)

    fn2 = _Fn([set_reg_inst])
    adapter.step(state1, fn2, 0)

    x0 = state1.get_reg("x0")
    load_ok = False
    if x0 is not None:
        simplified = z3.simplify(x0.expr)
        if isinstance(simplified, z3.BitVecNumRef):
            load_ok = simplified.as_long() == STORED_VALUE

    print(f"[address] symbolic LOAD after pinned STORE -> correct value: {'YES' if load_ok else 'NO'}")
    return pin_ok and load_ok


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Demonstrate symbolic memory: a concrete-address round trip and "
            "symbolic-address STORE and LOAD routing."
        )
    )
    parser.add_argument(
        "binary",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1] / "tests/fixtures/branchy"),
        help="path to the binary (default: the bundled branchy fixture)",
    )
    parser.add_argument(
        "function",
        nargs="?",
        default="_main",
        help="function to symex (default: _main — has a spill/reload pair)",
    )
    parser.add_argument("--sp", default="0x7fff0000", help="concrete stack pointer seed")
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--fork-budget", type=int, default=64)
    args = parser.parse_args(argv)

    if not _check_z3_available():
        print("Skipped: z3 is not installed. Install it with: uv sync --extra symbex")
        return 0

    # The symbolic-address part does not need Binary Ninja.
    if not _demo_symbolic_address_routing():
        print("-> symbolic-address routing failed; see the output above.")
        return 1
    print("-> symbolic-address STORE/LOAD routing works.\n")

    if not _check_binaryninja_available():
        print("Binary Ninja is not importable; skipping the stack-slot round trip.")
        return 0

    import binaryninja as bn  # type: ignore[import-not-found]
    import z3  # type: ignore[import-not-found]

    from ragnar_analysis_framework.symbex.driver import symbex_function
    from ragnar_analysis_framework.symbex.domain.symbolic import (
        SymbolicDomain,
        SymbolicValue,
    )
    from ragnar_analysis_framework.core.il_adapter.base import ILLevel
    from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
    from ragnar_analysis_framework.core.state import State

    print(f"Binary Ninja {bn.core_version()}  (headless)")
    bv = bn.load(args.binary)
    try:
        matches = [fn for fn in bv.functions if fn.name == args.function]
        if not matches:
            print(
                f"no function named {args.function!r}; "
                f"available: {[f.name for f in bv.functions]}"
            )
            return 1
        f = matches[0]

        sp_val = int(args.sp, 0)
        domain = SymbolicDomain()
        state: State[SymbolicValue] = State(bv=bv, domain=domain)
        state.set_reg("sp", SymbolicValue(z3.BitVecVal(sp_val, 64), 8))
        secret = z3.BitVec("secret", 64)
        state.set_reg("x22", SymbolicValue(secret, 8))

        print(
            f"function : {f.name}   "
            f"(seeded sp = {sp_val:#x}, x22 = symbolic 'secret')"
        )

        report = symbex_function(
            bv,
            f,
            il_level=ILLevel.LLIL,
            seed_state=state,
            max_depth=args.max_depth,
            fork_budget=args.fork_budget,
        )

        if not report.completed_paths:
            print("no completed paths (try raising --max-depth / --fork-budget)")
            return 1

        final0 = report.completed_paths[0].final_state
        backend = type(final0.mem).__name__
        is_paged = isinstance(final0.mem, PagedSymbolicMemory)
        print(
            f"backend  : {backend}   "
            f"({'symbolic value cells' if is_paged else 'NOT symbolic!'})"
        )
        print(f"paths    : {len(report.completed_paths)} completed")
        print("-" * 60)

        # The spill at LLIL index 1 lands at (sp - 0x40) + 0x10 because index 0
        # adjusts the stack pointer.  Show the slot holds a symbolic cell.
        slot = (sp_val - 0x40) + 0x10
        slot_is_symbolic = slot not in final0.mem  # dict shim hides symbolic cells
        loaded = final0.mem.load_value(slot, 8, domain)
        print(
            f"stack slot {slot:#x} holds: "
            f"{'SYMBOLIC (not a concrete byte)' if slot_is_symbolic else 'concrete byte'}"
        )

        # Verify the reloaded x22 equals the seeded symbol on every path.
        def _equiv(a: object, b: object) -> bool:
            s = z3.Solver()
            s.add(z3.simplify(a) != z3.simplify(b))
            return s.check() == z3.unsat

        all_survived = all(
            _equiv(cp.final_state.get_reg("x22").expr, secret)
            for cp in report.completed_paths
        )
        print(
            f"reloaded x22 == seeded 'secret' on all "
            f"{len(report.completed_paths)} paths: "
            f"{'YES' if all_survived else 'NO'}"
        )
        if all_survived and is_paged and loaded is not None:
            print(
                "-> a symbolic value round-tripped through a concrete stack slot.\n"
                "   (FlatByteMemory would have no-op'd the store and lost the link.)"
            )
            return 0
        print("-> demo did not observe the expected round-trip; see output above.")
        return 1
    finally:
        bv.file.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
