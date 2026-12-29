#!/usr/bin/env python
"""Set up a process image with ``SimOS``: argv, stdin and per-descriptor I/O.

    uv run --extra symbex python examples/simos_demo.py

Every step runs on a hand-built state, so Binary Ninja is not needed. The
script shows:

* ``CallingConvention`` for an architecture,
* ``SimOS.state_setup_entry`` laying out argc, argv, envp and stdin,
* ``read`` and ``write`` routed through ``state.posix`` by file descriptor,
* symbolic stdin and symbolic argv bytes solved with z3.

Raw ``syscall`` instructions are not dispatched. Calls to the libc ``read``
and ``write`` functions are.
"""

from __future__ import annotations

from types import SimpleNamespace


def walkthrough() -> None:
    """Exercise each part of the SimOS API and assert the results."""
    print("=" * 60)
    print("SimOS API walkthrough")
    print("=" * 60)

    try:
        import z3
    except ImportError:
        print("z3-solver not installed — symbolic paths skipped.")
        z3 = None

    from ragnar_analysis_framework.core.domain.concrete import ConcreteDomain
    from ragnar_analysis_framework.symbex.simos import (
        CallingConvention,
        SimOS,
        SimReadPosix,
        SimWritePosix,
        build_registry,
        seed_symbolic_stdin,
        STACK_TOP,
        DATA_REGION_BASE,
    )
    from ragnar_analysis_framework.core.state import State

    # ---- 1. CallingConvention from a fake bv --------------------------------
    fake_bv = SimpleNamespace(arch=SimpleNamespace(name="x86_64", regs={}))
    cc = CallingConvention.from_bv(fake_bv)
    print("\n[1] CallingConvention (x86_64):")
    print(f"    arg_regs  : {cc.arg_regs}")
    print(f"    ret_reg   : {cc.ret_reg}")
    print(f"    ptr_size  : {cc.ptr_size}")
    print(f"    stack_reg : {cc.stack_reg}")
    print(f"    syscall_nr: {cc.syscall_nr_reg}")

    # ---- 2. state_setup_entry with concrete args ----------------------------
    state = State(bv=fake_bv, domain=ConcreteDomain())
    simos = SimOS(fake_bv)
    simos.state_setup_entry(
        state,
        args=["./prog", "hello", "world"],
        env=["PATH=/bin", "HOME=/root"],
        stdin=b"secret_input\n",
    )
    print("\n[2] state_setup_entry (concrete):")
    print(f"    argc (rdi)  = {state.regs.get('rdi')}")
    print(f"    argv (rsi)  = {state.regs.get('rsi'):#x}")
    print(f"    envp (rdx)  = {state.regs.get('rdx'):#x}")
    print(f"    sp   (rsp)  = {state.regs.get('rsp'):#x}  (below STACK_TOP={STACK_TOP:#x})")
    argv_ptr = state.regs.get("rsi")
    assert argv_ptr >= DATA_REGION_BASE
    assert state.regs.get("rdi") == 3  # argc

    # ---- 3. Concrete stdin seeded in posix ----------------------------------
    stdin_data = state.posix.read(0, 20)
    print("\n[3] Concrete stdin from posix.read(0, 20):")
    print(f"    {stdin_data!r}")
    assert stdin_data == b"secret_input\n", f"Got {stdin_data!r}"

    # ---- 4. Concrete SimReadPosix routing -----------------------------------
    state2 = State(bv=fake_bv, domain=ConcreteDomain())
    state2.posix.feed(0, b"DATA")
    buf_addr = 0x1000
    proc = SimReadPosix()
    state2.set_reg("rdi", 0)   # fd=0
    state2.set_reg("rsi", buf_addr)
    state2.set_reg("rdx", 4)
    proc.as_summary().apply(state2, state2.bv, SimpleNamespace(
        name="read", symbol=SimpleNamespace(short_name="read")
    ))
    buf = bytes(state2.memory.get(buf_addr + i, 0) for i in range(4))
    print("\n[4] SimReadPosix with seeded posix buffer:")
    print(f"    posix.read(0, 4) → buf = {buf!r}")
    assert buf == b"DATA", f"Got {buf!r}"

    # ---- 5. SimWritePosix routing to posix.dumps ----------------------------
    state3 = State(bv=fake_bv, domain=ConcreteDomain())
    out_addr = 0x2000
    msg = b"hello stdout\n"
    for i, b in enumerate(msg):
        state3.memory[out_addr + i] = b
    proc_w = SimWritePosix()
    state3.set_reg("rdi", 1)   # fd=1 stdout
    state3.set_reg("rsi", out_addr)
    state3.set_reg("rdx", len(msg))
    proc_w.as_summary().apply(state3, state3.bv, SimpleNamespace(
        name="write", symbol=SimpleNamespace(short_name="write")
    ))
    captured = state3.posix.dumps(1)
    print("\n[5] SimWritePosix captures stdout:")
    print(f"    posix.dumps(1) = {captured!r}")
    assert captured == msg, f"Got {captured!r}"

    # ---- 6. build_registry() has posix-aware read/write ---------------------
    reg = build_registry()
    assert reg.lookup("read") is not None
    assert reg.lookup("write") is not None
    assert reg.lookup("puts") is not None   # builtin unchanged
    assert reg.lookup("strcmp") is not None  # expanded libc
    print(f"\n[6] build_registry() has {len(reg.by_name)} procedures including:")
    print("    read, write (posix-aware), puts, strcmp, malloc, ...")

    # ---- 7. Symbolic stdin (z3) ---------------------------------------------
    if z3 is not None:
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
        from ragnar_analysis_framework.core.state import State as SState

        sym_bv = fake_bv
        sym_state = SState(bv=sym_bv, domain=SymbolicDomain())
        sym_state.mem = PagedSymbolicMemory()

        syms = seed_symbolic_stdin(sym_state, 4, name_prefix="input")
        print("\n[7] seed_symbolic_stdin(state, 4):")
        print(f"    symbols    : {[str(s) for s in syms]}")
        print(f"    posix feed : {sym_state.posix.read(0, 4)!r}  (concrete zero placeholder)")

        # Solve: first byte == 0x41 ('A')
        solver = z3.Solver()
        solver.add(syms[0] == 0x41)
        result = solver.check()
        model = solver.model()
        val = model.eval(syms[0]).as_long()
        print(f"    constraint syms[0]==0x41: {result} → syms[0]={val:#x} ({chr(val)!r})")
        assert result == z3.sat
        assert val == 0x41

        # Solve: make a 4-byte password
        solver2 = z3.Solver()
        target = [0x46, 0x4c, 0x41, 0x47]  # "FLAG"
        for i, b in enumerate(target):
            solver2.add(syms[i] == b)
        assert solver2.check() == z3.sat
        model2 = solver2.model()
        solved = bytes(model2.eval(s).as_long() for s in syms)
        print(f"    solve for 'FLAG': {solved!r}")
        assert solved == b"FLAG", f"Got {solved!r}"
    else:
        print("\n[7] Symbolic stdin demo: SKIPPED (z3 not available)")

    # ---- 8. make_symbolic_arg -----------------------------------------------
    if z3 is not None:
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
        from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
        from ragnar_analysis_framework.core.state import State as SState

        sa_state = SState(bv=fake_bv, domain=SymbolicDomain())
        sa_state.mem = PagedSymbolicMemory()
        simos2 = SimOS(fake_bv)

        ptr = simos2.make_symbolic_arg(sa_state, "password", 8)
        sym_args = sa_state.globals.get("_sym_args", {})
        syms2 = sym_args.get("password", [])
        print("\n[8] make_symbolic_arg('password', 8):")
        print(f"    ptr     : {ptr:#x}")
        print(f"    symbols : {len(syms2)} BVS symbols")

        # Now use in state_setup_entry as a pre-placed symbolic argv[1].
        sa_state2 = SState(bv=fake_bv, domain=SymbolicDomain())
        sa_state2.mem = PagedSymbolicMemory()
        sym_ptr = simos2.make_symbolic_arg(sa_state2, "arg1", 16)
        simos2.state_setup_entry(
            sa_state2,
            args=["./crackme", sym_ptr],
        )
        argc = sa_state2.domain.try_concretize(sa_state2.regs.get("rdi"))
        print("    After state_setup_entry with symbolic argv[1]:")
        print(f"    argc (rdi) = {argc}")
        assert argc == 2

    print("\n" + "=" * 60)
    print("SimOS demo passed.")
    print("=" * 60)


if __name__ == "__main__":
    walkthrough()
