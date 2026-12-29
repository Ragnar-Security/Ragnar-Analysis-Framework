"""Project + Factory façade — angr-like ergonomic surface over a BinaryView.

This module provides a single ``Project`` object that wraps a
BN ``BinaryView`` and exposes an angr-shaped API for symbolic execution without
requiring callers to manually wire together ``State``, ``SymbolicDomain``,
``PagedSymbolicMemory``, ``build_adapter_and_il``, ``_SymbexAdapter``,
``SimOS``, and ``SimulationManager``.

Typical usage::

    from ragnar_analysis_framework import Project, ILLevel

    proj = Project.from_path("./crackme")
    state = proj.factory.entry_state(
        il=ILLevel.MLIL,
        args=["./crackme", proj.factory.symbolic_arg("password", 16)],
        stdin=proj.factory.symbolic_stdin(64),
    )
    simgr = proj.factory.simulation_manager(state)
    simgr.explore(find=0x401337, avoid=[proj.symbol("fail")])
    if simgr.found:
        s = simgr.found[0]
        # state.globals["password"] is a z3.Concat of the symbolic arg bytes.
        # solver.eval returns a list; [0] is the first (and usually only) solution.
        win_bytes = s.state.solver.eval(state.globals["password"], cast_to=bytes)[0]
        print("win input:", win_bytes)

``state.globals["password"]`` is a single z3 BitVec expression (``z3.Concat``
of the per-byte BVS symbols, big-endian / byte 0 = MSB) suitable for direct
``solver.eval()``.  The per-byte list is retained under
``state.globals["_sym_args"]["password"]`` for callers that need individual
byte access.

Function hooks
--------------
A callee can either be summarised by a registered SimProcedure or descended
into directly at LLIL.  ``scanf`` is handled by the built-in registry
summary.  See ``examples/project_demo.py`` for a full public-API façade demo.

Stack-pointer note (call_state)
---------------------------------
``Factory.call_state`` sets a concrete sentinel stack pointer (``STACK_TOP -
ptr_size``) via ``SimOS.setup_call`` so stack-using functions explored via
``call_state`` do not silently read ``undef`` from stack slots.

Mid-function entry (simulation_manager)
-----------------------------------------
``Factory.simulation_manager`` respects a pre-set non-zero ``state.curr_index``
as the exploration start point.  Pass ``start_index=N`` (keyword) to override
the cursor explicitly without mutating the state beforehand.

BN-less importability
---------------------
``Project.__init__`` accepts any object as ``bv`` — a real ``BinaryView`` at
runtime, a ``SimpleNamespace`` fake for unit tests.  No ``binaryninja`` import
at module level.  ``Project.from_path`` does the BN import lazily (it calls
``headless.load_binary``).

``z3`` is lazy: ``Factory.entry_state`` / ``blank_state`` / ``call_state``
import it inside ``_make_symbolic_state``.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Union

from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _log_debug,
    _log_warn,
)
from ragnar_analysis_framework.core.il_adapter.base import ILLevel

if TYPE_CHECKING:  # pragma: no cover
    from ragnar_analysis_framework.symbex.sim_manager import SimulationManager
    from ragnar_analysis_framework.symbex.simos import SimOS
    from ragnar_analysis_framework.core.state import State
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue


# ---------------------------------------------------------------------------
# Lazy z3 helper (pattern from simos.py)
# ---------------------------------------------------------------------------
def _try_z3() -> Optional[Any]:
    """Return the ``z3`` module or ``None`` if not installed."""
    try:
        import z3
        return z3
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# _SymbolicArgMarker — sentinel placed in args= lists by Factory.symbolic_arg
# ---------------------------------------------------------------------------
class _SymbolicArgMarker:
    """Sentinel wrapper carrying the pre-placed pointer from symbolic_arg.

    When ``Factory.entry_state(args=[..., marker, ...])`` iterates the args
    list, it detects this object and passes the contained concrete pointer to
    ``SimOS.state_setup_entry`` (which treats ints as pre-placed buffers).
    """

    def __init__(self, ptr: int, name: str, n_bytes: int) -> None:
        self.ptr = ptr
        self.name = name
        self.n_bytes = n_bytes

    def __int__(self) -> int:  # SimOS treats ints as pre-placed pointers
        return self.ptr


# ---------------------------------------------------------------------------
# _SymbolicStdinSentinel — result of factory.symbolic_stdin(n)
# ---------------------------------------------------------------------------
class _SymbolicStdinSentinel:
    """Sentinel returned by ``Factory.symbolic_stdin(nbytes)``.

    ``Factory.entry_state(stdin=sentinel)`` detects this type and routes to
    ``SimOS.state_setup_entry(symbolic_stdin_len=sentinel.n_bytes)``.
    """

    def __init__(self, n_bytes: int, name: str = "stdin") -> None:
        self.n_bytes = n_bytes
        self.name = name


# ---------------------------------------------------------------------------
# Factory — state and simgr builders
# ---------------------------------------------------------------------------
class Factory:
    """Angr-style object factory for a ``Project``.

    Obtained via ``proj.factory``; not constructed directly.

    Parameters
    ----------
    project : Project
        Owning project (provides ``bv``, ``simos``, ``_registry``).
    """

    def __init__(self, project: "Project") -> None:
        self._project = project

    # ------------------------------------------------------------------
    # Symbolic helpers — call BEFORE entry_state to get argument values
    # ------------------------------------------------------------------

    def symbolic_arg(self, name: str, n_bytes: int) -> "_SymbolicArgMarker":
        """Allocate a symbolic buffer and return a sentinel that can be passed
        in the ``args=`` list to ``entry_state``.

        The buffer is written into the fake-heap region lazily (on first
        ``entry_state`` / ``call_state`` call that consumes this marker).
        Each marker is consumed only once — create a new one for each call
        to ``entry_state``.

        Returns
        -------
        _SymbolicArgMarker
            A sentinel whose ``int()`` value is the concrete heap pointer;
            pass it directly in the ``args=[..., marker, ...]`` list.
        """
        # We do NOT allocate in the heap here because we don't have a state yet.
        # The pointer is allocated inside entry_state when building the state.
        # The marker carries the name+size; _expand_args converts it to a ptr.
        return _SymbolicArgMarker(ptr=0, name=name, n_bytes=n_bytes)

    def symbolic_stdin(self, nbytes: int, name: str = "stdin") -> "_SymbolicStdinSentinel":
        """Return a sentinel instructing ``entry_state`` to seed ``nbytes``
        symbolic bytes into ``state.posix`` fd 0 as stdin.

        Pass the sentinel as the ``stdin=`` keyword argument to
        ``entry_state``::

            state = proj.factory.entry_state(
                stdin=proj.factory.symbolic_stdin(64),
            )
        """
        return _SymbolicStdinSentinel(n_bytes=nbytes, name=name)

    # ------------------------------------------------------------------
    # State builders
    # ------------------------------------------------------------------

    def symbolic_bytes(self, name: str, n_bytes: int) -> List["SymbolicValue"]:
        """Return ``n_bytes`` symbolic one-byte values named ``<name>_<index>``.

        Use them as device input, then read the solution from a found state::

            rx = proj.factory.symbolic_bytes("rx", 16)
            state.mmio.map(PL011(0x3F201000, rx=rx))
            ...
            found.state.solver.eval_bytes(rx)
        """
        from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicValue, _z3

        z3 = _z3()
        return [SymbolicValue(z3.BitVec(f"{name}_{i}", 8), 1) for i in range(n_bytes)]

    def blank_state(
        self,
        il: ILLevel = ILLevel.MLIL,
        addr: Optional[int] = None,
    ) -> "State[SymbolicValue]":
        """Return a blank ``State[SymbolicValue]`` with no argv/stdin setup.

        Equivalent to the raw ``State(bv=proj.bv, domain=SymbolicDomain())``
        construction but with ``PagedSymbolicMemory`` already wired in.

        Parameters
        ----------
        il : ILLevel
            Stored on the state's ``globals["_il_level"]`` so downstream
            code (``simulation_manager``) can pick the right adapter.
        addr : int or None
            Ignored for now (no PC register set) — the starting function is
            passed to ``simulation_manager``.  Accepted for API parity with
            angr's ``blank_state(addr=)``.
        """
        state = _make_symbolic_state(self._project.bv)
        try:
            state.globals["_il_level"] = il
        except AttributeError:
            pass
        return state

    def entry_state(
        self,
        il: ILLevel = ILLevel.MLIL,
        args: Optional[List[Any]] = None,
        env: Optional[List[str]] = None,
        stdin: Optional[Union[bytes, "_SymbolicStdinSentinel"]] = None,
    ) -> "State[SymbolicValue]":
        """Build a ready-to-explore state modelling a process entry.

        Calls ``SimOS.state_setup_entry`` to lay out argv/envp on the simulated
        stack and seed stdin.  Symbolic arguments created with
        ``factory.symbolic_arg(name, nbytes)`` are expanded into the fake-heap
        region and their byte BVS symbols are stored in
        ``state.globals["_sym_args"][name]`` so callers can recover them after
        exploration.

        Parameters
        ----------
        il : ILLevel
            IL level used by ``simulation_manager`` when building the adapter.
            Stored in ``state.globals["_il_level"]``.
        args : list or None
            ``argv`` entries.  Strings / bytes → null-terminated C strings laid
            out in DATA_REGION.  ``_SymbolicArgMarker`` sentinels (from
            ``factory.symbolic_arg``) → allocated in the fake-heap and replaced
            by their concrete pointers.  Plain ints → treated as already-placed
            pointers (angr convention).
        env : list[str] or None
            ``envp`` entries (``"KEY=VALUE"`` strings).
        stdin : bytes | _SymbolicStdinSentinel | None
            Concrete bytes → pre-seed posix fd 0.
            ``_SymbolicStdinSentinel`` → seed symbolic bytes (from
            ``factory.symbolic_stdin(n)``).  ``None`` → no stdin.
        """
        state = _make_symbolic_state(self._project.bv)

        # Expand _SymbolicArgMarker sentinels into concrete heap pointers and
        # write their symbolic bytes into state.mem.  Must happen BEFORE
        # state_setup_entry so the pointers are available for the argv layout.
        expanded_args: List[Any] = []
        if args is not None:
            for arg in args:
                if isinstance(arg, _SymbolicArgMarker):
                    ptr = self._project.simos.make_symbolic_arg(
                        state, arg.name, arg.n_bytes
                    )
                    expanded_args.append(ptr)
                else:
                    expanded_args.append(arg)
        else:
            expanded_args = []

        # Resolve stdin.
        concrete_stdin: Optional[bytes] = None
        symbolic_stdin_len: int = 0
        stdin_name: str = "stdin"
        if isinstance(stdin, _SymbolicStdinSentinel):
            symbolic_stdin_len = stdin.n_bytes
            stdin_name = stdin.name
        elif isinstance(stdin, (bytes, bytearray)):
            concrete_stdin = bytes(stdin)

        # Run SimOS setup.
        self._project.simos.state_setup_entry(
            state,
            args=expanded_args if expanded_args else None,
            env=env,
            stdin=concrete_stdin,
            symbolic_stdin_len=symbolic_stdin_len,
            stdin_name=stdin_name,
        )

        # Tag the state with the requested IL level for simulation_manager.
        try:
            state.globals["_il_level"] = il
        except AttributeError:
            pass

        _log_debug(
            f"Factory.entry_state: il={il.value} args={len(expanded_args)} "
            f"symbolic_stdin={symbolic_stdin_len}"
        )
        return state

    def call_state(
        self,
        addr: int,
        *args: Any,
        il: ILLevel = ILLevel.MLIL,
    ) -> "State[SymbolicValue]":
        """Build a state positioned to call the function at ``addr``.

        Places ``args`` in the calling-convention argument registers via
        ``SimOS.setup_call``.  Use with ``simulation_manager(state, function=...)``
        to explore a specific function directly::

            n = proj.factory.symbolic_arg("n", 4)
            state = proj.factory.call_state(proj.symbol("check"), n)

        Parameters
        ----------
        addr : int
            Target function address (determines the function; also sets the
            concrete stack pointer for the fake frame).
        *args
            Values to place in argument registers.  Must be domain values or
            plain Python ints (converted to ``domain.const(v, ptr_size)``).
        il : ILLevel
            IL level stored in ``state.globals["_il_level"]``.
        """
        state = _make_symbolic_state(self._project.bv)

        # Resolve _SymbolicArgMarker sentinels.
        resolved: List[Any] = []
        for arg in args:
            if isinstance(arg, _SymbolicArgMarker):
                ptr = self._project.simos.make_symbolic_arg(
                    state, arg.name, arg.n_bytes
                )
                resolved.append(state.domain.const_ptr(ptr, self._project.simos.cc.ptr_size))
            elif isinstance(arg, int):
                resolved.append(state.domain.const(arg, self._project.simos.cc.ptr_size))
            else:
                resolved.append(arg)

        self._project.simos.setup_call(state, addr, resolved)

        try:
            state.globals["_il_level"] = il
        except AttributeError:
            pass

        _log_debug(
            f"Factory.call_state: addr={addr:#x} il={il.value} nargs={len(resolved)}"
        )
        return state

    def full_init_state(
        self,
        il: ILLevel = ILLevel.MLIL,
        args: Optional[List[Any]] = None,
        env: Optional[List[str]] = None,
        stdin: Optional[Union[bytes, "_SymbolicStdinSentinel"]] = None,
    ) -> "State[SymbolicValue]":
        """Alias for ``entry_state`` (angr compatibility name).

        In angr, ``full_init_state`` runs a heavier init (dynamic linker, etc.).
        Here it is identical to ``entry_state`` — we have no dynamic-linker
        model to run.
        """
        return self.entry_state(il=il, args=args, env=env, stdin=stdin)

    # ------------------------------------------------------------------
    # SimulationManager builder
    # ------------------------------------------------------------------

    def simulation_manager(
        self,
        state: "State[SymbolicValue]",
        function: Any = None,
        *,
        il: Optional[ILLevel] = None,
        fork_budget: int = 256,
        max_loop_iters: int = 32,
        max_depth: int = 64,
        start_index: Optional[int] = None,
    ) -> "SimulationManager":
        """Return a ``SimulationManager`` seeded with ``state``.

        Builds the ``_SymbexAdapter`` (wrapping the IL adapter selected by
        ``il`` or ``state.globals["_il_level"]``) and seeds the initial
        ``SimState`` pointing to the project's entry function (or ``function``
        if supplied).

        Parameters
        ----------
        state : State[SymbolicValue]
            Seed state (from ``entry_state``, ``call_state``, or ``blank_state``).
        function : BN Function or None
            BN ``Function`` object to explore.  If ``None``, falls back to the
            project's entry-point function (``proj.entry_function``).  When
            both are ``None`` and the project has no entry function, raises
            ``ValueError``.
        il : ILLevel or None
            IL level for the adapter.  Overrides ``state.globals["_il_level"]``
            when supplied.  Falls back to ``ILLevel.MLIL`` if neither is set.
        fork_budget, max_loop_iters, max_depth : int
            Passed through to ``SimulationManager``.
        start_index : int or None
            IL instruction index to begin exploration from.  When ``None``, the
            cursor defaults to the value already on ``state.curr_index`` if it
            is non-zero (mid-function seeding), otherwise 0 (start of function).
            Pass explicitly to force a specific starting point.
        """
        from ragnar_analysis_framework.symbex.sim_manager import (
            SimState,
            SimulationManager,
        )
        from ragnar_analysis_framework.symbex.driver import _SymbexAdapter
        from ragnar_analysis_framework.core.arch import (
            prepare_entry_registers, prepare_return_address,
        )
        from ragnar_analysis_framework.core.il_adapter._dispatch import build_adapter_and_il

        # Resolve IL level.
        resolved_il = il
        if resolved_il is None:
            try:
                resolved_il = state.globals.get("_il_level", ILLevel.MLIL)
            except AttributeError:
                resolved_il = ILLevel.MLIL
        if resolved_il is None:
            resolved_il = ILLevel.MLIL

        # Resolve function.
        if function is None:
            function = self._project.entry_function
        if function is None:
            raise ValueError(
                "Factory.simulation_manager: no function supplied and the project "
                "has no identifiable entry-point function.  Pass function= explicitly."
            )

        # Build adapter + IL function.
        inner, il_function = build_adapter_and_il(
            function, resolved_il, self._project._registry
        )
        adapter = _SymbexAdapter(inner)

        # Resolve starting cursor: explicit start_index > pre-set state.curr_index > 0.
        if start_index is not None:
            begin = start_index
        else:
            # Honor a non-zero index already on the state (mid-function seeding).
            pre_set = getattr(state, "curr_index", 0) or 0
            begin = pre_set if pre_set != 0 else 0

        if begin == 0:
            prepare_entry_registers(state, function)
            prepare_return_address(state)

        # Sync state cursor to the resolved start.
        state.curr_function = il_function
        state.curr_index = begin

        initial = SimState(state=state, function=il_function, index=begin, depth=0)

        _log_debug(
            f"Factory.simulation_manager: il={resolved_il.value} "
            f"fn={getattr(function, 'name', repr(function))} "
            f"start_index={begin}"
        )
        return SimulationManager(
            [initial],
            adapter=adapter,
            fork_budget=fork_budget,
            max_loop_iters=max_loop_iters,
            max_depth=max_depth,
        )


# ---------------------------------------------------------------------------
# Project — top-level façade
# ---------------------------------------------------------------------------
class Project:
    """Angr-like project over a Binary Ninja ``BinaryView``.

    Holds the ``BinaryView`` (or a fake for unit tests) and constructs the
    ``SimOS`` + ``Factory`` on demand.  All symbolic-execution work goes
    through ``proj.factory``.

    Parameters
    ----------
    bv : BinaryView or fake
        The loaded binary view.  Not imported at module level — a
        ``SimpleNamespace`` fake is accepted for BN-less unit tests.
    registry : ProcedureRegistry or None
        Procedure-summary registry forwarded to the inner adapter.  ``None``
        uses the posix-aware registry (``build_registry()``).
    """

    def __init__(self, bv: Any, *, registry: Any = None) -> None:
        self.bv = bv

        # Arch attribute (lazy fallback to None).
        arch = getattr(bv, "arch", None)
        self.arch: Any = arch

        # Entry point (BV attribute or None).
        self.entry: Optional[int] = getattr(bv, "entry_point", None)

        # Build SimOS.
        from ragnar_analysis_framework.symbex.simos import SimOS
        self._simos: SimOS = SimOS(bv)

        # Registry — use the posix-aware registry by default.
        if registry is None:
            from ragnar_analysis_framework.symbex.simos import build_registry
            self._registry = build_registry()
        else:
            self._registry = registry

        # Factory (eagerly constructed — it's a thin wrapper).
        self._factory: Factory = Factory(self)

        _log_debug(
            f"Project: arch={getattr(arch, 'name', None)!r} "
            f"entry={self.entry!r}"
        )

    # ------------------------------------------------------------------
    # Class-method constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_path(cls, path: Any, **kwargs: Any) -> "Project":
        """Open ``path`` headlessly and return a ``Project`` for it.

        Parameters
        ----------
        path : str or Path
            Path to the binary to load.
        **kwargs
            Forwarded to ``Project.__init__`` (e.g. ``registry=``).

        Returns
        -------
        Project
            A ready-to-use project.

        Raises
        ------
        RuntimeError
            If ``binaryninja`` is not importable or if the file cannot be
            loaded (``headless.load_binary`` returns ``None``).
        """
        from ragnar_analysis_framework.headless import load_binary
        bv = load_binary(path)
        if bv is None:
            raise RuntimeError(
                f"Project.from_path: could not load {path!r}.  "
                f"Check that Binary Ninja is installed and the path exists."
            )
        return cls(bv, **kwargs)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def simos(self) -> "SimOS":
        """The ``SimOS`` instance for this project."""
        return self._simos

    @property
    def factory(self) -> Factory:
        """The ``Factory`` for building states and simulation managers."""
        return self._factory

    @property
    def entry_function(self) -> Optional[Any]:
        """The BN ``Function`` at the entry point, or ``None``.

        Looks up the function at ``self.entry`` via ``bv.get_function_at``,
        without the bit that marks Thumb code.  Returns ``None`` if no entry point is known or the BV doesn't expose
        ``get_function_at``.
        """
        from ragnar_analysis_framework.core.arch import entry_function

        if self.entry is None:
            return None
        try:
            return entry_function(self.bv)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Symbol / function resolution
    # ------------------------------------------------------------------

    def symbol(self, name: str) -> Optional[int]:
        """Return the address of ``name`` in the binary, or ``None``.

        Tries ``bv.get_symbol_by_raw_name(name)`` first (PLT / external
        symbols), then falls back to scanning ``bv.functions`` for a function
        whose ``.name`` matches.  Returns ``None`` when neither lookup yields
        a result (e.g. BV is a fake, symbol is stripped, or the name is wrong).
        """
        # BN get_symbol_by_raw_name — the fastest path.
        get_sym = getattr(self.bv, "get_symbol_by_raw_name", None)
        if get_sym is not None:
            try:
                sym = get_sym(name)
                if sym is not None:
                    return sym.address
            except Exception:
                pass

        # scan bv.symbols dict if available
        symbols_dict = getattr(self.bv, "symbols", None)
        if isinstance(symbols_dict, dict):
            sym = symbols_dict.get(name)
            if sym is not None:
                if isinstance(sym, list):
                    sym = sym[0] if sym else None
                if sym is not None:
                    addr = getattr(sym, "address", None)
                    if addr is not None:
                        return int(addr)

        # Fall back to scanning bv.functions.
        fns = getattr(self.bv, "functions", None)
        if fns is not None:
            for fn in fns:
                if getattr(fn, "name", None) == name:
                    start = getattr(fn, "start", None)
                    if start is None:
                        start = getattr(fn, "lowest_address", None)
                    if start is not None:
                        return int(start)

        _log_debug(f"Project.symbol({name!r}): not found in bv")
        return None

    def function(self, name: str) -> Optional[Any]:
        """Return the BN ``Function`` object for ``name``, or ``None``.

        Scans ``bv.functions`` for a function whose ``.name`` matches.
        """
        fns = getattr(self.bv, "functions", None)
        if fns is None:
            return None
        for fn in fns:
            if getattr(fn, "name", None) == name:
                return fn
        return None

    # ------------------------------------------------------------------
    # hook_symbol — register a SimProcedure for a named symbol
    # ------------------------------------------------------------------

    def hook_symbol(self, name: str, simproc: Any) -> None:
        """Register ``simproc`` as the handler for the external symbol ``name``.

        Equivalent to angr's ``proj.hook_symbol(name, proc)`` — installs the
        ``SimProcedure`` into the project's procedure registry so any call to
        ``name`` during symbolic execution is intercepted.

        Parameters
        ----------
        name : str
            Symbol name to hook (must match what the IL adapter looks up,
            i.e. the raw callee name exposed by BN, e.g. ``"strcmp"``,
            ``"puts"``).
        simproc : SimProcedure
            The procedure to install.  Must have a ``register_into(registry,
            name=name)`` method (all ``SimProcedure`` subclasses do).
        """
        register_fn = getattr(simproc, "register_into", None)
        if register_fn is not None:
            register_fn(self._registry, name=name)
            _log_debug(f"Project.hook_symbol: registered {name!r}")
        else:
            _log_warn(
                f"Project.hook_symbol: {simproc!r} has no register_into() method; "
                f"falling back to as_summary() if available"
            )
            as_summary = getattr(simproc, "as_summary", None)
            if as_summary is not None:
                self._registry.register(as_summary(name=name))
            else:
                raise TypeError(
                    f"Project.hook_symbol: {type(simproc).__name__} has neither "
                    f"register_into() nor as_summary() — cannot register"
                )

    # ------------------------------------------------------------------
    # __repr__
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        arch_name = getattr(self.arch, "name", None)
        return (
            f"Project(arch={arch_name!r}, entry={self.entry!r})"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_symbolic_state(bv: Any) -> "State[SymbolicValue]":
    """Build a fresh ``State[SymbolicValue]`` with ``PagedSymbolicMemory``.

    This is the standard symbolic-state factory used by ``Factory``'s
    ``entry_state``, ``blank_state``, and ``call_state`` methods.  Matches
    what ``symbex_function`` does internally when it upgrades a seed state.
    """
    from ragnar_analysis_framework.symbex.domain.symbolic import SymbolicDomain
    from ragnar_analysis_framework.symbex.memory.paged import PagedSymbolicMemory
    from ragnar_analysis_framework.core.state import State

    state: State = State(bv=bv, domain=SymbolicDomain())
    state.mem = PagedSymbolicMemory()
    return state


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
__all__ = [
    "Project",
    "Factory",
]
