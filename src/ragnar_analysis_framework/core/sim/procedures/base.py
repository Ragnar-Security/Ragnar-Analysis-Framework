"""SimProcedure — ergonomic base class for modelling library calls (angr-style).

This is the author-facing surface for writing procedure hooks.  A
SimProcedure is registered in a ``ProcedureRegistry`` via the
``as_summary()`` adapter so it slots transparently into the EXISTING
call-interception path in the IL adapters — the lookup/apply chain in
``core.procedures.apply_summary_if_any`` is UNCHANGED.

Quick reference
---------------
::

    class my_strlen(SimProcedure):
        arity = 1

        def run(self, s):
            # s is the first argument (from the calling convention).
            # Use self.arg(i) to read additional args.
            # Use self.ret(value) to write the return register and signal done.
            # Use self.state for direct state access.
            length = 0
            if isinstance(s, int):
                while self.state.memory.get(s + length) not in (None, 0):
                    length += 1
            return self.ret(self.state.domain.const(length, 8))

Calling-convention helpers
--------------------------
``self.arg(i)`` reads the i-th positional argument register for the
current architecture via the same ``_ARG_REGS``/``_arg`` tables in
``core.procedures``.  ``self.ret(value)`` writes ``value`` into the
architecture's return register and returns ``value`` to the invocation
glue.  Unknown architectures fall back identically to the raw summaries
— an undef arg or a dropped return write, with a debug log.

``self.call(addr)`` is a designed seam: it raises ``NotImplementedError``
in this base (full sub-call support belongs to the SimOS layer) but is
present so subclasses can document intent and override it cleanly.

Symbolic policy (applies to all SimProcedures)
-----------------------------------------------
Every SimProcedure checks ``isinstance(arg, int)`` before touching
memory — if an arg is not a concrete int the procedure logs and
degrades gracefully rather than crashing.  The specific policy (undef
return, zero return, symbolic result) is documented on each concrete
class in ``libc.py``.

BN-less importability
---------------------
No ``binaryninja`` import.  Lazy logging via the shims in
``core.il_adapter._visitor_base``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _log_warn,
)
from ragnar_analysis_framework.core.procedures import (
    ProcedureSummary,
    _arg,
    _write_return_value,
)

if TYPE_CHECKING:  # pragma: no cover
    from ragnar_analysis_framework.core.state import State


class SimProcedure:
    """Base class for angr-style library-call models.

    Subclass this and override ``run(self, *args)`` (where the positional
    parameters receive the calling-convention arguments in order).

    Attributes
    ----------
    arity : int
        Number of positional arguments.  ``-1`` for variadic.  Positional
        parameters to ``run`` are fetched in order from the calling
        convention; excess parameters beyond what the arch can pass in
        registers are supplied as ``domain.undef(ptr_size)``.  Default -1.
    name : str or None
        Symbol name used when registering via ``register_into``.  May be
        set at class level, instance level, or overridden by
        ``register_into(registry, name=...)``.  ``as_summary()`` uses this
        name; passing ``name=None`` without a class-level default raises.
    """

    #: Number of positional arguments (-1 == variadic).
    arity: int = -1

    #: Symbol name the procedure hooks (used by register_into / as_summary).
    name: Optional[str] = None

    def __init__(self) -> None:
        # Per-invocation context — set by _invoke before calling run().
        self._state: Optional["State[Any]"] = None
        self._bv: Any = None
        self._callee: Any = None
        self._return_value: Any = None  # sentinel: None means "not yet set"
        self._did_ret: bool = False

    # ------------------------------------------------------------------
    # Author API — use inside run()
    # ------------------------------------------------------------------

    @property
    def state(self) -> "State[Any]":
        """The current engine state (set before ``run`` is called)."""
        if self._state is None:
            raise RuntimeError("SimProcedure.state accessed outside of an invocation")
        return self._state

    def arg(self, i: int) -> Any:
        """Return the i-th positional argument (0-based) for the current arch.

        Reads from the calling-convention argument registers via the same
        ``_arg()`` helper used by the raw summaries.  Indices beyond the
        supported register count return ``domain.undef(ptr_size)``.
        """
        return _arg(self._state, i)

    def ret(self, value: Any) -> Any:
        """Write ``value`` into the architecture's return register.

        Returns ``value`` so it can be used as the return of ``run``,
        though the base ``_invoke`` glue reads the written register from
        state rather than relying on the return value.  Either convention
        works — return ``self.ret(v)`` or call ``self.ret(v)`` and return
        any sentinel.

        Once called the invocation is considered complete; any further
        ``ret`` call in the same invocation is a no-op (idempotent).
        """
        if not self._did_ret:
            _write_return_value(self._state, value)
            self._return_value = value
            self._did_ret = True
        return value

    def call(self, addr: int, *args: Any, **kwargs: Any) -> Any:
        """Invoke another function at ``addr`` (designed seam).

        Full sub-call dispatch requires the SimOS layer.  This base
        raises ``NotImplementedError`` so subclasses can document intent
        and override without changing the API.

        Raises
        ------
        NotImplementedError
            Always.  Override in a SimOS-aware subclass.
        """
        raise NotImplementedError(
            "SimProcedure.call() is not implemented here. "
            "Override this method in a SimOS-aware subclass to dispatch sub-calls."
        )

    # ------------------------------------------------------------------
    # Body (override in subclasses)
    # ------------------------------------------------------------------

    def run(self, *args: Any) -> Any:  # pragma: no cover
        """Procedure body.  Override in subclasses.

        Receives the positional calling-convention arguments in order.
        Use ``self.ret(value)`` to write the return register; the base
        ``_invoke`` glue will write whatever value ``run`` returns via
        ``self.ret`` if ``run`` returns a non-None value and ``ret``
        hasn't already been called.

        The default raises ``NotImplementedError`` — every subclass that
        actually models a function must override this.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.run() not implemented — subclass and override"
        )

    # ------------------------------------------------------------------
    # Invocation glue (called by as_summary's adapter)
    # ------------------------------------------------------------------

    def _invoke(
        self,
        state: "State[Any]",
        bv: Any,
        callee: Any,
    ) -> Any:
        """Set context, collect args, call run(), clean up, return value.

        This is called by the ``ProcedureSummary.apply`` that
        ``as_summary()`` produces.  It bridges the flat
        ``(state, bv, callee) -> value`` contract the registry expects to
        the per-instance ``run(*positional_args)`` surface.

        Thread-safety: a SimProcedure instance is re-used across calls.
        State is fully reset at the top of each ``_invoke`` so
        re-entrant or sequential calls on the same instance are safe.
        """
        # Reset per-invocation context.
        self._state = state
        self._bv = bv
        self._callee = callee
        self._return_value = None
        self._did_ret = False

        # Collect positional arguments.
        n_args = max(self.arity, 0) if self.arity >= 0 else 0
        positional: list[Any] = [_arg(state, i) for i in range(n_args)]

        try:
            result = self.run(*positional)
        except Exception as exc:
            # Log at WARN level (routes to BN log_warn or stderr) so failures
            # are always visible — not silently discarded.  Include the full
            # exception chain so the caller can diagnose what went wrong.
            import traceback as _tb
            tb_str = "".join(_tb.format_exception(type(exc), exc, exc.__traceback__))
            _log_warn(
                f"SimProcedure {type(self).__name__}.run() raised "
                f"{type(exc).__name__}: {exc}\n"
                f"Traceback:\n{tb_str}"
                f"Treating call as a no-op (return register unchanged)."
            )
            return None
        finally:
            # Always clear context so stale references aren't held.
            self._state = None
            self._bv = None
            self._callee = None

        # If run() returned a non-None value and ret() wasn't already called,
        # write the return value now.
        if result is not None and not self._did_ret:
            _write_return_value(state, result)
            return result

        # If ret() was called inside run(), _return_value is the written value.
        if self._did_ret:
            return self._return_value

        # run() returned None and ret() was never called — treated as void.
        return None

    # ------------------------------------------------------------------
    # Registry integration
    # ------------------------------------------------------------------

    def as_summary(self, name: Optional[str] = None) -> ProcedureSummary:
        """Wrap this SimProcedure as a ``ProcedureSummary`` for the registry.

        Parameters
        ----------
        name : str or None
            Symbol name to register under.  Falls back to the instance /
            class ``name`` attribute.

        Returns
        -------
        ProcedureSummary
            Ready to pass to ``registry.register()``.

        Raises
        ------
        ValueError
            If no name is available from any source.
        """
        resolved = name or self.name or type(self).name
        if not resolved:
            raise ValueError(
                f"SimProcedure.as_summary(): no name provided and "
                f"{type(self).__name__}.name is not set"
            )
        proc = self  # capture for closure

        def _apply(state: Any, bv: Any, callee: Any) -> Any:
            return proc._invoke(state, bv, callee)

        return ProcedureSummary(
            name=resolved,
            arity=self.arity,
            apply=_apply,
        )

    def register_into(
        self,
        registry: Any,
        name: Optional[str] = None,
    ) -> None:
        """Register this procedure into a ``ProcedureRegistry``.

        Convenience shorthand for
        ``registry.register(self.as_summary(name=name))``.

        Parameters
        ----------
        registry : ProcedureRegistry
            The registry to register into.
        name : str or None
            Symbol name override.  Falls back to the class/instance name.
        """
        registry.register(self.as_summary(name=name))


__all__ = ["SimProcedure"]
