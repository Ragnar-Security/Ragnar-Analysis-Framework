"""Shared machinery for visitor-style IL adapters (LLIL, MLIL, ...).

This module factors out the parts of `LLILAdapter` that are *not*
opcode-specific: the `step` / `_eval` dispatch loop, the
`visit_<op_lowercase>` method-resolution convention, the logging shims,
the `_binop` helper, and small utilities (`_mask`, `_as_int`,
`_get_function_at`). The two concrete adapters (`LLILAdapter`,
`MLILAdapter`) subclass `_VisitorAdapter` and supply the per-opcode
visitor methods — which differ both in their *names* (`visit_llil_*`
vs `visit_mlil_*`) and in their *coverage* (e.g. MLIL has MUL / shifts
/ extends / div natively; LLIL has PUSH/POP / ADC/SBB / register width
propagation).

Why a base class instead of duplicating: the dispatch + recursion +
logging code is genuinely identical and non-trivial (try/except IndexError,
None-tolerance in `_eval`, lazy `_log_warn` import dance). Duplicating
those *would* make this module simpler in isolation but would also
multiply the surface area for bugs the next time we touch the dispatch
contract (which is shared by definition).

Import-time policy: like the rest of `core/`, this module must remain
importable without `binaryninja`. BN types live behind `TYPE_CHECKING`;
the logger imports are lazy at call time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Generic, Optional

from ragnar_analysis_framework.core.domain.base import V
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter import _bit_ops as bit_ops
from ragnar_analysis_framework.core.il_adapter._known_lifts import KnownLifts

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.core.state import State


# Marks an adapter that has not looked up the architecture yet.
_NOT_CHECKED = object()


def _log_warn(msg: str) -> None:
    """Route warnings through BN's logger if available, else stderr.

    Mirrors the lazy-import pattern from `analyses.ml.features` so this
    module stays importable in CI without `binaryninja`.
    """
    try:
        from binaryninja import log_warn  # type: ignore[import-not-found]

        log_warn(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        import sys

        print(msg, file=sys.stderr)


def _log_debug(msg: str) -> None:
    """Route debug logs through BN's logger if available, else drop."""
    try:
        from binaryninja import log_debug  # type: ignore[import-not-found]

        log_debug(msg)
    except Exception:  # pragma: no cover - exercised only without BN
        # Debug logs are noise outside BN; quietly drop them.
        return


def _mask(size_bytes: int) -> int:
    """All-ones mask for `size_bytes` bytes (matches ConcreteDomain._mask)."""
    if size_bytes <= 0:
        return 0
    return (1 << (size_bytes * 8)) - 1


def _as_int(value: Any) -> int:
    """Coerce a domain value into an int for bit-pattern propagation.

    The ConcreteDomain is `Domain[int]`, so values *are* ints. Domains
    like `TaintDomain` wrap an int in a `(value, labels)` dataclass; we
    detect those by looking for a `.value` attribute and unwrap once
    before trying `int()`. Future domains whose values aren't
    int-convertible (e.g. symbolic BitVec) would still need a
    domain-specific propagation path; we fall back to 0 there.
    """
    inner = getattr(value, "value", value)
    try:
        return int(inner)
    except (TypeError, ValueError):
        return 0


def _get_function_at(state: "State[V]", address: Any) -> Any:
    """Look up a BN `Function` at `address` via `state.bv.get_function_at`.

    `address` is whatever the domain produced for the call target — an
    `int` under `ConcreteDomain`, a `TaintedValue` under `TaintDomain`,
    or a `SymbolicValue`/`ConcolicValue` wrapping a z3 BitVec under
    symbex/concolic.

    **Resolution and IL-level design:**

    This helper resolves the callee ``Function`` object at ALL IL levels.
    It is used both to look up a procedure summary and (at LLIL only) to
    retrieve the callee IL for inter-procedural descent.

    The IL-level gate — descent vs. black-box — lives in the CALLERS
    (the ``visit_*_call`` visitors), NOT here.  Specifically:

    * ``visit_llil_call`` resolves the callee, tries a summary, then
      descends (returns ``StepResult(call_target=callee_il)``).
    * ``visit_mlil_call`` and ``visit_hlil_call`` resolve the callee,
      try a summary, then black-box (return ``StepResult()``) rather than
      descending — because MLIL/HLIL lift away the ABI register plumbing
      that makes LLIL descent tractable.

    **Summaries fire at ALL IL levels.**  Because this helper now runs
    ``domain.try_concretize`` unconditionally, a symbolic call target
    whose ``.expr`` is a concrete ``BitVecVal`` (the overwhelmingly common
    case for a direct ``CALL <const>``) resolves correctly at MLIL and HLIL
    too — so ``apply_summary_if_any`` can match registered SimProcedures and
    hooked symbols regardless of IL level.

    Resolution order for the address int:

    1. ``domain.try_concretize`` — the domain-aware path.  Turns a
       ``SymbolicValue`` wrapping a concrete ``BitVecVal`` into the actual
       target address.  A target that it cannot decide is unresolved.
    2. ``_as_int`` — only for test domains without ``try_concretize``.

    Guardrails preserved by the *callers* (the `visit_*_call` visitors),
    NOT by this helper:

    * **Summary-before-descent.** The call visitors call
      ``apply_summary_if_any(state, callee, registry)`` immediately AFTER
      this lookup and BEFORE handing the engine a ``call_target``.  A
      summarised callee (libc ``puts``/``printf``/``read``/``malloc`` or a
      hooked symbol) therefore applies its summary and falls through — it is
      never descended into.  This helper only resolves the ``Function``; it
      does not decide descent.  Summaries fire at ALL IL levels.
    * **Intra-binary only.** A target that ``get_function_at`` cannot resolve
      (an external/imported address, a genuinely-symbolic target that does
      not concretise to a single mapped function) returns ``None`` here, and
      the visitor falls through (black-box) exactly as before.
    Parameters
    ----------
    state : State[V]
        The current execution state.
    address : Any
        The domain value representing the call target address.

    Returns `None` if `bv` doesn't expose `get_function_at` (test fakes
    may not), if the address can't be resolved to a concrete int, or if no
    function exists at the address.
    """
    bv = state.bv
    getter = getattr(bv, "get_function_at", None)
    if getter is None:
        return None
    # Domain-aware concretization: run at ALL IL levels so that a symbolic
    # call target (e.g. SymbolicValue wrapping a concrete BitVecVal from a
    # direct CALL <const>) resolves to the correct address and can be matched
    # by procedure summaries.  The descent-vs-black-box gate is the callers'
    # responsibility (see visit_llil_call / visit_mlil_call / visit_hlil_call).
    domain = getattr(state, "domain", None)
    try_concretize = getattr(domain, "try_concretize", None)
    try:
        if try_concretize is None:
            addr_int = _as_int(address)
        else:
            concrete = try_concretize(address)
            if concrete is None:
                return None
            addr_int = int(concrete)
        function = getter(addr_int)
        if function is None:
            # A Thumb function pointer has bit 0 set.
            code = _code_address(state, addr_int)
            if code != addr_int:
                function = getter(code)
        return function
    except Exception:  # pragma: no cover - defensive
        return None


def _code_address(state: "State[V]", address: int) -> int:
    """Remove the instruction-set bits that a code pointer can carry.

    Arm uses bit 0 to select Thumb code.  Addresses on other architectures
    come back unchanged.
    """
    arch = getattr(state.bv, "arch", None)
    split = getattr(arch, "get_associated_arch_by_address", None)
    return address if split is None else int(split(address)[1])


class _VisitorAdapter(Generic[V]):
    """Base class for IL visitor adapters.

    Subclasses define `_visit_prefix` (e.g. `"llil"` or `"mlil"`) and
    implement `visit_<prefix>_<opcode_lowercase>` methods. Dispatch
    happens through `step()` for top-level effects and `_eval()` for
    value-producing sub-expressions; both route on
    `instruction.operation.name`.

    The class is stateless apart from the visitor table built implicitly
    by `getattr`. It does **not** hold a reference to `state` — that's
    passed on every call so the same adapter could in principle be
    reused across states / threads.
    """

    # Subclasses override. Used to build the `visit_<prefix>_<op>` lookup
    # name from the IL operation name (which starts with `LLIL_` /
    # `MLIL_` / `HLIL_`).
    _visit_prefix: str = ""

    def __init__(self) -> None:
        # Opcodes met during the run that have no visitor, with a count.  Each
        # one was skipped, so a result that lists any is incomplete.
        self.unimplemented: dict[str, int] = {}
        # Intrinsics met during the run, with a count.  Their outputs become
        # unknown values and their other effects are not modeled.
        self.unmodeled_intrinsics: dict[str, int] = {}
        # Calls and jumps whose target did not run and has no summary, with a
        # count for each target.  Results that depend on them are incomplete.
        self.skipped_calls: dict[str, int] = {}
        # Instructions met during the run that BN lifts wrongly, with a count.
        # Results that depend on them can be wrong.
        self.suspect_lifts: dict[str, int] = {}
        self._known_lifts: Optional[KnownLifts] = None
        # The same object if every step has to look at it, or `None`.
        self._lifts: Any = _NOT_CHECKED
        # A register and its value after the store that is running.
        self._base_update: Optional[tuple[str, Any]] = None
        # Returns the only possible address of a target, if there is only one.
        self.solve_target: Optional[Callable[[Any, Any], Optional[int]]] = None
        # True if the driver can decide between the `choices` of a transfer.  It
        # then records the unresolved rest itself.
        self.driver_decides = False

    def _note_unimplemented(self, op_name: str) -> None:
        self.unimplemented[op_name] = self.unimplemented.get(op_name, 0) + 1

    def _note_skipped_call(self, state: "State[V]", target: Any, callee: Any = None) -> str:
        """Record a call that had no effect, by function name or by address."""
        name = getattr(callee, "name", None)
        if not isinstance(name, str):
            address = None if target is None else state.domain.try_concretize(target)
            name = "unknown target" if address is None else f"{address:#x}"
        self.note_unresolved(name)
        return name

    def note_unresolved(self, name: str) -> None:
        self.skipped_calls[name] = self.skipped_calls.get(name, 0) + 1

    def _unknown_target(
        self,
        state: "State[V]",
        target: Any,
        choices: "tuple[tuple[int, StepResult], ...]" = (),
    ) -> StepResult:
        """End the path, because control goes to an address without known code."""
        if not (choices and self.driver_decides):
            self._note_skipped_call(state, target)
        address = None if target is None else state.domain.try_concretize(target)
        name = "unknown target" if address is None else f"{address:#x}"
        return StepResult(unresolved=name, target=target, choices=choices)

    # ------------------------------------------------------------------
    # Instructions that BN lifts wrongly
    # ------------------------------------------------------------------
    def known_lifts(self, state: "State[V]") -> KnownLifts:
        if self._known_lifts is None:
            self._known_lifts = KnownLifts(state.bv)
        return self._known_lifts

    def check_lift(self, state: "State[V]", function: Any, index: int, instruction: Any) -> bool:
        """Compute or report an instruction that BN lifts wrongly.

        Returns ``True`` if the instruction is finished.  This costs nothing on
        architectures without such instructions, and one dictionary lookup for
        most instructions elsewhere.
        """
        lifts = self._lifts
        if lifts is _NOT_CHECKED:
            lifts = self.known_lifts(state)
            lifts = self._lifts = lifts if lifts.has_rows else None
        if lifts is None:
            return False
        if self._visit_prefix != "llil":
            for name in lifts.certain_problems(function, instruction):
                self._note_suspect(name)
            return False
        found = lifts.at(function, index, instruction)
        if found is None:
            return False
        row, word = found
        if row is None:
            return True
        if hasattr(row, "compute"):
            name, value = lifts.fix(state, row, instruction, word)
            if row.follows_store:
                self._base_update = name, value
                return False
            if name != "$zero":
                state.set_reg(name, value, write_size=self.known_lifts(state).register_size)
            return True
        if lifts.matters(state, row, instruction, word):
            self._note_suspect(f"{row.name} at {instruction.address:#x}")
        return False

    def update_base(self, state: "State[V]") -> None:
        """Finish a store that also updates its base register (PowerPC ``stdu``)."""
        if self._base_update is not None:
            name, value = self._base_update
            self._base_update = None
            state.set_reg(name, value, write_size=8)

    def _note_suspect(self, name: str) -> None:
        self.suspect_lifts[name] = self.suspect_lifts.get(name, 0) + 1

    def _shift(self, state: "State[V]", inst: Any, op_name: str) -> Optional[V]:
        """Evaluate a shift, with the count that AArch64 really uses.

        ``lslv``, ``lsrv`` and ``asrv`` take the count modulo the width.  BN
        leaves that out.
        """
        left, right = inst.operands
        value = self._eval(state, left)
        count = self._eval(state, right)
        if value is None or count is None:
            return None
        domain, size = state.domain, inst.size or 1
        if self.known_lifts(state).masks_count(inst):
            width = getattr(right, "size", 0) or size
            count = domain.and_(count, domain.const(size * 8 - 1, width), width)
        return getattr(domain, op_name)(value, count, size)

    # ------------------------------------------------------------------
    # Engine entry point
    # ------------------------------------------------------------------
    def step(self, state: "State[V]", function: Any, index: int) -> StepResult:
        """Execute the IL instruction at `function[index]`.

        BN's `LowLevelILFunction.__getitem__` / `MediumLevelILFunction
        .__getitem__` return the instruction at that index. We dispatch
        on the operation's *name* (stable across BN releases) to a
        `visit_<name_lower>` handler.

        If the index is out of range (or the lookup otherwise raises
        `IndexError` / `KeyError`), we treat the function as corrupt
        and signal a return so the engine can pop to the caller rather
        than crashing.
        """
        try:
            instruction = function[index]
        except (IndexError, KeyError) as exc:
            _log_warn(
                f"{type(self).__name__}.step: instruction lookup failed at "
                f"index {index} ({type(exc).__name__}); signaling return"
            )
            return StepResult(is_return=True)
        # Defensive: BN's IL subscript can return non-instruction objects
        # for some inputs (e.g. a `BasicBlock` if `function` is a raw
        # `Function` rather than its IL function, or for indices past the
        # end of the IL on some BN versions). Treat anything without
        # `.operation` as "ran off the end" and signal return rather than
        # crashing the run.
        operation = getattr(instruction, "operation", None)
        if operation is None:
            _log_warn(
                f"{type(self).__name__}.step: instruction at index {index} "
                f"has no .operation attribute (got "
                f"{type(instruction).__name__}); signaling return"
            )
            return StepResult(is_return=True)
        if self._lifts is not None and self.check_lift(state, function, index, instruction):
            return StepResult()
        op_name = operation.name
        handler = getattr(self, f"visit_{op_name.lower()}", None)
        if handler is None:
            self._note_unimplemented(op_name)
            _log_warn(
                f"{type(self).__name__}: unimplemented opcode {op_name} at "
                f"index {index}"
            )
            return StepResult()
        result = handler(state, instruction, index)
        if self._base_update is not None:
            self.update_base(state)
        # BN can leave an expression without an effect as a whole statement.
        return result if isinstance(result, StepResult) else StepResult()

    # ------------------------------------------------------------------
    # Value-evaluation recursion
    # ------------------------------------------------------------------
    def _eval(self, state: "State[V]", instruction: Any) -> Optional[V]:
        """Recursively evaluate a sub-instruction as a domain value.

        Returns `None` if the sub-instruction's opcode is unimplemented
        as a value producer; callers must tolerate `None`
        (see `visit_<prefix>_set_*`).
        """
        # Same defensive guard as `step`: anything without `.operation`
        # (a stray `BasicBlock`, an int, a raw BN type we don't expect)
        # is treated as "unimplemented" so callers' None-tolerance kicks
        # in rather than crashing the visitor.
        operation = getattr(instruction, "operation", None)
        if operation is None:
            _log_warn(
                f"{type(self).__name__}._eval: operand has no .operation "
                f"(got {type(instruction).__name__}); returning None"
            )
            return None
        op_name = operation.name
        handler = getattr(self, f"visit_{op_name.lower()}", None)
        if handler is None:
            self._note_unimplemented(op_name)
            _log_warn(
                f"{type(self).__name__}._eval: unimplemented opcode {op_name}"
            )
            return None
        # The same visitor is used both as an effect handler (returns
        # StepResult) and a value handler (returns V). When called from
        # `_eval` we always intend the value-producing path — pass
        # index=-1 since it's irrelevant for pure-expression visitors.
        return handler(state, instruction, -1)

    # ------------------------------------------------------------------
    # Jumps through a table — the same at LLIL and MLIL
    # ------------------------------------------------------------------
    def _jump_to(self, state: "State[V]", inst: Any, index: int) -> StepResult:
        """Follow a computed jump whose possible targets are known."""
        dest = self._eval(state, inst.dest)
        if dest is None:
            return self._unknown_target(state, dest)
        targets = inst.targets
        address = state.domain.try_concretize(dest)
        if address is None:
            return self._unknown_target(state, dest, tuple(
                (listed, StepResult(next_index=target)) for listed, target in targets.items()
            ))
        target = targets.get(address)
        if target is None:
            target = targets.get(_code_address(state, address))
        if target is None:
            return self._unlisted_jump(state, dest, address)
        return StepResult(next_index=target, target=dest)

    def _unlisted_jump(self, state: "State[V]", dest: Any, address: int) -> StepResult:
        """Handle a jump to an address that BN does not list as a target."""
        return self._unknown_target(state, dest)

    # ------------------------------------------------------------------
    # Shared value-producing helpers
    #
    # They use only operations that every domain has, so they work for
    # concrete, tainted and symbolic values.
    # ------------------------------------------------------------------
    def _operand(self, state: "State[V]", inst: Any, size: int) -> Optional[V]:
        """Evaluate ``inst`` and fit the result to ``size`` bytes."""
        value = self._eval(state, inst)
        if value is None:
            return None
        # Shift counts can be narrower than the shifted value.
        width = getattr(inst, "size", 0) or 1
        return state.domain.zext(value, min(width, size), size)

    def _operands(self, state: "State[V]", inst: Any) -> Optional[tuple[V, V]]:
        lhs = self._operand(state, inst.operands[0], inst.size)
        rhs = self._operand(state, inst.operands[1], inst.size)
        return None if lhs is None or rhs is None else (lhs, rhs)

    def _with_carry(self, state: "State[V]", inst: Any, op_name: str) -> Optional[V]:
        """Apply ``op_name`` to both operands and then to the carry in the third."""
        operands = self._operands(state, inst)
        carry = self._eval(state, inst.operands[2])
        if operands is None or carry is None:
            return None
        domain, size = state.domain, inst.size
        # BN writes an inverted carry as a one-byte bitwise NOT of the flag, so
        # only the lowest bit counts.
        carry = domain.zext(domain.and_(carry, domain.const(1, 1), 1), 1, size)
        op = getattr(domain, op_name)
        return op(op(operands[0], operands[1], size), carry, size)

    def _add_with_carry(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._with_carry(state, inst, "add")

    def _subtract_with_borrow(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._with_carry(state, inst, "sub")

    def _rotate(self, state: "State[V]", inst: Any, towards: str, back: str) -> Optional[V]:
        operands = self._operands(state, inst)
        if operands is None:
            return None
        value, count = operands
        return bit_ops.rotate(state.domain, value, count, inst.size, towards, back)

    def _rotate_left(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._rotate(state, inst, "shl", "lshr")

    def _rotate_right(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._rotate(state, inst, "lshr", "shl")

    def _unary(
        self, state: "State[V]", inst: Any, function: "Callable[[Any, V, int], V]"
    ) -> Optional[V]:
        value = self._operand(state, inst.operands[0], inst.size)
        return None if value is None else function(state.domain, value, inst.size)

    def _byte_swap(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._unary(state, inst, bit_ops.byte_swap)

    def _count_leading_zeros(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._unary(state, inst, bit_ops.count_leading_zeros)

    def _count_trailing_zeros(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._unary(state, inst, bit_ops.count_trailing_zeros)

    def _count_ones(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._unary(state, inst, bit_ops.count_ones)

    def _reverse_bits(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._unary(state, inst, bit_ops.reverse_bits)

    def _bool_to_int(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        value = self._eval(state, inst.src)
        return None if value is None else state.domain.zext(value, 1, inst.size)

    def _test_bit(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        size = inst.size or inst.operands[0].size
        value = self._operand(state, inst.operands[0], size)
        position = self._operand(state, inst.operands[1], size)
        if value is None or position is None:
            return None
        domain = state.domain
        position = domain.and_(position, domain.const(size * 8 - 1, size), size)
        bit = domain.and_(domain.lshr(value, position, size), domain.const(1, size), size)
        return domain.zext(bit, size, 1)

    def _add_overflow(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        """Signed overflow of an addition, as a flag.

        BN writes a subtraction as the addition of a negated operand.  The
        smallest signed value has no negation, so subtract instead.  If that
        value is a constant, the IL does not show which operation it was.
        """
        size = inst.size or inst.operands[0].size
        right = inst.operands[1]
        subtracts = right.operation.name.endswith("_NEG")
        lhs = self._operand(state, inst.operands[0], size)
        rhs = self._operand(state, right.operands[0] if subtracts else right, size)
        if lhs is None or rhs is None:
            return None
        domain = state.domain
        if subtracts:
            total = domain.sub(lhs, rhs, size)
            other = domain.xor(lhs, rhs, size)
        else:
            if right.operation.name.endswith("_CONST") and (
                domain.try_concretize(rhs) == 1 << (size * 8 - 1)
                and not self.known_lifts(state).is_addition(inst.address)
            ):
                self._note_suspect(f"overflow of a constant at {inst.address:#x}")
            total = domain.add(lhs, rhs, size)
            other = domain.xor(rhs, total, size)
        changed = domain.and_(domain.xor(lhs, total, size), other, size)
        sign = domain.lshr(changed, domain.const(size * 8 - 1, size), size)
        return domain.zext(sign, size, 1)

    # Double-precision operations.  ``inst.size`` is the operand width.  A
    # product is twice as wide, and so is the dividend of a division.
    def _multiply_double(self, state: "State[V]", inst: Any, extend: Any) -> Optional[V]:
        lhs = self._eval(state, inst.operands[0])
        rhs = self._eval(state, inst.operands[1])
        if lhs is None or rhs is None:
            return None
        # MIPS `mult` states the size of the product instead, so extend each
        # operand from its own size.
        size = inst.size
        wide = size * 2
        left = min(getattr(inst.operands[0], "size", 0) or size, size)
        right = min(getattr(inst.operands[1], "size", 0) or size, size)
        return state.domain.mul(extend(lhs, left, wide), extend(rhs, right, wide), wide)

    def _multiply_unsigned(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._multiply_double(state, inst, state.domain.zext)

    def _multiply_signed(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._multiply_double(state, inst, state.domain.sext)

    def _divide_double(
        self, state: "State[V]", inst: Any, op_name: str, extend: Any
    ) -> Optional[V]:
        lhs = self._eval(state, inst.operands[0])
        rhs = self._eval(state, inst.operands[1])
        if lhs is None or rhs is None:
            return None
        domain, size = state.domain, inst.size
        wide = size * 2
        result = getattr(domain, op_name)(lhs, extend(rhs, size, wide), wide)
        return domain.zext(result, wide, size)

    def _divide_unsigned(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._divide_double(state, inst, "divu", state.domain.zext)

    def _divide_signed(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._divide_double(state, inst, "divs", state.domain.sext)

    def _remainder_unsigned(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._divide_double(state, inst, "modu", state.domain.zext)

    def _remainder_signed(self, state: "State[V]", inst: Any, index: int) -> Optional[V]:
        return self._divide_double(state, inst, "mods", state.domain.sext)

    def _join_halves(self, state: "State[V]", high: V, low: V, size: int) -> V:
        """Combine two ``size``-byte values into one that is twice as wide."""
        domain, wide = state.domain, size * 2
        shifted = domain.shl(
            domain.zext(high, size, wide), domain.const(size * 8, wide), wide
        )
        return domain.or_(shifted, domain.zext(low, size, wide), wide)

    def _split_halves(self, state: "State[V]", value: V, size: int) -> tuple[V, V]:
        """Return the high and low ``size`` bytes of a value twice as wide."""
        domain, wide = state.domain, size * 2
        high = domain.lshr(value, domain.const(size * 8, wide), wide)
        return domain.zext(high, wide, size), domain.zext(value, wide, size)

    def _run_intrinsic(self, state: "State[V]", inst: Any) -> Optional[V]:
        """Return the first output of a modeled intrinsic, or ``None``."""
        name = inst.intrinsic.name
        function = bit_ops.INTRINSICS.get(name)
        if function is not None:
            size = int(inst.intrinsic.outputs[0].width)
            size = min(size, getattr(inst.params[0], "size", 0) or size)
            value = self._operand(state, inst.params[0], size)
            if value is not None:
                return function(state.domain, value, size)
        self.unmodeled_intrinsics[name] = self.unmodeled_intrinsics.get(name, 0) + 1
        return None

    def _binop(self, state: "State[V]", inst: Any, op_name: str) -> Optional[V]:
        """Eval lhs / rhs and forward to `state.domain.<op_name>(lhs, rhs, size)`.

        Used by every binary-op visitor (ADD, SUB, AND, OR, XOR, MUL,
        LSL, LSR, ASR, DIVU, DIVS, MODU, MODS, all CMP_*). Returns
        `None` if either operand was unimplemented.
        """
        # BN gives expressions over flags a size of zero.  Flags are one-byte
        # values that are always 0 or 1, so they combine at a width of one.
        left, right = inst.operands
        lhs = self._eval(state, left)
        rhs = self._eval(state, right)
        if lhs is None or rhs is None:
            return None
        return getattr(state.domain, op_name)(lhs, rhs, inst.size or 1)

    def _signed_binop(self, state: "State[V]", inst: Any, op_name: str) -> Optional[V]:
        """Like ``_binop``, for operations that depend on the sign.

        On 64-bit PowerPC, BN writes 32-bit comparisons as 8-byte ones with
        4-byte operands, so each operand keeps the sign of its own size.
        """
        left, right = inst.operands
        lhs = self._eval(state, left)
        rhs = self._eval(state, right)
        if lhs is None or rhs is None:
            return None
        size, domain = inst.size or 1, state.domain
        narrow = getattr(left, "size", 0)
        if 0 < narrow < size:
            lhs = domain.sext(lhs, narrow, size)
        narrow = getattr(right, "size", 0)
        if 0 < narrow < size:
            rhs = domain.sext(rhs, narrow, size)
        return getattr(domain, op_name)(lhs, rhs, size)


__all__ = [
    "_VisitorAdapter",
    "_log_warn",
    "_log_debug",
    "_mask",
    "_as_int",
    "_code_address",
    "_get_function_at",
]
