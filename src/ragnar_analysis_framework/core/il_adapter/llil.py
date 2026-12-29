"""Binary Ninja LLIL adapter for the analysis Engine.

This module implements `ILAdapter[V]` for Binary Ninja's Low Level IL.
The adapter is a visitor: `step()` dispatches the top-level effect of
an instruction (mutation / control flow) by routing on
`instruction.operation.name` to a `visit_<llil_op_lowercase>` method;
`_eval()` recursively evaluates operand sub-instructions into domain
values for use inside expressions (e.g. the right-hand side of
`SET_REG`, the operands of `ADD`).

`step` is the dispatcher and `_eval` is the value-producing recursor.
The two roles are separate so each visitor's contract is unambiguous: `visit_*`
methods called from `step` always return `StepResult`; methods called
from `_eval` always return a domain value `V` (or `None` for
unimplemented sub-operations).

The dispatch / recursion / logging machinery lives in
`_visitor_base._VisitorAdapter`, shared with `MLILAdapter`. This module
only owns the LLIL-specific bits: the per-opcode `visit_llil_*`
methods and the register width propagation that LLIL needs (and MLIL
does not, since MLIL hides sub-register semantics).

Register width propagation (writing `rax` updates `eax`/`ax`/`al`,
etc., and on x86-64 writing `eax` zero-extends `rax`) is applied
**inside** `visit_llil_set_reg` rather than in `State.set_reg`, so the
State stays domain-agnostic. The propagation routine derives the
overlap layout from BN's own `RegisterInfo.full_width_reg`/`offset`/
`size` metadata rather than hardcoded per-arch tables — this works on
any architecture BN supports without per-arch code. We additionally
honour the x86-64 / aarch64 quirk where writing a 32-bit sub-register
zeroes the upper bits of the full-width register.

Import-time policy: this module must remain importable without
`binaryninja`. All BN types are kept behind `TYPE_CHECKING`; logging
goes through a lazy `_log_warn` shim.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Optional

from ragnar_analysis_framework.core.arch import (
    ENTRY_RETURN_ADDRESS,
    link_register,
    pushes_return_address,
    return_address,
)
from ragnar_analysis_framework.core.domain.base import V
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _VisitorAdapter,
    _as_int,
    _code_address,
    _get_function_at,
    _log_debug,
    _log_warn,
)
from ragnar_analysis_framework.core.procedures import (
    ProcedureRegistry,
    apply_summary_if_any,
    default_registry,
)


def _is_temp(name: str) -> bool:
    return name.startswith("temp") or name.startswith("cond:")


def _address_of(inst: Any) -> int:
    address = getattr(inst, "address", None)
    return address if isinstance(address, int) else 0


def _is_condition(inst: Any) -> bool:
    """True for an expression whose value is a flag, whatever size BN gives it."""
    op = inst.operation.name
    return op.startswith("LLIL_CMP_") or op in ("LLIL_FLAG", "LLIL_TEST_BIT", "LLIL_ADD_OVERFLOW")


# Bound for a return into a summary that returns into another one, and so on.
_MAX_CHAINED_SUMMARIES = 64


def _index_at(il_function: Any, address: int) -> Optional[int]:
    """IL index of the instruction at ``address`` in ``il_function``, if any."""
    start = getattr(il_function, "get_instruction_start", None)
    return None if start is None else start(address)


class LLILAdapter(_VisitorAdapter[V]):
    """LLIL visitor that satisfies the Engine's `ILAdapter[V]` Protocol.

    Instantiate once per engine run (it is stateless apart from the
    visitor table built implicitly by `getattr`). The adapter does
    **not** hold a reference to `state` — `step` receives it on each
    call so the same adapter could in principle be reused across
    states / threads.

    The adapter holds a `ProcedureRegistry` (defaults to
    `default_registry()`) which is consulted in `visit_llil_call` to
    intercept known library calls before the engine recurses into
    them. Pass `registry=ProcedureRegistry()` to disable interception
    (e.g. when emulating into the library bodies for a regression
    test), or a customised registry to add user-supplied summaries.
    """

    _visit_prefix = "llil"

    def __init__(self, registry: Optional[ProcedureRegistry] = None) -> None:
        super().__init__()
        self._register_sizes: dict[str, int] = {}
        # Called with the state and the callee before each call or tail call,
        # while the stack is as it is at a call site.
        self.on_call: Optional[Callable[[Any, Any], None]] = None
        # Build a fresh default registry per adapter instance so users
        # who mutate it (e.g. `adapter.registry.register(...)`) don't
        # silently affect other adapters built later in the same process.
        self.registry: ProcedureRegistry = (
            registry if registry is not None else default_registry()
        )

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------
    def visit_llil_const(self, state, inst, index):
        # BN gives flag constants a size of zero; flags are one-byte values.
        return state.domain.const(inst.constant, inst.size or 1)

    def visit_llil_const_ptr(self, state, inst, index):
        return state.domain.const_ptr(inst.constant, inst.size)

    # ------------------------------------------------------------------
    # Register / memory reads
    # ------------------------------------------------------------------
    def visit_llil_reg(self, state, inst, index):
        # `inst.src` is an ILRegister; `.name` is the stable string.
        name = inst.src.name
        if not name:
            # BN gives the zero operand of the PowerPC `isel` no register.
            self._note_unimplemented("LLIL_REG without a register")
            return state.domain.undef(inst.size)
        value = state.get_reg(name)
        # Registers without named parts are read at a smaller size instead, as
        # in `$a1.d` on MIPS64.
        size = inst.size
        if size < self._register_size(state, name):
            return state.domain.zext(value, size, size)
        return value

    def _register_size(self, state, name):
        size = self._register_sizes.get(name)
        if size is None:
            regs = getattr(getattr(state.bv, "arch", None), "regs", None) or {}
            # A BN temporary has no size of its own, so assume the widest one.
            size = int(regs[name].size) if name in regs else 16 if _is_temp(name) else 0
            self._register_sizes[name] = size
        return size

    def visit_llil_reg_split(self, state, inst, index):
        # `edx:eax`.  `inst.size` is the size of one half.
        high = state.get_reg(inst.hi.name)
        low = state.get_reg(inst.lo.name)
        return self._join_halves(state, high, low, inst.size)

    def visit_llil_load(self, state, inst, index):
        # NOTE: under SymbolicDomain / symbex, `_SymbexAdapter._install_load_intercepts`
        # replaces this bound method on the adapter *instance* at construction time
        # to route symbolic addresses through the strategy layer instead of returning
        # undef.  This method is called only for concrete addresses in that context.
        addr = self._eval(state, inst.src)
        if addr is None:
            _log_warn("LLILAdapter.visit_llil_load: address eval returned None")
            return state.domain.undef(inst.size)
        # `State.memory` is keyed by plain int. Concretize the (possibly
        # domain-typed) address first. A genuinely-symbolic address
        # (e.g. table[symbolic_index]) can't index the byte map — return
        # undef so the path keeps making progress instead of crashing.
        concrete_addr = state.domain.try_concretize(addr)
        if concrete_addr is None:
            _log_debug(
                f"LLILAdapter.visit_llil_load: symbolic address at index "
                f"{index}; returning undef({inst.size})"
            )
            return state.domain.undef(inst.size)
        return state.load(concrete_addr, inst.size)

    # ------------------------------------------------------------------
    # Arithmetic / bitwise
    # ------------------------------------------------------------------
    def visit_llil_add(self, state, inst, index):
        return self._binop(state, inst, "add")

    def visit_llil_sub(self, state, inst, index):
        return self._binop(state, inst, "sub")

    def visit_llil_and(self, state, inst, index):
        return self._binop(state, inst, "and_")

    def visit_llil_or(self, state, inst, index):
        return self._binop(state, inst, "or_")

    def visit_llil_xor(self, state, inst, index):
        return self._binop(state, inst, "xor")

    # MUL / shifts / division — LLIL surfaces these directly on some
    # targets (BN often lowers x86-64 forms to other opcodes, but other
    # arches and some x86-64 sequences emit them natively).  Mirror the
    # MLIL implementations (mlil.py) EXACTLY: route through `_binop`, which
    # evals both operands and calls `state.domain.<op>(lhs, rhs, inst.size)`.
    # The corresponding ConcreteDomain / SymbolicDomain methods all exist
    # (MLIL uses the same names).
    def visit_llil_mul(self, state, inst, index):
        return self._binop(state, inst, "mul")

    # Shifts.  BN's LLIL shift opcodes are LSL (logical shift left), LSR
    # (logical shift right), ASR (arithmetic shift right) — same spelling
    # as MLIL.
    def visit_llil_lsl(self, state, inst, index):
        return self._shift(state, inst, "shl")

    def visit_llil_lsr(self, state, inst, index):
        return self._shift(state, inst, "lshr")

    def visit_llil_asr(self, state, inst, index):
        return self._shift(state, inst, "ashr")

    # Division / remainder.
    def visit_llil_divu(self, state, inst, index):
        return self._binop(state, inst, "divu")

    def visit_llil_divs(self, state, inst, index):
        return self._signed_binop(state, inst, "divs")

    def visit_llil_modu(self, state, inst, index):
        return self._binop(state, inst, "modu")

    def visit_llil_mods(self, state, inst, index):
        return self._signed_binop(state, inst, "mods")

    # Unary.  LLIL emits NEG/NOT directly (e.g. `neg.d eax`); without
    # these visitors the opcode falls through to the visitor base's
    # "unknown opcode" path (silent no-op → wrong value).  Mirror MLIL
    # (mlil.py) / HLIL exactly: eval the single operand, return the
    # domain's two's-complement negate / bitwise-not at the inst width.
    def visit_llil_neg(self, state, inst, index):
        operand = self._eval(state, inst.operands[0])
        if operand is None:
            return None
        return state.domain.neg(operand, inst.size)

    def visit_llil_not(self, state, inst, index):
        operand = self._eval(state, inst.operands[0])
        if operand is None:
            return None
        if inst.size == 0 or _is_condition(inst.operands[0]):
            # NOT of a flag is Boolean: a bitwise NOT of 1 would still be true.
            return state.domain.cmp_eq(operand, state.domain.const(0, 1), 1)
        return state.domain.not_(operand, inst.size)

    # Width conversions.  BN gives the source-width via `inst.src.size` and
    # the destination width via `inst.size` — identical operand access to
    # MLIL's visit_mlil_sx / visit_mlil_zx.  SX sign-extends, ZX zero-extends.
    def visit_llil_sx(self, state, inst, index):
        operand = self._eval(state, inst.src)
        if operand is None:
            return None
        return state.domain.sext(operand, inst.src.size, inst.size)

    def visit_llil_zx(self, state, inst, index):
        operand = self._eval(state, inst.src)
        if operand is None:
            return None
        return state.domain.zext(operand, inst.src.size, inst.size)

    def visit_llil_low_part(self, state, inst, index):
        # `w0.b`: the low `inst.size` bytes of the operand.  AArch64 byte and
        # halfword stores use this, so skipping it loses the stored value.
        # `zext` to a narrower width truncates in every domain.
        operand = self._eval(state, inst.src)
        if operand is None:
            return None
        return state.domain.zext(operand, inst.src.size, inst.size)

    # Operations that LLIL and MLIL share.
    visit_llil_adc = _VisitorAdapter._add_with_carry
    visit_llil_sbb = _VisitorAdapter._subtract_with_borrow
    visit_llil_rol = _VisitorAdapter._rotate_left
    visit_llil_ror = _VisitorAdapter._rotate_right
    visit_llil_bswap = _VisitorAdapter._byte_swap
    visit_llil_clz = _VisitorAdapter._count_leading_zeros
    visit_llil_ctz = _VisitorAdapter._count_trailing_zeros
    visit_llil_popcnt = _VisitorAdapter._count_ones
    visit_llil_rbit = _VisitorAdapter._reverse_bits
    visit_llil_bool_to_int = _VisitorAdapter._bool_to_int
    visit_llil_test_bit = _VisitorAdapter._test_bit
    visit_llil_add_overflow = _VisitorAdapter._add_overflow
    visit_llil_mulu_dp = _VisitorAdapter._multiply_unsigned
    visit_llil_muls_dp = _VisitorAdapter._multiply_signed
    visit_llil_divu_dp = _VisitorAdapter._divide_unsigned
    visit_llil_divs_dp = _VisitorAdapter._divide_signed
    visit_llil_modu_dp = _VisitorAdapter._remainder_unsigned
    visit_llil_mods_dp = _VisitorAdapter._remainder_signed
    visit_llil_jump_to = _VisitorAdapter._jump_to

    # ------------------------------------------------------------------
    # Flags — stored as one-byte 0/1 values beside the registers.
    # ------------------------------------------------------------------
    def _unknown_flag(self, state):
        return state.domain.cmp_ne(state.domain.undef(1), state.domain.const(0, 1), 1)

    def visit_llil_flag(self, state, inst, index):
        name = f"flag:{inst.src.name}"
        if name not in state.regs:
            # Keep the unknown value, so a second read sees the same one.
            state.regs[name] = self._unknown_flag(state)
        return state.regs[name]

    def visit_llil_set_flag(self, state, inst, index):
        value = self._eval(state, inst.src)
        if value is None:
            value = self._unknown_flag(state)
        state.regs[f"flag:{inst.dest.name}"] = value
        return StepResult()

    def visit_llil_intrinsic(self, state, inst, index):
        # Without a model (`mrs`, `wfe`, ...), the outputs must not keep their
        # old values.
        result = self._run_intrinsic(state, inst)
        types = list(inst.intrinsic.outputs)
        for position, output in enumerate(inst.output):
            if type(output).__name__ == "ILFlag":
                state.regs[f"flag:{output.name}"] = self._unknown_flag(state)
                continue
            # BN temporaries are not in `arch.regs`; the intrinsic gives the width.
            regs = getattr(getattr(state.bv, "arch", None), "regs", None) or {}
            if output.name in regs:
                size = int(regs[output.name].size)
            elif position < len(types):
                size = int(types[position].width)
            else:
                size = 8
            if position == 0 and result is not None:
                # 32-bit results are sign-extended on MIPS64, the only target
                # here where the register is wider than a signed result.
                width = min(size, int(types[0].width))
                extend = state.domain.sext if output.name.startswith("$") else state.domain.zext
                state.set_reg(output.name, extend(result, width, size), write_size=size)
                continue
            state.set_reg(output.name, state.domain.undef(size), write_size=size)
        return StepResult()

    # ------------------------------------------------------------------
    # Comparisons
    # ------------------------------------------------------------------
    def visit_llil_cmp_e(self, state, inst, index):
        return self._binop(state, inst, "cmp_eq")

    def visit_llil_cmp_ne(self, state, inst, index):
        # Route to the domain's real cmp_ne (not to an `==` comparison).
        return self._binop(state, inst, "cmp_ne")

    def visit_llil_cmp_slt(self, state, inst, index):
        return self._signed_binop(state, inst, "cmp_slt")

    def visit_llil_cmp_sle(self, state, inst, index):
        return self._signed_binop(state, inst, "cmp_sle")

    def visit_llil_cmp_sgt(self, state, inst, index):
        return self._signed_binop(state, inst, "cmp_sgt")

    def visit_llil_cmp_sge(self, state, inst, index):
        return self._signed_binop(state, inst, "cmp_sge")

    def visit_llil_cmp_ult(self, state, inst, index):
        return self._binop(state, inst, "cmp_ult")

    def visit_llil_cmp_ule(self, state, inst, index):
        return self._binop(state, inst, "cmp_ule")

    def visit_llil_cmp_ugt(self, state, inst, index):
        return self._binop(state, inst, "cmp_ugt")

    def visit_llil_cmp_uge(self, state, inst, index):
        return self._binop(state, inst, "cmp_uge")

    # ------------------------------------------------------------------
    # Effects — register/memory writes, control flow
    # ------------------------------------------------------------------
    def visit_llil_set_reg(self, state, inst, index):
        value = self._eval(state, inst.src)
        if value is None:
            # Skip the write when
            # the right-hand side was an unimplemented opcode.
            _log_warn(
                f"LLILAdapter.visit_llil_set_reg: skipping write to "
                f"{inst.dest.name} (rhs evaluated to None)"
            )
            return StepResult()
        name = inst.dest.name
        # Width propagation is centralised in ``State.set_reg`` (it runs the
        # ``_regwidth`` helper for physical registers).  Pass ``inst.size`` so
        # a sub-register SET_REG (e.g. ``edi = …``) propagates at the IL write
        # width rather than the register's natural width — required for the
        # x86-64 / aarch64 32→64 zero-extend quirk.
        state.set_reg(name, value, write_size=inst.size)
        return StepResult()

    def visit_llil_set_reg_split(self, state, inst, index):
        value = self._eval(state, inst.src)
        if value is None:
            return StepResult()
        high, low = self._split_halves(state, value, inst.size)
        state.set_reg(inst.hi.name, high, write_size=inst.size)
        state.set_reg(inst.lo.name, low, write_size=inst.size)
        return StepResult()

    def visit_llil_nop(self, state, inst, index):
        return StepResult()

    def visit_llil_store(self, state, inst, index):
        addr = self._eval(state, inst.dest)
        value = self._eval(state, inst.src)
        if addr is None or value is None:
            _log_warn(
                "LLILAdapter.visit_llil_store: skipping store (operand "
                "evaluated to None)"
            )
            return StepResult()
        # Concretize the (possibly domain-typed) address before indexing
        # `State.memory`. A genuinely-symbolic address can't be a byte-map
        # key — no-op the store (mirroring the symbolic-value store no-op
        # contract) so the path keeps progressing instead of crashing.
        concrete_addr = state.domain.try_concretize(addr)
        if concrete_addr is None:
            _log_debug(
                f"LLILAdapter.visit_llil_store: symbolic address at index "
                f"{index}; skipping store (no-op)"
            )
            return StepResult()
        state.store(concrete_addr, value, inst.size)
        return StepResult()

    def visit_llil_goto(self, state, inst, index):
        # `inst.dest` is the int target IL index. The Engine sets
        # `curr_index = next_index` directly (no post-increment), so we
        # do *not* apply any `-1` adjustment.
        return StepResult(next_index=inst.dest)

    def visit_llil_if(self, state, inst, index):
        comparison = self._eval(state, inst.condition)
        truth: Optional[bool]
        if comparison is None:
            truth = None
        else:
            truth = state.domain.is_true(comparison)
        if truth is True:
            target = inst.true
        elif truth is False:
            target = inst.false
        else:
            # Undecidable — a symbolic engine would fork here. The
            # concrete engine has no fork; pick the True branch and
            # warn so it shows up in logs.
            _log_warn(
                f"LLILAdapter.visit_llil_if: undecidable branch at "
                f"index {index}; taking True edge"
            )
            target = inst.true
        return StepResult(next_index=target)

    def visit_llil_call(self, state, inst, index):
        # Summaries fire at ALL IL levels; descent is LLIL-only (gated here,
        # not in _get_function_at).  _get_function_at runs try_concretize
        # unconditionally so a SymbolicValue wrapping a concrete BitVecVal
        # resolves to the correct address at all IL levels.
        target, callee = self._resolve_callee(state, inst, index)
        callee_il, _ = self._summarize_or_enter(state, target, callee)
        if callee_il is None:
            return StepResult()
        address = return_address(state, state.curr_function, _address_of(inst))
        self._save_return_address(state, address)
        # LLIL descent: hand the engine the callee's LLIL function, not the raw
        # `Function` (subscripting a Function returns BasicBlocks).
        return StepResult(
            call_target=callee_il, return_address=address,
            stack_pointer=state.regs.get(self._sp_reg_name(state)),
        )

    def visit_llil_call_stack_adjust(self, state, inst, index):
        # The callee removes its own stack arguments.  When it does not run,
        # nothing else would, so apply the adjustment here.
        result = self.visit_llil_call(state, inst, index)
        # BN can report an adjustment where there is none if the return address
        # is in a register.
        if result.call_target is None and pushes_return_address(state):
            self._adjust_stack(state, inst.stack_adjustment)
        return result

    def _remove_arguments(self, state, callee):
        """Remove the stack arguments of a callee that did not run."""
        adjustment = getattr(getattr(callee, "stack_adjustment", None), "value", 0)
        if isinstance(adjustment, int) and adjustment:
            self._adjust_stack(state, adjustment)

    def visit_llil_tailcall(self, state, inst, index):
        """Run the callee in place of the current function.

        The callee finds the return address of the current function where a
        call would have put it, so nothing is saved here, and its return goes
        to the caller of the current function.
        """
        target, callee = self._resolve_callee(state, inst, index)
        return self._tail_call(state, target, callee)

    def _tail_call(self, state, target, callee):
        callee_il, skipped, saved = self._run_in_place(state, target, callee)
        if callee_il is not None:
            return StepResult(call_target=callee_il, is_tail_call=True)
        result = self._return_to(state, saved)
        return replace(result, unresolved=skipped) if skipped and result.is_return else result

    def _run_in_place(self, state, target, callee):
        """Start ``callee`` with the return address of the current function.

        Returns the LLIL to enter, or ``None`` if the callee is finished.  Then
        come the name of a callee that did not run, and the return address that
        a finished callee uses.
        """
        ptr = self._ptr_size(state)
        slot = None
        if pushes_return_address(state):
            # A summary expects the stack as it is at a call site.  It also
            # returns, which removes the return address.
            sp = state.regs.get(self._sp_reg_name(state))
            slot = None if sp is None else state.domain.try_concretize(sp)
            self._adjust_stack(state, ptr)
        callee_il, skipped = self._summarize_or_enter(state, target, callee)
        if callee_il is not None:
            if pushes_return_address(state):
                self._adjust_stack(state, -ptr)
            return callee_il, None, None
        if pushes_return_address(state):
            # The summary can have overwritten the return address.
            saved = None if slot is None else state.load(slot, ptr)
            self._remove_arguments(state, callee)
        else:
            link = link_register(state)
            saved = None if link is None else state.regs.get(link)
        return None, skipped, saved

    def _return_to(self, state, target):
        """Continue at the address that a return instruction uses.

        This is normally the address that the call saved.  A program can also
        change it, and control then goes where the hardware would go.
        """
        for _ in range(_MAX_CHAINED_SUMMARIES):
            frame = state.call_stack[-1] if state.call_stack else None
            expected = ENTRY_RETURN_ADDRESS if frame is None else frame.return_address
            if target is None or expected is None:
                return StepResult(is_return=True)
            address = state.domain.try_concretize(target)
            if address == expected:
                return StepResult(is_return=True, target=target)
            if address is None and self.solve_target is not None:
                address = self.solve_target(state, target)
                if address is not None:
                    target = state.domain.const_ptr(address, self._ptr_size(state))
            if address is None:
                return self._unknown_target(
                    state, target, ((expected, StepResult(is_return=True)),)
                )
            code = _code_address(state, address)
            if code == _code_address(state, expected):
                return StepResult(is_return=True, target=target)
            if self._unwind(state, address):
                return StepResult(is_return=True, target=target)
            callee = _get_function_at(state, target)
            if callee is None:
                return self._return_inside(state, target, code)
            callee_il, skipped, saved = self._run_in_place(state, target, callee)
            if callee_il is not None:
                return StepResult(call_target=callee_il, is_tail_call=True, target=target)
            if skipped:
                return StepResult(unresolved=skipped, target=target)
            target = saved
        return self._unknown_target(state, target)

    def _return_inside(self, state, target, code):
        """Continue inside a function that is running."""
        frame = state.call_stack[-1] if state.call_stack else None
        if frame is not None and self._has_left(state, frame):
            index = _index_at(frame.function, code)
            if index is not None:
                return StepResult(is_return=True, next_index=index, target=target)
        index = _index_at(state.curr_function, code)
        if index is not None:
            return StepResult(next_index=index, target=target)
        for frame in reversed(state.call_stack):
            index = _index_at(frame.function, code)
            if index is not None:
                # The calls have not returned, so keep their frames.
                return StepResult(
                    call_target=frame.function, next_index=index, is_tail_call=True, target=target
                )
        return self._unknown_target(state, target)

    def _unwind(self, state, address):
        """Drop the frames that a return to an outer caller skips.

        The address alone does not show that.  The stack pointer must also have
        passed the frames, or their functions can still return.
        """
        if address == ENTRY_RETURN_ADDRESS:
            if state.call_stack and self._has_left(state, state.call_stack[0]):
                state.call_stack.clear()
                return True
            return False
        for position in range(len(state.call_stack) - 2, -1, -1):
            frame = state.call_stack[position]
            if frame.return_address == address and self._has_left(state, frame):
                del state.call_stack[position + 1:]
                return True
        return False

    def _has_left(self, state, frame):
        """True if the stack pointer shows that the callee of ``frame`` returned."""
        sp = state.regs.get(self._sp_reg_name(state))
        if sp is None or frame.stack_pointer is None:
            return False
        ptr = self._ptr_size(state)
        moved = state.domain.try_concretize(state.domain.sub(sp, frame.stack_pointer, ptr))
        if moved is None:
            return False
        # The callee starts with its return address on the stack, or in a register.
        least = ptr if pushes_return_address(state) else 0
        return least <= moved & ((1 << ptr * 8) - 1) < 1 << (ptr * 8 - 1)

    def _resolve_callee(self, state, inst, index):
        """Return the value of the call target and the function there, if any."""
        target = self._eval(state, inst.dest)
        callee = None if target is None else _get_function_at(state, target)
        if callee is None:
            where = "nothing" if target is None else f"{_as_int(target):#x}"
            _log_warn(
                f"{type(self).__name__}: call at index {index} resolves to {where}, "
                f"which is not a function; it has no effect"
            )
        return target, callee

    def _summarize_or_enter(self, state, target, callee):
        """Apply the summary for ``callee``, or find the LLIL to enter.

        Returns the LLIL and the name of a skipped callee.  Both are ``None``
        after a summary, which has set the return value.
        """
        if callee is not None:
            if self.on_call is not None:
                self.on_call(state, callee)
            # A summary has already mutated state (including the return
            # register), so DO NOT push a frame.
            if apply_summary_if_any(state, callee, self.registry):
                return None, None
            callee_il = getattr(callee, "low_level_il", None)
            if callee_il is not None:
                return callee_il, None
        return None, self._note_skipped_call(state, target, callee)

    def _save_return_address(self, state, address):
        """Store the return address where the call instruction puts it.

        BN leaves this out of LLIL: it is part of what `LLIL_CALL` means.  The
        matching pop is explicit in the callee's LLIL_RET.
        """
        ptr = self._ptr_size(state)
        value = state.domain.const_ptr(address, ptr)
        link = link_register(state)
        if link is not None:
            state.set_reg(link, value)
        elif pushes_return_address(state):
            self._adjust_stack(state, -ptr)
            sp = state.domain.try_concretize(state.get_reg(self._sp_reg_name(state)))
            if sp is not None:
                state.store(sp, value, ptr)

    def _adjust_stack(self, state, amount):
        """Add ``amount`` bytes to the stack pointer."""
        sp_name = self._sp_reg_name(state)
        if sp_name is None:
            return
        ptr = self._ptr_size(state)
        moved = state.domain.add(state.get_reg(sp_name), state.domain.const(amount, ptr), ptr)
        state.set_reg(sp_name, moved, write_size=ptr)

    def visit_llil_jump(self, state, inst, index):
        """A computed jump that BN could not classify.

        Arm code returns through one (`bx lr`, `pop {pc}`), and it can also be
        a tail call or a jump inside the function.
        """
        target = self._eval(state, inst.dest)
        callee = None if target is None else _get_function_at(state, target)
        if callee is not None:
            return replace(self._tail_call(state, target, callee), target=target)
        is_direct = "_CONST" in inst.dest.operation.name
        if target is not None and not is_direct and link_register(state) is not None:
            return self._return_to(state, target)
        address = None if target is None else state.domain.try_concretize(target)
        if address is not None:
            local = _index_at(state.curr_function, address)
            if local is not None:
                return StepResult(next_index=local, target=target)
        return replace(self._tail_call(state, target, None), target=target)

    def _unlisted_jump(self, state, dest, address):
        callee = _get_function_at(state, dest)
        if callee is not None:
            return replace(self._tail_call(state, dest, callee), target=dest)
        local = _index_at(state.curr_function, _code_address(state, address))
        if local is not None:
            return StepResult(next_index=local, target=dest)
        return self._unknown_target(state, dest)

    def visit_llil_syscall(self, state, inst, index):
        """Dispatch a raw LLIL_SYSCALL via the SimOS syscall tables.

        BN emits LLIL_SYSCALL for binaries that issue the ``syscall`` /
        ``int 0x80`` instruction directly (stripped/statically-linked-no-libc
        targets).  This visitor reads the syscall number from the arch's
        dedicated register (e.g. ``rax`` on x86-64, ``x8`` on aarch64),
        maps it via the per-arch table in ``symbex.simos``, and routes
        ``read``/``write`` to the same Posix-backed SimProcedures used by the
        libc-call path, so raw-syscall I/O reuses the symbolic-stdin/fd
        machinery.

        If the syscall number is symbolic / unknown, or the arch is
        unrecognised, falls through with a debug log rather than crashing.
        """
        from ragnar_analysis_framework.symbex.simos import dispatch_syscall
        handled = dispatch_syscall(state, self.registry)
        if not handled:
            _log_debug(
                f"LLILAdapter.visit_llil_syscall: unhandled syscall at "
                f"index {index} — falling through"
            )
        # If the exit syscall was dispatched, signal a return so the engine
        # terminates this path cleanly.
        try:
            if state.globals.get("_exited"):
                return StepResult(is_return=True)
        except AttributeError:
            pass
        return StepResult()

    def visit_llil_ret(self, state, inst, index):
        dest = getattr(inst, "dest", None)
        return self._return_to(state, None if dest is None else self._eval(state, dest))

    def visit_llil_noret(self, state, inst, index):
        return StepResult(is_return=True)

    def visit_llil_push(self, state, inst, index):
        # Real stack push: decrement the stack pointer by the operand size and
        # store the operand at the new [rsp].  Without this, a callee's
        # `push rbp` prologue is lost and `pop rbp` later reads undef —
        # corrupting the frame pointer across LLIL inter-procedural descent.
        #
        # The push/pop pair is symmetric, so a
        # register-preserving callee (`push rbp; …; pop rbp; ret`) round-trips
        # rbp AND leaves rsp net-zero.  The call's own return address is pushed
        # by `_save_return_address`, because BN does not show that push.
        sp_name = self._sp_reg_name(state)
        if sp_name is None:
            _log_debug("LLILAdapter: LLIL_PUSH skipped (no stack-pointer reg)")
            return StepResult()
        ptr = self._ptr_size(state)
        value = self._eval(state, inst.operands[0])
        if value is None:
            _log_warn(
                "LLILAdapter.visit_llil_push: operand evaluated to None; "
                "skipping push"
            )
            return StepResult()
        sp = state.get_reg(sp_name)
        size = inst.size or ptr
        new_sp = state.domain.sub(sp, state.domain.const(size, ptr), ptr)
        state.set_reg(sp_name, new_sp, write_size=ptr)
        # Concretize the new SP so the store lands on a concrete byte-map key
        # (symbolic SP can't index the memory model).  A genuinely-symbolic SP
        # is rare; when it happens we skip the store rather than crash.
        addr = state.domain.try_concretize(new_sp)
        if addr is None:
            _log_debug(
                "LLILAdapter.visit_llil_push: symbolic stack pointer; "
                "decremented SP but skipping store"
            )
            return StepResult()
        state.store(addr, value, size)
        return StepResult()

    def visit_llil_pop(self, state, inst, index):
        # Real stack pop: load the value at [rsp] and increment the stack
        # pointer by the operand size.  The rsp increment MUST happen in
        # BOTH contexts — POP appears as a value-producing sub-expression
        # (`rbp = pop`, index == -1, where _eval expects the popped value
        # back) AND as a top-level effect.  Symmetric with visit_llil_push.
        sp_name = self._sp_reg_name(state)
        if sp_name is None:
            _log_debug("LLILAdapter: LLIL_POP skipped (no stack-pointer reg)")
            if index == -1:
                return state.domain.undef(getattr(inst, "size", 0))
            return StepResult()
        ptr = self._ptr_size(state)
        size = getattr(inst, "size", 0) or ptr
        sp = state.get_reg(sp_name)
        # Advance SP by the operand size regardless of whether we can read the
        # slot.  This MUST mirror visit_llil_push (which decrements SP even on a
        # symbolic SP, before the concretize check) so a push/pop pair stays
        # symmetric (net-zero SP delta) — otherwise a symbolic-SP round-trip
        # would leave SP too low and silently corrupt stack depth.
        new_sp = state.domain.add(sp, state.domain.const(size, ptr), ptr)
        state.set_reg(sp_name, new_sp, write_size=ptr)
        addr = state.domain.try_concretize(sp)
        if addr is None:
            _log_debug(
                "LLILAdapter.visit_llil_pop: symbolic stack pointer; "
                "advanced SP but returning undef (no load)"
            )
            if index == -1:
                return state.domain.undef(size)
            return StepResult()
        value = state.load(addr, size)
        if index == -1:
            return value
        return StepResult()

    # ------------------------------------------------------------------
    # Stack-pointer helpers (used by PUSH / POP)
    # ------------------------------------------------------------------
    def _ptr_size(self, state) -> int:
        """Pointer width in bytes from ``bv.arch.address_size`` (default 8)."""
        arch = getattr(state.bv, "arch", None)
        size = getattr(arch, "address_size", None)
        return int(size) if size else 8

    def _sp_reg_name(self, state):
        """Return the stack-pointer register name, or ``None`` if unknown.

        Prefers BN's ``arch.stack_pointer`` (the architecture's own SP name)
        so this works on any target BN supports without a hardcoded table.
        Falls back to ``rsp``/``sp`` only if that BN field is absent.  Returns
        ``None`` when no SP register can be determined (e.g. a minimal test
        fake) so PUSH/POP degrade to a safe no-op rather than crashing.
        """
        arch = getattr(state.bv, "arch", None)
        sp = getattr(arch, "stack_pointer", None)
        if isinstance(sp, str) and sp:
            return sp
        regs = getattr(arch, "regs", None)
        if regs is not None:
            for candidate in ("rsp", "sp"):
                try:
                    if candidate in regs:
                        return candidate
                except TypeError:
                    pass
        return None


# ----------------------------------------------------------------------
# Register width propagation
# ----------------------------------------------------------------------
# The propagation routines were moved to ``core/il_adapter/_regwidth.py`` so
# ``core/state.py`` can call them from ``State.set_reg`` — centralising width
# propagation across ALL register writes (the SET_REG visitor, the
# return-value write in ``procedures.py``, and ``CallingConvention.set_arg``).
# They are re-exported here for any code that still imports
# ``_propagate_register_write`` (and friends) from ``...il_adapter.llil`` —
# e.g. ``tests/unit/test_symbolic_regprop.py`` and the symbolic-clamp tests.
from ragnar_analysis_framework.core.il_adapter._regwidth import (  # noqa: E402,F401
    _maybe_symbolic_value,
    _propagate_register_write,
    _propagate_register_write_symbolic,
)

__all__ = ["LLILAdapter"]
