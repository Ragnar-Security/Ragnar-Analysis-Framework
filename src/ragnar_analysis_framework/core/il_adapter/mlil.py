"""Binary Ninja MLIL adapter for the analysis Engine.

This module implements `ILAdapter[V]` for Binary Ninja's Medium Level
IL. MLIL is meaningfully simpler than LLIL for our purposes:

* **Variables, not registers.** MLIL operates on `Variable` objects
  (`var_4`, `arg1`, `rax`, ...). We use each variable's `.name` as the
  key into `state.regs` — conceptually they're the same dict[str, V],
  and reusing it keeps `State` domain-agnostic without sprouting a
  parallel `vars` map.
* **No partial-register writes.** MLIL hides x86-64 / aarch64
  sub-register propagation; `MLIL_SET_VAR` just writes one variable.
  That's why `MLILAdapter` has no analogue of LLIL's
  `_propagate_register_write`.
* **No PUSH / POP.** Stack manipulation is implicit in variable
  allocation.

Where a variable lives
----------------------

A variable is one entry in the current frame's variable map.  The exception is
a function that takes the address of a stack variable: there, every stack
variable lives in memory at its stack offset, so that pointers and variables
see the same bytes.

A variable that is read before it is written holds what the caller left in its
register or stack slot.  This is how parameters get their values.

Calls
-----

By default a call to a function without a summary has no effect, and the run
records it in ``skipped_calls``.  With ``enter_calls=True`` the adapter passes
the arguments and runs the callee.  This is only as good as the prototypes that
Binary Ninja recovered: a call that supplies fewer arguments than the callee
takes is skipped and recorded.

Shared machinery (step / _eval dispatch, logging, `_binop`) lives in
`_visitor_base._VisitorAdapter`. This module only owns the
MLIL-specific `visit_mlil_*` methods.

MLIL SSA form (`MLIL_VAR_SSA`, `MLIL_SET_VAR_SSA`, etc.) is out of
scope here — we operate on the non-SSA MLIL form which is what
`function.medium_level_il` returns by default. Adding SSA support
would mostly involve recognising the SSA opcodes and mapping
`SSAVariable` keys through `(variable, version)` tuples in `state.regs`.

Import-time policy: this module must remain importable without
`binaryninja`. All BN types are kept behind `TYPE_CHECKING`; logging
goes through lazy shims inherited from `_visitor_base`.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

from ragnar_analysis_framework.core.arch import (
    endianness_of,
    entry_registers,
    initial_stack_pointer,
    pushes_return_address,
    resolve_call_abi,
)
from ragnar_analysis_framework.core.domain.base import V
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter._visitor_base import (
    _VisitorAdapter,
    _as_int,
    _get_function_at,
    _log_debug,
    _log_warn,
)
from ragnar_analysis_framework.core.procedures import (
    ProcedureRegistry,
    apply_summary_if_any,
    callee_name,
    default_registry,
)


# Key of the frame base among a frame's variables.  No BN name looks like this.
FRAME_BASE = "<frame base>"
# BN states the size of wide constants inconsistently; no register is wider.
_WIDEST = 64


def _width_of(variable: Any, default: int = 1) -> int:
    """Size of a BN variable in bytes, or ``default`` if BN gives it no type."""
    return int(getattr(variable.type, "width", 0)) or default


def _field_address(base: Any, offset: int) -> Any:
    """The expression ``base + offset``, in the shape of BN's instructions."""
    constant = SimpleNamespace(
        operation=SimpleNamespace(name="MLIL_CONST"), constant=offset, size=base.size
    )
    return SimpleNamespace(
        operation=SimpleNamespace(name="MLIL_ADD"), operands=[base, constant], size=base.size
    )


def _pointer_size(state: Any) -> int:
    return int(getattr(state.bv.arch, "address_size", 8))


def _on_stack(variable: Any) -> bool:
    return variable.source_type.name == "StackVariableSourceType"


def _stack_offset(variable: Any) -> int:
    # On 64-bit PowerPC, BN computes stack offsets with 32 bits and does not
    # extend the sign.
    offset = int(variable.storage)
    return offset - (1 << 32) if (1 << 31) <= offset < (1 << 32) else offset


def _stack_variables(il_function: Any) -> list[Any]:
    source = getattr(il_function, "source_function", None)
    return list(getattr(source, "stack_layout", None) or ())


def _frame_offsets(il_function: Any) -> list[int]:
    return [_stack_offset(variable) for variable in _stack_variables(il_function)]


def _offsets_in_memory(il_function: Any) -> dict[str, int]:
    """Stack offsets by variable name, or nothing if no variable needs an address."""
    variables = _stack_variables(il_function)
    if not getattr(il_function, "aliased_vars", None) and all(
        int(variable.storage) < (1 << 31) for variable in variables
    ):
        return {}
    return {variable.name: _stack_offset(variable) for variable in variables}


def _is_condition(inst: Any) -> bool:
    """True for an expression whose value is a flag, whatever size BN gives it."""
    op = inst.operation.name
    if op == "MLIL_VAR":
        return inst.size == 0
    return op.startswith("MLIL_CMP_") or op in ("MLIL_TEST_BIT", "MLIL_ADD_OVERFLOW")


class MLILAdapter(_VisitorAdapter[V]):
    """MLIL visitor that satisfies the Engine's `ILAdapter[V]` Protocol.

    Stateless apart from the implicit visitor table (`getattr` over
    `visit_mlil_<op>`). One instance can serve many engine runs.

    Compared to `LLILAdapter`, this class omits register width
    propagation (MLIL doesn't expose sub-register semantics) and
    explicit stack opcodes (MLIL has none).

    Like `LLILAdapter`, this class holds a `ProcedureRegistry` that
    `visit_mlil_call` consults to intercept known library calls before
    the engine pushes a frame and recurses. See `core/procedures.py`
    for the summary model.
    """

    _visit_prefix = "mlil"

    def __init__(
        self, registry: Optional[ProcedureRegistry] = None, *, enter_calls: bool = False
    ) -> None:
        super().__init__()
        self.enter_calls = enter_calls
        # Stack offsets of the variables that live in memory, for each function.
        self._stack_offsets: dict[int, dict[str, int]] = {}
        self.registry: ProcedureRegistry = (
            registry if registry is not None else default_registry()
        )

    # ------------------------------------------------------------------
    # Constants
    # ------------------------------------------------------------------
    def visit_mlil_const(self, state, inst, index):
        # BN gives flag constants a size of zero; flags are one-byte values.
        return state.domain.const(inst.constant, inst.size or 1)

    def visit_mlil_const_data(self, state, inst, index):
        data = inst.constant_data
        return state.domain.const(data.value, min(inst.size, _WIDEST))

    def visit_mlil_const_ptr(self, state, inst, index):
        return state.domain.const_ptr(inst.constant, inst.size)

    # ------------------------------------------------------------------
    # Variable / memory reads
    # ------------------------------------------------------------------
    def visit_mlil_var(self, state, inst, index):
        # `inst.src` is a BN `Variable`; `.name` is the stable string.
        # MLIL variable names (var_14, rax_1, arg1, ...) are PER-FUNCTION
        # and reused across callees, so `_read_variable` keys them by the
        # current call frame's `var_scope` — NOT the bare-name `get_reg`
        # (which is reserved for LLIL physical registers and the
        # procedure-summary ABI tables).  This is what stops a callee's
        # `var_14` from clobbering the caller's `var_14` across a call.
        return self._read_variable(state, inst.src, getattr(inst, "size", 0))

    def visit_mlil_var_split(self, state, inst, index):
        # `edx:eax`.  `inst.size` is the size of one half.
        high = self._read_variable(state, inst.high, inst.size)
        low = self._read_variable(state, inst.low, inst.size)
        return self._join_halves(state, high, low, inst.size)

    def visit_mlil_var_field(self, state, inst, index):
        variable, size = inst.src, inst.size
        address = self._variable_address(state, variable)
        if address is not None:
            return state.load(address + inst.offset, size)
        # BN's recovered type can be too small for a field that the code uses.
        width = max(_width_of(variable), inst.offset + size)
        value = self._read_variable(state, variable, width)
        shift = state.domain.const(
            self._field_shift(state, variable, inst.offset, size, width), width
        )
        return state.domain.zext(state.domain.lshr(value, shift, width), width, size)

    def visit_mlil_address_of(self, state, inst, index):
        address = self._variable_address(state, inst.src)
        if address is None:
            self._note_unimplemented("MLIL_ADDRESS_OF")
            return None
        return state.domain.const_ptr(address, _pointer_size(state))

    def visit_mlil_address_of_field(self, state, inst, index):
        address = self._variable_address(state, inst.src)
        if address is None:
            self._note_unimplemented("MLIL_ADDRESS_OF_FIELD")
            return None
        return state.domain.const_ptr(address + inst.offset, _pointer_size(state))

    # ------------------------------------------------------------------
    # Variable storage — see "Where a variable lives" in the module docstring
    # ------------------------------------------------------------------
    def _read_variable(self, state, variable, size):
        address = self._variable_address(state, variable)
        if address is not None:
            return state.load(address, size)
        key = state._scoped_key(variable.name)
        value = state.regs.get(key)
        if value is None:
            value = state.regs[key] = self._entry_value(state, variable, size)
        return value

    def _write_variable(self, state, variable, value, size):
        address = self._variable_address(state, variable)
        if address is not None:
            state.store(address, value, size)
        else:
            state.set_scoped_reg(variable.name, value)

    def _variable_address(self, state, variable):
        """Address of a variable that lives in memory, or ``None``."""
        function = state.curr_function
        offsets = self._stack_offsets.get(id(function))
        if offsets is None:
            offsets = self._stack_offsets[id(function)] = _offsets_in_memory(function)
        if not offsets:
            return None
        offset = offsets.get(variable.name)
        return None if offset is None else self._frame_base(state) + offset

    def _frame_base(self, state):
        """Stack pointer when the current function was entered."""
        base = state.regs.get((state.var_scope, FRAME_BASE))
        if base is None:
            name = resolve_call_abi(state).sp_reg
            base = None if name is None else state.regs.get(name)
        address = None if base is None else state.domain.try_concretize(base)
        return initial_stack_pointer(state) if address is None else address

    def _entry_value(self, state, variable, size):
        """What the caller left in the register or stack slot of ``variable``."""
        kind = getattr(getattr(variable, "source_type", None), "name", None)
        size = size or 1
        if kind == "StackVariableSourceType":
            return state.load(self._frame_base(state) + _stack_offset(variable), size)
        if kind == "RegisterVariableSourceType":
            name = state.bv.arch.get_reg_name(variable.storage)
            if name in state.regs:
                return state.domain.zext(state.regs[name], size, size)
        return state.get_scoped_reg(variable.name) if kind is None else state.domain.undef(size)

    def _field_shift(self, state, variable, offset, size, width):
        """Bits below a field of a variable that is not in memory.

        BN counts the offset of a stack variable's field in memory order, and
        the offset of a register's field from the least significant byte.
        """
        kind = getattr(getattr(variable, "source_type", None), "name", None)
        if kind == "StackVariableSourceType" and endianness_of(state) == "big":
            return (width - offset - size) * 8
        return offset * 8

    def visit_mlil_load(self, state, inst, index):
        # NOTE: under SymbolicDomain / symbex, `_SymbexAdapter._install_load_intercepts`
        # replaces this bound method on the adapter *instance* at construction time
        # to route symbolic addresses through the strategy layer instead of returning
        # undef.  This method is called only for concrete addresses in that context.
        addr = self._eval(state, inst.src)
        if addr is None:
            _log_warn("MLILAdapter.visit_mlil_load: address eval returned None")
            return state.domain.undef(inst.size)
        # `State.memory` is keyed by plain int. Concretize the (possibly
        # domain-typed) address first; a genuinely-symbolic address
        # returns undef so the path keeps progressing (mirrors LLIL).
        concrete_addr = state.domain.try_concretize(addr)
        if concrete_addr is None:
            _log_debug(
                f"MLILAdapter.visit_mlil_load: symbolic address at index "
                f"{index}; returning undef({inst.size})"
            )
            return state.domain.undef(inst.size)
        return state.load(concrete_addr, inst.size)

    def visit_mlil_load_struct(self, state, inst, index):
        # A load through a structure pointer: `record->total`.
        address = _field_address(inst.src, inst.offset)
        return self.visit_mlil_load(state, SimpleNamespace(src=address, size=inst.size), index)

    # ------------------------------------------------------------------
    # Arithmetic / bitwise — MLIL exposes ADD/SUB/AND/OR/XOR/MUL natively.
    # ------------------------------------------------------------------
    def visit_mlil_add(self, state, inst, index):
        return self._binop(state, inst, "add")

    def visit_mlil_sub(self, state, inst, index):
        return self._binop(state, inst, "sub")

    def visit_mlil_and(self, state, inst, index):
        return self._binop(state, inst, "and_")

    def visit_mlil_or(self, state, inst, index):
        return self._binop(state, inst, "or_")

    def visit_mlil_xor(self, state, inst, index):
        return self._binop(state, inst, "xor")

    def visit_mlil_mul(self, state, inst, index):
        return self._binop(state, inst, "mul")

    # Shifts.
    def visit_mlil_lsl(self, state, inst, index):
        return self._shift(state, inst, "shl")

    def visit_mlil_lsr(self, state, inst, index):
        return self._shift(state, inst, "lshr")

    def visit_mlil_asr(self, state, inst, index):
        return self._shift(state, inst, "ashr")

    # Division / remainder.
    def visit_mlil_divu(self, state, inst, index):
        return self._binop(state, inst, "divu")

    def visit_mlil_divs(self, state, inst, index):
        return self._signed_binop(state, inst, "divs")

    def visit_mlil_modu(self, state, inst, index):
        return self._binop(state, inst, "modu")

    def visit_mlil_mods(self, state, inst, index):
        return self._signed_binop(state, inst, "mods")

    # Unary.
    def visit_mlil_neg(self, state, inst, index):
        operand = self._eval(state, inst.operands[0])
        if operand is None:
            return None
        return state.domain.neg(operand, inst.size)

    def visit_mlil_not(self, state, inst, index):
        operand = self._eval(state, inst.operands[0])
        if operand is None:
            return None
        if inst.size == 0 or _is_condition(inst.operands[0]):
            # NOT of a flag is Boolean: a bitwise NOT of 1 would still be true.
            return state.domain.cmp_eq(operand, state.domain.const(0, 1), 1)
        return state.domain.not_(operand, inst.size)

    # Operations that LLIL and MLIL share.
    visit_mlil_adc = _VisitorAdapter._add_with_carry
    visit_mlil_sbb = _VisitorAdapter._subtract_with_borrow
    visit_mlil_rol = _VisitorAdapter._rotate_left
    visit_mlil_ror = _VisitorAdapter._rotate_right
    visit_mlil_bswap = _VisitorAdapter._byte_swap
    visit_mlil_clz = _VisitorAdapter._count_leading_zeros
    visit_mlil_ctz = _VisitorAdapter._count_trailing_zeros
    visit_mlil_popcnt = _VisitorAdapter._count_ones
    visit_mlil_rbit = _VisitorAdapter._reverse_bits
    visit_mlil_bool_to_int = _VisitorAdapter._bool_to_int
    visit_mlil_test_bit = _VisitorAdapter._test_bit
    visit_mlil_add_overflow = _VisitorAdapter._add_overflow
    visit_mlil_mulu_dp = _VisitorAdapter._multiply_unsigned
    visit_mlil_muls_dp = _VisitorAdapter._multiply_signed
    visit_mlil_divu_dp = _VisitorAdapter._divide_unsigned
    visit_mlil_divs_dp = _VisitorAdapter._divide_signed
    visit_mlil_modu_dp = _VisitorAdapter._remainder_unsigned
    visit_mlil_mods_dp = _VisitorAdapter._remainder_signed
    visit_mlil_jump_to = _VisitorAdapter._jump_to

    # Width conversions. BN gives the source-width via `inst.src.size`
    # and the destination width via `inst.size`.
    def visit_mlil_sx(self, state, inst, index):
        operand = self._eval(state, inst.src)
        if operand is None:
            return None
        return state.domain.sext(operand, inst.src.size, inst.size)

    def visit_mlil_zx(self, state, inst, index):
        operand = self._eval(state, inst.src)
        if operand is None:
            return None
        return state.domain.zext(operand, inst.src.size, inst.size)

    # `zext` to a narrower width truncates in every domain.
    visit_mlil_low_part = visit_mlil_zx

    # ------------------------------------------------------------------
    # Comparisons
    # ------------------------------------------------------------------
    def visit_mlil_cmp_e(self, state, inst, index):
        return self._binop(state, inst, "cmp_eq")

    def visit_mlil_cmp_ne(self, state, inst, index):
        # Anti-regression: keep CMP_NE routed to the domain's real
        # cmp_ne rather than negating cmp_eq, matching the LLIL fix.
        return self._binop(state, inst, "cmp_ne")

    def visit_mlil_cmp_slt(self, state, inst, index):
        return self._signed_binop(state, inst, "cmp_slt")

    def visit_mlil_cmp_sle(self, state, inst, index):
        return self._signed_binop(state, inst, "cmp_sle")

    def visit_mlil_cmp_sgt(self, state, inst, index):
        return self._signed_binop(state, inst, "cmp_sgt")

    def visit_mlil_cmp_sge(self, state, inst, index):
        return self._signed_binop(state, inst, "cmp_sge")

    def visit_mlil_cmp_ult(self, state, inst, index):
        return self._binop(state, inst, "cmp_ult")

    def visit_mlil_cmp_ule(self, state, inst, index):
        return self._binop(state, inst, "cmp_ule")

    def visit_mlil_cmp_ugt(self, state, inst, index):
        return self._binop(state, inst, "cmp_ugt")

    def visit_mlil_cmp_uge(self, state, inst, index):
        return self._binop(state, inst, "cmp_uge")

    # ------------------------------------------------------------------
    # Effects — variable / memory writes, control flow
    # ------------------------------------------------------------------
    def visit_mlil_set_var(self, state, inst, index):
        value = self._eval(state, inst.src)
        if value is None:
            # Match the LLIL adapter's guard: skip the write when the
            # right-hand side was an unimplemented opcode.
            _log_warn(
                f"MLILAdapter.visit_mlil_set_var: skipping write to "
                f"{inst.dest.name} (rhs evaluated to None)"
            )
            return StepResult()
        # MLIL hides sub-register propagation, so a plain (scoped) write is
        # all we need — no _propagate_register_write call here.  Frame-scoped
        # so a callee's write to `var_14`/`rax_1` cannot clobber the caller's.
        self._write_variable(state, inst.dest, value, getattr(inst, "size", 0))
        return StepResult()

    def visit_mlil_set_var_field(self, state, inst, index):
        value = self._eval(state, inst.src)
        if value is None:
            return StepResult()
        variable, size = inst.dest, inst.size
        address = self._variable_address(state, variable)
        if address is not None:
            state.store(address + inst.offset, value, size)
            return StepResult()
        domain, width = state.domain, max(_width_of(variable), inst.offset + size)
        shift = self._field_shift(state, variable, inst.offset, size, width)
        hole = ((1 << (width * 8)) - 1) ^ (((1 << (size * 8)) - 1) << shift)
        rest = domain.and_(
            self._read_variable(state, variable, width), domain.const(hole, width), width
        )
        field = domain.shl(domain.zext(value, size, width), domain.const(shift, width), width)
        self._write_variable(state, variable, domain.or_(rest, field, width), width)
        return StepResult()

    def visit_mlil_set_var_split(self, state, inst, index):
        value = self._eval(state, inst.src)
        if value is None:
            return StepResult()
        high, low = self._split_halves(state, value, inst.size)
        self._write_variable(state, inst.high, high, inst.size)
        self._write_variable(state, inst.low, low, inst.size)
        return StepResult()

    def visit_mlil_force_ver(self, state, inst, index):
        # BN splits a register into several variables, and this keeps the parts
        # that the next partial write does not touch.
        size = _width_of(inst.dest, _pointer_size(state))
        self._write_variable(state, inst.dest, self._read_variable(state, inst.src, size), size)
        return StepResult()

    def visit_mlil_nop(self, state, inst, index):
        return StepResult()

    # An assertion tells BN's analysis about a value.  It has no effect.
    visit_mlil_assert = visit_mlil_nop

    def visit_mlil_intrinsic(self, state, inst, index):
        # Without a model, the outputs must not keep their old values.
        result = self._run_intrinsic(state, inst)
        for position, output in enumerate(inst.output):
            size = _width_of(output)
            value = state.domain.undef(size)
            if position == 0 and result is not None:
                value = state.domain.zext(result, min(size, 4), size)
            self._write_variable(state, output, value, size)
        return StepResult()

    def visit_mlil_store(self, state, inst, index):
        addr = self._eval(state, inst.dest)
        value = self._eval(state, inst.src)
        if addr is None or value is None:
            _log_warn(
                "MLILAdapter.visit_mlil_store: skipping store (operand "
                "evaluated to None)"
            )
            return StepResult()
        # Concretize the (possibly domain-typed) address before indexing
        # `State.memory`; a genuinely-symbolic address no-ops the store
        # (mirrors LLIL and the symbolic-value store no-op contract).
        concrete_addr = state.domain.try_concretize(addr)
        if concrete_addr is None:
            _log_debug(
                f"MLILAdapter.visit_mlil_store: symbolic address at index "
                f"{index}; skipping store (no-op)"
            )
            return StepResult()
        state.store(concrete_addr, value, inst.size)
        return StepResult()

    def visit_mlil_store_struct(self, state, inst, index):
        address = self._eval(state, _field_address(inst.dest, inst.offset))
        value = self._eval(state, inst.src)
        concrete = None if address is None else state.domain.try_concretize(address)
        if concrete is None or value is None:
            self._note_unimplemented("MLIL_STORE_STRUCT without a known address")
        else:
            state.store(concrete, value, inst.size)
        return StepResult()

    def visit_mlil_goto(self, state, inst, index):
        # `inst.dest` is the int target IL index. Same engine contract
        # as LLIL — Engine assigns `curr_index = next_index` directly.
        return StepResult(next_index=inst.dest)

    def visit_mlil_if(self, state, inst, index):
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
            # Undecidable — symbolic engine would fork. Concrete engine
            # picks True branch and warns, matching LLILAdapter.
            _log_warn(
                f"MLILAdapter.visit_mlil_if: undecidable branch at "
                f"index {index}; taking True edge"
            )
            target = inst.true
        return StepResult(next_index=target)

    def visit_mlil_call(self, state, inst, index):
        callee_il = self._call(state, inst, index)
        return StepResult() if callee_il is None else StepResult(call_target=callee_il)

    visit_mlil_call_untyped = visit_mlil_call

    def visit_mlil_tailcall(self, state, inst, index):
        # The callee replaces this function, so its return value goes straight
        # to the caller of this function.
        callee_il = self._call(state, inst, index)
        if callee_il is not None:
            return StepResult(call_target=callee_il, is_tail_call=True)
        self._return_to_caller(state, self._returned_values(state))
        return StepResult(is_return=True)

    def _call(self, state, inst, index):
        """Apply the callee's summary, or return its MLIL if it is to be entered.

        ``None`` means that the call is finished.
        """
        target = self._eval(state, inst.dest)
        # _get_function_at runs try_concretize unconditionally so a
        # SymbolicValue wrapping a concrete BitVecVal resolves correctly
        # for summary lookup at MLIL too.
        callee = None if target is None else _get_function_at(state, target)
        if callee is None:
            where = "nothing" if target is None else f"{_as_int(target):#x}"
            _log_warn(
                f"MLILAdapter: call at index {index} resolves to {where}, which is "
                f"not a function; it has no effect"
            )
        elif self._summarize(state, inst, callee):
            return None
        elif self.enter_calls:
            callee_il = getattr(callee, "medium_level_il", None)
            if callee_il is not None and self._pass_arguments(state, inst, callee):
                return callee_il
        self._note_skipped_call(state, target, callee)
        return None

    def _summarize(self, state, inst, callee):
        """Apply the callee's summary, if it has one.

        A summary reads its arguments from the registers and the stack, and
        leaves its result in the return register.  MLIL has variables instead,
        so copy the arguments in and the result out.
        """
        name = callee_name(callee)
        if name is None or self.registry.lookup(name) is None:
            return False
        params = getattr(inst, "params", None) or ()
        outputs = getattr(inst, "output", None) or ()
        if not params and not outputs:
            return apply_summary_if_any(state, callee, self.registry)

        abi = resolve_call_abi(state, callee)
        values = [self._eval(state, param) for param in params]
        saved_sp = None if abi.sp_reg is None else state.regs.get(abi.sp_reg)
        if len(values) > len(abi.arg_regs) and abi.sp_reg is not None:
            sp = self._outgoing_area(state, len(values) * abi.ptr_size + abi.shadow_space)
            state.set_reg(abi.sp_reg, state.domain.const_ptr(sp, abi.ptr_size))
            for index, value in enumerate(values[len(abi.arg_regs):]):
                if value is not None:
                    state.store(abi.stack_arg_addr(index, sp), value, abi.ptr_size)
        for register, value, param in zip(abi.arg_regs, values, params):
            if value is not None:
                size = param.size or abi.ptr_size
                state.set_reg(register, state.domain.zext(value, size, abi.ptr_size))
        if abi.ret_reg is not None:
            state.regs.pop(abi.ret_reg, None)
        apply_summary_if_any(state, callee, self.registry)
        if saved_sp is not None:
            state.set_reg(abi.sp_reg, saved_sp)
        for position, output in enumerate(outputs):
            size = _width_of(output)
            result = state.regs.get(abi.ret_reg) if position == 0 else None
            value = (
                state.domain.undef(size) if result is None
                else state.domain.zext(result, size, size)
            )
            self._write_variable(state, output, value, size)
        return True

    def _outgoing_area(self, state, size):
        """Aligned address for ``size`` bytes below the variables of this function."""
        lowest = min(_frame_offsets(state.curr_function), default=0)
        return (self._frame_base(state) + min(lowest, 0) - size - 128) & ~15

    def _pass_arguments(self, state, inst, callee):
        """Put the arguments where the callee's parameters expect them.

        Returns ``False`` if BN did not recover an argument for a parameter.
        """
        abi = resolve_call_abi(state, callee)
        parameters = list(callee.parameter_vars)
        values = [self._eval(state, param) for param in inst.params]
        if any(value is None for value in values):
            return False
        names = [
            state.bv.arch.get_reg_name(variable.storage)
            if variable.source_type.name == "RegisterVariableSourceType" else None
            for variable in parameters
        ]
        for name in names[len(values):]:
            # The registers that hold the address of the callee are not real
            # parameters, and they are set below.
            if name is None or name in abi.arg_regs:
                return False
        # Leave room for the variables of this function.  A callee's frame
        # starts below them, aligned as the ABI requires.
        pushed = abi.ptr_size if pushes_return_address(state) else 0
        room = max((_stack_offset(v) + 8 for v in parameters if _on_stack(v)), default=0)
        base = self._outgoing_area(state, max(room, 0)) - pushed
        for variable, name, value in zip(parameters, names, values):
            size = _width_of(variable)
            if name is not None:
                state.set_reg(name, state.domain.zext(value, size, abi.ptr_size))
            else:
                state.store(base + _stack_offset(variable), value, size)
        for name, address in entry_registers(state, callee).items():
            state.set_reg(name, state.domain.const_ptr(address, abi.ptr_size))
        # The callee gets the next variable scope.
        state.regs[(state._var_scope_counter + 1, FRAME_BASE)] = state.domain.const_ptr(
            base, abi.ptr_size
        )
        return True

    def _returned_values(self, state):
        """The return registers as a summary left them."""
        abi = resolve_call_abi(state)
        return [] if abi.ret_reg is None else [state.get_reg(abi.ret_reg)]

    def _return_to_caller(self, state, values):
        """Assign ``values`` to the output variables of the call that is ending."""
        if not self.enter_calls or not state.call_stack:
            return
        frame = state.call_stack[-1]
        call = frame.function[frame.return_index - 1]
        for position, output in enumerate(call.output):
            size = _width_of(output)
            if position < len(values):
                value = state.domain.zext(values[position], size, size)
            else:
                value = state.domain.undef(size)
                self._note_unimplemented("MLIL_RET without a value that the caller uses")
            state.regs[(frame.var_scope, output.name)] = value

    def visit_mlil_syscall(self, state, inst, index):
        """Dispatch a raw MLIL_SYSCALL via the SimOS syscall tables.

        Mirrors ``LLILAdapter.visit_llil_syscall`` exactly — reads the
        syscall number from the arch's dedicated register and routes through
        ``dispatch_syscall`` to the Posix-backed SimProcedures in
        ``symbex.simos``.  MLIL and LLIL share the same syscall ABI, so
        the dispatch logic is identical; only the opcode name differs.
        """
        from ragnar_analysis_framework.symbex.simos import dispatch_syscall
        handled = dispatch_syscall(state, self.registry)
        if not handled:
            _log_debug(
                f"MLILAdapter.visit_mlil_syscall: unhandled syscall at "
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

    def visit_mlil_ret(self, state, inst, index):
        values = []
        for source in getattr(inst, "src", None) or ():
            value = self._eval(state, source)
            values.append(state.domain.undef(source.size or 1) if value is None else value)
        self._return_to_caller(state, values)
        ret_reg = resolve_call_abi(state).ret_reg
        if ret_reg is not None:
            if values:
                state.set_reg(ret_reg, values[0])
            else:
                # BN found no return value.  Do not leave the register with
                # an argument, which would look like one.
                state.regs.pop(ret_reg, None)
        return StepResult(is_return=True)

    def visit_mlil_noret(self, state, inst, index):
        return StepResult(is_return=True)


__all__ = ["FRAME_BASE", "MLILAdapter"]
