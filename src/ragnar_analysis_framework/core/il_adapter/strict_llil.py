"""Fail-closed LLIL semantics for bounded function analysis and concrete replay."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from ragnar_analysis_framework.core.arch import (
    ENTRY_RETURN_ADDRESS, pushes_return_address, return_address,
)
from ragnar_analysis_framework.core.domain.base import V
from ragnar_analysis_framework.core.engine import StepResult
from ragnar_analysis_framework.core.il_adapter.llil import LLILAdapter, _address_of
from ragnar_analysis_framework.core.procedures import callee_name

if TYPE_CHECKING:
    from ragnar_analysis_framework.core.procedures import ProcedureRegistry
    from ragnar_analysis_framework.core.state import State


class UnsupportedILError(Exception):
    """The current LLIL statement or operand cannot be executed in strict mode."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


_COMPARISONS = frozenset({
    "LLIL_CMP_E", "LLIL_CMP_NE", "LLIL_CMP_SLT", "LLIL_CMP_SLE", "LLIL_CMP_SGT",
    "LLIL_CMP_SGE", "LLIL_CMP_ULT", "LLIL_CMP_ULE", "LLIL_CMP_UGT", "LLIL_CMP_UGE",
})
_VALUES = _COMPARISONS | {
    "LLIL_CONST", "LLIL_CONST_PTR", "LLIL_REG", "LLIL_LOAD", "LLIL_POP",
    "LLIL_ADD", "LLIL_SUB", "LLIL_MUL", "LLIL_AND", "LLIL_OR", "LLIL_XOR",
    "LLIL_SX", "LLIL_ZX", "LLIL_LOW_PART",
}
_EFFECTS = frozenset({
    "LLIL_NOP", "LLIL_SET_REG", "LLIL_STORE", "LLIL_PUSH", "LLIL_POP", "LLIL_GOTO",
    "LLIL_IF", "LLIL_CALL", "LLIL_TAILCALL", "LLIL_RET",
})
_SCALAR_WIDTHS = frozenset({1, 2, 4, 8})
_MISSING = object()


def _unsupported(message: str) -> UnsupportedILError:
    return UnsupportedILError("unsupported_il", message)


def _opcode(inst: Any) -> str:
    name = getattr(getattr(inst, "operation", None), "name", None)
    if not isinstance(name, str):
        raise _unsupported("Expected an LLIL instruction")
    return name


def _width(inst: Any) -> int:
    width = getattr(inst, "size", None)
    if type(width) is not int or width not in _SCALAR_WIDTHS:
        raise _unsupported(f"{_opcode(inst)} has unsupported byte width {width!r}")
    return width


def _value_width(inst: Any) -> int:
    # BN's comparison size describes the operands, not the boolean result.
    return 1 if _opcode(inst) in _COMPARISONS else _width(inst)


def _require_width(inst: Any, size: int) -> None:
    if _value_width(inst) != size:
        raise _unsupported(f"{_opcode(inst)} operand does not have the required width {size}")


def _operands(inst: Any, count: int) -> Any:
    operands = getattr(inst, "operands", ())
    if not isinstance(operands, (list, tuple)) or len(operands) != count:
        raise _unsupported(f"{_opcode(inst)} requires {count} operand(s)")
    return operands


class StrictLLILAdapter(LLILAdapter[V]):
    """Execute only audited LLIL operations; the caller owns forks and limits.

    Per-step metadata belongs to the most recent step, even when it raises.
    The optional address resolver must pin a single address before returning.
    """

    def __init__(
        self,
        registry: ProcedureRegistry | None = None,
        *,
        symbolic_branches: bool = False,
        resolve_address: Callable[[State[V], V], int] | None = None,
    ) -> None:
        super().__init__(registry)
        self._symbolic_branches = symbolic_branches
        self._resolve_address = resolve_address
        self._function_length = 0
        self.pending_fork: tuple[V, int, int] | None = None
        self.pending_constraints: list[Any] = []
        self.notices: list[tuple[str, str]] = []

    def step(self, state: State[V], il_function: Any, index: int) -> StepResult:
        self.pending_fork = None
        self.pending_constraints.clear()
        self.notices.clear()
        if not hasattr(type(il_function), "__len__") or not hasattr(type(il_function), "__getitem__"):
            raise _unsupported("Expected an indexable LLIL function")
        self._function_length = len(il_function)
        self._index(index, "Instruction")
        try:
            inst = il_function[index]
        except (IndexError, KeyError) as exc:
            raise _unsupported(f"LLIL instruction {index} is unavailable") from exc
        op = _opcode(inst)
        if op not in _EFFECTS:
            raise _unsupported(f"Unsupported LLIL statement {op}")
        return getattr(self, f"visit_{op.lower()}")(state, inst, index)

    def _index(self, index: Any, kind: str) -> int:
        if type(index) is not int or not 0 <= index < self._function_length:
            raise _unsupported(f"{kind} index {index!r} is outside the LLIL function")
        return index

    def _eval(self, state: State[V], instruction: Any) -> V:
        op = _opcode(instruction)
        if op not in _VALUES:
            raise _unsupported(f"Unsupported LLIL expression {op}")
        _width(instruction)
        if op in ("LLIL_CONST", "LLIL_CONST_PTR"):
            if type(getattr(instruction, "constant", None)) is not int:
                raise _unsupported(f"{op} requires an integer constant")
        value = getattr(self, f"visit_{op.lower()}")(state, instruction, -1)
        if value is None or isinstance(value, StepResult):
            raise TypeError(f"{op} did not produce a domain value")
        return value

    def _binop(self, state: State[V], inst: Any, op_name: str) -> V:
        lhs, rhs = _operands(inst, 2)
        size = _width(inst)
        _require_width(lhs, size)
        _require_width(rhs, size)
        return getattr(state.domain, op_name)(self._eval(state, lhs), self._eval(state, rhs), size)

    # Both operands must have the width of the operation, so their signs need no
    # separate treatment.
    _signed_binop = _binop
    _shift = _binop

    def _convert(self, state: State[V], inst: Any) -> V:
        src = getattr(inst, "src", None)
        from_size, to_size = _value_width(src), _width(inst)
        op = _opcode(inst)
        if op == "LLIL_LOW_PART":
            if to_size > from_size:
                raise _unsupported("LLIL_LOW_PART cannot widen its operand")
        elif from_size > to_size:
            raise _unsupported(f"{op} cannot narrow its operand")
        value = self._eval(state, src)
        if op == "LLIL_SX":
            return state.domain.sext(value, from_size, to_size)
        # The domain's zero extension also implements explicit low-bit truncation.
        return state.domain.zext(value, from_size, to_size)

    def visit_llil_sx(self, state, inst, index):
        return self._convert(state, inst)

    visit_llil_zx = visit_llil_sx
    visit_llil_low_part = visit_llil_sx

    def _register(self, state: State[V], reg: Any, size: int) -> tuple[str, Any]:
        name = getattr(reg, "name", None)
        if not isinstance(name, str) or not name:
            raise _unsupported("Expected an LLIL register operand")
        regs = getattr(getattr(state.bv, "arch", None), "regs", None)
        info = regs.get(name) if regs is not None else None
        if regs is not None and (info is None or getattr(info, "size", None) != size):
            raise _unsupported(f"Register {name!r} is not modeled at width {size}")
        return name, info

    def _read_register(self, state: State[V], name: str, size: int) -> V:
        if name in state.regs:
            return state.regs[name]
        self.notices.append(("undeclared_symbolic_read", f"Read of uninitialized register {name!r}"))
        return state.domain.undef(size)

    def visit_llil_reg(self, state, inst, index):
        name, _ = self._register(state, getattr(inst, "src", None), inst.size)
        return self._read_register(state, name, inst.size)

    def visit_llil_set_reg(self, state, inst, index):
        size = _width(inst)
        name, info = self._register(state, getattr(inst, "dest", None), size)
        src = getattr(inst, "src", None)
        _require_width(src, size)
        value = self._eval(state, src)
        if info is not None and name != info.full_width_reg:
            full = info.full_width_reg
            full_info = state.bv.arch.regs.get(full)
            full_size = getattr(full_info, "size", None)
            offset = getattr(info, "offset", None)
            if (full_size not in _SCALAR_WIDTHS or type(offset) is not int
                    or not 0 <= offset <= full_size - size):
                raise _unsupported(f"Register {name!r} has an unsupported alias layout")
            # Match the base adapter's overlap writer only when its implicit extension
            # agrees with the architecture's metadata.
            zero_extends = size * 2 == full_size and offset == 0
            extension = getattr(info, "extend", None)
            expected = "ZeroExtendToFullWidth" if zero_extends else "NoExtend"
            if extension is not None and getattr(extension, "name", None) != expected:
                raise _unsupported(f"Register {name!r} has an unsupported implicit extension")
            if extension is None and zero_extends and (size, full_size) != (4, 8):
                raise _unsupported(f"Register {name!r} has no audited implicit extension")
            if not zero_extends and full not in state.regs:
                # The overlap update reads the preserved bits, even though LLIL does not.
                state.regs[full] = self._read_register(state, full, full_size)
        state.set_reg(name, value, write_size=size)
        return StepResult()

    def _pointer_width(self, state: State[V], size: int) -> int:
        arch_size = getattr(getattr(state.bv, "arch", None), "address_size", size)
        if size != arch_size:
            raise _unsupported(f"Address operand width {size} does not match the architecture")
        return size

    def _memory_address(self, state: State[V], value: V, width: int, size: int) -> int:
        addr = state.domain.try_concretize(value)
        specialized = addr is None
        if specialized:
            if self._resolve_address is None:
                raise UnsupportedILError("underconstrained_pointer", "Symbolic LLIL memory address")
            addr = self._resolve_address(state, value)
        if type(addr) is not int:
            raise TypeError("LLIL address resolver or domain must produce an integer address")
        if not 0 <= addr <= (1 << (width * 8)) - size:
            raise _unsupported(f"Memory access at {addr:#x} overflows its address width")
        if specialized:
            self.notices.append(("address_specialized", f"Pinned LLIL memory address to {addr:#x}"))
        return addr

    def _address_operand(self, state: State[V], operand: Any, size: int) -> int:
        width = self._pointer_width(state, _value_width(operand))
        return self._memory_address(state, self._eval(state, operand), width, size)

    def _load(self, state: State[V], addr: int, size: int) -> V:
        value = state._load_mapped_value(addr, size, strict_image=True)
        if value is None:
            self.notices.append((
                "undeclared_symbolic_read", f"Read of unmapped memory at {addr:#x} ({size} bytes)",
            ))
            return state.domain.undef(size)
        return value

    def visit_llil_load(self, state, inst, index):
        addr = self._address_operand(state, getattr(inst, "src", None), inst.size)
        return self._load(state, addr, inst.size)

    def visit_llil_store(self, state, inst, index):
        size = _width(inst)
        src = getattr(inst, "src", None)
        _require_width(src, size)
        # Pin the destination first so a load from the same address on the RHS
        # sees the same binding in the caller's path condition.
        addr = self._address_operand(state, getattr(inst, "dest", None), size)
        state.store(addr, self._eval(state, src), size)
        return StepResult()

    def _stack_pointer(self, state: State[V]) -> tuple[str, int]:
        arch = getattr(state.bv, "arch", None)
        name = getattr(arch, "stack_pointer", None)
        size = getattr(arch, "address_size", None)
        regs = getattr(arch, "regs", {})
        info = regs.get(name)
        if (not isinstance(name, str) or size not in _SCALAR_WIDTHS or info is None
                or info.size != size or info.full_width_reg != name):
            raise _unsupported("LLIL stack operations require a modeled stack pointer")
        return name, size

    def visit_llil_push(self, state, inst, index):
        size = _width(inst)
        src, = _operands(inst, 1)
        _require_width(src, size)
        name, ptr_size = self._stack_pointer(state)
        value = self._eval(state, src)
        sp = self._read_register(state, name, ptr_size)
        new_sp = state.domain.sub(sp, state.domain.const(size, ptr_size), ptr_size)
        addr = self._memory_address(state, new_sp, ptr_size, size)
        state.store(addr, value, size)
        state.set_reg(name, new_sp, write_size=ptr_size)
        return StepResult()

    def visit_llil_pop(self, state, inst, index):
        size = _width(inst)
        name, ptr_size = self._stack_pointer(state)
        sp = self._read_register(state, name, ptr_size)
        addr = self._memory_address(state, sp, ptr_size, size)
        value = self._load(state, addr, size)
        new_sp = state.domain.add(sp, state.domain.const(size, ptr_size), ptr_size)
        state.set_reg(name, new_sp, write_size=ptr_size)
        return value if index == -1 else StepResult()

    def visit_llil_nop(self, state, inst, index):
        return StepResult()

    def visit_llil_goto(self, state, inst, index):
        return StepResult(next_index=self._index(getattr(inst, "dest", None), "GOTO target"))

    def visit_llil_if(self, state, inst, index):
        true_index = self._index(getattr(inst, "true", None), "IF true edge")
        false_index = self._index(getattr(inst, "false", None), "IF false edge")
        cond = self._eval(state, getattr(inst, "condition", None))
        truth = state.domain.is_true(cond)
        if truth is None:
            concrete = state.domain.try_concretize(cond)
            if concrete is not None:
                if type(concrete) is not int:
                    raise TypeError("Domain.try_concretize() must return int or None")
                truth = concrete != 0
        if truth is True:
            return StepResult(next_index=true_index)
        if truth is False:
            return StepResult(next_index=false_index)
        if truth is not None:
            raise TypeError("Domain.is_true() must return bool or None")
        if not self._symbolic_branches:
            raise _unsupported(f"Undecidable branch at LLIL index {index}")
        self.pending_fork = (cond, true_index, false_index)
        return StepResult()

    def _callee(self, state: State[V], inst: Any) -> tuple[int, Any]:
        dest = getattr(inst, "dest", None)
        self._pointer_width(state, _value_width(dest))
        addr = state.domain.try_concretize(self._eval(state, dest))
        if addr is None:
            raise UnsupportedILError("unresolved_call", "Symbolic LLIL call target")
        if type(addr) is not int:
            raise TypeError("Domain.try_concretize() must return int or None")
        getter = getattr(state.bv, "get_function_at", None)
        callee = getter(addr) if getter is not None else None
        if callee is None:
            raise UnsupportedILError("unresolved_call", f"No function resolves at {addr:#x}")
        name = callee_name(callee)
        if name is not None and self.registry.lookup(name) is not None:
            raise UnsupportedILError("summary_approximation", f"Opaque call summary for {name!r}")
        return addr, callee

    def visit_llil_call(self, state, inst, index):
        addr, callee = self._callee(state, inst)
        callee_il = getattr(callee, "low_level_il", None)
        if callee_il is None:
            raise UnsupportedILError("unresolved_call", f"Function at {addr:#x} has no LLIL")
        address = return_address(state, state.curr_function, _address_of(inst))
        self._save_return_address(state, address)
        return StepResult(call_target=callee_il, return_address=address)

    def visit_llil_tailcall(self, state, inst, index):
        addr, callee = self._callee(state, inst)
        callee_il = getattr(callee, "low_level_il", None)
        if callee_il is None:
            raise UnsupportedILError("unresolved_call", f"Function at {addr:#x} has no LLIL")
        # The callee finds this function's return address on the stack.
        return StepResult(call_target=callee_il, is_tail_call=True)

    def _save_return_address(self, state, address):
        if not pushes_return_address(state):
            raise _unsupported("Only calls that push their return address are modeled")
        name, size = self._stack_pointer(state)
        sp = self._read_register(state, name, size)
        new_sp = state.domain.sub(sp, state.domain.const(size, size), size)
        target = self._memory_address(state, new_sp, size, size)
        state.store(target, state.domain.const_ptr(address, size), size)
        state.set_reg(name, new_sp, write_size=size)

    def visit_llil_ret(self, state, inst, index):
        dest = getattr(inst, "dest", _MISSING)
        if dest is _MISSING:
            # BN-free IL providers may represent the function boundary without
            # an explicit return target. BN LLIL always exposes a destination.
            _operands(inst, 0)
        else:
            if _opcode(dest) != "LLIL_POP":
                raise _unsupported("Only a stack-pop LLIL return destination is modeled")
            self._pointer_width(state, _value_width(dest))
            target = state.domain.try_concretize(self._eval(state, dest))
            frame = state.call_stack[-1] if state.call_stack else None
            expected = ENTRY_RETURN_ADDRESS if frame is None else frame.return_address
            if expected is not None and target != expected:
                where = "an unknown address" if target is None else f"{target:#x}"
                raise UnsupportedILError(
                    "unresolved_call", f"Return to {where} instead of {expected:#x}"
                )
        return StepResult(is_return=True)


__all__ = ["StrictLLILAdapter", "UnsupportedILError"]
