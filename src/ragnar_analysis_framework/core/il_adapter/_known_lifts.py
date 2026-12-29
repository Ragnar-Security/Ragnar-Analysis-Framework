"""Instructions that Binary Ninja 6.0 lifts wrongly.

There are two reactions:

* ``_FIXES``: the instruction only writes a function of registers and constants
  to one register, so the right value is computed here instead.  This needs both
  the machine code and the exact wrong IL.  Other IL for the same machine code is
  reported, unless it is known to be right.
* ``_REPORTS``: everything else.  The name of the instruction goes into
  ``suspect_lifts``, because results that depend on it can be wrong.

`docs/architectures.md` describes the rows.
Every instruction is decoded once for each IL function, and the outcome is kept,
so other instructions cost one dictionary lookup.  Architectures without rows
cost nothing.

AArch64 variable shifts are not in the tables.  Their operands are right and
only the reduction of the count is missing, so the shift visitors ask
`KnownLifts.masks_count`.  Reducing a count twice does no harm.
"""

from __future__ import annotations

import re
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Callable, Iterator, NamedTuple, Optional, Union

from ragnar_analysis_framework.core.il_adapter import _bit_ops as bit_ops

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.core.state import State

_ARM = frozenset({"armv7"})
_THUMB = frozenset({"thumb2"})
_MIPS32 = frozenset({"mips32", "mipsel32"})
_MIPS64 = frozenset({"mips64", "mipsel64", "cavium-mips64", "cavium-mipsel64"})
_MIPS = _MIPS32 | _MIPS64 | {"mips3", "mipsel3"}
_PPC64 = frozenset({"ppc64", "ppc64_le"})
_PPC = _PPC64 | {"ppc", "ppc_le"}
_X86 = frozenset({"x86", "x86_64"})
# BN also gives a jump to the next function the address of the last instruction.
_MOVES_CONTROL = frozenset({"LLIL_IF", "LLIL_GOTO", "LLIL_TAILCALL", "LLIL_JUMP"})


# ----------------------------------------------------------------------
# Operands
# ----------------------------------------------------------------------
def _signed(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


class _Operands:
    """Registers and fields of one PowerPC, Arm or MIPS instruction word.

    ``inst`` is the LLIL instruction that BN made from it.
    """

    def __init__(
        self, state: "State[Any]", inst: Any, word: int, names: tuple[str, ...], size: int
    ) -> None:
        self.inst = inst
        self.state, self.domain = state, state.domain
        self.word, self.names, self.size = word, names, size

    def field(self, shift: int) -> int:
        return self.word >> shift & (15 if self.names is _ARM_NAMES else 31)

    def reg(self, shift: int, size: Optional[int] = None) -> Any:
        """The register in the field at ``shift``, or its low ``size`` bytes."""
        name = self.names[self.field(shift)]
        value = self.const(0) if name == "$zero" else self.state.get_reg(name)
        return value if size is None else self.domain.zext(value, size, size)

    def base(self, shift: int) -> Any:
        """Like ``reg``, for operands where PowerPC reads register 0 as zero."""
        return self.reg(shift) if self.field(shift) else self.const(0)

    def const(self, value: int, size: Optional[int] = None) -> Any:
        size = size or self.size
        return self.domain.const(value & ((1 << size * 8) - 1), size)

    @property
    def immediate(self) -> int:
        return _signed(self.word, 16)

    def is_wide(self, *values: Any) -> bool:
        """True unless the upper halves of the 64-bit values are known zeros."""
        for value in values:
            high = self.domain.lshr(value, self.const(32, 8), 8)
            if self.domain.try_concretize(high) != 0:
                return True
        return False

    def address(self, offset: int) -> Any:
        """The base register plus a constant, as the processor computes it."""
        return self.domain.add(self.base(16), self.const(offset), 8)


_MIPS_NAMES = tuple((
    "$zero $at $v0 $v1 $a0 $a1 $a2 $a3 $t0 $t1 $t2 $t3 $t4 $t5 $t6 $t7 "
    "$s0 $s1 $s2 $s3 $s4 $s5 $s6 $s7 $t8 $t9 $k0 $k1 $gp $sp $fp $ra"
).split())
_ARM_NAMES = (*(f"r{number}" for number in range(13)), "sp", "lr", "pc")
_PPC_NAMES = tuple(f"r{number}" for number in range(32))


# ----------------------------------------------------------------------
# Instructions that are computed here
# ----------------------------------------------------------------------
class _Fix(NamedTuple):
    name: str
    architectures: frozenset[str]
    mask: int
    value: int
    destination: int
    # Returns the new value of the whole destination register.
    compute: Callable[[_Operands], Any]
    # The wrong IL, as `_render` writes it.  ``{r16}`` is the register in the
    # field at bit 16, and `KnownLifts._fields` has the other names.
    wrong: tuple[str, ...]
    # IL that needs no correction.
    right: tuple[str, ...] = ()
    # From the instruction word: is BN's lift wrong for nearly all register
    # values?  MLIL and HLIL cannot use the right value, so they report these.
    is_certain: Callable[[int], bool] = lambda word: True
    # A further condition on the instruction word.
    encodes: Optional[Callable[[int], bool]] = None
    # The destination is the base register of a store and changes after it.
    follows_store: bool = False


def _shift_right_double(o: _Operands) -> Any:
    count = o.domain.and_(o.reg(21), o.const(63), 8)
    return o.domain.lshr(o.reg(16), count, 8)


def _rotate_right_double(o: _Operands) -> Any:
    count = o.domain.and_(o.reg(21), o.const(63), 8)
    return bit_ops.rotate(o.domain, o.reg(16), count, 8, "lshr", "shl")


def _sign_extend_byte(o: _Operands) -> Any:
    rotated = o.domain.lshr(o.reg(0), o.const((o.word >> 10 & 3) * 8), 4)
    return o.domain.sext(rotated, 1, 4)


def _multiply_high(o: _Operands) -> Any:
    d = o.domain
    product = d.mul(d.sext(o.reg(0), 4, 8), d.sext(o.reg(8), 4, 8), 8)
    if o.word & 0x20:
        product = d.add(product, o.const(1 << 31, 8), 8)
    return d.zext(d.lshr(product, o.const(32, 8), 8), 8, 4)


def _shift_word(o: _Operands, operation: str) -> Any:
    """``slw``, ``srw`` and ``sraw``: six bits of the count are significant."""
    d = o.domain
    count = d.and_(o.reg(11, 4), o.const(63, 4), 4)
    result = getattr(d, operation)(o.reg(21, 4), count, 4)
    return (d.sext if operation == "ashr" else d.zext)(result, 4, o.size)


def _shift_word_right(o: _Operands) -> Any:
    shifted = o.domain.ashr(o.reg(21, 4), o.const(o.field(11), 4), 4)
    return o.domain.sext(shifted, 4, 8)


def _shift_right_by_constant(o: _Operands) -> Any:
    count = o.word >> 6 & 31 | o.word & 32
    return o.domain.lshr(o.reg(21), o.const(count), 8)


def _rotation_mask(word: int) -> int:
    """The mask of ``rlwinm`` for the low 32 bits."""
    first, last = word >> 6 & 31, word >> 1 & 31
    left, right = (1 << 32 - first) - 1, 0xFFFFFFFF & ~((1 << 31 - last) - 1)
    return left & right if first <= last else left | right


def _rotate_word_and_mask(o: _Operands, count: Any) -> Any:
    d = o.domain
    rotated = bit_ops.rotate(d, o.reg(21, 4), count, 4, "shl", "lshr")
    result = d.zext(d.and_(rotated, o.const(_rotation_mask(o.word), 4), 4), 4, 8)
    if o.word >> 6 & 31 <= o.word >> 1 & 31:
        return result
    # A mask that wraps around includes the upper half, which has a copy.
    return d.or_(d.shl(d.zext(rotated, 4, 8), o.const(32), 8), result, 8)


def _count_zeros(o: _Operands) -> Any:
    count = bit_ops.count_leading_zeros(o.domain, o.reg(21, 4), 4)
    return o.domain.zext(count, 4, o.size)


def _select(o: _Operands) -> Any:
    """``isel`` copies a whole register.  BN's condition is right."""
    name = o.inst.src.src.name
    return o.state.get_reg(name) if name else o.const(0)


def _multiply_words(o: _Operands) -> Any:
    d = o.domain
    return d.mul(d.sext(o.reg(16, 4), 4, 8), d.sext(o.reg(11, 4), 4, 8), 8)


def _depends(word: int) -> bool:
    return False


def _has_two_registers(word: int) -> bool:
    return word >> 21 & 31 != word >> 16 & 31


def _is_shift_right(word: int) -> bool:
    """True for the form of ``rldicl`` that is a right shift, except by 32."""
    count = word >> 11 & 31 | (word & 2) << 4
    return count != 32 and count + (word >> 6 & 31 | word & 32) == 64


def _lanes(operation: str) -> str:
    """The IL of a MIPS vector instruction on four 32-bit lanes."""
    mask = 0xFFFFFFFF
    parts = []
    for shift in (0, 32, 64, 96):
        left, right = (
            f"REG.16({{{name}}})" if not shift else f"LSR.16(REG.16({{{name}}}),CONST.1({shift}))"
            for name in ("r21", "r16")
        )
        lane = (
            f"AND.4({operation}.4(AND.4({left},CONST.128({mask})),AND.4({right},CONST.128({mask}))),"
            f"CONST.4({mask}))"
        )
        parts.append(
            f"SET_REG.16({{r11}},{lane})" if not shift else
            f"SET_REG.16({{r11}},OR.16(REG.16({{r11}}),LSL.16({lane},CONST.1({shift}))))"
        )
    return ";".join(parts)


def _shift_by_register(operation: str, mask: int) -> str:
    return (
        f"SET_REG.4({{r16}},{operation}.4(REG.4({{r21}}),AND.4(REG.4({{r11}}),CONST.4({mask}))))"
    )


_SRAWI = "SET_REG.4({r16},ASR.4(REG.4({r21}),CONST.4({n11})))"


def _srawi_carry(register: str) -> str:
    return (
        f"SET_FLAG.0(xer_ca,AND.0(CMP_SLT.4(REG.4({register}),CONST.4(0)),"
        f"CMP_NE.4(AND.4(REG.4({register}),CONST.4({{ones}})),CONST.4(0))))"
    )


_SMMUL = "SET_REG.4({r16},ASR.4(REG.8(temp0),CONST.1(32)))"
_SELECT_A = "SET_REG.4({r21},REG.4({r16}))"
_SELECT_0 = "SET_REG.4({r21},REG.4())"
_SELECT_B = "SET_REG.4({r21},REG.4({r11}))"

_FIXES = (
    _Fix("sxtb", _ARM, 0x0FFF03F0, 0x06AF0070, 12, _sign_extend_byte,
         ("SET_REG.4({r12},ASR.4(LSL.4(REG.4({r0}),CONST.4(4294967292)),CONST.4(24)))",)),
    _Fix("smmul", _ARM, 0x0FF0F0F0, 0x0750F010, 16, _multiply_high,
         ("SET_REG.8(temp0,MULS_DP.4(REG.4({r0}),REG.4({r8})));" + _SMMUL,)),
    _Fix("smmulr", _ARM, 0x0FF0F0F0, 0x0750F030, 16, _multiply_high,
         ("SET_REG.8(temp0,ADD.8(MULS_DP.4(REG.4({r0}),REG.4({r8})),CONST.8(2147483648)));"
          + _SMMUL,)),
    # BN shortens the vector instruction if a register is $zero.
    _Fix("dsrlv", _MIPS64, 0xFC0007FF, 0x00000016, 11, _shift_right_double,
         (_lanes("ADD"), "SET_REG.16({r11},REG.16({r16}))", "SET_REG.16({r11},REG.16({r21}))")),
    _Fix("drotrv", _MIPS64, 0xFC0007FF, 0x00000056, 11, _rotate_right_double, (_lanes("SUB"),)),
    _Fix("cntlzw", _PPC, 0xFC0007FF, 0x7C000034, 16, _count_zeros,
         ("INTRINSIC.0([{r21}],__builtin_clz,[REG.4({r16})])",),
         is_certain=_has_two_registers),
    _Fix("sraw", _PPC, 0xFC0007FF, 0x7C000630, 16, lambda o: _shift_word(o, "ashr"),
         (_shift_by_register("ASR", 31),), is_certain=_depends),
    # Only the form of rldicl that is a right shift.
    _Fix("srdi", _PPC64, 0xFC00001D, 0x78000000, 16, _shift_right_by_constant,
         ("SET_REG.8({r16},LSR.8(REG.8({r21}),CONST.8({sh})))",), encodes=_is_shift_right),
    _Fix("srawi", _PPC64, 0xFC0007FF, 0x7C000670, 16, _shift_word_right,
         (_SRAWI, f"{_SRAWI};{_srawi_carry('{r21}')}",
          f"SET_REG.4(temp0,REG.4({{r21}}));{_SRAWI};{_srawi_carry('temp0')}"),
         is_certain=_depends),
    # The forms are an AND, a shift, a rotation, and pairs of them.
    _Fix("rlwinm", _PPC64, 0xFC000001, 0x54000000, 16,
         lambda o: _rotate_word_and_mask(o, o.const(o.field(11), 4)),
         tuple(f"SET_REG.4({{r16}},{value})" for value in (
             "AND.4(REG.4({r21}),CONST.4({mask}))",
             "LSL.4(REG.4({r21}),CONST.4({n11}))",
             "LSR.4(REG.4({r21}),CONST.4({right}))",
             "ROL.4(REG.4({r21}),CONST.4({n11}))",
             "AND.4(ROL.4(REG.4({r21}),CONST.4({n11})),CONST.4({mask}))",
             "LSL.4(AND.4(REG.4({r21}),CONST.4({mask_before_left})),CONST.4({n11}))",
             "LSR.4(AND.4(REG.4({r21}),CONST.4({mask_before_right})),CONST.4({right}))",
         )), is_certain=_depends),
    _Fix("rotlw", _PPC64, 0xFC0007FF, 0x5C00003E, 16,
         lambda o: _rotate_word_and_mask(o, o.domain.and_(o.reg(11, 4), o.const(31, 4), 4)),
         (_shift_by_register("ROL", 31),), is_certain=_depends),
    _Fix("neg", _PPC64, 0xFC00FFFF, 0x7C0000D0, 21, lambda o: o.domain.neg(o.reg(16), 8),
         ("SET_REG.8({r21},NEG.8(REG.4({r16})))",), is_certain=_depends),
    _Fix("addi", _PPC64, 0xFC000000, 0x38000000, 21, lambda o: o.address(o.immediate),
         ("SET_REG.8({r21},ADD.8(REG.4({r16}),CONST.8({imm})))", "SET_REG.8({r21},REG.4({r16}))"),
         ("SET_REG.8({r21},CONST.8({imm}))",), _depends),
    _Fix("addis", _PPC64, 0xFC000000, 0x3C000000, 21, lambda o: o.address(o.immediate << 16),
         ("SET_REG.8({r21},ADD.8(REG.4({r16}),CONST.8({high})))",
          "SET_REG.8({r21},ADD.8(REG.4({r16}),CONST.8({high32})))",
          "SET_REG.8({r21},REG.4({r16}))", "SET_REG.8({r21},CONST.8({high32}))"),
         ("SET_REG.8({r21},CONST.8({high}))",), _depends),
    _Fix("mulli", _PPC64, 0xFC000000, 0x1C000000, 21,
         lambda o: o.domain.mul(o.reg(16), o.const(o.immediate), 8),
         ("SET_REG.4({r21},LOW_PART.4(MULU_DP.4(REG.4({r16}),CONST.4({imm32}))))",),
         is_certain=_depends),
    _Fix("mullw", _PPC64, 0xFC0007FF, 0x7C0001D6, 21, _multiply_words,
         ("SET_REG.4({r21},LOW_PART.4(MULU_DP.4(REG.4({r16}),REG.4({r11}))))",),
         is_certain=_depends),
    _Fix("and", _PPC64, 0xFC0007FF, 0x7C000038, 16,
         lambda o: o.domain.and_(o.reg(21), o.reg(11), 8),
         ("SET_REG.8({r16},AND.8(REG.4({r21}),REG.4({r11})))",), is_certain=_depends),
    _Fix("slw", _PPC64, 0xFC0007FF, 0x7C000030, 16, lambda o: _shift_word(o, "shl"),
         (_shift_by_register("LSL", 63),), is_certain=_depends),
    _Fix("srw", _PPC64, 0xFC0007FF, 0x7C000430, 16, lambda o: _shift_word(o, "lshr"),
         (_shift_by_register("LSR", 63),), is_certain=_depends),
    _Fix("isel", _PPC64, 0xFC00003F, 0x7C00001E, 21, _select,
         (f"{_SELECT_A};{_SELECT_B}", f"{_SELECT_0};{_SELECT_B}", _SELECT_A, _SELECT_0, _SELECT_B),
         is_certain=_depends),
    _Fix("stdu", _PPC64, 0xFC000003, 0xF8000001, 16,
         lambda o: o.address(_signed(o.word & 0xFFFC, 16)),
         ("STORE.8(ADD.8(REG.8({r16}),CONST.8({offset})),REG.8({r21}))",),
         ("STORE.8(REG.8({r16}),REG.8({r21}))",), _depends, follows_store=True),
)


# ----------------------------------------------------------------------
# Instructions that are only reported
# ----------------------------------------------------------------------
class _Report(NamedTuple):
    name: str
    architectures: frozenset[str]
    mask: int
    value: int
    # Decides from the IL and the machine code.  The default is to report the
    # first IL instruction at the address.
    applies: Optional[Callable[["KnownLifts", Any, int, Any, int], bool]] = None
    # Decides from register values, if BN's lift is right for some of them.
    matters: Optional[Callable[[_Operands], bool]] = None
    encodes: Optional[Callable[[int], bool]] = None


def _writes_overflow(lifts: "KnownLifts", function: Any, index: int, inst: Any, word: int) -> bool:
    return inst.operation.name == "LLIL_SET_FLAG" and inst.dest.name == "v"


def _compares_double(lifts: "KnownLifts", function: Any, index: int, inst: Any, word: int) -> bool:
    if inst.operation.name != "LLIL_SET_FLAG" or "_CMP_" not in inst.src.operation.name:
        return False
    return inst.src.operands[0].size == 8


def _comparison_differs(o: _Operands) -> bool:
    """True if a 32-bit comparison has another result when it uses 64 bits."""
    opcode = o.word >> 26
    is_signed = opcode == 11 or opcode == 31 and not o.word & 0x40
    left = o.domain.try_concretize(o.reg(16))
    if opcode == 31:
        right = o.domain.try_concretize(o.reg(11))
    else:
        right = o.immediate if is_signed else o.word & 0xFFFF
    if left is None or right is None:
        return True

    def order(bits: int) -> int:
        a, b = (
            _signed(x, bits) if is_signed else x & ((1 << bits) - 1) for x in (left, right)
        )
        return (a > b) - (a < b)

    return order(32) != order(64)


# PowerPC instructions that leave a borrow in BN's carry flag, where the
# processor leaves the inverted value: subfc, subfe, subfze and subfme.
_BORROWS = frozenset({0x010, 0x110, 0x190, 0x1D0})


def _carry_is_inverted(
    lifts: "KnownLifts", function: Any, index: int, inst: Any, word: int
) -> bool:
    """True if the carry comes from the other kind of instruction.

    BN's flag is a borrow after a subtraction and a carry after an addition.
    `subfe` expects the first and `adde` the second.
    """
    if not lifts.is_first(function, index, inst):
        return False
    subtracts = word & 0x3FE in _BORROWS
    for i in range(index - 1, -1, -1):
        writer = function[i]
        if writer.operation.name == "LLIL_SET_FLAG" and writer.dest.name == "xer_ca":
            source = lifts.word(function, writer.address)
            borrow = source >> 26 == 8 or source >> 26 == 31 and source & 0x3FE in _BORROWS
            return borrow != subtracts
    return True


def _is_add_carry(lifts: "KnownLifts", function: Any, index: int, inst: Any, word: int) -> bool:
    """True for an unsigned condition on the carry of ``add reg, constant``.

    BN treats the addition as a subtraction of the negated constant, which has
    the opposite carry.
    """
    found: list[Any] = []

    def collect(expression: Any) -> None:
        if expression.operation.name.startswith("LLIL_CMP_U"):
            found.append(expression)
        for operand in expression.operands:
            if hasattr(operand, "operation"):
                collect(operand)

    collect(inst)
    for comparison in found:
        left = comparison.operands[0]
        if left.operation.name != "LLIL_REG":
            continue
        for i in range(index - 1, -1, -1):
            setter = function[i]
            if setter.operation.name == "LLIL_SET_REG" and setter.dest == left.src:
                return _adds_constant(lifts.read(setter.address, 16))
    return False


def _adds_constant(code: bytes) -> bool:
    """True for the encodings of x86 ``add`` with an immediate operand."""
    position = 0
    while position < len(code) - 1 and (
        code[position] in (0x66, 0xF0, 0xF2, 0xF3, 0x67) or code[position] >> 4 == 4
    ):
        position += 1
    opcode = code[position]
    return opcode in (0x04, 0x05) or (
        opcode in (0x80, 0x81, 0x83) and code[position + 1] >> 3 & 7 == 0
    )


def _keeps_upper_half(o: _Operands) -> bool:
    """``rlwnm`` writes the upper half.  BN leaves it as it was."""
    first, last = o.word >> 6 & 31, o.word >> 1 & 31
    if first > last:
        # A mask that wraps around fills the upper half.
        return True
    return o.is_wide(o.reg(16))


_REPORTS = (
    # Instructions with ``Rc`` set also compare the result with zero.  BN does it
    # with its wrong result, or not at all.
    *(
        _Report(f"{row.name}.", row.architectures, row.mask, row.value | 1, encodes=row.encodes)
        for row in _FIXES
        if row.architectures <= _PPC and row.mask & 1 and not row.value & 1 and row.name != "isel"
    ),
    # Here it compares without a sign.
    *(
        _Report(name, _PPC, 0xFC0003FF, value)
        for name, value in (("subfe.", 0x7C000111), ("adde.", 0x7C000115),
                            ("addze.", 0x7C000195), ("addme.", 0x7C0001D5))
    ),
    # These do not exist on 32-bit processors.
    _Report("dsrlv", _MIPS32, 0xFC0007FF, 0x00000016),
    _Report("drotrv", _MIPS32, 0xFC0007FF, 0x00000056),
    # sbc and rsc, with a register or an immediate operand.
    _Report("sbcs", _ARM, 0x0DD00000, 0x00D00000, _writes_overflow),
    _Report("sbcs", _THUMB, 0xFFC00000, 0x41800000, _writes_overflow),
    _Report("sbcs", _THUMB, 0xFFF00000, 0xEB700000, _writes_overflow),
    _Report("sbcs", _THUMB, 0xFBF00000, 0xF1700000, _writes_overflow),
    _Report("clz", _MIPS, 0xFC0007FF, 0x70000020),
    _Report("clo", _MIPS, 0xFC0007FF, 0x70000021),
    _Report("dclz", _MIPS, 0xFC0007FF, 0x70000024),
    _Report("dclo", _MIPS, 0xFC0007FF, 0x70000025),
    _Report("subfze", _PPC, 0xFC0003FE, 0x7C000190),
    _Report("subfme", _PPC, 0xFC0003FE, 0x7C0001D0),
    _Report("subfe", _PPC, 0xFC0003FE, 0x7C000110, _carry_is_inverted),
    _Report("adde", _PPC, 0xFC0003FE, 0x7C000114, _carry_is_inverted),
    _Report("addze", _PPC, 0xFC0003FE, 0x7C000194, _carry_is_inverted),
    _Report("addme", _PPC, 0xFC0003FE, 0x7C0001D4, _carry_is_inverted),
    _Report("cmpw", _PPC64, 0xFC2007FE, 0x7C000000, _compares_double, _comparison_differs),
    _Report("cmplw", _PPC64, 0xFC2007FE, 0x7C000040, _compares_double, _comparison_differs),
    _Report("cmpwi", _PPC64, 0xFC200000, 0x2C000000, _compares_double, _comparison_differs),
    _Report("cmplwi", _PPC64, 0xFC200000, 0x28000000, _compares_double, _comparison_differs),
    # Loads that do not update the base register, and a store of 32 bits.
    _Report("ldu", _PPC64, 0xFC000003, 0xE8000001),
    _Report("ldux", _PPC64, 0xFC0007FE, 0x7C00006A),
    _Report("lwzux", _PPC, 0xFC0007FE, 0x7C00006E),
    _Report("lbzux", _PPC, 0xFC0007FE, 0x7C0000EE),
    _Report("lhzux", _PPC, 0xFC0007FE, 0x7C00026E),
    _Report("lhaux", _PPC, 0xFC0007FE, 0x7C0002EE),
    _Report("stdux", _PPC64, 0xFC0007FE, 0x7C00016A),
    # Addresses of 32 bits.
    _Report("lbzu", _PPC64, 0xFC000000, 0x8C000000, None,
            lambda o: o.is_wide(o.address(o.immediate))),
    _Report("ld", _PPC64, 0xFC000003, 0xE8000000, None,
            lambda o: o.is_wide(o.address(_signed(o.word & 0xFFFC, 16)))),
    _Report("ldx", _PPC64, 0xFC0007FE, 0x7C00002A, None, lambda o: o.is_wide(o.base(16), o.reg(11))),
    _Report("stdx", _PPC64, 0xFC0007FE, 0x7C00012A, None,
            lambda o: o.is_wide(o.reg(21), o.base(16))),
    # Operands of 32 bits.
    _Report("nand", _PPC64, 0xFC0007FE, 0x7C0003B8, None, lambda o: o.is_wide(o.reg(21), o.reg(11))),
    _Report("andc", _PPC64, 0xFC0007FE, 0x7C000078, None, lambda o: o.is_wide(o.reg(21))),
    _Report("rlwnm", _PPC64, 0xFC000000, 0x5C000000, None, _keeps_upper_half),
    # Uses 6 bits of the count instead of 7.
    _Report("srad", _PPC64, 0xFC0007FE, 0x7C000634, None,
            lambda o: o.domain.try_concretize(o.domain.and_(o.reg(11), o.const(64), 8)) != 0),
)
_ROWS: tuple[Union[_Fix, _Report], ...] = (*_FIXES, *_REPORTS)
_REPORT_ADD_CARRY = _Report("carry of add", _X86, 0, 0, _is_add_carry)
# Jumps, moves and set instructions with the conditions b, ae, be and a.
_X86_CARRY_CONDITION = re.compile(
    rb"[\x72\x73\x76\x77]|\x0f[\x42\x43\x46\x47\x82\x83\x86\x87\x92\x93\x96\x97]"
)


# The same after an operand size prefix, a REX prefix, or both.
_X86_CARRY_INSTRUCTION = re.compile(
    rb"\x66?[\x40-\x4f]?(?:" + _X86_CARRY_CONDITION.pattern + rb")"
)


def _render(item: Any) -> str:
    """Write IL as text, with sizes.  `_Fix` has examples."""
    if isinstance(item, (list, tuple)):
        return "[" + ",".join(map(_render, item)) + "]"
    if not hasattr(item, "operation"):
        return str(getattr(item, "name", item))
    name = item.operation.name[len("LLIL_"):]
    if name in ("CONST", "CONST_PTR"):
        # BN chooses between the two, and between signed and unsigned numbers.
        return f"CONST.{item.size}({item.constant & (1 << item.size * 8) - 1})"
    return f"{name}.{item.size}({','.join(map(_render, getattr(item, 'operands', ())))})"


def _writes(inst: Any, register: str) -> bool:
    name = inst.operation.name
    if name == "LLIL_SET_REG":
        return str(getattr(inst.dest, "name", "")) == register
    return name == "LLIL_INTRINSIC"


class _Cache:
    """What is known about one IL function.

    A new analysis makes a new function, so patched code is decoded again.
    """

    def __init__(self) -> None:
        self.rows: dict[int, Any] = {}
        self.outcomes: dict[tuple[int, int], Any] = {}
        # For MLIL and HLIL: the certain problems of the function by address, and
        # those behind each instruction.
        self.problems: Optional[dict[int, str]] = None
        self.certain: dict[tuple[int, int], tuple[str, ...]] = {}


class KnownLifts:
    """The rows for one view, and what each instruction turned out to be."""

    def __init__(self, view: Any) -> None:
        self._view = view
        arch = getattr(view, "arch", None)
        name = getattr(arch, "name", None)
        self._big_endian = getattr(getattr(arch, "endianness", None), "name", "") == "BigEndian"
        self._masks_shift_counts = name in ("aarch64", "arm64")
        self._is_x86 = name in _X86
        self.register_size = getattr(arch, "address_size", 8)
        # Arm views can contain Arm and Thumb code.
        self._family = _ARM | _THUMB if name in _ARM | _THUMB else frozenset({name})
        self._table: dict[Any, tuple[Union[_Fix, _Report], ...]] = {
            name: tuple(row for row in _ROWS if name in row.architectures)
            for name in self._family
        }
        self.has_rows = any(self._table.values()) or self._is_x86
        self._function: Any = None
        self._cache = _Cache()
        self._caches: dict[Any, _Cache] = {}
        self._shifts: dict[tuple[Any, int], bool] = {}

    def _select(self, function: Any) -> _Cache:
        if function is not self._function:
            self._function = function
            if isinstance(function, Hashable):
                self._cache = self._caches.setdefault(function, _Cache())
            else:
                self._cache = _Cache()
        return self._cache

    # ------------------------------------------------------------------
    # Machine code
    # ------------------------------------------------------------------
    def read(self, address: int, size: int) -> bytes:
        read = getattr(self._view, "read", None)
        return b"" if read is None else bytes(read(address, size))

    def word(self, function: Any, address: int) -> int:
        """The instruction at ``address``.  Thumb code starts in the upper half."""
        code = self.read(address, 4)
        if self._architecture(function) in _THUMB:
            first = int.from_bytes(code[:2], "little")
            wide = first >> 11 in (0x1D, 0x1E, 0x1F)
            return first << 16 | (int.from_bytes(code[2:], "little") if wide else 0)
        return int.from_bytes(code, "big" if self._big_endian else "little")

    def _architecture(self, function: Any) -> Any:
        arch = getattr(function, "arch", None) or getattr(self._view, "arch", None)
        return getattr(arch, "name", None)

    def _decode(self, function: Any, address: int) -> tuple[Any, ...]:
        """Rows that match the machine code at ``address``."""
        name = self._architecture(function)
        if name in _X86:
            is_match = _X86_CARRY_INSTRUCTION.match(self.read(address, 4))
            return (_REPORT_ADD_CARRY,) if is_match else ()
        word = self.word(function, address)
        return tuple(
            row for row in self._table.get(name, ())
            if word & row.mask == row.value and (row.encodes is None or row.encodes(word))
        )

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------
    @staticmethod
    def is_first(function: Any, index: int, inst: Any) -> bool:
        return index == 0 or function[index - 1].address != inst.address

    def at(self, function: Any, index: int, inst: Any) -> Optional[tuple[Any, int]]:
        """Return ``(row, word)`` for an LLIL instruction, or ``None``.

        The row is ``None`` for a part of a fixed instruction that has nothing
        left to do.
        """
        cache = self._select(function)
        address: Any = getattr(inst, "address", None)
        rows = cache.rows.get(address)
        if rows is None:
            rows = cache.rows[address] = (
                self._decode(function, address) if isinstance(address, int) else ()
            )
        if not rows:
            return None
        key = address, index
        if key not in cache.outcomes:
            cache.outcomes[key] = self._outcome(function, index, inst, rows)
        return cache.outcomes[key]

    def _outcome(self, function: Any, index: int, inst: Any, rows: tuple[Any, ...]) -> Any:
        word = 0 if rows[0] is _REPORT_ADD_CARRY else self.word(function, inst.address)
        for row in rows:
            if isinstance(row, _Fix):
                shape = self._shape(function, index, inst)
                if not shape:
                    # Only control flow, which is right.
                    return None
                fields = self._fields(word)
                if any(shape == text.format_map(fields) for text in row.right):
                    continue
                if any(shape == text.format_map(fields) for text in row.wrong):
                    destination = fields[f"r{row.destination}"]
                    if not (row.follows_store or _writes(inst, destination)):
                        return None
                    before = None if index == 0 else function[index - 1]
                    repeated = (
                        before is not None and before.address == inst.address
                        and _writes(before, destination)
                    )
                    return (None if repeated else row), word
                row = _Report(row.name, row.architectures, row.mask, row.value)
            if (row.applies or _applies_once)(self, function, index, inst, word):
                return row, word
        return None

    @staticmethod
    def _shape(function: Any, index: int, inst: Any) -> str:
        """All IL of the machine instruction, without the control flow."""
        first = index
        while first > 0 and function[first - 1].address == inst.address:
            first -= 1
        parts = []
        while first < len(function) and function[first].address == inst.address:
            if function[first].operation.name not in _MOVES_CONTROL:
                parts.append(_render(function[first]))
            first += 1
        return ";".join(parts)

    def _fields(self, word: int) -> dict[str, Any]:
        """The values for the names in ``_Fix.wrong`` and ``_Fix.right``."""
        names, size = self._register_names(), self._view.arch.address_size
        low = _signed(word, 16)

        left = word >> 11 & 31
        mask = _rotation_mask(word)

        def unsigned(value: int, bits: int = size * 8) -> int:
            return value & (1 << bits) - 1

        fields: dict[str, Any] = {
            f"r{shift}": names[word >> shift & len(names) - 1] for shift in (0, 8, 11, 12, 16, 21)
        }
        fields.update(
            n11=left, right=32 - left, ones=(1 << left) - 1, mask=mask, mask_before_left=mask >> left,
            mask_before_right=mask << 32 - left & 0xFFFFFFFF, sh=word >> 11 & 31 | (word & 2) << 4,
            imm=unsigned(low), imm32=unsigned(low, 32), offset=unsigned(low & ~3),
            high=unsigned(low << 16), high32=unsigned(low << 16, 32),
        )
        return fields

    def fix(self, state: "State[Any]", row: _Fix, inst: Any, word: int) -> tuple[str, Any]:
        """Return the destination of a fixed instruction and its right value."""
        operands = self._operands(state, inst, word)
        return operands.names[operands.field(row.destination)], row.compute(operands)

    def matters(self, state: "State[Any]", row: _Report, inst: Any, word: int) -> bool:
        return row.matters is None or row.matters(self._operands(state, inst, word))

    def _operands(self, state: "State[Any]", inst: Any, word: int) -> _Operands:
        return _Operands(state, inst, word, self._register_names(), self._view.arch.address_size)

    def _register_names(self) -> tuple[str, ...]:
        name = self._view.arch.name
        if name in _MIPS:
            return _MIPS_NAMES
        return _ARM_NAMES if name in _ARM | _THUMB else _PPC_NAMES

    def certain_problems(self, function: Any, inst: Any) -> tuple[str, ...]:
        """Names of the instructions behind an MLIL or HLIL instruction.

        Only rows that do not depend on register values count, because these
        levels have variables instead of registers.
        """
        cache = self._select(function)
        if cache.problems is None:
            cache.problems = self._find_problems(getattr(function, "source_function", None))
            self._select(function)
        problems = cache.problems
        if not problems:
            return ()
        key = inst.address, inst.instr_index
        names = cache.certain.get(key)
        if names is None:
            names = cache.certain[key] = tuple(sorted(
                {problems[a] for a in _machine_addresses(inst) if a in problems}
            ))
        return names

    def _find_problems(self, source: Any) -> dict[int, str]:
        """Search the machine code of a function, because that is fast."""
        problems: dict[int, str] = {}
        function = getattr(source, "low_level_il", None)
        if function is None:
            return problems
        for address in self._candidates(source):
            index = function.get_instruction_start(address)
            while index is not None and index < len(function):
                low = function[index]
                if low.address != address:
                    break
                found = self.at(function, index, low)
                if found is not None and found[0] is not None:
                    row, word = found
                    if row.is_certain(word) if isinstance(row, _Fix) else row.matters is None:
                        problems[address] = f"{row.name} at {address:#x}"
                index += 1
        return problems

    def _candidates(self, source: Any) -> Iterator[int]:
        """Addresses in a function where a row can match.  Some are not instructions."""
        name = self._architecture(source)
        for part in source.address_ranges:
            code = self.read(part.start, part.end - part.start)
            if name in _X86:
                for match in _X86_CARRY_CONDITION.finditer(code):
                    # There can be up to two prefixes.
                    yield from (part.start + match.start() - before for before in range(3))
            else:
                step = 2 if name in _THUMB else 4
                for offset in range(0, len(code), step):
                    if self._decode(source, part.start + offset):
                        yield part.start + offset

    # ------------------------------------------------------------------
    # Questions from single visitors
    # ------------------------------------------------------------------
    def masks_count(self, inst: Any) -> bool:
        """True for a shift by ``lslv``, ``lsrv`` or ``asrv`` on AArch64."""
        if not self._masks_shift_counts or "_CONST" in inst.operands[1].operation.name:
            return False
        address = getattr(inst, "address", None)
        if address is None:
            return False
        key = getattr(inst, "function", None), address
        answer = self._shifts.get(key)
        if answer is None:
            word = int.from_bytes(self.read(address, 4), "little")
            answer = self._shifts[key] = word & 0x7FE0F000 == 0x1AC02000
        return answer

    def is_addition(self, address: int) -> bool:
        """True for x86 ``add`` with an immediate operand."""
        return self._is_x86 and _adds_constant(self.read(address, 16))


def _machine_addresses(inst: Any) -> set[int]:
    """Addresses of the machine instructions that went into ``inst``."""
    found = {inst.address}
    pending = [inst]
    while pending:
        expression = pending.pop()
        found.update(low.address for low in getattr(expression, "llils", None) or ())
        for operand in expression.operands:
            for part in operand if isinstance(operand, list) else (operand,):
                if hasattr(part, "operation"):
                    pending.append(part)
    return found


def _applies_once(lifts: KnownLifts, function: Any, index: int, inst: Any, word: int) -> bool:
    return lifts.is_first(function, index, inst)


__all__ = ["KnownLifts"]
