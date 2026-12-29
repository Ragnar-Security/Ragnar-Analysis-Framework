"""Generic analysis state — registers, memory, call stack, plugin hub.

Design points of `State[V]`:

* It is **generic** in the domain value type `V`, so a single State
  class works for concrete ints, taint tuples, symbolic exprs, etc.
* Registers are stored as a plain `dict[str, V]` rather than custom
  `Register` objects. Sub-register width propagation (writing `rax`
  updating `eax`/`ax`/`al`) is the **IL adapter's** job, not the
  State's — keeping width semantics at the boundary where opcodes are
  decoded lets the State stay domain-agnostic.
* The parallel `prev_functions` / `prev_indexes` lists are replaced by
  a single `call_stack: list[CallFrame]` for clarity.

A live `bv` is held so `get_reg` on an unknown name can look up the
register's natural size from `bv.arch.regs`. Tests fake `bv` with a
tiny object exposing `arch.regs[name].size` — no `binaryninja` import
is required at module load.

Memory model
------------
``State.memory`` is a property backed by ``State.mem: MemoryModel``.
The default backend is ``FlatByteMemory`` — byte-for-byte identical to
the original ``dict[int, int]``.

The domain-serialisation boundary moved INSIDE the memory model:

*   ``State.load`` calls ``self.mem.load_value(addr, size, self.domain)``
    and maps ``None`` → ``domain.undef(size)``.  The model decides how to
    reconstruct a domain value from stored cells — for ``FlatByteMemory``
    that's ``domain.bytes_to_value(data, size)``; for ``PagedSymbolicMemory``
    it is z3 concat/extract.
*   ``State.store`` calls ``self.mem.store_value(addr, value, size,
    self.domain)``.  The model decides how to decompose the value — for
    ``FlatByteMemory`` that's ``domain.value_to_bytes(value, size)`` then
    writing bytes; for ``PagedSymbolicMemory`` it stores z3 slices
    directly.
*   ``State`` no longer calls ``domain.bytes_to_value`` /
    ``domain.value_to_bytes`` itself — they are called inside the model.
*   The dict-compat surface (``state.memory[addr]``, ``.get``, ``.pop``,
    etc.) is forwarded through the property to ``self.mem`` for procedure
    helpers that index memory directly.  That surface is concrete-byte-only.
*   ``core/procedures.py`` is **not modified**.
*   Fork path: ``analyses/symbex.py::_clone_state`` uses
    ``cloned.mem = state.mem.copy()`` — a backend-type-preserving snapshot,
    not a dict round-trip.  The ``memory`` setter still accepts a dict for
    any remaining callers that need it.
*   ``PagedSymbolicMemory`` plugs in behind the same ``MemoryModel``
    protocol using the ``State.mem`` plugin slot.

PluginHub
---------
``State._plugins`` is a ``PluginHub`` (set in ``__post_init__``, NOT a
dataclass field, so it does not interact with ``field(default_factory=...)``
resolution or ``__init__`` signatures).

Plugins are accessed via attribute lookup: ``state.solver``,
``state.globals``, ``state.posix``.  ``__getattr__`` delegates attribute
misses to the hub so "normal" attribute reads work naturally.

Lazy creation: ``state.solver`` / ``state.globals`` / ``state.posix``
auto-register their respective plugins on first access rather than
forcing a z3 import on every concrete-domain state.

Fork-safety: ``State.clone_plugins(new_state)`` is called by
``analyses/symbex.py::_clone_state`` after the basic fields are copied.
It tells each plugin to produce an independent copy for the child state
so mutations in one fork are invisible to siblings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Optional, Union

from ragnar_analysis_framework.core.arch import endianness_of
from ragnar_analysis_framework.core.domain.base import Domain, V
from ragnar_analysis_framework.core.memory.base import MemoryModel
from ragnar_analysis_framework.core.memory.flat import FlatByteMemory
from ragnar_analysis_framework.core.sim.plugins import PluginHub

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ragnar_analysis_framework.core.sim.globals import GlobalsPlugin
    from ragnar_analysis_framework.core.sim.mmio import MMIOPlugin
    from ragnar_analysis_framework.core.sim.posix import PosixPlugin
    from ragnar_analysis_framework.core.sim.solver import SolverPlugin


def _read_strict_image_bytes(bv: Any, addr: int, size: int) -> Optional[bytes]:
    """Read mapped image bytes without suppressing backend errors."""
    from ragnar_analysis_framework.core.memory.image import _addr_in_initialized_segment

    read = getattr(bv, "read", None)
    if read is None or not _addr_in_initialized_segment(bv, addr, size):
        return None
    data = read(addr, size)
    if data is None:
        return None
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("BinaryView.read did not produce bytes")
    if len(data) < size:
        return None
    return bytes(data[:size])


@dataclass
class CallFrame:
    """A saved caller context, pushed on `LLIL_CALL` and popped on return.

    `function` is the BN `Function` we were in; `return_index` is the
    IL instruction index to resume at when the callee returns (already
    advanced past the call site).

    ``var_scope`` is the caller's variable-namespace id (see
    ``State.var_scope``).  It is captured when the frame is pushed and
    restored when the frame is popped, so a callee's per-function MLIL/HLIL
    named variables (``var_14``, ``rax_1``, ...) cannot clobber the
    caller's same-named variables.  ``None`` for frames pushed before the
    namespacing change (and for LLIL runs, which key physical registers
    globally and never set ``var_scope``).

    ``return_address`` is the machine address that the callee returns to, or
    ``None`` if it is unknown.  A callee that ends in a computed jump is
    recognized as returning when it jumps there.  ``tail_calls`` is the caller's
    ``State.tail_calls``.  ``stack_pointer`` is the value at the start of the
    callee.  It shows whether the callee has returned.
    """

    function: Any  # BN `Function`; Any to keep this importable without BN.
    return_index: int
    var_scope: Optional[int] = None
    return_address: Optional[int] = None
    tail_calls: int = 0
    stack_pointer: Any = None


@dataclass
class State(Generic[V]):
    """Engine state parameterized by the value domain.

    Construction takes a `bv` (or a fake with the same shape, for tests)
    and a `Domain[V]` instance. Registers and memory start empty;
    reading an undefined slot returns `domain.undef(size)`.

    The ``memory`` property returns the pluggable ``MemoryModel`` backend
    (``self.mem``).  The default backend is ``FlatByteMemory``, which is
    byte-identical to the original ``dict[int, int]``.  Setting
    ``state.memory = some_dict`` wraps the dict in a fresh
    ``FlatByteMemory`` — so ``_clone_state`` in ``analyses/symbex.py``
    needs no change.

    The ``_plugins`` attribute is a ``PluginHub`` set in ``__post_init__``
    (not a dataclass field).  Plugins are accessed via attribute forwarding
    through ``__getattr__``.  Concrete/taint states that never access
    ``.solver`` / ``.globals`` / ``.posix`` pay zero cost — plugins are
    created lazily on first access.
    """

    bv: Any  # `BinaryView` at runtime; Any to avoid a hard BN import.
    domain: Domain[V]
    regs: dict[str, V] = field(default_factory=dict)
    # mem is the pluggable memory-model slot.  `State.memory` is a
    # property that proxies it.  Default: FlatByteMemory (byte-for-byte
    # identical to the original dict[int, int] field).
    mem: MemoryModel = field(default_factory=FlatByteMemory)
    call_stack: list[CallFrame] = field(default_factory=list)
    curr_function: Any = None  # BN `Function`
    curr_index: int = 0
    # var_scope: identity of the CURRENT call frame's variable namespace.
    # Used ONLY by the MLIL/HLIL adapters to key per-function named
    # variables (var_14, rax_1, ...) so a callee cannot clobber a caller's
    # same-named variable across a non-summarised call.  LLIL physical
    # registers and the procedure-summary ABI tables (procedures.py) never
    # touch this — they key by bare architectural register name, which is
    # globally shared by design.  `_var_scope_counter` hands out a fresh
    # id on every CALL push so re-entering the same callee (recursion) gets
    # an independent namespace.
    var_scope: int = 0
    _var_scope_counter: int = 0
    # Tail calls made since the current frame was entered.  They push no frame,
    # so call depth limits need this to bound them.
    tail_calls: int = 0

    def __post_init__(self) -> None:
        """Initialise the PluginHub after the dataclass fields are set.

        ``object.__setattr__`` is used instead of a direct assignment so
        the attribute is set on the instance dict without going through any
        descriptor or future ``__setattr__`` override on this class.
        """
        object.__setattr__(self, "_plugins", PluginHub())

    # ------------------------------------------------------------------
    # PluginHub — attribute forwarding + plugin lifecycle
    # ------------------------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        """Forward unknown attribute lookups to the PluginHub.

        Only called for attributes that are not found by the normal
        mechanism (not in ``__dict__``, not a class attribute).  This
        keeps the overhead for real attributes (``regs``, ``mem``, etc.)
        at zero — Python only calls ``__getattr__`` on a miss.

        Raises ``AttributeError`` (the standard contract) when the hub
        has no plugin registered under ``name``.
        """
        # Guard against infinite recursion during early construction
        # (before ``__post_init__`` sets ``_plugins``).
        plugins = object.__getattribute__(self, "__dict__").get("_plugins")
        if plugins is None:
            raise AttributeError(
                f"'State' object has no attribute '{name}' "
                f"(PluginHub not yet initialised)"
            )
        plugin = plugins.get(name)
        if plugin is None:
            raise AttributeError(f"'State' object has no attribute '{name}'")
        return plugin

    def register_plugin(self, name: str, plugin: Any) -> None:
        """Register a ``StatePlugin`` under ``name``.

        After registration ``state.<name>`` returns the plugin.  If a
        plugin is already registered under ``name`` it is replaced.
        ``plugin.set_state(self)`` is called immediately.
        """
        self._plugins.register(name, plugin, self)

    def clone_plugins(self, new_state: "State[V]") -> None:
        """Clone every registered plugin into ``new_state``.

        Called by ``analyses/symbex.py::_clone_state`` after the basic
        fields (``regs``, ``mem``, ``call_stack``) are copied.  Each
        plugin's ``clone(new_state)`` hook produces an independent copy
        and it is installed on ``new_state`` via ``set_state``.

        Replaces ``new_state._plugins`` with a freshly-cloned hub.
        """
        object.__setattr__(new_state, "_plugins", self._plugins.clone_into(new_state))

    # ------------------------------------------------------------------
    # Lazy plugin properties — auto-register on first access
    # ------------------------------------------------------------------
    @property
    def solver(self) -> "SolverPlugin":
        """The ``SolverPlugin`` for this state (auto-created on first access).

        Accessing ``state.solver`` on a concrete/taint state is harmless
        (the plugin is created but no z3 methods need be called).  Only
        calls to ``solver.BVS`` / ``solver.satisfiable`` / etc. require
        z3 to be installed.
        """
        existing = self._plugins.get("solver")
        if existing is not None:
            return existing  # type: ignore[return-value]
        from ragnar_analysis_framework.core.sim.solver import SolverPlugin
        plugin = SolverPlugin()
        self._plugins.register("solver", plugin, self)
        return plugin

    @property
    def globals(self) -> "GlobalsPlugin":
        """The ``GlobalsPlugin`` dict scratchpad (auto-created on first access)."""
        existing = self._plugins.get("globals")
        if existing is not None:
            return existing  # type: ignore[return-value]
        from ragnar_analysis_framework.core.sim.globals import GlobalsPlugin
        plugin = GlobalsPlugin()
        self._plugins.register("globals", plugin, self)
        return plugin

    @property
    def posix(self) -> "PosixPlugin":
        """The ``PosixPlugin`` POSIX model (auto-created on first access)."""
        existing = self._plugins.get("posix")
        if existing is not None:
            return existing  # type: ignore[return-value]
        from ragnar_analysis_framework.core.sim.posix import PosixPlugin
        plugin = PosixPlugin()
        self._plugins.register("posix", plugin, self)
        return plugin

    @property
    def mmio(self) -> "MMIOPlugin":
        """The ``MMIOPlugin`` device map (auto-created on first access)."""
        existing = self._plugins.get("mmio")
        if existing is not None:
            return existing  # type: ignore[return-value]
        from ragnar_analysis_framework.core.sim.mmio import MMIOPlugin
        plugin = MMIOPlugin()
        self._plugins.register("mmio", plugin, self)
        return plugin

    def _mmio_device(self, addr: int, size: int) -> Any:
        """Return the device mapped at ``addr``, without creating the plugin."""
        plugin = self._plugins.get("mmio")
        return None if plugin is None else plugin.find(addr, size)  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # memory property — dict-compatible proxy for self.mem
    # ------------------------------------------------------------------
    @property
    def memory(self) -> MemoryModel:
        """Return the active ``MemoryModel`` (default: ``FlatByteMemory``).

        Callers can use ``state.memory[addr]``, ``state.memory.get(addr)``,
        ``addr in state.memory``, ``state.memory[addr] = byte``, etc. —
        the same dict-style operations they used when memory was a plain
        ``dict[int, int]``.
        """
        return self.mem

    @memory.setter
    def memory(self, value: Union[MemoryModel, dict[int, int]]) -> None:
        """Set the memory model.

        Accepts either a ``MemoryModel`` instance or a plain ``dict[int, int]``.
        The latter is wrapped in a fresh ``FlatByteMemory`` so that
        ``cloned.memory = dict(state.memory)`` (in ``analyses/symbex.py``)
        works without modification.
        """
        if isinstance(value, dict):
            self.mem = FlatByteMemory(value)
        else:
            self.mem = value

    # ------------------------------------------------------------------
    # Registers
    # ------------------------------------------------------------------
    def _reg_size(self, name: str) -> int:
        """Look up `name`'s natural byte-width via `bv.arch.regs`.

        Falls back to the host pointer width (8) if the arch doesn't
        know the register — uninitialized reads on synthetic temp regs
        BN sometimes names (`temp0`, etc.) shouldn't crash.
        """
        arch = getattr(self.bv, "arch", None)
        if arch is None:
            return 8
        regs = getattr(arch, "regs", None)
        if regs is None:
            return 8
        try:
            reg_info = regs[name]
        except (KeyError, TypeError):
            return 8
        size = getattr(reg_info, "size", None)
        if size is None:
            return 8
        return int(size)

    def set_reg(self, name: str, value: V, write_size: Optional[int] = None) -> None:
        """Store `value` under register `name`, propagating sub-register widths.

        Width propagation to overlapping sub-registers (writing ``rax``
        updates ``eax``/``ax``/``al``; writing a 32-bit sub-register
        zero-extends the 64-bit full-width on x86-64 / aarch64) is run here
        for PHYSICAL registers — i.e. names present in ``bv.arch.regs`` — so
        that EVERY register write propagates uniformly: the LLIL ``SET_REG``
        visitor, the procedure-summary return-value write, AND
        ``CallingConvention.set_arg`` (argument seeding via ``call_state``).
        Centralising here is what makes a symbolic int arg placed in ``rdi``
        reach ``edi``, which a register-arg callee actually reads.

        ``write_size`` is the width of the write in bytes.  Pass it when the IL
        knows the destination width (e.g. ``inst.size`` for a sub-register
        ``SET_REG`` like ``edi = …``); it is required for the 32→64
        zero-extend quirk.  When ``None`` (ABI arg / return-value writes,
        direct API calls) the register's natural width from ``bv.arch.regs``
        is used.

        For MLIL/HLIL named variables (not in ``arch.regs``) and when there is
        no ``bv``/``arch``, propagation is a no-op — the helper early-returns
        on an unknown register name, so this is a plain dict write exactly as
        before.  TAINT values are likewise left un-propagated by the helper.

        The propagation writes sub-registers via DIRECT ``state.regs[...] = …``
        assignments (not via ``set_reg``), so this method never recurses.
        """
        self.regs[name] = value
        # Only physical registers propagate.  The helper early-returns when
        # ``name`` isn't in ``arch.regs`` (MLIL/HLIL named vars) or when there
        # is no ``bv``/``arch`` (BN-less unit tests), so it is safe to call
        # unconditionally.  Imported lazily to avoid a core→il_adapter import
        # cycle at module load.
        from ragnar_analysis_framework.core.il_adapter._regwidth import (
            _propagate_register_write,
        )

        size = write_size if write_size is not None else self._reg_size(name)
        _propagate_register_write(self, name, value, size)

    def get_reg(self, name: str) -> V:
        """Return register `name`, or `domain.undef(size)` if unset.

        A register that overlaps known ones takes its value from them.  Unknown
        bits are kept, so a second read gives the same value.
        """
        if name in self.regs:
            return self.regs[name]
        from ragnar_analysis_framework.core.il_adapter._regwidth import read_missing_register

        value = read_missing_register(self, name)
        if value is None:
            value = self.domain.undef(self._reg_size(name))
            if not isinstance(value, int):
                self.regs[name] = value
        return value

    # ------------------------------------------------------------------
    # Frame-scoped named variables (MLIL / HLIL)
    #
    # MLIL and HLIL operate on per-function `Variable` objects whose
    # names (var_14, rax_1, arg1, ...) are reused across DIFFERENT
    # functions.  Keying them by bare name in `state.regs` lets a callee
    # clobber a caller's same-named variable when symbex/concrete-emulation
    # enters a non-summarised callee.  These accessors namespace the key by
    # the current `var_scope` so each call frame owns an independent
    # variable map, while LEAVING the bare-name `regs` namespace (LLIL
    # physical registers + procedures.py ABI tables) completely untouched.
    #
    # The composite key is the tuple `(var_scope, name)`.  `state.regs`
    # therefore holds a mix of bare-string keys (LLIL physical registers)
    # and tuple keys (MLIL/HLIL scoped variables); they never collide.
    # ------------------------------------------------------------------
    def _scoped_key(self, name: str) -> tuple[int, str]:
        return (self.var_scope, name)

    def set_scoped_reg(self, name: str, value: V) -> None:
        """Store `value` under the current frame's namespaced variable `name`."""
        self.regs[self._scoped_key(name)] = value

    def get_scoped_reg(self, name: str) -> V:
        """Return the current frame's variable `name`, or `domain.undef(size)`.

        As in `get_reg`, an unknown value is kept for the next read.
        """
        key = self._scoped_key(name)
        if key in self.regs:
            return self.regs[key]
        value = self.domain.undef(self._reg_size(name))
        self.set_scoped_reg(name, value)
        return value

    # ------------------------------------------------------------------
    # Memory — delegates to self.mem (the pluggable MemoryModel backend).
    #
    # Domain serialisation lives INSIDE the memory model (load_value /
    # store_value), not here.  This is the key seam: a symbolic backend
    # (PagedSymbolicMemory) can store z3 expressions directly without
    # routing through a bytes round-trip that would raise NotImplementedError
    # from SymbolicDomain.value_to_bytes.
    # ------------------------------------------------------------------
    def load(self, addr: int, size: int) -> V:
        """Return the value at ``addr..addr+size``, or ``domain.undef(size)``.

        Delegates to ``self.mem.load_value(addr, size, self.domain)``.
        ``None`` from the model means "one or more bytes in the range are
        unmapped."  When that happens we do a lazy page-in: for each byte in
        ``[addr, addr+size)`` that is genuinely absent from the model (not
        merely a symbolic cell), we read the byte from the binary image
        (``.rodata`` / ``.data`` / GOT via ``read_image_bytes``) and write it
        into the model as a concrete byte.  Already-mapped bytes (concrete OR
        symbolic) are left untouched.  After filling any image-backed gaps we
        re-call ``load_value``; if it now returns a value we return it (this
        correctly produces a concrete int when all filled cells were concrete,
        or a symbolic ``Concat`` when some cells are symbolic), otherwise we
        fall back to ``_load_partly_mapped``, which gives ``domain.undef(size)``
        when no byte is mapped.

        This approach fixes the "partial image-shadow load" bug: a load
        straddling stored/symbolic cells and image-backed bytes previously
        re-read the ENTIRE range from the image (discarding the stored cells).
        Now only the truly unmapped bytes are filled from the image, so stored
        and symbolic cells are always honoured.

        The backer is a no-op when ``self.bv`` is absent (BN-less unit tests),
        preserving the original semantics exactly in that case.
        """
        result = self._load_mapped_value(addr, size)
        return self._load_partly_mapped(addr, size) if result is None else result

    def _load_partly_mapped(self, addr: int, size: int) -> V:
        """Load a range with unmapped bytes: only those bytes are unknown.

        A structure returned in registers is loaded with its tail padding, for
        example, and the known bytes must survive that.
        """
        domain = self.domain
        mapped = [self._is_byte_mapped(addr + i) for i in range(size)]
        if not any(mapped):
            return domain.undef(size)
        value = domain.const(0, size)
        big_endian = endianness_of(self) == "big"
        for i, is_mapped in enumerate(mapped):
            byte = self.mem.load_value(addr + i, 1, domain) if is_mapped else domain.undef(1)
            position = size - 1 - i if big_endian else i
            part = domain.shl(
                domain.zext(byte, 1, size), domain.const(position * 8, size), size
            )
            value = domain.or_(value, part, size)
        return value

    def _load_mapped_value(
        self, addr: int, size: int, *, strict_image: bool = False,
    ) -> Optional[V]:
        """Load device, memory or image-backed bytes without inventing an undefined value."""
        device = self._mmio_device(addr, size)
        if device is not None:
            return device.read(self, addr - device.base, size)
        endianness = endianness_of(self)
        result = self.mem.load_value(addr, size, self.domain, endianness)
        if result is not None:
            return result
        # Lazy page-in: fill genuinely unmapped bytes from the binary image,
        # leaving any already-mapped (concrete or symbolic) bytes intact.
        if self._page_in_image_bytes(addr, size, strict_image=strict_image):
            return self.mem.load_value(addr, size, self.domain, endianness)
        return None

    def _is_byte_mapped(self, addr: int) -> bool:
        """Return True if ``addr`` is mapped in the memory model (concrete OR symbolic).

        ``PagedSymbolicMemory.__contains__`` hides symbolic cells (by design,
        for the dict-compat shim), so we call ``_get_cell`` directly when
        available.  For ``FlatByteMemory`` (no ``_get_cell``) the plain
        ``in`` check is correct because every cell there is a concrete byte.
        """
        get_cell = getattr(self.mem, "_get_cell", None)
        if get_cell is not None:
            return get_cell(addr) is not None
        return addr in self.mem

    def _page_in_image_bytes(self, addr: int, size: int, *, strict_image: bool = False) -> bool:
        """Fill genuinely unmapped bytes in ``[addr, addr+size)`` from the image.

        Only writes bytes that are absent from the model; already-mapped cells
        (concrete or symbolic) are never overwritten.  Returns True if at least
        one byte was filled from the image (so the caller knows a re-load is
        worthwhile), False otherwise.
        """
        from ragnar_analysis_framework.core.memory.image import read_image_bytes

        read_image = _read_strict_image_bytes if strict_image else read_image_bytes

        filled = False
        for i in range(size):
            byte_addr = addr + i
            if self._is_byte_mapped(byte_addr):
                continue  # concrete or symbolic cell already present — skip
            data = read_image(self.bv, byte_addr, 1)
            if data is not None:
                self.mem[byte_addr] = data[0]
                filled = True
        return filled

    def _load_from_image(self, addr: int, size: int) -> Optional[V]:
        """Return a concrete domain value from the image at ``addr``, or ``None``.

        Reads ``size`` bytes from ``self.bv`` via the image backer (only for
        mapped, file-backed segments) and reconstructs a domain value through
        ``domain.bytes_to_value`` — identical to how the memory model rebuilds
        a concrete value, so static data round-trips as a concrete ``int`` /
        ``BitVecVal`` exactly like a pre-loaded cell would.

        .. deprecated::
            This helper is no longer called by ``load``; ``_page_in_image_bytes``
            is used instead (lazy per-byte fill preserving stored/symbolic cells).
            Retained for any external callers.
        """
        from ragnar_analysis_framework.core.memory.image import read_image_bytes

        data = read_image_bytes(self.bv, addr, size)
        if data is None:
            return None
        return self.domain.bytes_to_value(data, size)

    def store(self, addr: int, value: V, size: int) -> None:
        """Store ``value`` as ``size`` bytes starting at ``addr``.

        Byte order follows the loaded architecture's endianness, resolved
        once via ``arch.endianness_of(self)`` and threaded into the memory
        model: little-endian places the LSB at ``addr``, big-endian the MSB.
        BN-less states default to little-endian.

        Delegates to
        ``self.mem.store_value(addr, value, size, self.domain, endianness)``.
        For ``FlatByteMemory`` this calls ``domain.value_to_bytes`` (which is
        LE-canonical) then writes bytes — byte-identical to the original
        behaviour on the little-endian path.
        """
        device = self._mmio_device(addr, size)
        if device is not None:
            device.write(self, addr - device.base, value, size)
            return
        self.mem.store_value(addr, value, size, self.domain, endianness_of(self))

    # ------------------------------------------------------------------
    # Call stack
    # ------------------------------------------------------------------
    def push_call(
        self, return_index: int, return_address: Optional[int] = None, stack_pointer: Any = None
    ) -> None:
        """Push the current `(curr_function, return_index, var_scope)` frame.

        Called by the engine just before swapping `curr_function` to the
        callee. `return_index` is where execution should resume in
        `curr_function` after the callee returns.

        The caller's current `var_scope` is captured on the frame, then a
        FRESH `var_scope` is allocated for the callee so its per-function
        MLIL/HLIL named variables live in their own namespace and cannot
        clobber the caller's (see `set_scoped_reg`).  `pop_call` restores
        the caller's `var_scope`.
        """
        self.call_stack.append(
            CallFrame(
                function=self.curr_function,
                return_index=return_index,
                var_scope=self.var_scope,
                return_address=return_address,
                tail_calls=self.tail_calls,
                stack_pointer=stack_pointer,
            )
        )
        self._new_scope()
        self.tail_calls = 0

    @property
    def call_depth(self) -> int:
        """Active calls, counting each tail call that replaced a frame."""
        return len(self.call_stack) + self.tail_calls

    def tail_call(self) -> None:
        """Replace the current frame: the callee returns to the caller's caller."""
        self._new_scope()
        self.tail_calls += 1

    def _new_scope(self) -> None:
        """Give the callee a brand-new variable namespace.

        A monotonic counter (not call-stack depth) guarantees that re-entering
        the same callee — e.g. recursion, or two sibling calls at the same depth
        — never reuses a stale namespace.
        """
        self._var_scope_counter += 1
        self.var_scope = self._var_scope_counter

    def pop_call(self) -> Optional[CallFrame]:
        """Pop the most recent call frame, restore the caller's `var_scope`.

        Returns the popped `CallFrame`, or `None` if the stack was empty.
        Restoring `var_scope` re-exposes the caller's variable namespace so
        values written before the call are intact on return.
        """
        if not self.call_stack:
            return None
        frame = self.call_stack.pop()
        if frame.var_scope is not None:
            self.var_scope = frame.var_scope
        self.tail_calls = frame.tail_calls
        return frame


__all__ = ["State", "CallFrame"]
