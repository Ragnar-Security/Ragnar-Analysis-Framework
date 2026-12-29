"""MMIOPlugin — memory-mapped devices for bare-metal targets (``state.mmio``).

Firmware talks to hardware by loading and storing at fixed addresses.  Without
a model, those loads return an unrelated ``undef`` every time (or the last byte
written), so input never reaches the program.  Mapping a device routes accesses
in its address range to the device instead of to memory::

    state.mmio.map(PL011(0x3F201000, rx=b"hello\\r"))

Devices work with any domain: a receive queue may hold plain bytes or domain
values such as symbolic bytes.  Every fork gets its own copy of each device, so
one path consuming input does not consume it on another path.

BN-less / z3-less: no imports from ``binaryninja`` or ``z3``.
"""

from __future__ import annotations

from typing import Any, Iterable, Protocol

from ragnar_analysis_framework.core.sim.plugins import StatePlugin


class MMIOAccessError(Exception):
    """An access that cannot be modeled: it only partly overlaps a device, or a
    symbolic address may or may not reach one."""


class MMIODevice(Protocol):
    """A device that owns ``size`` bytes of address space from ``base``."""

    base: int
    size: int

    def read(self, state: Any, offset: int, size: int) -> Any:
        """Return the domain value read at ``base + offset``."""
        ...

    def write(self, state: Any, offset: int, value: Any, size: int) -> None:
        """Handle a write of ``size`` bytes at ``base + offset``."""
        ...

    def copy(self) -> "MMIODevice":
        """Return an independent copy for a forked state."""
        ...

    def snapshot(self) -> Any:
        """Return a value that is equal for devices in the same condition."""
        ...


class MMIOPlugin(StatePlugin):
    """The devices mapped into one state's address space."""

    def __init__(self) -> None:
        self.devices: list[MMIODevice] = []

    def map(self, device: MMIODevice) -> MMIODevice:
        """Map ``device`` and return it.  Overlapping devices are rejected."""
        for other in self.devices:
            if device.base < other.base + other.size and other.base < device.base + device.size:
                raise ValueError(
                    f"MMIO device at {device.base:#x} overlaps the one at {other.base:#x}"
                )
        self.devices.append(device)
        return device

    def find(self, addr: int, size: int) -> MMIODevice | None:
        """Return the device that contains the access, or ``None``.

        An access that crosses the edge of a device raises, because neither
        memory nor the device can answer it correctly.
        """
        for device in self.devices:
            end = device.base + device.size
            if device.base <= addr and addr + size <= end:
                return device
            if addr < end and device.base < addr + size:
                raise MMIOAccessError(
                    f"{size}-byte access at {addr:#x} crosses the edge of the "
                    f"device at {device.base:#x}"
                )
        return None

    def clone(self, new_state: Any) -> "MMIOPlugin":
        child = MMIOPlugin()
        child.devices = [device.copy() for device in self.devices]
        return child

    def snapshot(self) -> list[Any]:
        """Comparable contents of every device, used to refuse unsound merges."""
        return [
            (type(device), device.base, device.size, device.snapshot())
            for device in self.devices
        ]


class PL011:
    """Arm PL011 UART: a receive queue, a transmit log and the flag register.

    ``rx`` is the input, oldest first.  ``tx`` collects every value written to
    the data register.  Configuration registers read back the last value
    written, or zero.

    This is a model of the data path only.  Received bytes carry no error bits,
    the receive queue has no size limit, and transmission is immediate.  FIFO
    enable, the "receive FIFO full" flag, interrupts and timing are not modeled.

    With an empty receive queue the device reports "receive FIFO empty", as the
    hardware does, so firmware that waits for input keeps polling.  Bound such
    runs with the step or loop limit.
    """

    DR = 0x00
    FR = 0x18
    FR_RXFE = 1 << 4
    FR_TXFE = 1 << 7

    def __init__(self, base: int, rx: Iterable[Any] = (), size: int = 0x1000) -> None:
        self.base = base
        self.size = size
        self.rx: list[Any] = list(rx)
        self.tx: list[Any] = []
        self._output = bytearray()
        self._registers: dict[int, Any] = {}

    def read(self, state: Any, offset: int, size: int) -> Any:
        domain = state.domain
        if offset == self.DR:
            if not self.rx:
                return domain.const(0, size)
            value = self.rx.pop(0)
            if isinstance(value, int):
                return domain.const(value & 0xFF, size)
            return domain.zext(value, 1, size)
        if offset == self.FR:
            return domain.const(self.FR_TXFE | (0 if self.rx else self.FR_RXFE), size)
        if offset in self._registers:
            value, written_size = self._registers[offset]
            return domain.zext(value, written_size, size)
        return domain.const(0, size)

    def write(self, state: Any, offset: int, value: Any, size: int) -> None:
        if offset == self.DR:
            char = state.domain.zext(value, size, 1)
            self.tx.append(char)
            # Resolve the character once here.  Goal predicates read `output`
            # after every step, and simplifying it each time is slow.
            concrete = state.domain.try_concretize(char)
            self._output.append(ord("?") if concrete is None else concrete & 0xFF)
        elif offset != self.FR:
            # The flag register is read-only.
            self._registers[offset] = (value, size)

    @property
    def output(self) -> bytes:
        """The transmitted bytes.  A symbolic byte is shown as ``?``."""
        return bytes(self._output)

    def copy(self) -> "PL011":
        child = PL011(self.base, self.rx, self.size)
        child.tx = list(self.tx)
        child._output = bytearray(self._output)
        child._registers = dict(self._registers)
        return child

    def snapshot(self) -> Any:
        return (self.rx, self.tx, self._registers)


__all__ = ["MMIOAccessError", "MMIODevice", "MMIOPlugin", "PL011"]
