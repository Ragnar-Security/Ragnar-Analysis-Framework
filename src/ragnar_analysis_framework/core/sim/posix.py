"""PosixPlugin — minimal POSIX environment model (``state.posix``).

Provides ``state.posix`` with fd-based byte-buffer I/O, enough to model
CTF-style stdin/stdout/stderr interaction.  For example:

    print(s.posix.dumps(0))  # what we fed to stdin

Fd 0 = stdin, fd 1 = stdout, fd 2 = stderr.  Each fd has a write buffer
(bytes appended by a simulated ``write`` syscall or procedure) and a
read buffer (bytes consumed by a simulated ``read``).  ``dumps(fd)``
returns the write buffer accumulated so far.

This is intentionally minimal (CTF-style, not libc-complete) — it does not
aim for full POSIX fidelity.  ``SimOS`` builds on it.

Clone semantics: each fd's read and write buffers are **copied** (not
shared) on a fork so path-specific I/O is isolated.

BN-less / z3-less: zero imports from ``binaryninja`` or ``z3``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

from ragnar_analysis_framework.core.sim.plugins import StatePlugin


@dataclass
class _FdState:
    """State for a single open file descriptor."""

    read_buf: bytearray = field(default_factory=bytearray)
    write_buf: bytearray = field(default_factory=bytearray)

    def copy(self) -> "_FdState":
        return _FdState(
            read_buf=bytearray(self.read_buf),
            write_buf=bytearray(self.write_buf),
        )


class PosixPlugin(StatePlugin):
    """Minimal POSIX fd model attached as ``state.posix``.

    Attributes
    ----------
    _fds : dict[int, _FdState]
        Per-fd state keyed by file descriptor number.  Fds are created
        lazily on first access.

    Standard file descriptors are pre-created (0 = stdin, 1 = stdout,
    2 = stderr) so callers can write to fd 1 / read from fd 0 without
    explicit ``open`` calls.
    """

    STDIN = 0
    STDOUT = 1
    STDERR = 2

    def __init__(self) -> None:
        self._fds: Dict[int, _FdState] = {
            self.STDIN: _FdState(),
            self.STDOUT: _FdState(),
            self.STDERR: _FdState(),
        }

    # ------------------------------------------------------------------
    # StatePlugin protocol
    # ------------------------------------------------------------------
    def set_state(self, state: Any) -> None:
        """Store a back-reference to the owning ``State``."""
        self._state = state

    def clone(self, new_state: Any) -> "PosixPlugin":
        """Return an independent copy with each fd buffer cloned."""
        child = PosixPlugin.__new__(PosixPlugin)
        child._fds = {fd: st.copy() for fd, st in self._fds.items()}
        child.set_state(new_state)
        return child

    # ------------------------------------------------------------------
    # Fd access helpers
    # ------------------------------------------------------------------
    def _fd(self, fd: int) -> _FdState:
        """Return the ``_FdState`` for ``fd``, creating it lazily."""
        if fd not in self._fds:
            self._fds[fd] = _FdState()
        return self._fds[fd]

    # ------------------------------------------------------------------
    # Public API — angr-shaped
    # ------------------------------------------------------------------
    def dumps(self, fd: int) -> bytes:
        """Return the accumulated write-buffer for ``fd`` as ``bytes``.

        Angr uses ``state.posix.dumps(1)`` to read stdout after a run.
        ``dumps(0)`` returns whatever was fed to stdin's write buffer
        (useful for checking what the SimOS put there as input).
        """
        return bytes(self._fd(fd).write_buf)

    def write(self, fd: int, data: bytes) -> None:
        """Append ``data`` to the write buffer of ``fd``.

        Called by a simulated ``write`` syscall or ``stdout`` procedure.
        """
        self._fd(fd).write_buf.extend(data)

    def read(self, fd: int, n: int) -> bytes:
        """Consume and return up to ``n`` bytes from the read buffer of ``fd``.

        Called by a simulated ``read`` syscall or ``stdin`` procedure.
        If fewer than ``n`` bytes are available, returns what is there
        (EOF semantics, not blocking).
        """
        buf = self._fd(fd).read_buf
        chunk = bytes(buf[:n])
        del buf[:n]
        return chunk

    def feed(self, fd: int, data: bytes) -> None:
        """Seed the read buffer of ``fd`` with ``data``.

        Used by a SimOS/factory to pre-populate stdin before exploration:
        ``state.posix.feed(0, b"\\x00" * 64)`` seeds 64 null bytes.
        """
        self._fd(fd).read_buf.extend(data)

    def __repr__(self) -> str:
        fd_summary = {
            fd: (len(st.read_buf), len(st.write_buf))
            for fd, st in self._fds.items()
        }
        return f"PosixPlugin(fds={fd_summary})"


__all__ = ["PosixPlugin"]
