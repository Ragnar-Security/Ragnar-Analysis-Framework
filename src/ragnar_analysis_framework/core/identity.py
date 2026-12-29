"""Binary identity shared by reports, datasets and replay. No UI or loader imports."""
from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from binaryninja import BinaryView


_CHUNK_SIZE = 1 << 20


def raw_backing(bv: BinaryView) -> BinaryView:
    """Use the original byte view, not a filename, relocated segments, or a BNDB file."""
    if getattr(bv, 'view_type', None) == 'Raw':
        return bv
    raw = getattr(getattr(bv, 'file', None), 'raw', None)
    if raw is None:
        raw = getattr(bv, 'parent_view', None)
        while raw is not None and getattr(raw, 'parent_view', None) is not None:
            raw = raw.parent_view
    if raw is None:
        raise ValueError('BinaryView has no raw backing image')
    return raw


def binary_sha256(bv: BinaryView) -> str:
    """Hash every raw byte once. A short read is not a usable artifact identity."""
    raw = raw_backing(bv)
    length = raw.length
    if type(length) is not int or length < 0:
        raise ValueError('invalid raw image length')
    digest = sha256()
    for offset in range(0, length, _CHUNK_SIZE):
        size = min(_CHUNK_SIZE, length - offset)
        chunk = raw.read(raw.start + offset, size)
        if not isinstance(chunk, bytes) or len(chunk) != size:
            raise ValueError('could not read complete raw image')
        digest.update(chunk)
    return digest.hexdigest()
