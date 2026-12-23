"""Atomic file replacement for on-disk store files.

A store file is written to a temporary file in the same directory and then
moved into place with :func:`os.replace`, so readers never observe a
partially written file. Failed writes remove the temporary file and leave the
existing target unchanged.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path


def atomic_write(target: Path, write: Callable[[Path], None]) -> None:
    """Atomically replace ``target`` with content produced by ``write``.

    ``write`` receives a temporary path in ``target``'s directory to fill.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        write(tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
