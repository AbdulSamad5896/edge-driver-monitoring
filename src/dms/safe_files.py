"""Write a file so that a power cut never leaves it empty or half-written (update 0.7.8).

Drive 91: the car was switched off, the Pi lost power a minute later, and every snapshot
was a 0-byte file. Why 0 bytes? Linux keeps new file contents in memory for a while and
writes them to the disk later ("delayed allocation" - it is faster). The NAME of a new file
reaches the disk quickly, its CONTENTS only seconds later. A power cut in between leaves a
name with nothing in it.

The safe way, used for every file the monitor writes:

    1. write everything to  <name>.tmp                  (a name nobody reads)
    2. flush + fsync                                    (the contents ARE on the disk now)
    3. os.replace(<name>.tmp, <name>)                   (a rename: all or nothing)
    4. fsync the folder                                 (the rename itself is on the disk)

After a power cut you find either the old complete file or the new complete file - never
an empty one.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import IO

import cv2
import numpy as np


def sync_folder(folder: Path) -> None:
    """Push a folder's list of names to the disk (step 4). Not possible on every system."""
    try:
        descriptor = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass  # some file systems cannot sync a folder: the rename is still atomic
    finally:
        os.close(descriptor)


def write_safely(path: Path, write: Callable[[IO[str]], None], newline: str | None = None) -> Path:
    """Text file: write(file) fills <path>.tmp, which then replaces `path` (steps 1-4)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline=newline) as file:
        write(file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    sync_folder(path.parent)
    return path


def write_bytes_safely(path: Path, data: bytes) -> Path:
    """Binary file (a picture, a sound): the same four steps."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    sync_folder(path.parent)
    return path


def write_image_safely(path: Path, image: np.ndarray) -> bool:
    """A .jpg or .png from an OpenCV picture. False if OpenCV cannot encode it."""
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        return False
    write_bytes_safely(path, encoded.tobytes())
    return True
