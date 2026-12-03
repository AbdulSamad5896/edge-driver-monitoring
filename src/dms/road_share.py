"""The road picture handed from the road program to the driver monitor (0.9.9 part 2).

The road camera runs in its OWN program (road_record.py, core 0) so that it never slows the
driver loop. The road MODEL must run in the driver monitor: HailoRT lets one program own the
Hailo-8, and the driver's models are there. So the road program hands over its newest
picture - only the part the road model needs:

    road program (15 pictures a second)            driver monitor (when it has spare time)
    -----------------------------------            ---------------------------------------
    the 640x640 middle of each 1280x720  --write-->  shared memory  --read the newest-->
    picture, at full size (no shrinking)              (two slots)       the road model

Why the middle at full size: the road model takes 640x640 pixels. Shrinking the whole
1280x720 picture to 640 halves every car: on drive 40 a car 30 m away was only 16 pixels
wide - too small to be found. The middle 640x640 at full size keeps every pixel of the road
ahead (about 60 degrees of the wide lens's 102); the sides (parked cars, the next lanes far
out) are not needed for the car in front.

Shared memory (multiprocessing.shared_memory) is a piece of RAM both programs see - no
copying through a pipe, no file on the disk. Two slots, so the writer never waits:

    writer: picks the slot the reader is NOT told to read, marks it "being written"
            (its counter becomes odd), copies the picture in, marks it done (even), then
            says "the newest is this slot"
    reader: reads the counter, copies the picture out, reads the counter again: the same
            even number = a whole picture; anything else = it was being written, skip it

Neither side ever waits for the other. The memory belongs to the driver monitor: it makes
it before it starts the road program and removes it at the end (also after a crash of the
road program).
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np

CROP = 640  # the road model's input: 640x640 pixels
MAGIC = 0x524F4144  # "ROAD": the memory really is ours
VERSION = 1
LENSES = ("standard", "wide")

# The header: magic, version, newest slot (-1 = none yet), lens (0 standard, 1 wide), then
# per slot: counter, picture number, camera time (ns), crop origin x0, y0, picture w, h.
_HEAD = struct.Struct("<IIii")
_SLOT = struct.Struct("<QQqiiii")
HEADER_BYTES = 128
_PICTURE_BYTES = CROP * CROP * 3


def crop_origin(width: int, height: int, center_x: float, horizon_y: float) -> tuple[int, int]:
    """Where the 640x640 crop starts: centred on the road's middle column (center_x) and the
    horizon row, moved as little as needed to stay inside the picture (as chip_check)."""
    if width < CROP or height < CROP:
        raise ValueError(f"road picture {width}x{height} is smaller than {CROP}x{CROP}")
    x0 = int(round(min(max(center_x - CROP / 2, 0), width - CROP)))
    y0 = int(round(min(max(horizon_y - CROP / 2, 0), height - CROP)))
    return x0, y0


@dataclass(frozen=True)
class CropInfo:
    """What the header says about the newest picture (cheap: no picture copied)."""

    number: int  # the road picture's number (1, 2, 3 ... from the drive's start)
    timestamp_ns: int  # the road camera's time stamp (the same clock as the driver camera)
    x0: int  # the crop's top-left corner in the full picture
    y0: int
    width: int  # the full picture's size
    height: int


@dataclass(frozen=True)
class SharedCrop:
    info: CropInfo
    image: np.ndarray  # 640x640x3, BGR, a private copy


def new_name() -> str:
    """A name nobody else uses: dms_road_<process id>_<random>."""
    return f"dms_road_{os.getpid()}_{os.urandom(3).hex()}"


class CropShare:
    """The shared memory itself. create() in the driver monitor, attach() in the road
    program; write() in the road program, newest() / read() in the driver monitor."""

    def __init__(self, memory: shared_memory.SharedMemory, owner: bool) -> None:
        self._memory = memory
        self.owner = owner
        self.name = memory.name
        buf = memory.buf
        self._slots = [
            np.ndarray((CROP, CROP, 3), np.uint8, buf, HEADER_BYTES + i * _PICTURE_BYTES)
            for i in range(2)
        ]
        self.written = 0  # pictures written (writer side)
        self.torn = 0  # reads that found a slot being written (reader side)

    # --- making and opening ---------------------------------------------------------------
    @classmethod
    def create(cls, name: str | None = None) -> CropShare:
        memory = shared_memory.SharedMemory(
            name=name or new_name(), create=True, size=HEADER_BYTES + 2 * _PICTURE_BYTES
        )
        memory.buf[:HEADER_BYTES] = bytes(HEADER_BYTES)
        _HEAD.pack_into(memory.buf, 0, MAGIC, VERSION, -1, 0)
        return cls(memory, owner=True)

    @classmethod
    def attach(cls, name: str) -> CropShare:
        try:  # Python 3.13: track=False - the road program must not remove it when it ends
            memory = shared_memory.SharedMemory(name=name, track=False)  # type: ignore[call-arg]
        except TypeError:  # older Python: no track argument
            memory = shared_memory.SharedMemory(name=name)
            try:
                from multiprocessing import resource_tracker

                resource_tracker.unregister(memory._name, "shared_memory")  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001 - only a clean-up nicety
                pass
        magic, version, _, _ = _HEAD.unpack_from(memory.buf, 0)
        if magic != MAGIC or version != VERSION:
            memory.close()
            raise ValueError(f"shared memory {name} is not a road picture share")
        return cls(memory, owner=False)

    def close(self) -> None:
        """Let go of the memory; the owner also removes it."""
        self._slots = []
        try:
            self._memory.close()
        except BufferError:  # a numpy view still alive somewhere: the OS frees it at exit
            pass
        if self.owner:
            try:
                self._memory.unlink()
            except FileNotFoundError:
                pass

    # --- the writer (road program) ---------------------------------------------------------
    def set_lens(self, lens: str) -> None:
        magic, version, newest, _ = _HEAD.unpack_from(self._memory.buf, 0)
        _HEAD.pack_into(self._memory.buf, 0, magic, version, newest, LENSES.index(lens))

    def write(self, picture: np.ndarray, number: int, timestamp_ns: int, x0: int, y0: int) -> None:
        """Copy the crop of `picture` at (x0, y0) into the slot the reader is not told about."""
        buf = self._memory.buf
        magic, version, newest, lens = _HEAD.unpack_from(buf, 0)
        slot = 1 if newest == 0 else 0
        where = _HEAD.size + slot * _SLOT.size
        counter = _SLOT.unpack_from(buf, where)[0]
        height, width = picture.shape[:2]
        _SLOT.pack_into(buf, where, counter + 1, number, timestamp_ns, x0, y0, width, height)
        self._slots[slot][...] = picture[y0 : y0 + CROP, x0 : x0 + CROP]
        _SLOT.pack_into(buf, where, counter + 2, number, timestamp_ns, x0, y0, width, height)
        _HEAD.pack_into(buf, 0, magic, version, slot, lens)
        self.written += 1

    # --- the reader (driver monitor) -------------------------------------------------------
    @property
    def lens(self) -> str:
        return LENSES[_HEAD.unpack_from(self._memory.buf, 0)[3]]

    def newest(self) -> CropInfo | None:
        """The newest picture's facts, without copying it (None: nothing written yet)."""
        newest = _HEAD.unpack_from(self._memory.buf, 0)[2]
        if newest < 0:
            return None
        values = _SLOT.unpack_from(self._memory.buf, _HEAD.size + newest * _SLOT.size)
        if values[0] % 2:
            return None  # being written this very moment (only possible after a stall)
        return CropInfo(*values[1:])

    def read(self) -> SharedCrop | None:
        """A private copy of the newest whole picture, or None (nothing yet, or both slots
        were being written while we looked - try again next time)."""
        buf = self._memory.buf
        newest = _HEAD.unpack_from(buf, 0)[2]
        if newest < 0:
            return None
        for slot in (newest, 1 - newest):
            where = _HEAD.size + slot * _SLOT.size
            before = _SLOT.unpack_from(buf, where)
            if before[0] == 0 or before[0] % 2:
                continue
            image = self._slots[slot].copy()
            after = _SLOT.unpack_from(buf, where)
            if after == before:
                return SharedCrop(CropInfo(*before[1:]), image)
            self.torn += 1
        return None
