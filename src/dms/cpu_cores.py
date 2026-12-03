"""Which CPU cores a program may use (0.9.7 fix 4).

The Pi 5 has 4 cores (0-3). Benchmark 7 showed that keeping the road camera's program and
its video encoder on core 0 and the driver monitor on cores 1-3 removes the road camera's
cost from the driver loop's work (30.7 ms with and without it):

    core 0        road_record + its ffmpeg     (the road video)
    cores 1, 2, 3 driver_monitor               (all its threads, its clip encoder, sounds)

Linux calls this the CPU "affinity" of a thread. os.sched_setaffinity(id, cores) sets it for
ONE thread, so pin() sets it for every thread the program already has (they are listed in
/proc/self/task); threads and programs started later inherit it.
"""

from __future__ import annotations

import os
from pathlib import Path

ROAD_CORES = {0}


def available() -> set[int]:
    """The cores this program may use NOW (a program inherits its parent's)."""
    try:
        return set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return set()


def online() -> set[int]:
    """Every core the Pi has switched on (fix 5: not only the ones inherited - the road
    program is started by the driver monitor, which is already on cores 1-3, and must
    still be able to move to core 0)."""
    try:
        text = Path("/sys/devices/system/cpu/online").read_text().strip()  # e.g. "0-3"
        cores: set[int] = set()
        for part in text.split(","):
            first, _, last = part.partition("-")
            cores.update(range(int(first), int(last or first) + 1))
        return cores
    except (OSError, ValueError):
        return set(range(os.cpu_count() or 1))


def driver_cores() -> set[int]:
    """All the cores but the road's, when there are at least 4 (else: all, no pinning)."""
    cores = online()
    return cores - ROAD_CORES if len(cores) >= 4 else cores


def pin(cores: set[int]) -> str:
    """Keep this program (every thread) on `cores`. Returns a line for the terminal."""
    have = available()
    target = cores & online()  # fix 5: any switched-on core, not only the inherited ones
    if not target or target == have or not hasattr(os, "sched_setaffinity"):
        return "not pinned"
    tasks = Path("/proc/self/task")
    ids = [int(t) for t in os.listdir(tasks)] if tasks.is_dir() else [0]
    for tid in ids:
        try:
            os.sched_setaffinity(tid, target)
        except OSError:
            pass  # a thread that just ended
    return (
        "core " + ", ".join(str(c) for c in sorted(target))
        if len(target) == 1
        else ("cores " + ", ".join(str(c) for c in sorted(target)))
    )
