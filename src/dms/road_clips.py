"""Road clips (0.9.9 part 2): the road video around a road event, cut from the recording.

The road program records every road picture into 1-minute H.264 files (road_recorder.py):

    recordings/drive44_road/seg_00011.mkv    pictures 9900-10799 (one key picture a second)
    recordings/drive44_road/frames.csv       picture number, segment, drive time t
    recordings/drive44_road/segments.csv     ffmpeg's list of the FINISHED segments

A road clip needs no new encoding: ffmpeg copies the H.264 data of the right seconds out
of the segments ("stream copy" - about 0.1 s, almost no processor time) into one .mp4:

    0412.3_HARSH_BRAKE_r3_road.mp4    next to the driver clip 0412.3_HARSH_BRAKE_r3.mp4,
    0412.3_HARSH_BRAKE_r3_road.json   in recordings/drive44_road_clips/

A segment can only be copied once ffmpeg has finished it (segments.csv lists it), so a
road clip is made up to a minute after its event - or at the end of the drive. Copying
starts at a key picture: a clip may begin up to 1 s earlier than asked (never later).

The road program (road_record.py) does this work on its own core - never the driver loop.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from dms.safe_files import sync_folder, write_safely

NAME = re.compile(r"^[0-9]{4,5}\.[0-9]_[A-Z_]+_r[0-9]+$")  # 0412.3_HARSH_BRAKE_r3


class RoadClipError(Exception):
    pass


@dataclass(frozen=True)
class ClipJob:
    name: str  # 0412.3_HARSH_BRAKE_r3 (the driver clip's name: the pair belongs together)
    start_t: float  # drive time, seconds
    end_t: float
    folder: Path  # recordings/drive44_road_clips

    def line(self) -> str:
        """The command line the driver monitor sends to the road program."""
        return f"clip\t{self.name}\t{self.start_t:.3f}\t{self.end_t:.3f}\t{self.folder}"

    @classmethod
    def parse(cls, line: str) -> ClipJob:
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 5 or parts[0] != "clip" or not NAME.match(parts[1]):
            raise RoadClipError(f"not a road clip command: {line.strip()[:80]}")
        start, end = float(parts[2]), float(parts[3])
        if not end > start:
            raise RoadClipError("a road clip must end after it starts")
        return cls(parts[1], start, end, Path(parts[4]))


def read_frames(video: Path) -> list[tuple[int, int, float]]:
    """frames.csv -> [(picture number, segment, t)] (a half-written last line is skipped)."""
    out = []
    try:
        with (video / "frames.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                try:
                    out.append((int(row["frame"]), int(row["segment"]), float(row["t"])))
                except (TypeError, ValueError, KeyError):
                    continue
    except OSError:
        return []
    return out


def finished_segments(video: Path) -> set[str]:
    """The segment files ffmpeg has finished (segments.csv), e.g. {"seg_00011.mkv"}."""
    try:
        text = (video / "segments.csv").read_text(encoding="utf-8")
    except OSError:
        return set()
    return {line.split(",")[0].strip() for line in text.splitlines() if line.strip()}


@dataclass(frozen=True)
class Piece:
    segment: int
    first: int  # position of the first picture in the segment (0-899)
    last: int  # position of the last picture

    @property
    def file(self) -> str:
        return f"seg_{self.segment:05d}.mkv"


def plan_pieces(
    frames: list[tuple[int, int, float]], start_t: float, end_t: float, per_segment: int = 900
) -> list[Piece]:
    """The pictures with start_t <= t <= end_t, as one piece per segment."""
    pieces: dict[int, list[int]] = {}
    for number, segment, t in frames:
        if start_t <= t <= end_t:
            position = number - segment * per_segment
            pieces.setdefault(segment, [position, position])
            pieces[segment][0] = min(pieces[segment][0], position)
            pieces[segment][1] = max(pieces[segment][1], position)
    return [Piece(s, a, b) for s, (a, b) in sorted(pieces.items())]


def ready(pieces: list[Piece], video: Path, recording_done: bool) -> bool:
    """Can the clip be cut now? Every segment it needs must be finished (or the recording
    has ended: then every segment on the disk is complete)."""
    if not pieces:
        return recording_done
    if recording_done:
        return True
    done = finished_segments(video)
    return all(p.file in done for p in pieces)


def concat_list(video: Path, pieces: list[Piece], fps: float) -> str:
    """ffmpeg's concat list: each segment's file with its in and out points (seconds from
    the segment's start: the segments restart their clocks at 0, picture k at k / fps)."""
    lines = ["ffconcat version 1.0"]
    for p in pieces:
        path = str((video / p.file).resolve()).replace("'", "'\\''")
        lines += [f"file '{path}'", f"inpoint {p.first / fps:.3f}",
                  f"outpoint {(p.last + 1) / fps:.3f}"]  # fmt: skip
    return "\n".join(lines) + "\n"


def cut(
    ffmpeg: str,
    nice: str | None,
    video: Path,
    job: ClipJob,
    frames: list[tuple[int, int, float]],
    fps: float = 15.0,
    per_segment: int = 900,
) -> Path:
    """Make <folder>/<name>_road.mp4 (+ .json). Returns the .mp4. RoadClipError if it cannot."""
    pieces = plan_pieces(frames, job.start_t, job.end_t, per_segment)
    pieces = [p for p in pieces if (video / p.file).is_file()]  # deleted (disk limit): skip
    if not pieces:
        raise RoadClipError(f"no road video between {job.start_t:.1f} and {job.end_t:.1f} s")
    job.folder.mkdir(parents=True, exist_ok=True)
    mp4 = job.folder / f"{job.name}_road.mp4"
    listing = job.folder / f".{job.name}_road.txt"
    temporary = mp4.with_name(mp4.name + ".tmp")
    listing.write_text(concat_list(video, pieces, fps), encoding="utf-8")
    head = [nice, "-n", "19"] if nice else []
    command = [*head, ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0:v", "-c", "copy",
               "-movflags", "+faststart", "-f", "mp4", str(temporary)]  # fmt: skip
    try:
        done = subprocess.run(command, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        temporary.unlink(missing_ok=True)
        raise RoadClipError(f"ffmpeg: {error}") from error
    finally:
        listing.unlink(missing_ok=True)
    if done.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise RoadClipError(f"ffmpeg: {done.stderr.decode(errors='replace')[-300:]}")
    with temporary.open("rb") as file:
        os.fsync(file.fileno())
    os.replace(temporary, mp4)
    times = [t for _, s, t in frames if job.start_t <= t <= job.end_t]
    info = {
        "name": job.name,
        "file": mp4.name,
        "camera": "road",
        "asked_start_t": round(job.start_t, 2),
        "asked_end_t": round(job.end_t, 2),
        "start_t": round(min(times), 2),
        "end_t": round(max(times), 2),
        "pictures": len(times),
        "segments": [p.file for p in pieces],
        "note": "H.264 copied from the road recording (no re-encoding); it may start up to "
        "1 s before start_t (the key picture before it)",
    }
    write_safely(job.folder / f"{job.name}_road.json", lambda f: json.dump(info, f, indent=1))
    sync_folder(job.folder)
    return mp4
