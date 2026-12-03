"""Driver ID in the car (0.9.0): recognise the driver once, greet them, remember who drove.

driver_monitor.py calls only three things here, so this feature lives in its own file:

    session, line = start_driver_id(args, analyzer.embedder, note)   before the first frame
    lines = session.update(t, image, face, speed, player)            every frame
    session.record() / session.describe_run() / session.status_text() for files and report

update() hands each frame to the DriverIdentifier (face_id.py) until it decides; then:

    1. a terminal line:  "  12.40 s   driver: Abdul (score 0.62, 6 looks in 2.1 s)"
    2. unknown / unverified driver: the 5 sharpest faces -> recordings/driveN_driverid/
       (for the portal's "who drove?"; an ENROLLED driver's face is never saved)
    3. the greeting sentence (greeting.py, from the driver's recent trips) is made by the
       Speaker in its own thread, then handed to the player, which plays it only when no
       alert is playing or waiting - any alert cuts it short (alert_player.py)

Nothing here can stop a drive or change an alert: every failure becomes a line of text.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from dms.face_detection import FaceDetection
from dms.face_id import (
    LOOKS,
    SIMULATED_LOOKS,
    DriverIdentifier,
    DriverStore,
    FaceEmbedder,
    FaceIdError,
    Identity,
    IdStatus,
)
from dms.greeting import clock_is_set, greeting
from dms.safe_files import write_image_safely
from dms.trips import load_trips, trips_of
from dms.voice import Message, Speaker, choose_engine

MAX_FACES_SAVED = 5


class DriverIdSession:
    def __init__(
        self,
        identifier: DriverIdentifier,
        speaker: Speaker,
        prefix: Path | None,
        trips_folder: Path,
    ) -> None:
        self.identifier = identifier
        self.speaker = speaker
        self.prefix = prefix  # None with --no-files
        self.trips_folder = trips_folder
        self.greetings: list[str] = []

    def update(
        self,
        t: float,
        image: np.ndarray,
        face: FaceDetection | None,
        speed_kmh: float | None,
        player: Any,
    ) -> list[str]:
        lines: list[str] = []
        decided = self.identifier.offer(t, image, face, speed_kmh)
        if decided is not None:
            lines.append(f"  {t:7.2f} s   driver: {decided.describe()}")
            if self._same_driver_again(decided):  # 0.9.9 part 3: greeted once is enough
                lines.append(f"  {t:7.2f} s   the same driver again - not greeted a second time")
            else:
                lines += self._save_faces(t, decided)
                lines += self._greet(t, decided)
        for item in self.speaker.ready():
            if isinstance(item, Message):
                player.say(item)
            else:
                lines.append(f"  {t:7.2f} s   ! greeting not spoken - {item}")
        return lines

    def _same_driver_again(self, identity: Identity) -> bool:
        """0.9.9 part 3: the seat looked empty (no face for a while, parked - e.g. looking
        down), so the driver was identified again: the same known driver -> no greeting."""
        decisions = self.identifier.decisions
        if identity.status != IdStatus.KNOWN or identity.driver_id is None or len(decisions) < 2:
            return False
        before = decisions[-2]
        return before.status == IdStatus.KNOWN and before.driver_id == identity.driver_id

    def _save_faces(self, t: float, identity: Identity) -> list[str]:
        if identity.status == IdStatus.KNOWN or self.prefix is None:
            return []
        folder = self.prefix.with_name(f"{self.prefix.name}_driverid")
        saved = 0
        for number, face in enumerate(self.identifier.best_faces()[:MAX_FACES_SAVED], 1):
            if write_image_safely(folder / f"{t:06.1f}_{identity.status}_{number}.jpg", face):
                saved += 1
        return [f"  {t:7.2f} s   {saved} faces of the {identity.status} driver saved: {folder}/"]

    def _greet(self, t: float, identity: Identity) -> list[str]:
        trips = []
        if identity.driver_id is not None:
            current = self.prefix.name if self.prefix is not None else None
            trips = trips_of(load_trips(self.trips_folder), identity.driver_id, current)
        now = datetime.now().astimezone()
        text, rule = greeting(identity, trips, now, clock_is_set(now))
        self.greetings.append(text)
        self.speaker.say(text)
        how = "printed only (no voice)" if self.speaker.engine == "none" else "being spoken"
        return [f'  {t:7.2f} s   greeting ({rule}, {how}): "{text}"']

    # --- for the files, the preview and the report ----------------------------------------

    def record(self) -> dict[str, Any] | None:
        identity = self.identifier.identity
        return identity.record() if identity is not None else None

    def status_text(self) -> str:
        identity = self.identifier.identity
        if identity is None or self.identifier.looking:
            return "looking..."
        if identity.status == IdStatus.KNOWN:
            return f"{identity.name}"
        return {"unknown": "Unknown driver", "unverified": "Not sure"}[str(identity.status)]

    def describe_run(self) -> str:
        line = self.identifier.describe_run()
        if self.identifier.rejected:
            why = ", ".join(f"{k} {v}" for k, v in sorted(self.identifier.rejected.items()))
            line += f"; looks not used: {why}"
        return line


def driver_id_choice(args: argparse.Namespace) -> Path | None:
    """--driver-id: auto = the Hailo model if it is there (with --simulated: simulated)."""
    from dms.face_id import DEFAULT_MODEL

    value = getattr(args, "driver_id", "off")
    if value == "off":
        return None
    if value == "auto":
        if getattr(args, "simulated", False):
            return Path("simulated")
        return DEFAULT_MODEL if DEFAULT_MODEL.is_file() else None
    return Path(value)


def start_driver_id(
    args: argparse.Namespace, embedder: FaceEmbedder | None, note: str
) -> tuple[DriverIdSession | None, str]:
    """The session, or None and why (shown on the "Driver ID" start line)."""
    if embedder is None:
        return None, note
    try:
        store = DriverStore(args.drivers)
    except FaceIdError as error:
        return None, f"off ({error})"
    looks = SIMULATED_LOOKS if getattr(args, "simulated", False) else LOOKS
    identifier = DriverIdentifier(embedder, store, None, looks)
    if not identifier.drivers:
        others = len(store.profiles)
        why = (
            f"{others} enrolled with another model - enrol again"
            if others
            else "nobody enrolled - python -m dms.driver_enrol --name YOU"
        )
        return None, f"off ({why})"
    engine, voice_line = choose_engine(getattr(args, "voice", "auto"))
    prefix = None if args.no_files else args.prefix
    session = DriverIdSession(identifier, Speaker(engine), prefix, args.prefix.parent)
    names = ", ".join(p.name for p in identifier.drivers)
    return session, f"{embedder.describe()}, enrolled: {names}; voice: {voice_line}"
