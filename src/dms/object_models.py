"""Two object models that take turns: COCO for the phone, ours for cigarette and seatbelt.

Your phone tests (two-models update) measured the two models on the same camera:

    model                          phone seen (2 minutes, phone at the ear and in the lap)
    our dms_objects.hef (Stage 4)    8 of 1,797 object frames
    Hailo's yolov8s.hef (COCO)     479 of 1,795 object frames

Our model was trained on photos from the internet, and hardly ever recognises a phone in
your car. COCO's "cell phone" was learned from 118,000 everyday photos and finds it. But
COCO has no cigarette and no seatbelt - for those we still need our model. So both run, by
turns, on the frames where one object model ran before:

    frame         0      2      4      6      8     ...    (--object-every 2)
    model        ours   COCO   ours   COCO   ours
    judges       cigarette, seatbelt | phone

Update 0.7.9 - the driver view (driver_view.py): each model can look at a square around the
driver instead of the whole frame - which one, models/object_view.json says (written by
dms.smoke_collect after it measured both on your car). Without it: the whole frame.

The cost per frame stays exactly what it was (one object model every 2nd frame, about
22 ms), and each model still looks about 7 times a second - enough for rules that count
seconds (phone: 60 % of 3 s). The BehaviourTracker keeps each kind's evidence from the model
that judges it (behaviours.py).

ObjectModels has the same shape as an ObjectDetector - detect(), kinds, describe() - so
driver_monitor and calibrate call it exactly as before.
"""

from __future__ import annotations

import numpy as np

from dms.driver_view import PixelBox, ViewChoice, crop, to_frame
from dms.object_detection import ObjectDetector, ObjectResult
from dms.object_labels import ObjectKind


def only(result: ObjectResult, kinds: frozenset[ObjectKind]) -> ObjectResult:
    """The same result, judging only `kinds`: other DMS kinds are dropped (they are the
    other model's job); detections that mean nothing to the DMS (a person, a chair) stay,
    for the picture."""
    kept = tuple(d for d in result.detections if d.kind is None or d.kind in kinds)
    return ObjectResult(kept, frozenset(kinds), result.frame_size, result.timings_ms)


class ObjectModels:
    """One object model, or two that take turns (main for most kinds, phone for phones)."""

    def __init__(
        self,
        main: ObjectDetector,
        phone: ObjectDetector | None = None,
        views: ViewChoice | None = None,
    ) -> None:
        if phone is not None and ObjectKind.PHONE not in phone.kinds:
            raise ValueError(f"the phone model {phone.describe()} cannot see phones")
        self.main = main
        self.phone = phone
        self.views = views or ViewChoice()
        # What each model judges. With a phone model, the main model's phones are ignored.
        self.main_kinds = main.kinds - {ObjectKind.PHONE} if phone is not None else main.kinds
        self.phone_kinds = frozenset({ObjectKind.PHONE})
        self.calls = 0

    @property
    def kinds(self) -> frozenset[ObjectKind]:
        """Every kind that one of the models judges."""
        return self.main_kinds | (self.phone_kinds if self.phone is not None else frozenset())

    @property
    def labels(self) -> tuple[str, ...]:
        return self.main.labels

    def wants_view(self) -> bool:
        """Does the model whose turn is NEXT look at the driver view?"""
        if self.phone is not None and self.calls % 2 == 1:
            return self.views.phone == "driver"
        return self.views.main == "driver"

    def detect(self, frame_bgr: np.ndarray, view: PixelBox | None = None) -> ObjectResult:
        """Run the model whose turn it is (always the main one without a phone model).

        view (update 0.7.9): the square around the driver (driver_view.DriverView), or None.
        A model looks at it only if models/object_view.json chose the driver view for it.
        """
        turn = self.calls
        self.calls += 1
        if self.phone is None:
            return self.run(self.main, frame_bgr, view if self.views.main == "driver" else None)
        if turn % 2 == 0:
            main_view = view if self.views.main == "driver" else None
            return only(self.run(self.main, frame_bgr, main_view), self.main_kinds)
        phone_view = view if self.views.phone == "driver" else None
        return only(self.run(self.phone, frame_bgr, phone_view), self.phone_kinds)

    @staticmethod
    def run(detector: ObjectDetector, frame_bgr: np.ndarray, view: PixelBox | None) -> ObjectResult:
        """One model on the whole frame (view None) or on the square - boxes in frame pixels."""
        if view is None:
            return detector.detect(frame_bgr)
        frame_size = (frame_bgr.shape[1], frame_bgr.shape[0])
        return to_frame(detector.detect(crop(frame_bgr, view)), view, frame_size)

    def describe(self) -> str:
        if self.phone is None:
            text = self.main.describe()
            uses_view = self.views.main == "driver"
        else:
            text = f"{self.main.describe()} + {self.phone.describe()} for the phone, by turns"
            uses_view = "driver" in (self.views.main, self.views.phone)
        return f"{text}; {self.views.describe()}" if uses_view else text
