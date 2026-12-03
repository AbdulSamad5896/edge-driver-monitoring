"""A pretend object detector that acts out a scripted drive (Stage 4).

Like ScriptedDriverModel (Stage 3), it ignores the picture and answers what a real YOLO +
NMS model would answer for a scripted scene - in exactly HailoRT's "NMS by class" layout.
Everything after the model (decoding, zones, evidence over time, conditions) runs for real.

encode_nms_by_class() is decode_nms_by_class() run backwards. If the two agree, the
decoder reads HailoRT's layout the way it is written.

One minute of script, repeated, on top of Stage 3's scripted driver (same timeline):

    0 - 15 s     no seatbelt yet (the driver buckles up at 15 s)
    3 - 12 s     a cigarette at the mouth - the detector misses it in 2 of every 5 frames
    33.5 - 41.5  a phone in the hand, below the face - missed in 1 of every 5 frames
                 (Stage 3's script looks down at 34 s and 38.5 s: at the phone)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from dms.inference import InferenceModel
from dms.object_detection import BOX_NUMBERS, letterbox_geometry
from dms.object_labels import DMS_LABELS, kind_of

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels
ScriptedObject = tuple[str, Box, float]  # label, box, score
NormalizedBox = tuple[float, float, float, float, float]  # y_min, x_min, y_max, x_max, score

# Where things are, in frame pixels. Stage 2's simulated face fills about x 500-780,
# y 160-520 (and sways 120 px left and right).
SEATBELT_BOX = (560.0, 480.0, 880.0, 720.0)  # the strap, from shoulder to hip
CIGARETTE_BOX = (690.0, 425.0, 770.0, 445.0)  # small and thin, at the mouth
# held in the hand, below the face. Update 0.7.13: as big as a real phone next to the
# simulated face (280 px wide): 245 px long = 0.875 face widths (was 130 px = 0.46, smaller
# than any real phone of drive 20 and now below the phone size check of 0.5)
PHONE_BOX = (600.0, 470.0, 730.0, 715.0)


def default_object_script(t: float, frame: int) -> list[ScriptedObject]:
    """What the detector reports at script time t (frame = frame number, for misses)."""
    t = t % 60.0
    objects: list[ScriptedObject] = []
    if t >= 15.0:
        objects.append(("seatbelt", SEATBELT_BOX, 0.72))
    if 3.0 <= t < 12.0 and frame % 5 not in (1, 3):
        objects.append(("cigarette", CIGARETTE_BOX, 0.55))
    if 33.5 <= t < 41.5 and frame % 5 != 0:
        objects.append(("phone", PHONE_BOX, 0.82))
    return objects


def encode_nms_by_class(per_class: list[list[NormalizedBox]], max_boxes: int) -> np.ndarray:
    """The flat float32 list HailoRT would return for these boxes (see object_detection.py)."""
    flat = np.zeros(len(per_class) * (1 + BOX_NUMBERS * max_boxes), dtype=np.float32)
    offset = 0
    for boxes in per_class:
        if len(boxes) > max_boxes:
            raise ValueError(f"{len(boxes)} boxes, but at most {max_boxes} fit")
        flat[offset] = len(boxes)
        offset += 1
        for box in boxes:
            flat[offset : offset + BOX_NUMBERS] = box
            offset += BOX_NUMBERS
    return flat


def to_model_box(box: Box, score: float, frame_size: tuple[int, int], size: int) -> NormalizedBox:
    """A frame-pixel box as the model sees it: letterboxed, then divided by the square size."""
    geometry = letterbox_geometry(frame_size[0], frame_size[1], size)
    x1, y1, x2, y2 = box
    return (
        (y1 * geometry.scale + geometry.pad_y) / size,
        (x1 * geometry.scale + geometry.pad_x) / size,
        (y2 * geometry.scale + geometry.pad_y) / size,
        (x2 * geometry.scale + geometry.pad_x) / size,
        score,
    )


class ScriptedObjectModel(InferenceModel):
    """Pretends to be a YOLO + NMS .hef, acting out `script` at `fps` frames per second."""

    def __init__(
        self,
        labels: tuple[str, ...] = DMS_LABELS,
        script: Callable[[float, int], list[ScriptedObject]] = default_object_script,
        fps: float = 30.0,
        frame_size: tuple[int, int] = (1280, 720),
        input_size: int = 640,
        max_boxes: int = 100,
    ) -> None:
        super().__init__("scripted yolov8s", (input_size, input_size, 3))
        self.labels = labels
        self.script = script
        self.fps = fps
        self.frame_size = frame_size
        self.max_boxes = max_boxes
        self.calls = 0

    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        frame = self.calls
        self.calls += 1
        per_class: list[list[NormalizedBox]] = [[] for _ in self.labels]
        size = self.input_shape[0]
        for label, box, score in self.script(frame / self.fps, frame):
            class_id = self._class_for(label)
            if class_id is not None:
                per_class[class_id].append(to_model_box(box, score, self.frame_size, size))
        return {"simulated/nms": encode_nms_by_class(per_class, self.max_boxes)}

    def _class_for(self, label: str) -> int | None:
        """The class number that stands for the same KIND of object in this model's labels.

        With COCO labels a scripted "phone" becomes "cell phone" (number 67), and a cigarette
        or a seatbelt is never reported: COCO has no such class.
        """
        kind = kind_of(label)
        return next((i for i, name in enumerate(self.labels) if kind_of(name) == kind), None)
