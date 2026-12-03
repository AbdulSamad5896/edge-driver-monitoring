"""Object detection with a YOLO model whose NMS runs inside HailoRT (Stage 4).

The model looks at the whole frame (640x640) and answers: which objects, where, how sure.
Unlike SCRFD in Stage 2, the hard part of decoding - turning thousands of raw guesses into a
few boxes, and Non-Maximum Suppression (NMS) - is already done by HailoRT on the Pi's CPU,
because the .hef was compiled with `nms_postprocess` (see the guide, Part 2). What comes out
is one flat list of float32 numbers in HailoRT's "NMS by class" layout:

    for class 0, then class 1, ... (one block per class, packed one after the other):
        count                                   how many boxes this class has (as a float)
        y_min, x_min, y_max, x_max, score       count times - corners from 0 to 1, score 0 to 1

    e.g. 3 classes:  [1, .5,.2,.7,.4,.9,   0,   2, .1,.1,.3,.2,.8, .6,.6,.9,.9,.5,   0 0 0 ...]
                      phone: 1 box         cig. seatbelt: 2 boxes                  unused rest

The buffer always has room for the maximum number of boxes per class (100 for Hailo's
yolov8 models): classes x (1 + 5 x 100) numbers. Only the beginning is used.

    frame 1280x720 --centred letterbox--> 640x640 RGB --> model + NMS --> flat list
          ^                                                                  |
          +---- undo the letterbox <---- ObjectDetection boxes <-- decode ---+
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from dms.inference import InferenceModel, ModelError
from dms.object_labels import ObjectKind, kind_of, kinds_in

BOX_NUMBERS = 5  # y_min, x_min, y_max, x_max, score
PAD_GREY = 114  # the grey YOLO models are trained with around letterboxed pictures


@dataclass(frozen=True)
class ObjectDetection:
    """One object, in the pixel coordinates of the camera frame."""

    label: str  # the class name, e.g. "cell phone"
    kind: ObjectKind | None  # what it means to the DMS, or None if nothing
    score: float  # 0 to 1
    box: tuple[float, float, float, float]  # x1, y1 (top-left), x2, y2 (bottom-right)


@dataclass(frozen=True)
class ObjectResult:
    """Everything the object detector found in one frame."""

    detections: tuple[ObjectDetection, ...]  # best score first
    kinds: frozenset[ObjectKind]  # the kinds this model CAN see, found or not
    frame_size: tuple[int, int]  # width, height of the frame the boxes belong to
    timings_ms: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------
# Before the model: the centred letterbox
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Letterbox:
    """How a frame is fitted into the square: model pixel = frame pixel * scale + pad."""

    scale: float
    pad_x: int
    pad_y: int
    new_width: int
    new_height: int


def letterbox_geometry(width: int, height: int, size: int) -> Letterbox:
    """Shrink to fit, keep the shape, and centre the picture in the square."""
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    pad_x, pad_y = (size - new_width) // 2, (size - new_height) // 2  # half the empty space
    return Letterbox(scale, pad_x, pad_y, new_width, new_height)


def letterbox_centered(frame_bgr: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    """The frame as a size x size RGB square: centred, grey bars above and below.

    Different from Stage 2's letterbox (top-left, black) on purpose: YOLO models are
    trained by Ultralytics with the picture CENTRED on grey 114, and Hailo's own apps feed
    them the same way. A model sees best what looks like its training pictures.
    """
    height, width = frame_bgr.shape[:2]
    geometry = letterbox_geometry(width, height, size)
    resized = cv2.resize(
        frame_bgr, (geometry.new_width, geometry.new_height), interpolation=cv2.INTER_LINEAR
    )
    square = np.full((size, size, 3), PAD_GREY, dtype=np.uint8)
    top, left = geometry.pad_y, geometry.pad_x
    square[top : top + geometry.new_height, left : left + geometry.new_width] = cv2.cvtColor(
        resized, cv2.COLOR_BGR2RGB
    )
    return square, geometry


# ---------------------------------------------------------------------------------------
# After the model: read HailoRT's "NMS by class" list
# ---------------------------------------------------------------------------------------


def nms_layout(size: int, num_classes: int) -> int:
    """Max boxes per class that a buffer of `size` numbers holds - or a ModelError.

    size = classes x (1 + 5 x max_boxes). If that does not work out to a whole number, the
    model and the list of class names do not belong together.
    """
    per_class, remainder = divmod(size, num_classes)
    if remainder or per_class < 1 or (per_class - 1) % BOX_NUMBERS:
        raise ModelError(
            f"the model's output ({size} numbers) does not fit {num_classes} classes - "
            "wrong --object-labels for this .hef?"
        )
    return (per_class - 1) // BOX_NUMBERS


def decode_nms_by_class(
    flat: np.ndarray, num_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn the flat list into class numbers (N,), boxes (N, 4) and scores (N,).

    Boxes stay as HailoRT gives them: y_min, x_min, y_max, x_max, from 0 to 1 of the
    model's input square. The same walk HailoRT's own Python code does when it converts
    this buffer (hailo_platform, output_raw_buffer_to_nms_format_single_frame).
    """
    flat = np.asarray(flat, dtype=np.float32).reshape(-1)
    max_boxes = nms_layout(flat.size, num_classes)
    classes, boxes, scores = [], [], []
    offset = 0
    for class_id in range(num_classes):
        count = int(flat[offset])
        offset += 1
        if not 0 <= count <= max_boxes:
            raise ModelError(f"class {class_id} claims {count} boxes (at most {max_boxes})")
        block = flat[offset : offset + count * BOX_NUMBERS].reshape(count, BOX_NUMBERS)
        offset += count * BOX_NUMBERS
        classes.append(np.full(count, class_id))
        boxes.append(block[:, :4])
        scores.append(block[:, 4])
    return np.concatenate(classes), np.concatenate(boxes), np.concatenate(scores)


def find_nms_output(outputs: dict[str, np.ndarray]) -> np.ndarray:
    """The model must have exactly one output: the NMS list (a 1-dimensional array)."""
    flat = [array for array in outputs.values() if array.ndim == 1]
    if len(outputs) != 1 or len(flat) != 1:
        shapes = sorted(tuple(array.shape) for array in outputs.values())
        raise ModelError(
            f"expected one NMS output (a flat list), got outputs of shapes {shapes} - was the "
            "model compiled with nms_postprocess, like Hailo's yolov8 models?"
        )
    return flat[0]


# ---------------------------------------------------------------------------------------
# The detector: letterbox + model + decoding
# ---------------------------------------------------------------------------------------


class ObjectDetector:
    """Finds objects in a camera frame with a YOLO + NMS model (real or simulated)."""

    def __init__(
        self,
        model: InferenceModel,
        labels: tuple[str, ...],
        score_threshold: float = 0.25,
        max_objects: int = 20,
        label_min_scores: dict[str, float] | None = None,
    ) -> None:
        height, width, _ = model.input_shape
        if height != width:
            raise ModelError(f"expected a square detection model, {model.name} is {width}x{height}")
        self.model = model
        self.labels = labels
        self.kinds = kinds_in(labels)
        self.size = height
        self.score_threshold = score_threshold
        self.max_objects = max_objects
        # 0.9.9 part 6: a label can have its own lower threshold (the road model's stop
        # signs from 0.25; every other label keeps score_threshold)
        self.label_min_scores = dict(label_min_scores or {})
        self._lowest = min([score_threshold, *self.label_min_scores.values()])

    def describe(self) -> str:
        return f"{self.model.name} ({len(self.labels)} classes)"

    def detect(self, frame_bgr: np.ndarray) -> ObjectResult:
        """All objects above the score threshold, best first, in frame pixels."""
        start = time.perf_counter()
        square, geometry = letterbox_centered(frame_bgr, self.size)
        prepared = time.perf_counter()
        outputs = self.model.infer(square)
        inferred = time.perf_counter()

        classes, boxes, scores = decode_nms_by_class(find_nms_output(outputs), len(self.labels))
        frame_height, frame_width = frame_bgr.shape[:2]
        order = np.argsort(scores)[::-1]  # best score first
        detections = []
        for i in order[: self.max_objects]:
            if scores[i] < self._lowest:
                break  # sorted: every later score is lower still
            label = self.labels[int(classes[i])]
            if scores[i] < self.label_min_scores.get(label, self.score_threshold):
                continue
            y1, x1, y2, x2 = boxes[i] * self.size  # 0..1 -> model pixels
            # Undo the letterbox: remove the grey bar, then undo the shrinking.
            frame_box = (
                float(np.clip((x1 - geometry.pad_x) / geometry.scale, 0, frame_width)),
                float(np.clip((y1 - geometry.pad_y) / geometry.scale, 0, frame_height)),
                float(np.clip((x2 - geometry.pad_x) / geometry.scale, 0, frame_width)),
                float(np.clip((y2 - geometry.pad_y) / geometry.scale, 0, frame_height)),
            )
            detections.append(ObjectDetection(label, kind_of(label), float(scores[i]), frame_box))
        decoded = time.perf_counter()

        timings = {
            "prepare": (prepared - start) * 1000,
            "model": (inferred - prepared) * 1000,
            "decode": (decoded - inferred) * 1000,
            "total": (decoded - start) * 1000,
        }
        return ObjectResult(tuple(detections), self.kinds, (frame_width, frame_height), timings)
