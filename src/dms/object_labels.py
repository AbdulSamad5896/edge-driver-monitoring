"""Class names of the object detectors, and what each name means to the DMS (Stage 4).

A detection model only outputs class NUMBERS: 0, 1, 2, ... Which number means which object
was decided when the model was trained, and the .hef file does not store the names. So the
program must be told the list of names, in the training order. Two lists are built in:

    coco  - the 80 classes of the COCO dataset. Hailo's ready-made yolov8s.hef was trained on
            them; number 67 is "cell phone". COCO has no cigarette and no seatbelt.
    dms   - our own model (Parts 6 to 8 of the guide): phone, cigarette, seatbelt. The order
            MUST match the names in the data.yaml it was trained with - build_dataset.py
            writes that file from DMS_LABELS, so both always agree.

Different names can mean the same thing to the DMS ("cell phone" in COCO, "phone" in ours),
so every name we care about is mapped to an ObjectKind. All other names (person, cup, ...)
map to nothing and are ignored by the behaviour rules.
"""

from __future__ import annotations

from enum import StrEnum


class ObjectKind(StrEnum):
    """The three kinds of object the DMS reasons about."""

    PHONE = "phone"
    CIGARETTE = "cigarette"
    SEATBELT = "seatbelt"


DMS_LABELS = ("phone", "cigarette", "seatbelt")  # our model, in training order

COCO_LABELS = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)  # fmt: skip

LABEL_SETS = {"dms": DMS_LABELS, "coco": COCO_LABELS}

KIND_BY_LABEL = {
    "phone": ObjectKind.PHONE,
    "cell phone": ObjectKind.PHONE,
    "cigarette": ObjectKind.CIGARETTE,
    "seatbelt": ObjectKind.SEATBELT,
}


def kind_of(label: str) -> ObjectKind | None:
    """The ObjectKind a class name stands for, or None if the DMS does not care about it."""
    return KIND_BY_LABEL.get(label)


def kinds_in(labels: tuple[str, ...]) -> frozenset[ObjectKind]:
    """Which kinds a model with these class names can see at all."""
    return frozenset(kind for kind in map(kind_of, labels) if kind is not None)
