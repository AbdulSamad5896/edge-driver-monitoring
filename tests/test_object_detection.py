"""Automated tests for dms.object_detection, dms.object_labels and dms.simulated_objects."""

import numpy as np
import pytest

from dms.inference import InferenceModel, ModelError
from dms.object_detection import (
    ObjectDetector,
    decode_nms_by_class,
    find_nms_output,
    letterbox_centered,
    letterbox_geometry,
    nms_layout,
)
from dms.object_labels import COCO_LABELS, DMS_LABELS, ObjectKind, kinds_in
from dms.simulated_objects import (
    CIGARETTE_BOX,
    PHONE_BOX,
    ScriptedObjectModel,
    encode_nms_by_class,
)

FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def hailort_reference(raw, number_of_classes):
    """HailoRT 4.23's own converter for this layout, copied from hailo_platform's
    pyhailort.py (output_raw_buffer_to_nms_format_single_frame), names unchanged.
    Our decoder must agree with it - it is the definition of the format."""
    converted_output_frame = []
    offset = 0
    for _ in range(number_of_classes):
        class_bboxes_amount = int(raw[offset])
        offset += 1
        if class_bboxes_amount == 0:
            converted_output_frame.append(np.empty([0, 5]))
        else:
            converted_output_frame.append(
                raw[offset : offset + (5 * class_bboxes_amount)].reshape(class_bboxes_amount, 5)
            )
            offset += 5 * class_bboxes_amount
    return converted_output_frame


def test_label_lists():
    assert len(COCO_LABELS) == 80 and len(set(COCO_LABELS)) == 80
    assert COCO_LABELS[0] == "person" and COCO_LABELS[67] == "cell phone"
    assert kinds_in(COCO_LABELS) == {ObjectKind.PHONE}  # no cigarette, no seatbelt in COCO
    assert kinds_in(DMS_LABELS) == set(ObjectKind)


def test_letterbox_is_centred_on_grey():
    geometry = letterbox_geometry(1280, 720, 640)
    assert (geometry.scale, geometry.pad_x, geometry.pad_y) == (0.5, 0, 140)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = (255, 0, 0)  # pure blue in BGR
    square, _ = letterbox_centered(frame, 640)
    assert square.shape == (640, 640, 3)
    assert (square[:140] == 114).all() and (square[500:] == 114).all()  # grey bars
    assert tuple(square[320, 320]) == (0, 0, 255)  # the picture, now in RGB order


def test_decoding_a_hand_written_buffer():
    # 3 classes, room for 2 boxes each: 3 x (1 + 5 x 2) = 33 numbers. Phone: 1 box,
    # cigarette: none, seatbelt: 2 boxes, then the unused rest stays 0.
    raw = np.zeros(33, dtype=np.float32)
    raw[:18] = [1, .5, .2, .7, .4, .9, 0, 2, .1, .1, .3, .2, .8, .6, .6, .9, .9, .5]  # fmt: skip
    classes, boxes, scores = decode_nms_by_class(raw, 3)
    assert classes.tolist() == [0, 2, 2]
    assert scores.tolist() == pytest.approx([0.9, 0.8, 0.5])
    assert boxes[0].tolist() == pytest.approx([0.5, 0.2, 0.7, 0.4])  # y_min, x_min, y_max, x_max
    reference = hailort_reference(raw, 3)
    assert [len(r) for r in reference] == [1, 0, 2]
    assert np.allclose(np.vstack(reference)[:, :4], boxes)


def test_encode_and_decode_agree():
    per_class = [[(0.1, 0.2, 0.3, 0.4, 0.9)], [], [(0.5, 0.5, 0.9, 0.8, 0.7), (0, 0, 1, 1, 0.3)]]
    flat = encode_nms_by_class(per_class, max_boxes=100)
    assert flat.shape == (3 * 501,) and flat.dtype == np.float32
    classes, boxes, scores = decode_nms_by_class(flat, 3)
    assert classes.tolist() == [0, 2, 2]
    assert scores.tolist() == pytest.approx([0.9, 0.7, 0.3])
    assert np.allclose(np.vstack(hailort_reference(flat, 3))[:, 4], scores)


def test_the_buffer_size_must_fit_the_labels():
    assert nms_layout(80 * 501, 80) == 100  # Hailo's yolov8s.hef with COCO labels
    assert nms_layout(3 * 501, 3) == 100  # our model with our labels
    with pytest.raises(ModelError, match="--object-labels"):
        nms_layout(80 * 501, 3)  # COCO model, but told it has our 3 classes
    with pytest.raises(ModelError, match="--object-labels"):
        nms_layout(3 * 501, 80)


def test_a_broken_count_is_refused():
    raw = np.zeros(3 * 11, dtype=np.float32)
    raw[0] = 7  # more boxes than fit (2)
    with pytest.raises(ModelError, match="claims 7 boxes"):
        decode_nms_by_class(raw, 3)


def test_a_model_without_nms_is_refused():
    scrfd_like = {"a": np.zeros((80, 80, 2)), "b": np.zeros((80, 80, 8))}
    with pytest.raises(ModelError, match="nms_postprocess"):
        find_nms_output(scrfd_like)


def scripted_detector(labels=DMS_LABELS, script=None, **kwargs):
    model = ScriptedObjectModel(labels, script=script) if script else ScriptedObjectModel(labels)
    return ObjectDetector(model, labels, **kwargs)


def test_boxes_come_back_in_frame_pixels():
    detector = scripted_detector(script=lambda t, frame: [("phone", PHONE_BOX, 0.8)])
    result = detector.detect(FRAME)
    assert result.frame_size == (1280, 720)
    assert result.kinds == set(ObjectKind)
    [phone] = result.detections
    assert (phone.label, phone.kind) == ("phone", ObjectKind.PHONE)
    assert phone.box == pytest.approx(PHONE_BOX, abs=0.1)  # float32 rounding only
    assert phone.score == pytest.approx(0.8)
    assert set(result.timings_ms) == {"prepare", "model", "decode", "total"}


def test_best_score_first_and_threshold():
    objects = [("cigarette", CIGARETTE_BOX, 0.3), ("phone", PHONE_BOX, 0.9)]
    result = scripted_detector(script=lambda t, frame: objects).detect(FRAME)
    assert [d.label for d in result.detections] == ["phone", "cigarette"]
    strict = scripted_detector(script=lambda t, frame: objects, score_threshold=0.5)
    assert [d.label for d in strict.detect(FRAME).detections] == ["phone"]


def test_a_coco_model_sees_only_phones():
    objects = [("phone", PHONE_BOX, 0.9), ("cigarette", CIGARETTE_BOX, 0.9)]
    result = scripted_detector(COCO_LABELS, script=lambda t, frame: objects).detect(FRAME)
    assert result.kinds == {ObjectKind.PHONE}
    [phone] = result.detections
    assert (phone.label, phone.kind) == ("cell phone", ObjectKind.PHONE)


def test_the_default_script():
    model = ScriptedObjectModel()
    image = np.zeros((640, 640, 3), dtype=np.uint8)

    def labels_at(seconds):
        model.calls = round(seconds * 30) + 2  # frame number 2: no scripted misses
        classes, _, _ = decode_nms_by_class(model.infer(image)["simulated/nms"], 3)
        return sorted(DMS_LABELS[c] for c in classes)

    assert labels_at(1) == []  # no seatbelt yet
    assert labels_at(5) == ["cigarette"]
    assert labels_at(20) == ["seatbelt"]
    assert labels_at(35) == ["phone", "seatbelt"]


class TwoByThree(InferenceModel):
    def _run(self, image):
        return {}


def test_a_non_square_model_is_refused():
    with pytest.raises(ModelError, match="square"):
        ObjectDetector(TwoByThree("odd", (480, 640, 3)), DMS_LABELS)
