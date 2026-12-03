"""Automated tests for dms.face_detection (SCRFD decoding). No Hailo chip needed."""

import numpy as np
import pytest

from dms.face_detection import (
    FaceDetector,
    anchor_centers,
    box_iou,
    decode_scrfd,
    letterbox,
    non_max_suppression,
)
from dms.inference import InferenceModel, ModelError
from dms.simulated_models import SimulatedDetectorModel, encode_scrfd_face, keypoints_for_box

# --- letterbox -------------------------------------------------------------------------------


def test_letterbox_keeps_the_shape_and_flips_to_rgb():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :, 0] = 200  # blue, in Blue-Green-Red order
    square, scale = letterbox(frame, 640)
    assert square.shape == (640, 640, 3)
    assert scale == pytest.approx(0.5)
    assert square[100, 100].tolist() == [0, 0, 200]  # now red-green-BLUE: blue is last
    assert square[360:].max() == 0  # below the picture: black padding


# --- anchors and decoding ----------------------------------------------------------------------


def test_anchor_centers_order():
    centers = anchor_centers(640, 32)
    assert centers.shape == (20 * 20 * 2, 2)
    # each grid point twice, then the next point to the right, row by row
    assert centers[:5].tolist() == [[0, 0], [0, 0], [32, 0], [32, 0], [64, 0]]
    assert centers[40].tolist() == [0, 32]  # second row starts after 20 cells x 2 anchors


@pytest.mark.parametrize("box", [(100, 120, 140, 170), (250, 80, 390, 260), (40, 20, 520, 600)])
def test_decode_finds_exactly_the_encoded_face(box):
    keypoints = keypoints_for_box(box)
    outputs = encode_scrfd_face(box, keypoints, score=0.8)
    boxes, scores, points = decode_scrfd(outputs, 640, score_threshold=0.5)
    assert len(scores) == 1
    assert scores[0] == pytest.approx(0.8)
    assert boxes[0] == pytest.approx(box, abs=1e-3)
    assert points[0] == pytest.approx(keypoints, abs=1e-3)


def test_decode_ignores_low_scores():
    box = (100, 100, 200, 220)
    outputs = encode_scrfd_face(box, keypoints_for_box(box), score=0.3)
    boxes, scores, points = decode_scrfd(outputs, 640, score_threshold=0.5)
    assert boxes.shape == (0, 4) and scores.shape == (0,) and points.shape == (0, 5, 2)


def test_decode_rejects_outputs_of_another_model():
    with pytest.raises(ModelError, match="does not look like SCRFD"):
        decode_scrfd({"other": np.zeros((1, 1, 1404))}, 640, 0.5)


# --- non-maximum suppression ---------------------------------------------------------------


def test_box_iou():
    box = np.array([0, 0, 10, 10])
    others = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert box_iou(box, others) == pytest.approx([1.0, 50 / 150, 0.0])


def test_nms_keeps_the_best_of_each_face():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [300, 0, 400, 100]], dtype=float)
    scores = np.array([0.7, 0.9, 0.8])
    # boxes 0 and 1 are the same face: keep 1 (0.9). Box 2 is another face.
    assert non_max_suppression(boxes, scores, iou_threshold=0.4) == [1, 2]


# --- the whole detector --------------------------------------------------------------------


class FixedFaceModel(InferenceModel):
    """A pretend SCRFD that always reports the same faces (given in model pixels)."""

    def __init__(self, faces):
        super().__init__("fixed faces", (640, 640, 3))
        self.faces = faces

    def _run(self, image):
        merged = None
        for box, score in self.faces:  # each face is written to a different anchor, so add them
            outputs = encode_scrfd_face(box, keypoints_for_box(box), score)
            merged = outputs if merged is None else {n: merged[n] + a for n, a in outputs.items()}
        return merged


def test_detector_returns_frame_coordinates():
    box_in_model = (250, 80, 390, 260)
    detector = FaceDetector(FixedFaceModel([(box_in_model, 0.9)]))
    faces = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert len(faces) == 1
    # the frame was shrunk by 0.5 to fit 640x640, so frame pixels = model pixels / 0.5
    assert faces[0].box == pytest.approx((500, 160, 780, 520), abs=1e-3)
    assert faces[0].keypoints == pytest.approx(keypoints_for_box(box_in_model) * 2, abs=1e-3)
    assert set(detector.timings_ms) == {"prepare", "model", "decode"}


def test_detector_sorts_two_faces_by_score():
    small, large = ((40, 40, 140, 160), 0.6), ((400, 40, 520, 180), 0.95)
    detector = FaceDetector(FixedFaceModel([small, large]))
    faces = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert [round(face.score, 2) for face in faces] == [0.95, 0.6]


def test_detector_with_simulated_model_always_finds_one_face():
    detector = FaceDetector(SimulatedDetectorModel())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(5):
        faces = detector.detect(frame)
        assert len(faces) == 1
        x1, y1, x2, y2 = faces[0].box
        assert 0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720


def test_detector_rejects_a_non_square_model():
    class WideModel(InferenceModel):
        def _run(self, image):
            return {}

    with pytest.raises(ModelError, match="square"):
        FaceDetector(WideModel("wide", (360, 640, 3)))
