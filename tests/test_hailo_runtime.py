"""Automated tests for dms.hailo_runtime, with a pretend hailo_platform library.

The pretend library has only the classes and methods our code calls, with the same names
and behaviour as HailoRT 4.23's InferModel API. It also checks our code: buffers must be
C-contiguous with exactly the right shape, and formats must be set before configure().
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from dms.face_pipeline import open_face_analyzer
from dms.hailo_runtime import HailoDevice
from dms.inference import ModelError
from dms.object_detection import ObjectDetector
from dms.object_labels import COCO_LABELS

SCRFD_OUTPUTS = {
    f"scrfd_10g/conv{number}": (cells, cells, channels)
    for cells, numbers in ((80, (41, 42, 43)), (40, (49, 50, 51)), (20, (56, 57, 58)))
    for number, channels in zip(numbers, (2, 8, 20), strict=True)
}
FAKE_MODELS = {  # file name -> (input shape, {output name: shape})
    "scrfd_10g.hef": ((640, 640, 3), SCRFD_OUTPUTS),
    "face_landmarks_lite.hef": (
        (192, 192, 3),
        {"face_landmarks_lite/conv21": (1, 1, 1404), "face_landmarks_lite/conv25": (1, 1, 1)},
    ),
    # Stage 4: with NMS inside HailoRT, the output is one flat list. Its shape, as HailoRT
    # 4.23 reports it: classes x (1 + 5 x max boxes per class) = 80 x 501 for yolov8s.
    "yolov8s.hef": ((640, 640, 3), {"yolov8s/yolov8_nms_postprocess": (80 * 501,)}),
}


class FakeStream:
    """InferModel.InferStream: one input or output, before configure()."""

    def __init__(self, name, shape):
        self.name, self.shape, self.format_type = name, list(shape), None

    def set_format_type(self, format_type):
        self.format_type = format_type


class FakeBuffer:
    """ConfiguredInferModel.Bindings.InferStream: where one buffer is attached."""

    def __init__(self, stream):
        self.stream, self.buffer = stream, None

    def set_buffer(self, buffer):
        if not buffer.flags.c_contiguous:
            raise RuntimeError("Buffer must be C_CONTIGUOUS")  # what HailoRT says
        if list(buffer.shape) != self.stream.shape:
            raise RuntimeError(f"wrong buffer shape {buffer.shape}")
        self.buffer = buffer

    def get_buffer(self):
        return self.buffer


class FakeBindings:
    def __init__(self, model):
        self._input = FakeBuffer(model.input())
        self._outputs = {name: FakeBuffer(model.output(name)) for name in model.output_names}

    def input(self, name=""):
        return self._input

    def output(self, name=""):
        return self._outputs[name]


class FakeConfigured:
    def __init__(self, model):
        self.model, self.closed, self.runs = model, False, 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        FakeHailo.events.append(f"closed {self.model.file_name}")

    def create_bindings(self):
        return FakeBindings(self.model)

    def run(self, bindings, timeout):
        if FakeHailo.fail_on_run:
            raise RuntimeError("HAILO_TIMEOUT")
        assert timeout > 0 and len(bindings) == 1
        image = bindings[0].input().get_buffer()
        assert image.dtype == np.uint8
        self.runs += 1
        for name in self.model.output_names:
            # fill each output with the run number, so tests can tell runs apart
            bindings[0].output(name).get_buffer()[...] = self.runs * 0.001


class FakeInferModel:
    def __init__(self, path):
        self.file_name = Path(path).name
        input_shape, outputs = FAKE_MODELS[self.file_name]
        self._input = FakeStream("input_layer1", input_shape)
        self._outputs = {name: FakeStream(name, shape) for name, shape in outputs.items()}
        self.output_names = list(outputs)
        self.configured = None

    def input(self, name=""):
        return self._input

    def output(self, name=""):
        return self._outputs[name]

    @property
    def outputs(self):
        return list(self._outputs.values())

    def configure(self):
        assert self._input.format_type == "UINT8"
        assert all(o.format_type == "FLOAT32" for o in self._outputs.values())
        self.configured = FakeConfigured(self)
        return self.configured


class FakeVDevice:
    def __init__(self, params):
        if FakeHailo.fail_on_open:
            raise RuntimeError("HAILO_OUT_OF_PHYSICAL_DEVICES")
        self.params, self.models = params, []
        FakeHailo.last = self

    @staticmethod
    def create_params():
        return types.SimpleNamespace(scheduling_algorithm=None)

    def create_infer_model(self, path):
        if Path(path).name not in FAKE_MODELS:
            raise RuntimeError("HAILO_INVALID_HEF")
        model = FakeInferModel(path)
        self.models.append(model)
        return model

    def release(self):
        FakeHailo.events.append("released device")


class FakeHailo:
    """Settings and records shared by the pretend library, reset for every test."""

    fail_on_open = False
    fail_on_run = False
    events: list = []
    last = None


@pytest.fixture
def fake_hailo(monkeypatch, tmp_path):
    """Install the pretend library as 'hailo_platform' and create empty .hef files."""
    module = types.ModuleType("hailo_platform")
    module.VDevice = FakeVDevice
    module.FormatType = types.SimpleNamespace(UINT8="UINT8", FLOAT32="FLOAT32")
    module.HailoSchedulingAlgorithm = types.SimpleNamespace(ROUND_ROBIN="ROUND_ROBIN")
    monkeypatch.setitem(sys.modules, "hailo_platform", module)
    monkeypatch.setattr(FakeHailo, "fail_on_open", False)
    monkeypatch.setattr(FakeHailo, "fail_on_run", False)
    monkeypatch.setattr(FakeHailo, "events", [])
    for name in FAKE_MODELS:
        (tmp_path / name).write_bytes(b"not a real hef")
    return tmp_path


def test_loading_a_model(fake_hailo):
    with HailoDevice() as device:
        model = device.load(fake_hailo / "scrfd_10g.hef")
        assert FakeHailo.last.params.scheduling_algorithm == "ROUND_ROBIN"
        assert model.name == "scrfd_10g"
        assert model.input_shape == (640, 640, 3)
        assert model.output_shapes["scrfd_10g/conv41"] == (80, 80, 2)
        assert len(model.output_shapes) == 9


def test_infer_returns_float32_copies(fake_hailo):
    with HailoDevice() as device:
        model = device.load(fake_hailo / "face_landmarks_lite.hef")
        image = np.zeros((192, 192, 3), dtype=np.uint8)
        first = model.infer(image)
        second = model.infer(image)
    name = "face_landmarks_lite/conv21"
    assert first[name].dtype == np.float32 and first[name].shape == (1, 1, 1404)
    assert first[name][0, 0, 0] == pytest.approx(0.001)  # a copy: the second run did not change it
    assert second[name][0, 0, 0] == pytest.approx(0.002)


def test_a_flipped_view_is_made_contiguous(fake_hailo):
    with HailoDevice() as device:
        model = device.load(fake_hailo / "face_landmarks_lite.hef")
        bgr = np.zeros((192, 192, 3), dtype=np.uint8)
        model.infer(bgr[:, :, ::-1])  # the fake raises if the buffer is not contiguous


def test_a_wrong_image_is_refused(fake_hailo):
    with HailoDevice() as device:
        model = device.load(fake_hailo / "scrfd_10g.hef")
        with pytest.raises(ModelError, match="640, 640, 3"):
            model.infer(np.zeros((720, 1280, 3), dtype=np.uint8))


def test_a_missing_file_says_to_download_it(fake_hailo):
    with HailoDevice() as device:
        with pytest.raises(ModelError, match="download"):
            device.load(fake_hailo / "missing.hef")


def test_a_broken_file_mentions_the_model_zoo_version(fake_hailo):
    (fake_hailo / "broken.hef").write_bytes(b"")
    with HailoDevice() as device:
        with pytest.raises(ModelError, match="Model Zoo version"):
            device.load(fake_hailo / "broken.hef")


def test_a_failed_run_becomes_a_model_error(fake_hailo):
    with HailoDevice() as device:
        model = device.load(fake_hailo / "scrfd_10g.hef")
        FakeHailo.fail_on_run = True
        with pytest.raises(ModelError, match="failed on the Hailo chip"):
            model.infer(np.zeros((640, 640, 3), dtype=np.uint8))


def test_everything_is_released_in_order_even_after_an_error(fake_hailo):
    with pytest.raises(RuntimeError, match="something went wrong"):
        with HailoDevice() as device:
            device.load(fake_hailo / "scrfd_10g.hef")
            device.load(fake_hailo / "face_landmarks_lite.hef")
            raise RuntimeError("something went wrong")
    # newest model first, then the device itself
    assert FakeHailo.events == [
        "closed face_landmarks_lite.hef",
        "closed scrfd_10g.hef",
        "released device",
    ]


def test_no_device(fake_hailo):
    FakeHailo.fail_on_open = True
    with pytest.raises(ModelError, match="fw-control identify"):
        HailoDevice().open()


def test_no_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "hailo_platform", None)  # makes the import fail
    with pytest.raises(ModelError, match="hailo-all"):
        HailoDevice().open()


def test_load_before_open_is_an_error(fake_hailo):
    with pytest.raises(ModelError, match="not open"):
        HailoDevice().load(fake_hailo / "scrfd_10g.hef")


def test_an_nms_output_comes_back_as_a_flat_float32_copy(fake_hailo):
    """Stage 4: HailoModel returns its own buffer, copied - never get_buffer()'s list."""
    with HailoDevice() as device:
        model = device.load(fake_hailo / "yolov8s.hef")
        image = np.zeros((640, 640, 3), dtype=np.uint8)
        first, second = model.infer(image), model.infer(image)
    name = "yolov8s/yolov8_nms_postprocess"
    assert isinstance(first[name], np.ndarray) and first[name].shape == (40080,)
    assert first[name].dtype == np.float32
    assert first[name][0] == pytest.approx(0.001) and second[name][0] == pytest.approx(0.002)


def test_three_models_share_one_device(fake_hailo):
    """The face models and the object model on ONE VDevice, released newest first."""
    with HailoDevice() as device:
        device.load(fake_hailo / "scrfd_10g.hef")
        device.load(fake_hailo / "face_landmarks_lite.hef")
        detector = ObjectDetector(device.load(fake_hailo / "yolov8s.hef"), COCO_LABELS)
        # The pretend chip writes 0.001 everywhere: every class count reads as 0 boxes.
        result = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
        assert result.detections == () and len(FakeHailo.last.models) == 3
    assert FakeHailo.events == [
        "closed yolov8s.hef",
        "closed face_landmarks_lite.hef",
        "closed scrfd_10g.hef",
        "released device",
    ]


def test_the_whole_analyzer_on_the_pretend_chip(fake_hailo):
    """Real-shaped outputs, all near zero: the pipeline runs and finds no face."""
    with open_face_analyzer(
        fake_hailo / "scrfd_10g.hef", fake_hailo / "face_landmarks_lite.hef"
    ) as analyzer:
        result = analyzer.analyze(np.zeros((720, 1280, 3), dtype=np.uint8))
        assert analyzer.describe() == "scrfd_10g + face_landmarks_lite"
    assert result.faces == [] and result.driver is None and result.landmarks is None
    assert FakeHailo.events[-1] == "released device"
