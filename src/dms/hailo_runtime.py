"""Run compiled models (.hef files) on the Hailo-8 AI accelerator (Stage 2).

Two classes:

    HailoDevice  - the connection to the Hailo chip, shared by every model
    HailoModel   - one .hef file loaded onto that device, ready to run one image at a time

hailo_platform is HailoRT's Python library. apt installs it with hailo-all, so it exists
only on the Pi. It is imported inside HailoDevice.open(), not at the top of this file, so
the rest of the project (and its tests) still works on computers without it.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from dms.inference import InferenceModel, ModelError

INFER_TIMEOUT_MS = 1000  # one image takes a few milliseconds; a second means the chip is stuck

# Update 0.9.7: the scheduler's priorities, 0 (lowest) to 31 (highest); HailoRT's default is 16.
# When several models wait for the chip, the one with the higher priority goes first. The
# road model gets a LOWER one, so the driver's models never queue behind it.
PRIORITY_NORMAL = 16
PRIORITY_ROAD = 8


def import_hailo_platform() -> ModuleType:
    """Import HailoRT's Python library, or explain how to install it."""
    try:
        import hailo_platform
    except ImportError as error:
        raise ModelError(
            "hailo_platform is not available - run: sudo apt install -y dkms hailo-all, "
            "reboot, and keep the venv's --system-site-packages"
        ) from error
    return hailo_platform


class HailoDevice:
    """The Hailo-8 chip, opened as a HailoRT "virtual device" (VDevice).

    Use it with `with`: every model loaded through it is released when the block ends,
    and then the device itself.
    """

    def __init__(self) -> None:
        self._hailo: ModuleType | None = None
        self._vdevice: Any = None
        # ExitStack collects things that must be closed later and closes them all, newest
        # first, in one call - even if closing one of them fails.
        self._resources = ExitStack()

    def open(self) -> None:
        if self._vdevice is not None:
            return
        hailo = import_hailo_platform()
        params = hailo.VDevice.create_params()
        # The scheduler lets several models share the one chip: it switches the chip from
        # model to model by itself, so we can simply call each model when we need it.
        params.scheduling_algorithm = hailo.HailoSchedulingAlgorithm.ROUND_ROBIN
        try:
            self._vdevice = hailo.VDevice(params)
        except Exception as error:  # HailoRT raises several types; all mean "no device"
            raise ModelError(
                f"could not open the Hailo device ({error}) - check: hailortcli fw-control "
                "identify. Is another program using the Hailo chip?"
            ) from error
        self._hailo = hailo

    def load(self, hef_path: Path | str, priority: int | None = None) -> HailoModel:
        """Load one compiled model onto the chip. The device must be open.

        priority (update 0.9.7): the scheduler priority for this model, None = the default.
        """
        if self._vdevice is None or self._hailo is None:
            raise ModelError("the Hailo device is not open - use `with HailoDevice() as device:`")
        model = HailoModel(self._vdevice, Path(hef_path), self._hailo, self._resources)
        if priority is not None:
            model.set_priority(priority)
        return model

    def close(self) -> None:
        """Release every loaded model, then the device. Safe to call more than once."""
        try:
            self._resources.close()
        finally:  # release the device even if releasing a model failed
            if self._vdevice is not None:
                self._vdevice.release()
                self._vdevice = None

    def __enter__(self) -> HailoDevice:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()


class HailoModel(InferenceModel):
    """One .hef file on the Hailo-8: uint8 image in, float32 outputs out.

    Built by HailoDevice.load(), never directly.
    """

    def __init__(
        self, vdevice: Any, hef_path: Path, hailo: ModuleType, resources: ExitStack
    ) -> None:
        if not hef_path.is_file():
            raise ModelError(
                f"model file {hef_path} not found - download it first (Stage 2 guide, Step 7)"
            )
        try:
            infer_model = vdevice.create_infer_model(str(hef_path))
            # The chip works with small whole numbers (8-bit). For the input we give it what it
            # wants: uint8 pixels 0-255. For the outputs we ask HailoRT to turn the chip's
            # numbers back into real values (float32) - this is called "dequantizing".
            infer_model.input().set_format_type(hailo.FormatType.UINT8)
            for output in infer_model.outputs:
                output.set_format_type(hailo.FormatType.FLOAT32)
            # configure() puts the model on the chip. Its result must be closed when we are
            # done, so the shared ExitStack takes care of it.
            self._configured = resources.enter_context(infer_model.configure())
            self._bindings = self._configured.create_bindings()
        except Exception as error:
            raise ModelError(
                f"could not load {hef_path.name} ({error}) - is it compiled for Hailo-8, and "
                "from the Model Zoo version that matches your HailoRT? (Stage 2 guide, Part 7)"
            ) from error

        super().__init__(hef_path.stem, tuple(infer_model.input().shape))
        self.priority_note = "default priority"  # update 0.9.7
        self.output_shapes = {
            name: tuple(infer_model.output(name).shape) for name in infer_model.output_names
        }
        # One output buffer per output, made once and reused for every image: no new memory
        # in the 30-times-a-second loop. HailoRT writes the results straight into them.
        self._output_buffers = {
            name: np.empty(shape, dtype=np.float32) for name, shape in self.output_shapes.items()
        }
        for name, buffer in self._output_buffers.items():
            self._bindings.output(name).set_buffer(buffer)

    def set_priority(self, priority: int) -> None:
        """Update 0.9.7: the scheduler priority (0-31). Older HailoRT without it: unchanged."""
        self.priority_note = "default priority"
        setter = getattr(self._configured, "set_scheduler_priority", None)
        if setter is None:
            self.priority_note = "default priority (this HailoRT cannot set one)"
            return
        try:
            setter(int(priority))
        except Exception as error:  # an old firmware may refuse: keep the default
            self.priority_note = f"default priority ({error})"
            return
        self.priority_note = f"priority {priority}"

    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        self._bindings.input().set_buffer(image)
        try:
            self._configured.run([self._bindings], INFER_TIMEOUT_MS)
        except Exception as error:
            raise ModelError(f"{self.name} failed on the Hailo chip ({error})") from error
        # HailoRT wrote the results straight into OUR buffers, so we read them from there.
        # Copies, because the buffers are overwritten by the next image.
        # (Stage 4: we no longer call get_buffer(). For an output with NMS inside HailoRT,
        # get_buffer() returns a Python list of arrays that still point into the buffer;
        # reading the buffer ourselves gives every model the same thing - a float32 array -
        # and object_detection.py decodes the NMS layout, as face_detection.py does SCRFD's.)
        return {name: buffer.copy() for name, buffer in self._output_buffers.items()}
