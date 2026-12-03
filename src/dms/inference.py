"""The common shape of every neural-network model in the DMS (Stage 2).

A model takes ONE image - a numpy array of exactly its input shape - and returns its raw
outputs: a dict that maps each output's name to a numpy array of float32 numbers.

What those numbers MEAN is not the model's business. The code that knows the model decodes
them: face_detection.py for SCRFD, face_landmarks.py for the face-landmark model. So the
same decoding code works whether the numbers came from the Hailo chip or from a simulation.

Two kinds of model exist:

    HailoModel                - a compiled .hef file running on the Hailo-8 (hailo_runtime.py)
    SimulatedDetectorModel,   - pretend models that need no hardware, for tests and for
    SimulatedLandmarkModel      trying the program anywhere (simulated_models.py)
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ModelError(RuntimeError):
    """A model could not be loaded or failed to run. The message says what to do next."""


class InferenceModel(ABC):
    """One neural network that turns one image into raw output numbers."""

    def __init__(self, name: str, input_shape: tuple[int, int, int]) -> None:
        self.name = name
        self.input_shape = input_shape  # (height, width, colour channels)

    def infer(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Run the model on one image and return {output name: float32 array}."""
        if image.shape != self.input_shape or image.dtype != np.uint8:
            raise ModelError(
                f"{self.name} needs a uint8 image of shape {self.input_shape}, "
                f"got {image.dtype} {image.shape}"
            )
        # The hardware reads the image straight from memory, row after row, so the numbers
        # must lie in one unbroken block ("C-contiguous"). A flipped view (like [:, :, ::-1])
        # is not, and ascontiguousarray makes a plain copy only when one is needed.
        return self._run(np.ascontiguousarray(image))

    @abstractmethod
    def _run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Do the actual inference on a checked, contiguous image."""
