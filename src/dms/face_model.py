"""A 3D average face: where the landmarks Stage 3 uses sit on a real head (Stage 3).

The numbers come from MediaPipe's canonical face model (canonical_face_model.obj, Apache-2.0
licence): the same 468-point face mesh the landmark model predicts, as an average adult face
in centimetres. Only the 27 points Stage 3 uses are copied here.

MediaPipe stores the face with y pointing UP and z pointing OUT of the face, towards the
viewer. OpenCV's camera uses y DOWN and z AWAY from the camera. FACE_MODEL_CM turns the
stored points into OpenCV's directions (y and z flipped), so a face looking straight at the
camera has no rotation at all. x points to the driver's LEFT, which is the image RIGHT.
"""

from __future__ import annotations

import numpy as np

# point number: (x, y, z) in cm, exactly as stored in canonical_face_model.obj
_CANONICAL_CM = {
    1: (0.000, -1.127, 7.476),  # nose tip
    2: (0.000, -2.089, 6.058),  # under the nose
    6: (0.000, 2.473, 5.789),  # nose bridge
    13: (0.000, -3.994, 5.219),  # upper lip, inner edge, centre
    14: (0.000, -4.542, 5.405),  # lower lip, inner edge, centre
    33: (-4.446, 2.664, 3.173),  # driver's right eye, outer corner
    78: (-2.153, -4.276, 4.038),  # mouth, inner corner on the driver's right
    82: (-0.533, -3.993, 5.138),  # upper inner lip
    87: (-0.583, -4.518, 5.340),  # lower inner lip
    98: (-1.406, -1.714, 5.241),  # nostril wing, driver's right
    133: (-1.856, 2.585, 3.758),  # driver's right eye, inner corner
    144: (-3.670, 2.360, 3.635),  # right eye, lower lid
    151: (0.000, 6.545, 5.027),  # forehead
    153: (-2.724, 2.316, 3.777),  # right eye, lower lid
    158: (-2.724, 2.962, 3.872),  # right eye, upper lid
    160: (-3.670, 2.928, 3.724),  # right eye, upper lid
    168: (0.000, 3.271, 5.236),  # between the eyebrows
    263: (4.446, 2.664, 3.173),  # driver's left eye, outer corner
    308: (2.153, -4.276, 4.038),  # mouth, inner corner on the driver's left
    312: (0.533, -3.993, 5.138),  # upper inner lip
    317: (0.583, -4.518, 5.340),  # lower inner lip
    327: (1.406, -1.714, 5.241),  # nostril wing, driver's left
    362: (1.856, 2.585, 3.758),  # driver's left eye, inner corner
    373: (3.670, 2.360, 3.635),  # left eye, lower lid
    380: (2.724, 2.316, 3.777),  # left eye, lower lid
    385: (2.724, 2.962, 3.872),  # left eye, upper lid
    387: (3.670, 2.928, 3.724),  # left eye, upper lid
}

# The same points in OpenCV's directions: y down, z away from the camera.
FACE_MODEL_CM = {i: (x, -y, -z) for i, (x, y, z) in _CANONICAL_CM.items()}

# Points that do not move when the driver blinks, talks or yawns - the only ones that may
# be used to measure head pose. Eyelids, lips and the chin move; eye corners, nose and
# forehead are fixed to the skull.
RIGID_POINTS = (1, 2, 6, 98, 151, 168, 327, 33, 133, 362, 263)


def model_points(indices: tuple[int, ...]) -> np.ndarray:
    """The (N, 3) array of model points for these point numbers, in the same order."""
    return np.array([FACE_MODEL_CM[i] for i in indices], dtype=np.float64)
