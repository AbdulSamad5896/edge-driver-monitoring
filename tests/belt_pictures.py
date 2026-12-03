"""Made-up camera pictures of a driver's chest, with and without a seatbelt (belt update).

The tests cannot sit in your car, so they draw the scene the checker must learn: a jacket
(one "outfit" = its shade, its texture, its folds), sometimes an open jacket edge (a single
edge, the thing the internet-trained model mistook for a belt), and - when worn - the belt:
a band with TWO parallel edges, from the shoulder on the window side down across the chest.
Light, position and the belt's exact line change a little in every picture, as in a car.
"""

import numpy as np

FACE = (800.0, 190.0, 950.0, 380.0)  # x1, y1, x2, y2 of the driver's face (drive 6)
OUTFITS = {
    # name: (jacket grey, texture strength, belt darker (-) or lighter (+), folds)
    "white_jacket": (200, 10, -110, 3),
    "olive_open": (110, 14, -50, 5),
    "dark_hoodie": (55, 8, +45, 2),
    "grey_sweater": (140, 18, -70, 4),
}


def _band(img, p1, p2, width, value):
    """Draw a straight band from p1 to p2, `width` pixels wide, in grey `value`."""
    h, w = img.shape
    (x1, y1), (x2, y2) = p1, p2
    # only look at the rectangle around the band (fast), then place the result back
    left = int(max(0, min(x1, x2) - width))
    right = int(min(w, max(x1, x2) + width + 1))
    top = int(max(0, min(y1, y2) - width))
    bottom = int(min(h, max(y1, y2) + width + 1))
    mask = np.zeros(img.shape, bool)
    if right <= left or bottom <= top:
        return mask
    ys, xs = np.mgrid[top:bottom, left:right]
    dx, dy = x2 - x1, y2 - y1
    length = np.hypot(dx, dy)
    # distance of every pixel from the line, and where along it (0..1)
    dist = np.abs(dy * (xs - x1) - dx * (ys - y1)) / length
    along = ((xs - x1) * dx + (ys - y1) * dy) / length**2
    mask[top:bottom, left:right] = (dist <= width / 2) & (along >= 0) & (along <= 1)
    img[mask] = value
    return mask


def chest_frame(outfit, belt, rng, size=(720, 1280)):
    """One 1280 x 720 BGR picture: the chest in `outfit`, belt on or off. Returns (frame, face)."""
    grey, texture, belt_shift, folds = OUTFITS[outfit]
    h, w = size
    img = np.full(size, 40, np.float32)  # the car around the driver: dark
    shift_x, shift_y = rng.normal(0, 12), rng.normal(0, 8)  # the driver moves a little
    face = (FACE[0] + shift_x, FACE[1] + shift_y, FACE[2] + shift_x, FACE[3] + shift_y)
    # the body: from below the face to the bottom, wider than the face
    top = int(face[3] + 10)
    left, right = int(face[0] - 200), int(face[2] + 230)
    img[top:, left:right] = grey + rng.normal(0, texture, (h - top, right - left))
    for _ in range(folds):  # jacket folds: soft lines at any angle
        x = rng.uniform(left, right)
        angle = rng.uniform(0, np.pi)
        p1 = (x, top)
        p2 = (x + 300 * np.cos(angle), top + 300 * abs(np.sin(angle)))
        _band(img, p1, p2, rng.uniform(3, 7), grey + rng.uniform(-25, 25))
    if rng.random() < 0.5:  # an open jacket edge: ONE edge, the shade changes across it
        x = face[0] + rng.uniform(20, 140)
        mask = np.zeros(size, bool)
        ys = np.arange(top, h)
        edge = x - (ys - top) * rng.uniform(0.1, 0.5)
        for y, e in zip(ys, edge, strict=True):
            mask[y, int(max(left, e)) : int(e + 60)] = True
        img[mask] = np.clip(img[mask] - 40, 0, 255)
    if belt:  # the belt: shoulder on the window side, down and across the chest
        p1 = (face[2] - 20 + rng.normal(0, 10), face[3] + 20 + rng.normal(0, 6))
        p2 = (face[0] + 40 + rng.normal(0, 15), h + 10)
        _band(img, p1, p2, rng.uniform(34, 46), np.clip(grey + belt_shift, 15, 240))
    gain = rng.uniform(0.6, 1.3)  # day / night / a cloud
    img = np.clip(img * gain + rng.normal(0, 4, size), 0, 255).astype(np.uint8)
    return np.dstack([img, img, img]), face


def pictures(outfit, count, rng):
    """`count` pictures, half belt on, half off: [(frame, face, belt_on)]."""
    out = []
    for i in range(count):
        on = i % 2 == 0
        frame, face = chest_frame(outfit, on, rng)
        out.append((frame, face, on))
    return out
