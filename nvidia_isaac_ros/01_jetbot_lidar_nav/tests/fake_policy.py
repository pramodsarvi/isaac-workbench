"""A fake language-conditioned policy for the tests: pure image servoing on the colour named in the instruction.
It reads only (image, state, task), exactly what a real VLA server gets, so it exercises the whole data path
(PNG over HTTP, instruction parsing, action clipping) without any model."""
import numpy as np

from jetbot_nav import contract as C

RGB = {c: np.array([int(255 * v) for v in rgb]) for c, rgb in C.COLOURS.items()}


def act(image, state, task):
    colour = C.parse_colour(task)
    if colour is None:
        return [0.0, 0.0]
    mask = (np.abs(image.astype(int) - RGB[colour]).sum(-1) < 30)
    if mask.sum() < 20:
        return [0.0, 0.8]                       # not visible: spin to search
    cols = np.nonzero(mask.any(0))[0]
    cx, width = cols.mean(), cols.max() - cols.min() + 1
    off = (cx - C.IMG / 2) / (C.IMG / 2)       # >0: box is to the right
    if width > 110:
        return [0.0, 0.0]
    return [0.2 if abs(off) < 0.35 else 0.0, float(np.clip(-1.5 * off, -1.5, 1.5))]
