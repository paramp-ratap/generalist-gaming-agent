"""Shared helpers for the per-game policies."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from gga.protocol import Action


def decode(jpeg: bytes) -> np.ndarray:
    """The frame as an int16 RGB array (H, W, 3)."""
    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.int16)


def components(mask: np.ndarray, cell: int = 4, min_w: int = 2, min_h: int = 1):
    """Bounding boxes (x0, y0, x1, y1, n_cells) of 4-connected blobs on a cell x cell pooled grid.

    A cell counts when half its pixels are set; blobs narrower than min_w or shorter than
    min_h cells are dropped."""
    h, w = mask.shape
    hc, wc = h // cell, w // cell
    pooled = mask[:hc * cell, :wc * cell].reshape(hc, cell, wc, cell).mean(axis=(1, 3)) > 0.5
    cells = set(map(tuple, np.argwhere(pooled)))
    out = []
    while cells:
        stack = [cells.pop()]
        ys, xs = [], []
        while stack:
            cy, cx = stack.pop()
            ys.append(cy)
            xs.append(cx)
            for n in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if n in cells:
                    cells.remove(n)
                    stack.append(n)
        if max(xs) - min(xs) + 1 < min_w or max(ys) - min(ys) + 1 < min_h:
            continue
        out.append((min(xs) * cell, min(ys) * cell, (max(xs) + 1) * cell, (max(ys) + 1) * cell, len(ys)))
    return out


def key(name: str, hold_ms: int = 60) -> Action:
    return Action("press_key", {"key": name, "hold_ms": hold_ms})


def click(x: float, y: float, button: str = "left") -> Action:
    return Action("click", {"x": int(x), "y": int(y), "button": button})


def idle() -> Action:
    return Action("sequence", {"steps": [{"keys": [], "duration_frames": 0}]})
