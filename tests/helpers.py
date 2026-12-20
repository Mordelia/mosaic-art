"""Shared test helpers: make ``src/`` importable without installing."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402


def random_image(h, w, seed=0):
    return (np.random.default_rng(seed).random((h, w, 3)) * 255).astype(np.uint8)


def pixel_centres(w, h):
    ys, xs = np.mgrid[0:h, 0:w] + 0.5
    return xs, ys
