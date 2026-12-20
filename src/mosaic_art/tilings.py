"""Tilings: how the canvas is cut into cells.

Every tiling, once bound to a canvas size, becomes a :class:`Layout` that
answers two questions:

* ``labels(y0, y1, ss)``: which cell each pixel of rows ``y0..y1`` belongs to
  (``ss`` > 1 samples ``ss x ss`` points per pixel, for anti-aliasing);
* ``poly`` / ``count``: the cell polygons, clipped to the canvas, for vector
  export.

Both views describe the same partition: a pixel gets the cell whose polygon
contains the pixel's centre. The regular tilings compute labels analytically;
the Voronoi tiling lives in :mod:`mosaic_art.voronoi`.
"""

import math

import numpy as np

from . import geometry


class Layout:
    """A tiling bound to a ``width x height`` canvas."""

    def __init__(self, width, height, poly, count):
        self.width = int(width)
        self.height = int(height)
        self.poly = poly
        self.count = count
        self._area = None
        self._centroid = None

    @property
    def n(self):
        return len(self.count)

    @property
    def area(self):
        if self._area is None:
            self._area, self._centroid = geometry.area_centroid(self.poly, self.count)
        return self._area

    @property
    def centroid(self):
        if self._centroid is None:
            self._area, self._centroid = geometry.area_centroid(self.poly, self.count)
        return self._centroid

    def labels(self, y0, y1, ss=1):
        """Cell index for every sample of pixel rows ``y0 <= y < y1``.

        Returns an int32 array of shape ``((y1 - y0) * ss, width * ss)``.
        """
        raise NotImplementedError

    def label_map(self, ss=1, rows=512):
        """Labels for the whole canvas, computed in strips."""
        out = np.empty((self.height * ss, self.width * ss), dtype=np.int32)
        for y0 in range(0, self.height, rows):
            y1 = min(self.height, y0 + rows)
            out[y0 * ss:y1 * ss] = self.labels(y0, y1, ss)
        return out


def sample_coords(width, y0, y1, ss):
    """Coordinates of the sample points of rows ``y0..y1`` (pixel centres when ss=1)."""
    x = (np.arange(width * ss) + 0.5) / ss
    y = y0 + (np.arange((y1 - y0) * ss) + 0.5) / ss
    return x[None, :], y[:, None]


class LatticeLayout(Layout):
    """A periodic tiling. Subclasses give the raw lattice and a point -> cell formula.

    The raw lattice overhangs the canvas; cells left with no area after
    clipping are dropped and the labels renumbered.
    """

    def __init__(self, width, height, raw_poly, raw_count):
        poly, count = geometry.clip_rect(raw_poly, raw_count, width, height)
        area, _ = geometry.area_centroid(poly, count)
        keep = (count >= 3) & (area > 1e-9)
        self._remap = np.full(len(count), -1, dtype=np.int32)
        self._remap[keep] = np.arange(int(keep.sum()), dtype=np.int32)
        super().__init__(width, height, poly[keep], count[keep])

    def _raw_labels(self, x, y):
        raise NotImplementedError

    def labels(self, y0, y1, ss=1):
        x, y = sample_coords(self.width, y0, y1, ss)
        return self._remap[self._raw_labels(x, y)]


class Tiling:
    """Base class of the user-facing tilings."""

    name = "tiling"

    def layout(self, width, height, image=None):
        raise NotImplementedError

    @staticmethod
    def _check_size(size):
        size = float(size)
        if not size > 0:
            raise ValueError(f"size must be > 0, got {size}")
        return size


# --------------------------------------------------------------------------
# Squares


class _SquareLayout(LatticeLayout):
    def __init__(self, width, height, size):
        self.size = size
        self.cols = int(math.ceil(width / size))
        rows = int(math.ceil(height / size))
        r, c = np.divmod(np.arange(rows * self.cols), self.cols)
        x0, y0 = c * size, r * size
        poly = np.stack([
            np.stack([x0, y0], 1), np.stack([x0 + size, y0], 1),
            np.stack([x0 + size, y0 + size], 1), np.stack([x0, y0 + size], 1),
        ], axis=1)
        super().__init__(width, height, poly, np.full(len(r), 4, dtype=np.int64))

    def _raw_labels(self, x, y):
        col = np.minimum(np.floor(x / self.size), self.cols - 1).astype(np.int64)
        row = np.floor(y / self.size).astype(np.int64)
        return row * self.cols + col


class Squares(Tiling):
    """Square pixelation: cells of ``size x size`` pixels."""

    name = "squares"

    def __init__(self, size=20):
        self.size = self._check_size(size)

    def layout(self, width, height, image=None):
        return _SquareLayout(width, height, self.size)


# --------------------------------------------------------------------------
# Equilateral triangles


class _TriangleLayout(LatticeLayout):
    """Rows of alternating up/down triangles, as in the original trixel-art."""

    def __init__(self, width, height, side):
        self.side = side
        self.h = side * math.sqrt(3) / 2
        rows = int(math.ceil(height / self.h)) + 1
        self.cols = int(math.ceil(width / (side / 2))) + 2
        r, c = np.divmod(np.arange(rows * self.cols), self.cols)
        xb = (c - 1) * (side / 2)
        yb = r * self.h
        up = (r + c) % 2 == 0
        poly = np.zeros((len(r), 3, 2))
        # up:   (xb, yb+h) (xb+s/2, yb) (xb+s, yb+h)
        # down: (xb, yb)   (xb+s/2, yb+h) (xb+s, yb)
        poly[:, 0, 0] = xb
        poly[:, 1, 0] = xb + side / 2
        poly[:, 2, 0] = xb + side
        poly[:, 0, 1] = np.where(up, yb + self.h, yb)
        poly[:, 1, 1] = np.where(up, yb, yb + self.h)
        poly[:, 2, 1] = poly[:, 0, 1]
        super().__init__(width, height, poly, np.full(len(r), 3, dtype=np.int64))

    def _raw_labels(self, x, y):
        # Triangle c of a row spans u in [c, c + 2] (u counts half sides,
        # shifted by one), apex or base centred on u = c + 1. A point in
        # [k, k + 1) belongs to triangle k or k - 1, split by one slanted edge.
        r = np.floor(y / self.h)
        v = y / self.h - r
        u = x / (self.side / 2) + 1.0
        k = np.floor(u)
        f = u - k
        up = (r + k) % 2 == 0
        in_k = np.where(up, (1.0 - f) <= v, f >= v)
        c = k - (~in_k)
        return (r * self.cols + c).astype(np.int64)


class Triangles(Tiling):
    """Equilateral triangles of side ``size`` (the trixel-art tiling)."""

    name = "triangles"

    def __init__(self, size=20):
        self.size = self._check_size(size)

    def layout(self, width, height, image=None):
        return _TriangleLayout(width, height, self.size)


# --------------------------------------------------------------------------
# Hexagons


class _HexLayout(LatticeLayout):
    """Pointy-top hexagons of side ``size``, odd rows shifted right."""

    def __init__(self, width, height, side):
        self.side = side
        self.dx = math.sqrt(3) * side
        self.dy = 1.5 * side
        self.rmin, self.cmin = -1, -1
        self.rows = int(math.ceil(height / self.dy)) + 3
        self.cols = int(math.ceil(width / self.dx)) + 3
        i = np.arange(self.rows * self.cols)
        row = i // self.cols + self.rmin
        col = i % self.cols + self.cmin
        cx = self.dx * (col + 0.5 * (row & 1))
        cy = self.dy * row
        angle = np.deg2rad(60 * np.arange(6) - 30)
        poly = np.stack([cx[:, None] + side * np.cos(angle)[None, :],
                         cy[:, None] + side * np.sin(angle)[None, :]], axis=2)
        super().__init__(width, height, poly, np.full(len(i), 6, dtype=np.int64))

    def _raw_labels(self, x, y):
        # Axial coordinates, then cube rounding (the standard hex-grid recipe).
        q = (math.sqrt(3) / 3 * x - y / 3) / self.side
        r = (2 / 3 * y) / self.side
        x3, z3 = q, r
        y3 = -x3 - z3
        rx, ry, rz = np.round(x3), np.round(y3), np.round(z3)
        dx, dy, dz = np.abs(rx - x3), np.abs(ry - y3), np.abs(rz - z3)
        fix_x = (dx > dy) & (dx > dz)
        fix_y = ~fix_x & (dy > dz)
        rx = np.where(fix_x, -ry - rz, rx)
        ry = np.where(fix_y, -rx - rz, ry)
        rz = np.where(~fix_x & ~fix_y, -rx - ry, rz)
        row = rz.astype(np.int64)
        col = (rx + (row - (row & 1)) // 2).astype(np.int64)
        return (row - self.rmin) * self.cols + (col - self.cmin)


class Hexagons(Tiling):
    """Regular hexagons of side ``size``."""

    name = "hexagons"

    def __init__(self, size=20):
        self.size = self._check_size(size)

    def layout(self, width, height, image=None):
        return _HexLayout(width, height, self.size)
