"""Batched geometry on convex polygons.

A set of ``n`` polygons is stored as a padded array ``poly`` of shape
``(n, V, 2)`` plus ``count`` of shape ``(n,)``: polygon ``i`` is
``poly[i, :count[i]]``. Every operation works on the whole batch at once, so
clipping 100 000 polygons costs a few numpy passes instead of 100 000 Python
loops.
"""

import numpy as np


def rectangle(n, width, height):
    """``n`` copies of the canvas rectangle [0, width] x [0, height]."""
    poly = np.zeros((n, 8, 2))
    poly[:, :4] = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
    return poly, np.full(n, 4, dtype=np.int64)


def _next_index(count, V):
    k = np.arange(V)
    return (k[None, :] + 1) % np.maximum(count, 1)[:, None]


def clip(poly, count, point, normal):
    """Keep the part of each polygon where ``(x - point[i]) . normal[i] <= 0``.

    One Sutherland-Hodgman step per polygon, all polygons at once. A convex
    polygon clipped by a half-plane gains at most one vertex, so the result
    has ``V + 1`` columns; trailing unused columns are trimmed.
    """
    n, V, _ = poly.shape
    if n == 0:
        return poly, count
    k = np.arange(V)
    valid = k[None, :] < count[:, None]
    d = ((poly[..., 0] - point[:, 0:1]) * normal[:, 0:1]
         + (poly[..., 1] - point[:, 1:2]) * normal[:, 1:2])
    inside = d <= 0.0
    nxt = _next_index(count, V)
    rows = np.arange(n)[:, None]
    in_next = inside[rows, nxt]
    keep = inside & valid
    cross = (inside != in_next) & valid
    emit = keep.astype(np.int64) + cross
    new_count = emit.sum(axis=1)
    pos = np.cumsum(emit, axis=1) - emit

    width = max(int(new_count.max()), 3)
    out = np.zeros((n, width, 2))
    r, c = np.nonzero(keep)
    out[r, pos[r, c]] = poly[r, c]
    r, c = np.nonzero(cross)
    if r.size:
        d0 = d[r, c]
        d1 = d[r, nxt[r, c]]
        t = d0 / (d0 - d1)  # signs differ, so the denominator is never 0
        p0 = poly[r, c]
        p1 = poly[r, nxt[r, c]]
        out[r, pos[r, c] + keep[r, c]] = p0 + (p1 - p0) * t[:, None]
    return out, new_count


def clip_rect(poly, count, width, height):
    """Clip every polygon to the canvas rectangle."""
    n = len(count)
    for point, normal in (((0.0, 0.0), (-1.0, 0.0)), ((width, 0.0), (1.0, 0.0)),
                          ((0.0, 0.0), (0.0, -1.0)), ((0.0, height), (0.0, 1.0))):
        poly, count = clip(poly, count, np.tile(point, (n, 1)), np.tile(normal, (n, 1)))
    return poly, count


def area_centroid(poly, count):
    """Unsigned area and centroid of each polygon (shoelace formula).

    Coordinates are taken relative to the first vertex, which keeps the
    products small and the result accurate on large canvases.
    """
    n, V, _ = poly.shape
    if n == 0:
        return np.zeros(0), np.zeros((0, 2))
    origin = poly[:, 0:1, :]
    rel = poly - origin
    nxt = _next_index(count, V)
    rows = np.arange(n)[:, None]
    valid = np.arange(V)[None, :] < count[:, None]
    x0, y0 = rel[..., 0], rel[..., 1]
    x1, y1 = rel[rows, nxt, 0], rel[rows, nxt, 1]
    cross = (x0 * y1 - x1 * y0) * valid
    signed = cross.sum(axis=1) / 2.0
    safe = np.where(np.abs(signed) > 1e-12, signed, 1.0)
    cx = ((x0 + x1) * cross).sum(axis=1) / (6.0 * safe)
    cy = ((y0 + y1) * cross).sum(axis=1) / (6.0 * safe)
    centroid = np.stack([cx, cy], axis=1) + origin[:, 0, :]
    # Degenerate polygons: fall back to the mean of their vertices.
    flat = np.abs(signed) <= 1e-12
    if flat.any():
        sums = (poly * valid[..., None]).sum(axis=1)
        centroid[flat] = sums[flat] / np.maximum(count[flat], 1)[:, None]
    return np.abs(signed), centroid


def bounds(poly, count):
    """Axis-aligned bounding box ``(xmin, ymin, xmax, ymax)`` of each polygon."""
    valid = (np.arange(poly.shape[1])[None, :] < count[:, None])[..., None]
    lo = np.where(valid, poly, np.inf).min(axis=1)
    hi = np.where(valid, poly, -np.inf).max(axis=1)
    return np.concatenate([lo, hi], axis=1)


def drop_duplicate_vertices(poly, count, eps=1e-9):
    """Remove consecutive vertices closer than ``eps`` (left by degenerate cuts)."""
    n, V, _ = poly.shape
    if n == 0:
        return poly, count
    nxt = _next_index(count, V)
    rows = np.arange(n)[:, None]
    valid = np.arange(V)[None, :] < count[:, None]
    gap = np.abs(poly - poly[rows, nxt]).max(axis=2)
    keep = valid & ((gap > eps) | (count[:, None] <= 3))
    new_count = keep.sum(axis=1)
    pos = np.cumsum(keep, axis=1) - keep
    out = np.zeros((n, max(int(new_count.max()), 3), 2))
    r, c = np.nonzero(keep)
    out[r, pos[r, c]] = poly[r, c]
    return out, new_count


def contains(poly, count, points, eps=1e-9):
    """Whether ``points[i]`` lies in convex polygon ``i`` (boundary included)."""
    n, V, _ = poly.shape
    nxt = _next_index(count, V)
    rows = np.arange(n)[:, None]
    valid = np.arange(V)[None, :] < count[:, None]
    a = poly
    b = poly[rows, nxt]
    p = points[:, None, :]
    side = ((b[..., 0] - a[..., 0]) * (p[..., 1] - a[..., 1])
            - (b[..., 1] - a[..., 1]) * (p[..., 0] - a[..., 0]))
    side = np.where(valid, side, 0.0)
    scale = eps * (1.0 + np.abs(b - a).max(axis=2))
    return np.all(side >= -scale, axis=1) | np.all(side <= scale, axis=1)
