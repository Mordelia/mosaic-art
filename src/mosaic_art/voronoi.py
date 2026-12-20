"""Exact Voronoi tiling, in numpy only.

Cells
    Each cell starts as the canvas rectangle and is clipped by the bisector
    of its seed and every candidate neighbour, nearest first, all cells at
    once (:func:`geometry.clip`). Candidates come from a bucket grid, ring by
    ring. A cell is final once its *security radius* is covered: if every
    vertex lies within ``R`` of the seed, no seed farther than ``2R`` can cut
    it, so the cell is exact as soon as all seeds within ``2R`` were tried.

Labels
    Each pixel belongs to its nearest seed. The canvas is split into square
    buckets; a bucket only needs the seeds whose (exact) cells overlap it,
    usually 4 to 12. Pixels are processed bucket-block by bucket-block, so the
    distance test is pure broadcasting, with no per-pixel gather.

Seeds
    Jittered grid or uniform random, optionally denser where the image has
    detail, then optionally relaxed with Lloyd iterations (seeds move to the
    centroid of their cell, weighted by the density when there is one).
"""

import math

import numpy as np

from . import geometry
from .tilings import Layout, Tiling

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


# --------------------------------------------------------------------------
# Cells


def _radius(poly, count, seeds):
    valid = np.arange(poly.shape[1])[None, :] < count[:, None]
    d2 = ((poly - seeds[:, None, :]) ** 2).sum(axis=2)
    return np.sqrt(np.where(valid, d2, 0.0).max(axis=1))


def _ring_offsets(r_lo, r_hi):
    span = np.arange(-r_hi, r_hi + 1)
    dx, dy = np.meshgrid(span, span)
    cheb = np.maximum(np.abs(dx), np.abs(dy))
    keep = (cheb > r_lo) & (cheb <= r_hi)
    return dx[keep], dy[keep]


class _SeedGrid:
    """Seeds sorted into square buckets of side ``h``."""

    def __init__(self, seeds, width, height):
        n = len(seeds)
        self.h = math.sqrt(width * height / max(n, 1))
        self.nbx = int(math.ceil(width / self.h)) + 1
        self.nby = int(math.ceil(height / self.h)) + 1
        self.bx = np.clip((seeds[:, 0] / self.h).astype(np.int64), 0, self.nbx - 1)
        self.by = np.clip((seeds[:, 1] / self.h).astype(np.int64), 0, self.nby - 1)
        bucket = self.by * self.nbx + self.bx
        self.order = np.argsort(bucket, kind="stable")
        self.counts = np.bincount(bucket, minlength=self.nbx * self.nby)
        self.starts = np.cumsum(self.counts) - self.counts

    def gather(self, query, r_lo, r_hi):
        """Seeds in rings ``r_lo < ring <= r_hi`` around each query seed.

        Returns ``(owner, cand)``: ``owner`` indexes ``query``.
        """
        dx, dy = _ring_offsets(r_lo, r_hi)
        qbx = self.bx[query][:, None] + dx[None, :]
        qby = self.by[query][:, None] + dy[None, :]
        ok = (qbx >= 0) & (qbx < self.nbx) & (qby >= 0) & (qby < self.nby)
        owner = np.broadcast_to(np.arange(len(query))[:, None], qbx.shape)[ok]
        bucket = (qby * self.nbx + qbx)[ok]
        c = self.counts[bucket]
        nz = c > 0
        owner, bucket, c = owner[nz], bucket[nz], c[nz]
        total = int(c.sum())
        if total == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        first = np.cumsum(c) - c
        within = np.arange(total) - np.repeat(first, c)
        cand = self.order[np.repeat(self.starts[bucket], c) + within]
        owner = np.repeat(owner, c)
        other = cand != query[owner]
        return owner[other], cand[other]


def voronoi_cells(seeds, width, height, chunk=50_000):
    """Exact Voronoi cells of ``seeds`` clipped to the canvas.

    Seeds must be distinct. Returns padded ``(poly, count)`` arrays, cell
    ``i`` belonging to ``seeds[i]``.
    """
    seeds = np.asarray(seeds, dtype=np.float64)
    n = len(seeds)
    grid = _SeedGrid(seeds, width, height)
    max_ring = max(grid.nbx, grid.nby)
    polys, counts = [], []
    for c0 in range(0, n, chunk):
        query = np.arange(c0, min(n, c0 + chunk))
        poly, count = geometry.rectangle(len(query), width, height)
        radius = _radius(poly, count, seeds[query])
        pending = np.ones(len(query), dtype=bool)
        r_lo, r_hi = -1, 2
        while pending.any():
            idx = np.flatnonzero(pending)
            owner, cand = grid.gather(query[idx], r_lo, r_hi)
            if len(cand):
                sub_poly, sub_count = poly[idx], count[idx]
                sub_seed = seeds[query[idx]]
                sub_radius = radius[idx]
                dist = np.sqrt(((seeds[cand] - sub_seed[owner]) ** 2).sum(axis=1))
                order = np.lexsort((dist, owner))
                owner, cand, dist = owner[order], cand[order], dist[order]
                per = np.bincount(owner, minlength=len(idx))
                rank = np.arange(len(owner)) - np.repeat(np.cumsum(per) - per, per)
                kmax = int(per.max())
                cand_mat = np.zeros((len(idx), kmax), dtype=np.int64)
                dist_mat = np.full((len(idx), kmax), np.inf)
                cand_mat[owner, rank] = cand
                dist_mat[owner, rank] = dist
                for k in range(kmax):
                    rows = np.flatnonzero(dist_mat[:, k] < 2.0 * sub_radius)
                    if rows.size == 0:
                        break  # distances grow along k and radii only shrink
                    si = sub_seed[rows]
                    sj = seeds[cand_mat[rows, k]]
                    p, c = geometry.clip(sub_poly[rows], sub_count[rows], (si + sj) / 2.0, sj - si)
                    if p.shape[1] > sub_poly.shape[1]:
                        grow = p.shape[1] - sub_poly.shape[1]
                        sub_poly = np.pad(sub_poly, ((0, 0), (0, grow), (0, 0)))
                    sub_poly[rows, :p.shape[1]] = p
                    sub_poly[rows, p.shape[1]:] = 0.0
                    sub_count[rows] = c
                    sub_radius[rows] = _radius(p, c, si)
                if sub_poly.shape[1] > poly.shape[1]:
                    poly = np.pad(poly, ((0, 0), (0, sub_poly.shape[1] - poly.shape[1]), (0, 0)))
                poly[idx, :sub_poly.shape[1]] = sub_poly
                poly[idx, sub_poly.shape[1]:] = 0.0
                count[idx] = sub_count
                radius[idx] = sub_radius
            r_lo = r_hi
            covered = r_lo * grid.h
            pending[idx] = 2.0 * radius[idx] > covered
            if r_lo >= max_ring:
                break  # every bucket has been searched
            # One more shell for the cells still open. Jumping straight to the
            # largest radius needed would hand every open cell (dense ones
            # included) thousands of useless candidates.
            r_hi = min(r_lo + 1, max_ring)
        polys.append(poly)
        counts.append(count)
    width_v = max(p.shape[1] for p in polys)
    poly = np.concatenate([np.pad(p, ((0, 0), (0, width_v - p.shape[1]), (0, 0))) for p in polys])
    count = np.concatenate(counts)
    return geometry.drop_duplicate_vertices(poly, count)


# --------------------------------------------------------------------------
# Labels


class VoronoiLayout(Layout):
    """Voronoi cells of fixed seeds on a canvas."""

    def __init__(self, width, height, seeds):
        seeds = _unique(np.asarray(seeds, dtype=np.float64), width, height)
        poly, count = voronoi_cells(seeds, width, height)
        super().__init__(width, height, poly, count)
        self.seeds = seeds
        self._build_buckets()

    def _build_buckets(self):
        # Bucket side: about the size of the small cells, so that a bucket
        # meets a handful of cells even where the seeds are dense.
        area = self.area
        small = float(np.percentile(area, 20)) if len(area) else 1.0
        g = int(max(2, round(0.9 * math.sqrt(max(small, 1.0)))))
        self.g = g
        self.nbx = int(math.ceil(self.width / g))
        self.nby = int(math.ceil(self.height / g))
        box = geometry.bounds(self.poly, self.count)
        bx0 = np.clip(np.floor(box[:, 0] / g), 0, self.nbx - 1).astype(np.int64)
        by0 = np.clip(np.floor(box[:, 1] / g), 0, self.nby - 1).astype(np.int64)
        bx1 = np.clip(np.floor(box[:, 2] / g), 0, self.nbx - 1).astype(np.int64)
        by1 = np.clip(np.floor(box[:, 3] / g), 0, self.nby - 1).astype(np.int64)
        nx, ny = bx1 - bx0 + 1, by1 - by0 + 1
        per = nx * ny
        cell = np.repeat(np.arange(self.n), per)
        t = np.arange(int(per.sum())) - np.repeat(np.cumsum(per) - per, per)
        bucket = (np.repeat(by0, per) + t // np.repeat(nx, per)) * self.nbx \
            + np.repeat(bx0, per) + t % np.repeat(nx, per)
        order = np.argsort(bucket, kind="stable")
        bucket, cell = bucket[order], cell[order]
        nb = self.nbx * self.nby
        cnt = np.bincount(bucket, minlength=nb)
        rank = np.arange(len(bucket)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        self.kmax = int(cnt.max())
        table = np.empty((nb, self.kmax), dtype=np.int32)
        table[bucket, rank] = cell
        # Pad short rows with their own first entry (a harmless repeat).
        first = np.full(nb, -1, dtype=np.int64)
        first[bucket[rank == 0]] = cell[rank == 0]
        if (first < 0).any():
            # Cannot happen when the cells tile the canvas; keep it loud.
            raise RuntimeError("a bucket meets no Voronoi cell")
        pad = np.arange(self.kmax)[None, :] >= cnt[:, None]
        table[pad] = np.broadcast_to(first[:, None], table.shape)[pad]
        self.table = table.reshape(self.nby, self.nbx, self.kmax)

    def labels(self, y0, y1, ss=1):
        g, m = self.g, self.g * ss
        b0, b1 = y0 // g, -(-y1 // g)
        table = self.table[b0:b1]
        nbr = b1 - b0
        off = (np.arange(m) + 0.5) / ss
        xs = (np.arange(self.nbx) * g)[None, None, :, None] + off[None, None, None, :]
        ys = ((b0 + np.arange(nbr)) * g)[:, None, None, None] + off[None, :, None, None]
        sx, sy = self.seeds[:, 0], self.seeds[:, 1]
        best = None
        lab = None
        for k in range(self.kmax):
            s = table[:, :, k]
            d = (xs - sx[s][:, None, :, None]) ** 2 + (ys - sy[s][:, None, :, None]) ** 2
            if best is None:
                best = d
                lab = np.broadcast_to(s[:, None, :, None], d.shape).astype(np.int32)
            else:
                better = d < best
                best = np.where(better, d, best)
                lab = np.where(better, s[:, None, :, None], lab)
        lab = lab.reshape(nbr * m, self.nbx * m)
        top = (y0 - b0 * g) * ss
        return np.ascontiguousarray(lab[top:top + (y1 - y0) * ss, :self.width * ss])

    def nearest(self, x, y):
        """Nearest seed of arbitrary points (same shapes as ``x`` and ``y``)."""
        bx = np.clip((x / self.g).astype(np.int64), 0, self.nbx - 1)
        by = np.clip((y / self.g).astype(np.int64), 0, self.nby - 1)
        cand = self.table[by, bx]
        d = (x[..., None] - self.seeds[cand, 0]) ** 2 + (y[..., None] - self.seeds[cand, 1]) ** 2
        return np.take_along_axis(cand, d.argmin(axis=-1)[..., None], axis=-1)[..., 0]


def _unique(seeds, width, height):
    seeds = np.column_stack([np.clip(seeds[:, 0], 0.0, width), np.clip(seeds[:, 1], 0.0, height)])
    _, first = np.unique(seeds, axis=0, return_index=True)
    return seeds[np.sort(first)]


# --------------------------------------------------------------------------
# Seeds


def jittered_grid(width, height, n, jitter, rng):
    """About ``n`` seeds, one per cell of a near-square grid, moved by ``jitter``."""
    s = math.sqrt(width * height / n)
    nx, ny = max(1, round(width / s)), max(1, round(height / s))
    cw, ch = width / nx, height / ny
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))
    jx = (rng.random(gx.shape) - 0.5) * jitter
    jy = (rng.random(gy.shape) - 0.5) * jitter
    return np.column_stack([((gx + 0.5 + jx) * cw).ravel(), ((gy + 0.5 + jy) * ch).ravel()])


def _exact_count(pts, n, width, height, rng):
    """--points asks for exactly ``n`` cells; a grid only gets close (55 x 55 for 3000)."""
    if len(pts) > n:
        return pts[np.sort(rng.choice(len(pts), n, replace=False))]
    if len(pts) < n:
        return np.vstack([pts, random_points(width, height, n - len(pts), rng)])
    return pts


def random_points(width, height, n, rng):
    """``n`` uniform random seeds (the voronoi-art default)."""
    return rng.random((n, 2)) * [width, height]


def luminance(pixels):
    return pixels[..., :3].astype(np.float32) @ LUMA


def _box_blur(a, r):
    if r <= 0:
        return a
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def detail_map(pixels, spacing):
    """Image detail in [0, 1] on a coarse grid, and the grid's pixel size.

    Gradient magnitude of the luminance, computed where a cell spans about
    six samples, blurred over half a cell and normalised by its 98th
    percentile.
    """
    lum = luminance(pixels)
    f = max(1, int(spacing // 6))
    hs, ws = lum.shape[0] // f, lum.shape[1] // f
    if hs < 3 or ws < 3:
        return np.zeros((max(hs, 1), max(ws, 1)), np.float32), f
    small = lum[:hs * f, :ws * f].reshape(hs, f, ws, f).mean(axis=(1, 3))
    gy, gx = np.gradient(small)
    mag = np.hypot(gx, gy)
    mag = _box_blur(_box_blur(mag, 2), 2)
    top = float(np.percentile(mag, 98))
    if top <= 1e-6:
        return np.zeros_like(mag, dtype=np.float32), f
    return np.clip(mag / top, 0.0, 1.0).astype(np.float32), f


def density_points(density, f, width, height, n, rng):
    """``n`` seeds drawn with probability proportional to ``density``."""
    p = density.ravel().astype(np.float64)
    p /= p.sum()
    idx = rng.choice(len(p), size=n, p=p)
    ws = density.shape[1]
    x = (idx % ws + rng.random(n)) * f
    y = (idx // ws + rng.random(n)) * f
    return np.column_stack([np.minimum(x, width), np.minimum(y, height)])


def lloyd(seeds, width, height, iterations, density=None, f=1):
    """Move each seed to the centroid of its cell, ``iterations`` times.

    Without density the centroid is exact (polygon centroid). With a density
    grid it is the density-weighted centroid, sampled on that grid.
    """
    for _ in range(iterations):
        layout = VoronoiLayout(width, height, seeds)
        if density is None:
            seeds = layout.centroid
            continue
        hs, ws = density.shape
        x = ((np.arange(ws) + 0.5) * f)[None, :].repeat(hs, 0)
        y = ((np.arange(hs) + 0.5) * f)[:, None].repeat(ws, 1)
        lab = layout.nearest(x, y).ravel()
        w = density.ravel().astype(np.float64)
        mass = np.bincount(lab, weights=w, minlength=layout.n)
        cx = np.bincount(lab, weights=w * x.ravel(), minlength=layout.n)
        cy = np.bincount(lab, weights=w * y.ravel(), minlength=layout.n)
        moved = layout.seeds.copy()
        ok = mass > 0
        moved[ok, 0] = cx[ok] / mass[ok]
        moved[ok, 1] = cy[ok] / mass[ok]
        seeds = moved
    return seeds


class Voronoi(Tiling):
    """Voronoi cells around seeds.

    spacing   mean distance between seeds (cells cover ``spacing**2`` px on average)
    points    number of cells, instead of ``spacing``
    seeds     "grid" (jittered grid, even) or "random" (uniform, as voronoi-art)
    jitter    0 = regular grid, 1 = one random seed per grid cell
    relax     Lloyd iterations (0 keeps the raw seeds)
    adaptive  0..1, smaller cells where the image has detail (1: up to 16x denser)
    seed      random seed, for reproducible output
    """

    name = "voronoi"

    def __init__(self, spacing=20, points=None, seeds="grid", jitter=1.0, relax=1,
                 adaptive=0.0, seed=None):
        if points is None:
            self.spacing = self._check_size(spacing)
        elif int(points) < 1:
            raise ValueError(f"points must be >= 1, got {points}")
        self.points = None if points is None else int(points)
        if seeds not in ("grid", "random"):
            raise ValueError(f"seeds must be 'grid' or 'random', got {seeds!r}")
        if not 0.0 <= float(jitter) <= 1.0:
            raise ValueError(f"jitter must be in [0, 1], got {jitter}")
        if not 0.0 <= float(adaptive) <= 1.0:
            raise ValueError(f"adaptive must be in [0, 1], got {adaptive}")
        if int(relax) < 0:
            raise ValueError(f"relax must be >= 0, got {relax}")
        self.seeds, self.jitter = seeds, float(jitter)
        self.relax, self.adaptive, self.seed = int(relax), float(adaptive), seed

    def seed_points(self, width, height, image=None):
        rng = np.random.default_rng(self.seed)
        n = self.points or max(1, int(round(width * height / self.spacing ** 2)))
        spacing = math.sqrt(width * height / n)
        density, f = None, 1
        if self.adaptive > 0 and image is not None:
            detail, f = detail_map(image, spacing)
            density = 1.0 + 15.0 * self.adaptive * detail
            pts = density_points(density, f, width, height, n, rng)
        elif self.seeds == "random":
            pts = random_points(width, height, n, rng)
        else:
            pts = jittered_grid(width, height, n, self.jitter, rng)
            if self.points is not None:
                pts = _exact_count(pts, n, width, height, rng)
        return lloyd(_unique(pts, width, height), width, height, self.relax, density, f)

    def layout(self, width, height, image=None):
        return VoronoiLayout(width, height, self.seed_points(width, height, image))
