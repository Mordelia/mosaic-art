"""Invariants every tiling must satisfy, checked on awkward canvas sizes."""

import unittest

import helpers
import numpy as np

from mosaic_art import Hexagons, Squares, Triangles, Voronoi, geometry

CASES = [
    ("triangles", lambda: Triangles(13)),
    ("triangles-big", lambda: Triangles(150)),
    ("hexagons", lambda: Hexagons(9)),
    ("squares", lambda: Squares(7.5)),
    ("voronoi-grid", lambda: Voronoi(spacing=11, seed=3)),
    ("voronoi-random", lambda: Voronoi(spacing=11, seeds="random", relax=0, seed=4)),
    ("voronoi-regular", lambda: Voronoi(spacing=10, jitter=0.0, relax=0, seed=5)),
    ("voronoi-adaptive", lambda: Voronoi(spacing=12, adaptive=1.0, relax=2, seed=6)),
]
SIZES = [(131, 97), (40, 3), (1, 1)]


class TilingInvariants(unittest.TestCase):
    def check(self, name, layout, w, h):
        lab = layout.label_map()
        self.assertEqual(lab.shape, (h, w), name)
        # every pixel has a cell, and every cell is a real polygon
        self.assertGreaterEqual(lab.min(), 0, name)
        self.assertLess(lab.max(), layout.n, name)
        self.assertTrue((layout.count >= 3).all(), name)
        # the cells partition the canvas
        self.assertAlmostEqual(layout.area.sum(), w * h, delta=1e-6 * w * h, msg=name)
        # each pixel centre lies in the polygon of its cell
        xs, ys = helpers.pixel_centres(w, h)
        pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
        flat = lab.ravel()
        inside = geometry.contains(layout.poly[flat], layout.count[flat], pts, eps=1e-7)
        self.assertTrue(inside.all(), f"{name}: {np.count_nonzero(~inside)} pixels outside their cell")
        # strips and supersampling agree with the full map
        strip = layout.labels(min(1, h - 1), h, 1)
        np.testing.assert_array_equal(strip, lab[min(1, h - 1):], err_msg=name)
        ss = layout.labels(0, h, 2)
        self.assertEqual(ss.shape, (2 * h, 2 * w))

    def test_invariants(self):
        img = helpers.random_image(97, 131)
        for name, make in CASES:
            for w, h in SIZES:
                with self.subTest(tiling=name, size=(w, h)):
                    image = img[:h, :w] if h <= 97 and w <= 131 else None
                    self.check(name, make().layout(w, h, image), w, h)

    def test_pixel_count_matches_polygon_area(self):
        # A coarse check that labels and polygons describe the same cells:
        # the pixel count of a cell differs from its area by at most its
        # perimeter (pixels cut by the boundary).
        for name, make in CASES:
            with self.subTest(tiling=name):
                layout = make().layout(200, 150, helpers.random_image(150, 200))
                pixels = np.bincount(layout.label_map().ravel(), minlength=layout.n)
                box = geometry.bounds(layout.poly, layout.count)
                perimeter = 2 * ((box[:, 2] - box[:, 0]) + (box[:, 3] - box[:, 1]))
                self.assertTrue((np.abs(pixels - layout.area) <= perimeter + 2).all(), name)


class TriangleTest(unittest.TestCase):
    def test_left_edge_is_covered(self):
        # Regression for trixel-art's "white triangles on the left edge".
        layout = Triangles(20).layout(64, 64)
        lab = layout.label_map()
        self.assertEqual(lab[:, 0].min() >= 0, True)

    def test_side_and_orientation(self):
        layout = Triangles(10).layout(100, 100)
        full = layout.area[np.isclose(layout.area, 25 * np.sqrt(3))]
        self.assertGreater(len(full), 50)  # interior triangles are equilateral, side 10


class HexagonTest(unittest.TestCase):
    def test_regular_hexagons_inside(self):
        layout = Hexagons(10).layout(200, 200)
        hexagon_area = 1.5 * np.sqrt(3) * 100
        self.assertGreater(np.isclose(layout.area, hexagon_area).sum(), 100)


class SizeValidation(unittest.TestCase):
    def test_rejects_bad_sizes(self):
        for bad in (0, -3):
            for cls in (Triangles, Hexagons, Squares):
                with self.assertRaises(ValueError):
                    cls(bad)
            with self.assertRaises(ValueError):
                Voronoi(spacing=bad)
        with self.assertRaises(ValueError):
            Voronoi(points=0)
        with self.assertRaises(ValueError):
            Voronoi(adaptive=2)
        with self.assertRaises(ValueError):
            Voronoi(seeds="hex")


if __name__ == "__main__":
    unittest.main()
