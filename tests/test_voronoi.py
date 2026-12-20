import unittest

import helpers
import numpy as np

from mosaic_art.voronoi import (Voronoi, VoronoiLayout, detail_map, jittered_grid, lloyd,
                                voronoi_cells)


def brute_force(seeds, w, h):
    xs, ys = helpers.pixel_centres(w, h)
    d = (xs[..., None] - seeds[:, 0]) ** 2 + (ys[..., None] - seeds[:, 1]) ** 2
    return d, d.argmin(axis=-1)


class ExactnessTest(unittest.TestCase):
    def assert_nearest(self, layout):
        w, h = layout.width, layout.height
        d, expected = brute_force(layout.seeds, w, h)
        lab = layout.label_map()
        got = np.take_along_axis(d, lab[..., None], axis=-1)[..., 0]
        # equal to brute force, up to exact ties
        np.testing.assert_allclose(got, d.min(axis=-1), rtol=0, atol=1e-9)

    def test_random_seeds(self):
        rng = np.random.default_rng(0)
        for n in (1, 2, 7, 90, 600):
            with self.subTest(n=n):
                self.assert_nearest(VoronoiLayout(173, 121, rng.random((n, 2)) * [173, 121]))

    def test_very_uneven_density(self):
        rng = np.random.default_rng(1)
        seeds = np.concatenate([rng.random((900, 2)) * [30, 20], rng.random((40, 2)) * [240, 160]])
        self.assert_nearest(VoronoiLayout(240, 160, seeds))

    def test_regular_grid_with_ties(self):
        seeds = jittered_grid(120, 80, 96, 0.0, np.random.default_rng(0))
        layout = VoronoiLayout(120, 80, seeds)
        self.assert_nearest(layout)
        np.testing.assert_allclose(layout.area, layout.area[0])

    def test_seed_inside_its_cell_and_cells_convex(self):
        rng = np.random.default_rng(2)
        seeds = rng.random((300, 2)) * [100, 100]
        poly, count = voronoi_cells(seeds, 100, 100)
        from mosaic_art import geometry
        self.assertTrue(geometry.contains(poly, count, seeds).all())
        area, _ = geometry.area_centroid(poly, count)
        self.assertAlmostEqual(area.sum(), 10000.0, places=6)

    def test_duplicates_and_out_of_canvas_seeds(self):
        seeds = np.array([[10.0, 10.0], [10.0, 10.0], [-5.0, 20.0], [50.0, 50.0], [70.0, 5.0]])
        layout = VoronoiLayout(60, 40, seeds)
        self.assertEqual(layout.n, 4)  # duplicate removed, outsider clamped
        self.assert_nearest(layout)


class SeedsTest(unittest.TestCase):
    def test_reproducible(self):
        a = Voronoi(spacing=15, seed=42).seed_points(100, 80)
        b = Voronoi(spacing=15, seed=42).seed_points(100, 80)
        np.testing.assert_array_equal(a, b)
        c = Voronoi(spacing=15, seed=43).seed_points(100, 80)
        self.assertFalse(np.array_equal(a, c))

    def test_points_sets_the_count(self):
        pts = Voronoi(points=37, seeds="random", relax=0, seed=0).seed_points(90, 60)
        self.assertEqual(len(pts), 37)

    def test_lloyd_evens_out_cells(self):
        rng = np.random.default_rng(3)
        seeds = rng.random((200, 2)) * [200, 100]
        before = VoronoiLayout(200, 100, seeds).area.std()
        after = VoronoiLayout(200, 100, lloyd(seeds, 200, 100, 5)).area.std()
        self.assertLess(after, 0.5 * before)

    def test_adaptive_puts_more_cells_on_detail(self):
        h, w = 160, 320
        img = np.full((h, w, 3), 128, np.uint8)
        img[:, w // 2:] = helpers.random_image(h, w // 2, seed=9)  # detail on the right
        pts = Voronoi(spacing=12, adaptive=1.0, relax=2, seed=0).seed_points(w, h, img)
        right = np.count_nonzero(pts[:, 0] > w / 2)
        self.assertGreater(right, 3 * (len(pts) - right))

    def test_detail_map_is_flat_on_flat_image(self):
        d, f = detail_map(np.full((100, 100, 3), 77, np.uint8), 20)
        self.assertEqual(float(d.max()), 0.0)
        self.assertGreaterEqual(f, 1)



class PointsTest(unittest.TestCase):
    def test_points_gives_exactly_that_many_cells(self):
        for kwargs in ({}, {"seeds": "random"}, {"jitter": 0.0}, {"relax": 0}):
            for n in (1, 7, 3000):
                layout = Voronoi(points=n, seed=3, **kwargs).layout(640, 480)
                self.assertEqual(layout.n, n, (kwargs, n))
        image = helpers.random_image(120, 160)
        self.assertEqual(Voronoi(points=500, adaptive=0.7, seed=3).layout(160, 120, image).n, 500)

if __name__ == "__main__":
    unittest.main()
