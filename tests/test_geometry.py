import unittest

import helpers  # noqa: F401
import numpy as np

from mosaic_art import geometry


class ClipTest(unittest.TestCase):
    def test_square_cut_in_half(self):
        poly, count = geometry.rectangle(1, 10, 10)
        poly, count = geometry.clip(poly, count, np.array([[5.0, 0.0]]), np.array([[1.0, 0.0]]))
        self.assertEqual(count[0], 4)
        area, centroid = geometry.area_centroid(poly, count)
        self.assertAlmostEqual(area[0], 50.0)
        np.testing.assert_allclose(centroid[0], [2.5, 5.0])

    def test_corner_cut_adds_a_vertex(self):
        poly, count = geometry.rectangle(1, 10, 10)
        poly, count = geometry.clip(poly, count, np.array([[10.0, 8.0]]), np.array([[1.0, 1.0]]))
        self.assertEqual(count[0], 5)
        area, _ = geometry.area_centroid(poly, count)
        self.assertAlmostEqual(area[0], 100.0 - 2.0)  # corner x + y > 18 is a 2x2 half square

    def test_half_plane_containing_the_polygon_changes_nothing(self):
        poly, count = geometry.rectangle(1, 4, 3)
        out, c = geometry.clip(poly, count, np.array([[100.0, 0.0]]), np.array([[1.0, 0.0]]))
        self.assertEqual(c[0], 4)
        np.testing.assert_allclose(out[0, :4], poly[0, :4])

    def test_batch_matches_one_by_one(self):
        rng = np.random.default_rng(1)
        n = 50
        poly, count = geometry.rectangle(n, 20, 10)
        point = rng.random((n, 2)) * [20, 10]
        normal = rng.normal(size=(n, 2))
        batch, bc = geometry.clip(poly, count, point, normal)
        for i in range(n):
            single, sc = geometry.clip(poly[i:i + 1], count[i:i + 1], point[i:i + 1], normal[i:i + 1])
            self.assertEqual(bc[i], sc[0])
            np.testing.assert_allclose(batch[i, :bc[i]], single[0, :sc[0]])

    def test_clip_rect_and_bounds(self):
        tri = np.array([[[-5.0, -5.0], [15.0, 5.0], [-5.0, 15.0]]])
        poly, count = geometry.clip_rect(tri, np.array([3]), 10, 10)
        box = geometry.bounds(poly, count)[0]
        self.assertGreaterEqual(box[0], 0.0)
        self.assertLessEqual(box[2], 10.0)
        self.assertLessEqual(box[3], 10.0)

    def test_contains(self):
        poly, count = geometry.rectangle(3, 10, 10)
        pts = np.array([[5.0, 5.0], [10.0, 3.0], [11.0, 3.0]])
        np.testing.assert_array_equal(geometry.contains(poly, count, pts), [True, True, False])

    def test_drop_duplicate_vertices(self):
        poly = np.array([[[0.0, 0.0], [0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]])
        out, c = geometry.drop_duplicate_vertices(poly, np.array([5]))
        self.assertEqual(c[0], 4)


if __name__ == "__main__":
    unittest.main()
