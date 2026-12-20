import unittest

import helpers  # noqa: F401
import numpy as np

from mosaic_art.color import cell_colors


class ColorTest(unittest.TestCase):
    def setUp(self):
        # two cells: left half / right half
        self.labels = np.zeros((4, 6), np.int64)
        self.labels[:, 3:] = 1
        self.img = np.zeros((4, 6, 3), np.uint8)
        self.img[:, :3] = (200, 10, 10)
        self.img[:, 3:] = (0, 0, 255)
        self.img[0, 3] = (255, 255, 255)  # one odd pixel in cell 1

    def test_mean(self):
        c = cell_colors(self.img, self.labels, 2)
        np.testing.assert_array_equal(c[0], (200, 10, 10))
        np.testing.assert_array_equal(c[1], np.round([255 / 12, 255 / 12, 255]).astype(np.uint8))

    def test_dominant_ignores_the_minority(self):
        c = cell_colors(self.img, self.labels, 2, mode="dominant")
        np.testing.assert_array_equal(c[1], (0, 0, 255))

    def test_dominant_on_noisy_colours_averages_the_winning_bin(self):
        rng = np.random.default_rng(0)
        img = np.zeros((10, 10, 3), np.uint8)
        img[:] = (100, 150, 200)
        img[:7] += rng.integers(0, 3, size=(7, 10, 3), dtype=np.uint8)  # all distinct-ish
        img[7:] = (10, 10, 10)
        c = cell_colors(img, np.zeros((10, 10), np.int64), 1, mode="dominant")
        np.testing.assert_allclose(c[0], (101, 151, 201), atol=1)

    def test_gray(self):
        c = cell_colors(self.img, self.labels, 2, gray=True)
        expected = round(200 * 0.299 + 10 * 0.587 + 10 * 0.114)
        np.testing.assert_array_equal(c[0], (expected,) * 3)
        d = cell_colors(self.img, self.labels, 2, mode="dominant", gray=True)
        self.assertEqual(d[1, 0], round(255 * 0.114))

    def test_empty_cell_uses_fallback_point(self):
        c = cell_colors(self.img, self.labels, 3, fallback=np.array([[0, 0], [0, 0], [5.5, 2.5]]))
        np.testing.assert_array_equal(c[2], (0, 0, 255))

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            cell_colors(self.img, self.labels, 2, mode="median")


if __name__ == "__main__":
    unittest.main()
