import unittest
import xml.etree.ElementTree as ET

import helpers
import numpy as np

from mosaic_art import Hexagons, Squares, Triangles, Voronoi, make_mosaic


class RasterTest(unittest.TestCase):
    def test_hard_edges_equal_colour_lookup(self):
        m = make_mosaic(helpers.random_image(60, 80), Triangles(12))
        np.testing.assert_array_equal(m.to_array(), m.colors[m.labels])

    def test_anti_aliasing_keeps_flat_areas_and_blends_edges(self):
        img = np.zeros((40, 40, 3), np.uint8)
        img[:, 20:] = 255
        m = make_mosaic(img, Squares(20))
        out = m.to_array(aa=3)
        self.assertEqual(out.shape, (40, 40, 3))
        np.testing.assert_array_equal(out[:, :19], 0)
        m2 = make_mosaic(img, Triangles(17))
        soft = m2.to_array(aa=4)
        hard = m2.to_array()
        self.assertGreater(len(np.unique(soft)), len(np.unique(hard)))

    def test_outline_draws_joints_only(self):
        img = np.full((50, 50, 3), 200, np.uint8)
        m = make_mosaic(img, Squares(25))
        out = m.to_array(outline=2, outline_color=(255, 0, 0))
        red = np.all(out == (255, 0, 0), axis=2)
        self.assertTrue(red[:, 24:26].all() and red[24:26, :].all())
        self.assertFalse(red[5:20, 5:20].any())
        self.assertFalse(red[0, 0])

    def test_strip_rendering_matches_full_render(self):
        m = make_mosaic(helpers.random_image(90, 70), Voronoi(spacing=9, seed=1))
        a = m.to_array(aa=2)
        from mosaic_art import render
        b = render.raster(m.layout, m.colors, aa=2, rows=7)
        np.testing.assert_array_equal(a, b)


class SvgTest(unittest.TestCase):
    def parse(self, m, **kw):
        root = ET.fromstring(m.to_svg(**kw))
        return root, root.findall(".//{http://www.w3.org/2000/svg}path")

    def test_one_path_per_cell_with_its_colour(self):
        for tiling in (Triangles(15), Hexagons(8), Voronoi(spacing=12, seed=2)):
            with self.subTest(tiling=tiling.name):
                m = make_mosaic(helpers.random_image(64, 96), tiling)
                root, paths = self.parse(m)
                self.assertEqual(root.get("viewBox"), "0 0 96 64")
                self.assertEqual(len(paths), m.layout.n)
                first = "#%02x%02x%02x" % tuple(int(v) for v in m.colors[0])
                self.assertEqual(paths[0].get("fill"), first)

    def test_outline_moves_stroke_to_group(self):
        m = make_mosaic(helpers.random_image(30, 30), Squares(10))
        root, paths = self.parse(m, outline=1.5, outline_color=(1, 2, 3))
        group = root.find("{http://www.w3.org/2000/svg}g")
        self.assertEqual(group.get("stroke"), "#010203")
        self.assertIsNone(paths[0].get("stroke"))


if __name__ == "__main__":
    unittest.main()
