import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import helpers
import numpy as np
from PIL import Image

from mosaic_art.cli import main


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.src = self.dir / "in.png"
        Image.fromarray(helpers.random_image(48, 64)).save(self.src)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main([str(a) for a in args])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_every_tiling_writes_raster_and_svg(self):
        for tiling, extra in (("triangles", ["--size", "9"]), ("hexagons", ["-s", "6"]),
                              ("squares", []), ("voronoi", ["--spacing", "8", "--seed", "1"])):
            with self.subTest(tiling=tiling):
                png, svg = self.dir / f"{tiling}.png", self.dir / f"{tiling}.svg"
                code, out, _ = self.run_cli(tiling, self.src, png, svg, *extra)
                self.assertEqual(code, 0)
                self.assertIn("cells", out)
                with Image.open(png) as img:
                    self.assertEqual(img.size, (64, 48))
                self.assertTrue(svg.read_text().startswith("<?xml"))

    def test_options(self):
        jpg = self.dir / "o.jpg"
        code, out, _ = self.run_cli("voronoi", self.src, jpg, "--adaptive", "0.7", "--relax", "2",
                                    "--seed", "3", "--aa", "2", "--outline", "1",
                                    "--outline-color", "white", "--dominant", "--gray", "-q")
        self.assertEqual(code, 0)
        self.assertEqual(out, "")
        with Image.open(jpg) as im:
            img = np.asarray(im.convert("RGB")).astype(int)
        self.assertLess(np.abs(img[..., 0] - img[..., 1]).max(), 8)  # grey (JPEG noise aside)

    def test_same_seed_same_image(self):
        a, b = self.dir / "a.png", self.dir / "b.png"
        self.run_cli("voronoi", self.src, a, "--seed", "7", "--seeds", "random")
        self.run_cli("voronoi", self.src, b, "--seed", "7", "--seeds", "random")
        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_outline_colour_forms(self):
        from mosaic_art.cli import _color
        self.assertEqual(_color("20,20,20"), (20, 20, 20))
        self.assertEqual(_color("#ff8000"), (255, 128, 0))
        self.assertEqual(_color("white"), (255, 255, 255))
        code, _, _ = self.run_cli("squares", self.src, self.dir / "o.png", "-s", "8",
                                  "--outline", "1", "--outline-color", "0, 0, 255", "-q")
        self.assertEqual(code, 0)
        with Image.open(self.dir / "o.png") as im:
            px = np.asarray(im.convert("RGB"))
        self.assertTrue(((px == (0, 0, 255)).all(axis=2)).any())
        code, _, err = self.run_cli("squares", self.src, self.dir / "o.png", "--outline-color", "300,0,0")
        self.assertEqual(code, 2)
        self.assertIn("unknown colour", err)

    def test_errors(self):
        code, _, err = self.run_cli("triangles", self.src, self.dir / "x.png", "--size", "0")
        self.assertEqual(code, 2)
        self.assertIn("must be > 0", err)
        code, _, err = self.run_cli("voronoi", self.src, self.dir / "x.png", "--adaptive", "3")
        self.assertEqual(code, 2)
        code, _, err = self.run_cli("squares", self.src, self.dir / "x.pdf")
        self.assertEqual(code, 2)
        self.assertIn("unsupported output format", err)
        code, _, err = self.run_cli("squares", self.dir / "missing.png", self.dir / "x.png")
        self.assertEqual(code, 1)
        self.assertIn("cannot read", err)
        code, _, err = self.run_cli("voronoi", self.src, self.dir / "x.png", "--points", "5",
                                    "--spacing", "3")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
