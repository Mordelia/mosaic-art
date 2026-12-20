"""mosaic-art: turn an image into a mosaic of triangles, hexagons, squares or Voronoi cells.

    >>> from PIL import Image
    >>> from mosaic_art import Voronoi, make_mosaic
    >>> m = make_mosaic(Image.open("photo.jpg"), Voronoi(spacing=30, relax=2, seed=1))
    >>> m.save("photo-voronoi.png", aa=2)
    >>> m.save("photo-voronoi.svg")
"""

from pathlib import Path

import numpy as np
from PIL import Image

from . import render
from .color import cell_colors
from .tilings import Hexagons, Squares, Tiling, Triangles
from .voronoi import Voronoi

__all__ = ["Hexagons", "Mosaic", "Squares", "Tiling", "Triangles", "Voronoi", "make_mosaic",
           "TILINGS"]
__version__ = "0.1.0"

TILINGS = {t.name: t for t in (Triangles, Hexagons, Squares, Voronoi)}


class Mosaic:
    """A layout (the cells) and one colour per cell."""

    def __init__(self, layout, colors, labels=None):
        self.layout = layout
        self.colors = colors
        self.labels = labels

    @property
    def size(self):
        return self.layout.width, self.layout.height

    def to_array(self, aa=1, outline=0.0, outline_color=(0, 0, 0)):
        return render.raster(self.layout, self.colors, aa=aa, outline=outline,
                             outline_color=outline_color, labels=self.labels)

    def to_image(self, **kwargs):
        return Image.fromarray(self.to_array(**kwargs), "RGB")

    def to_svg(self, outline=0.0, outline_color=(0, 0, 0), precision=2):
        return render.svg(self.layout, self.colors, outline=outline,
                          outline_color=outline_color, precision=precision)

    def save(self, path, aa=1, outline=0.0, outline_color=(0, 0, 0), quality=92):
        """Write a raster image, or SVG when ``path`` ends in ``.svg``."""
        path = Path(path)
        if path.suffix.lower() == ".svg":
            path.write_text(self.to_svg(outline=outline, outline_color=outline_color),
                            encoding="utf-8")
            return
        img = self.to_image(aa=aa, outline=outline, outline_color=outline_color)
        options = {"quality": quality} if path.suffix.lower() in (".jpg", ".jpeg", ".webp") else {}
        img.save(path, **options)


def make_mosaic(image, tiling, color="mean", gray=False):
    """Cut ``image`` (a PIL image or an (H, W, 3) uint8 array) with ``tiling``."""
    if isinstance(image, Image.Image):
        pixels = np.asarray(image.convert("RGB"))
    else:
        pixels = np.asarray(image, dtype=np.uint8)
        if pixels.ndim == 2:
            pixels = np.repeat(pixels[..., None], 3, axis=2)
        pixels = pixels[..., :3]
    height, width = pixels.shape[:2]
    layout = tiling.layout(width, height, pixels)
    labels = layout.label_map()
    colors = cell_colors(pixels, labels, layout.n, mode=color, gray=gray,
                         fallback=layout.centroid)
    return Mosaic(layout, colors, labels)
