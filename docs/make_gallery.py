"""Regenerate docs/gallery/ from the sample photo kept in legacy/.

    python3 docs/make_gallery.py

Every image is made with the CLI, so the commands below are also examples.
"""
import shlex
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "gallery"
SOURCE = ROOT / "legacy" / "trixel-art" / "japan.jpg"
SIZE = 640

RUNS = [
    ("triangles.png", "triangles -s 12"),
    ("hexagons.png", "hexagons -s 8"),
    ("squares.png", "squares -s 10 --dominant"),
    ("voronoi.png", "voronoi -s 10 --seed 1"),
    ("voronoi-adaptive.png", "voronoi -s 18 --adaptive 1 --relax 2 --outline 1 --outline-color 20,20,20 --seed 1"),
    ("voronoi-random.png", "voronoi -s 12 --seeds random --relax 0 --dominant --seed 1"),
    ("triangles-gray.png", "triangles -s 12 --gray --aa 3"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with Image.open(SOURCE) as im:
        w, h = im.size
        top = int(h * 0.21)  # Fuji and the pagoda in one square
        crop = im.convert("RGB").crop((0, top, w, top + w)).resize((SIZE, SIZE), Image.LANCZOS)
    original = OUT / "original.jpg"
    crop.save(original, quality=90)
    for name, args in RUNS:
        cmd = [sys.executable, "-m", "mosaic_art", *shlex.split(args), str(original), str(OUT / name), "-q"]
        subprocess.run(cmd, check=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src")})
        print(f"mosaic-art {args} original.jpg {name}")


if __name__ == "__main__":
    main()
