"""Command line: ``mosaic-art TILING INPUT OUTPUT [OUTPUT ...] [options]``."""

import argparse
import sys
import time
from pathlib import Path

from PIL import Image, ImageColor, UnidentifiedImageError

from . import Hexagons, Squares, Triangles, Voronoi, __version__, make_mosaic

RASTER = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}

EPILOG = """examples:
  mosaic-art triangles photo.jpg out.png --size 40
  mosaic-art voronoi photo.jpg out.png out.svg --spacing 30 --relax 2 --aa 2
  mosaic-art voronoi photo.jpg out.png --adaptive 0.8 --outline 1.5 --outline-color '#202020'
  mosaic-art hexagons photo.jpg out.jpg --size 18 --gray --color dominant
"""


def _positive(kind):
    def parse(text):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
        if value <= 0:
            raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
        return value
    return parse


def _fraction(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def _non_negative_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text}")
    return value


def _non_negative_float(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text}")
    return value


def _color(text):
    """A CSS name, #hex, rgb(...) or plain R,G,B."""
    parts = text.split(",")
    if len(parts) == 3 and all(x.strip().isdigit() for x in parts):
        rgb = tuple(int(x) for x in parts)
        if all(v <= 255 for v in rgb):
            return rgb
    try:
        return ImageColor.getrgb(text)[:3]
    except ValueError:
        raise argparse.ArgumentTypeError(f"unknown colour: {text!r} (use a name, #rrggbb or R,G,B)") from None


def _common(p):
    p.add_argument("input", type=Path, help="image to transform")
    p.add_argument("outputs", type=Path, nargs="+", metavar="output",
                   help="one or more files; the extension picks the format (.png, .jpg, .svg…)")
    g = p.add_argument_group("colour and rendering")
    g.add_argument("--color", choices=("mean", "dominant"), default="mean",
                   help="cell colour: average (default) or most frequent")
    g.add_argument("--dominant", dest="color", action="store_const", const="dominant",
                   help="same as --color dominant (option name of the original scripts)")
    g.add_argument("--gray", "--grayscale", dest="gray", action="store_true",
                   help="grey levels (Rec. 601 luminance)")
    g.add_argument("--aa", type=_positive(int), default=1, metavar="N",
                   help="anti-aliasing: N x N samples per pixel (default 1, try 2 or 3)")
    g.add_argument("--outline", type=_non_negative_float, default=0.0, metavar="PX",
                   help="joint width between cells, in pixels (default 0)")
    g.add_argument("--outline-color", type=_color, default=(0, 0, 0), metavar="COLOR",
                   help="joint colour, e.g. '#202020' or 'white' (default black)")
    g.add_argument("--quality", type=_positive(int), default=92,
                   help="JPEG/WebP quality (default 92)")
    p.add_argument("-q", "--quiet", action="store_true", help="print nothing on success")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="mosaic-art",
        description="Turn an image into a mosaic of triangles, hexagons, squares or Voronoi cells.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"mosaic-art {__version__}")
    sub = parser.add_subparsers(dest="tiling", required=True, metavar="TILING")

    for name, helptext, default in (
            ("triangles", "equilateral triangles (side in pixels)", 20.0),
            ("hexagons", "regular hexagons (side in pixels)", 12.0),
            ("squares", "squares (side in pixels)", 16.0)):
        p = sub.add_parser(name, help=helptext, description=helptext)
        p.add_argument("-s", "--size", type=_positive(float), default=default,
                       help=f"cell side in pixels (default {default:g})")
        _common(p)

    p = sub.add_parser("voronoi", help="Voronoi cells around seeds",
                       description="Voronoi cells around seeds.")
    size = p.add_mutually_exclusive_group()
    size.add_argument("-s", "--spacing", type=_positive(float), default=20.0,
                      help="mean distance between seeds in pixels (default 20)")
    size.add_argument("--points", type=_positive(int), help="number of cells, instead of --spacing")
    p.add_argument("--seeds", choices=("grid", "random"), default="grid",
                   help="initial seeds: jittered grid (default) or uniform random")
    p.add_argument("--jitter", type=_fraction, default=1.0,
                   help="grid seeds: 0 = regular, 1 = fully jittered (default 1)")
    p.add_argument("--relax", type=_non_negative_int, default=1, metavar="N",
                   help="Lloyd iterations: more = more even cells (default 1, 0 = raw seeds)")
    p.add_argument("--adaptive", type=_fraction, default=0.0, metavar="A",
                   help="0..1: smaller cells where the image has detail (default 0)")
    p.add_argument("--seed", type=int, help="random seed, for reproducible output")
    _common(p)
    return parser


def _tiling(args):
    if args.tiling == "triangles":
        return Triangles(args.size)
    if args.tiling == "hexagons":
        return Hexagons(args.size)
    if args.tiling == "squares":
        return Squares(args.size)
    return Voronoi(spacing=args.spacing, points=args.points, seeds=args.seeds,
                   jitter=args.jitter, relax=args.relax, adaptive=args.adaptive, seed=args.seed)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    for out in args.outputs:
        if out.suffix.lower() not in RASTER | {".svg"}:
            parser.error(f"unsupported output format: {out.name} "
                         f"(use one of {', '.join(sorted(RASTER | {'.svg'}))})")
    try:
        image = Image.open(args.input)
        image.load()
    except (OSError, UnidentifiedImageError) as exc:
        print(f"mosaic-art: cannot read {args.input}: {exc}", file=sys.stderr)
        return 1

    start = time.perf_counter()
    mosaic = make_mosaic(image, _tiling(args), color=args.color, gray=args.gray)
    for out in args.outputs:
        try:
            mosaic.save(out, aa=args.aa, outline=args.outline,
                        outline_color=args.outline_color, quality=args.quality)
        except OSError as exc:
            print(f"mosaic-art: cannot write {out}: {exc}", file=sys.stderr)
            return 1
    if not args.quiet:
        names = ", ".join(str(o) for o in args.outputs)
        w, h = mosaic.size
        print(f"{args.tiling}: {mosaic.layout.n} cells on {w}x{h}, "
              f"{time.perf_counter() - start:.2f} s -> {names}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
