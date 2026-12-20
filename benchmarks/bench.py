"""Time mosaic-art against the original trixel-art script.

    python benchmarks/bench.py IMAGE [--legacy legacy/trixel-art/triangle_pixelate.py]

The original builds a full-size mask per triangle, so it is timed on a
reduced copy of the image only; mosaic-art is timed on both. The two
triangle renderings are also compared: they differ along the edges (the
original fills each triangle's outline too, so neighbours overwrite each
other in completion order, and its means include those shared pixels) and by
rounding (it truncates means, mosaic-art rounds them).
"""

import argparse
import importlib.util
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mosaic_art import Hexagons, Triangles, Voronoi, make_mosaic  # noqa: E402


def timed(fn, repeat=1):
    best = float("inf")
    result = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return best, result


def load_legacy(path):
    spec = importlib.util.spec_from_file_location("legacy_trixel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--legacy", type=Path, default=Path("legacy/trixel-art/triangle_pixelate.py"))
    p.add_argument("--reduce", type=int, default=4, help="legacy runs on 1/N of the size")
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 40])
    args = p.parse_args()

    full = Image.open(args.image).convert("RGB")
    small = full.resize((full.width // args.reduce, full.height // args.reduce), Image.LANCZOS)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        small_path = Path(tmp) / "small.png"
        small.save(small_path)
        legacy = load_legacy(args.legacy) if args.legacy.exists() else None
        for size in args.sizes:
            s = max(2, size // args.reduce)
            t_new, m = timed(lambda: make_mosaic(small, Triangles(s)).to_array(), repeat=3)
            row = {"image": f"{small.width}x{small.height}", "tiling": f"triangles {s}",
                   "new": t_new}
            if legacy is not None:
                out = Path(tmp) / "legacy.png"
                t_old, _ = timed(lambda: legacy.triangle_pixelate(str(small_path), str(out), s,
                                                                   workers=1))
                old = np.asarray(Image.open(out).convert("RGB")).astype(int)
                diff = np.abs(old - m.astype(int))
                row.update(old=t_old, mad=float(diff.mean()),
                           close=float((diff.max(axis=2) <= 8).mean()))
            rows.append(row)
            print(row, flush=True)
        for tiling in (Triangles(20), Hexagons(12), Voronoi(spacing=20, seed=1),
                       Voronoi(spacing=40, adaptive=0.8, relax=2, seed=1)):
            t_new, _ = timed(lambda: make_mosaic(full, tiling).to_array())
            label = getattr(tiling, "size", None) or getattr(tiling, "spacing", "")
            extra = " adaptive" if getattr(tiling, "adaptive", 0) else ""
            rows.append({"image": f"{full.width}x{full.height}",
                         "tiling": f"{tiling.name} {label:g}{extra}", "new": t_new})
            print(rows[-1], flush=True)

    print("\n| image | tiling | trixel-art (1 proc) | mosaic-art | speed-up | mean abs. diff | px within 8 levels |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        old = f"{r['old']:.2f} s" if "old" in r else "–"
        up = f"×{r['old'] / r['new']:.0f}" if "old" in r else "–"
        mad = f"{r['mad']:.2f}" if "mad" in r else "–"
        close = f"{100 * r['close']:.1f} %" if "close" in r else "–"
        print(f"| {r['image']} | {r['tiling']} | {old} | {r['new']:.2f} s | {up} | {mad} | {close} |")


if __name__ == "__main__":
    main()
