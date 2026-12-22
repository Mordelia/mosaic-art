# mosaic-art

Turn an image into a mosaic of flat-coloured cells: triangles, hexagons,
squares or Voronoi cells. One command, one Python package, numpy and Pillow
only.

mosaic-art replaces two earlier scripts, [trixel-art](legacy/trixel-art) and
[voronoi-art](legacy/voronoi-art). Their code and history are kept under
`legacy/`. The new code computes every cell exactly, takes seconds instead of
minutes, adds hexagons, squares, SVG output, anti-aliasing, outlines and
detail-adaptive Voronoi cells, and no longer needs scipy or shapely.

| original | `triangles -s 12` | `hexagons -s 8` | `squares -s 10 --dominant` |
|---|---|---|---|
| ![](docs/gallery/original.jpg) | ![](docs/gallery/triangles.png) | ![](docs/gallery/hexagons.png) | ![](docs/gallery/squares.png) |
| **`voronoi -s 10`** | **`voronoi -s 18 --adaptive 1 --relax 2 --outline 1`** | **`voronoi --seeds random --relax 0 --dominant`** | **`triangles -s 12 --gray --aa 3`** |
| ![](docs/gallery/voronoi.png) | ![](docs/gallery/voronoi-adaptive.png) | ![](docs/gallery/voronoi-random.png) | ![](docs/gallery/triangles-gray.png) |

The images are 640 × 640; `python3 docs/make_gallery.py` rebuilds them.

## Install

Python 3.10 or later.

```sh
pip install .            # or: pip install -e . while working on it
mosaic-art --help
```

Without installing: `PYTHONPATH=src python3 -m mosaic_art --help`.

## Command line

```sh
mosaic-art TILING INPUT OUTPUT [OUTPUT ...] [options]
```

The extension of each output picks its format (`.png`, `.jpg`, `.webp`, `.svg`,
…), so a single run can write a PNG and an SVG of the same mosaic.

```sh
mosaic-art triangles photo.jpg out.png                  # side 20 px
mosaic-art hexagons photo.jpg out.png out.svg -s 16
mosaic-art voronoi photo.jpg out.png --points 3000 --seed 42
mosaic-art voronoi photo.jpg out.png -s 30 --adaptive 0.8 --relax 2
mosaic-art squares photo.jpg out.jpg -s 8 --dominant --quality 85
mosaic-art triangles photo.jpg out.png --outline 1 --outline-color 20,20,20
```

| Tiling | Size option | Default |
|---|---|---|
| `triangles` | `-s/--size`: side of a triangle | 20 |
| `hexagons` | `-s/--size`: side (= circumradius) of a hexagon | 12 |
| `squares` | `-s/--size`: side of a square | 16 |
| `voronoi` | `-s/--spacing`: mean distance between seeds, or `--points N` | 20 |

Voronoi only:

| Option | Effect |
|---|---|
| `--seeds grid\|random` | start from a jittered grid (default) or uniform random points |
| `--jitter J` | grid seeds: 0 = regular grid, 1 = fully jittered (default) |
| `--relax N` | Lloyd iterations; more gives rounder, more even cells (default 1, 0 = raw seeds) |
| `--adaptive A` | 0 to 1: smaller cells where the image has detail (default 0) |
| `--seed N` | random seed; the same seed gives the same image |

All tilings:

| Option | Effect |
|---|---|
| `--color mean\|dominant`, `--dominant` | average colour of the cell (default), or its most frequent colour |
| `--gray`, `--grayscale` | grey levels (Rec. 601 luminance) |
| `--aa N` | anti-aliasing, N × N samples per pixel (2 or 3 is enough) |
| `--outline PX`, `--outline-color C` | lines between cells; `C` is a name, `#rrggbb` or `R,G,B` |
| `--quality Q` | JPEG/WebP quality (default 92) |
| `-q` | print nothing on success |

`--dominant`, `--grayscale` and `--points` keep the names of the original
scripts. Usage errors exit with code 2, unreadable or unwritable files with 1.

## Python

```python
from PIL import Image
from mosaic_art import make_mosaic, Triangles, Hexagons, Squares, Voronoi

image = Image.open("photo.jpg")
mosaic = make_mosaic(image, Voronoi(spacing=24, adaptive=0.8, relax=2, seed=1),
                     color="dominant")

mosaic.save("out.png", aa=2)                 # format from the extension
mosaic.save("out.svg", outline=0.5)
array = mosaic.to_array(aa=3)                # (h, w, 3) uint8
picture = mosaic.to_image(outline=1, outline_color=(20, 20, 20))
```

`make_mosaic(image, tiling, color="mean", gray=False)` accepts a Pillow image
or an `(h, w, 3)` array. A `Mosaic` keeps its cells (`mosaic.layout`) and their
colours (`mosaic.colors`), so one mosaic can be rendered several times at no
extra cost.

## How it works

Every tiling produces the same structure: the polygons of its cells, clipped to
the image, and a way to tell which cell contains any point.

- **Which cell contains a pixel.** Triangles, hexagons and squares answer
  analytically, a few array operations per pixel: there is no polygon test and no
  loop. Voronoi cells use a bucket grid: each bucket lists the few cells whose
  bounding box overlaps it, and the nearest seed among those is the answer.
- **Exact Voronoi cells.** Each cell starts as the image rectangle and is cut by
  the bisector with every nearby seed (batched Sutherland–Hodgman clipping in
  numpy). Seeds are gathered ring by ring; a cell is final once every seed
  within twice its radius has cut it. The tests check every pixel against a
  brute-force nearest-seed search.
- **Lloyd relaxation** moves each seed to the centroid of its cell (exact
  polygon centroid; density-weighted in adaptive mode).
- **Adaptive density.** Detail is the blurred gradient magnitude of the image.
  Seeds are drawn with density `1 + 15·A·detail`, then relaxed, so cells shrink
  along edges and in textured areas and grow in flat ones.
- **Colour.** Mean: per-cell sums with `np.bincount`. Dominant: colours are
  binned at 5 bits per channel, the most populated bin wins, and the cell takes
  the mean of the pixels in that bin.
- **Rendering.** The raster is filled by labelling each pixel (N × N sub-pixels
  with `--aa`), strip by strip to bound memory. SVG writes one path per cell,
  stroked in its own colour so viewers do not show hairline seams.

## Performance

`python3 benchmarks/bench.py legacy/trixel-art/japan.jpg`, one core of an AMD
Athlon Silver 3050U, numpy 2.5, Pillow 13. trixel-art runs on a quarter-size
copy (1040 × 1560), otherwise it takes too long. The difference columns compare
the two outputs.

| image | tiling | trixel-art (1 process) | mosaic-art | speed-up | mean abs. diff | px within 8 levels |
|---|---|---:|---:|---:|---:|---:|
| 1040 × 1560 | triangles 25 | 39.38 s | 0.11 s | ×355 | 1.30 | 97.9 % |
| 1040 × 1560 | triangles 10 | 239.64 s | 0.19 s | ×1291 | 2.20 | 94.2 % |
| 4160 × 6240 | triangles 20 | – | 2.28 s | – | – | – |
| 4160 × 6240 | hexagons 12 | – | 2.87 s | – | – | – |
| 4160 × 6240 | voronoi 20 | – | 5.80 s | – | – | – |
| 4160 × 6240 | voronoi 40 adaptive | – | 5.26 s | – | – | – |

mosaic-art times cover cells, colours and the final image, without file I/O.
trixel-art is timed through its own function, which also reads and writes the
file (a small share at this size). voronoi-art could not be timed here: it needs
scipy and shapely.

The small differences with trixel-art come from cell borders. trixel-art draws
each triangle with `ImageDraw.polygon`, so a pixel on an edge goes to whichever
triangle is drawn last. mosaic-art assigns a pixel to the cell that contains its
centre.

## Differences from the original scripts

- `--dominant` bins colours at 5 bits per channel before taking the mode. The
  exact mode of raw RGB values is often a colour shared by only two or three
  pixels.
- Voronoi starts from a jittered grid with one Lloyd step instead of uniform
  random points; `--seeds random --relax 0` gives the old look.
- `--workers` is gone: one process is faster than the old multi-process
  version.

## Tests

```sh
python3 -m unittest discover -s tests
```

41 tests: geometry, exact cover of every tiling (each pixel in exactly one
cell, areas summing to the image), Voronoi against brute force including very
uneven densities and ties, colours, rendering, and the command line. CI runs
them on Python 3.10, 3.12 and 3.14 (`.github/workflows/ci.yml`).

## Layout

```
src/mosaic_art/
  geometry.py   polygon clipping, areas, centroids
  tilings.py    Layout, triangles, hexagons, squares
  voronoi.py    exact Voronoi cells, seeds, Lloyd, adaptive density
  color.py      mean and dominant colour per cell
  render.py     raster (anti-aliasing, outlines) and SVG
  cli.py        mosaic-art command
tests/          unittest suite
benchmarks/     comparison with trixel-art
docs/           gallery and the script that makes it
legacy/         trixel-art and voronoi-art as they were, with their history
```

## License

MIT, see `LICENSE`. The sample photo comes from the original repositories.
