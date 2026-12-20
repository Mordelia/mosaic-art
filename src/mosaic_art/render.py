"""Turn a layout and its colours into pixels or SVG."""

import math

import numpy as np


def _dilate(mask, size):
    """Grow a boolean mask with a ``size x size`` square (separable box max)."""
    if size <= 1:
        return mask
    lo = (size - 1) // 2
    hi = size - 1 - lo
    out = mask
    for axis in (0, 1):
        m = out.astype(np.int32)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (lo + 1, hi)
        c = np.cumsum(np.pad(m, pad), axis=axis)
        a = np.take(c, np.arange(size, c.shape[axis]), axis=axis)
        b = np.take(c, np.arange(0, c.shape[axis] - size), axis=axis)
        out = (a - b) > 0
    return out


def _edges(lab):
    """Samples that sit on a boundary between two cells."""
    e = np.zeros(lab.shape, dtype=bool)
    diff = lab[:, 1:] != lab[:, :-1]
    e[:, 1:] |= diff
    e[:, :-1] |= diff
    diff = lab[1:] != lab[:-1]
    e[1:] |= diff
    e[:-1] |= diff
    return e


def raster(layout, colors, aa=1, outline=0.0, outline_color=(0, 0, 0), labels=None, rows=256):
    """Render to an (H, W, 3) uint8 array.

    aa       samples per pixel along each axis (1 = hard edges, as before;
             2 or 3 = anti-aliased edges)
    outline  joint width in pixels between cells (0 = none)
    labels   precomputed label map at aa=1, reused when it fits
    """
    aa = int(aa)
    if aa < 1:
        raise ValueError(f"aa must be >= 1, got {aa}")
    colors = np.asarray(colors, dtype=np.uint8)
    line = np.asarray(outline_color, dtype=np.float64)
    w, h = layout.width, layout.height
    if aa == 1 and outline <= 0 and labels is not None:
        return colors[labels]
    out = np.empty((h, w, 3), dtype=np.uint8)
    thick = int(round(outline * aa)) if outline > 0 else 0
    margin = int(math.ceil(thick / aa)) + 1 if thick else 0
    for y0 in range(0, h, rows):
        y1 = min(h, y0 + rows)
        ya, yb = max(0, y0 - margin), min(h, y1 + margin)
        if aa == 1 and labels is not None:
            lab = labels[ya:yb]
        else:
            lab = layout.labels(ya, yb, aa)
        rgb = colors[lab].astype(np.float64)
        if thick:
            # _edges marks both sides of a boundary (2 samples wide);
            # widen to the requested thickness.
            mask = _dilate(_edges(lab), max(1, thick - 1))
            rgb[mask] = line
        top = (y0 - ya) * aa
        rgb = rgb[top:top + (y1 - y0) * aa]
        if aa > 1:
            rgb = rgb.reshape(y1 - y0, aa, w, aa, 3).mean(axis=(1, 3))
        out[y0:y1] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out


def _fmt(v, precision):
    s = f"{v:.{precision}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def svg(layout, colors, outline=0.0, outline_color=(0, 0, 0), precision=2):
    """SVG document with one path per cell.

    Without an outline every path is also stroked in its own colour (0.5 px)
    so that viewers do not show hairline seams between touching cells.
    """
    colors = np.asarray(colors, dtype=np.uint8)
    w, h = layout.width, layout.height
    hexes = ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in colors]
    if outline > 0:
        stroke = "#%02x%02x%02x" % tuple(int(v) for v in outline_color)
        group = f'<g stroke="{stroke}" stroke-width="{_fmt(outline, 3)}" stroke-linejoin="round">'
    else:
        group = '<g stroke-width="0.5" stroke-linejoin="round">'
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        group,
    ]
    poly = np.round(layout.poly, precision)
    area = layout.area
    for i in range(layout.n):
        c = int(layout.count[i])
        if c < 3 or area[i] <= 1e-9:
            continue
        pts = poly[i, :c]
        d = "M" + "L".join(f"{_fmt(x, precision)} {_fmt(y, precision)}" for x, y in pts) + "Z"
        if outline > 0:
            parts.append(f'<path d="{d}" fill="{hexes[i]}"/>')
        else:
            parts.append(f'<path d="{d}" fill="{hexes[i]}" stroke="{hexes[i]}"/>')
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
