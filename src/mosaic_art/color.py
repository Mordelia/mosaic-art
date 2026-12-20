"""One colour per cell, reduced from the pixels the cell covers."""

import numpy as np

LUMA = np.array([0.299, 0.587, 0.114])  # Rec. 601, as in the original scripts


def _sample(pixels, points):
    """Pixel value under each point (clamped to the image), as floats."""
    h, w = pixels.shape[:2]
    x = np.clip(points[:, 0].astype(np.int64), 0, w - 1)
    y = np.clip(points[:, 1].astype(np.int64), 0, h - 1)
    return pixels[y, x].astype(np.float64)


def cell_colors(pixels, labels, n, mode="mean", gray=False, fallback=None, bits=5):
    """RGB colour (uint8, shape ``(n, 3)``) of each of the ``n`` cells.

    pixels    (H, W, 3) uint8 image
    labels    (H, W) cell index of each pixel
    mode      "mean": average colour; "dominant": most frequent colour, where
              colours are first binned to ``bits`` bits per channel (exact
              colours are almost all unique in a photo, which made the
              original "dominant" pick an arbitrary pixel) and the pixels of
              the winning bin are averaged
    gray      reduce the Rec. 601 luminance instead of RGB
    fallback  (n, 2) points sampled for cells that contain no pixel centre
              (slivers along the canvas edge)
    """
    if mode not in ("mean", "dominant"):
        raise ValueError(f"mode must be 'mean' or 'dominant', got {mode!r}")
    lab = labels.ravel().astype(np.int64)
    flat = pixels.reshape(-1, 3)
    values = (flat @ LUMA)[:, None] if gray else flat.astype(np.float64)
    channels = values.shape[1]
    counts = np.bincount(lab, minlength=n)

    if mode == "mean":
        sums = np.stack([np.bincount(lab, weights=values[:, c], minlength=n)
                         for c in range(channels)], axis=1)
        out = sums / np.maximum(counts, 1)[:, None]
    else:
        if gray:
            q = np.clip(np.round(values[:, 0]), 0, 255).astype(np.int64)
            nbins = 256
        else:
            shift = 8 - bits
            q8 = flat.astype(np.int64) >> shift
            q = (q8[:, 0] << (2 * bits)) | (q8[:, 1] << bits) | q8[:, 2]
            nbins = 1 << (3 * bits)
        key = lab * nbins + q
        uniq, freq = np.unique(key, return_counts=True)
        owner = uniq // nbins
        order = np.lexsort((-freq, owner))
        first = np.ones(len(order), dtype=bool)
        first[1:] = owner[order][1:] != owner[order][:-1]
        mode_key = np.full(n, -1, dtype=np.int64)
        mode_key[owner[order][first]] = uniq[order][first]
        if gray:
            out = (mode_key % nbins).astype(np.float64)[:, None]
        else:
            hit = key == mode_key[lab]
            w = hit.astype(np.float64)
            m = np.bincount(lab, weights=w, minlength=n)
            sums = np.stack([np.bincount(lab, weights=w * values[:, c], minlength=n)
                             for c in range(channels)], axis=1)
            out = sums / np.maximum(m, 1)[:, None]

    empty = counts == 0
    if empty.any():
        if fallback is None:
            out[empty] = 255.0
        else:
            sample = _sample(pixels, fallback[empty])
            out[empty] = (sample @ LUMA)[:, None] if gray else sample
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return np.repeat(out, 3, axis=1) if gray else out
