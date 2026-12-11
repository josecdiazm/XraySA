"""
Multi-position detector helpers: combine images taken with the detector
moved between positions (e.g. to fill Pilatus module gaps).

Canvas stitch: place each position's image on a common pixel canvas at an
integer (row, col) offset and average the unmasked pixels, matching the
beamline's stitched-image output (mean of unmasked pixels, 0 where no
position covers a pixel).
"""

from __future__ import annotations

import numpy as np

try:
    import fabio
    HAS_FABIO = True
except ImportError:
    HAS_FABIO = False


def load_mask_file(path: str) -> np.ndarray:
    """
    Load a mask from .npy (or .msk/.edf/any fabio format) as a boolean
    array, True = bad (masked) pixel, i.e. any non-zero value.
    """
    if path.lower().endswith(".npy"):
        arr = np.load(path)
    else:
        if not HAS_FABIO:
            raise RuntimeError("fabio is not installed; cannot read this mask format.")
        arr = fabio.open(path).data
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"mask '{path}' must be 2-D, got shape {arr.shape}")
    return arr != 0


def auto_canvas_shape(shapes, offsets) -> tuple[int, int]:
    """Smallest canvas that holds every image at its (row, col) offset."""
    rows = max(r + h for (h, _w), (r, _c) in zip(shapes, offsets))
    cols = max(c + w for (_h, w), (_r, c) in zip(shapes, offsets))
    return int(rows), int(cols)


def stitch_canvas(
    images: list[np.ndarray],
    masks: list[np.ndarray | None],
    offsets: list[tuple[int, int]],
    canvas_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stitch N position images onto one canvas.

    images  : list of 2-D arrays
    masks   : list of boolean arrays (True = bad pixel) or None (no mask),
              each the same shape as its image
    offsets : list of integer (row, col) positions of each image's
              top-left pixel on the canvas
    canvas_shape : (rows, cols); None = smallest canvas holding all images

    Returns
    -------
    stitched : float32 canvas, mean of the unmasked pixels landing on each
               canvas pixel, 0 where none do
    coverage : uint16 canvas, how many unmasked pixels landed on each pixel

    Sums are accumulated in float64 and the mean cast to float32 once; this
    reproduces the 28-ID beamline's stitched TIFF bit-for-bit.
    """
    n = len(images)
    if n == 0:
        raise ValueError("No images to stitch.")
    if not (len(masks) == len(offsets) == n):
        raise ValueError("images, masks and offsets must have the same length.")

    offs = []
    for i, off in enumerate(offsets):
        r, c = off
        if r is None or c is None:
            raise ValueError(f"Position {i}: row/col offset is missing.")
        if float(r) != int(r) or float(c) != int(c):
            raise ValueError(f"Position {i}: offsets must be integers, got ({r}, {c}).")
        r, c = int(r), int(c)
        if r < 0 or c < 0:
            raise ValueError(f"Position {i}: offsets must be ≥ 0, got ({r}, {c}).")
        offs.append((r, c))

    shapes = [np.shape(im) for im in images]
    for i, (im, mk) in enumerate(zip(images, masks)):
        if np.ndim(im) != 2:
            raise ValueError(f"Position {i}: image must be 2-D, got shape {np.shape(im)}.")
        if mk is not None and np.shape(mk) != np.shape(im):
            raise ValueError(
                f"Position {i}: mask shape {np.shape(mk)[0]} × {np.shape(mk)[1]} does not "
                f"match image shape {np.shape(im)[0]} × {np.shape(im)[1]}."
            )

    if canvas_shape is None:
        canvas_shape = auto_canvas_shape(shapes, offs)
    canvas_shape = (int(canvas_shape[0]), int(canvas_shape[1]))
    for i, ((h, w), (r, c)) in enumerate(zip(shapes, offs)):
        if r + h > canvas_shape[0] or c + w > canvas_shape[1]:
            raise ValueError(
                f"Position {i}: image {h} × {w} at offset ({r}, {c}) extends to "
                f"({r + h}, {c + w}), outside the {canvas_shape[0]} × {canvas_shape[1]} canvas."
            )

    total = np.zeros(canvas_shape, dtype=np.float64)
    coverage = np.zeros(canvas_shape, dtype=np.uint16)
    for im, mk, (r, c) in zip(images, masks, offs):
        im = np.asarray(im)
        h, w = im.shape
        good = np.ones(im.shape, dtype=bool) if mk is None else ~np.asarray(mk, dtype=bool)
        total[r:r + h, c:c + w][good] += im[good]
        coverage[r:r + h, c:c + w] += good

    stitched = np.zeros(canvas_shape, dtype=np.float64)
    np.divide(total, coverage, out=stitched, where=coverage > 0)
    return stitched.astype(np.float32), coverage


def write_float32_tiff(path: str, data: np.ndarray) -> None:
    """Write a 2-D array as a float32 TIFF (via fabio, already a dependency)."""
    if not HAS_FABIO:
        raise RuntimeError("fabio is not installed; cannot write TIFF.")
    fabio.tifimage.TifImage(data=np.asarray(data, dtype=np.float32)).write(path)
