"""
Multi-position detector helpers: combine images taken with the detector
moved between positions (e.g. to fill Pilatus module gaps).

Canvas stitch: place each position's image on a common pixel canvas at an
integer (row, col) offset and average the unmasked pixels, matching the
beamline's stitched-image output (mean of unmasked pixels, 0 where no
position covers a pixel).
"""

from __future__ import annotations

import os
import re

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


# ── Folder batch: stitch every sample's position set ──────────────────────────

# "pos<N>" token in a file name, e.g. "..._pilatus-1_pos0-dk_sub_image-00000.tiff".
# Not preceded by a letter (so "compos1te" doesn't match) and followed by a
# separator or the extension; the LAST such token in the name is used.
_POS_TOKEN = re.compile(r"(?<![A-Za-z])pos(\d+)(?=[-_.])", re.IGNORECASE)
# Trailing detector token dropped from the output name, matching the beamline's
# "<sample>_<time>_<uid>_sum.tiff" naming (e.g. "_pilatus-1").
_DETECTOR_SUFFIX = re.compile(r"_pilatus-\d+$", re.IGNORECASE)


def _image_files(folder: str, recursive: bool, extensions) -> list[str]:
    if recursive:
        found = []
        for root, dirs, files in os.walk(folder):
            dirs.sort()
            found += [os.path.join(root, f) for f in sorted(files)
                      if f.lower().endswith(extensions) and not f.startswith(".")]
        return found
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if f.lower().endswith(extensions) and not f.startswith(".")
            and os.path.isfile(os.path.join(folder, f))]


def group_position_sets(paths: list[str]) -> dict[tuple[str, str], dict[int, str]]:
    """
    Group image paths into per-sample position sets: files in the same folder
    whose names are identical apart from their "pos<N>" token belong together.
    Returns {(folder, output_stem): {N: path}}; files without a pos token are
    ignored.
    """
    groups: dict[tuple[str, str], dict[int, list[str]]] = {}
    for path in paths:
        name = os.path.basename(path)
        matches = list(_POS_TOKEN.finditer(name))
        if not matches:
            continue
        m = matches[-1]
        stem = _DETECTOR_SUFFIX.sub("", name[:m.start()].rstrip("_-"))
        key_name = name[:m.start()] + "pos#" + name[m.end():]
        key = (os.path.dirname(path), key_name, stem)
        groups.setdefault(key, {}).setdefault(int(m.group(1)), []).append(path)
    out = {}
    for (folder, _key_name, stem), by_pos in groups.items():
        out.setdefault((folder, stem), {})
        for pos, files in by_pos.items():
            out[(folder, stem)][pos] = files[0] if len(files) == 1 else files
    return out


def stitch_folder(
    folder: str,
    *,
    recursive: bool,
    masks: list[np.ndarray | None],
    offsets: list[tuple[int, int]],
    canvas_shape: tuple[int, int] | None,
    output_folder: str,
    load_image,
    # Detector-image formats only: .npy is left out on purpose, since sample
    # folders also hold per-position .npy masks (e.g. "..._pos0-mask-1.npy")
    # that would otherwise form look-alike "sets".
    extensions=(".tif", ".tiff", ".edf", ".cbf"),
    suffix: str = "_sum",
    progress_cb=None,
) -> list[str]:
    """
    Stitch every position set found in *folder* (optionally its subfolders).
    Position i uses masks[i] / offsets[i]; a set is stitched only if it has
    exactly positions 0..N-1, otherwise it is skipped with a message. Writes
    <stem><suffix>.tiff, <stem><suffix>_coverage.npy and
    <stem><suffix>_uncovered.npy per set into *output_folder*.

    Returns log lines ("✔ ..." / "✘ ..."). progress_cb(i, total, log) is
    called after each set.
    """
    if not folder or not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")
    n = len(offsets)
    expected = set(range(n))
    sets = group_position_sets(_image_files(folder, recursive, extensions))
    if not sets:
        raise ValueError("No files with a 'pos<N>' token found in the folder.")

    # Output-name collisions (same stem from different folders/sets) are
    # refused rather than silently overwriting each other.
    stems: dict[str, int] = {}
    for (_f, stem) in sets:
        stems[stem] = stems.get(stem, 0) + 1

    log: list[str] = []
    items = sorted(sets.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    total = len(items)
    for i, ((sub, stem), by_pos) in enumerate(items, start=1):
        where = os.path.relpath(sub, folder)
        label = stem if where == "." else f"{where}/{stem}"
        found = set(by_pos)
        if stems[stem] > 1:
            log.append(f"✘ {label}: another set in the folder has the same output name; skipped")
        elif any(isinstance(v, list) for v in by_pos.values()):
            dup = sorted(p for p, v in by_pos.items() if isinstance(v, list))
            log.append(f"✘ {label}: more than one file for pos{', pos'.join(map(str, dup))}; skipped")
        elif found != expected:
            parts = []
            if expected - found:
                parts.append("missing pos" + ", pos".join(map(str, sorted(expected - found))))
            if found - expected:
                parts.append("unexpected pos" + ", pos".join(map(str, sorted(found - expected))))
            log.append(f"✘ {label}: {'; '.join(parts)}; skipped")
        else:
            try:
                images = [load_image(by_pos[p]) for p in range(n)]
                stitched, coverage = stitch_canvas(images, masks, offsets, canvas_shape)
                base = os.path.join(output_folder, f"{stem}{suffix}")
                write_float32_tiff(base + ".tiff", stitched)
                np.save(base + "_coverage.npy", coverage)
                np.save(base + "_uncovered.npy", coverage == 0)
                log.append(f"✔ {label} → {stem}{suffix}.tiff")
            except Exception as exc:
                log.append(f"✘ {label}: {exc}")
        if progress_cb is not None:
            progress_cb(i, total, log)
    return log
