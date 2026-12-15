
"""
Utility functions for 2D → 1D azimuthal integration using pyFAI.
All geometry is handled here; the callback layer stays thin.
"""

from __future__ import annotations
import io
import base64
import numpy as np

_SUPERSCRIPT_MAP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def power_of_ten_ticks(display: np.ndarray, vmin: float | None = None, vmax: float | None = None):
    """
    Build (tickvals, ticktext) for a colorbar whose underlying data has
    already been log10-transformed, so it reads as "10ⁿ" (matching the
    1-D plot's power-of-10 axis notation) instead of the raw exponent.

    vmin/vmax (already in log10 space) override the data-derived range,
    so the ticks follow a user-set Cbar min/max instead of the array's
    own extent.
    """
    if vmin is not None and vmax is not None:
        lo = int(np.floor(vmin))
        hi = int(np.ceil(vmax))
    else:
        finite = display[np.isfinite(display)]
        if finite.size == 0:
            return None, None
        lo = int(np.floor(finite.min()))
        hi = int(np.ceil(finite.max()))
    if hi <= lo:
        hi = lo + 1
    exps = list(range(lo, hi + 1))
    ticktext = [f"10{str(e).translate(_SUPERSCRIPT_MAP)}" for e in exps]
    return exps, ticktext


def cbar_zrange(cbar_min, cbar_max, is_log: bool):
    """
    Convert user-facing Cbar min/max (always entered in raw intensity
    units, like matplotlib's imshow vmin/vmax) into the zmin/zmax a
    heatmap trace needs. When the log toggle is on, the displayed array
    is already log10-transformed, so the bounds must be too.
    """
    def _conv(v):
        if v is None:
            return None
        v = float(v)
        if is_log:
            return np.log10(v) if v > 0 else None
        return v
    return _conv(cbar_min), _conv(cbar_max)


def side_ranges(side: str, pos_label: str, neg_label: str, lo_full: float, hi_full: float):
    """
    Split a sweep range [lo_full, hi_full] into a positive-side (0, hi_full)
    and/or negative-side (lo_full, 0) sub-range depending on *side*, so a
    feature straddling zero (direct-beam streak, specular horizon, …)
    doesn't get averaged across it by default.

    A candidate side is dropped if it's degenerate for this geometry (e.g.
    lo_full >= 0 means there's no negative side at all) — callers should
    treat an empty return as "nothing to integrate on that side", not an
    error, and report it rather than silently plotting nothing.

    Returns a list of (label_suffix, (lo, hi), mirror) tuples. mirror=True
    for the negative-side entry — its x-values need negating before
    plotting, since they're otherwise invisible whenever a log-scaled
    x-axis is used (log of a negative number is undefined, so
    Plotly/matplotlib just drop those points silently).
    """
    both = side == "both"
    candidates = []
    if side in ("right", "upper", "both"):
        candidates.append((f" ({pos_label})" if both else "", (0.0, hi_full), False))
    if side in ("left", "lower", "both"):
        candidates.append((f" ({neg_label})" if both else "", (lo_full, 0.0), True))
    return [(label, r, mirror) for label, r, mirror in candidates if r[0] < r[1]]


def horiz_side_ranges(side: str, qxy_min_full: float, qxy_max_full: float):
    """qxy sweep range for a horizontal region's I(qxy) profile."""
    return side_ranges(side, "right", "left", qxy_min_full, qxy_max_full)


def vert_side_ranges(side: str, qz_min_full: float, qz_max_full: float):
    """qz sweep range for a vertical region's I(qz) profile."""
    return side_ranges(side, "upper", "lower", qz_min_full, qz_max_full)

# ── Optional heavy imports ────────────────────────────────────────────────────
try:
    import fabio
    HAS_FABIO = True
except ImportError:
    HAS_FABIO = False

try:
    import pyFAI
    try:
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    except ImportError:
        from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
    HAS_PYFAI = True
except ImportError:
    HAS_PYFAI = False

# ── Image loading ─────────────────────────────────────────────────────────────

def decode_upload(contents: str, filename: str) -> np.ndarray:
    """
    Decode a Dash upload component's base64 string into a 2-D numpy array.
    Supports: .npy, .npz, and any format fabio can read (edf, cbf, tif, …).
    """
    content_type, content_string = contents.split(",", 1)
    raw = base64.b64decode(content_string)

    fname_lower = filename.lower()

    if fname_lower.endswith(".npy"):
        return np.load(io.BytesIO(raw))

    if fname_lower.endswith(".npz"):
        npz = np.load(io.BytesIO(raw))
        key = list(npz.files)[0]
        return npz[key]

    if HAS_FABIO:
        # fabio's _open() passes any read/write-capable stream straight
        # through unmodified — it never adds the .lock (threading.Semaphore)
        # some formats' lazy pixel-read path assumes exists. Plain
        # io.BytesIO doesn't have one; fabio's own BytesIO wrapper does.
        buf = fabio.fabioutils.BytesIO(raw, fname=filename)
        img = fabio.open(buf)
        return img.data.astype(float)

    raise RuntimeError(
        f"Cannot read '{filename}': fabio is not installed and the file is "
        "not .npy / .npz."
    )


# ── Mask helpers ──────────────────────────────────────────────────────────────

def apply_threshold_mask(
    data: np.ndarray,
    low: float | None = None,
    high: float | None = None,
) -> np.ndarray:
    """
    Return a boolean mask (True = pixel is INVALID / masked).
    Pixels below *low* or above *high* are masked.
    """
    mask = np.zeros(data.shape, dtype=bool)
    if low is not None:
        mask |= data < low
    if high is not None:
        mask |= data > high
    return mask


def build_pixel_mask(
    shape: tuple[int, int],
    regions: list[dict] | None,
) -> np.ndarray:
    """
    Build a boolean mask (True = pixel is INVALID / masked) from a list of
    user-defined hot-pixel regions, e.g. for masking known hot/dead pixels
    that aren't caught by a simple intensity threshold.

    Each region dict has keys:
        shape : "square" or "circle"
        row   : centre row (pixel)
        col   : centre column (pixel)
        size  : half-width in pixels for "square", radius in pixels for "circle"
    """
    mask = np.zeros(shape, dtype=bool)
    if not regions:
        return mask

    ny, nx = shape
    Y, X = np.ogrid[:ny, :nx]

    for region in regions:
        row, col, size = region.get("row"), region.get("col"), region.get("size")
        if row is None or col is None or not size:
            continue

        if region.get("shape") == "circle":
            mask |= (X - col) ** 2 + (Y - row) ** 2 <= size ** 2
        else:
            r0 = max(int(round(row - size)), 0)
            r1 = min(int(round(row + size)) + 1, ny)
            c0 = max(int(round(col - size)), 0)
            c1 = min(int(round(col + size)) + 1, nx)
            mask[r0:r1, c0:c1] = True

    return mask


class MaskShapeError(ValueError):
    """
    The uploaded mask file's shape doesn't match the image. A distinct
    type so loops that skip unreadable files with a broad `except
    Exception` (NEXAFS, energy series) can let it through instead of
    silently producing empty results for every file.
    """


def decode_mask_upload(contents: str, filename: str) -> dict:
    """
    Decode an uploaded mask file (.npy, or .msk/.edf/any fabio format) into
    a JSON-friendly store dict. Non-zero pixels are taken as True, exactly
    as stored in the file; inversion is applied later (file_mask_from_store)
    so toggling "Invert" never needs a re-upload.

    The mask is bit-packed + base64 encoded (~1/8 byte per pixel) rather
    than stored as a nested list, so a full Pilatus-sized mask stays small
    in the browser store.
    """
    arr = decode_upload(contents, filename)
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {arr.shape}")
    m = arr != 0
    return {
        "filename": filename,
        "shape": list(m.shape),
        "bits": base64.b64encode(np.packbits(m, axis=None)).decode("ascii"),
    }


def file_mask_from_store(
    store: dict | None,
    invert,
    shape: tuple[int, int],
) -> np.ndarray:
    """
    Return the uploaded file mask as a boolean array (True = pixel is
    INVALID / masked), ready to OR with the threshold / hot-pixel masks.

    invert truthy -> the file uses True = good pixel, so flip it.
    An empty/None store returns an all-False mask (no-op). Raises
    ValueError if the mask shape doesn't match *shape*.
    """
    shape = tuple(shape)
    if not store or "bits" not in store:
        return np.zeros(shape, dtype=bool)
    mshape = tuple(store["shape"])
    if mshape != shape:
        raise MaskShapeError(
            f"Mask file '{store.get('filename', '?')}' has shape "
            f"{mshape[0]} × {mshape[1]}, but the image is {shape[0]} × {shape[1]}."
        )
    bits = np.frombuffer(base64.b64decode(store["bits"]), dtype=np.uint8)
    m = np.unpackbits(bits, count=mshape[0] * mshape[1]).astype(bool).reshape(mshape)
    return ~m if invert else m


# ── Azimuthal integration ─────────────────────────────────────────────────────

def fit2d_beam_center_to_poni_pixels(
    beam_center_x: float,
    beam_center_y: float,
    pixel_size_x: float,
    pixel_size_y: float,
    detector_distance_m: float,
    rot1: float,
    rot2: float,
) -> tuple[float, float]:
    """
    Convert a Fit2D-style beam centre (the pixel where the direct,
    undeviated beam actually hits the detector -- what looks like "the
    beam centre" when you inspect an image) into the PONI point expressed
    in the same pixel units, given the detector's current tilt (rot1, rot2).

    This exists because pyFAI's native geometry is defined by the PONI
    point (poni1, poni2), not by the physical beam-spot location -- the two
    only coincide when rot1 == rot2 == 0. Once the detector is tilted,
    naively treating a Fit2D-style beam centre as the PONI point silently
    builds the wrong geometry. Formula matches pyFAI's own
    convert_to_Fit2d/convert_from_Fit2d (pyFAI/geometry/fit2d.py): PONI =
    beam centre (in metres) minus a tilt-dependent offset of size
    directDist * sin(tilt), split between axes by the tilt-plane-rotation
    direction.

    detector_distance_m is pyFAI's native `dist` (distance to the PONI
    plane) -- Fit2D's `directDist` (distance to the actual beam spot) is
    derived internally as dist / cos(tilt).

    Returns (poni_x_px, poni_y_px), a drop-in replacement for
    beam_center_x/y in build_integrator().
    """
    cos_tilt = np.cos(rot1) * np.cos(rot2)
    sin_tilt = np.sqrt(max(0.0, 1.0 - cos_tilt ** 2))

    if sin_tilt < 1e-12:
        # No tilt: the PONI point and the Fit2D beam centre are identical.
        return beam_center_x, beam_center_y

    cos_tpr = np.clip(-np.cos(rot2) * np.sin(rot1) / sin_tilt, -1.0, 1.0)
    sin_tpr = np.sin(rot2) / sin_tilt
    direct_dist_m = detector_distance_m / cos_tilt

    poni1_m = beam_center_y * pixel_size_y - direct_dist_m * sin_tilt * sin_tpr
    poni2_m = beam_center_x * pixel_size_x - direct_dist_m * sin_tilt * cos_tpr

    return poni2_m / pixel_size_x, poni1_m / pixel_size_y


def build_integrator(
    *,
    detector_distance_m: float,
    wavelength_m: float,
    beam_center_x: float,
    beam_center_y: float,
    pixel_size_x: float,
    pixel_size_y: float,
    rot1: float = 0.0,
    rot2: float = 0.0,
    rot3: float = 0.0,
) -> "AzimuthalIntegrator":
    """
    Instantiate and return a pyFAI AzimuthalIntegrator from physical parameters.

    Parameters
    ----------
    detector_distance_m  : sample-to-detector distance in **metres**
    wavelength_m         : X-ray wavelength in **metres**
    beam_center_x/y      : the PONI point, in **pixels** (x = col, y = row)
                            -- NOT the Fit2D beam-spot pixel unless rot1 ==
                            rot2 == 0. Run fit2d_beam_center_to_poni_pixels()
                            first if you have a Fit2D-style beam centre.
    pixel_size_x/y       : pixel pitch in **metres**
    rot1/rot2/rot3        : detector rotations in **radians** (pyFAI/poni convention)
    """
    if not HAS_PYFAI:
        raise RuntimeError("pyFAI is not installed.")

    ai = AzimuthalIntegrator(
        dist=detector_distance_m,
        poni1=beam_center_y * pixel_size_y,   # metres from top edge
        poni2=beam_center_x * pixel_size_x,   # metres from left edge
        rot1=rot1,
        rot2=rot2,
        rot3=rot3,
        wavelength=wavelength_m,
    )
    ai.detector.pixel1 = pixel_size_y
    ai.detector.pixel2 = pixel_size_x
    return ai


def integrate_1d(
    data: np.ndarray,
    ai: "AzimuthalIntegrator",
    *,
    n_points: int = 1000,
    unit: str = "q_A^-1",
    mask: np.ndarray | None = None,
    azimuth_range: tuple[float, float] | None = None,
    error_model: str | None = None,
    polarization_factor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Perform 1-D azimuthal integration.

    polarization_factor : pyFAI polarization factor (-1..1; ~0.99 for a
        horizontally polarized synchrotron beam). None = no correction.

    Returns
    -------
    q       : scattering vector array (in chosen *unit*)
    I       : integrated intensity
    sigma   : uncertainty array or None
    """
    kwargs: dict = dict(
        npt=n_points,
        unit=unit,
        correctSolidAngle=True,
        # safe=True (pyFAI's default): callers reuse the same `ai` across
        # multiple regions with different azimuth_range in a loop, and
        # safe=False would skip revalidating the cached LUT/CSR engine,
        # silently reusing the *first* region's engine (and its azimuth
        # range) for every later call on the same integrator.
        safe=True,
    )
    if mask is not None:
        kwargs["mask"] = mask.astype(np.int8)
    if azimuth_range is not None:
        kwargs["azimuth_range"] = azimuth_range
    if error_model:
        kwargs["error_model"] = error_model
    if polarization_factor is not None:
        kwargs["polarization_factor"] = polarization_factor

    result = ai.integrate1d(data, **kwargs)
    q = result.radial
    I = result.intensity
    sigma = getattr(result, "sigma", None)
    return q, I, sigma


def integrate_2d(
    data: np.ndarray,
    ai: "AzimuthalIntegrator",
    *,
    n_radial: int = 500,
    n_azimuth: int = 360,
    unit: str = "q_A^-1",
    mask: np.ndarray | None = None,
    polarization_factor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform 2-D (q, chi) integration (cake plot).

    Returns
    -------
    I2d   : 2-D intensity array  shape (n_azimuth, n_radial)
    q     : radial axis
    chi   : azimuthal axis in degrees
    """
    kwargs: dict = dict(
        npt_rad=n_radial,
        npt_azim=n_azimuth,
        unit=unit,
        correctSolidAngle=True,
        safe=False,
    )
    if mask is not None:
        kwargs["mask"] = mask.astype(np.int8)
    if polarization_factor is not None:
        kwargs["polarization_factor"] = polarization_factor

    result = ai.integrate2d(data, **kwargs)
    return result.intensity, result.radial, result.azimuthal


def integrate_2d_qxy(
    data: np.ndarray,
    ai: "AzimuthalIntegrator",
    *,
    n_points: int = 500,
    mask: np.ndarray | None = None,
    polarization_factor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Remap detector image onto a regular qx/qy grid using pyFAI.

    PyFAI handles all the geometry internally when given the
    unit=("qx_nm^-1", "qy_nm^-1") argument.

    Returns
    -------
    I2d   : 2-D intensity array  shape (n_points, n_points)
    qx    : qx axis in Å⁻¹
    qy    : qy axis in Å⁻¹
    """
    kwargs: dict = dict(
        npt_rad=n_points,
        npt_azim=n_points,
        unit=("qx_nm^-1", "qy_nm^-1"),
        method="bbox",
        correctSolidAngle=True,
        safe=False,
    )
    if mask is not None:
        kwargs["mask"] = mask.astype(np.int8)
    if polarization_factor is not None:
        kwargs["polarization_factor"] = polarization_factor

    result = ai.integrate2d(data, **kwargs)

    # Convert axes from nm⁻¹ to Å⁻¹ (divide by 10)
    qx = result.radial / 10.0
    qy = -result.azimuthal / 10.0   # sign flip matches your original code

    return result.intensity, qx, qy


# ── Grazing-incidence (fiber) integration ─────────────────────────────────────

def build_fiber_integrator(ai: "AzimuthalIntegrator"):
    """
    Promote a standard AzimuthalIntegrator to a pyFAI FiberIntegrator, which
    adds the grazing-incidence geometry (incident/tilt angle, sample
    orientation) needed for GI-SWAXS integration.
    """
    if not HAS_PYFAI:
        raise RuntimeError("pyFAI is not installed.")
    return ai.promote(type_="pyFAI.integrator.fiber.FiberIntegrator")


def integrate_2d_grazing_incidence(
    data: np.ndarray,
    fi,
    *,
    sample_orientation: int,
    incident_angle_rad: float,
    tilt_angle_rad: float = 0.0,
    n_ip: int = 500,
    n_oop: int = 500,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Remap a grazing-incidence detector image onto a regular qxy (in-plane) /
    qz (out-of-plane) grid using pyFAI's FiberIntegrator.

    Returns
    -------
    I2d  : 2-D intensity array, shape (n_oop, n_ip)
    qxy  : in-plane axis in Å⁻¹
    qz   : out-of-plane axis in Å⁻¹
    """
    kwargs: dict = dict(
        npt_ip=n_ip,
        npt_oop=n_oop,
        unit_ip="qip_A^-1",
        unit_oop="qoop_A^-1",
        sample_orientation=sample_orientation,
        incident_angle=incident_angle_rad,
        tilt_angle=tilt_angle_rad,
        correctSolidAngle=True,
        method="splitpix",
    )
    if mask is not None:
        kwargs["mask"] = mask.astype(np.int8)

    intensity, qxy, qz = fi.integrate2d_grazing_incidence(data, **kwargs)
    return intensity, qxy, qz


def integrate_1d_grazing_incidence(
    data: np.ndarray,
    fi,
    *,
    sample_orientation: int,
    incident_angle_rad: float,
    tilt_angle_rad: float = 0.0,
    ip_range: tuple[float, float],
    oop_range: tuple[float, float],
    vertical_integration: bool,
    n_points: int = 1000,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    1-D grazing-incidence line-cut integration, restricted to an in-plane
    (qxy) window and an out-of-plane (qz) window.

    vertical_integration=True  -> integrated over the ip_range window, x = qz
    vertical_integration=False -> integrated over the oop_range window, x = qxy

    A "vertical region" (a user-picked qxy band) should be passed as
    ip_range with vertical_integration=True; a "horizontal region" (a
    user-picked qz band) should be passed as oop_range with
    vertical_integration=False. The other range should span the full
    detector extent so it doesn't additionally clip the profile.

    Returns
    -------
    x : qz (vertical_integration=True) or qxy (False) axis, Å⁻¹
    I : integrated intensity
    """
    kwargs: dict = dict(
        npt_ip=n_points,
        npt_oop=n_points,
        unit_ip="qip_A^-1",
        unit_oop="qoop_A^-1",
        sample_orientation=sample_orientation,
        incident_angle=incident_angle_rad,
        tilt_angle=tilt_angle_rad,
        ip_range=ip_range,
        oop_range=oop_range,
        vertical_integration=vertical_integration,
        correctSolidAngle=True,
    )
    if mask is not None:
        kwargs["mask"] = mask.astype(np.int8)

    x, I = fi.integrate1d_grazing_incidence(data, **kwargs)
    return x, I


# ── PDFgetX3-friendly export ──────────────────────────────────────────────────

# pdfgetx3 --format value matching each integration unit
CHI_DATAFORMAT = {"q_A^-1": "QA", "q_nm^-1": "Qnm", "2th_deg": "twotheta"}


def format_chi(
    x,
    I,
    sigma=None,
    *,
    unit: str,
    npt: int | None = None,
    poni_file: str | None = None,
    polarization_factor: float | None = None,
    mask_file: str | None = None,
    mask_inverted: bool = False,
    source_image: str | None = None,
    region: str | None = None,
    wavelength_A: float | None = None,
) -> str:
    """
    Format one 1-D pattern as a PDFgetX3 / diffpy-readable .chi text:
    '#'-commented 'key = value' header lines (diffpy
    loadData(..., headers=True) returns them as a dict), then whitespace-separated columns
    x  I  [sigma]. Rows with non-finite x or I are dropped (pyFAI can
    return NaN for empty bins), since PDFgetX3 can't use them.
    """
    x = np.asarray(x, dtype=float)
    I = np.asarray(I, dtype=float)
    sig = np.asarray(sigma, dtype=float) if sigma is not None else None
    keep = np.isfinite(x) & np.isfinite(I)
    if sig is not None:
        keep &= np.isfinite(sig)
    x, I = x[keep], I[keep]
    if sig is not None:
        sig = sig[keep]

    def _or_none(v):
        return "none" if v in (None, "") else v

    columns = "x I sigma" if sig is not None else "x I"
    lines = [
        "# 1-D azimuthal integration exported by XraySA (pyFAI)",
        f"# source_image = {_or_none(source_image)}",
        f"# poni_file = {_or_none(poni_file)}",
        f"# polarization_factor = {_or_none(polarization_factor)}",
        f"# mask_file = {_or_none(mask_file)}",
        f"# mask_inverted = {bool(mask_file) and bool(mask_inverted)}",
        f"# npt = {_or_none(npt)}",
        f"# unit = {unit}",
        f"# pdfgetx3_dataformat = {CHI_DATAFORMAT.get(unit, 'unknown')}",
    ]
    if wavelength_A is not None:
        lines.append(f"# wavelength_A = {wavelength_A:.8g}")
    if region:
        lines.append(f"# region = {region}")
    lines.append(f"# columns = {columns}")

    if sig is not None:
        body = [f"{a:.8e} {b:.8e} {c:.8e}" for a, b, c in zip(x, I, sig)]
    else:
        body = [f"{a:.8e} {b:.8e}" for a, b in zip(x, I)]
    return "\n".join(lines + body) + "\n"


# ── Unit conversion helpers ───────────────────────────────────────────────────

def q_to_twotheta(q: np.ndarray, wavelength_A: float) -> np.ndarray:
    """Convert q [Å⁻¹] → 2θ [degrees]."""
    sin_theta = q * wavelength_A / (4 * np.pi)
    sin_theta = np.clip(sin_theta, -1, 1)
    return 2 * np.degrees(np.arcsin(sin_theta))


def twotheta_to_q(twotheta_deg: np.ndarray, wavelength_A: float) -> np.ndarray:
    """Convert 2θ [degrees] → q [Å⁻¹]."""
    return (4 * np.pi / wavelength_A) * np.sin(np.deg2rad(twotheta_deg / 2))


# h*c in keV*Å (CODATA exact). Every energy <-> wavelength conversion in the
# app goes through the two functions below, so the .poni energy -> wavelength
# round trip is exact (12.398 gave 0.16649433 Å for a 0.1665 Å poni).
HC_KEV_A = 12.398419843320026


def energy_to_wavelength(energy_keV: float) -> float:
    """Return wavelength in Å given photon energy in keV."""
    return HC_KEV_A / energy_keV


def wavelength_to_energy(wavelength_A: float) -> float:
    """Return photon energy in keV given wavelength in Å."""
    return HC_KEV_A / wavelength_A