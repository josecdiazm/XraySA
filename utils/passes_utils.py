"""
Combine repeated passes of the same sample (SWAXS Merging tab, "Combine
passes" section).

A pass is one 1-D pattern (.chi, as exported by XraySA) whose filename
carries the scan timestamp, e.g.
    N117_H_hydrated_20261207-175632_d24142_sum.chi
The sample name is everything before "_YYYYMMDD-HHMMSS_". Passes of one
sample are checked for an identical Q grid and identical integration
settings, compared (scale and shape metrics), and averaged as a plain mean.
"""

from __future__ import annotations

import csv
import os
import re
from datetime import datetime
from functools import lru_cache

import numpy as np

_TIMESTAMP = re.compile(r"_(\d{8}-\d{6})_")

# Header keys that must agree between passes before they can be averaged.
CHECK_KEYS = ("poni_file", "mask_file", "polarization_factor", "npt", "wavelength_A")
# Header keys carried over from the sources into the averaged file.
CARRY_KEYS = ("poni_file", "polarization_factor", "mask_file", "mask_inverted", "npt",
              "unit", "pdfgetx3_dataformat", "wavelength_A")

SCALE_RANGE = (15.0, 25.0)       # Q window for scale = median(I2/I1)
SHAPE_RANGE = (0.5, 25.0)        # Q window for the shape RMS
LOWQ_RANGE = (0.5, 3.0)          # water / ionomer region, sensitive to drying
PEAK_WINDOW = (1.0, 1.3)         # backbone peak (~1.15 Å⁻¹; PTFE interchain in Nafion)
PEAK_HALF_WIDTH = 0.03           # quadratic fit over ±this around the maximum
# Cell highlighting (decision tree): amber = look at the plot, red = don't
# average. Values are fractions; a cell is amber above its amber limit and
# red above its red limit. Scale has no amber level (its normal range depends
# on the drift trend, checked on the time plot); ε has no red level.
SHAPE_AMBER, SHAPE_RED = 0.0015, 0.003     # shape RMS, Q 0.5–25
LOWQ_AMBER, LOWQ_RED = 0.0025, 0.006       # low-Q shape RMS, Q 0.5–3
EPS_AMBER = 0.001                          # |ε|
SCALE_RED = 0.05                           # |scale − 1|


class PassCheckError(ValueError):
    """Passes of a sample can't be combined (different grid or settings)."""


# ── Files and grouping ──────────────────────────────────────────────────────

def parse_name(filename: str):
    """(sample, datetime) from a pass filename, or None without a timestamp."""
    m = _TIMESTAMP.search(filename)
    if not m:
        return None
    try:
        when = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
    except ValueError:
        return None
    return filename[:m.start()], when


def group_passes(filenames):
    """
    ({sample: [{"name", "time"}...] sorted by time}, [ignored names]).
    "time" is an ISO string so the result can live in a dcc.Store.
    """
    groups, ignored = {}, []
    for name in sorted(filenames):
        parsed = parse_name(name)
        if parsed is None:
            ignored.append(name)
            continue
        sample, when = parsed
        groups.setdefault(sample, []).append({"name": name, "time": when.isoformat()})
    for files in groups.values():
        files.sort(key=lambda f: f["time"])
    return dict(sorted(groups.items())), ignored


def read_chi(path: str) -> dict:
    """{"header": {key: value}, "q": array, "I": array} from a .chi file."""
    stat = os.stat(path)
    return _read_chi_cached(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=512)
def _read_chi_cached(path, _mtime, _size):
    header = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("#"):
                continue
            body = line[1:].strip()
            if "=" in body:
                key, value = body.split("=", 1)
                header[key.strip()] = value.strip()
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[1] < 2:
        raise PassCheckError(f"{os.path.basename(path)}: needs at least 2 columns (Q, I)")
    q, I = data[:, 0].copy(), data[:, 1].copy()
    q.setflags(write=False)
    I.setflags(write=False)
    return {"header": header, "q": q, "I": I}


# ── Checks and metrics ──────────────────────────────────────────────────────

def check_passes(folder: str, names: list[str]) -> list[dict]:
    """Load the passes and require identical Q grids and settings headers."""
    passes = [read_chi(os.path.join(folder, n)) for n in names]
    ref, ref_name = passes[0], names[0]
    for p, name in zip(passes[1:], names[1:]):
        if len(p["q"]) != len(ref["q"]):
            raise PassCheckError(
                f"Q grids differ: {ref_name} has {len(ref['q'])} points, {name} has {len(p['q'])}")
        if not np.array_equal(p["q"], ref["q"]):
            i = int(np.argmax(p["q"] != ref["q"]))
            raise PassCheckError(
                f"Q grids differ at point {i}: {ref['q'][i]:.8g} ({ref_name}) vs "
                f"{p['q'][i]:.8g} ({name})")
        for key in CHECK_KEYS:
            a, b = ref["header"].get(key), p["header"].get(key)
            if a != b:
                raise PassCheckError(f"header '{key}' differs: {a!r} ({ref_name}) vs {b!r} ({name})")
    return passes


def _window(q, lo, hi):
    sel = (q >= lo) & (q <= hi)
    if not sel.any():
        raise PassCheckError(f"no points in Q {lo}–{hi}")
    return sel


def pass_metrics(q, I1, I2) -> dict:
    """
    scale     = median(I2/I1) over Q 15–25
    shape_rms = rms(I2/(scale·I1) − 1) over Q 0.5–25
    lowq_rms  = the same over Q 0.5–3
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = I2 / I1
    scale = float(np.nanmedian(ratio[_window(q, *SCALE_RANGE)]))
    dev = ratio / scale - 1.0

    def rms(lo, hi):
        d = dev[_window(q, lo, hi)]
        return float(np.sqrt(np.nanmean(d * d)))

    out = {"scale": scale, "shape_rms": rms(*SHAPE_RANGE), "lowq_rms": rms(*LOWQ_RANGE)}
    out.update(qshift_fit(q, I1, I2, scale))
    p1, p2 = backbone_peak(q, I1), backbone_peak(q, I2)
    out["peak_shift"] = None if p1 is None or p2 is None else p2 / p1 - 1.0
    return out


def qshift_fit(q, I1, I2, scale0=1.0) -> dict:
    """
    Q-shift test: fit I2(Q) ≈ s·I1(Q·(1+ε)) over Q 0.5–25 (I1 linearly
    interpolated), minimizing the relative residual. Returns the fitted s
    and ε and the shape RMS of I2/(s·I1(Q(1+ε))) − 1 overall and at low Q.
    """
    from scipy.optimize import least_squares

    sel = _window(q, *SHAPE_RANGE)

    def residual(p):
        return I2[sel] / (p[0] * np.interp(q[sel] * (1 + p[1]), q, I1)) - 1.0

    fit = least_squares(residual, [scale0, 0.0], x_scale=[abs(scale0) or 1.0, 1e-3])
    s, eps = (float(v) for v in fit.x)
    dev = qshift_residual(q, I1, I2, s, eps)

    def rms(lo, hi):
        d = dev[_window(q, lo, hi)]
        return float(np.sqrt(np.nanmean(d * d)))

    return {"s_fit": s, "eps": eps, "shape_rms_fit": rms(*SHAPE_RANGE),
            "lowq_rms_fit": rms(*LOWQ_RANGE)}


def qshift_residual(q, I1, I2, s, eps):
    """I2/(s·I1(Q(1+ε))) − 1 on the common grid."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return I2 / (s * np.interp(q * (1 + eps), q, I1)) - 1.0


def backbone_peak(q, I):
    """
    Position of the maximum in PEAK_WINDOW (quadratic fit over ±0.03 Å⁻¹ of
    the highest point), or None when that fit range doesn't fit inside the
    window (no peak there, e.g. blanks, or a maximum against the edge).
    The apex of this broad peak is reproducible to roughly ±0.05–0.1 %.
    """
    sel = _window(q, *PEAK_WINDOW)
    qs, Is = q[sel], I[sel]
    i = int(np.argmax(Is))
    if not (PEAK_WINDOW[0] + PEAK_HALF_WIDTH <= qs[i] <= PEAK_WINDOW[1] - PEAK_HALF_WIDTH):
        return None
    near = np.abs(q - qs[i]) <= PEAK_HALF_WIDTH
    a, b, _c = np.polyfit(q[near] - qs[i], I[near], 2)
    if a >= 0:
        return None
    return float(qs[i] - b / (2 * a))


def _level(value, amber=None, red=None) -> str:
    if red is not None and value > red:
        return "red"
    if amber is not None and value > amber:
        return "amber"
    return ""


def cell_levels(m: dict) -> dict:
    """Highlight level ("", "amber" or "red") of each metric cell for one pass."""
    return {
        "scale": _level(abs(m["scale"] - 1.0), red=SCALE_RED),
        "shape": _level(m["shape_rms"], SHAPE_AMBER, SHAPE_RED),
        "lowq": _level(m["lowq_rms"], LOWQ_AMBER, LOWQ_RED),
        "eps": _level(abs(m["eps"]), amber=EPS_AMBER),
    }


def worst_level(levels) -> str:
    """The worst of several levels (several passes in one cell)."""
    levels = set(levels)
    return "red" if "red" in levels else "amber" if "amber" in levels else ""


def analyze_group(folder: str, files: list[dict], selected: list[str]) -> dict:
    """
    Metrics of every selected pass against the first selected one.
    Returns {"pairs": [{"name", "time", **metrics}], "passes": [...]}; raises
    PassCheckError when the grids or headers disagree.
    """
    chosen = [f for f in files if f["name"] in selected]
    if not chosen:
        return {"pairs": [], "passes": []}
    passes = check_passes(folder, [f["name"] for f in chosen])
    q, I1 = passes[0]["q"], passes[0]["I"]
    pairs = []
    for f, p in zip(chosen[1:], passes[1:]):
        pairs.append({"name": f["name"], "time": f["time"], **pass_metrics(q, I1, p["I"])})
    return {"pairs": pairs, "passes": passes}


def format_gap(t0: str, t1: str) -> str:
    minutes = round((datetime.fromisoformat(t1) - datetime.fromisoformat(t0)).total_seconds() / 60)
    h, m = divmod(minutes, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


# ── Output ──────────────────────────────────────────────────────────────────

def format_average(sample: str, names: list[str], passes: list[dict], pairs: list[dict]) -> str:
    """<sample>_avg.chi text: plain mean of the passes, same Q grid."""
    q = passes[0]["q"]
    mean = np.mean([p["I"] for p in passes], axis=0)
    hdr = passes[0]["header"]
    lines = [
        "# Mean of repeated passes, combined by XraySA",
        f"# sample = {sample}",
        f"# method = mean of {len(passes)}",
    ]
    lines += [f"# source_file_{i} = {n}" for i, n in enumerate(names, start=1)]
    lines += [f"# {k} = {hdr[k]}" for k in CARRY_KEYS if k in hdr]
    for i, m in enumerate(pairs, start=2):
        tag = "" if len(pairs) == 1 else f"_pass{i}"
        lines += [
            f"# scale{tag} = {m['scale']:.6f}",
            f"# scale_definition = median(I_pass/I_pass1) over Q {SCALE_RANGE[0]:g}-{SCALE_RANGE[1]:g} A^-1",
            f"# shape_rms{tag} = {m['shape_rms'] * 100:.4f} %",
            f"# lowq_shape_rms{tag} = {m['lowq_rms'] * 100:.4f} %",
        ]
    if pairs:
        lines.append(f"# shape_rms_definition = rms(I_pass/(scale*I_pass1) - 1) over Q "
                     f"{SHAPE_RANGE[0]:g}-{SHAPE_RANGE[1]:g} (low-Q: {LOWQ_RANGE[0]:g}-{LOWQ_RANGE[1]:g}) A^-1")
    lines.append("# columns = x I")
    body = "\n".join(f"{x:.8e} {y:.8e}" for x, y in zip(q, mean))
    return "\n".join(lines) + "\n" + body + "\n"


def write_text(path: str, text: str, overwrite: bool) -> bool:
    """Write unless the file exists and overwrite is off. True if written."""
    if os.path.exists(path) and not overwrite:
        return False
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return True


METRIC_COLUMNS = ["sample", "n_files", "n_selected", "selected_files", "timestamps",
                  "gaps", "scale", "shape_rms_pct", "lowq_shape_rms_pct",
                  "eps_pct", "s_fit", "shape_rms_after_qshift_pct",
                  "lowq_shape_rms_after_qshift_pct", "backbone_peak_shift_pct",
                  "flags", "check"]


def metrics_csv(rows: list[dict]) -> str:
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=METRIC_COLUMNS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()
