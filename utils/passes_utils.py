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
RMS_LIMIT = 0.003                # highlight shape RMS above 0.3 %
SCALE_LIMIT = 0.05               # highlight |scale - 1| above 5 %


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

    return {"scale": scale, "shape_rms": rms(*SHAPE_RANGE), "lowq_rms": rms(*LOWQ_RANGE)}


def is_flagged(m: dict) -> bool:
    return m["shape_rms"] > RMS_LIMIT or abs(m["scale"] - 1.0) > SCALE_LIMIT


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
                  "gaps", "scale", "shape_rms_pct", "lowq_shape_rms_pct", "flags", "check"]


def metrics_csv(rows: list[dict]) -> str:
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=METRIC_COLUMNS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()
