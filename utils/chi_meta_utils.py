"""
What the .chi headers (and, optionally, the beamline metadata) say about a
pattern, for the Corrections section of the PDF Reduction tab.

- energy from `wavelength_A` (via HC_KEV_A, the app's single constant)
- whether integration already applied a polarization correction
- the averaged file's passes: header scale (median pass_n/pass_1 over
  Q 15–25 Å⁻¹) and, if the pass .chi files can be found, whether that ratio
  is flat in Q or Q-dependent (low-Q and the ~2 Å⁻¹ water peak)
- exposure × frames per pass from the 28-ID beamline .yaml files, matched by
  the 6-character run uid in the file names

Plain text parsing only; works without xraylib or pdfgetx.
"""

from __future__ import annotations

import os
import re
import numpy as np

from utils.compton_utils import HC_KEV_A
from utils.passes_utils import SCALE_RANGE, SHAPE_RED, read_chi

POLARIZATION_DEFAULT = 0.99     # offered (opt-in) only when the header says none
PASS_SCALE_WARN = 0.02          # |pass_n/pass_1 − 1| above this is flagged
# Q windows for the flatness check of pass_n/pass_1, each compared with the
# scale window (Q 15–25 Å⁻¹). A window deviating by more than SHAPE_RED
# (0.3 %, the passes tool's red shape level) makes the ratio "Q-dependent".
RATIO_WINDOWS = {"low-Q": (0.5, 1.2), "water peak": (1.8, 2.2), "mid-Q": (3.0, 6.0)}
RATIO_FLAT_TOL = SHAPE_RED

# 28-ID names: <sample>_<YYYYMMDD-HHMMSS>_<uid6>[_...]; the uid follows the timestamp.
_UID = re.compile(r"_\d{8}-\d{6}_([0-9a-f]{6})(?![0-9a-f])", re.IGNORECASE)


# ── Header ──────────────────────────────────────────────────────────────────
def parse_header(text: str) -> dict:
    """'# key = value' lines of a .chi text -> {key: value} (strings)."""
    header = {}
    for line in text.splitlines():
        if not line.startswith("#"):
            if line.strip():
                break                       # data starts; headers come first
            continue
        body = line[1:].strip()
        if "=" in body:
            key, value = body.split("=", 1)
            header[key.strip()] = value.strip()
    return header


def _float(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def energy_keV(header: dict) -> float | None:
    """Photon energy from the header's wavelength_A, or None."""
    lam = _float(header.get("wavelength_A"))
    return HC_KEV_A / lam if lam and lam > 0 else None


def polarization(header: dict) -> dict:
    """
    {"factor": float | None, "applied": bool, "message": str}.
    applied=True means integration already divided by the polarization
    factor: it must never be applied again. With applied=False the explicit
    mode may offer POLARIZATION_DEFAULT as an opt-in.
    """
    raw = header.get("polarization_factor")
    factor = _float(raw)
    if factor is not None:
        return {"factor": factor, "applied": True,
                "message": f"polarization {factor:g} already applied in integration"}
    if raw is None:
        msg = "header has no polarization_factor: unknown whether it was corrected"
    else:
        msg = "polarization_factor = none: no polarization correction in integration"
    return {"factor": None, "applied": False, "message": msg}


def pass_sources(header: dict) -> list[str]:
    """source_file_1, source_file_2, ... of an XraySA _avg.chi (empty if not averaged)."""
    items = []
    for key, value in header.items():
        m = re.fullmatch(r"source_file_(\d+)", key)
        if m:
            items.append((int(m.group(1)), value))
    return [v for _, v in sorted(items)]


def pass_scales(header: dict) -> list[dict]:
    """
    Header scales, one per pass after the first: [{"pass": 2, "scale": s,
    "warn": |s − 1| > PASS_SCALE_WARN}, ...]. Keys are 'scale' (two passes)
    or 'scale_pass2', 'scale_pass3', ... (more).
    """
    out = []
    for key, value in header.items():
        m = re.fullmatch(r"scale(?:_pass(\d+))?", key)
        s = _float(value)
        if m and s is not None:
            out.append({"pass": int(m.group(1) or 2), "scale": s,
                        "warn": abs(s - 1.0) > PASS_SCALE_WARN})
    return sorted(out, key=lambda d: d["pass"])


# ── Q dependence of pass_n / pass_1 ─────────────────────────────────────────
def _median_in(q, r, lo, hi):
    sel = (q >= lo) & (q <= hi) & np.isfinite(r)
    return float(np.median(r[sel])) if sel.any() else None


def ratio_profile(q, I1, In) -> dict:
    """
    pass_n / pass_1 summarized: the scale (median over SCALE_RANGE) and each
    RATIO_WINDOWS window's median relative to it. flat=True when every
    window is within RATIO_FLAT_TOL of the scale.
    """
    q = np.asarray(q, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.asarray(In, float) / np.asarray(I1, float)
    scale = _median_in(q, r, *SCALE_RANGE)
    if not scale:
        raise ValueError(f"no data in Q {SCALE_RANGE[0]:g}–{SCALE_RANGE[1]:g} Å⁻¹")
    dev = {}
    for name, (lo, hi) in RATIO_WINDOWS.items():
        m = _median_in(q, r, lo, hi)
        dev[name] = None if m is None else m / scale - 1.0
    worst = max((abs(v) for v in dev.values() if v is not None), default=0.0)
    return {"scale": scale, "deviation": dev, "flat": worst <= RATIO_FLAT_TOL,
            "worst": worst}


def describe_ratio(p: dict) -> str:
    parts = [f"{name} {v * 100:+.2f} %" for name, v in p["deviation"].items() if v is not None]
    kind = "flat in Q" if p["flat"] else "Q-dependent"
    return f"{kind} (vs Q {SCALE_RANGE[0]:g}–{SCALE_RANGE[1]:g}: {', '.join(parts)})"


_INDEX: dict = {}     # (kind, folder) -> {key: path}; rescanned once on a miss


def _scan(folder: str, kind: str) -> dict:
    index = {}
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if kind == "chi" and name.endswith(".chi"):
                index.setdefault(name, os.path.join(root, name))
            elif kind == "yaml" and name.endswith(".yaml"):
                uid = run_uid(name)
                if uid:
                    index.setdefault(uid, os.path.join(root, name))
    return index


def _lookup(folder: str | None, kind: str, keys: list) -> dict:
    """
    {key: path or None}, searching folder recursively. The scan is cached
    per folder and redone once whenever a key is missing, so files added
    later (in any subfolder) are found without restarting the app.
    """
    if not folder or not os.path.isdir(folder):
        return {k: None for k in keys}
    cache_key = (kind, os.path.abspath(folder))
    index = _INDEX.get(cache_key)
    if index is None or any(k not in index for k in keys if k):
        index = _INDEX[cache_key] = _scan(cache_key[1], kind)
    return {k: index.get(k) if k else None for k in keys}


def find_files(folder: str | None, names: list[str]) -> dict:
    """{name: path or None} for .chi files anywhere under folder."""
    return _lookup(folder, "chi", names)


def pass_ratios(header: dict, passes_folder: str | None) -> dict:
    """
    {"scales": pass_scales(header), "profiles": [{"pass": n, ...ratio_profile}],
     "missing": [names not found]}. profiles is empty without passes_folder.
    """
    sources = pass_sources(header)
    out = {"scales": pass_scales(header), "profiles": [], "missing": []}
    if len(sources) < 2 or not passes_folder:
        return out
    paths = find_files(passes_folder, sources)
    out["missing"] = [n for n, p in paths.items() if p is None]
    if paths[sources[0]] is None:
        return out
    first = read_chi(paths[sources[0]])
    for i, name in enumerate(sources[1:], start=2):
        if paths[name] is None:
            continue
        other = read_chi(paths[name])
        if len(other["q"]) != len(first["q"]) or not np.allclose(other["q"], first["q"]):
            out["missing"].append(f"{name} (different Q grid)")
            continue
        out["profiles"].append({"pass": i, **ratio_profile(first["q"], first["I"], other["I"])})
    return out


# ── Beamline metadata (exposure) ────────────────────────────────────────────
def run_uid(name: str) -> str | None:
    """6-character run uid in a 28-ID file name ('..._181158_a186e9_sum.chi')."""
    m = _UID.search(os.path.basename(name))
    return m.group(1).lower() if m else None


def parse_beamline_yaml(text: str) -> dict:
    """
    exposure (s), frames and ring current (mA) from a 28-ID metadata .yaml.
    Read with regular expressions: the files contain !!python/object tags
    that yaml.safe_load refuses.
    """
    def top(key):
        m = re.search(rf"^{key}:\s*(\S+)\s*$", text, re.MULTILINE)
        return _float(m.group(1)) if m else None

    ring = re.search(r"^ring_current:\s*\n\s+ring_current:\s*\n(?:\s+\w+:.*\n)*?\s+value:\s*(\S+)",
                     text, re.MULTILINE)
    return {"exposure": top("sp_computed_exposure"), "frames": top("sp_num_frames"),
            "ring_current": _float(ring.group(1)) if ring else None}


def exposures(sources: list[str], metadata_folder: str | None) -> dict:
    """
    Per pass: {"name", "uid", "exposure", "frames", "ring_current", "counts_time"}
    with counts_time = exposure × frames, or None when not found. "norm" is the
    mean counts_time over the passes (the _avg.chi is their plain mean), None
    unless every pass was found.
    """
    uids = [run_uid(name) for name in sources]
    paths = _lookup(metadata_folder, "yaml", uids)
    passes = []
    for name, uid in zip(sources, uids):
        path = paths.get(uid) if uid else None
        info = {"name": name, "uid": uid, "exposure": None, "frames": None,
                "ring_current": None, "counts_time": None}
        if path:
            with open(path, encoding="utf-8", errors="replace") as fh:
                info.update(parse_beamline_yaml(fh.read()))
            if info["exposure"] is not None:
                info["counts_time"] = info["exposure"] * (info["frames"] or 1.0)
        passes.append(info)
    ok = passes and all(p["counts_time"] for p in passes)
    return {"passes": passes,
            "norm": float(np.mean([p["counts_time"] for p in passes])) if ok else None}


def sources_or_self(header: dict, filename: str) -> list[str]:
    """The passes behind a file: its source_file_n entries, or the file itself."""
    return pass_sources(header) or [header.get("source_image") or filename]
