"""
PDF differences (PDF Reduction tab, "PDF Differences" panel).

    ΔG(r) = s·K_M·G_M − K_H·G_H − (λ_M − λ_H)·w·K_w·G_water

G_M, G_H, G_water are pdfgetx3 .gr files reduced with the same settings and
r grid. Each K converts a normalized G(r) back to an absolute weight per
formula unit (per sulfonate here):

    K = N·⟨f⟩² = (Σ nᵢ Zᵢ)² / Σ nᵢ        (N = Σ nᵢ, ⟨f⟩ = Σ nᵢ Zᵢ / N)

computed from each file's own reduction composition (Q = 0 electron counts).

PDFgetX3's normalization leaves each K·G scaled by roughly the coherent
fraction k = ⟨f²⟩/(⟨f²⟩ + C) of its composition (C = Compton intensity),
so light, Compton-heavy compositions come out damped. Two corrections:

  s  internal standard: least-squares factor so that s·K_M·G_M matches
     K_H·G_H over a window holding the polymer bond peak (default
     1.30–1.60 Å). Compared with the Compton prediction s_k = k_H/k_M.
  w  water factor k_H/k_w (from xraylib when installed; editable).

xraylib is optional (HAS_XRAYLIB); it is not in requirements.txt.
"""

from __future__ import annotations

import io
import os
import re

import numpy as np

try:
    import xraylib
    HAS_XRAYLIB = True
except Exception:          # not installed
    xraylib = None
    HAS_XRAYLIB = False

_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U"
).split()
ATOMIC_NUMBER = {s: i for i, s in enumerate(_SYMBOLS, start=1)}

# Reduction settings that must agree between the files (plus the r grid).
SETTING_KEYS = ("qmin", "qmax", "qmaxinst", "rpoly")

# Default ΔG(r) markers (Å).
MARKERS = (2.0, 2.5, 2.8, 3.1, 3.7, 3.85, 4.8)

S_WINDOW = (1.30, 1.60)          # default internal-standard window (Å)
K_Q_RANGE = (15.0, 20.0)         # Q range (Å⁻¹) for the Compton factor k
K_Q_POINTS = 51
S_RATIO_OK = (0.7, 1.3)          # s/s_k outside this is flagged

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


class PDFDiffError(ValueError):
    """Inputs that can't be combined, with a message fit for the UI."""


# ── Composition and K ───────────────────────────────────────────────────────

def parse_composition(text: str) -> list[tuple[str, float]]:
    """'C20.116F39.232O5S1Ba0.5' -> [('C', 20.116), ..., ('Ba', 0.5)]."""
    s = (text or "").replace(" ", "")
    if not s:
        raise PDFDiffError("composition is empty")
    out, pos = [], 0
    for m in _TOKEN.finditer(s):
        if m.start() != pos:
            break
        el, n = m.group(1), m.group(2)
        if el not in ATOMIC_NUMBER:
            raise PDFDiffError(f"unknown element '{el}' in {text!r}")
        out.append((el, float(n) if n else 1.0))
        pos = m.end()
    if pos != len(s) or not out:
        raise PDFDiffError(f"can't read composition {text!r}")
    return out


def k_factor(text: str) -> float:
    """K = (Σ nᵢ Zᵢ)² / Σ nᵢ for one formula unit."""
    comp = parse_composition(text)
    n_tot = sum(n for _e, n in comp)
    if n_tot <= 0:
        raise PDFDiffError(f"composition {text!r} has no atoms")
    z_tot = sum(n * ATOMIC_NUMBER[e] for e, n in comp)
    return z_tot * z_tot / n_tot


_K_CACHE: dict = {}


def compton_k(text: str):
    """
    (⟨f²⟩, C, k) per atom, each averaged over Q 15–20 Å⁻¹ (51 points),
    k = ⟨f²⟩/(⟨f²⟩ + C); f from xraylib FF_Rayl, C from SF_Compt at
    x = Q/4π. None when xraylib isn't installed.
    """
    if not HAS_XRAYLIB:
        return None
    key = (text or "").replace(" ", "")
    if key not in _K_CACHE:
        comp = parse_composition(key)
        n_tot = sum(n for _e, n in comp)
        xs = np.linspace(*K_Q_RANGE, K_Q_POINTS) / (4 * np.pi)
        f2 = np.mean([sum(n * xraylib.FF_Rayl(ATOMIC_NUMBER[e], x) ** 2 for e, n in comp) / n_tot
                      for x in xs])
        c = np.mean([sum(n * xraylib.SF_Compt(ATOMIC_NUMBER[e], x) for e, n in comp) / n_tot
                     for x in xs])
        _K_CACHE[key] = (float(f2), float(c), float(f2 / (f2 + c)))
    return _K_CACHE[key]


def fit_s(r, kg_m, kg_h, window):
    """Least-squares s with s·K_M·G_M ≈ K_H·G_H over the window; (s, rms)."""
    lo, hi = window
    if not lo < hi:
        raise PDFDiffError(f"internal-standard window needs lo < hi (got {lo}–{hi} Å)")
    sel = (r >= lo) & (r <= hi)
    if sel.sum() < 3:
        raise PDFDiffError(f"fewer than 3 points in the window {lo}–{hi} Å")
    a, b = kg_m[sel], kg_h[sel]
    denom = float(np.sum(a * a))
    if denom == 0:
        raise PDFDiffError("K_M·G_M is zero over the internal-standard window")
    s = float(np.sum(a * b) / denom)
    return s, float(np.sqrt(np.mean((s * a - b) ** 2)))


# ── Files ───────────────────────────────────────────────────────────────────

def _config_lines(lines) -> dict:
    cfg = {}
    for line in lines:
        s = line.strip()
        if s.startswith("#### start data"):
            break
        if "=" in s and not s.startswith("#") and not s.startswith("["):
            key, value = s.split("=", 1)
            cfg[key.strip()] = value.strip()
    return cfg


def read_gr(path: str) -> dict:
    """{"config": {...}, "r": array, "G": array} from a pdfgetx3 .gr file."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    lines = text.splitlines()
    cfg = _config_lines(lines)
    start = next((i for i, l in enumerate(lines) if l.startswith("#### start data")), -1)
    rows = []
    for line in lines[start + 1:]:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            raise PDFDiffError(f"{os.path.basename(path)}: can't read data line {s!r}")
    if not rows:
        raise PDFDiffError(f"{os.path.basename(path)}: no data")
    data = np.array(rows)
    return {"config": cfg, "r": data[:, 0], "G": data[:, 1]}


def file_composition(path: str) -> tuple[str | None, str]:
    """(composition, where it came from): the .gr header, else <stem>.cfg."""
    try:
        comp = read_gr(path)["config"].get("composition")
    except (OSError, PDFDiffError):
        comp = None
    if comp:
        return comp, "header"
    cfg_path = os.path.splitext(path)[0] + ".cfg"
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8", errors="replace") as fh:
            comp = _config_lines(fh.read().splitlines()).get("composition")
        if comp:
            return comp, os.path.basename(cfg_path)
    return None, "not found"


def list_gr_files(folder: str) -> list[str]:
    if not folder or not os.path.isdir(folder):
        raise PDFDiffError(f"folder not found: {folder}")
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith(".gr") and os.path.isfile(os.path.join(folder, f)))


# ── Checks and the difference ───────────────────────────────────────────────

def _same_setting(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def check_compatible(files: dict) -> None:
    """files: {role: (name, data)}. Same r grid and SETTING_KEYS, or raise."""
    (ref_role, (ref_name, ref)), *rest = files.items()
    for role, (name, d) in rest:
        if len(d["r"]) != len(ref["r"]) or not np.allclose(d["r"], ref["r"], rtol=0, atol=1e-9):
            raise PDFDiffError(
                f"r grids differ: {ref_name} has {len(ref['r'])} points "
                f"({ref['r'][0]:g}–{ref['r'][-1]:g} Å), {name} has {len(d['r'])} "
                f"({d['r'][0]:g}–{d['r'][-1]:g} Å)")
        for key in SETTING_KEYS:
            a, b = ref["config"].get(key), d["config"].get(key)
            if a is None or b is None:
                raise PDFDiffError(f"'{key}' missing from the header of "
                                   f"{ref_name if a is None else name}")
            if not _same_setting(a, b):
                raise PDFDiffError(f"'{key}' differs: {a} ({ref_name}) vs {b} ({name})")


def compute_difference(folder, sample, reference, water, comp_m, comp_h, comp_w,
                       lam_m, lam_h, *, use_s=True, window=S_WINDOW, w=None) -> dict:
    """
    All curves on the common r grid plus K, s, k and w. ΔG uses the fitted
    s when use_s (else s = 1) and w for the water term (None = k_H/k_w when
    xraylib is available, else 1). "dG_plain" is the uncorrected
    K_M·G_M − K_H·G_H − (λ_M − λ_H)·K_w·G_water. Raises PDFDiffError when
    the files disagree or a water term is needed but missing.
    """
    if not sample or not reference:
        raise PDFDiffError("choose a sample (M) and a reference (H) .gr")
    try:
        lam_m, lam_h = float(lam_m or 0), float(lam_h or 0)
    except (TypeError, ValueError):
        raise PDFDiffError("λ_M and λ_H must be numbers")
    dlam = lam_m - lam_h
    if dlam != 0 and not water:
        raise PDFDiffError(f"λ_M − λ_H = {dlam:g}: choose a water .gr, or set λ_M = λ_H")

    files = {"M": (sample, read_gr(os.path.join(folder, sample))),
             "H": (reference, read_gr(os.path.join(folder, reference)))}
    if water:
        files["water"] = (water, read_gr(os.path.join(folder, water)))
    check_compatible(files)

    k_m, k_h = k_factor(comp_m), k_factor(comp_h)
    r = files["M"][1]["r"]
    g_m, g_h = files["M"][1]["G"], files["H"][1]["G"]
    out = {"r": r, "G_M": g_m, "G_H": g_h, "K_M": k_m, "K_H": k_h,
           "KG_M": k_m * g_m, "KG_H": k_h * g_h, "lam_M": lam_m, "lam_H": lam_h,
           "settings": {k: files["M"][1]["config"].get(k) for k in SETTING_KEYS},
           "inputs": {role: name for role, (name, _d) in files.items()},
           "compositions": {"M": comp_m, "H": comp_h}}
    if water:
        k_w = k_factor(comp_w)
        g_w = files["water"][1]["G"]
        out.update(K_w=k_w, G_water=g_w, water_term=dlam * k_w * g_w)
        out["compositions"]["water"] = comp_w
    else:
        out.update(K_w=None, G_water=None, water_term=np.zeros_like(r))
    # Internal standard and Compton factors
    try:
        window = (float(window[0]), float(window[1]))
    except (TypeError, ValueError, IndexError):
        raise PDFDiffError("internal-standard window must be two numbers")
    s_fit, s_rms = fit_s(r, out["KG_M"], out["KG_H"], window)
    s = s_fit if use_s else 1.0
    kq = {role: compton_k(c) for role, c in out["compositions"].items()}
    k = {role: (v[2] if v else None) for role, v in kq.items()}
    s_k = k["H"] / k["M"] if k["M"] and k["H"] else None
    if w in (None, ""):
        if water and k.get("water") and k["H"]:
            w, w_source = k["H"] / k["water"], "k_H/k_w"
        else:
            w, w_source = 1.0, ("no water term" if not water else "xraylib not installed; default 1")
    else:
        try:
            w = float(w)
        except (TypeError, ValueError):
            raise PDFDiffError(f"w must be a number (got {w!r})")
        auto = k["H"] / k["water"] if water and k.get("water") and k["H"] else None
        # The panel shows k_H/k_w rounded to 4 decimals; that value still counts as automatic.
        if auto is not None and abs(w - auto) < 5e-5:
            w_source = "k_H/k_w (xraylib)"
        elif auto is None and w == 1.0:
            w_source = ("no water term" if not water else
                        "default 1 (xraylib not installed)" if not HAS_XRAYLIB else "default 1")
        else:
            w_source = "entered"
    sel = (r >= window[0]) & (r <= window[1])
    out.update(
        use_s=use_s, s_fit=s_fit, s=s, s_rms=s_rms, window=window,
        s_rms_plain=float(np.sqrt(np.mean((out["KG_M"][sel] - out["KG_H"][sel]) ** 2))),
        k=k, kq=kq, s_k=s_k, s_ratio=(s_fit / s_k if s_k else None), w=w, w_source=w_source,
        sKG_M=s * out["KG_M"], water_term_plain=out["water_term"].copy(),
    )
    out["water_term"] = w * out["water_term_plain"]
    out["dG_plain"] = out["KG_M"] - out["KG_H"] - out["water_term_plain"]
    out["dG"] = out["sKG_M"] - out["KG_H"] - out["water_term"]
    return out


def s_ratio_flag(res: dict) -> bool:
    """True when the fitted s is far from the Compton prediction."""
    return res["s_ratio"] is not None and not (S_RATIO_OK[0] <= res["s_ratio"] <= S_RATIO_OK[1])


# ── Output ──────────────────────────────────────────────────────────────────

def _stem(name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    return stem[:-4] if stem.endswith("_avg") else stem


def output_stem(res: dict) -> str:
    return f"{_stem(res['inputs']['M'])}_minus_{_stem(res['inputs']['H'])}_diff"


def _fmt(v, spec=".4f"):
    return "none" if v is None else format(v, spec)


def format_diff_gr(res: dict) -> str:
    k = res["k"]
    lines = [
        "# PDF difference computed by XraySA",
        "# formula = dG(r) = s*K_M*G_M - K_H*G_H - (lambda_M - lambda_H)*w*K_w*G_water",
        "# K_definition = (sum n_i*Z_i)^2 / sum n_i per formula unit (per sulfonate)",
        f"# internal_standard = {'on' if res['use_s'] else 'off (s = 1)'}",
        f"# s = {res['s']:.6f}",
        f"# s_fitted = {res['s_fit']:.6f}",
        f"# s_window_A = {res['window'][0]:g}-{res['window'][1]:g}",
        "# s_definition = least squares s*K_M*G_M = K_H*G_H over the window",
        f"# s_window_rms = {res['s_rms']:.4f}",
        f"# k_definition = <f^2>/(<f^2>+C) averaged over Q {K_Q_RANGE[0]:g}-{K_Q_RANGE[1]:g} "
        f"A^-1 (xraylib FF_Rayl, SF_Compt)",
        f"# k_M = {_fmt(k.get('M'))}",
        f"# k_H = {_fmt(k.get('H'))}",
        f"# k_w = {_fmt(k.get('water'))}",
        f"# s_k = {_fmt(res['s_k'])}",
        f"# w = {res['w']:.6f}",
        f"# w_source = {res['w_source']}",
        f"# sample_M = {res['inputs']['M']}",
        f"# reference_H = {res['inputs']['H']}",
        f"# water = {res['inputs'].get('water', 'none')}",
        f"# composition_M = {res['compositions']['M']}",
        f"# composition_H = {res['compositions']['H']}",
        f"# composition_water = {res['compositions'].get('water', 'none')}",
        f"# K_M = {res['K_M']:.4f}",
        f"# K_H = {res['K_H']:.4f}",
        f"# K_w = {'none' if res['K_w'] is None else format(res['K_w'], '.4f')}",
        f"# lambda_M = {res['lam_M']:g}",
        f"# lambda_H = {res['lam_H']:g}",
    ]
    lines += [f"# {k} = {v}" for k, v in res["settings"].items()]
    lines.append("#L r(A)  dG(A^-2, per formula unit; s and w applied as above)")
    body = "\n".join(f"{r:.6g} {g:.8g}" for r, g in zip(res["r"], res["dG"]))
    return "\n".join(lines) + "\n" + body + "\n"


def format_curves_csv(res: dict) -> str:
    cols = [("r_A", res["r"]), ("G_M", res["G_M"]), ("G_H", res["G_H"]),
            ("G_water", res["G_water"] if res["G_water"] is not None else None),
            ("K_M_G_M", res["KG_M"]), ("s_K_M_G_M", res["sKG_M"]), ("K_H_G_H", res["KG_H"]),
            ("water_term_unscaled", res["water_term_plain"]), ("w_water_term", res["water_term"]),
            ("dG_unscaled", res["dG_plain"]), ("dG", res["dG"])]
    cols = [(n, c) for n, c in cols if c is not None]
    buf = io.StringIO()
    buf.write(",".join(n for n, _c in cols) + "\n")
    for i in range(len(res["r"])):
        buf.write(",".join(f"{c[i]:.8g}" for _n, c in cols) + "\n")
    return buf.getvalue()


def write_outputs(res: dict, folder: str, overwrite: bool) -> tuple[list[str], list[str]]:
    """Write <stem>.gr and <stem>.csv. Returns (written, skipped-existing)."""
    if not folder or not os.path.isdir(folder):
        raise PDFDiffError(f"output folder not found: {folder}")
    stem = output_stem(res)
    written, skipped = [], []
    for ext, text in ((".gr", format_diff_gr(res)), (".csv", format_curves_csv(res))):
        path = os.path.join(folder, stem + ext)
        if os.path.exists(path) and not overwrite:
            skipped.append(os.path.basename(path))
            continue
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        written.append(os.path.basename(path))
    return written, skipped
