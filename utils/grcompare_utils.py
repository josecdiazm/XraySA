"""
G(r) comparison (PDF Reduction tab, "G(r) comparison" panel).

Overlay several .gr files, optionally weighted per sulfonate and scaled by an
internal standard (bond-peak area), with a vertical offset between curves. Curves are solid lines coloured by the
order they were selected in (CURVE_COLORS), not by their file names.
"""

from __future__ import annotations

import ast
import io
import operator
import os
import re

import numpy as np
import plotly.graph_objects as go

BOND_WINDOW = (1.35, 1.60)   # bond-peak height = max G(r) here (validation readouts)
BOND_AREA_WINDOW = (1.30, 1.70)   # internal standard, raw metric: trapezoid area of the weighted G
BOND_FIT_WINDOW = (1.20, 1.80)    # internal standard, fitted metric: Gaussian + linear background
AREA_METRICS = ("fit", "raw")     # "fit" is the default
FIT_RESIDUAL_WARN = 0.10          # flag fits whose rms residual exceeds 10 % of the peak
R_RANGE = (0.0, 8.0)
MARKERS = (2.0, 2.5, 2.8, 3.1, 3.7, 3.85, 4.8)

# Ion symbols recognised in file names (classify()); not used for colour.
IONS = ("H", "Na", "K", "Cs", "Mg", "Ca", "Ba", "Al", "La")
# Curve colours in selection order: black, the seven Okabe–Ito colours
# (strongest first, yellow last, as it is faint on white), then grey and brown.
CURVE_COLORS = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00",
                "#CC79A7", "#7F7F7F", "#8C564B", "#F0E442"]


class GrCompareError(ValueError):
    """Message fit for the UI."""


# Per-curve settings (the Curves table): s_mode and factor.
S_MODES = ("standard", "one", "manual")   # internal standard / s = 1 / typed value
S_MODE_LABELS = {"standard": "internal std", "one": "1", "manual": "manual"}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv}


def parse_factor(text) -> float:
    """
    A curve's factor from the Curves table: a number or + − × ÷ arithmetic with
    parentheses, e.g. 9.32, 1/12.2, 12.2-10.9, (12.2-10.9)/2. Empty means 1.
    Anything else (names, powers, calls) is refused. Must be finite and non-zero.
    """
    t = "1" if text is None or str(text).strip() == "" else str(text).strip()
    t = t.replace("×", "*").replace("÷", "/").replace("−", "-").replace(",", ".")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) \
                and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        raise ValueError
    try:
        v = ev(ast.parse(t, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError, RecursionError):
        raise GrCompareError(f"factor {text!r} is not a number or + − × ÷ expression") from None
    if not np.isfinite(v) or v == 0:
        raise GrCompareError(f"factor {text!r} = {v:g}: must be finite and non-zero")
    return float(v)


# ── Files ───────────────────────────────────────────────────────────────────

def list_gr_files(folder: str) -> list[str]:
    if not folder or not os.path.isdir(folder):
        raise GrCompareError(f"folder not found: {folder}")
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith(".gr") and os.path.isfile(os.path.join(folder, f)))


def read_gr(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(r, G) from a pdfgetx3 .gr (data after '#### start data') or a plain 2-column file."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    start = next((i + 1 for i, l in enumerate(lines) if l.startswith("#### start data")), 0)
    rows = []
    for line in lines[start:]:
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("["):
            continue
        parts = s.split()
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            if start:          # inside the data block a bad line is an error
                raise GrCompareError(f"{os.path.basename(path)}: can't read line {s!r}")
            rows = []          # plain file: skip header-like lines before the data
    if len(rows) < 3:
        raise GrCompareError(f"{os.path.basename(path)}: no data")
    d = np.array(rows)
    return d[:, 0], d[:, 1]


# ── Per-sulfonate electron weighting (explicit-Compton _cx files) ────────────
CX_SUFFIX = "_cx"


def is_cx(name: str) -> bool:
    return os.path.splitext(os.path.basename(name))[0].endswith(CX_SUFFIX)


def read_cfg(path: str) -> dict:
    """'key = value' settings of a _cx .cfg (or the header block of a _cx output)."""
    out = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#### start data"):
                break
            s = line.strip()
            if s and not s.startswith(("#", "[")) and "=" in s:
                k, v = s.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def read_fq(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(Q, F) of a .fq, with Q snapped back onto its whole-step grid k·dq."""
    q, f = read_gr(path)                 # same file layout
    dq = (q[-1] - q[0]) / (len(q) - 1)
    k0 = int(round(q[0] / dq))
    return (k0 + np.arange(len(q))) * dq, f


def weighted_cx_gr(folder: str, name: str, ref_composition: str):
    """
    G(r) of a _cx file re-transformed from F(Q) * w(Q)/w_ref(Q), with
    w = N<f>^2(Q) of the file's own composition (from its _cx.cfg) and w_ref of
    the reference. Bond peaks of different ions then coincide if their
    reductions are right. Returns (r, G, composition).
    """
    from utils import compton_utils as cu
    from utils.explicit_pdf_utils import gr_from_fq
    stem = os.path.splitext(name)[0]
    cfg_path = os.path.join(folder, stem + ".cfg")
    fq_path = os.path.join(folder, stem + ".fq")
    for p in (cfg_path, fq_path):
        if not os.path.isfile(p):
            raise GrCompareError(f"weighting needs {os.path.basename(p)} next to the .gr")
    cfg = read_cfg(cfg_path)
    comp = cfg.get("composition")
    if not comp:
        raise GrCompareError(f"{os.path.basename(cfg_path)} has no composition")
    try:
        rmin, rmax, rstep = (float(cfg[k]) for k in ("rmin", "rmax", "rstep"))
    except (KeyError, ValueError):
        raise GrCompareError(f"{os.path.basename(cfg_path)} has no r grid") from None
    q, F = read_fq(fq_path)
    try:
        w = cu.formula_f_squared(q, comp) / cu.formula_f_squared(q, ref_composition)
        r, G = gr_from_fq(q, F * w, rmin, rmax, rstep)
    except cu.ComptonError as exc:
        raise GrCompareError(str(exc)) from None
    return r, G, comp


def cx_qmax(folder: str, name: str) -> float | None:
    path = os.path.join(folder, os.path.splitext(name)[0] + ".cfg")
    try:
        return float(read_cfg(path).get("qmax")) if os.path.isfile(path) else None
    except (TypeError, ValueError):
        return None


def reference_candidates(folder: str, names) -> list[str]:
    """Loaded files usable as the weighting reference: _cx files whose .cfg gives a composition."""
    return [n for n in (names or []) if is_cx(n) and cx_composition(folder, n)]


def qmax_mismatch(folder: str, names, ref=None) -> str | None:
    """
    None when every _cx file among names (and ref) has the same qmax in its .cfg;
    otherwise a one-line description listing each file's qmax (ref marked).
    """
    items = [n for n in (names or []) if is_cx(n)]
    if ref and ref not in items:
        items.append(ref)
    q = {n: cx_qmax(folder, n) for n in items}
    known = {v for v in q.values() if v is not None}
    if len(known) <= 1:
        return None
    return "qmax differs: " + "; ".join(
        f"{label(n)}{' [reference]' if n == ref else ''} "
        f"{'unknown' if q[n] is None else format(q[n], 'g')}" for n in items) + " Å⁻¹"


def bond_peak_height(folder: str, name: str, window=None) -> float:
    """Max of a _cx file's G(r), weighted to its own composition (s = 1), in the bond window."""
    lo, hi = window or BOND_WINDOW
    r, g, _c = weighted_cx_gr(folder, name, cx_composition(folder, name))
    sel = (r >= lo) & (r <= hi)
    return float(g[sel].max()) if sel.any() else float("nan")


def family(name: str) -> str:
    """Membrane family for the internal-standard check: 'N117', 'SPMA-GDMA' or the formulation."""
    form = classify(name)["formulation"] or ""
    if form == "N117":
        return "N117"
    if form.startswith("SPMA_GDMA"):
        return "SPMA-GDMA"
    return form or "unknown"


def cx_composition(folder: str, name: str) -> str | None:
    path = os.path.join(folder, os.path.splitext(name)[0] + ".cfg")
    return read_cfg(path).get("composition") if os.path.isfile(path) else None


# ── Names → ion, formulation, state ─────────────────────────────────────────

def label(name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    cx = stem.endswith(CX_SUFFIX)
    if cx:
        stem = stem[:-len(CX_SUFFIX)]
    stem = stem[:-4] if stem.endswith("_avg") else stem
    return stem + (" (cx)" if cx else "")


def classify(name: str) -> dict:
    """
    {"ion", "formulation", "state"} from tokens of the file name, e.g.
    SPMA_GDMA_5_Cs_dry_avg.gr → Cs, SPMA_GDMA_5, dry. The ion is the first
    underscore-separated token that is exactly an ion symbol (so 'H' isn't
    matched inside 'hydrated').
    """
    tokens = label(name).removesuffix(" (cx)").split("_")
    ion_i = next((i for i, t in enumerate(tokens) if t in IONS), None)
    ion = tokens[ion_i] if ion_i is not None else None
    low = [t.lower() for t in tokens]
    state = "hydrated" if "hydrated" in low else "dry" if "dry" in low else None
    formulation = "_".join(tokens[:ion_i]) if ion_i else None
    if formulation and re.fullmatch(r"N-?117", formulation):
        formulation = "N117"
    return {"ion": ion, "formulation": formulation, "state": state}


def styles(names: list[str]) -> dict:
    """
    name -> {"color", "dash"}: solid lines, coloured by position in the list
    (the selection order), so the first curve is always black. Deselecting a
    curve moves the later ones up a colour. Past 10 curves the colours repeat.
    """
    return {n: {"color": CURVE_COLORS[k % len(CURVE_COLORS)], "dash": "solid"}
            for k, n in enumerate(names)}


# ── Curves and figure ───────────────────────────────────────────────────────

def fit_gauss_linear(r, g, window=BOND_FIT_WINDOW) -> dict:
    """
    Least-squares G ≈ A/(σ√(2π))·exp(−(r−c)²/2σ²) + a + b·r over the window.
    Returns {"area": A, "centre": c, "fwhm": 2.3548σ, "slope": b, "intercept": a,
    "residual": rms(fit − G)/max(G)}. The linear term absorbs the local
    background under the bond peak (the −4πρ0 r line, tails of neighbouring
    peaks), which the raw window area includes.
    """
    from scipy.optimize import curve_fit
    lo, hi = float(window[0]), float(window[1])
    if not lo < hi:
        raise GrCompareError(f"fit window needs lo < hi (got {lo:g}–{hi:g} Å)")
    sel = (r >= lo) & (r <= hi)
    x, y = np.asarray(r, dtype=float)[sel], np.asarray(g, dtype=float)[sel]
    if len(x) < 8:
        raise GrCompareError(f"too few r points in the fit window {lo:g}–{hi:g} Å")
    b0 = (y[-1] - y[0]) / (x[-1] - x[0])
    a0 = y[0] - b0 * x[0]
    above = y - (a0 + b0 * x)
    c0 = float(x[np.argmax(above)])
    area0 = max(float(np.trapezoid(np.clip(above, 0, None), x)), 1e-6)

    def model(xx, A, c, sig, a, b):
        return A / (sig * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xx - c) / sig) ** 2) + a + b * xx

    try:
        p, _cov = curve_fit(model, x, y, p0=[area0, c0, 0.08, a0, b0],
                            bounds=([0, lo, 0.005, -np.inf, -np.inf],
                                    [np.inf, hi, (hi - lo), np.inf, np.inf]), maxfev=20000)
    except (RuntimeError, ValueError) as exc:
        raise GrCompareError(f"Gaussian + linear fit failed in {lo:g}–{hi:g} Å ({exc})") from None
    A, c, sig, a, b = (float(v) for v in p)
    peak = float(np.max(np.abs(y))) or 1.0
    resid = float(np.sqrt(np.mean((model(x, *p) - y) ** 2))) / peak
    return {"area": A, "centre": c, "fwhm": 2 * np.sqrt(2 * np.log(2)) * sig,
            "slope": b, "intercept": a, "residual": resid}


def _window_area(r, g, window):
    sel = (r >= window[0]) & (r <= window[1])
    if sel.sum() < 2:
        raise GrCompareError(f"no r points in {window[0]:g}–{window[1]:g} Å")
    return float(np.trapezoid(g[sel], r[sel]))


def prepare_curves(folder, names, *, normalize=False, offset=0.0,
                   weight_ref=None, area_standard=False, area_window=BOND_AREA_WINDOW,
                   area_metric="fit", fit_window=BOND_FIT_WINDOW, curve_settings=None):
    """
    [{"name", "label", "r", "y", "scale", "show", ...}] in the given order, plus a
    list of warnings for files that were skipped. Order of operations:
    weighting -> s -> factor -> offset, i.e. y = G·s·factor + k·offset, and
    scale = 1/(s·factor) ("divided by"). k counts shown curves only.

    curve_settings: {name: {"show": bool, "s_mode": "standard"|"one"|"manual",
    "s_value": float, "factor": str}} from the Curves table (missing = shown,
    "standard", factor 1). s_mode "standard" uses the internal standard when it
    is on (s = 1 when it is off); "one" fixes s = 1 and "manual" uses s_value,
    both without fitting (e.g. bulk water, which has no bond peak). factor is
    parse_factor's text (e.g. 9.32, 1/12.2). Hidden curves are returned with
    show False (for later use, and so colours don't move) but get no offset.

    normalize: kept only so older scripts that pass normalize=False still run;
    max-normalization was removed, and normalize=True raises GrCompareError.

    weight_ref: a _cx file name. Every _cx file's G(r) is then recomputed from
    F(Q)·N<f>²/N<f>²_ref (per-sulfonate electron weighting); non-_cx files are
    skipped with a warning. The reference need not be among names: it is read
    from the folder for the weighting and the internal standard but drawn only
    if listed. Each weighted curve also gets "weight_ref", "ref_plotted",
    "ref_qmax" and "qmax".

    area_standard (needs weight_ref): internal standard. Each weighted G is
    multiplied by s = A_ref/A so every bond-peak area equals the reference's.
    area_metric "fit" (default): A = area of a Gaussian fitted with a linear
    background over fit_window (fit_gauss_linear); "raw": A = trapezoid area
    in area_window, which includes the −4πρ0 r baseline. scale = 1/s, and each curve also
    gets "s", "area", "ref_area", "metric", "qmax" (from its _cx.cfg), a legend
    "×s" and, for "fit", "fit" (centre, FWHM, residual, ...).
    """
    if normalize:
        raise GrCompareError("max-normalization was removed; use the internal standard")
    try:
        offset = float(offset or 0)
    except (TypeError, ValueError):
        raise GrCompareError("offset must be a number")
    curves, warnings = [], []
    ref_comp = None
    ref_info = {}
    if weight_ref:
        ref_comp = cx_composition(folder, weight_ref)
        if not ref_comp:
            raise GrCompareError(f"weighting reference {weight_ref} has no _cx .cfg composition")
        ref_shown = (curve_settings or {}).get(weight_ref, {}).get("show", True) is not False
        ref_info = {"weight_ref": weight_ref,
                    "ref_plotted": weight_ref in (names or []) and ref_shown,
                    "ref_qmax": cx_qmax(folder, weight_ref)}
    ref_area = None
    if area_standard:
        if not weight_ref:
            raise GrCompareError("the internal standard needs per-sulfonate weighting and a "
                                 "reference")
        if area_metric not in AREA_METRICS:
            raise GrCompareError(f"unknown internal-standard metric {area_metric!r}")
        win = fit_window if area_metric == "fit" else area_window
        try:
            a_lo, a_hi = float(win[0]), float(win[1])
        except (TypeError, ValueError):
            raise GrCompareError("internal-standard window must be two numbers")
        if not a_lo < a_hi:
            raise GrCompareError(f"internal-standard window needs lo < hi (got {a_lo:g}–{a_hi:g} Å)")

        def metric(r_, g_):
            if area_metric == "fit":
                f = fit_gauss_linear(r_, g_, (a_lo, a_hi))
                return f["area"], f
            return _window_area(r_, g_, (a_lo, a_hi)), None

        r_ref, g_ref, _c = weighted_cx_gr(folder, weight_ref, ref_comp)
        ref_area, _f = metric(r_ref, g_ref)
        if ref_area <= 0:
            raise GrCompareError(f"reference area in {a_lo:g}–{a_hi:g} Å is {ref_area:.3g} (≤ 0)")
    settings = curve_settings or {}
    for name in names:
        cs_ = settings.get(name) or {}
        s_mode = cs_.get("s_mode") or "standard"
        show = cs_.get("show", True) is not False
        try:
            if s_mode not in S_MODES:
                raise GrCompareError(f"unknown s mode {s_mode!r}")
            factor_text = str(cs_.get("factor") if cs_.get("factor") not in (None, "") else "1").strip()
            factor = parse_factor(factor_text)
            if ref_comp is not None:
                if not is_cx(name):
                    raise GrCompareError("not an explicit-Compton (_cx) file; weighting skipped it")
                r, g, _comp = weighted_cx_gr(folder, name, ref_comp)
            else:
                r, g = read_gr(os.path.join(folder, name))
            s = 1.0
            extra = dict(ref_info, qmax=cx_qmax(folder, name)) if ref_info else {}
            legend = []
            if s_mode == "standard" and area_standard:
                area, fit = metric(r, g)
                if area <= 0:
                    raise GrCompareError(f"area in {a_lo:g}–{a_hi:g} Å is {area:.3g} (≤ 0); "
                                         "can't scale to the reference (set its s to 1 or manual)")
                s = ref_area / area
                extra = {**extra, "s": s, "s_mode": s_mode, "area": area, "ref_area": ref_area,
                         "metric": area_metric, "window": (a_lo, a_hi), "fit": fit,
                         "qmax": cx_qmax(folder, name)}
                legend.append(f"×{s:.3f}")
            elif s_mode == "one":
                extra = {**extra, "s": 1.0, "s_mode": s_mode}
            elif s_mode == "manual":
                try:
                    s = float(cs_.get("s_value"))
                except (TypeError, ValueError):
                    raise GrCompareError("manual s needs a number") from None
                if not np.isfinite(s) or s <= 0:
                    raise GrCompareError(f"manual s = {s:g}: must be > 0")
                extra = {**extra, "s": s, "s_mode": s_mode}
                legend.append(f"×{s:g} (s)")
            if factor != 1.0:
                legend.append(f"×{factor_text}")
            if legend:
                extra["legend"] = f"{label(name)} " + " ".join(legend)
        except (GrCompareError, OSError) as exc:
            warnings.append(f"{name}: {exc}")
            continue
        k = sum(1 for c in curves if c["show"])
        off = k * offset if show else 0.0
        mult = s * factor
        curves.append({"name": name, "label": label(name), "r": r, "G": g, "scale": 1.0 / mult,
                       "factor": factor, "factor_text": factor_text, "show": show,
                       "y": g * mult + off, "offset": off, **extra})
    return curves, warnings


def delta_lambda(folder, a, b):
    """
    O(a) − O(b) from the two _cx .cfg compositions: the water per sulfonate a has
    more than b when both are the same membrane (same backbone O). None if either
    composition is missing or has no O.
    """
    ca, cb = cx_composition(folder, a), cx_composition(folder, b)
    if not ca or not cb:
        return None
    from utils.compton_utils import parse_composition
    oa, ob = dict(parse_composition(ca)).get("O"), dict(parse_composition(cb)).get("O")
    return None if oa is None or ob is None else float(oa) - float(ob)


def difference_curves(curves, diffs, *, offset=0.0, folder=None):
    """
    Differences from the Differences list, recomputed from the current curves:
    D = A − k·B with A and B as prepared (weighted, × s, × factor; no offset).
    B is interpolated onto A's r grid and D is kept only where both have data
    (a warning says when that cuts the range). diffs: [{"id", "a", "b", "k",
    "show", "label"}]; a and b are file names among the selected curves (shown
    or hidden). Shown differences take the offset slots after the shown curves.
    Returns (difference curves, warnings).
    """
    by = {c["name"]: c for c in curves}
    out, warnings = [], []
    slot = sum(1 for c in curves if c.get("show", True))
    for d in diffs or []:
        a, b = d.get("a"), d.get("b")
        k_text = str(d.get("k") if d.get("k") not in (None, "") else "1").strip()
        default = f"{label(a) if a else '?'} − " + ("" if k_text == "1" else f"{k_text}×") + \
            f"{label(b) if b else '?'}"
        name = (d.get("label") or "").strip() or default
        try:
            if not a or not b:
                raise GrCompareError("choose both curves")
            if a == b:
                raise GrCompareError("A and B are the same curve")
            missing = [x for x in (a, b) if x not in by]
            if missing:
                raise GrCompareError(", ".join(label(x) for x in missing) +
                                     " is not among the plotted curves (selected and not skipped)")
            k = parse_factor(k_text)
        except GrCompareError as exc:
            warnings.append(f"difference {name}: {exc}")
            continue
        ca, cb = by[a], by[b]
        ya, yb = ca["y"] - ca["offset"], cb["y"] - cb["offset"]
        lo, hi = max(ca["r"][0], cb["r"][0]), min(ca["r"][-1], cb["r"][-1])
        sel = (ca["r"] >= lo - 1e-9) & (ca["r"] <= hi + 1e-9)
        if not sel.any():
            warnings.append(f"difference {name}: the two r ranges don't overlap")
            continue
        if ca["r"][0] < lo - 1e-9 or ca["r"][-1] > hi + 1e-9:
            warnings.append(f"difference {name}: kept only r {lo:g}–{hi:g} Å, where both curves "
                            "have data")
        r = ca["r"][sel]
        D = ya[sel] - k * np.interp(r, cb["r"], yb)
        show = d.get("show", True) is not False
        off = slot * offset if show else 0.0
        slot += 1 if show else 0
        dl = delta_lambda(folder, a, b) if folder else None
        extra = {key: ca[key] for key in ("weight_ref", "ref_plotted", "ref_qmax") if key in ca}
        out.append({"name": f"difference:{d.get('id')}", "label": name, "legend": name,
                    "kind": "difference", "a": a, "b": b, "k": k, "k_text": k_text,
                    "recipe": f"{label(a)} - {k_text} x {label(b)}", "delta_lambda": dl,
                    "r": r, "G": D, "y": D + off, "offset": off, "scale": 1.0, "factor": 1.0,
                    "show": show, **extra})
    return out, warnings


def build_figure(curves, *, r_range=R_RANGE, markers=True, uirevision="grcompare",
                 area_window=None):
    st = styles([c["name"] for c in curves])
    fig = go.Figure()
    if area_window is not None:
        fig.add_vrect(x0=area_window[0], x1=area_window[1], fillcolor="#adb5bd", opacity=0.15,
                      line_width=0)
    if markers:
        for i, x in enumerate(MARKERS):
            # Close neighbours (e.g. 3.7 / 3.85) get their labels pushed apart.
            near_next = i + 1 < len(MARKERS) and MARKERS[i + 1] - x < 0.3
            near_prev = i > 0 and x - MARKERS[i - 1] < 0.3
            pos = "top left" if near_next else "top right" if near_prev else "top"
            fig.add_vline(x=x, line=dict(color="#bbb", width=1, dash="dot"),
                          annotation_text=f"{x:g}", annotation_position=pos,
                          annotation_font=dict(size=9, color="#888"))
    lo, hi = r_range
    for c in curves:
        if not c.get("show", True):
            continue
        s = st[c["name"]]
        # Plot only the r range, so autoscale / double-click returns to it, not to r_max.
        sel = (c["r"] >= lo) & (c["r"] <= hi)
        fig.add_scatter(x=c["r"][sel], y=c["y"][sel], mode="lines", name=c.get("legend", c["label"]),
                        line=dict(color=s["color"], dash=s["dash"], width=2))
    fig.update_layout(
        # Own uirevision: zoom is kept while browsing curves, but a new r range resets it.
        xaxis=dict(title="r (Å)", range=list(r_range), uirevision=f"{lo:g}-{hi:g}"),
        yaxis_uirevision=f"{lo:g}-{hi:g}",
        yaxis_title=(("G(r) × s (area in %g–%g Å = reference's)" % tuple(area_window))
                     if area_window is not None else "G(r) (Å⁻²)"),
        template="plotly_white", margin=dict(l=70, r=20, t=30, b=50), uirevision=uirevision,
        # Inside the plot, top right, as in the PDF tab's I(Q) plot.
        legend=dict(x=0.98, y=0.98, xanchor="right", font=dict(size=10),
                    bgcolor="rgba(255,255,255,0.6)"),
    )
    return fig


# ── Export ──────────────────────────────────────────────────────────────────

def _csv_setup_header(buf, curves):
    """'# ...' lines: weighting reference (plotted or not), internal-standard mode, qmax check."""
    c0 = curves[0] if curves else {}
    if "weight_ref" not in c0:
        buf.write("# per-sulfonate weighting: off; internal standard: off\n")
        return
    ref = c0["weight_ref"]
    buf.write(f"# per-sulfonate weighting reference: {ref} "
              f"({'plotted' if c0.get('ref_plotted') else 'not plotted'})"
              f", qmax {'unknown' if c0.get('ref_qmax') is None else format(c0['ref_qmax'], 'g')} 1/A\n")
    std = next((c for c in curves if c.get("s_mode") == "standard"), None)
    if std is not None:
        how = ("Fitted (Gaussian + linear background)" if std.get("metric") == "fit"
               else "raw area (includes -4 pi rho0 r)")
        buf.write(f"# internal standard: {how}, window {std['window'][0]:g}-{std['window'][1]:g} A; "
                  "s per curve below\n")
    else:
        buf.write("# internal standard: off\n")
    q = {c["label"]: c.get("qmax") for c in curves}
    q[label(ref) + " [reference]"] = c0.get("ref_qmax")
    if len({v for v in q.values() if v is not None}) > 1:
        buf.write("# WARNING qmax differs: " + "; ".join(
            f"{k} {'unknown' if v is None else format(v, 'g')}" for k, v in q.items()) + " 1/A\n")


def _with_inputs(curves, context):
    """The exported curves plus the hidden ones their differences use (header lines only)."""
    if not context:
        return curves
    used = {x for c in curves if c.get("kind") == "difference" for x in (c["a"], c["b"])}
    names = {c["name"] for c in curves}
    return curves + [dict(c, _input_only=True) for c in context
                     if c["name"] in used and c["name"] not in names]


def _csv_curve_header(buf, curves, context=None):
    """
    '# ...' lines: s, factor, scale and offset of each curve, its internal-standard
    numbers, and each difference's recipe. context (all prepared curves) adds the
    hidden curves a difference uses, marked as not exported.
    """
    curves = _with_inputs(curves, context)
    _csv_setup_header(buf, curves)
    buf.write("# order: weighting -> s -> factor -> offset; y = G * s * factor + offset\n")
    for c in curves:
        if c.get("kind") == "difference":
            dl = c.get("delta_lambda")
            buf.write(f"# {c['label']}: difference = {c['recipe']} (k = {c['k']:.6g}; A and B "
                      f"as listed: weighted, x s, x factor), offset = {c['offset']:g}"
                      + (f"; delta lambda from .cfg O = {dl:.4g}" if dl is not None else "") + "\n")
            continue
        mode = {"standard": "internal standard", "one": "fixed 1", "manual": "manual"}.get(
            c.get("s_mode"), "none")
        ft = c.get("factor_text", "1")
        fv = c.get("factor", 1.0)
        tag = " [hidden; used by a difference, not exported]" if c.get("_input_only") else ""
        buf.write(f"# {c['label']}{tag}: s = {c.get('s', 1.0):.6g} ({mode}), factor = {ft}"
                  + (f" (= {fv:.6g})" if ft != f"{fv:g}" else "")
                  + f", scale (divided by) = {c['scale']:.6g}, offset = {c['offset']:g}\n")
        if c.get("s_mode") == "standard":
            qm = f", at qmax {c['qmax']:g} 1/A" if c.get("qmax") else ""
            how = ("Gaussian + linear fit" if c.get("metric") == "fit" else "raw area") + \
                (f" in {c['window'][0]:g}-{c['window'][1]:g} A" if c.get("window") else "")
            buf.write(f"#   internal standard ({how}): s (multiplied) = {c['s']:.6g}, bond-peak area "
                      f"before = {c['area']:.6g}, reference area = {c['ref_area']:.6g}{qm}\n")
            if c.get("fit"):
                f = c["fit"]
                flag = "  ** residual > 10 % of peak" if f["residual"] > FIT_RESIDUAL_WARN else ""
                buf.write(f"#   fit: centre = {f['centre']:.4f} A, FWHM = {f['fwhm']:.4f} A, "
                          f"slope = {f['slope']:.4g}, residual = {f['residual'] * 100:.2f} % "
                          f"of peak{flag}\n")


def curves_csv(curves, r_range=None) -> str:
    """
    Plotted data (weighted, scaled and offset). Wide (one r column) when all files
    share the r grid, otherwise long (file, r, y). Restricted to r_range if given.
    """
    def cut(c):
        if r_range is None:
            return c["r"], c["y"]
        sel = (c["r"] >= r_range[0]) & (c["r"] <= r_range[1])
        return c["r"][sel], c["y"][sel]

    buf = io.StringIO()
    context = curves
    curves = [c for c in curves if c.get("show", True)]
    cut_curves = [(c, *cut(c)) for c in curves]
    same = all(len(r) == len(cut_curves[0][1]) and np.allclose(r, cut_curves[0][1], rtol=0, atol=1e-9)
               for _c, r, _y in cut_curves)
    buf.write("# G(r) comparison exported by XraySA\n")
    _csv_curve_header(buf, curves, context)
    if same:
        buf.write("r_A," + ",".join(c["label"] for c in curves) + "\n")
        r0 = cut_curves[0][1]
        for i in range(len(r0)):
            buf.write(f"{r0[i]:.6g}," + ",".join(f"{y[i]:.8g}" for _c, _r, y in cut_curves) + "\n")
    else:
        buf.write("file,r_A,y\n")
        for c, r, y in cut_curves:
            for ri, yi in zip(r, y):
                buf.write(f"{c['label']},{ri:.6g},{yi:.8g}\n")
    return buf.getvalue()


def curve_csv(c, r_range=None, context=None) -> str:
    """One curve as plotted (weighted, scaled, offset): r_A and its values. Restricted to r_range if given."""
    r, y = c["r"], c["y"]
    if r_range is not None:
        sel = (r >= r_range[0]) & (r <= r_range[1])
        r, y = r[sel], y[sel]
    buf = io.StringIO()
    buf.write("# G(r) comparison exported by XraySA (one curve)\n")
    _csv_curve_header(buf, [c], context)
    buf.write(f"r_A,{c['label']}\n")
    for ri, yi in zip(r, y):
        buf.write(f"{ri:.6g},{yi:.8g}\n")
    return buf.getvalue()


def curve_file_tag(label_text: str) -> str:
    """File-name-safe version of a curve label, e.g. 'SPMA_GDMA_1_H_dry (cx)' -> 'SPMA_GDMA_1_H_dry_cx'."""
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", label_text).strip("_") or "curve"


def export(fig, curves, folder, stem, formats, overwrite, csv_r_range=None):
    """
    Write <stem>.png/.svg/.csv and, for "csv_each", <stem>_<curve label>.csv per curve.
    csv_r_range limits the CSVs to an r range (None = each curve's full r range).
    Returns (written, skipped-existing).
    """
    if not folder or not os.path.isdir(folder):
        raise GrCompareError(f"output folder not found: {folder}")
    stem = (stem or "").strip() or "gr_comparison"
    if os.sep in stem:
        raise GrCompareError("file name must not contain a path separator")
    context = curves
    curves = [c for c in curves if c.get("show", True)]       # hidden curves are not exported
    if not curves:
        raise GrCompareError("every curve is hidden: nothing to export")
    written, skipped = [], []
    for fmt in formats:
        if fmt == "csv_each":
            used = set()
            for c in curves:
                tag = curve_file_tag(c["label"])
                k, base = 2, tag
                while tag in used:
                    tag, k = f"{base}_{k}", k + 1
                used.add(tag)
                path = os.path.join(folder, f"{stem}_{tag}.csv")
                if os.path.exists(path) and not overwrite:
                    skipped.append(os.path.basename(path))
                    continue
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(curve_csv(c, csv_r_range, context))
                written.append(os.path.basename(path))
            continue
        path = os.path.join(folder, f"{stem}.{fmt}")
        if os.path.exists(path) and not overwrite:
            skipped.append(os.path.basename(path))
            continue
        if fmt == "csv":
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(curves_csv(context, csv_r_range))
        else:
            fig.write_image(path, format=fmt, width=1100, height=650, scale=(3 if fmt == "png" else 1))
        written.append(os.path.basename(path))
    return written, skipped
