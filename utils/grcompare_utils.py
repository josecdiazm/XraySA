"""
G(r) comparison (PDF Reduction tab, "G(r) comparison" panel).

Overlay several .gr files, each optionally normalized to its own maximum in
a window (default 1.30–1.60 Å, the polymer C–C/C–O bond peak), with a
vertical offset between curves. Curves are solid lines coloured by the
order they were selected in (CURVE_COLORS), not by their file names.
"""

from __future__ import annotations

import io
import os
import re

import numpy as np
import plotly.graph_objects as go

NORM_WINDOW = (1.30, 1.60)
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


def default_reference(candidates) -> str | None:
    """H-form dry file if there is one, else any H form, else the first candidate."""
    cands = list(candidates or [])
    for want in ("dry", None):
        for n in cands:
            c = classify(n)
            if c["ion"] == "H" and (want is None or c["state"] == want):
                return n
    return cands[0] if cands else None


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

def _window_max(r, g, window):
    lo, hi = window
    sel = (r >= lo) & (r <= hi)
    if sel.sum() < 1:
        raise GrCompareError(f"no points in the window {lo:g}–{hi:g} Å")
    return float(np.max(g[sel]))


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


def prepare_curves(folder, names, *, normalize=True, window=NORM_WINDOW, offset=0.0,
                   weight_ref=None, area_standard=False, area_window=BOND_AREA_WINDOW,
                   area_metric="fit", fit_window=BOND_FIT_WINDOW):
    """
    [{"name", "label", "r", "y", "scale"}] in the given order, plus a list of
    warnings for files that were skipped. y = G/scale + i·offset, where scale
    is the maximum in the window (1 when not normalizing).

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
    in area_window, which includes the −4πρ0 r baseline. It replaces
    max-normalization (normalize is ignored); scale = 1/s, and each curve also
    gets "s", "area", "ref_area", "metric", "qmax" (from its _cx.cfg), a legend
    "×s" and, for "fit", "fit" (centre, FWHM, residual, ...).
    """
    try:
        lo, hi = float(window[0]), float(window[1])
        offset = float(offset or 0)
    except (TypeError, ValueError):
        raise GrCompareError("window and offset must be numbers")
    if normalize and not lo < hi:
        raise GrCompareError(f"normalization window needs lo < hi (got {lo:g}–{hi:g} Å)")
    curves, warnings = [], []
    ref_comp = None
    ref_info = {}
    if weight_ref:
        ref_comp = cx_composition(folder, weight_ref)
        if not ref_comp:
            raise GrCompareError(f"weighting reference {weight_ref} has no _cx .cfg composition")
        ref_info = {"weight_ref": weight_ref, "ref_plotted": weight_ref in (names or []),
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
        normalize = False
    for name in names:
        try:
            if ref_comp is not None:
                if not is_cx(name):
                    raise GrCompareError("not an explicit-Compton (_cx) file; weighting skipped it")
                r, g, _comp = weighted_cx_gr(folder, name, ref_comp)
            else:
                r, g = read_gr(os.path.join(folder, name))
            scale = _window_max(r, g, (lo, hi)) if normalize else 1.0
            if normalize and scale <= 0:
                raise GrCompareError(f"maximum in {lo:g}–{hi:g} Å is {scale:.3g} (≤ 0); can't normalize")
            extra = dict(ref_info, qmax=cx_qmax(folder, name)) if ref_info else {}
            if area_standard:
                area, fit = metric(r, g)
                if area <= 0:
                    raise GrCompareError(f"area in {a_lo:g}–{a_hi:g} Å is {area:.3g} (≤ 0); "
                                         "can't scale to the reference")
                s = ref_area / area
                scale = 1.0 / s
                extra = {**extra, "s": s, "area": area, "ref_area": ref_area, "metric": area_metric,
                         "window": (a_lo, a_hi), "fit": fit,
                         "qmax": cx_qmax(folder, name), "legend": f"{label(name)} ×{s:.3f}"}
        except (GrCompareError, OSError) as exc:
            warnings.append(f"{name}: {exc}")
            continue
        i = len(curves)
        curves.append({"name": name, "label": label(name), "r": r, "G": g, "scale": scale,
                       "y": g / scale + i * offset, "offset": i * offset, **extra})
    return curves, warnings


def build_figure(curves, *, normalize=True, window=NORM_WINDOW, r_range=R_RANGE,
                 markers=True, uirevision="grcompare", area_window=None):
    st = styles([c["name"] for c in curves])
    fig = go.Figure()
    if area_window is not None:
        fig.add_vrect(x0=area_window[0], x1=area_window[1], fillcolor="#adb5bd", opacity=0.15,
                      line_width=0)
    elif normalize:
        fig.add_vrect(x0=window[0], x1=window[1], fillcolor="#adb5bd", opacity=0.15,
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
                     if area_window is not None else
                     ("G(r) / max in %g–%g Å" % tuple(window)) if normalize else "G(r) (Å⁻²)"),
        template="plotly_white", margin=dict(l=70, r=20, t=30, b=50), uirevision=uirevision,
        legend=dict(font=dict(size=10), bgcolor="rgba(255,255,255,0.7)"),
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
    if "s" in c0:
        how = ("Fitted (Gaussian + linear background)" if c0.get("metric") == "fit"
               else "raw area (includes -4 pi rho0 r)")
        buf.write(f"# internal standard: {how}, window {c0['window'][0]:g}-{c0['window'][1]:g} A; "
                  "s per curve below\n")
    else:
        buf.write("# internal standard: off\n")
    q = {c["label"]: c.get("qmax") for c in curves}
    q[label(ref) + " [reference]"] = c0.get("ref_qmax")
    if len({v for v in q.values() if v is not None}) > 1:
        buf.write("# WARNING qmax differs: " + "; ".join(
            f"{k} {'unknown' if v is None else format(v, 'g')}" for k, v in q.items()) + " 1/A\n")


def _csv_curve_header(buf, curves):
    """'# ...' lines: scale and offset of each curve, and its internal-standard numbers."""
    _csv_setup_header(buf, curves)
    for c in curves:
        buf.write(f"# {c['label']}: scale (divided by) = {c['scale']:.6g}, offset = {c['offset']:g}\n")
        if "s" in c:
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
    Plotted data (normalized and offset). Wide (one r column) when all files
    share the r grid, otherwise long (file, r, y). Restricted to r_range if given.
    """
    def cut(c):
        if r_range is None:
            return c["r"], c["y"]
        sel = (c["r"] >= r_range[0]) & (c["r"] <= r_range[1])
        return c["r"][sel], c["y"][sel]

    buf = io.StringIO()
    cut_curves = [(c, *cut(c)) for c in curves]
    same = all(len(r) == len(cut_curves[0][1]) and np.allclose(r, cut_curves[0][1], rtol=0, atol=1e-9)
               for _c, r, _y in cut_curves)
    buf.write("# G(r) comparison exported by XraySA\n")
    _csv_curve_header(buf, curves)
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


def curve_csv(c, r_range=None) -> str:
    """One curve as plotted (weighted, scaled, offset): r_A and its values. Restricted to r_range if given."""
    r, y = c["r"], c["y"]
    if r_range is not None:
        sel = (r >= r_range[0]) & (r <= r_range[1])
        r, y = r[sel], y[sel]
    buf = io.StringIO()
    buf.write("# G(r) comparison exported by XraySA (one curve)\n")
    _csv_curve_header(buf, [c])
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
                    fh.write(curve_csv(c, csv_r_range))
                written.append(os.path.basename(path))
            continue
        path = os.path.join(folder, f"{stem}.{fmt}")
        if os.path.exists(path) and not overwrite:
            skipped.append(os.path.basename(path))
            continue
        if fmt == "csv":
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(curves_csv(curves, csv_r_range))
        else:
            fig.write_image(path, format=fmt, width=1100, height=650, scale=(3 if fmt == "png" else 1))
        written.append(os.path.basename(path))
    return written, skipped
