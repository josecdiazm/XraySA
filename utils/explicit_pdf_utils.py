"""
Explicit-Compton (semi-absolute) PDF reduction helpers: plain numpy plus
xraylib tables, no pdfgetx calls.

This part: sample transmission and the flat-plate absorption factor.

    mu/rho = sum_j w_j * CS_Total(Z_j, E)      (w_j mass fractions, cm²/g)
    mu*t   = (mu/rho) * rho * t ;   T = exp(-mu*t)
    A(2θ)  = [exp(-mu t) - exp(-mu t sec2θ)] / [mu t (sec2θ - 1)]
           = T * (1 - exp(-x)) / x ,  x = mu t (sec2θ - 1)     (-> T as 2θ -> 0)

A is the transmission-geometry, normal-incidence flat-plate factor: the
fraction of photons scattered at 2θ inside the slab that get out of it,
relative to a non-absorbing sample. Polarization and solid angle are
already corrected in integration and are not touched here.
"""

from __future__ import annotations

import numpy as np

from utils import compton_utils as cu
from utils.compton_utils import ComptonError

DEFAULT_DENSITY = 1.4        # g/cm³
DEFAULT_THICKNESS_MM = 1.2


def mass_fractions(formula: str) -> dict[str, float]:
    """w_j = n_j M_j / sum(n M), from xraylib atomic weights."""
    cu._need_xraylib()
    counts = cu.parse_composition(formula)
    mass = {el: n * cu.xraylib.AtomicWeight(cu.xraylib.SymbolToAtomicNumber(el))
            for el, n in counts.items()}
    total = sum(mass.values())
    return {el: m / total for el, m in mass.items()}


def mu_rho(formula: str, energy_keV: float) -> float:
    """Mass attenuation coefficient (cm²/g), total cross-section incl. coherent and Compton."""
    cu.wavelength_A(energy_keV)                  # validates the energy
    return float(sum(w * cu.xraylib.CS_Total(cu.xraylib.SymbolToAtomicNumber(el),
                                             float(energy_keV))
                     for el, w in mass_fractions(formula).items()))


def transmission(formula: str, energy_keV: float, density: float = DEFAULT_DENSITY,
                 thickness_mm: float = DEFAULT_THICKNESS_MM) -> dict:
    """{"mu_rho": cm²/g, "mu_t": dimensionless, "T": exp(-mu_t)}."""
    if density is None or density <= 0:
        raise ComptonError(f"density must be > 0 g/cm³ (got {density})")
    if thickness_mm is None or thickness_mm <= 0:
        raise ComptonError(f"thickness must be > 0 mm (got {thickness_mm})")
    mr = mu_rho(formula, energy_keV)
    mu_t = mr * float(density) * float(thickness_mm) / 10.0
    return {"mu_rho": mr, "mu_t": mu_t, "T": float(np.exp(-mu_t))}


def absorption_factor(q, energy_keV: float, mu_t: float) -> np.ndarray:
    """
    Flat-plate, normal-incidence transmission absorption factor A(2θ) on a Q grid
    (2θ from Q and the energy). Written as T·(1 − e^−x)/x so 2θ → 0 is exact (A → T).
    NaN where Q is beyond 4π/λ.
    """
    if mu_t is None or mu_t < 0:
        raise ComptonError(f"mu*t must be >= 0 (got {mu_t})")
    tth = cu.two_theta(q, energy_keV)
    x = mu_t * (1.0 / np.cos(tth) - 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(x > 1e-12, -np.expm1(-x) / np.where(x > 1e-12, x, 1.0), 1.0 - x / 2)
    return np.exp(-mu_t) * ratio


# ── Explicit-Compton reduction ──────────────────────────────────────────────
CX_SUFFIX = "_cx"
OUTPUT_KINDS = ("iq", "sq", "fq", "gr")
DEFAULT_FIT_FROM = 12.0      # Å⁻¹; the α window runs from here to qmax
DEFAULT_RPOLY = 1.2         # Å, PDFgetX3's default
_LABELS = {"iq": ("Q(Å$^{-1}$)", "alpha*Ic"), "sq": ("Q(Å$^{-1}$)", "S"),
           "fq": ("Q(Å$^{-1}$)", "F(Å$^{-1}$)"), "gr": ("r(Å)", "G(Å$^{-2}$)")}


def regular_grid(q, qmin: float, qmax: float) -> np.ndarray:
    """
    Points k·dq inside [qmin, qmax], dq = the data's mean Q step. A grid that
    starts from Q = 0 in whole steps is what the sine FFT in gr_from_fq needs
    (PDFgetX3 resamples the same way).
    """
    q = np.asarray(q, dtype=float)
    if len(q) < 2:
        raise ComptonError("need at least 2 data points")
    dq = (q[-1] - q[0]) / (len(q) - 1)
    k0, k1 = int(np.ceil(qmin / dq - 1e-9)), int(np.floor(qmax / dq + 1e-9))
    if k1 <= k0:
        raise ComptonError(f"no data points in Q {qmin:g}–{qmax:g} Å⁻¹")
    return np.arange(k0, k1 + 1) * dq


def rpoly_porder(q, rpoly: float) -> float:
    """PDFgetX3's polynomial order: rpoly·(Q_last − Q_first)/π over the S(Q) grid."""
    q = np.asarray(q, dtype=float)
    return float(rpoly) * (q[-1] - q[0]) / np.pi


def rpoly_correction(q, F, rpoly: float):
    """
    PDFgetX3's rpoly correction (TransformSQnormRPoly), reproduced: least-squares
    polynomials F ≈ Σ_{k=1..n} c_k Q^k (no constant term) over the whole grid for
    n = floor(porder) and floor(porder) + 1, blended with weights 1 − f and f
    (f = the fractional part of porder). Subtracting P from F (S → S − P/Q)
    removes slowly varying errors without touching G(r) above about rpoly.
    Matches pdfgetx 2.4.0 to ~1e-12. Returns (P, porder).
    """
    q = np.asarray(q, dtype=float)
    F = np.asarray(F, dtype=float)
    porder = rpoly_porder(q, rpoly)
    lo = int(np.floor(porder))
    frac = porder - lo
    if lo < 1:
        raise ComptonError(f"rpoly {rpoly:g} Å is too small for this Q range (order {porder:.2f} < 1)")
    if len(q) <= lo + 2:
        raise ComptonError("too few Q points for the rpoly polynomial")
    x = q / q[-1]          # scaled basis: Q^9 up to ~1e12 is ill-conditioned otherwise

    def fit(n):
        A = np.column_stack([x ** k for k in range(1, n + 1)])
        return A @ np.linalg.lstsq(A, F, rcond=None)[0]

    P = fit(lo) if frac == 0 else (1 - frac) * fit(lo) + frac * fit(lo + 1)
    return P, porder


def gr_from_fq(q, F, rmin: float, rmax: float, rstep: float):
    """
    G(r) = (2/π) ∫ F(Q) sin(Qr) dQ for F on a regular grid q = k·dq (k ≥ 0;
    zero below the first point). Sine transform by FFT, zero-padded to the next
    power of two at or above (π/rstep)/dq, then linear interpolation onto
    r = rmin, rmin+rstep, ..., rmax. This is the scheme PDFgetX3 uses, so its
    own F(Q) gives back its own G(r).
    """
    q = np.asarray(q, dtype=float)
    F = np.asarray(F, dtype=float)
    if rstep is None or rstep <= 0 or not rmax > rmin:
        raise ComptonError(f"bad r grid {rmin}–{rmax} step {rstep}")
    dq = (q[-1] - q[0]) / (len(q) - 1) if len(q) > 1 else 0.0
    if dq <= 0:
        raise ComptonError("F(Q) needs at least 2 increasing Q points")
    k0 = int(round(q[0] / dq))
    if abs(k0 * dq - q[0]) > 1e-6 * dq:
        raise ComptonError("F(Q) grid must be whole steps from Q = 0 (use regular_grid)")
    n_min = int(np.ceil(np.pi / rstep / dq))
    npad = 1 << int(np.ceil(np.log2(max(n_min, k0 + len(F)))))
    buf = np.zeros(2 * npad)
    buf[k0:k0 + len(F)] = F
    g = -np.fft.fft(buf).imag[:npad] * (2.0 / np.pi) * dq     # Σ F_j sin(Q_j r_k) dq
    r_fft = np.arange(npad) * np.pi / (npad * dq)
    nr = int(round((rmax - rmin) / rstep)) + 1
    r = rmin + rstep * np.arange(nr)
    return r, np.interp(r, r_fft, g)


def polarization_1d(q, energy_keV: float) -> np.ndarray:
    """
    Azimuthally averaged polarization factor ½(1 + cos²2θ). Used only when the
    header says integration applied none and the user opts in; for a full
    azimuthal average the beam's polarization fraction drops out.
    """
    tth = cu.two_theta(q, energy_keV)
    return 0.5 * (1 + np.cos(tth) ** 2)


def explicit_reduce(q, I_sample, composition: str, *, I_bg=None,
                    energy_keV: float = cu.DEFAULT_ENERGY_KEV, n: int = 2,
                    sensor=None, sensor_mm=None, threshold_eV=None,
                    density: float = DEFAULT_DENSITY, thickness_mm: float = DEFAULT_THICKNESS_MM,
                    bgscale=None, fit_lo: float = DEFAULT_FIT_FROM, fit_hi=None,
                    qmin: float = 0.5, qmax: float = 20.0, qmaxinst=None,
                    rmin: float = 0.0, rmax: float = 30.0, rstep: float = 0.01,
                    rpoly=DEFAULT_RPOLY, exposure_sample=None, exposure_bg=None,
                    apply_polarization: bool = False, flat_term: bool = False) -> dict:
    """
    Explicit-Compton reduction of one pattern (Q in Å⁻¹).

      0. optional: divide sample and background by their exposure (s);
         optional (opt-in, only if integration applied none): ÷ ½(1+cos²2θ)
      1. I_c = (I_s − bgscale·I_bg) / A(2θ) / [ε(E,2θ)/ε(E,0)]
         (bgscale None -> T; oblique factor only with a sensor)
      2. α: least squares α·I_c ≈ ⟨f²⟩ + C over fit_lo ≤ Q ≤ fit_hi (default qmax);
         with flat_term (off by default), α·I_c ≈ ⟨f²⟩ + C + b, b a constant
      3. S = (α·I_c − ⟨f²⟩ − C − b)/⟨f⟩² + 1,  F = Q(S − 1)   (b = 0 when off)
         (steps 0–3 on the grid qmin..qmaxinst, qmaxinst clipped to the data)
      4. rpoly correction (PDFgetX3-equivalent, rpoly_correction; default 1.2 Å,
         None or 0 = off), then truncation at qmax
      5. G(r) from F on the regular grid (gr_from_fq)

    Returns arrays "iq" (α·I_c), "sq", "fq", "gr" as (x, y) and "info" with
    every number the .cfg records.
    """
    if not 0 < qmin < qmax:
        raise ComptonError(f"need 0 < qmin < qmax (got {qmin:g}, {qmax:g})")
    rpoly = None if rpoly in (None, "") or float(rpoly) <= 0 else float(rpoly)
    fit_hi = qmax if fit_hi in (None, "") else float(fit_hi)
    fit_lo = float(fit_lo)
    if not qmin <= fit_lo < fit_hi <= qmax:
        raise ComptonError(f"α window {fit_lo:g}–{fit_hi:g} Å⁻¹ must lie inside "
                           f"qmin–qmax ({qmin:g}–{qmax:g})")
    q = np.asarray(q, dtype=float)
    # Like PDFgetX3: S(Q) is built (and rpoly fitted) over qmin..qmaxinst, the
    # latter clipped to the data, then truncated at qmax for the outputs and G.
    qmaxinst = qmax if qmaxinst in (None, "") else float(qmaxinst)
    if qmaxinst < qmax:
        raise ComptonError(f"qmaxinst ({qmaxinst:g}) must be ≥ qmax ({qmax:g})")
    qmaxinst = min(qmaxinst, float(q[-1]))
    if qmaxinst < qmax - 1e-9:
        raise ComptonError(f"qmax {qmax:g} Å⁻¹ is beyond the data ({q[-1]:g})")
    qg = regular_grid(q, qmin, qmaxinst)
    Is = np.interp(qg, q, np.asarray(I_sample, dtype=float))
    Ib = None if I_bg is None else np.interp(qg, q, np.asarray(I_bg, dtype=float))

    tr = transmission(composition, energy_keV, density, thickness_mm)
    b = tr["T"] if bgscale in (None, "") else float(bgscale)
    exposure_norm = bool(exposure_sample) and (Ib is None or bool(exposure_bg))
    if exposure_norm:
        Is = Is / float(exposure_sample)
        if Ib is not None:
            Ib = Ib / float(exposure_bg)
    if apply_polarization:
        pol = polarization_1d(qg, energy_keV)
        Is = Is / pol
        if Ib is not None:
            Ib = Ib / pol

    A = absorption_factor(qg, energy_keV, tr["mu_t"])
    obl = cu.oblique_factor(qg, energy_keV, sensor, sensor_mm)
    Ic = (Is - (b * Ib if Ib is not None else 0.0)) / A / obl

    eta = cu.detector_eta(qg, energy_keV, sensor, sensor_mm)
    t = cu.compton_terms(qg, composition, energy_keV, n=n, eta=eta)
    model = t["f2"] + t["C"]
    # α·I_c ≈ model  <=>  α = Σ I_c·model / Σ I_c²
    sel = (qg >= fit_lo) & (qg <= fit_hi)
    den = float(np.sum(Ic[sel] ** 2))
    if sel.sum() < 2 or den <= 0:
        raise ComptonError(f"no usable data in the α window {fit_lo:g}–{fit_hi:g} Å⁻¹")
    flat_b = 0.0
    if flat_term:
        # α·I_c − b = model, linear in (α, b)
        if sel.sum() < 3:
            raise ComptonError(f"too few points for α and b in {fit_lo:g}–{fit_hi:g} Å⁻¹")
        alpha, flat_b = (float(v) for v in np.linalg.lstsq(
            np.column_stack([Ic[sel], -np.ones(sel.sum())]), model[sel], rcond=None)[0])
    else:
        alpha = float(np.sum(Ic[sel] * model[sel]) / den)

    S = (alpha * Ic - model - flat_b) / t["f_sq"] + 1.0
    F = qg * (S - 1.0)
    porder = None
    if rpoly is not None:
        P, porder = rpoly_correction(qg, F, rpoly)
        F = F - P
        S = F / qg + 1.0
    keep = qg <= qmax + 1e-9
    qg, F, S, Ic, model = qg[keep], F[keep], S[keep], Ic[keep], model[keep]
    k_qmax = float(t["k"][keep][-1])
    r, G = gr_from_fq(qg, F, rmin, rmax, rstep)

    info = {
        "mode": "explicit Compton", "composition": composition, "energy_keV": energy_keV,
        "n": int(n), "sensor": sensor if cu._sensor_set(sensor, sensor_mm) else None,
        "threshold_eV": None if threshold_eV in (None, "") else float(threshold_eV),
        "sensor_mm": sensor_mm, "density": density, "thickness_mm": thickness_mm,
        "mu_rho": tr["mu_rho"], "mu_t": tr["mu_t"], "T": tr["T"], "bgscale": b,
        "bgscale_is_T": bgscale in (None, ""), "alpha": alpha, "fit_lo": fit_lo,
        "fit_hi": fit_hi, "qmin": qmin, "qmax": qmax, "rmin": rmin, "rmax": rmax,
        "rstep": rstep, "qstep": float(qg[1] - qg[0]), "qmaxinst": qmaxinst,
        "rpoly": rpoly, "porder": porder,
        "exposure_sample": exposure_sample, "exposure_bg": exposure_bg,
        "exposure_normalized": exposure_norm, "polarization_applied_here": bool(apply_polarization),
        "k_at_qmax": k_qmax,
        "flat_term": bool(flat_term), "flat_b": flat_b,
        "flat_b_rel_qmax": flat_b / float(model[-1]),
    }
    return {"iq": (qg, alpha * Ic), "sq": (qg, S), "fq": (qg, F), "gr": (r, G),
            "model": (qg, model), "info": info}


def format_cfg(info: dict, *, inputfile: str, backgroundfile=None,
               integration: dict | None = None) -> str:
    """
    The _cx .cfg: an INI [DEFAULT] block in PDFgetX3's layout (so the same
    readers work), recording every setting and the corrections integration
    already applied (never re-applied here).
    """
    integration = integration or {}
    pol = integration.get("polarization_factor")
    fmt = lambda v: "none" if v is None else (f"{v:.8g}" if isinstance(v, float) else str(v))
    lines = [
        "[DEFAULT]", "",
        "# XraySA explicit-Compton reduction (numpy + xraylib; not PDFgetX3)",
        "mode = explicit_compton",
        f"inputfile = {inputfile}",
        f"backgroundfiles = {backgroundfile or ''}",
        "outputtype = iq, sq, fq, gr",
        f"composition = {info['composition']}", "",
        "# Compton and detector",
        *cu.cfg_lines(energy_keV=info["energy_keV"], n=info["n"], sensor=info["sensor"],
                      thickness_mm=info["sensor_mm"], polarization_factor=pol,
                      threshold_eV=info.get("threshold_eV")),
        f"k_at_qmax = {info['k_at_qmax']:.6g}", "",
        "# Sample absorption and background",
        "transmission = not measured (no I0/I1/diode recorded; beamstop opaque); "
        "absorption from composition + estimated rho*t",
        f"density_g_cm3 = {fmt(info['density'])}",
        f"thickness_mm = {fmt(info['thickness_mm'])}",
        f"mu_rho_cm2_g = {info['mu_rho']:.6g}",
        f"mu_t = {info['mu_t']:.6g}",
        f"transmission_T = {info['T']:.6g}",
        f"bgscale = {info['bgscale']:.6g}" + (" (= T)" if info["bgscale_is_T"] else ""),
        "absorption = flat plate, normal incidence: A = T (1 - exp(-x))/x, "
        "x = mu_t (sec2theta - 1)",
        f"exposure_sample_s = {fmt(info['exposure_sample'])}",
        f"exposure_background_s = {fmt(info['exposure_bg'])}",
        f"exposure_normalized = {info['exposure_normalized']}", "",
        "# Normalization and transform",
        f"alpha = {info['alpha']:.8g}",
        f"alpha_window = {info['fit_lo']:g} {info['fit_hi']:g}",
        ("alpha_definition = least squares alpha*Ic = <f2> + C + b over alpha_window"
         if info.get("flat_term") else
         "alpha_definition = least squares alpha*Ic = <f2> + C over alpha_window"),
        *([f"flat_term_b = {info['flat_b']:.6g} (units of <f2>, constant in Q)",
           f"flat_term_b_over_model_at_qmax = {info['flat_b_rel_qmax']:.6g}"]
          if info.get("flat_term") else ["flat_term_b = off"]),
        f"qmin = {info['qmin']:g}", f"qmax = {info['qmax']:g}",
        f"qstep = {info['qstep']:.10g}",
        f"qmaxinst = {info['qmaxinst']:g}",
        (f"rpoly = {info['rpoly']:g}" if info["rpoly"] else "rpoly = off"),
        f"rpoly_porder = {fmt(info['porder'])}",
        "rpoly_definition = PDFgetX3-equivalent: porder = rpoly*(Q_last - Q_first)/pi over "
        "qmin..qmaxinst; F fit by sum c_k Q^k (k >= 1) at floor/ceil(porder), blended by "
        "the fractional part; S -> S - P/Q; then truncated at qmax",
        f"rmin = {info['rmin']:g}", f"rmax = {info['rmax']:g}", f"rstep = {info['rstep']:g}", "",
        "# Corrections already applied in integration (not re-applied); the",
        "# polarization factor is integration_polarization_factor above",
        f"integration_solid_angle = {integration.get('solid_angle', 'unknown')}",
        f"integration_dark_subtracted = {integration.get('dark', 'unknown')}",
        f"polarization_applied_here = {info['polarization_applied_here']}", "",
        "# End of config " + "-" * 62,
    ]
    return "\n".join(lines) + "\n"


def write_outputs(result: dict, cfg_text: str, folder: str, stem: str) -> list[str]:
    """<stem>_cx.iq/.sq/.fq/.gr (cfg block + '#### start data' + columns) and <stem>_cx.cfg."""
    import os
    if not os.path.isdir(folder):
        raise ComptonError(f"output folder not found: {folder}")
    base = stem if stem.endswith(CX_SUFFIX) else stem + CX_SUFFIX
    written = []
    for kind in OUTPUT_KINDS:
        x, y = result[kind]
        xl, yl = _LABELS[kind]
        body = "\n".join(f"{a:.9g} {b:.9g}" for a, b in zip(x, y))
        path = os.path.join(folder, f"{base}.{kind}")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(cfg_text + "\n#### start data\n#S 1\n" + f"#L {xl}  {yl}\n" + body + "\n")
        written.append(path)
    path = os.path.join(folder, f"{base}.cfg")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(cfg_text)
    written.append(path)
    return written
