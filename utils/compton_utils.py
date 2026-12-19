"""
Compton (incoherent) scattering diagnostics for the PDF Reduction tab.

All atomic data come from xraylib, and only from xraylib: the coherent form
factor f(s) (FF_Rayl) and the incoherent scattering function S(s) (SF_Compt).
Nothing here is a free knob: C(Q) follows from the composition, the energy
and the detector efficiency eta.

    s      = Q / (4 pi)                       (xraylib's momentum transfer)
    2theta = 2 arcsin(Q lambda / (4 pi)),     lambda = HC / E
    <f^2>  = sum_j c_j f_j^2,   <f>^2 = (sum_j c_j f_j)^2
    BD     = (1 + (E/511)(1 - cos 2theta))^(-n)      Breit-Dirac, n = 2 or 3
    C(Q)   = eta * BD * sum_j c_j S_j
    k(Q)   = <f^2> / (<f^2> + C)

c_j are atomic fractions. xraylib is optional: HAS_XRAYLIB is False when it
is missing, and every function that needs it raises ComptonError.
"""

from __future__ import annotations

import re

import numpy as np

try:
    import xraylib
    HAS_XRAYLIB = True
except ImportError:  # optional dependency, not in requirements.txt
    xraylib = None
    HAS_XRAYLIB = False

HC_KEV_A = 12.398419843320026      # same constant as utils/scattering_utils.py
ELECTRON_REST_KEV = 510.99895
DEFAULT_ENERGY_KEV = 74.47
XRAYLIB_NOTE = ("xraylib is not installed, so Compton diagnostics and the explicit mode "
                "are unavailable (pip install xraylib in the app's venv).")

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d*)?|\.\d+)?")


class ComptonError(ValueError):
    """Bad composition, bad energy, or xraylib missing."""


def _need_xraylib():
    if not HAS_XRAYLIB:
        raise ComptonError(XRAYLIB_NOTE)


def parse_composition(formula: str) -> dict[str, float]:
    """
    'C25.994H57.267O22.953S1Cs1' -> {'C': 25.994, 'H': 57.267, ...}.
    A repeated element is summed ('C1H1H1' == 'C1H2'), not overwritten.
    A missing count means 1. Whitespace is ignored.
    """
    text = re.sub(r"\s+", "", formula or "")
    if not text:
        raise ComptonError("composition is empty")
    counts: dict[str, float] = {}
    pos = 0
    for m in _TOKEN.finditer(text):
        if m.start() != pos:
            raise ComptonError(f"can't read composition '{formula}' at '{text[pos:]}'")
        el, n = m.group(1), m.group(2)
        counts[el] = counts.get(el, 0.0) + (float(n) if n else 1.0)
        pos = m.end()
    if pos != len(text):
        raise ComptonError(f"can't read composition '{formula}' at '{text[pos:]}'")
    if HAS_XRAYLIB:
        for el in counts:
            try:
                xraylib.SymbolToAtomicNumber(el)
            except ValueError:
                raise ComptonError(f"unknown element '{el}' in '{formula}'") from None
    if any(v < 0 for v in counts.values()) or sum(counts.values()) <= 0:
        raise ComptonError(f"composition '{formula}' has no atoms")
    return counts


def atomic_fractions(formula: str) -> dict[str, float]:
    counts = parse_composition(formula)
    total = sum(counts.values())
    return {el: n / total for el, n in counts.items()}


def wavelength_A(energy_keV: float) -> float:
    if not energy_keV or energy_keV <= 0:
        raise ComptonError(f"energy must be > 0 keV (got {energy_keV})")
    return HC_KEV_A / energy_keV


def two_theta(q, energy_keV: float) -> np.ndarray:
    """Scattering angle 2theta in radians; NaN where Q exceeds 4pi/lambda."""
    x = np.asarray(q, dtype=float) * wavelength_A(energy_keV) / (4 * np.pi)
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(x) <= 1, 2 * np.arcsin(np.clip(x, -1, 1)), np.nan)


def breit_dirac(q, energy_keV: float, n: int = 2) -> np.ndarray:
    tth = two_theta(q, energy_keV)
    return (1 + (energy_keV / ELECTRON_REST_KEV) * (1 - np.cos(tth))) ** (-float(n))


def compton_terms(q, formula: str, energy_keV: float = DEFAULT_ENERGY_KEV, *,
                  n: int = 2, eta: float = 1.0) -> dict[str, np.ndarray]:
    """
    Per-atom (atomic-fraction-weighted) scattering terms on the Q grid:
    f2 = <f^2>, f_sq = <f>^2, S = sum c_j S_j, BD, C = eta*BD*S, k = f2/(f2+C).
    """
    _need_xraylib()
    if n not in (2, 3):
        raise ComptonError(f"Breit-Dirac exponent must be 2 or 3 (got {n})")
    if eta is None or np.any(np.asarray(eta, dtype=float) < 0):
        raise ComptonError(f"detector efficiency eta must be >= 0 (got {eta})")
    q = np.atleast_1d(np.asarray(q, dtype=float))
    s = q / (4 * np.pi)
    frac = atomic_fractions(formula)
    f_mean = np.zeros_like(q)
    f2 = np.zeros_like(q)
    sinc = np.zeros_like(q)
    for el, c in frac.items():
        z = xraylib.SymbolToAtomicNumber(el)
        # xraylib's scalar calls; s = 0 is valid for both (f = Z, S = 0).
        fj = np.array([xraylib.FF_Rayl(z, float(si)) for si in s])
        sj = np.array([xraylib.SF_Compt(z, float(si)) if si > 0 else 0.0 for si in s])
        f_mean += c * fj
        f2 += c * fj ** 2
        sinc += c * sj
    bd = breit_dirac(q, energy_keV, n)
    C = eta * bd * sinc
    return {"q": q, "f2": f2, "f_sq": f_mean ** 2, "S": sinc, "BD": bd, "C": C,
            "k": f2 / (f2 + C)}


# Detector sensors offered for eta (density in g/cm³).
SENSORS = {"CdTe": 5.85, "Si": 2.329, "GaAs": 5.3176}
# Presets fill the sensor, thickness and Breit-Dirac n; every field stays editable.
DETECTOR_PRESETS = {
    # threshold from the raw Pilatus TIFF headers (Threshold_setting, all 748 images)
    "28-ID-1 Pilatus3 X CdTe 2M": {"sensor": "CdTe", "thickness_mm": 1.0, "n": 2,
                                   "threshold_eV": 37000},
}


def compton_energy(q, energy_keV: float) -> np.ndarray:
    """Energy (keV) of photons Compton-scattered to the 2theta of Q."""
    tth = two_theta(q, energy_keV)
    return energy_keV / (1 + (energy_keV / ELECTRON_REST_KEV) * (1 - np.cos(tth)))


def threshold_note(q_max, energy_keV, threshold_eV):
    """One line comparing the detector threshold with the lowest Compton energy (at q_max)."""
    if threshold_eV in (None, ""):
        return ""
    thr = float(threshold_eV) / 1000
    e_c = float(np.atleast_1d(compton_energy([q_max], energy_keV))[0])
    if thr < e_c:
        return (f"Threshold {thr:g} keV < Compton energy at Qmax ({e_c:.2f} keV): "
                "all elastic and Compton photons are counted.")
    return (f"Threshold {thr:g} keV ≥ Compton energy at Qmax ({e_c:.2f} keV): "
            "the threshold cuts Compton photons, which this model does not handle.")


def _sensor_set(material, thickness_mm) -> bool:
    return bool(material) and thickness_mm not in (None, "") and float(thickness_mm) > 0


def sensor_efficiency(energy_keV, material: str, thickness_mm: float,
                      two_theta_rad=0.0) -> np.ndarray:
    """
    eps(E, 2θ) = 1 - exp(-(mu/rho)_photo(E) rho t / cos 2θ): the photoelectric
    absorbed fraction for a ray hitting a flat sensor that faces the sample
    (detector normal along the beam, so the incidence angle is 2θ).
    energy_keV and two_theta_rad broadcast against each other.
    """
    _need_xraylib()
    if material not in SENSORS:
        raise ComptonError(f"unknown sensor material '{material}'")
    if thickness_mm is None or thickness_mm <= 0:
        raise ComptonError(f"sensor thickness must be > 0 mm (got {thickness_mm})")
    e = np.asarray(energy_keV, dtype=float)
    tth = np.asarray(two_theta_rad, dtype=float)
    e, tth = np.broadcast_arrays(np.atleast_1d(e), np.atleast_1d(tth))
    mu_rho = np.array([xraylib.CS_Photo_CP(material, float(x)) for x in e.ravel()])
    path = SENSORS[material] * thickness_mm / 10.0 / np.cos(tth.ravel())
    return (1 - np.exp(-mu_rho * path)).reshape(e.shape)


def oblique_factor(q, energy_keV: float, material: str | None, thickness_mm):
    """
    eps(E, 2θ) / eps(E, 0): how much more of the elastic beam a sensor absorbs
    at 2θ than at normal incidence. The explicit mode divides the data by it.
    1.0 when material or thickness is blank.
    """
    if not _sensor_set(material, thickness_mm):
        return 1.0
    q = np.atleast_1d(np.asarray(q, dtype=float))
    tth = two_theta(q, energy_keV)
    out = np.full_like(q, np.nan)
    ok = np.isfinite(tth)
    t = float(thickness_mm)
    eps0 = float(sensor_efficiency(energy_keV, material, t)[0])
    out[ok] = sensor_efficiency(energy_keV, material, t, tth[ok]) / eps0
    return out


def detector_eta(q, energy_keV: float, material: str | None, thickness_mm):
    """
    eta(Q) = eps(E', 2θ) / eps(E, 2θ): how much better (or worse) the sensor
    detects the Compton-shifted photons than the elastic ones at the same
    angle. Only this ratio changes C relative to <f^2>; the angle itself is
    handled by oblique_factor(). 1.0 when material or thickness is blank.
    """
    if not _sensor_set(material, thickness_mm):
        return 1.0
    q = np.atleast_1d(np.asarray(q, dtype=float))
    tth = two_theta(q, energy_keV)
    e_c = compton_energy(q, energy_keV)
    eta = np.full_like(q, np.nan)
    ok = np.isfinite(e_c) & np.isfinite(tth)
    t = float(thickness_mm)
    eta[ok] = (sensor_efficiency(e_c[ok], material, t, tth[ok])
               / sensor_efficiency(energy_keV, material, t, tth[ok]))
    return eta


def fit_scale(q, target, model, q_lo: float, q_hi: float) -> float:
    """
    Least-squares a minimizing sum (a*model - target)^2 over q_lo <= Q <= q_hi:
    a = sum(model*target) / sum(model^2). Raises ComptonError on an empty window.
    """
    q = np.asarray(q, dtype=float)
    t = np.asarray(target, dtype=float)
    m = np.asarray(model, dtype=float)
    sel = (q >= q_lo) & (q <= q_hi) & np.isfinite(t) & np.isfinite(m)
    if sel.sum() < 2:
        raise ComptonError(f"no data to fit in Q {q_lo:g}–{q_hi:g} Å⁻¹")
    den = float(np.sum(m[sel] ** 2))
    if den <= 0:
        raise ComptonError("model is zero in the fit window")
    return float(np.sum(m[sel] * t[sel]) / den)


def fit_scale_offset(q, target, model, q_lo: float, q_hi: float) -> tuple[float, float]:
    """
    Least-squares (a, c) minimizing sum (a*model + c - target)^2 over
    q_lo <= Q <= q_hi: a scale plus a flat offset. Raises ComptonError on an
    empty or degenerate window.
    """
    q = np.asarray(q, dtype=float)
    t = np.asarray(target, dtype=float)
    m = np.asarray(model, dtype=float)
    sel = (q >= q_lo) & (q <= q_hi) & np.isfinite(t) & np.isfinite(m)
    if sel.sum() < 3 or np.ptp(m[sel]) <= 0:
        raise ComptonError(f"cannot fit a scale and a flat term in Q {q_lo:g}–{q_hi:g} Å⁻¹")
    a, c = np.linalg.lstsq(np.column_stack([m[sel], np.ones(sel.sum())]), t[sel], rcond=None)[0]
    return float(a), float(c)


_FLUOR_LINES = (("Kα1", "KA1_LINE"), ("Kα2", "KA2_LINE"), ("Kβ1", "KB1_LINE"),
                ("Kβ3", "KB3_LINE"), ("Kβ2", "KB2_LINE"),
                ("Lα1", "LA1_LINE"), ("Lβ1", "LB1_LINE"))
FLUOR_WINDOW_KEV = 3.0


def fluorescence_lines(formula: str, energy_keV: float, threshold_eV,
                       window_keV: float = FLUOR_WINDOW_KEV) -> list[dict]:
    """
    Fluorescence lines of the composition's elements that the beam can excite
    (edge below energy_keV), each tagged against the detector threshold:
    'partly counted' within ±window_keV of it, 'counted' above, 'rejected' below.
    xraylib LineEnergy / EdgeEnergy. Empty when the threshold is unknown.
    """
    _need_xraylib()
    if threshold_eV in (None, ""):
        return []
    thr = float(threshold_eV) / 1000
    out = []
    for el in parse_composition(formula):
        z = xraylib.SymbolToAtomicNumber(el)
        for label, const in _FLUOR_LINES:
            shell = xraylib.K_SHELL if label.startswith("K") else xraylib.L3_SHELL
            try:
                e_line = xraylib.LineEnergy(z, getattr(xraylib, const))
                edge = xraylib.EdgeEnergy(z, shell)
            except ValueError:
                continue
            if e_line <= 0 or edge >= energy_keV:
                continue
            status = ("partly counted" if abs(e_line - thr) <= window_keV
                      else "counted" if e_line > thr else "rejected")
            out.append({"element": el, "line": label, "energy_keV": float(e_line),
                        "status": status})
    return out


def fluorescence_note(formula: str, energy_keV: float, threshold_eV) -> str:
    """One line listing fluorescence lines within ±3 keV of (or above) the threshold."""
    lines = fluorescence_lines(formula, energy_keV, threshold_eV)
    if threshold_eV in (None, ""):
        return ""
    parts = []
    for status in ("partly counted", "counted"):
        sel = [f"{l['element']} {l['line']} {l['energy_keV']:.2f}" for l in lines
               if l["status"] == status]
        if sel:
            parts.append(f"{status}: " + ", ".join(sel) + " keV")
    if not parts:
        return (f"Fluorescence: no line of the composition within ±{FLUOR_WINDOW_KEV:g} keV "
                "of the threshold or above it (all rejected).")
    return (f"Fluorescence vs threshold {float(threshold_eV) / 1000:g} keV "
            f"(±{FLUOR_WINDOW_KEV:g} keV = partly counted): " + "; ".join(parts) + ".")


def cfg_lines(*, energy_keV: float, n: int, sensor: str | None = None, thickness_mm=None,
              polarization_factor=None, threshold_eV=None,
              source: str = "xraylib") -> list[str]:
    """
    'key = value' lines recording the Compton settings in an output .cfg:
    energy, Breit-Dirac exponent n, the detector sensor (eta and the
    oblique-incidence factor both follow from it), the detector energy
    threshold (recorded only; it is not modeled), the atomic-data
    source, and the polarization factor integration already applied (never
    re-applied here). Used only by the explicit mode's outputs.
    """
    version = getattr(xraylib, "__version__", "?") if HAS_XRAYLIB else "missing"
    pol = "none" if polarization_factor is None else f"{polarization_factor:g}"
    return [
        f"compton_energy_keV = {energy_keV:.6g}",
        f"compton_breit_dirac_n = {int(n)}",
        *([f"detector_sensor = {sensor} {float(thickness_mm):g} mm",
           "detector_eps = 1 - exp(-mu_photo rho t / cos2theta) (xraylib CS_Photo_CP)",
           "detector_eta = eps(E',2theta) / eps(E,2theta)",
           "detector_oblique_correction = data / (eps(E,2theta) / eps(E,0))"]
          if _sensor_set(sensor, thickness_mm) else
          ["detector_sensor = none", "detector_eta = 1",
           "detector_oblique_correction = none"]),
        "detector_threshold_eV = " + ("unknown" if threshold_eV in (None, "")
                                      else f"{float(threshold_eV):g} (recorded, not modeled)"),
        f"compton_tables = {source} {version} (FF_Rayl, SF_Compt)",
        f"integration_polarization_factor = {pol}",
    ]


def formula_f_squared(q, formula: str) -> np.ndarray:
    """
    N<f>^2(Q) = (sum_j n_j f_j(Q))^2 / N for the formula as written (N = sum n_j):
    the coherent weight of one formula unit (one sulfonate when S1). Its ratio
    between two samples puts their Faber-Ziman G(r) on a per-formula-unit scale.
    """
    _need_xraylib()
    q = np.atleast_1d(np.asarray(q, dtype=float))
    s = q / (4 * np.pi)
    counts = parse_composition(formula)
    f_sum = np.zeros_like(q)
    for el, n in counts.items():
        z = xraylib.SymbolToAtomicNumber(el)
        f_sum += n * np.array([xraylib.FF_Rayl(z, float(si)) for si in s])
    return f_sum ** 2 / sum(counts.values())


def k_factor(q, formula: str, energy_keV: float = DEFAULT_ENERGY_KEV, *,
             n: int = 2, eta: float = 1.0) -> np.ndarray:
    """k(Q) = <f^2> / (<f^2> + C): the coherent share of the total per-atom scattering."""
    return compton_terms(q, formula, energy_keV, n=n, eta=eta)["k"]
