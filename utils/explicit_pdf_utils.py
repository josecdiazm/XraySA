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
