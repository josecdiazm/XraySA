"""
Dash callbacks for the Corrections card of the PDF Reduction tab: Compton
diagnostics (k(Q), Compton share at qmax), what the .chi headers and
beamline metadata say about the sample and background, and the settings of
the Explicit Compton mode. In PDFgetX3 mode nothing here changes the
reduction or the saved files.

update_reduction and save_reduction in callbacks_pdf.py draw the α·(⟨f²⟩ + C)
overlay through compton_overlay() and run the explicit mode through
run_explicit() below.
"""

from __future__ import annotations

import io
import os

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, callback, html, no_update
from dash.exceptions import PreventUpdate

from callbacks._shared import register_folder_browse_callback
from utils import chi_meta_utils as cm
from utils import compton_utils as cu
from utils import explicit_pdf_utils as ep
from utils.pdf_utils import HAS_PDFGETX

_K_COLOR = "#6f42c1"
ENERGY_MISMATCH = 1e-3      # relative difference between the box and the header


def _on(value):
    return bool(value and "on" in value)


def _q_to_A(x, dataformat):
    x = np.asarray(x, dtype=float)
    return x / 10.0 if dataformat == "Qnm" else x


def _eta(q, energy, sensor, mm):
    return cu.detector_eta(q, energy, sensor, mm)


def _terms(q, composition, energy, n, sensor, mm):
    q = np.atleast_1d(np.asarray(q, dtype=float))
    return cu.compton_terms(q, composition, float(energy), n=int(n or 2),
                            eta=_eta(q, float(energy), sensor, mm))


def compton_overlay(fig, q_data, iq, *, dataformat, composition, energy, n, sensor, mm,
                    fit_lo, qmax, flat_term=False):
    """
    Add α·(⟨f²⟩ + C) and α·C to the I(Q) figure, α fitted by least squares to
    sample − background over fit_lo ≤ Q ≤ qmax (Å⁻¹). With flat_term, the fit
    is α·(⟨f²⟩ + C + b), b a constant in ⟨f²⟩ units, and the note gives
    b/(⟨f²⟩ + C) at qmax. Returns a status note.
    """
    q_A = _q_to_A(q_data, dataformat)
    t = _terms(q_A, composition, energy, n, sensor, mm)
    # With a sensor set, the model is drawn in the measured frame: multiplied by
    # the oblique-incidence factor eps(E,2θ)/eps(E,0) the explicit mode divides out.
    obl = cu.oblique_factor(q_A, float(energy), sensor, mm)
    model = (t["f2"] + t["C"]) * obl
    t = {**t, "C": t["C"] * obl}
    lo, hi = float(fit_lo), float(qmax)
    if not lo < hi:
        raise cu.ComptonError(f"α fit window needs Q from < qmax (got {lo:g}–{hi:g})")
    flat_txt = ""
    if flat_term:
        alpha, c = cu.fit_scale_offset(q_A, iq, model, lo, hi)
        flat_b = c / alpha
        ref = float(np.interp(hi, q_A, model))
        flat_txt = f", flat b = {flat_b:.4g} ({flat_b / ref * 100:+.2f} % of ⟨f²⟩ + C at qmax)"
        fig.add_scatter(x=q_data, y=alpha * model + c,
                        name=f"α·(⟨f²⟩ + C + b), α = {alpha:.4g}, b = {flat_b:.4g}",
                        mode="lines", line=dict(color="#d62728", width=1.2, dash="dash"))
    else:
        alpha = cu.fit_scale(q_A, iq, model, lo, hi)
        fig.add_scatter(x=q_data, y=alpha * model, name=f"α·(⟨f²⟩ + C), α = {alpha:.4g}",
                        mode="lines", line=dict(color="#d62728", width=1.2, dash="dash"))
    fig.add_scatter(x=q_data, y=alpha * t["C"], name="α·C (Compton)",
                    mode="lines", line=dict(color="#d62728", width=1, dash="dot"))
    x_lo = lo * 10.0 if dataformat == "Qnm" else lo
    x_hi = hi * 10.0 if dataformat == "Qnm" else hi
    fig.add_vrect(x0=x_lo, x1=x_hi, fillcolor="#d62728", opacity=0.06, line_width=0)
    return f"α = {alpha:.4g} (fit over Q {lo:g}–{hi:g} Å⁻¹){flat_txt}"


def load_xy(text: str):
    """(x, y) from an uploaded .chi text: '#' header lines, then 2+ columns."""
    data = np.loadtxt(io.StringIO(text), comments="#", usecols=(0, 1))
    return data[:, 0], data[:, 1]


def explicit_polarization(sample, opted_in) -> bool:
    """Apply ½(1+cos²2θ) here only on opt-in AND when integration applied none."""
    if not (_on(opted_in) and sample):
        return False
    return not cm.polarization(cm.parse_header(sample["text"]))["applied"]


def run_explicit(sample, background, composition, dataformat, params, cx) -> dict:
    """
    The Explicit Compton reduction for the tab's current state. params are
    the Parameters fields (qmin, qmax, qmaxinst, rpoly, rmin, rmax, rstep,
    bgscale); cx holds the Corrections card's settings. Exposure
    normalization is used when the metadata folder gives both exposures.
    Returns explicit_reduce's result plus "integration" for the cfg.
    """
    if not (composition or "").strip():
        raise cu.ComptonError("enter a composition")
    q, Is = load_xy(sample["text"])
    q = _q_to_A(q, dataformat)
    Ib = None
    if background:
        qb, yb = load_xy(background["text"])
        Ib = np.interp(q, _q_to_A(qb, dataformat), yb)
    exp_s = exp_b = None
    if cx.get("meta_folder"):
        hs = cm.parse_header(sample["text"])
        exp_s = cm.exposures(cm.sources_or_self(hs, sample["name"]), cx["meta_folder"])["norm"]
        if background:
            hb = cm.parse_header(background["text"])
            exp_b = cm.exposures(cm.sources_or_self(hb, background["name"]),
                                 cx["meta_folder"])["norm"]
    res = ep.explicit_reduce(
        q, Is, composition.strip(), I_bg=Ib,
        energy_keV=float(cx["energy"]), n=int(cx.get("n") or 2),
        sensor=cx.get("sensor"), sensor_mm=cx.get("mm"), threshold_eV=cx.get("threshold"),
        density=float(cx["density"]), thickness_mm=float(cx["thickness"]),
        bgscale=None if _on(cx.get("bg_t")) else float(params["bgscale"]),
        fit_lo=float(cx["fit_lo"]),
        qmin=float(params["qmin"]), qmax=float(params["qmax"]),
        qmaxinst=float(params["qmaxinst"]), rpoly=params.get("rpoly"),
        rmin=float(params["rmin"]), rmax=float(params["rmax"]), rstep=float(params["rstep"]),
        exposure_sample=exp_s, exposure_bg=exp_b,
        apply_polarization=explicit_polarization(sample, cx.get("pol")),
        flat_term=_on(cx.get("flat")))
    pol = cm.polarization(cm.parse_header(sample["text"]))
    res["integration"] = {"polarization_factor": pol["factor"]}
    return res


def _k_figure(q, k, qmax, uirev):
    fig = go.Figure()
    fig.add_scatter(x=q, y=k, mode="lines", line=dict(color=_K_COLOR, width=1.5),
                    name="k(Q)", showlegend=False)
    fig.add_vline(x=qmax, line=dict(color="#888", width=1, dash="dash"),
                  annotation_text="qmax", annotation_position="top",
                  annotation_font=dict(size=9, color="#888"))
    fig.update_layout(xaxis_title="Q (Å⁻¹)", yaxis_title="k = ⟨f²⟩/(⟨f²⟩+C)",
                      yaxis_range=[0, 1.02], template="plotly_white", uirevision=uirev,
                      margin=dict(l=55, r=10, t=20, b=40), font=dict(size=10))
    return fig


def _blank(message):
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=11, color="#6c757d"))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, template="plotly_white",
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def file_report(label, store, energy, passes_folder, meta_folder) -> tuple[list[str], float | None]:
    """Diagnostic lines for one .chi, and its exposure norm (s) or None."""
    h = cm.parse_header(store["text"])
    lines = [f"{label}: {store['name']}"]
    e = cm.energy_keV(h)
    if e is None:
        lines.append("  energy: no wavelength_A in header")
    else:
        note = ""
        if energy and abs(float(energy) / e - 1) > ENERGY_MISMATCH:
            note = f"  ⚠ differs from the {float(energy):g} keV in the box"
        lines.append(f"  energy: {e:.3f} keV (wavelength_A = {h['wavelength_A']}){note}")
    pol = cm.polarization(h)
    lines.append(("  ✔ " if pol["applied"] else "  ⚠ ") + pol["message"]
                 + ("" if pol["applied"] else
                    f"; the explicit mode will offer {cm.POLARIZATION_DEFAULT:g} (opt-in)"))

    sources = cm.sources_or_self(h, store["name"])
    scales = cm.pass_scales(h)
    if scales:
        ratios = cm.pass_ratios(h, passes_folder)
        profiles = {p["pass"]: p for p in ratios["profiles"]}
        for s in scales:
            flag = (f"  ⚠ |ratio − 1| > {cm.PASS_SCALE_WARN:g}" if s["warn"] else "")
            shape = (cm.describe_ratio(profiles[s["pass"]]) if s["pass"] in profiles
                     else "shape: set the passes folder" if not passes_folder
                     else "shape: passes not found")
            lines.append(f"  pass {s['pass']}/1 = {s['scale']:.4f}{flag}; {shape} (info only)")
        if ratios["missing"]:
            lines.append("  not found: " + ", ".join(ratios["missing"]))
    elif len(sources) == 1:
        lines.append("  single pass (no pass ratio)")

    ex = cm.exposures(sources, meta_folder)
    if meta_folder:
        for p in ex["passes"]:
            if p["counts_time"] is None:
                lines.append(f"  exposure: no .yaml for {p['name']} (uid {p['uid']})")
            else:
                ring = (f" at {p['ring_current']:.1f} mA" if p["ring_current"] is not None
                        else "")
                lines.append(f"  exposure: {p['exposure']:g} s × {p['frames']:g} frame(s)"
                             f"{ring}  [{p['uid']}]")
    return lines, ex["norm"]


def diagnostics(sample, background, energy, passes_folder, meta_folder) -> str:
    lines, s_norm = file_report("Sample", sample, energy, passes_folder, meta_folder)
    b_norm = None
    if background:
        b_lines, b_norm = file_report("Background", background, energy, passes_folder,
                                      meta_folder)
        lines += [""] + b_lines
    if background:
        lines.append("")
        if s_norm and b_norm:
            lines.append(f"Sample/blank exposure ratio = {s_norm / b_norm:.4f} "
                         f"({s_norm:g} s / {b_norm:g} s)")
        else:
            lines.append("⚠ Exposure unknown: bgscale assumes equal sample and blank "
                         "exposure (set the beamline metadata folder to check).")
    return "\n".join(lines)


# The card is part of the reduction layout, which exists only with pdfgetx.
if HAS_PDFGETX:
    register_folder_browse_callback("pdf-cx-passes-folder")
    register_folder_browse_callback("pdf-cx-meta-folder")


    @callback(
        Output("pdf-cx-sensor", "value"),
        Output("pdf-cx-sensor-mm", "value"),
        Output("pdf-cx-n", "value"),
        Output("pdf-cx-threshold", "value"),
        Input("pdf-cx-preset", "value"),
        prevent_initial_call=True,
    )
    def apply_preset(name):
        """Fill the fields from a preset; they stay editable. Clearing it changes nothing."""
        preset = cu.DETECTOR_PRESETS.get(name)
        if not preset:
            raise PreventUpdate
        return (preset["sensor"], preset["thickness_mm"], preset["n"],
                preset.get("threshold_eV"))

    @callback(
        Output("pdf-cx-energy", "value"),
        Output("pdf-cx-energy-note", "children"),
        Input("pdf-sample-store", "data"),
        prevent_initial_call=True,
    )
    def prefill_energy(sample):
        if not sample:
            raise PreventUpdate
        e = cm.energy_keV(cm.parse_header(sample["text"]))
        if e is None:
            return no_update, "No wavelength_A in the sample header: set the energy by hand."
        return round(e, 4), f"From the sample header (wavelength_A → {e:.4f} keV)."


    @callback(
        Output("pdf-cx-k-graph", "figure"),
        Output("pdf-cx-readout", "children"),
        Output("pdf-cx-diag", "children"),
        Input("pdf-sample-store", "data"),
        Input("pdf-bg-store", "data"),
        Input("pdf-composition", "value"),
        Input("pdf-cx-energy", "value"),
        Input("pdf-cx-n", "value"),
        Input("pdf-cx-sensor", "value"),
        Input("pdf-cx-sensor-mm", "value"),
        Input("pdf-qmax", "value"),
        Input("pdf-cx-passes-folder", "value"),
        Input("pdf-cx-meta-folder", "value"),
        Input("pdf-cx-threshold", "value"),
    )
    def update_diagnostics(sample, background, composition, energy, n, sensor, mm, qmax,
                           passes_folder, meta_folder, threshold_eV=None):
        if not cu.HAS_XRAYLIB:
            return _blank(""), "", ""
        diag = ""
        if sample:
            try:
                diag = diagnostics(sample, background, energy, passes_folder, meta_folder)
            except (OSError, ValueError) as exc:
                diag = f"✘ diagnostics: {exc}"
        if not (composition or "").strip():
            return _blank("Enter a composition"), "", diag
        try:
            qmax = float(qmax)
            q = np.linspace(0.0, max(qmax, 1.0) * 1.05, 400)
            t = _terms(q, composition, energy, n, sensor, mm)
            tq = _terms([qmax], composition, energy, n, sensor, mm)
        except (cu.ComptonError, TypeError, ValueError) as exc:
            return _blank(str(exc)), f"✘ {exc}", diag
        k = float(tq["k"][0])
        eta_txt = ""
        if sensor and mm:
            eta_txt = (f", η = {float(np.atleast_1d(_eta([qmax], float(energy), sensor, mm))[0]):.4f}"
                   f", oblique ε(2θ)/ε(0) = "
                   f"{float(np.atleast_1d(cu.oblique_factor([qmax], float(energy), sensor, mm))[0]):.4f}")
        readout = (f"Compton share at Qmax ({qmax:g} Å⁻¹): {(1 - k) * 100:.1f} % "
                   f"(k = {k:.3f}{eta_txt})")
        notes = [cu.threshold_note(qmax, float(energy), threshold_eV),
                 cu.fluorescence_note(composition, float(energy), threshold_eV)]
        notes = [x for x in notes if x]
        if notes:
            readout = html.Div([html.Div(readout)] + [
                html.Div(x, style={"fontWeight": 400, "fontSize": "0.85rem"}) for x in notes])
        uirev = (sample or {}).get("name", "k")
        return _k_figure(q, t["k"], qmax, uirev), readout, diag


if HAS_PDFGETX:

    @callback(
        Output("pdf-cx-explicit-box", "style"),
        Input("pdf-cx-mode", "value"),
    )
    def toggle_explicit_box(mode):
        return {} if mode == "explicit" and cu.HAS_XRAYLIB else {"display": "none"}

    @callback(
        Output("pdf-cx-density", "value"),
        Output("pdf-cx-thickness", "value"),
        Input("pdf-sample-store", "data"),
        prevent_initial_call=True,
    )
    def reset_density_thickness(sample):
        """ρ and t belong to one sample: back to the defaults on every new load
        (the values used are recorded in each _cx.cfg)."""
        if not sample:
            raise PreventUpdate
        return ep.DEFAULT_DENSITY, ep.DEFAULT_THICKNESS_MM

    @callback(
        Output("pdf-cx-trans", "children"),
        Input("pdf-composition", "value"),
        Input("pdf-cx-energy", "value"),
        Input("pdf-cx-density", "value"),
        Input("pdf-cx-thickness", "value"),
    )
    def transmission_readout(composition, energy, density, thickness):
        if not cu.HAS_XRAYLIB or not (composition or "").strip():
            return ""
        try:
            tr = ep.transmission(composition.strip(), float(energy), float(density),
                                 float(thickness))
        except (cu.ComptonError, TypeError, ValueError) as exc:
            return f"✘ {exc}"
        return (f"μ/ρ = {tr['mu_rho']:.4g} cm²/g, μt = {tr['mu_t']:.4g}, "
                f"T = {tr['T']:.4f}")

    @callback(
        Output("pdf-cx-pol", "options"),
        Output("pdf-cx-pol", "value"),
        Output("pdf-cx-pol-note", "children"),
        Input("pdf-sample-store", "data"),
    )
    def polarization_option(sample):
        label = " Apply polarization ½(1 + cos²2θ) here"
        if not sample:
            return ([{"label": label, "value": "on", "disabled": True}], [],
                    "Load a sample to check its header.")
        pol = cm.polarization(cm.parse_header(sample["text"]))
        if pol["applied"]:
            return ([{"label": label, "value": "on", "disabled": True}], [],
                    f"Integration applied polarization {pol['factor']:g}: never re-applied.")
        return ([{"label": label, "value": "on", "disabled": False}], [],
                pol["message"] + f". Opt in to correct here: for the beamline's "
                f"{cm.POLARIZATION_DEFAULT:g} over a full azimuthal average the factor drops "
                "out and the correction is ½(1 + cos²2θ).")

    @callback(
        Output("pdf-rpoly-porder", "children"),
        Input("pdf-sample-store", "data"),
        Input("pdf-dataformat", "value"),
        Input("pdf-rpoly", "value"),
        Input("pdf-qmin", "value"),
        Input("pdf-qmaxinst", "value"),
    )
    def porder_readout(sample, dataformat, rpoly, qmin, qmaxinst):
        if not sample or rpoly in (None, "") or float(rpoly) <= 0:
            return ""
        try:
            q = _q_to_A(load_xy(sample["text"])[0], dataformat)
            grid = ep.regular_grid(q, float(qmin), min(float(qmaxinst), float(q[-1])))
        except (ValueError, TypeError, cu.ComptonError):
            return ""
        return (f"porder = {ep.rpoly_porder(grid, float(rpoly)):.3f} "
                f"(rpoly·(Q range qmin–qmaxinst)/π; both modes)")
