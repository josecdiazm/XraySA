"""
Dash callbacks for the PDF Reduction tab (diffpy.pdfgetx / PDFgetX3).

Every plot update reruns the full reduction from the uploaded texts
(milliseconds for a few thousand points), and Save reruns it once more
with an output folder, so what is written is exactly what is shown. rmin and
rmax only set the G(r) plot's r range; the reduction always runs from r = 0
to max(30 Å, rmax) (_r_split), so saved .gr files keep that whole range.
"""

from __future__ import annotations

import base64
import os

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate

from callbacks._shared import register_folder_browse_callback, error_figure
from tabs.tab_pdf import FIELD_PARAMS, SLIDER_PARAMS
from utils.pdf_utils import (
    DATAFORMATS, DEFAULTS, HAS_PDFGETX, PDFReductionError, inspect_chi, reduce_pdf,
)
from utils.compton_utils import HAS_XRAYLIB, ComptonError

_PARAM_KEYS = [p[0] for p in SLIDER_PARAMS] + FIELD_PARAMS
# Corrections-card settings that only the Explicit Compton mode reads.
_CX_EXPLICIT_IDS = ["pdf-cx-mode", "pdf-cx-density", "pdf-cx-thickness", "pdf-cx-bg-t",
                    "pdf-cx-pol", "pdf-cx-threshold", "pdf-cx-meta-folder"]


def _cx_settings(explicit, fit_lo, energy, n, sensor, mm, flat) -> dict:
    mode, density, thickness, bg_t, pol, threshold, meta = explicit
    return {"mode": mode, "density": density, "thickness": thickness, "bg_t": bg_t,
            "pol": pol, "threshold": threshold, "meta_folder": meta, "fit_lo": fit_lo,
            "energy": energy, "n": n, "sensor": sensor, "mm": mm, "flat": flat}


def _r_split(params):
    """
    (params for the reduction, G(r) plot range). rmin and rmax only set the
    G(r) plot's r range: the reduction, and so every saved .gr, always runs
    from r = 0 to max(30 Å, rmax). They change no G value, only the grid's
    ends, so the plot shows exactly the saved values.
    """
    try:
        lo, hi = float(params["rmin"]), float(params["rmax"])
    except (TypeError, ValueError):
        raise PDFReductionError("rmin and rmax must be numbers") from None
    if not lo < hi:
        raise PDFReductionError(f"need rmin < rmax (got {lo:g}–{hi:g} Å)")
    full = dict(params, rmin=0.0, rmax=max(float(DEFAULTS["rmax"]), hi))
    return full, (lo, hi)


def _gr_figure(x, y, uirev, r_range):
    """G(r) plot of the points inside r_range, so the y axis fits that range."""
    lo, hi = r_range
    sel = (x >= lo) & (x <= hi)
    fig = _figure("r (Å)", "G(r) (Å⁻²)", uirev)
    fig.add_scatter(x=x[sel], y=y[sel], mode="lines", name="G(r)", showlegend=False,
                    line=dict(color=_COLORS["curve"], width=2))
    fig.add_hline(y=0, line=dict(color="#aaa", width=1, dash="dot"))
    # Own uirevision: zoom is kept while other settings change, a new r range resets it.
    fig.update_xaxes(range=[lo, hi], uirevision=f"{lo:g}-{hi:g}")
    fig.update_yaxes(uirevision=f"{lo:g}-{hi:g}")
    return fig


def _explicit_view(sample, background, composition, dataformat, params, cx, r_range):
    """The four plots and status line for the Explicit Compton mode."""
    from callbacks.callbacks_pdf_corrections import run_explicit
    try:
        res = run_explicit(sample, background, composition, dataformat, params, cx)
    except (ComptonError, TypeError, ValueError, OSError) as exc:
        err = error_figure(str(exc))
        return err, err, err, err, f"✘ explicit Compton: {exc}"
    info = res["info"]
    uirev = sample["name"]
    qi, iq = res["iq"]
    qm, model = res["model"]
    fig_iq = _figure("Q (Å⁻¹)", "α·I_c (e.u. per atom)", uirev)
    fig_iq.add_scatter(x=qi, y=iq, name="α·I_c (sample, corrected)", mode="lines",
                       line=dict(color=_COLORS["sub"], width=2))
    fig_iq.add_scatter(x=qm, y=model + info["flat_b"], name="⟨f²⟩ + C" +
                       (" + b" if info["flat_term"] else ""), mode="lines",
                       line=dict(color="#d62728", width=1.2, dash="dash"))
    fig_iq.add_vrect(x0=info["fit_lo"], x1=info["fit_hi"], fillcolor="#d62728", opacity=0.06,
                     line_width=0)
    _vline(fig_iq, info["qmin"], "qmin")
    _vline(fig_iq, info["qmax"], "qmax")
    figs = [fig_iq]
    for key, ylabel, base in (("sq", "S(Q)", 1), ("fq", "F(Q) (Å⁻¹)", 0)):
        fig = _figure("Q (Å⁻¹)", ylabel, uirev)
        x, y = res[key]
        fig.add_scatter(x=x, y=y, mode="lines", name=ylabel, showlegend=False,
                        line=dict(color=_COLORS["curve"], width=2))
        fig.add_hline(y=base, line=dict(color="#aaa", width=1, dash="dot"))
        figs.append(fig)
    figs.append(_gr_figure(*res["gr"], uirev, r_range))
    bg_txt = (f", background {background['name']} × {info['bgscale']:.4g}"
              + (" (= T)" if info["bgscale_is_T"] else "") if background else ", no background")
    rp = (f"rpoly {info['rpoly']:g} (porder {info['porder']:.3f})" if info["rpoly"]
          else "rpoly off")
    status = (f"✔ Explicit Compton — {sample['name']}{bg_txt}: composition {info['composition']}, "
              f"ρ {info['density']:g} g/cm³, t {info['thickness_mm']:g} mm → μt {info['mu_t']:.4g}, "
              f"T {info['T']:.4f}; α = {info['alpha']:.5g} (Q {info['fit_lo']:g}–{info['fit_hi']:g}); "
              f"Q {info['qmin']:g}–{info['qmax']:g} (inst {info['qmaxinst']:g}), {rp}"
              + ("; exposure-normalized" if info["exposure_normalized"] else "")
              + ("; polarization applied here" if info["polarization_applied_here"] else "")
              + (f"; flat b = {info['flat_b']:.4g}" if info["flat_term"] else ""))
    return (*figs, status)
_COLORS = {"raw": "#1f77b4", "bg": "#ff7f0e", "sub": "#2ca02c", "curve": "#1f77b4"}


def _decode(contents: str) -> str:
    _type, b64 = contents.split(",", 1)
    return base64.b64decode(b64).decode("utf-8", errors="replace")


def _blank(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=13, color="#6c757d"))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, template="plotly_white",
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def _figure(xlabel, ylabel, uirev):
    """Empty plot; its title is the card header around it (tab_pdf.py)."""
    fig = go.Figure()
    fig.update_layout(
        xaxis_title=xlabel, yaxis_title=ylabel, template="plotly_white",
        margin=dict(l=60, r=15, t=25, b=45), uirevision=uirev,
        legend=dict(x=0.98, y=0.98, xanchor="right", font=dict(size=10),
                    bgcolor="rgba(255,255,255,0.6)"),
    )
    return fig


def _vline(fig, x, text, dash="dash", color="#888"):
    fig.add_vline(x=x, line=dict(color=color, width=1, dash=dash),
                  annotation_text=text, annotation_position="top",
                  annotation_font=dict(size=9, color=color))


def _params(values, composition, dataformat) -> dict:
    p = dict(zip(_PARAM_KEYS, values))
    p["composition"] = composition
    p["dataformat"] = dataformat
    return p


def _reduce(sample, background, params, **kwargs):
    return reduce_pdf(
        sample["text"], sample["name"], params,
        background_text=background["text"] if background else None,
        background_name=background["name"] if background else None,
        **kwargs,
    )


if HAS_PDFGETX:
    register_folder_browse_callback("pdf-output-folder")

    # ─────────────────────────────────────────────────────────────────────
    # 1.  Uploads
    # ─────────────────────────────────────────────────────────────────────

    @callback(
        Output("pdf-sample-store", "data"),
        Output("pdf-sample-status", "children"),
        Output("pdf-output-stem", "value"),
        Output("pdf-dataformat", "value"),
        Output("pdf-qmax-slider", "max"),
        Output("pdf-qmaxinst-slider", "max"),
        Input("pdf-sample-upload", "contents"),
        State("pdf-sample-upload", "filename"),
        prevent_initial_call=True,
    )
    def load_sample(contents, filename):
        if not contents:
            raise PreventUpdate
        try:
            text = _decode(contents)
            info = inspect_chi(text)
        except (ValueError, PDFReductionError) as exc:
            return None, f"✘ {filename}: {exc}", no_update, no_update, no_update, no_update
        fmt = info["dataformat"]
        note = ""
        if fmt and fmt not in DATAFORMATS:
            note = (f" ⚠ header says {fmt}; this tab takes Q data, so export the "
                    f"integration in q (Å⁻¹ or nm⁻¹).")
            fmt = no_update
        elif fmt is None:
            fmt = no_update
        qmax_A = info["xmax"] / (10.0 if fmt == "Qnm" else 1.0)
        slider_max = round(max(qmax_A, 1.5), 2)
        status = (f"✔ {filename}: {info['n']} points, x = {info['xmin']:.3g}–"
                  f"{info['xmax']:.4g}{note}")
        return ({"name": filename, "text": text}, status,
                os.path.splitext(filename)[0], fmt, slider_max, slider_max)

    @callback(
        Output("pdf-bg-store", "data"),
        Output("pdf-bg-status", "children"),
        Output("pdf-bg-upload", "contents"),
        Input("pdf-bg-upload", "contents"),
        Input("pdf-bg-clear-btn", "n_clicks"),
        State("pdf-bg-upload", "filename"),
        prevent_initial_call=True,
    )
    def load_background(contents, _clear, filename):
        if ctx.triggered_id == "pdf-bg-clear-btn":
            return None, "", None
        if not contents:
            raise PreventUpdate
        try:
            text = _decode(contents)
            info = inspect_chi(text)
        except (ValueError, PDFReductionError) as exc:
            return None, f"✘ {filename}: {exc}", None
        return ({"name": filename, "text": text},
                f"✔ {filename}: {info['n']} points, x = {info['xmin']:.3g}–{info['xmax']:.4g}",
                None)

    # ─────────────────────────────────────────────────────────────────────
    # 2.  Slider <-> number box, one pair per live parameter
    # ─────────────────────────────────────────────────────────────────────

    def _register_sync(key):
        @callback(
            Output(f"pdf-{key}", "value"),
            Output(f"pdf-{key}-slider", "value"),
            Input(f"pdf-{key}", "value"),
            Input(f"pdf-{key}-slider", "value"),
            prevent_initial_call=True,
        )
        def sync(box, slider):
            if ctx.triggered_id == f"pdf-{key}-slider":
                return slider, no_update
            if box is None:
                raise PreventUpdate
            return no_update, box

    for _key, *_ in SLIDER_PARAMS:
        _register_sync(_key)

    # ─────────────────────────────────────────────────────────────────────
    # 3.  Live reduction and plots
    # ─────────────────────────────────────────────────────────────────────

    @callback(
        Output("pdf-iq-graph", "figure"),
        Output("pdf-sq-graph", "figure"),
        Output("pdf-fq-graph", "figure"),
        Output("pdf-gr-graph", "figure"),
        Output("pdf-status", "children"),
        Input("pdf-sample-store", "data"),
        Input("pdf-bg-store", "data"),
        Input("pdf-composition", "value"),
        Input("pdf-dataformat", "value"),
        # Corrections card: only the optional α·(⟨f²⟩ + C) overlay uses these.
        Input("pdf-cx-overlay", "value"),
        Input("pdf-cx-fit-lo", "value"),
        Input("pdf-cx-energy", "value"),
        Input("pdf-cx-n", "value"),
        Input("pdf-cx-sensor", "value"),
        Input("pdf-cx-sensor-mm", "value"),
        Input("pdf-cx-flat", "value"),
        # Explicit Compton mode only (PDFgetX3 mode ignores them):
        *[Input(i, "value") for i in _CX_EXPLICIT_IDS],
        *[Input(f"pdf-{k}", "value") for k in _PARAM_KEYS],
    )
    def update_reduction(sample, background, composition, dataformat, cx_overlay, cx_fit_lo,
                         cx_energy, cx_n, cx_sensor, cx_mm, cx_flat, *rest):
        if not sample:
            blank = _blank("Load a sample .chi")
            return blank, blank, blank, blank, ""
        explicit, values = rest[:len(_CX_EXPLICIT_IDS)], rest[len(_CX_EXPLICIT_IDS):]
        params = _params(values, composition, dataformat)
        cx = _cx_settings(explicit, cx_fit_lo, cx_energy, cx_n, cx_sensor, cx_mm, cx_flat)
        try:
            params, r_range = _r_split(params)
        except PDFReductionError as exc:
            err = error_figure(str(exc))
            return err, err, err, err, f"✘ {exc}"
        if cx["mode"] == "explicit" and HAS_XRAYLIB:
            return _explicit_view(sample, background, composition, dataformat, params, cx,
                                  r_range)
        try:
            res = _reduce(sample, background, params)
        except PDFReductionError as exc:
            err = error_figure(str(exc))
            return err, err, err, err, f"✘ {exc}"

        uirev = sample["name"]
        q_unit = "Q (nm⁻¹)" if dataformat == "Qnm" else "Q (Å⁻¹)"
        to_x = (lambda q: q * 10.0) if dataformat == "Qnm" else (lambda q: q)

        # I(Q): raw sample, scaled background, and their difference (what
        # pdfgetx normalizes), with the Q windows marked.
        fig_iq = _figure(q_unit, "Intensity (a.u.)", uirev)
        fig_iq.add_scatter(x=res["raw"][0], y=res["raw"][1], name=sample["name"],
                           mode="lines", line=dict(color=_COLORS["raw"], width=2))
        if res["background"] is not None:
            fig_iq.add_scatter(x=res["background"][0], y=res["background"][1],
                               name=f"{float(params['bgscale']):g} × {background['name']}",
                               mode="lines", line=dict(color=_COLORS["bg"], width=2))
            fig_iq.add_scatter(x=res["iq"][0], y=res["iq"][1], name="sample − background",
                               mode="lines", line=dict(color=_COLORS["sub"], width=2))
        cx_note = ""
        if HAS_XRAYLIB and cx_overlay and "on" in cx_overlay:
            from callbacks.callbacks_pdf_corrections import compton_overlay
            try:
                cx_note = "; overlay " + compton_overlay(
                    fig_iq, res["iq"][0], res["iq"][1], dataformat=dataformat,
                    composition=composition, energy=cx_energy, n=cx_n, sensor=cx_sensor,
                    mm=cx_mm, fit_lo=cx_fit_lo, qmax=params["qmax"],
                    flat_term=bool(cx_flat and "on" in cx_flat))
            except (ComptonError, TypeError, ValueError) as exc:
                cx_note = f"; ✘ overlay: {exc}"
        _vline(fig_iq, to_x(float(params["qmin"])), "qmin")
        _vline(fig_iq, to_x(float(params["qmax"])), "qmax")
        _vline(fig_iq, to_x(float(params["qmaxinst"])), "qmaxinst", dash="dot")

        fig_sq = _figure("Q (Å⁻¹)", "S(Q)", uirev)
        fig_sq.add_scatter(x=res["sq"][0], y=res["sq"][1], mode="lines", name="S(Q)",
                           line=dict(color=_COLORS["curve"], width=2), showlegend=False)
        fig_sq.add_hline(y=1, line=dict(color="#aaa", width=1, dash="dot"))
        _vline(fig_sq, float(params["qmax"]), "qmax")

        fig_fq = _figure("Q (Å⁻¹)", "F(Q) (Å⁻¹)", uirev)
        fig_fq.add_scatter(x=res["fq"][0], y=res["fq"][1], mode="lines", name="F(Q)",
                           line=dict(color=_COLORS["curve"], width=2), showlegend=False)
        fig_fq.add_hline(y=0, line=dict(color="#aaa", width=1, dash="dot"))
        _vline(fig_fq, float(params["qmax"]), "qmax")

        fig_gr = _gr_figure(np.asarray(res["gr"][0]), np.asarray(res["gr"][1]), uirev, r_range)

        bg_txt = (f", background {background['name']} × {float(params['bgscale']):g}"
                  if background else ", no background")
        status = (f"✔ {sample['name']}{bg_txt}: composition {composition}, "
                  f"Q {params['qmin']}–{params['qmax']} (inst {params['qmaxinst']}), "
                  f"rpoly {params['rpoly']}, {len(res['gr'][0])} r points{cx_note}")
        return fig_iq, fig_sq, fig_fq, fig_gr, status

    # ─────────────────────────────────────────────────────────────────────
    # 4.  Save
    # ─────────────────────────────────────────────────────────────────────

    @callback(
        Output("pdf-save-status", "children"),
        Input("pdf-save-btn", "n_clicks"),
        State("pdf-sample-store", "data"),
        State("pdf-bg-store", "data"),
        State("pdf-composition", "value"),
        State("pdf-dataformat", "value"),
        State("pdf-output-folder", "value"),
        State("pdf-output-stem", "value"),
        *[State(f"pdf-{k}", "value") for k in _PARAM_KEYS],
        # Corrections card (read only in Explicit Compton mode)
        *[State(i, "value") for i in ["pdf-cx-fit-lo", "pdf-cx-energy", "pdf-cx-n",
                                       "pdf-cx-sensor", "pdf-cx-sensor-mm", "pdf-cx-flat"]],
        *[State(i, "value") for i in _CX_EXPLICIT_IDS],
        prevent_initial_call=True,
    )
    def save_reduction(n_clicks, sample, background, composition, dataformat,
                       output_folder, stem, *rest):
        if not n_clicks:
            raise PreventUpdate
        if not sample:
            return "✘ Load a sample .chi first."
        if not output_folder:
            return "✘ Choose an output folder."
        n_p = len(_PARAM_KEYS)
        values, card, explicit = rest[:n_p], rest[n_p:n_p + 6], rest[n_p + 6:]
        cx = _cx_settings(explicit, *card)
        try:
            params, _r = _r_split(_params(values, composition, dataformat))
        except PDFReductionError as exc:
            return f"✘ {exc}"
        if cx["mode"] == "explicit" and HAS_XRAYLIB:
            return _save_explicit(sample, background, composition, dataformat, params, cx,
                                  output_folder, stem)
        try:
            res = _reduce(sample, background, params, output_dir=output_folder, stem=stem)
        except PDFReductionError as exc:
            return f"✘ {exc}"
        names = ", ".join(os.path.basename(p) for p in res["written"])
        return f"✔ Wrote {names} (G(r) r {params['rmin']:g}–{params['rmax']:g} Å)\n   to {output_folder}"


def _save_explicit(sample, background, composition, dataformat, params, cx, folder, stem):
    """Write <stem>_cx.iq/.sq/.fq/.gr and <stem>_cx.cfg; the same run as the plots."""
    from callbacks.callbacks_pdf_corrections import run_explicit
    from utils import explicit_pdf_utils as ep
    try:
        res = run_explicit(sample, background, composition, dataformat, params, cx)
        cfg = ep.format_cfg(res["info"], inputfile=sample["name"],
                            backgroundfile=background["name"] if background else None,
                            integration=res["integration"])
        stem = (stem or "").strip() or os.path.splitext(sample["name"])[0]
        written = ep.write_outputs(res, cfg, folder, os.path.basename(stem))
    except (ComptonError, TypeError, ValueError, OSError) as exc:
        return f"✘ explicit Compton: {exc}"
    names = ", ".join(os.path.basename(p) for p in written)
    return (f"✔ Wrote {names} (G(r) r {params['rmin']:g}–{params['rmax']:g} Å)\n"
            f"   to {folder}")
