"""
Dash callbacks for the "G(r) comparison" panel of the PDF Reduction tab.
Logic in utils/grcompare_utils.py; works without diffpy.pdfgetx.
"""

from __future__ import annotations

import plotly.graph_objects as go
from dash import Input, Output, State, callback, no_update
from dash.exceptions import PreventUpdate

from callbacks._shared import error_figure, register_folder_browse_callback
from utils.grcompare_utils import (
    BOND_WINDOW, GrCompareError, build_figure, classify, export, is_cx, list_gr_files,
    prepare_curves,
)

for _id in ("grc-folder", "grc-output-folder"):
    register_folder_browse_callback(_id)


def _blank(message):
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=13, color="#6c757d"))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, template="plotly_white",
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def _on(value):
    return bool(value and "on" in value)


@callback(
    Output("grc-folder-store", "data"),
    Output("grc-files", "options"),
    Output("grc-files", "value"),
    Output("grc-load-status", "children"),
    Output("grc-output-folder", "value", allow_duplicate=True),
    Input("grc-load-btn", "n_clicks"),
    State("grc-folder", "value"),
    State("grc-output-folder", "value"),
    prevent_initial_call=True,
)
def load_folder(n_clicks, folder, out_folder):
    if not n_clicks:
        raise PreventUpdate
    try:
        names = list_gr_files(folder)
    except GrCompareError as exc:
        return no_update, no_update, no_update, f"✘ {exc}", no_update
    if not names:
        return no_update, no_update, no_update, f"✘ No .gr files in {folder}", no_update
    return folder, names, [], f"✔ {len(names)} .gr file(s)", out_folder or folder


def _weight_ref(weighting, ref, files):
    if not _on(weighting):
        return None
    if not ref or ref not in (files or []):
        raise GrCompareError("choose a weighting reference among the selected _cx files")
    return ref


def _figure_and_curves(folder, files, normalize, lo, hi, offset, rmin, rmax, markers,
                       weighting=None, ref=None):
    norm = _on(normalize)
    curves, warnings = prepare_curves(folder, files, normalize=norm, window=(lo, hi),
                                      offset=offset,
                                      weight_ref=_weight_ref(weighting, ref, files))
    try:
        r_range = (float(rmin), float(rmax))
    except (TypeError, ValueError):
        raise GrCompareError("r range must be two numbers")
    if not r_range[0] < r_range[1]:
        raise GrCompareError(f"r range needs min < max (got {r_range[0]:g}–{r_range[1]:g} Å)")
    fig = build_figure(curves, normalize=norm, window=(float(lo), float(hi)), r_range=r_range,
                       markers=_on(markers), uirevision=folder)
    return fig, curves, warnings, r_range


@callback(
    Output("grc-graph", "figure"),
    Output("grc-status", "children"),
    Input("grc-files", "value"),
    Input("grc-normalize", "value"),
    Input("grc-norm-lo", "value"),
    Input("grc-norm-hi", "value"),
    Input("grc-offset", "value"),
    Input("grc-rmin", "value"),
    Input("grc-rmax", "value"),
    Input("grc-markers", "value"),
    Input("grc-weighting", "value"),
    Input("grc-weight-ref", "value"),
    State("grc-folder-store", "data"),
)
def update_plot(files, normalize, lo, hi, offset, rmin, rmax, markers, weighting, ref, folder):
    if not folder or not files:
        return _blank("Load a folder and choose .gr files"), ""
    try:
        fig, curves, warnings, _r = _figure_and_curves(folder, files, normalize, lo, hi,
                                                       offset, rmin, rmax, markers,
                                                       weighting, ref)
    except GrCompareError as exc:
        return error_figure(str(exc)), f"✘ {exc}"
    status = f"✔ {len(curves)} curve(s)"
    if _on(normalize):
        status += f", each divided by its maximum in {float(lo):g}–{float(hi):g} Å"
    if _on(weighting):
        status += f", each F(Q) weighted by N⟨f⟩²/N⟨f⟩² of {ref}"
        status += "\n" + _bond_peaks(curves, ref)
    if warnings:
        status += "\n⚠ skipped: " + "; ".join(warnings)
    return fig, status


def _bond_peaks(curves, ref):
    """Bond-peak height (max G in BOND_WINDOW) and its ratio to the reference."""
    lo, hi = BOND_WINDOW
    peaks = {}
    for c in curves:
        sel = (c["r"] >= lo) & (c["r"] <= hi)
        peaks[c["name"]] = float(c["G"][sel].max()) if sel.any() else float("nan")
    p_ref = peaks.get(ref)
    parts = [f"{c['label']} {peaks[c['name']]:.3f}"
             + (f" ({peaks[c['name']] / p_ref:.3f}× ref)" if p_ref else "") for c in curves]
    return f"Bond peak, max G in {lo:g}–{hi:g} Å: " + "; ".join(parts)


@callback(
    Output("grc-weight-ref", "options"),
    Output("grc-weight-ref", "value"),
    Input("grc-files", "value"),
    State("grc-weight-ref", "value"),
)
def weight_ref_options(files, current):
    """Reference choices: the selected _cx files; default the H form, else the first."""
    cx = [f for f in (files or []) if is_cx(f)]
    if current in cx:
        value = current
    else:
        value = next((f for f in cx if classify(f)["ion"] == "H"), cx[0] if cx else None)
    return [{"label": f, "value": f} for f in cx], value


@callback(
    Output("grc-export-status", "children"),
    Input("grc-export-btn", "n_clicks"),
    State("grc-files", "value"),
    State("grc-normalize", "value"),
    State("grc-norm-lo", "value"),
    State("grc-norm-hi", "value"),
    State("grc-offset", "value"),
    State("grc-rmin", "value"),
    State("grc-rmax", "value"),
    State("grc-markers", "value"),
    State("grc-weighting", "value"),
    State("grc-weight-ref", "value"),
    State("grc-folder-store", "data"),
    State("grc-output-folder", "value"),
    State("grc-output-stem", "value"),
    State("grc-formats", "value"),
    State("grc-overwrite", "value"),
    prevent_initial_call=True,
)
def export_plot(n_clicks, files, normalize, lo, hi, offset, rmin, rmax, markers, weighting,
                ref, folder, out_folder, stem, formats, overwrite):
    if not n_clicks:
        raise PreventUpdate
    if not folder or not files:
        return "✘ Load a folder and choose .gr files first."
    if not formats:
        return "✘ Tick at least one format."
    try:
        fig, curves, _w, r_range = _figure_and_curves(folder, files, normalize, lo, hi,
                                                      offset, rmin, rmax, markers,
                                                      weighting, ref)
        if not curves:
            return "✘ Nothing to export (every file was skipped)."
        written, skipped = export(fig, curves, out_folder, stem, formats,
                                  bool(overwrite and "overwrite" in overwrite), r_range)
    except (GrCompareError, OSError, ValueError) as exc:
        return f"✘ {exc}"
    msg = f"✔ Wrote {', '.join(written)} to {out_folder}" if written else ""
    if skipped:
        msg += ("\n" if msg else "") + (f"⚠ {', '.join(skipped)} already exist(s); tick "
                                         f"'Overwrite existing files' to replace")
    return msg
