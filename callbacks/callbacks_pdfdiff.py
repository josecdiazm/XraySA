"""
Dash callbacks for the "PDF Differences" panel of the PDF Reduction tab.
Logic in utils/pdfdiff_utils.py; works without diffpy.pdfgetx (it only
reads .gr files).
"""

from __future__ import annotations

import os

import plotly.graph_objects as go
from dash import Input, Output, State, callback, no_update
from dash.exceptions import PreventUpdate

from callbacks._shared import error_figure, register_folder_browse_callback
from utils.pdfdiff_utils import (
    MARKERS, PDFDiffError, compute_difference, file_composition, k_factor, list_gr_files,
    write_outputs,
)

for _id in ("pdfd-folder", "pdfd-output-folder"):
    register_folder_browse_callback(_id)

_R_RANGE = [0, 10]


def _blank(message):
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=13, color="#6c757d"))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, template="plotly_white",
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def _figure(ylabel, uirev):
    fig = go.Figure()
    fig.update_layout(
        xaxis=dict(title="r (Å)", range=_R_RANGE), yaxis_title=ylabel,
        template="plotly_white", margin=dict(l=70, r=15, t=25, b=45), uirevision=uirev,
        legend=dict(x=0.98, y=0.98, xanchor="right", font=dict(size=10),
                    bgcolor="rgba(255,255,255,0.6)"),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Folder and file choices
# ─────────────────────────────────────────────────────────────────────────────

@callback(
    Output("pdfd-folder-store", "data"),
    Output("pdfd-m", "options"),
    Output("pdfd-h", "options"),
    Output("pdfd-w", "options"),
    Output("pdfd-load-status", "children"),
    Output("pdfd-output-folder", "value", allow_duplicate=True),
    Input("pdfd-load-btn", "n_clicks"),
    State("pdfd-folder", "value"),
    State("pdfd-output-folder", "value"),
    prevent_initial_call=True,
)
def load_folder(n_clicks, folder, out_folder):
    if not n_clicks:
        raise PreventUpdate
    try:
        names = list_gr_files(folder)
    except PDFDiffError as exc:
        return (no_update,) * 4 + (f"✘ {exc}", no_update)
    if not names:
        return (no_update,) * 4 + (f"✘ No .gr files in {folder}", no_update)
    return (folder, names, names, names, f"✔ {len(names)} .gr file(s)",
            out_folder or folder)


def _register_composition(role):
    @callback(
        Output(f"pdfd-comp-{role}", "value"),
        Output(f"pdfd-comp-src-{role}", "children"),
        Input(f"pdfd-{role}", "value"),
        State("pdfd-folder-store", "data"),
        prevent_initial_call=True,
    )
    def fill(name, folder):
        if not name or not folder:
            return "", ""
        comp, src = file_composition(os.path.join(folder, name))
        if comp is None:
            return "", "⚠ no composition in the header or .cfg; type it in"
        return comp, f"from the {src}; edit if needed"


for _role in ("m", "h", "w"):
    _register_composition(_role)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  K values, checks, ΔG(r) and plots
# ─────────────────────────────────────────────────────────────────────────────

def _k_text(label, comp):
    if not comp:
        return ""
    try:
        return f"{label} = {k_factor(comp):.2f}"
    except PDFDiffError as exc:
        return f"✘ {exc}"


@callback(
    Output("pdfd-kg-graph", "figure"),
    Output("pdfd-water-graph", "figure"),
    Output("pdfd-diff-graph", "figure"),
    Output("pdfd-k-m", "children"),
    Output("pdfd-k-h", "children"),
    Output("pdfd-k-w", "children"),
    Output("pdfd-status", "children"),
    Input("pdfd-m", "value"),
    Input("pdfd-h", "value"),
    Input("pdfd-w", "value"),
    Input("pdfd-comp-m", "value"),
    Input("pdfd-comp-h", "value"),
    Input("pdfd-comp-w", "value"),
    Input("pdfd-lam-m", "value"),
    Input("pdfd-lam-h", "value"),
    Input("pdfd-markers", "value"),
    State("pdfd-folder-store", "data"),
    prevent_initial_call=True,
)
def update_difference(m, h, w, comp_m, comp_h, comp_w, lam_m, lam_h, markers, folder):
    k_texts = (_k_text("K_M", comp_m), _k_text("K_H", comp_h),
               _k_text("K_w", comp_w) if w else "")
    if not folder or not m or not h:
        blank = _blank("Choose a sample (M) and a reference (H) .gr")
        return (blank, blank, blank, *k_texts, "")
    try:
        res = compute_difference(folder, m, h, w, comp_m, comp_h, comp_w, lam_m, lam_h)
    except (PDFDiffError, OSError) as exc:
        err = error_figure(str(exc))
        return (err, err, err, *k_texts, f"✘ Not computed: {exc}")

    uirev = f"{m}|{h}"
    r = res["r"]

    kg = _figure("K·G(r) (Å⁻², per formula unit)", uirev)
    kg.add_scatter(x=r, y=res["KG_M"], mode="lines", name=f"K_M·G_M ({m})",
                   line=dict(width=1.2, color="#1f77b4"))
    kg.add_scatter(x=r, y=res["KG_H"], mode="lines", name=f"K_H·G_H ({h})",
                   line=dict(width=1.2, color="#ff7f0e"))

    if res["K_w"] is None:
        wfig = _blank("No water term (no water .gr chosen)")
    else:
        dlam = res["lam_M"] - res["lam_H"]
        wfig = _figure("Å⁻², per formula unit", uirev)
        wfig.add_scatter(x=r, y=res["water_term"], mode="lines",
                         name=f"({dlam:g})·{res['K_w']:.2f}·G_water",
                         line=dict(width=1.2, color="#2ca02c"))
        if dlam == 0:
            wfig.add_annotation(text="λ_M = λ_H: the water term is zero", xref="paper",
                                yref="paper", x=0.5, y=0.9, showarrow=False,
                                font=dict(size=11, color="#6c757d"))

    diff = _figure("ΔG(r) (Å⁻², per formula unit)", uirev)
    diff.add_hline(y=0, line=dict(color="#888", width=1))
    if markers and "show" in markers:
        for x in MARKERS:
            diff.add_vline(x=x, line=dict(color="#bbb", width=1, dash="dot"),
                           annotation_text=f"{x:g}", annotation_position="top",
                           annotation_font=dict(size=9, color="#888"))
    diff.add_scatter(x=r, y=res["dG"], mode="lines", name="ΔG(r)",
                     line=dict(width=1.4, color="#d62728"), showlegend=False)

    water_txt = (f", water {w} (λ_M − λ_H = {res['lam_M'] - res['lam_H']:g})"
                 if w else ", no water term")
    s = res["settings"]
    status = (f"✔ {m} minus {h}{water_txt}. Same r grid ({len(r)} points, "
              f"{r[0]:g}–{r[-1]:g} Å) and settings: qmin {s['qmin']}, qmax {s['qmax']}, "
              f"qmaxinst {s['qmaxinst']}, rpoly {s['rpoly']}.")
    return (kg, wfig, diff, *k_texts, status)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Save
# ─────────────────────────────────────────────────────────────────────────────

@callback(
    Output("pdfd-save-status", "children"),
    Input("pdfd-save-btn", "n_clicks"),
    State("pdfd-folder-store", "data"),
    State("pdfd-m", "value"),
    State("pdfd-h", "value"),
    State("pdfd-w", "value"),
    State("pdfd-comp-m", "value"),
    State("pdfd-comp-h", "value"),
    State("pdfd-comp-w", "value"),
    State("pdfd-lam-m", "value"),
    State("pdfd-lam-h", "value"),
    State("pdfd-output-folder", "value"),
    State("pdfd-overwrite", "value"),
    prevent_initial_call=True,
)
def save_difference(n_clicks, folder, m, h, w, comp_m, comp_h, comp_w, lam_m, lam_h,
                    out_folder, overwrite):
    if not n_clicks:
        raise PreventUpdate
    if not folder:
        return "✘ Load a folder first."
    try:
        res = compute_difference(folder, m, h, w, comp_m, comp_h, comp_w, lam_m, lam_h)
        written, skipped = write_outputs(res, out_folder,
                                         bool(overwrite and "overwrite" in overwrite))
    except (PDFDiffError, OSError) as exc:
        return f"✘ {exc}"
    msg = f"✔ Wrote {', '.join(written)} to {out_folder}" if written else ""
    if skipped:
        msg += ("\n" if msg else "") + (f"⚠ {', '.join(skipped)} already exist(s); tick "
                                         f"'Overwrite existing files' to replace")
    return msg
