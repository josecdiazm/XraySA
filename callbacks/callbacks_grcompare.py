"""
Dash callbacks for the "G(r) comparison" panel of the PDF Reduction tab.
Logic in utils/grcompare_utils.py; works without diffpy.pdfgetx.
"""

from __future__ import annotations

import os

import plotly.graph_objects as go
from dash import Input, Output, State, callback, no_update
from dash.exceptions import PreventUpdate

from callbacks._shared import error_figure, register_folder_browse_callback
from utils.grcompare_utils import (
    BOND_WINDOW, FIT_RESIDUAL_WARN, GrCompareError, bond_peak_height, build_figure,
    export, family, is_cx, label, list_gr_files, prepare_curves, qmax_mismatch, reference_candidates,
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
    Output("grc-weight-ref", "options"),
    Output("grc-weight-ref", "value"),
    Input("grc-load-btn", "n_clicks"),
    State("grc-folder", "value"),
    State("grc-output-folder", "value"),
    State("grc-weight-ref", "value"),
    prevent_initial_call=True,
)
def load_folder(n_clicks, folder, out_folder, current_ref):
    """
    Load a folder. The Reference dropdown lists every loaded _cx file usable as a
    reference, independent of the plotted selection. Every Load clears the reference
    (even if the same file is still in the folder; the status says so) and nothing is
    picked for you: the dropdown stays empty until you choose one. Changing the
    plotted selection never touches it.
    """
    if not n_clicks:
        raise PreventUpdate
    try:
        names = list_gr_files(folder)
    except GrCompareError as exc:
        return no_update, no_update, no_update, f"✘ {exc}", no_update, no_update, no_update
    if not names:
        return (no_update, no_update, no_update, f"✘ No .gr files in {folder}", no_update,
                no_update, no_update)
    cands = reference_candidates(folder, names)
    status = f"✔ {len(names)} .gr file(s), {len(cands)} usable as reference"
    if current_ref:
        status += f"\n⚠ reference {current_ref} cleared on Load: choose a reference"
    return (folder, names, [], status, out_folder or folder,
            [{"label": f, "value": f} for f in cands], None)


CHOOSE_REF = ("Per-sulfonate weighting is on: choose a reference "
              "(any loaded _cx file, plotted or not)")


def _weight_ref(weighting, ref, folder):
    """The weighting reference (need not be plotted), or None when weighting is off."""
    if not _on(weighting):
        return None
    if not ref:
        raise GrCompareError(CHOOSE_REF)
    if not is_cx(ref) or not os.path.isfile(os.path.join(folder, ref)):
        raise GrCompareError(f"weighting reference {ref} is not a _cx file in the loaded folder")
    return ref


def _area_window(area_std, metric, a_lo, a_hi, f_lo, f_hi):
    """(metric, window) for the internal standard, or (None, None) when it is off."""
    if not _on(area_std):
        return None, None
    metric = metric or "fit"
    lo, hi = (f_lo, f_hi) if metric == "fit" else (a_lo, a_hi)
    try:
        return metric, (float(lo), float(hi))
    except (TypeError, ValueError):
        raise GrCompareError("internal-standard window must be two numbers") from None


def _figure_and_curves(folder, files, normalize, lo, hi, offset, rmin, rmax, markers,
                       weighting=None, ref=None, area_std=None, a_lo=None, a_hi=None,
                       metric=None, f_lo=None, f_hi=None):
    metric, area_window = _area_window(area_std, metric, a_lo, a_hi, f_lo, f_hi)
    if area_window is not None and not _on(weighting):
        raise GrCompareError("the internal standard needs per-sulfonate weighting and a "
                             "reference: tick the weighting box")
    norm = _on(normalize) and area_window is None
    curves, warnings = prepare_curves(folder, files, normalize=norm, window=(lo, hi),
                                      offset=offset,
                                      weight_ref=_weight_ref(weighting, ref, folder),
                                      area_standard=area_window is not None,
                                      **({"area_metric": metric, "area_window": area_window,
                                          "fit_window": area_window} if area_window else {}))
    try:
        r_range = (float(rmin), float(rmax))
    except (TypeError, ValueError):
        raise GrCompareError("r range must be two numbers")
    if not r_range[0] < r_range[1]:
        raise GrCompareError(f"r range needs min < max (got {r_range[0]:g}–{r_range[1]:g} Å)")
    fig = build_figure(curves, normalize=norm,
                       window=(float(lo), float(hi)), r_range=r_range,
                       markers=_on(markers), uirevision=folder, area_window=area_window)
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
    Input("grc-area-std", "value"),
    Input("grc-area-lo", "value"),
    Input("grc-area-hi", "value"),
    Input("grc-area-metric", "value"),
    Input("grc-fit-lo", "value"),
    Input("grc-fit-hi", "value"),
    State("grc-folder-store", "data"),
)
def update_plot(files, normalize, lo, hi, offset, rmin, rmax, markers, weighting, ref,
                area_std, a_lo, a_hi, metric, f_lo, f_hi, folder):
    if not folder or not files:
        return _blank("Load a folder and choose .gr files"), ""
    if _on(weighting) and not ref:
        return _blank("Choose a reference"), f"⚠ {CHOOSE_REF}"
    try:
        fig, curves, warnings, _r = _figure_and_curves(folder, files, normalize, lo, hi,
                                                       offset, rmin, rmax, markers,
                                                       weighting, ref, area_std, a_lo, a_hi,
                                                       metric, f_lo, f_hi)
    except GrCompareError as exc:
        return error_figure(str(exc)), f"✘ {exc}"
    area = _on(area_std)
    weighted = _on(weighting)
    mismatch = qmax_mismatch(folder, files, ref if weighted else None)
    status = f"⚠ {mismatch}: compare with care\n" if mismatch else ""
    status += f"✔ {len(curves)} curve(s)"
    if _on(normalize) and not area:
        status += f", each divided by its maximum in {float(lo):g}–{float(hi):g} Å"
    if weighted:
        status += (f", each F(Q) weighted by N⟨f⟩²/N⟨f⟩² of the reference "
                   f"{_ref_text(ref, files)}")
        if area:
            status += "\n" + _internal_standard(curves, ref, _on(normalize), files)
        status += "\n" + _bond_peaks(curves, ref, folder, files)
    if warnings:
        status += "\n⚠ skipped: " + "; ".join(warnings)
    return fig, status


def _ref_text(ref, files):
    return f"{label(ref)}" + ("" if ref in (files or []) else " (not plotted)")


def _internal_standard(curves, ref, normalize_ticked, files=None):
    """Status lines for the internal standard: s (and fit) per curve, qmax, warnings."""
    if not curves:
        return "Internal standard: no curves"
    a_lo, a_hi = curves[0]["window"]
    fitted = curves[0]["metric"] == "fit"
    how = ("Gaussian + linear-background fit" if fitted else
           "raw area (includes the −4πρ0 r baseline)")
    ref_label = _ref_text(ref, files if files is not None else [c["name"] for c in curves])
    a_ref = curves[0]["ref_area"] if curves else float("nan")
    qmaxes = sorted({c["qmax"] for c in curves if c.get("qmax") is not None})
    q_txt = (f"{qmaxes[0]:g} Å⁻¹" if len(qmaxes) == 1 else
             ", ".join(f"{c['label']} {c['qmax']:g}" for c in curves) if qmaxes else "unknown")
    def one(c):
        txt = f"{c['label']} s = {c['s']:.3f}"
        if c.get("fit"):
            f = c["fit"]
            warn = " ⚠" if f["residual"] > FIT_RESIDUAL_WARN else ""
            txt += (f" (centre {f['centre']:.3f} Å, FWHM {f['fwhm']:.3f} Å, "
                    f"residual {f['residual'] * 100:.1f} %{warn})")
        return txt
    lines = [f"Internal standard ({how}, {a_lo:g}–{a_hi:g} Å): each weighted G × s so its "
             f"bond-peak area equals {ref_label}'s (A_ref = {a_ref:.4g}); s computed at the "
             f"files' qmax ({q_txt}): " + "; ".join(one(c) for c in curves)]
    bad = [c["label"] for c in curves
           if c.get("fit") and c["fit"]["residual"] > FIT_RESIDUAL_WARN]
    if bad:
        lines.append(f"⚠ fit residual > {FIT_RESIDUAL_WARN * 100:g} % of the peak: "
                     + ", ".join(bad))
    if normalize_ticked:
        lines.append("(max-normalization is off while the internal standard is on)")
    fams = sorted({family(c["name"]) for c in curves} | {family(ref)})
    if len(fams) > 1:
        lines.append(f"⚠ mixed membrane families ({', '.join(fams)}): the internal standard "
                     "assumes the same backbone as the reference")
    return "\n".join(lines)


def _bond_peaks(curves, ref, folder=None, files=None):
    """Bond-peak height (max G in BOND_WINDOW, after any internal-standard s) and its ratio to the reference."""
    lo, hi = BOND_WINDOW
    peaks = {}
    for c in curves:
        sel = (c["r"] >= lo) & (c["r"] <= hi)
        g = c["G"] * c.get("s", 1.0)
        peaks[c["name"]] = float(g[sel].max()) if sel.any() else float("nan")
    p_ref = peaks.get(ref)
    extra = ""
    if p_ref is None and folder and ref:          # reference not plotted: its own height (s = 1)
        try:
            p_ref = bond_peak_height(folder, ref)
            extra = f"; reference {_ref_text(ref, files)} {p_ref:.3f}"
        except (GrCompareError, OSError, ValueError):
            p_ref = None
    parts = [f"{c['label']} {peaks[c['name']]:.3f}"
             + (f" ({peaks[c['name']] / p_ref:.3f}× ref)" if p_ref else "") for c in curves]
    return f"Bond peak, max G in {lo:g}–{hi:g} Å: " + "; ".join(parts) + extra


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
    State("grc-area-std", "value"),
    State("grc-area-lo", "value"),
    State("grc-area-hi", "value"),
    State("grc-area-metric", "value"),
    State("grc-fit-lo", "value"),
    State("grc-fit-hi", "value"),
    State("grc-folder-store", "data"),
    State("grc-output-folder", "value"),
    State("grc-output-stem", "value"),
    State("grc-formats", "value"),
    State("grc-overwrite", "value"),
    State("grc-csv-full", "value"),
    prevent_initial_call=True,
)
def export_plot(n_clicks, files, normalize, lo, hi, offset, rmin, rmax, markers, weighting,
                ref, area_std, a_lo, a_hi, metric, f_lo, f_hi, folder, out_folder, stem,
                formats, overwrite, csv_full=None):
    if not n_clicks:
        raise PreventUpdate
    if not folder or not files:
        return "✘ Load a folder and choose .gr files first."
    if not formats:
        return "✘ Tick at least one format."
    try:
        fig, curves, _w, r_range = _figure_and_curves(folder, files, normalize, lo, hi,
                                                      offset, rmin, rmax, markers,
                                                      weighting, ref, area_std, a_lo, a_hi,
                                                      metric, f_lo, f_hi)
        if not curves:
            return "✘ Nothing to export (every file was skipped)."
        csv_r_range = None if (csv_full and "full" in csv_full) else r_range
        written, skipped = export(fig, curves, out_folder, stem, formats,
                                  bool(overwrite and "overwrite" in overwrite),
                                  csv_r_range=csv_r_range)
    except (GrCompareError, OSError, ValueError) as exc:
        return f"✘ {exc}"
    msg = f"✔ Wrote {', '.join(written)} to {out_folder}" if written else ""
    mismatch = qmax_mismatch(folder, files, ref if _on(weighting) else None)
    if mismatch:
        msg += ("\n" if msg else "") + f"⚠ {mismatch} (also noted in the CSV header)"
    if skipped:
        msg += ("\n" if msg else "") + (f"⚠ {', '.join(skipped)} already exist(s); tick "
                                         f"'Overwrite existing files' to replace")
    return msg
