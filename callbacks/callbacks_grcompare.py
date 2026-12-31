"""
Dash callbacks for the "G(r) comparison" panel of the PDF Reduction tab.
Logic in utils/grcompare_utils.py; works without diffpy.pdfgetx.
"""

from __future__ import annotations

import os

import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from callbacks._shared import error_figure, register_folder_browse_callback
from utils.grcompare_utils import (
    BOND_WINDOW, FIT_RESIDUAL_WARN, S_MODE_LABELS, GrCompareError, bond_peak_height,
    build_figure, difference_curves, export, family, is_cx, label, list_gr_files,
    prepare_curves, qmax_mismatch, reference_candidates, styles,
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


def _figure_and_curves(folder, files, offset, rmin, rmax, markers,
                       weighting=None, ref=None, area_std=None, a_lo=None, a_hi=None,
                       metric=None, f_lo=None, f_hi=None, curve_store=None, diff_store=None):
    metric, area_window = _area_window(area_std, metric, a_lo, a_hi, f_lo, f_hi)
    if area_window is not None and not _on(weighting):
        raise GrCompareError("the internal standard needs per-sulfonate weighting and a "
                             "reference: tick the weighting box")
    curves, warnings = prepare_curves(folder, files, offset=offset,
                                      curve_settings=curve_store or {},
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
    try:
        off = float(offset or 0)
    except (TypeError, ValueError):
        off = 0.0
    diffs, d_warn = difference_curves(curves, diff_store or [], offset=off, folder=folder)
    curves = curves + diffs
    warnings = warnings + d_warn
    fig = build_figure(curves, r_range=r_range, markers=_on(markers), uirevision=folder,
                       area_window=area_window)
    return fig, curves, warnings, r_range


@callback(
    Output("grc-graph", "figure"),
    Output("grc-status", "children"),
    Input("grc-files", "value"),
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
    Input("grc-curve-store", "data"),
    Input("grc-diff-store", "data"),
    State("grc-folder-store", "data"),
)
def update_plot(files, offset, rmin, rmax, markers, weighting, ref,
                area_std, a_lo, a_hi, metric, f_lo, f_hi, curve_store, diff_store, folder):
    if not folder or not files:
        return _blank("Load a folder and choose .gr files"), ""
    if _on(weighting) and not ref:
        return _blank("Choose a reference"), f"⚠ {CHOOSE_REF}"
    try:
        fig, curves, warnings, _r = _figure_and_curves(folder, files,
                                                       offset, rmin, rmax, markers,
                                                       weighting, ref, area_std, a_lo, a_hi,
                                                       metric, f_lo, f_hi, curve_store,
                                                       diff_store)
    except GrCompareError as exc:
        return error_figure(str(exc)), f"✘ {exc}"
    area = _on(area_std)
    weighted = _on(weighting)
    mismatch = qmax_mismatch(folder, files, ref if weighted else None)
    status = f"⚠ {mismatch}: compare with care\n" if mismatch else ""
    diffs = [c for c in curves if c.get("kind") == "difference"]
    curves = [c for c in curves if c.get("kind") != "difference"]
    n_hidden = sum(1 for c in curves if not c.get("show", True))
    status += f"✔ {len(curves) - n_hidden} curve(s)" + (f" ({n_hidden} hidden)" if n_hidden else "")
    if diffs:
        status += f" + {len(diffs)} difference(s)"
    if weighted:
        status += (f", each F(Q) weighted by N⟨f⟩²/N⟨f⟩² of the reference "
                   f"{_ref_text(ref, files)}")
        if area:
            status += "\n" + _internal_standard(curves, ref, files)
        status += "\n" + _bond_peaks(curves, ref, folder, files)
    custom = _curve_settings_text(curves, area)
    if custom:
        status += "\n" + custom
    if diffs:
        status += "\nDifferences (A − k×B, from the curves as listed above): " + "; ".join(
            f"{d['label']}" + (f" [k = {d['k']:.6g}]" if d["k_text"] not in ("1", f"{d['k']:g}") else "")
            + (f", Δλ = O(A) − O(B) = {d['delta_lambda']:.4g} H₂O/S from the .cfg compositions"
               if d.get("delta_lambda") else "")
            + ("" if d["show"] else " (hidden)") for d in diffs)
    if warnings:
        status += "\n⚠ skipped: " + "; ".join(warnings)
    return fig, status


def _curve_settings_text(curves, area_on):
    """Status line for curves whose Curves-table settings differ from the defaults."""
    parts = []
    for c in curves:
        bits = []
        if c.get("s_mode") == "one" and area_on:
            bits.append("s = 1 (fixed)")
        elif c.get("s_mode") == "manual":
            bits.append(f"s = {c['s']:g} (manual)")
        if c.get("factor", 1.0) != 1.0:
            ft, fv = c["factor_text"], c["factor"]
            bits.append(f"factor {ft}" + (f" = {fv:.6g}" if ft != f"{fv:g}" else ""))
        if not c.get("show", True):
            bits.append("hidden")
        if bits:
            parts.append(f"{c['label']}: " + ", ".join(bits))
    return ("Curves (weighting → s → factor → offset): " + "; ".join(parts)) if parts else ""

def _ref_text(ref, files):
    return f"{label(ref)}" + ("" if ref in (files or []) else " (not plotted)")


def _internal_standard(curves, ref, files=None):
    """Status lines for the internal standard: s (and fit) per curve, qmax, warnings."""
    std = [c for c in curves if c.get("s_mode") == "standard"]
    if not std:
        return "Internal standard: no curve uses it (every s is fixed or manual)"
    a_lo, a_hi = std[0]["window"]
    fitted = std[0]["metric"] == "fit"
    how = ("Gaussian + linear-background fit" if fitted else
           "raw area (includes the −4πρ0 r baseline)")
    ref_label = _ref_text(ref, files if files is not None else [c["name"] for c in curves])
    a_ref = std[0]["ref_area"]
    qmaxes = sorted({c["qmax"] for c in std if c.get("qmax") is not None})
    q_txt = (f"{qmaxes[0]:g} Å⁻¹" if len(qmaxes) == 1 else
             ", ".join(f"{c['label']} {c['qmax']:g}" for c in std) if qmaxes else "unknown")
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
             f"files' qmax ({q_txt}): " + "; ".join(one(c) for c in std)]
    bad = [c["label"] for c in std
           if c.get("fit") and c["fit"]["residual"] > FIT_RESIDUAL_WARN]
    if bad:
        lines.append(f"⚠ fit residual > {FIT_RESIDUAL_WARN * 100:g} % of the peak: "
                     + ", ".join(bad))
    fams = sorted({family(c["name"]) for c in std} | {family(ref)})
    if len(fams) > 1:
        lines.append(f"⚠ mixed membrane families ({', '.join(fams)}): the internal standard "
                     "assumes the same backbone as the reference")
    return "\n".join(lines)


def _bond_peaks(curves, ref, folder=None, files=None):
    """Bond-peak height (max G in BOND_WINDOW, after any internal-standard s) and its ratio to the reference."""
    lo, hi = BOND_WINDOW
    peaks = {}
    curves = [c for c in curves if c.get("show", True)]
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
    State("grc-curve-store", "data"),
    State("grc-diff-store", "data"),
    State("grc-folder-store", "data"),
    State("grc-output-folder", "value"),
    State("grc-output-stem", "value"),
    State("grc-formats", "value"),
    State("grc-overwrite", "value"),
    State("grc-csv-full", "value"),
    prevent_initial_call=True,
)
def export_plot(n_clicks, files, offset, rmin, rmax, markers, weighting,
                ref, area_std, a_lo, a_hi, metric, f_lo, f_hi, curve_store, diff_store, folder,
                out_folder, stem, formats, overwrite, csv_full=None):
    if not n_clicks:
        raise PreventUpdate
    if not folder or not files:
        return "✘ Load a folder and choose .gr files first."
    if not formats:
        return "✘ Tick at least one format."
    try:
        fig, curves, _w, r_range = _figure_and_curves(folder, files,
                                                      offset, rmin, rmax, markers,
                                                      weighting, ref, area_std, a_lo, a_hi,
                                                      metric, f_lo, f_hi, curve_store,
                                                      diff_store)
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


# ── Curves table: per-curve show / s / factor (recipes, recomputed on every update) ──

DEFAULT_SETTINGS = {"show": True, "s_mode": "standard", "s_value": None, "factor": "1"}
_CELL = {"fontSize": "0.85rem", "marginRight": "8px"}


def _row(name, color, st):
    rid = {"index": name}
    return html.Div([
        html.Span(style={"display": "inline-block", "width": "22px", "height": "4px",
                         "backgroundColor": color, "marginRight": "8px", "flex": "none"}),
        html.Span(label(name), title=name,
                  style={**_CELL, "flex": "1", "overflow": "hidden", "textOverflow": "ellipsis",
                         "whiteSpace": "nowrap"}),
        dcc.Checklist(id={"type": "grc-row-show", **rid},
                      options=[{"label": " show", "value": "on"}],
                      value=["on"] if st["show"] else [], inputStyle={"marginRight": "4px"},
                      style={**_CELL, "width": "64px"}),
        dcc.Dropdown(id={"type": "grc-row-smode", **rid}, value=st["s_mode"], clearable=False,
                     searchable=False,
                     options=[{"label": f"s: {v}", "value": k} for k, v in S_MODE_LABELS.items()],
                     style={**_CELL, "width": "140px"}),
        dcc.Input(id={"type": "grc-row-sval", **rid}, type="number", step="any", debounce=True,
                  value=st["s_value"], placeholder="manual s", style={**_CELL, "width": "90px"}),
        html.Span("factor", style=_CELL),
        dcc.Input(id={"type": "grc-row-factor", **rid}, type="text", debounce=True,
                  value=st["factor"], style={"width": "110px", "fontSize": "0.85rem"}),
    ], style={"display": "flex", "alignItems": "center", "marginBottom": "6px"})


@callback(
    Output("grc-curve-table", "children"),
    Input("grc-files", "value"),
    State("grc-curve-store", "data"),
)
def render_curve_table(files, store):
    """One row per selected file, in selection order, with its saved settings."""
    if not files:
        return html.Div("Choose .gr files to set s, factor and visibility per curve.",
                        style={"fontSize": "0.85rem", "color": "#6c757d"})
    st = styles(files)
    store = store or {}
    return [_row(n, st[n]["color"], {**DEFAULT_SETTINGS, **(store.get(n) or {})}) for n in files]


@callback(
    Output("grc-curve-store", "data"),
    Input({"type": "grc-row-show", "index": ALL}, "value"),
    Input({"type": "grc-row-smode", "index": ALL}, "value"),
    Input({"type": "grc-row-sval", "index": ALL}, "value"),
    Input({"type": "grc-row-factor", "index": ALL}, "value"),
    State({"type": "grc-row-factor", "index": ALL}, "id"),
    State("grc-curve-store", "data"),
    prevent_initial_call=True,
)
def update_curve_store(shows, modes, svals, factors, ids, store):
    """Settings by file name; kept for files that are deselected, so reselecting restores them."""
    store = dict(store or {})
    for i, rid in enumerate(ids):
        store[rid["index"]] = {"show": bool(shows[i] and "on" in shows[i]),
                               "s_mode": modes[i] or "standard", "s_value": svals[i],
                               "factor": "1" if factors[i] in (None, "") else str(factors[i])}
    return store


# ── Differences list: A − k×B, recomputed from the current curves on every update ──

def _diff_row(d, files):
    rid = {"index": d["id"]}
    opts = [{"label": label(f), "value": f} for f in (files or [])]
    for key in ("a", "b"):          # keep a deselected file visible, so the row says what it was
        if d.get(key) and d[key] not in (files or []):
            opts.append({"label": f"{label(d[key])} (not selected)", "value": d[key]})
    dd = {**_CELL, "width": "230px"}
    return html.Div([
        dcc.Dropdown(id={"type": "grc-diff-a", **rid}, value=d.get("a"), options=opts,
                     clearable=False, placeholder="A", style=dd),
        html.Span("−", style=_CELL),
        dcc.Input(id={"type": "grc-diff-k", **rid}, type="text", debounce=True,
                  value=d.get("k", "1"), style={**_CELL, "width": "60px"}),
        html.Span("×", style=_CELL),
        dcc.Dropdown(id={"type": "grc-diff-b", **rid}, value=d.get("b"), options=opts,
                     clearable=False, placeholder="B", style=dd),
        dcc.Checklist(id={"type": "grc-diff-show", **rid},
                      options=[{"label": " show", "value": "on"}],
                      value=["on"] if d.get("show", True) else [], inputStyle={"marginRight": "4px"},
                      style={**_CELL, "width": "64px"}),
        dcc.Input(id={"type": "grc-diff-label", **rid}, type="text", debounce=True,
                  value=d.get("label", ""), placeholder="legend (optional)",
                  style={**_CELL, "width": "150px"}),
        html.Button("✕", id={"type": "grc-diff-remove", **rid}, n_clicks=0, title="Remove",
                    style={"border": "none", "background": "none", "color": "#dc3545"}),
    ], style={"display": "flex", "alignItems": "center", "marginBottom": "6px",
              "flexWrap": "wrap"})


def _diff_table(store, files):
    if not store:
        return html.Div("No differences. Add one to plot A − k×B (e.g. H hydrated − H dry).",
                        style={"fontSize": "0.85rem", "color": "#6c757d"})
    return [_diff_row(d, files) for d in store]


@callback(
    Output("grc-diff-store", "data", allow_duplicate=True),
    Output("grc-diff-table", "children"),
    Input("grc-diff-add", "n_clicks"),
    Input({"type": "grc-diff-remove", "index": ALL}, "n_clicks"),
    Input("grc-files", "value"),
    State("grc-diff-store", "data"),
    prevent_initial_call="initial_duplicate",
)
def manage_diffs(_add, _removes, files, store):
    """Add / remove rows, and redraw the list when the selection changes (choices follow it)."""
    store = list(store or [])
    trig = ctx.triggered_id
    if trig == "grc-diff-add":
        files = files or []
        nid = max((d["id"] for d in store), default=0) + 1
        a = files[1] if len(files) > 1 else (files[0] if files else None)
        b = files[0] if len(files) > 1 else None
        store.append({"id": nid, "a": a, "b": b, "k": "1", "show": True, "label": ""})
    elif isinstance(trig, dict) and trig.get("type") == "grc-diff-remove":
        if not ctx.triggered or not ctx.triggered[0].get("value"):
            raise PreventUpdate                      # a remove button was just drawn, not clicked
        store = [d for d in store if d["id"] != trig["index"]]
    return store, _diff_table(store, files)


@callback(
    Output("grc-diff-store", "data", allow_duplicate=True),
    Input({"type": "grc-diff-a", "index": ALL}, "value"),
    Input({"type": "grc-diff-b", "index": ALL}, "value"),
    Input({"type": "grc-diff-k", "index": ALL}, "value"),
    Input({"type": "grc-diff-show", "index": ALL}, "value"),
    Input({"type": "grc-diff-label", "index": ALL}, "value"),
    State({"type": "grc-diff-a", "index": ALL}, "id"),
    State("grc-diff-store", "data"),
    prevent_initial_call=True,
)
def edit_diffs(a_vals, b_vals, k_vals, shows, labels, ids, store):
    """Edits only update the store (the list is not redrawn, so typing keeps its focus)."""
    by = {d["id"]: dict(d) for d in (store or [])}
    for i, rid in enumerate(ids):
        d = by.get(rid["index"])
        if d is None:
            continue
        d.update(a=a_vals[i], b=b_vals[i], k="1" if k_vals[i] in (None, "") else str(k_vals[i]),
                 show=bool(shows[i] and "on" in shows[i]), label=labels[i] or "")
    new = [by[d["id"]] for d in (store or []) if d["id"] in by]
    if new == (store or []):
        raise PreventUpdate
    return new
