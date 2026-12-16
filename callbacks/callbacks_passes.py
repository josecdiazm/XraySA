"""
Dash callbacks for the "Combine passes" section of the SWAXS Merging tab.
The logic (grouping, checks, metrics, averaging) is in utils/passes_utils.py.
"""

from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from callbacks._shared import azimuth_color, error_figure, register_folder_browse_callback
from utils.batch_utils import filter_excluded
from utils.passes_utils import (
    SCALE_RANGE,
    PassCheckError, analyze_group, cell_levels, format_average, format_gap, group_passes,
    metrics_csv, qshift_residual, worst_level, write_text,
)

for _id in ("comb-folder-input", "comb-output-folder"):
    register_folder_browse_callback(_id)

_CELL = {"padding": "4px 8px", "borderBottom": "1px solid #eee", "verticalAlign": "top",
         "fontSize": "0.8rem"}
_BAD = {**_CELL, "backgroundColor": "#f8d7da", "color": "#842029", "fontWeight": "600"}
# Deeper than the pale-yellow multi-pass row tint, so it still shows there.
_AMBER = {**_CELL, "backgroundColor": "#ffd8a8", "color": "#7a4100", "fontWeight": "600"}
_LEVEL_STYLE = {"": _CELL, "amber": _AMBER, "red": _BAD}
_ROW_FLAG = {"backgroundColor": "#fff3cd"}
_GOOD_RANGE = {"fontSize": "0.7rem", "color": "#6c757d", "fontWeight": "normal"}

# (header, "good" range shown under it). Cells beyond these are amber or red
# per utils.passes_utils (SHAPE_*, LOWQ_*, EPS_AMBER, SCALE_RED).
_COLUMNS = [
    ("Sample", None), ("Passes (tick to include)", None), ("N", None), ("Gap", None),
    ("Scale", "within ±1 % of the drift trend"),
    ("Shape RMS", "≤ 0.15 %"),
    ("Low-Q RMS", "≤ 0.25 %"),
    ("ε (Q shift)", "|ε| ≤ 0.1 %"),
    ("Shape RMS after ε fit", None),
    ("Low-Q RMS after ε fit", None),
]


def _fmt_time(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%m-%d %H:%M:%S")


def _blank(message):
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=13, color="#6c757d"))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, template="plotly_white",
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load and group
# ─────────────────────────────────────────────────────────────────────────────

@callback(
    Output("comb-groups-store", "data"),
    Output("comb-load-status", "children"),
    Input("comb-load-btn", "n_clicks"),
    State("comb-folder-input", "value"),
    State("comb-exclude-input", "value"),
    prevent_initial_call=True,
)
def load_passes(n_clicks, folder, exclude_text):
    if not n_clicks:
        raise PreventUpdate
    if not folder or not os.path.isdir(folder):
        return no_update, f"✘ Folder not found: {folder}"
    names = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith(".chi") and os.path.isfile(os.path.join(folder, f)))
    kept = filter_excluded(names, (exclude_text or "").split(","))
    groups, ignored = group_passes(kept)
    if not groups:
        return no_update, f"✘ No .chi files with a _YYYYMMDD-HHMMSS_ timestamp in {folder}"
    counts = [len(v) for v in groups.values()]
    msg = (f"✔ {len(kept)} .chi file(s) → {len(groups)} sample(s): "
           f"{counts.count(2)} with 2 passes, {counts.count(1)} with 1, "
           f"{sum(c > 2 for c in counts)} with more than 2")
    if len(names) > len(kept):
        msg += f"; {len(names) - len(kept)} excluded"
    if ignored:
        msg += f"\n   ignored (no timestamp): {', '.join(ignored)}"
    return {"folder": folder, "groups": groups}, msg


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Table (structure only; metric cells are filled by analyze_passes)
# ─────────────────────────────────────────────────────────────────────────────

@callback(
    Output("comb-table", "children"),
    Output("comb-plot-sample", "options"),
    Output("comb-plot-sample", "value"),
    Input("comb-groups-store", "data"),
    prevent_initial_call=True,
)
def render_table(store):
    if not store:
        raise PreventUpdate
    head = html.Tr([
        html.Th([label] + ([html.Br(), html.Span(f"({good})", style=_GOOD_RANGE)] if good else []),
                style={**_CELL, "position": "sticky", "top": 0, "backgroundColor": "#f1f3f5"})
        for label, good in _COLUMNS
    ])
    rows = []
    for sample, files in store["groups"].items():
        n = len(files)
        gaps = ", ".join(format_gap(a["time"], b["time"]) for a, b in zip(files, files[1:]))
        flag = "" if n == 2 else (" ⚑ single pass" if n == 1 else f" ⚑ {n} passes")
        ident = {"index": sample}
        rows.append(html.Tr([
            html.Td([html.B(sample), html.Span(flag, style={"color": "#997404"})], style=_CELL),
            html.Td(dcc.Checklist(
                id={"type": "comb-sel", **ident},
                options=[{"label": f" {_fmt_time(f['time'])}  {f['name']}", "value": f["name"]}
                         for f in files],
                value=[f["name"] for f in files],
                inputStyle={"marginRight": "4px"},
                labelStyle={"display": "block", "whiteSpace": "nowrap"},
            ), style=_CELL),
            html.Td(str(n), style=_CELL),
            html.Td(gaps or "—", style=_CELL),
            html.Td("…", id={"type": "comb-scale", **ident}, style=_CELL),
            html.Td("…", id={"type": "comb-rms", **ident}, style=_CELL),
            html.Td("…", id={"type": "comb-lowq", **ident}, style=_CELL),
            html.Td("…", id={"type": "comb-eps", **ident}, style=_CELL),
            html.Td("…", id={"type": "comb-rmsfit", **ident}, style=_CELL),
            html.Td("…", id={"type": "comb-lowqfit", **ident}, style=_CELL),
        ], style=_ROW_FLAG if n != 2 else {}))
    table = html.Table([html.Thead(head), html.Tbody(rows)],
                       style={"width": "100%", "borderCollapse": "collapse"})
    samples = list(store["groups"])
    return table, samples, samples[0]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Checks + metrics, recomputed whenever the ticked files change
# ─────────────────────────────────────────────────────────────────────────────

def _peak_txt(m, unit):
    """Backbone peak shift in % (metrics CSV only), or — when a pass has no
    peak in 1.0–1.3 Å⁻¹."""
    return "—" if m["peak_shift"] is None else f"{m['peak_shift'] * 100:+.3f}{unit}"


def _selection():
    """{sample: [ticked names]} from the comb-sel checklists in this callback."""
    return {item["id"]["index"]: item.get("value") or [] for item in ctx.inputs_list[0]}


@callback(
    Output({"type": "comb-scale", "index": ALL}, "children"),
    Output({"type": "comb-scale", "index": ALL}, "style"),
    Output({"type": "comb-rms", "index": ALL}, "children"),
    Output({"type": "comb-rms", "index": ALL}, "style"),
    Output({"type": "comb-lowq", "index": ALL}, "children"),
    Output({"type": "comb-lowq", "index": ALL}, "style"),
    Output({"type": "comb-eps", "index": ALL}, "children"),
    Output({"type": "comb-eps", "index": ALL}, "style"),
    Output({"type": "comb-rmsfit", "index": ALL}, "children"),
    Output({"type": "comb-lowqfit", "index": ALL}, "children"),
    Output("comb-metrics-store", "data"),
    Output("comb-check-status", "children"),
    Input({"type": "comb-sel", "index": ALL}, "value"),
    State("comb-groups-store", "data"),
    prevent_initial_call=True,
)
def analyze_passes(_values, store):
    if not store or not ctx.inputs_list[0]:
        raise PreventUpdate
    selection = _selection()
    folder = store["folder"]
    # sample -> values in Output order: scale, its style, rms, style, lowq,
    # style, eps, style, rms after ε fit, low-Q rms after ε fit
    cells = {}
    rows, points, failed = [], [], {}
    n_red = n_amber = 0
    for sample, files in store["groups"].items():
        chosen = selection.get(sample, [])
        row = {
            "sample": sample, "n_files": len(files), "n_selected": len(chosen),
            "selected_files": "; ".join(chosen),
            "timestamps": "; ".join(_fmt_time(f["time"]) for f in files if f["name"] in chosen),
            "gaps": "; ".join(format_gap(a["time"], b["time"]) for a, b in zip(files, files[1:])),
            "flags": "", "check": "ok",
        }
        try:
            res = analyze_group(folder, files, chosen)
        except (PassCheckError, OSError, ValueError) as exc:
            failed[sample] = str(exc)
            row["check"] = f"FAILED: {exc}"
            cells[sample] = ("check failed", _BAD, str(exc), _BAD, "", _CELL, "", _CELL, "", "")
            rows.append(row)
            continue
        pairs = res["pairs"]
        if not pairs:
            cells[sample] = ("—", _CELL, "—", _CELL, "—", _CELL, "—", _CELL, "—", "—")
            row["flags"] = "no pair" if chosen else "nothing ticked"
            rows.append(row)
            continue
        per_pass = [cell_levels(m) for m in pairs]
        lv = {k: worst_level(p[k] for p in per_pass) for k in ("scale", "shape", "lowq", "eps")}
        n_red += "red" in lv.values()
        n_amber += "red" not in lv.values() and "amber" in lv.values()
        row.update(
            scale=" / ".join(f"{m['scale']:.4f}" for m in pairs),
            shape_rms_pct=" / ".join(f"{m['shape_rms'] * 100:.3f}" for m in pairs),
            lowq_shape_rms_pct=" / ".join(f"{m['lowq_rms'] * 100:.3f}" for m in pairs),
            eps_pct=" / ".join(f"{m['eps'] * 100:+.4f}" for m in pairs),
            s_fit=" / ".join(f"{m['s_fit']:.4f}" for m in pairs),
            shape_rms_after_qshift_pct=" / ".join(f"{m['shape_rms_fit'] * 100:.3f}" for m in pairs),
            lowq_shape_rms_after_qshift_pct=" / ".join(f"{m['lowq_rms_fit'] * 100:.3f}" for m in pairs),
            backbone_peak_shift_pct=" / ".join(_peak_txt(m, "") for m in pairs),
            flags="; ".join(f"{level}: {', '.join(k for k in lv if lv[k] == level)}"
                            for level in ("red", "amber") if level in lv.values()),
        )
        cells[sample] = (row["scale"], _LEVEL_STYLE[lv["scale"]],
                         " / ".join(f"{m['shape_rms'] * 100:.3f} %" for m in pairs),
                         _LEVEL_STYLE[lv["shape"]],
                         " / ".join(f"{m['lowq_rms'] * 100:.3f} %" for m in pairs),
                         _LEVEL_STYLE[lv["lowq"]],
                         " / ".join(f"{m['eps'] * 100:+.3f} %" for m in pairs),
                         _LEVEL_STYLE[lv["eps"]],
                         " / ".join(f"{m['shape_rms_fit'] * 100:.3f} %" for m in pairs),
                         " / ".join(f"{m['lowq_rms_fit'] * 100:.3f} %" for m in pairs))
        for m in pairs:
            points.append({"sample": sample, "time": m["time"], "scale": m["scale"],
                           "shape_rms": m["shape_rms"]})
        rows.append(row)

    def column(k, out_index):
        return [cells.get(o["id"]["index"], ("",) * 10)[k] for o in ctx.outputs_list[out_index]]

    if failed:
        status = (f"✘ {len(failed)} sample(s) failed the checks; nothing can be written until "
                  f"they're fixed or unticked:\n" +
                  "\n".join(f"   {s}: {msg}" for s, msg in failed.items()))
    else:
        status = (f"✔ All {len(rows)} sample(s) pass the checks (same Q grid, poni, mask, "
                  f"polarization, npt, wavelength). {n_red} with a red cell (don't average), "
                  f"{n_amber} more with an amber cell (look at the plot).")
    return (*(column(k, k) for k in range(10)),
            {"rows": rows, "points": points, "failed": failed}, status)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Plots
# ─────────────────────────────────────────────────────────────────────────────

@callback(
    Output("comb-overlay-graph", "figure"),
    Output("comb-diff-graph", "figure"),
    Input("comb-plot-sample", "value"),
    Input({"type": "comb-sel", "index": ALL}, "value"),
    Input("comb-diff-mode", "value"),
    State("comb-groups-store", "data"),
    prevent_initial_call=True,
)
def plot_sample(sample, _values, diff_mode, store):
    if not store or not sample or sample not in store["groups"]:
        raise PreventUpdate
    chosen = {item["id"]["index"]: item.get("value") or [] for item in ctx.inputs_list[1]}
    files = store["groups"][sample]
    try:
        res = analyze_group(store["folder"], files, chosen.get(sample, []))
    except (PassCheckError, OSError, ValueError) as exc:
        err = error_figure(f"{sample}: {exc}")
        return err, err
    if not res["passes"]:
        blank = _blank("No file ticked for this sample")
        return blank, blank
    names = [f["name"] for f in files if f["name"] in chosen.get(sample, [])]
    q = res["passes"][0]["q"]
    over = go.Figure()
    for i, (name, p) in enumerate(zip(names, res["passes"])):
        over.add_scatter(x=q, y=p["I"], mode="lines", name=name,
                         line=dict(width=1.2, color=azimuth_color(i)))
    over.update_layout(title=dict(text=f"{sample}: passes", x=0.5, font=dict(size=14)),
                       xaxis_title="Q (Å⁻¹)", yaxis_title="I (a.u.)", yaxis_type="log",
                       template="plotly_white", margin=dict(l=60, r=15, t=40, b=45),
                       uirevision=sample,
                       legend=dict(x=0.98, y=0.98, xanchor="right", font=dict(size=9),
                                   bgcolor="rgba(255,255,255,0.6)"))
    return over, _difference_figure(sample, q, res, diff_mode)


def _difference_figure(sample, q, res, mode):
    """
    scaled: I_n/(scale_n·I_1) − 1 in %, with the ±0.1 % band: exactly the
            quantity whose RMS is the table's shape RMS; raw: (I_n − I_1)/2.
    """
    passes, pairs = res["passes"], res["pairs"]
    if len(passes) < 2:
        return _blank("Only one pass ticked")
    I1 = passes[0]["I"]
    fig = go.Figure()
    scaled = mode != "raw"
    titles = {"scaled": "Scale-corrected difference", "raw": "Raw difference",
              "qshift": "Residual after the Q-shift fit"}
    if scaled:
        fig.add_hrect(y0=-0.1, y1=0.1, fillcolor="#2ca02c", opacity=0.12, line_width=0,
                      annotation_text="±0.1 %", annotation_position="top left",
                      annotation_font=dict(size=9, color="#2ca02c"))
    for n, (p, m) in enumerate(zip(passes[1:], pairs), start=2):
        if mode == "qshift":
            y = qshift_residual(q, I1, p["I"], m["s_fit"], m["eps"]) * 100
            name = f"I{n}/({m['s_fit']:.4f}·I1(Q(1{m['eps'] * 100:+.3f} %))) − 1"
        elif scaled:
            with np.errstate(divide="ignore", invalid="ignore"):
                y = (p["I"] / (m["scale"] * I1) - 1) * 100
            name = f"I{n}/({m['scale']:.4f}·I1) − 1"
        else:
            y = (p["I"] - I1) / 2
            name = f"(I{n} − I1)/2"
        fig.add_scatter(x=q, y=y, mode="lines", name=name,
                        line=dict(width=1, color=azimuth_color(n - 1)))
    fig.add_hline(y=0, line=dict(color="#888", width=1))
    fig.update_layout(
        title=dict(text=titles.get(mode, titles["scaled"]),
                   x=0.5, font=dict(size=14)),
        xaxis_title="Q (Å⁻¹)", yaxis_title="Δ (%)" if scaled else "ΔI (a.u.)",
        template="plotly_white", margin=dict(l=60, r=15, t=40, b=45),
        uirevision=f"{sample}-{mode}",
        legend=dict(x=0.98, y=0.98, xanchor="right", font=dict(size=9),
                    bgcolor="rgba(255,255,255,0.6)"),
    )
    return fig


@callback(
    Output("comb-summary-graph", "figure"),
    Input("comb-metrics-store", "data"),
    prevent_initial_call=True,
)
def plot_summary(metrics):
    if not metrics or not metrics["points"]:
        return _blank("No pairs to compare")
    fig = go.Figure()
    by_day = {}
    for p in metrics["points"]:
        t = datetime.fromisoformat(p["time"])
        by_day.setdefault(t.strftime("%Y-%m-%d"), []).append((t, p))
    for i, (day, pts) in enumerate(sorted(by_day.items())):
        fig.add_scatter(
            x=[t.hour + t.minute / 60 + t.second / 3600 for t, _ in pts],
            y=[p["scale"] for _, p in pts], mode="markers", name=day,
            marker=dict(size=8, color=azimuth_color(i), line=dict(width=0.5, color="white")),
            customdata=[[p["sample"], t.strftime("%H:%M"), p["shape_rms"] * 100] for t, p in pts],
            hovertemplate="%{customdata[0]}<br>pass 2 at %{customdata[1]}<br>"
                          "scale %{y:.4f}<br>shape RMS %{customdata[2]:.3f} %<extra></extra>",
        )
    fig.add_hline(y=1, line=dict(color="#aaa", width=1, dash="dot"))
    fig.update_layout(
        title=dict(text="Scale (pass 2 / pass 1) vs time of day of pass 2", x=0.5,
                   font=dict(size=13)),
        xaxis=dict(title="Time of day (h)", range=[0, 24], dtick=3),
        yaxis_title=f"scale (median I2/I1, Q {SCALE_RANGE[0]:g}–{SCALE_RANGE[1]:g})",
        template="plotly_white", margin=dict(l=60, r=15, t=40, b=45),
        legend=dict(title="date of pass 2", font=dict(size=10)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Output: averaged .chi files and the metrics CSV
# ─────────────────────────────────────────────────────────────────────────────

def _output_folder_error(folder):
    if not folder:
        return "✘ Choose an output folder."
    if not os.path.isdir(folder):
        return f"✘ Output folder not found: {folder}"
    return None


@callback(
    Output("comb-output-status", "children"),
    Input("comb-write-btn", "n_clicks"),
    Input("comb-csv-btn", "n_clicks"),
    State({"type": "comb-sel", "index": ALL}, "value"),
    State("comb-groups-store", "data"),
    State("comb-metrics-store", "data"),
    State("comb-output-folder", "value"),
    State("comb-overwrite", "value"),
    prevent_initial_call=True,
)
def write_outputs(_write, _csv, _values, store, metrics, out_folder, overwrite):
    if not store or not metrics:
        return "✘ Load a folder first."
    err = _output_folder_error(out_folder)
    if err:
        return err
    overwrite = bool(overwrite and "overwrite" in overwrite)

    if ctx.triggered_id == "comb-csv-btn":
        path = os.path.join(out_folder, "combine_passes_metrics.csv")
        if not write_text(path, metrics_csv(metrics["rows"]), overwrite):
            return f"✘ {os.path.basename(path)} exists; tick 'Overwrite existing files' to replace it."
        return f"✔ Wrote {os.path.basename(path)} ({len(metrics['rows'])} samples) to {out_folder}"

    if metrics["failed"]:
        return (f"✘ Stopped: {len(metrics['failed'])} sample(s) failed the checks "
                f"({', '.join(metrics['failed'])}). Fix or untick them first.")
    selection = {item["id"]["index"]: item.get("value") or [] for item in ctx.states_list[0]}
    written, skipped, empty = [], [], []
    for sample, files in store["groups"].items():
        chosen = selection.get(sample, [])
        if not chosen:
            empty.append(sample)
            continue
        try:
            res = analyze_group(store["folder"], files, chosen)
        except (PassCheckError, OSError, ValueError) as exc:
            return f"✘ Stopped at {sample}: {exc}"
        names = [f["name"] for f in files if f["name"] in chosen]
        path = os.path.join(out_folder, f"{sample}_avg.chi")
        text = format_average(sample, names, res["passes"], res["pairs"])
        (written if write_text(path, text, overwrite) else skipped).append(os.path.basename(path))
    msg = f"✔ Wrote {len(written)} averaged file(s) to {out_folder}"
    if skipped:
        msg += (f"\n⚠ {len(skipped)} already existed and were left alone (tick 'Overwrite "
                f"existing files' to replace): {', '.join(skipped[:5])}"
                + (" …" if len(skipped) > 5 else ""))
    if empty:
        msg += (f"\n   {len(empty)} sample(s) with nothing ticked: {', '.join(empty[:5])}"
                + (" …" if len(empty) > 5 else ""))
    return msg
