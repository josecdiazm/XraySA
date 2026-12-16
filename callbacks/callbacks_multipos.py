"""
Dash callbacks for the Multi-position tab (canvas stitch).
"""

from __future__ import annotations

import os
import time

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, ALL, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from callbacks._shared import register_folder_browse_callback, error_figure
from utils.batch_utils import list_folder_images, load_image_from_disk
from utils.multipos_utils import stitch_canvas, stitch_folder, load_mask_file, write_float32_tiff
from utils.scattering_utils import power_of_ten_ticks

_MASK_EXTENSIONS = (".npy", ".msk", ".edf")

# 28-ID-1 (NSLS-II PDF) Pilatus 2M three-position scan, as in stitch_pilatus.py.
# Note the mask names are 1-based while positions are 0-based.
_PRESET_28ID = {
    "canvas": (1733, 1529),
    "offsets": [(54, 54), (0, 0), (27, 27)],
    "masks": ["Mask_pos1_ext_BS.npy", "Mask_pos2_ext_BS.npy", "Mask_pos3_ext_BS.npy"],
}
_PREVIEW_STEP = 2   # display-only downsampling of the preview heatmaps

for _id in ("mp-data-folder", "mp-mask-folder", "mp-output-folder"):
    register_folder_browse_callback(_id)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Scan the image and mask folders
# ─────────────────────────────────────────────────────────────────────────────

@callback(
    Output("mp-files-store", "data"),
    Output("mp-load-status", "children"),
    Input("mp-load-btn", "n_clicks"),
    State("mp-data-folder", "value"),
    State("mp-mask-folder", "value"),
    prevent_initial_call=True,
)
def load_folders(n_clicks, data_folder, mask_folder):
    if not n_clicks:
        raise PreventUpdate
    try:
        images = list_folder_images(data_folder)
    except Exception as exc:
        return no_update, f"✘ Images: {exc}"
    masks = []
    if mask_folder:
        if not os.path.isdir(mask_folder):
            return no_update, f"✘ Masks: folder not found: {mask_folder}"
        masks = sorted(
            f for f in os.listdir(mask_folder)
            if f.lower().endswith(_MASK_EXTENSIONS) and os.path.isfile(os.path.join(mask_folder, f))
        )
    return ({"images": images, "masks": masks},
            f"✔ {len(images)} image(s), {len(masks)} mask file(s)")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Per-position rows (re-rendered when N or the file lists change,
#     keeping whatever was already chosen in surviving rows)
# ─────────────────────────────────────────────────────────────────────────────

def _row(i, images, masks, img=None, mask=None, row=0, col=0):
    small = {"fontSize": "0.8rem", "color": "#495057"}
    return html.Div([
        html.Div(f"Position {i}", style={"fontWeight": "600", "fontSize": "0.85rem"}),
        dcc.Dropdown(id={"type": "mp-img", "index": i}, options=images,
                     value=img if img in images else None, placeholder="image file",
                     style={"fontSize": "0.8rem", "marginBottom": "4px"}),
        dcc.Dropdown(id={"type": "mp-mask", "index": i}, options=masks,
                     value=mask if mask in masks else None, placeholder="mask file (optional)",
                     style={"fontSize": "0.8rem", "marginBottom": "4px"}),
        html.Div([
            html.Span("row", style=small),
            dcc.Input(id={"type": "mp-row", "index": i}, type="number", value=row, step=1,
                      style={"width": "70px", "margin": "0 10px 0 4px"}),
            html.Span("col", style=small),
            dcc.Input(id={"type": "mp-col", "index": i}, type="number", value=col, step=1,
                      style={"width": "70px", "marginLeft": "4px"}),
        ]),
    ], style={"borderTop": "1px solid #dee2e6", "padding": "6px 0"})


@callback(
    Output("mp-positions", "children"),
    Output("mp-npos", "value"),
    Output("mp-canvas-rows", "value"),
    Output("mp-canvas-cols", "value"),
    Input("mp-npos", "value"),
    Input("mp-files-store", "data"),
    Input("mp-preset-btn", "n_clicks"),
    State({"type": "mp-img", "index": ALL}, "value"),
    State({"type": "mp-mask", "index": ALL}, "value"),
    State({"type": "mp-row", "index": ALL}, "value"),
    State({"type": "mp-col", "index": ALL}, "value"),
)
def render_positions(npos, files, _preset_clicks, imgs, masks, rows, cols):
    images = (files or {}).get("images", [])
    mask_files = (files or {}).get("masks", [])

    def prev(lst, i, default):
        lst = lst or []
        return lst[i] if i < len(lst) and lst[i] is not None else default

    if ctx.triggered_id == "mp-preset-btn":
        p = _PRESET_28ID
        rows_out = [
            _row(i, images, mask_files, img=prev(imgs, i, None),
                 mask=p["masks"][i], row=p["offsets"][i][0], col=p["offsets"][i][1])
            for i in range(3)
        ]
        return rows_out, 3, p["canvas"][0], p["canvas"][1]

    n = max(1, min(8, int(npos or 1)))
    return [
        _row(i, images, mask_files,
             img=prev(imgs, i, None), mask=prev(masks, i, None),
             row=prev(rows, i, 0), col=prev(cols, i, 0))
        for i in range(n)
    ], no_update, no_update, no_update


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Stitch, write outputs, preview
# ─────────────────────────────────────────────────────────────────────────────

def _heatmap(z, title, *, log, colorscale, colorbar_title):
    zd = z[::_PREVIEW_STEP, ::_PREVIEW_STEP].astype(float)
    tickvals = ticktext = None
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            zd = np.where(zd > 0, np.log10(zd), np.nan)
        tickvals, ticktext = power_of_ten_ticks(zd)
    rows, cols = z.shape
    fig = go.Figure(go.Heatmap(
        z=zd,
        x=np.arange(0, cols, _PREVIEW_STEP), y=np.arange(0, rows, _PREVIEW_STEP),
        colorscale=colorscale,
        colorbar=dict(title=colorbar_title, tickvals=tickvals, ticktext=ticktext),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        margin=dict(l=10, r=10, t=40, b=10),
        yaxis=dict(autorange="reversed", scaleanchor="x", title="row (px)"),
        xaxis=dict(title="col (px)"),
        plot_bgcolor="white",
    )
    return fig


@callback(
    Output("mp-stitch-status", "children"),
    Output("mp-stitched-graph", "figure"),
    Output("mp-coverage-graph", "figure"),
    Input("mp-stitch-btn", "n_clicks"),
    State("mp-data-folder", "value"),
    State("mp-mask-folder", "value"),
    State({"type": "mp-img", "index": ALL}, "value"),
    State({"type": "mp-mask", "index": ALL}, "value"),
    State({"type": "mp-row", "index": ALL}, "value"),
    State({"type": "mp-col", "index": ALL}, "value"),
    State("mp-canvas-rows", "value"),
    State("mp-canvas-cols", "value"),
    State("mp-output-folder", "value"),
    State("mp-output-stem", "value"),
    prevent_initial_call=True,
)
def run_stitch(n_clicks, data_folder, mask_folder, imgs, masks, rows, cols,
               canvas_rows, canvas_cols, output_folder, stem):
    if not n_clicks:
        raise PreventUpdate

    def fail(msg):
        return f"✘ {msg}", no_update, no_update

    if not imgs or any(not f for f in imgs):
        return fail("Choose an image for every position.")
    if not output_folder:
        return fail("Choose an output folder.")
    if not os.path.isdir(output_folder):
        return fail(f"Output folder not found: {output_folder}")
    stem = (stem or "").strip() or "stitched"
    if os.sep in stem:
        return fail("File name must not contain a path separator.")
    if (canvas_rows is None) != (canvas_cols is None):
        return fail("Set both canvas Rows and Cols, or leave both blank (auto).")

    try:
        images = [load_image_from_disk(os.path.join(data_folder, f)) for f in imgs]
        mask_arrays = [
            load_mask_file(os.path.join(mask_folder, m)) if m else None for m in masks
        ]
        canvas = (canvas_rows, canvas_cols) if canvas_rows is not None else None
        stitched, coverage = stitch_canvas(images, mask_arrays, list(zip(rows, cols)), canvas)
    except Exception as exc:
        return fail(str(exc))

    tiff_path = os.path.join(output_folder, f"{stem}.tiff")
    cov_path = os.path.join(output_folder, f"{stem}_coverage.npy")
    unc_path = os.path.join(output_folder, f"{stem}_uncovered.npy")
    existed = [os.path.basename(p) for p in (tiff_path, cov_path, unc_path) if os.path.exists(p)]
    try:
        write_float32_tiff(tiff_path, stitched)
        np.save(cov_path, coverage)
        np.save(unc_path, coverage == 0)
    except Exception as exc:
        return fail(f"Could not write output: {exc}")

    counts = np.bincount(coverage.ravel())
    cov_text = ", ".join(f"{k}×: {100 * v / coverage.size:.1f}%" for k, v in enumerate(counts))
    status = (
        f"✔ Wrote {os.path.basename(tiff_path)}, {os.path.basename(cov_path)} and "
        f"{os.path.basename(unc_path)} ({stitched.shape[0]} × {stitched.shape[1]})\n"
        f"Coverage: {cov_text}"
    )
    if existed:
        status += f"\n(overwrote {', '.join(existed)})"

    fig_img = _heatmap(stitched, f"Stitched image (log scale; preview every {_PREVIEW_STEP}nd pixel)",
                       log=True, colorscale="Viridis", colorbar_title="I")
    fig_cov = _heatmap(coverage, "Coverage (number of positions per pixel)",
                       log=False, colorscale="Greys", colorbar_title="N")
    return status, fig_img, fig_cov


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Stitch every position set in a folder (background job)
# ─────────────────────────────────────────────────────────────────────────────

_BATCH_PROGRESS = [
    Output("mp-batch-progress", "value"),
    Output("mp-batch-progress", "label"),
    Output("mp-batch-progress-text", "children"),
    Output("mp-batch-log", "children"),
]


@callback(
    output=_BATCH_PROGRESS,
    inputs=Input("mp-batch-btn", "n_clicks"),
    state=[
        State("mp-data-folder", "value"),
        State("mp-batch-recursive", "value"),
        State("mp-mask-folder", "value"),
        State({"type": "mp-mask", "index": ALL}, "value"),
        State({"type": "mp-row", "index": ALL}, "value"),
        State({"type": "mp-col", "index": ALL}, "value"),
        State("mp-canvas-rows", "value"),
        State("mp-canvas-cols", "value"),
        State("mp-output-folder", "value"),
    ],
    background=True,
    progress=_BATCH_PROGRESS,
    running=[(Output("mp-batch-btn", "disabled"), True, False)],
    prevent_initial_call=True,
)
def run_stitch_folder(set_progress, n_clicks, data_folder, recursive, mask_folder, masks,
                      rows, cols, canvas_rows, canvas_cols, output_folder):
    if not n_clicks:
        raise PreventUpdate
    if not output_folder or not os.path.isdir(output_folder):
        return 0, "", "✘ Choose an existing output folder.", ""
    if (canvas_rows is None) != (canvas_cols is None):
        return 0, "", "✘ Set both canvas Rows and Cols, or leave both blank (auto).", ""
    try:
        mask_arrays = [
            load_mask_file(os.path.join(mask_folder, m)) if m else None for m in (masks or [])
        ]
    except Exception as exc:
        return 0, "", f"✘ Could not load a mask: {exc}", ""

    start = time.time()

    def _progress(i, total, log):
        set_progress((int(100 * i / total), f"{i}/{total}",
                      f"{i}/{total} sets — elapsed {time.time() - start:.1f}s", "\n".join(log)))

    try:
        log = stitch_folder(
            data_folder,
            recursive=bool(recursive and "recursive" in recursive),
            masks=mask_arrays,
            offsets=list(zip(rows, cols)),
            canvas_shape=(canvas_rows, canvas_cols) if canvas_rows is not None else None,
            output_folder=output_folder,
            load_image=load_image_from_disk,
            progress_cb=_progress,
        )
    except Exception as exc:
        return 0, "", f"✘ {exc}", ""

    n_ok = sum(line.startswith("✔") for line in log)
    n_skip = len(log) - n_ok
    summary = f"Done — {n_ok} stitched, {n_skip} skipped, in {time.time() - start:.1f}s"
    return 100, f"{len(log)}/{len(log)}", summary, "\n".join(log)
