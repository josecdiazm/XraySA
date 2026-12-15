"""
Dash layout for the Multi-position tab: combine detector images taken
with the detector at several positions (e.g. shifted to fill Pilatus
module gaps).

Canvas stitch: place each position's image on a common pixel canvas at
an integer (row, col) offset and average the unmasked pixels; writes a
float32 TIFF plus a coverage-count .npy.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc

from tabs._shared import folder_picker

_SECTION_STYLE = {
    "backgroundColor": "#f8f9fa",
    "borderRadius": "6px",
    "padding": "14px 18px",
    "marginBottom": "16px",
}
_HINT_STYLE = {"fontSize": "0.8rem", "color": "#6c757d", "marginTop": "6px"}


def _drop_zone(upload_id, text):
    """Multi-file drag & drop styled like the Scattering 2D & 1D uploads."""
    return dcc.Upload(
        id=upload_id,
        children=html.Div(["Drag & drop or ", html.A(text)],
                          style={"textAlign": "center", "padding": "12px", "color": "#6c757d"}),
        style={"border": "2px dashed #ced4da", "borderRadius": "6px",
               "cursor": "pointer", "marginTop": "6px"},
        multiple=True,
    )


def _section(title, *children):
    return html.Div(
        [html.H6(title, style={"marginBottom": "12px", "color": "#495057"}), *children],
        style=_SECTION_STYLE,
    )


def layout():
    return dbc.Container(
        fluid=True,
        children=[
            dcc.Store(id="mp-files-store", data={"images": [], "masks": []}),
            # Temp folders holding the dropped images / masks.
            dcc.Store(id="mp-data-folder"),
            dcc.Store(id="mp-mask-folder"),

            html.P(
                "Combine detector images taken at several detector positions. "
                "Canvas stitch places each image on a common pixel canvas at an "
                "integer (row, col) offset and averages the unmasked pixels "
                "(0 where no position covers a pixel).",
                style={"color": "#6c757d"},
            ),
            html.Hr(style={"marginTop": "4px"}),

            dbc.Row([
                # ── Left column: controls ─────────────────────────────────
                dbc.Col(
                    [
                        _section(
                            "📂 Files",
                            html.Div("Images (one sample's positions)",
                                     style={"fontSize": "0.85rem", "marginBottom": "4px"}),
                            _drop_zone("mp-img-upload", "select image files"),
                            html.Div("Masks (.npy / .msk / .edf)",
                                     style={"fontSize": "0.85rem", "margin": "8px 0 4px"}),
                            _drop_zone("mp-mask-upload", "select mask files"),
                            html.Div("A new drop replaces the previous images (or masks).",
                                     style=_HINT_STYLE),
                            html.Div(id="mp-load-status", style=_HINT_STYLE),
                        ),

                        _section(
                            "📍 Positions",
                            html.Div([
                                html.Span("Number of positions", style={"marginRight": "8px"}),
                                dcc.Input(id="mp-npos", type="number", value=3, min=1, max=8,
                                          step=1, style={"width": "70px", "marginRight": "10px"}),
                                dbc.Button("28-ID Pilatus 3-pos preset", id="mp-preset-btn",
                                           color="secondary", outline=True, size="sm",
                                           title="3 positions, offsets (54,54)/(0,0)/(27,27), canvas "
                                                 "1733 × 1529, masks pos0→Mask_pos1_ext_BS.npy, "
                                                 "pos1→Mask_pos2…, pos2→Mask_pos3… (from stitch_pilatus.py)"),
                            ], style={"marginBottom": "10px"}),
                            html.Div(id="mp-positions"),
                            html.Div(
                                "Masks: non-zero = bad pixel. Offsets are the canvas "
                                "(row, col) of each image's top-left pixel.",
                                style=_HINT_STYLE,
                            ),
                        ),

                        _section(
                            "🧩 Canvas",
                            html.Div([
                                html.Span("Rows", style={"marginRight": "6px"}),
                                dcc.Input(id="mp-canvas-rows", type="number", placeholder="auto",
                                          min=1, step=1, style={"width": "90px", "marginRight": "14px"}),
                                html.Span("Cols", style={"marginRight": "6px"}),
                                dcc.Input(id="mp-canvas-cols", type="number", placeholder="auto",
                                          min=1, step=1, style={"width": "90px"}),
                            ]),
                            html.Div("Blank = smallest canvas holding every image at its offset.",
                                     style=_HINT_STYLE),
                        ),

                        _section(
                            "💾 Output",
                            folder_picker("mp-output-folder", "/path/to/output"),
                            html.Div([
                                html.Span("File name", style={"marginRight": "8px"}),
                                dcc.Input(id="mp-output-stem", type="text", value="stitched",
                                          style={"width": "220px"}),
                            ], style={"marginTop": "8px"}),
                            html.Div("Writes <name>.tiff (float32), <name>_coverage.npy "
                                     "(positions per pixel) and <name>_uncovered.npy (True where "
                                     "no position covers; OR it with the stitched-image mask).",
                                     style=_HINT_STYLE),
                            dbc.Button("Stitch", id="mp-stitch-btn", color="primary",
                                       size="sm", className="mt-2"),
                            dcc.Loading(html.Div(id="mp-stitch-status",
                                                 style={"fontSize": "0.85rem", "marginTop": "8px",
                                                        "whiteSpace": "pre-wrap"})),
                        ),

                        _section(
                            "🗂️ Stitch all samples in folder",
                            html.Div(
                                "Finds every position set of TIFF/EDF/CBF images in this folder (files whose names "
                                "differ only in their pos<N> token) and stitches each with the dropped masks, "
                                "offsets and canvas above (position i ↔ pos<i>; the image dropdowns are "
                                "ignored). Writes <sample>_sum.tiff (+ _coverage / _uncovered .npy) "
                                "to the Output folder; sets with a missing or extra position are skipped.",
                                style={**_HINT_STYLE, "marginTop": "0", "marginBottom": "8px"},
                            ),
                            folder_picker("mp-batch-folder", "/path/to/Data"),
                            dcc.Checklist(
                                id="mp-batch-recursive",
                                options=[{"label": " Include subfolders (e.g. Data/<sample>/dark_sub)",
                                          "value": "recursive"}],
                                value=["recursive"],
                                inputStyle={"marginRight": "4px"},
                                style={"margin": "8px 0", "fontSize": "0.9rem"},
                            ),
                            dbc.Button("Stitch all samples", id="mp-batch-btn", color="primary",
                                       size="sm"),
                            dbc.Progress(id="mp-batch-progress", value=0, label="",
                                         striped=True, animated=True, className="mt-2",
                                         style={"height": "18px"}),
                            html.Div(id="mp-batch-progress-text", style=_HINT_STYLE),
                            html.Pre(id="mp-batch-log",
                                     style={"fontSize": "0.75rem", "maxHeight": "260px",
                                            "overflowY": "auto", "whiteSpace": "pre-wrap",
                                            "marginTop": "6px"}),
                        ),
                    ],
                    width=4,
                    style={"overflowY": "auto", "maxHeight": "92vh", "paddingRight": "8px"},
                ),

                # ── Right column: previews ────────────────────────────────
                dbc.Col(
                    [
                        dcc.Graph(id="mp-stitched-graph", style={"height": "520px"}),
                        dcc.Graph(id="mp-coverage-graph", style={"height": "420px"}),
                    ],
                    width=8,
                ),
            ]),
        ],
    )


layout = layout()
