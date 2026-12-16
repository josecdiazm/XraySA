
"""
Dash layout for the SWAXS Merging tab: a single RAW-style "Profiles"
workspace — load files (folder or drag-and-drop) into one list, click
rows to select them, tune each row's q range / scale / offset inline,
and Average / Subtract / Merge / Save / Remove whatever's selected. All
per-row interaction and the main plot are rendered by callbacks in
callbacks/callbacks_merging.py from a single dcc.Store; this file only
lays out the static shell.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc

from tabs._shared import folder_picker

_PANEL_HEIGHT = 650  # the plot's height, RAW-style
_LIST_HEIGHT = round(_PANEL_HEIGHT / 1.1 / 1.05)  # the scrolling file list is a bit shorter

_SECTION_STYLE = {
    "backgroundColor": "#f8f9fa",
    "borderRadius": "6px",
    "padding": "14px 18px",
    "marginBottom": "16px",
}


def _section(title, *children):
    return html.Div(
        [html.H6(title, style={"marginBottom": "12px", "color": "#495057"}), *children],
        style=_SECTION_STYLE,
    )


def _profiles_workspace():
    return _section(
        "📊 Profiles",

        dcc.Store(id="merge-profile-store", data=[]),
        dcc.Store(id="merge-upload-tempdir-store", data=None),

        folder_picker("merge-folder-input", "/path/to/profiles"),
        dbc.Button(
            "Load Folder", id="merge-load-folder-btn",
            color="primary", size="sm", className="mt-2",
        ),
        html.Div(id="merge-folder-status",
                 style={"fontSize": "0.85rem", "color": "#495057", "marginTop": "8px"}),

        dcc.Upload(
            id="merge-upload-files",
            children=html.Div(
                ["Or drag & drop files here, or ", html.A("select files")],
                style={"textAlign": "center", "padding": "14px", "color": "#6c757d"},
            ),
            style={
                "border": "2px dashed #ced4da",
                "borderRadius": "6px",
                "cursor": "pointer",
                "marginTop": "8px",
            },
            multiple=True,
        ),

        html.Div("Exclude files containing (applied at load time):",
                 style={"fontSize": "0.8rem", "color": "#6c757d", "marginTop": "10px"}),
        dcc.Input(
            id="merge-exclude-input", type="text",
            placeholder="e.g. dry, beamstop", debounce=True,
            style={"width": "100%"},
        ),

        html.Hr(),

        dbc.Row([
            # Left: the accumulating file list (its own scrollable panel,
            # matching the plot's height, RAW-style) plus the action buttons.
            dbc.Col([
                html.Div([
                    html.Button(
                        "☐", id="merge-select-all-btn", n_clicks=0,
                        style={
                            "border": "1px solid #ced4da", "background": "#f8f9fa",
                            "cursor": "pointer", "fontSize": "0.85rem", "lineHeight": "1",
                            "padding": "2px 6px", "borderRadius": "3px", "marginRight": "6px",
                        },
                        title="Select all / Deselect all",
                    ),
                    html.Span("Select all", style={"fontSize": "0.75rem", "color": "#6c757d", "marginRight": "14px"}),

                    html.Button(
                        "👁", id="merge-toggle-visible-btn", n_clicks=0,
                        style={
                            "border": "1px solid #ced4da", "background": "#f8f9fa",
                            "cursor": "pointer", "fontSize": "0.85rem", "lineHeight": "1",
                            "padding": "2px 6px", "borderRadius": "3px", "marginRight": "6px",
                        },
                        title="Show/hide all selected",
                    ),
                    html.Span("Show/hide selected", style={"fontSize": "0.75rem", "color": "#6c757d"}),
                ], style={"display": "flex", "alignItems": "center", "marginBottom": "4px"}),

                html.Div(
                    id="merge-profile-list",
                    style={
                        "height": f"{_LIST_HEIGHT}px", "overflowY": "auto",
                        "marginBottom": "10px", "border": "1px solid #dee2e6",
                        "borderRadius": "4px", "padding": "6px", "backgroundColor": "#ffffff",
                    },
                ),

                dbc.Row([
                    dbc.Col(dbc.Button("Save", id="merge-save-btn", color="secondary", size="sm", className="w-100"), width=4),
                    dbc.Col(dbc.Button("Average", id="merge-average-btn", color="success", size="sm", className="w-100"), width=4),
                    dbc.Col(dbc.Button("Remove", id="merge-remove-btn", color="danger", size="sm", className="w-100"), width=4),
                ], className="g-2 mb-2"),
                dbc.Row([
                    dbc.Col(dbc.Button("Subtract", id="merge-subtract-btn", color="warning", size="sm", className="w-100"), width=4),
                    dbc.Col(dbc.Button("Merge", id="merge-merge-btn", color="primary", size="sm", className="w-100"), width=4),
                    dbc.Col(
                        dcc.Input(id="merge-splice-q-input", type="number", step="any",
                                  placeholder="Splice q =", style={"width": "100%"}),
                        width=4,
                    ),
                ], className="g-2 mb-2"),

                html.Div(id="merge-status",
                         style={"fontSize": "0.85rem", "color": "#495057", "marginBottom": "10px"}),
            ], width=5),

            # Right: the shared plot.
            dbc.Col([
                dcc.Graph(
                    id="merge-graph",
                    style={"height": f"{_PANEL_HEIGHT}px"},
                    config={"displayModeBar": True},
                ),
            ], width=7),
        ]),
    )


def _combine_passes_section():
    hint = {"fontSize": "0.8rem", "color": "#6c757d", "marginTop": "6px"}
    return _section(
        "🔁 Combine passes",

        dcc.Store(id="comb-groups-store"),
        dcc.Store(id="comb-metrics-store"),

        html.Div(
            "Groups repeated passes of each sample (.chi files; sample = filename up to "
            "_YYYYMMDD-HHMMSS_), checks they share the Q grid and integration settings "
            "(poni, mask, polarization, npt, wavelength), compares them (scale = median "
            "I2/I1 over Q 15–25; shape RMS = rms(I2/(scale·I1) − 1) over Q 0.5–25 and "
            "0.5–3) and writes <sample>_avg.chi, the plain mean of the ticked files. "
            "With more than two passes, each is compared to the first ticked one.",
            style={**hint, "marginTop": "0", "marginBottom": "8px"},
        ),
        folder_picker("comb-folder-input", "/path/to/integrated .chi files"),
        html.Div("Exclude files containing (comma-separated):",
                 style={"fontSize": "0.8rem", "color": "#6c757d", "marginTop": "8px"}),
        dcc.Input(id="comb-exclude-input", type="text", placeholder="e.g. dry, Kapton",
                  debounce=True, style={"width": "100%"}),
        dbc.Button("Load", id="comb-load-btn", color="primary", size="sm", className="mt-2"),
        html.Div(id="comb-load-status", style={**hint, "whiteSpace": "pre-wrap"}),
        html.Div(id="comb-check-status", style={"fontSize": "0.85rem", "marginTop": "6px",
                                                "whiteSpace": "pre-wrap"}),

        html.Div(id="comb-table", style={"maxHeight": "520px", "overflowY": "auto",
                                         "marginTop": "10px", "border": "1px solid #dee2e6",
                                         "borderRadius": "4px", "backgroundColor": "white"}),
        html.Div("Yellow rows: 1 or more than 2 passes (repeats/redos); untick files to "
                 "leave them out. Amber cell = look at the plot before averaging: shape RMS "
                 "0.15–0.3 %, low-Q RMS 0.25–0.6 % or |ε| > 0.1 %. Red cell = don't "
                 "average as is: shape RMS > 0.3 %, low-Q RMS > 0.6 % or |scale − 1| > 5 % "
                 "(check scale against the drift trend on the time plot). "
                 "ε: fit of Iₙ(Q) ≈ s·I₁(Q(1+ε)) over Q 0.5–25 (a global Q-scale shift), "
                 "with the shape RMS left after it. The metrics CSV also has the backbone "
                 "peak shift (qₙ/q₁ − 1 of the maximum in Q 1.0–1.3 Å⁻¹).",
                 style=hint),

        dbc.Row([
            dbc.Col([
                html.Div([
                    html.Span("Sample", style={"marginRight": "8px", "fontSize": "0.9rem"}),
                    dcc.Dropdown(id="comb-plot-sample", clearable=False,
                                 style={"flex": "1", "fontSize": "0.85rem"}),
                ], style={"display": "flex", "alignItems": "center", "marginTop": "12px"}),
                dcc.Graph(id="comb-overlay-graph", style={"height": "360px"}),
                dcc.RadioItems(
                    id="comb-diff-mode", value="scaled",
                    options=[{"label": " Scale-corrected Iₙ/(scaleₙ·I₁) − 1 (%)", "value": "scaled"},
                             {"label": " After Q-shift fit Iₙ/(s·I₁(Q(1+ε))) − 1 (%)", "value": "qshift"},
                             {"label": " Raw (Iₙ − I₁)/2", "value": "raw"}],
                    inline=True, inputStyle={"marginRight": "4px"},
                    labelStyle={"marginRight": "16px", "fontSize": "0.85rem"},
                ),
                dcc.Graph(id="comb-diff-graph", style={"height": "300px"}),
            ], width=7),
            dbc.Col([
                dcc.Graph(id="comb-summary-graph", style={"height": "420px", "marginTop": "12px"}),
            ], width=5),
        ]),

        html.Hr(),
        html.Div("Output folder", style={"fontSize": "0.85rem", "marginBottom": "4px"}),
        folder_picker("comb-output-folder", "/path/to/output"),
        dcc.Checklist(id="comb-overwrite", options=[{"label": " Overwrite existing files",
                                                     "value": "overwrite"}],
                      value=[], inputStyle={"marginRight": "4px"},
                      style={"margin": "8px 0", "fontSize": "0.9rem"}),
        html.Div([
            dbc.Button("Write <sample>_avg.chi", id="comb-write-btn", color="success", size="sm",
                       className="me-2"),
            dbc.Button("Export metrics CSV", id="comb-csv-btn", color="secondary", size="sm"),
        ]),
        html.Div(id="comb-output-status", style={"fontSize": "0.85rem", "marginTop": "8px",
                                                 "whiteSpace": "pre-wrap"}),
    )


def layout():
    return dbc.Container(
        fluid=True,
        children=[

            html.P(
                "Load 1-D profiles, select rows to tune their q range / scale / "
                "offset, and Average, Subtract, Merge, Save, or Remove whatever's "
                "selected — averaged/subtracted/merged results are appended back "
                "into the same list as new profiles.",
                style={"color": "#6c757d"},
            ),
            html.Hr(style={"marginTop": "4px"}),

            _profiles_workspace(),
            _combine_passes_section(),
        ],
    )


layout = layout()
