"""
Dash layout for the PDF Reduction tab: one sample .chi (plus an optional
background .chi) -> I(Q), S(Q), F(Q), G(r) through diffpy.pdfgetx (the
PDFgetX3 library). diffpy.pdfgetx is licensed separately and installed
by the user; without it the tab only shows how to get it.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc

from tabs._shared import folder_picker
from utils.pdf_utils import DATAFORMATS, DEFAULTS, HAS_PDFGETX, PDFGETX_VERSION
from utils.pdfdiff_utils import MARKERS as DIFF_MARKERS, S_WINDOW as DIFF_S_WINDOW

_SECTION_STYLE = {
    "backgroundColor": "#f8f9fa",
    "borderRadius": "6px",
    "padding": "14px 18px",
    "marginBottom": "16px",
}
_HINT_STYLE = {"fontSize": "0.8rem", "color": "#6c757d", "marginTop": "6px"}
_UPLOAD_STYLE = {
    "borderWidth": "1px", "borderStyle": "dashed", "borderRadius": "6px",
    "textAlign": "center", "padding": "10px", "cursor": "pointer",
    "fontSize": "0.85rem", "backgroundColor": "white",
}

# (key, label, slider min, slider max, slider step) for the live sliders.
# qmax / qmaxinst slider maxima follow the loaded data's Q range.
SLIDER_PARAMS = [
    ("bgscale",  "bgscale",  0.0, 2.0, 0.005),
    ("qmax",     "qmax",     1.0, 30.0, 0.05),
    ("qmaxinst", "qmaxinst", 1.0, 30.0, 0.05),
    ("rpoly",    "rpoly",    0.3, 3.0, 0.05),
]
FIELD_PARAMS = ["qmin", "rmin", "rmax", "rstep"]


def _section(title, *children):
    return html.Div(
        [html.H6(title, style={"marginBottom": "12px", "color": "#495057"}), *children],
        style=_SECTION_STYLE,
    )


def _slider_row(key, label, lo, hi, step):
    return html.Div([
        html.Div([
            html.Span(label, style={"width": "80px", "display": "inline-block",
                                    "fontSize": "0.9rem"}),
            dcc.Input(id=f"pdf-{key}", type="number", value=DEFAULTS[key], step="any",
                      debounce=True, style={"width": "90px"}),
        ]),
        dcc.Slider(id=f"pdf-{key}-slider", min=lo, max=hi, step=step, value=DEFAULTS[key],
                   marks=None, updatemode="drag",
                   tooltip={"placement": "bottom", "always_visible": False}),
    ], style={"marginBottom": "6px"})


def _field(key):
    return html.Div([
        html.Span(key, style={"width": "60px", "display": "inline-block", "fontSize": "0.9rem"}),
        dcc.Input(id=f"pdf-{key}", type="number", value=DEFAULTS[key], step="any",
                  debounce=True, style={"width": "80px"}),
    ], style={"display": "inline-block", "marginRight": "14px", "marginBottom": "6px"})


def _missing_notice():
    return dbc.Alert([
        html.H6("diffpy.pdfgetx is not installed", className="alert-heading"),
        html.P(
            "This tab runs PDFgetX3's library, diffpy.pdfgetx, which is free for "
            "academic research but licensed separately (not part of XraySA). "
            "Request it at diffpy.org/products/pdfgetx.html, then install the wheel "
            "into the Python environment that runs this app:",
            style={"marginBottom": "6px"},
        ),
        html.Code("pip install --find-links=<download folder> diffpy_pdfgetx"),
        html.P("and restart the app.", style={"marginTop": "6px", "marginBottom": "0"}),
    ], color="warning")


def _plot_card(gid, title, height="360px"):
    """A plot in a titled card, like the Scattering 2D & 1D tab's."""
    return dbc.Card([
        dbc.CardHeader(title),
        dbc.CardBody(dcc.Graph(
            id=gid, style={"height": height},
            config={"displayModeBar": True,
                    "toImageButtonOptions": {"format": "png", "scale": 4}},
        )),
    ])


def _diff_role(role, title, *, water=False):
    """Dropdown + editable composition (+ λ) + K readout for one input file."""
    small = {"fontSize": "0.85rem", "marginRight": "6px"}
    rows = [
        dcc.Dropdown(id=f"pdfd-{role}", placeholder="choose a .gr file", clearable=water,
                     style={"fontSize": "0.85rem", "marginBottom": "6px"}),
        html.Div([
            html.Span("Composition", style=small),
            dcc.Input(id=f"pdfd-comp-{role}", type="text", debounce=True,
                      placeholder="from the file's header / .cfg", style={"flex": "1"}),
        ], style={"display": "flex", "alignItems": "center", "marginBottom": "4px"}),
        html.Div(id=f"pdfd-comp-src-{role}", style={**_HINT_STYLE, "marginTop": "0"}),
    ]
    if not water:
        rows.append(html.Div([
            html.Span("λ (H₂O per S)", style=small),
            dcc.Input(id=f"pdfd-lam-{role}", type="number", value=0, step="any",
                      debounce=True, style={"width": "80px"}),
        ], style={"display": "flex", "alignItems": "center", "marginTop": "4px"}))
    rows.append(html.Div(id=f"pdfd-k-{role}", style={"fontSize": "0.9rem", "marginTop": "6px",
                                                     "fontWeight": "600"}))
    return _section(title, *rows)


def _differences_panel():
    marker_txt = ", ".join(f"{m:g}" for m in DIFF_MARKERS)
    return html.Div([
        html.Hr(style={"marginTop": "24px"}),
        html.H5("PDF Differences", style={"color": "#495057"}),
        html.P(
            "ΔG(r) = s·K_M·G_M − K_H·G_H − (λ_M − λ_H)·w·K_w·G_water on the common r grid, "
            "with K = (Σnᵢ Zᵢ)² / Σnᵢ per formula unit (per sulfonate) from each file's "
            "reduction composition. The files must share the r grid and qmin, qmax, "
            "qmaxinst and rpoly.",
            style={"color": "#6c757d"},
        ),
        dcc.Store(id="pdfd-folder-store"),
        dbc.Row([
            dbc.Col([
                _section(
                    "📂 .gr files",
                    folder_picker("pdfd-folder", "/path/to/processed .gr files"),
                    dbc.Button("Load", id="pdfd-load-btn", color="primary", size="sm",
                               className="mt-2"),
                    html.Div(id="pdfd-load-status", style=_HINT_STYLE),
                ),
                _diff_role("m", "Sample (ion form M)"),
                _diff_role("h", "Reference (H form)"),
                _diff_role("w", "Water (optional)", water=True),
                _section(
                    "⚖️ Internal standard and water factor",
                    dcc.Checklist(id="pdfd-use-s",
                                  options=[{"label": " Internal standard s (fit s·K_M·G_M to "
                                                     "K_H·G_H over the window)", "value": "on"}],
                                  value=["on"], inputStyle={"marginRight": "4px"},
                                  style={"fontSize": "0.9rem", "marginBottom": "6px"}),
                    html.Div([
                        html.Span("Window (Å)", style={"fontSize": "0.85rem", "marginRight": "6px"}),
                        dcc.Input(id="pdfd-s-lo", type="number", value=DIFF_S_WINDOW[0],
                                  step="any", debounce=True, style={"width": "70px"}),
                        html.Span("–", style={"margin": "0 4px"}),
                        dcc.Input(id="pdfd-s-hi", type="number", value=DIFF_S_WINDOW[1],
                                  step="any", debounce=True, style={"width": "70px"}),
                    ], style={"display": "flex", "alignItems": "center"}),
                    html.Div(id="pdfd-s-info", style={"fontSize": "0.85rem", "marginTop": "8px",
                                                      "padding": "6px 8px", "borderRadius": "4px",
                                                      "whiteSpace": "pre-wrap"}),
                    html.Div([
                        html.Span("Water factor w", style={"fontSize": "0.85rem",
                                                           "marginRight": "6px"}),
                        dcc.Input(id="pdfd-wfac", type="number", value=1, step="any",
                                  debounce=True, style={"width": "90px"}),
                    ], style={"display": "flex", "alignItems": "center", "marginTop": "10px"}),
                    html.Div(id="pdfd-wfac-src", style=_HINT_STYLE),
                    html.Div("k = ⟨f²⟩/(⟨f²⟩ + C) over Q 15–20 Å⁻¹ (coherent fraction; needs "
                             "xraylib). s_k = k_H/k_M is the Compton prediction for s; w = k_H/k_w "
                             "scales the water term.", style=_HINT_STYLE),
                ),
                _section(
                    "💾 Save",
                    folder_picker("pdfd-output-folder", "/path/to/output"),
                    dcc.Checklist(id="pdfd-overwrite",
                                  options=[{"label": " Overwrite existing files",
                                            "value": "overwrite"}],
                                  value=[], inputStyle={"marginRight": "4px"},
                                  style={"margin": "8px 0", "fontSize": "0.9rem"}),
                    html.Div("Writes <M>_minus_<H>_diff.gr (header: inputs, compositions, "
                             "K, λ, settings) and a .csv of every curve.", style=_HINT_STYLE),
                    dbc.Button("Save", id="pdfd-save-btn", color="primary", size="sm",
                               className="mt-2"),
                    html.Div(id="pdfd-save-status", style={"fontSize": "0.85rem",
                                                           "marginTop": "8px",
                                                           "whiteSpace": "pre-wrap"}),
                ),
            ], width=4),
            dbc.Col([
                html.Div(id="pdfd-status", style={"fontSize": "0.85rem", "marginBottom": "6px",
                                                  "whiteSpace": "pre-wrap"}),
                dbc.Row([
                    dbc.Col(_plot_card("pdfd-kg-graph", "s·K_M·G_M and K_H·G_H"), width=6),
                    dbc.Col(_plot_card("pdfd-water-graph",
                                       "Water term (λ_M − λ_H)·w·K_w·G_water"), width=6),
                ], className="g-3 mb-3"),
                dcc.Checklist(id="pdfd-markers",
                              options=[{"label": f" Markers at {marker_txt} Å", "value": "show"}],
                              value=["show"], inputStyle={"marginRight": "4px"},
                              style={"fontSize": "0.9rem", "marginBottom": "6px"}),
                _plot_card("pdfd-diff-graph", "ΔG(r)", height="420px"),
            ], width=8),
        ]),
    ])


def layout():
    if not HAS_PDFGETX:
        return dbc.Container(fluid=True, children=[
            html.Div(_missing_notice(), style={"marginTop": "16px"}),
            _differences_panel(),
        ])

    graph = _plot_card

    return dbc.Container(
        fluid=True,
        children=[
            dcc.Store(id="pdf-sample-store"),
            dcc.Store(id="pdf-bg-store"),

            html.P(
                f"Reduce one sample's 1-D pattern to I(Q), S(Q), F(Q) and G(r) with "
                f"diffpy.pdfgetx {PDFGETX_VERSION} (PDFgetX3, x-ray mode). Results are "
                f"identical to the pdfgetx3 command line with the same settings.",
                style={"color": "#6c757d"},
            ),
            html.Hr(style={"marginTop": "4px"}),

            dbc.Row([
                # ── Left column: controls ─────────────────────────────────
                dbc.Col(
                    [
                        _section(
                            "📄 Data",
                            dcc.Upload(id="pdf-sample-upload", style=_UPLOAD_STYLE,
                                       children=html.Div(["Sample .chi: drop or ",
                                                          html.A("select")])),
                            html.Div(id="pdf-sample-status", style=_HINT_STYLE),
                            html.Div([
                                dcc.Upload(id="pdf-bg-upload",
                                           style={**_UPLOAD_STYLE, "flex": "1"},
                                           children=html.Div(["Background .chi (optional): "
                                                              "drop or ", html.A("select")])),
                                dbc.Button("✕", id="pdf-bg-clear-btn", color="secondary",
                                           outline=True, size="sm", title="Remove background",
                                           style={"marginLeft": "6px"}),
                            ], style={"display": "flex", "alignItems": "center",
                                      "marginTop": "10px"}),
                            html.Div(id="pdf-bg-status", style=_HINT_STYLE),
                            html.Div([
                                html.Span("x axis", style={"marginRight": "8px",
                                                           "fontSize": "0.9rem"}),
                                dcc.Dropdown(
                                    id="pdf-dataformat", value="QA", clearable=False,
                                    options=[{"label": f"{lbl} [{k}]", "value": k}
                                             for k, lbl in DATAFORMATS.items()],
                                    style={"width": "180px", "fontSize": "0.85rem"},
                                ),
                            ], style={"display": "flex", "alignItems": "center",
                                      "marginTop": "10px"}),
                            html.Div("Set from the .chi header when it has "
                                     "pdfgetx3_dataformat (XraySA exports do).",
                                     style=_HINT_STYLE),
                        ),

                        _section(
                            "⚗️ Composition",
                            dcc.Input(id="pdf-composition", type="text", debounce=True,
                                      value=DEFAULTS["composition"],
                                      placeholder="e.g. Ni or C10H16O5S",
                                      style={"width": "100%"}),
                            html.Div("Stoichiometry for the x-ray form factors; only the "
                                     "ratios matter.", style=_HINT_STYLE),
                        ),

                        _section(
                            "🎚️ Parameters",
                            *[_slider_row(*p) for p in SLIDER_PARAMS],
                            html.Div([_field(k) for k in FIELD_PARAMS],
                                     style={"marginTop": "8px"}),
                            html.Div("Q in Å⁻¹, r in Å. bgscale is used only with a "
                                     "background. qmax ≤ qmaxinst.", style=_HINT_STYLE),
                        ),

                        _section(
                            "💾 Save",
                            folder_picker("pdf-output-folder", "/path/to/output"),
                            html.Div([
                                html.Span("File name", style={"marginRight": "8px"}),
                                dcc.Input(id="pdf-output-stem", type="text",
                                          placeholder="sample name",
                                          style={"width": "240px"}),
                            ], style={"marginTop": "8px"}),
                            html.Div("Writes <name>.iq/.sq/.fq/.gr (pdfgetx3 format) and "
                                     "<name>.cfg with every setting (pdfgetx3 -c <name>.cfg "
                                     "redoes it next to the .chi files). Existing files "
                                     "are overwritten.", style=_HINT_STYLE),
                            dbc.Button("Save", id="pdf-save-btn", color="primary",
                                       size="sm", className="mt-2"),
                            html.Div(id="pdf-save-status",
                                     style={"fontSize": "0.85rem", "marginTop": "8px",
                                            "whiteSpace": "pre-wrap"}),
                        ),
                    ],
                    width=4,
                    style={"overflowY": "auto", "maxHeight": "92vh", "paddingRight": "8px"},
                ),

                # ── Right column: plots ───────────────────────────────────
                dbc.Col(
                    [
                        html.Div(id="pdf-status", style={"fontSize": "0.85rem",
                                                         "marginBottom": "6px"}),
                        dbc.Row([
                            dbc.Col(graph("pdf-iq-graph", "I(Q): sample and scaled background"),
                                    width=6),
                            dbc.Col(graph("pdf-sq-graph", "S(Q)"), width=6),
                        ], className="g-3 mb-3"),
                        dbc.Row([
                            dbc.Col(graph("pdf-fq-graph", "F(Q)"), width=6),
                            dbc.Col(graph("pdf-gr-graph", "G(r)"), width=6),
                        ], className="g-3"),
                    ],
                    width=8,
                ),
            ]),
            _differences_panel(),
        ],
    )


layout = layout()
