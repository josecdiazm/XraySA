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
from utils.compton_utils import (
    DEFAULT_ENERGY_KEV, DETECTOR_PRESETS, HAS_XRAYLIB, SENSORS, XRAYLIB_NOTE,
)
from utils.explicit_pdf_utils import DEFAULT_DENSITY, DEFAULT_THICKNESS_MM
from utils.grcompare_utils import (
    BOND_AREA_WINDOW as GRC_AREA_WINDOW, BOND_FIT_WINDOW as GRC_FIT_WINDOW, MARKERS as GRC_MARKERS,
    R_RANGE as GRC_R_RANGE,
)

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


def _num(id_, value, width="70px"):
    return dcc.Input(id=id_, type="number", value=value, step="any", debounce=True,
                     style={"width": width})


CX_FIT_FROM = 12.0      # default start of the high-Q window for the alpha fit (Å⁻¹)


def _corrections_section():
    """
    Mode selector, Compton diagnostics and the explicit-Compton settings. In
    "PDFgetX3 ad hoc" mode (the default) nothing here changes the reduction or
    the saved files. Every component is always in the layout so the callbacks
    stay wired; without xraylib the card shows only a one-line note.
    """
    small = {"fontSize": "0.85rem", "marginRight": "6px"}
    row = {"display": "flex", "alignItems": "center", "marginBottom": "6px"}
    hidden = {} if HAS_XRAYLIB else {"display": "none"}
    return _section(
        "🧲 Corrections",
        html.Div(XRAYLIB_NOTE, style={**_HINT_STYLE, "color": "#b02a37"})
        if not HAS_XRAYLIB else None,
        html.Div([
            html.Div([html.Span("Mode", style=small),
                      dcc.RadioItems(id="pdf-cx-mode", value="pdfgetx3", inline=True,
                                     options=[{"label": " PDFgetX3 ad hoc", "value": "pdfgetx3"},
                                              {"label": " Explicit Compton", "value": "explicit"}],
                                     inputStyle={"marginRight": "4px"},
                                     labelStyle={"marginRight": "14px", "fontSize": "0.9rem"})],
                     style=row),
            html.Div("PDFgetX3 ad hoc: the diagnostics below are read-only; the reduction and "
                     "saved files are PDFgetX3's. Explicit Compton: I(Q) is normalized with "
                     "xraylib ⟨f²⟩ + C, then the same rpoly correction; Save writes <name>_cx.*.",
                     style={**_HINT_STYLE, "marginTop": 0, "marginBottom": "8px"}),
            html.Div([
                html.Div([html.Span("Sample density (g/cm³)", style=small),
                          _num("pdf-cx-density", DEFAULT_DENSITY, "70px"),
                          html.Span("thickness (mm)", style={**small, "marginLeft": "8px"}),
                          _num("pdf-cx-thickness", DEFAULT_THICKNESS_MM, "70px")], style=row),
                html.Div(id="pdf-cx-trans", style={"fontSize": "0.85rem", "marginBottom": "4px"}),
                html.Div("Per sample: set ρ and t for the loaded file; they reset to the defaults on "
                         "each new load (the values used go into the cfg). "
                         "Transmission was not measured, so T and A(2θ) come from the "
                         "composition and this ρ·t.",
                         style={**_HINT_STYLE, "marginTop": 0, "marginBottom": "6px"}),
                dcc.Checklist(id="pdf-cx-bg-t",
                              options=[{"label": " Use bgscale = T (otherwise the bgscale "
                                                 "parameter)", "value": "on"}],
                              value=["on"], inputStyle={"marginRight": "4px"},
                              style={"fontSize": "0.85rem"}),
                dcc.Checklist(id="pdf-cx-pol",
                              options=[{"label": " Apply polarization ½(1 + cos²2θ) here",
                                        "value": "on", "disabled": True}],
                              value=[], inputStyle={"marginRight": "4px"},
                              style={"fontSize": "0.85rem"}),
                html.Div(id="pdf-cx-pol-note", style={**_HINT_STYLE, "marginTop": 0,
                                                      "marginBottom": "6px"}),
            ], id="pdf-cx-explicit-box", style={"display": "none"}),
            html.Div([html.Span("Detector preset", style=small),
                      dcc.Dropdown(id="pdf-cx-preset", value=None, placeholder="none",
                                   options=[{"label": k, "value": k} for k in DETECTOR_PRESETS],
                                   style={"width": "260px", "fontSize": "0.85rem"})], style=row),
            html.Div([html.Span("Energy (keV)", style=small),
                      _num("pdf-cx-energy", DEFAULT_ENERGY_KEV, "90px"),
                      html.Span("Breit–Dirac n", style={**small, "marginLeft": "12px"}),
                      dcc.Dropdown(id="pdf-cx-n", value=2, clearable=False,
                                   options=[{"label": "2", "value": 2},
                                            {"label": "3", "value": 3}],
                                   style={"width": "70px", "fontSize": "0.85rem"})], style=row),
            html.Div(id="pdf-cx-energy-note", style={**_HINT_STYLE, "marginTop": 0,
                                                     "marginBottom": "6px"}),
            html.Div([html.Span("Detector η: sensor", style=small),
                      dcc.Dropdown(id="pdf-cx-sensor", value=None, placeholder="off",
                                   options=[{"label": m, "value": m} for m in SENSORS],
                                   style={"width": "90px", "fontSize": "0.85rem"}),
                      html.Span("thickness (mm)", style={**small, "marginLeft": "8px"}),
                      _num("pdf-cx-sensor-mm", None, "70px"),
                      html.Span("threshold (eV)", style={**small, "marginLeft": "8px"}),
                      _num("pdf-cx-threshold", None, "80px")], style=row),
            html.Div("η = ε(E′)/ε(E), the sensor's efficiency at the Compton-shifted energy "
                     "relative to the elastic one. Off (η = 1) when blank.",
                     style={**_HINT_STYLE, "marginTop": 0, "marginBottom": "8px"}),
            html.Div("Passes folder (finds the _avg.chi source passes, optional)",
                     style={"fontSize": "0.85rem"}),
            folder_picker("pdf-cx-passes-folder", "/path/to/Analysis"),
            html.Div("Beamline metadata folder (.yaml exposure, optional)",
                     style={"fontSize": "0.85rem", "marginTop": "6px"}),
            folder_picker("pdf-cx-meta-folder", "/path/to/Data"),
            html.Div(id="pdf-cx-readout", style={"fontSize": "0.9rem", "fontWeight": 500,
                                                 "margin": "10px 0 4px"}),
            dcc.Graph(id="pdf-cx-k-graph", style={"height": "220px"},
                      config={"displayModeBar": False}),
            dcc.Checklist(id="pdf-cx-overlay",
                          options=[{"label": " Overlay α·(⟨f²⟩ + C) on sample − background "
                                             "in I(Q)", "value": "on"}],
                          value=[], inputStyle={"marginRight": "4px"},
                          style={"fontSize": "0.9rem", "marginTop": "6px"}),
            html.Div([html.Span("α fit over Q from", style=small),
                      _num("pdf-cx-fit-lo", CX_FIT_FROM, "70px"),
                      html.Span("Å⁻¹ to qmax", style={"fontSize": "0.85rem",
                                                      "marginLeft": "6px"})], style=row),
            dcc.Checklist(id="pdf-cx-flat",
                          options=[{"label": " Flat term b in the α fit "
                                             "(α·I ≈ ⟨f²⟩ + C + b)", "value": "on"}],
                          value=[], inputStyle={"marginRight": "4px"},
                          style={"fontSize": "0.85rem"}),
            html.Div(id="pdf-cx-diag", style={"fontSize": "0.8rem", "whiteSpace": "pre-wrap",
                                              "marginTop": "8px", "color": "#343a40"}),
        ], style=hidden),
    )


def _gr_compare_panel():
    small = {"fontSize": "0.85rem", "marginRight": "6px"}
    row = {"display": "flex", "alignItems": "center", "marginBottom": "6px"}
    marker_txt = ", ".join(f"{m:g}" for m in GRC_MARKERS)
    return html.Div([
        html.Hr(style={"marginTop": "24px"}),
        html.H5("G(r) comparison", style={"color": "#495057"}),
        html.P("Overlay .gr files, optionally weighted per sulfonate and scaled to a "
               "reference by an internal standard, with an optional offset between curves. Colour "
               "follows the ion in the file name, line dash the formulation, and lighter shades "
               "mark hydrated samples.", style={"color": "#6c757d"}),
        dcc.Store(id="grc-folder-store"),
        dbc.Row([
            dbc.Col([
                _section(
                    "📂 .gr files",
                    folder_picker("grc-folder", "/path/to/processed .gr files"),
                    dbc.Button("Load", id="grc-load-btn", color="primary", size="sm",
                               className="mt-2"),
                    html.Div(id="grc-load-status", style=_HINT_STYLE),
                    dcc.Dropdown(id="grc-files", multi=True, placeholder="choose .gr files",
                                 style={"fontSize": "0.85rem", "marginTop": "8px"}),
                ),
                _section(
                    "📏 Display",
                    html.Div([html.Span("Offset between curves", style=small),
                              _num("grc-offset", 0, "80px")], style=row),
                    html.Div([html.Span("r range (Å)", style=small),
                              _num("grc-rmin", GRC_R_RANGE[0]),
                              html.Span("–", style={"margin": "0 4px"}),
                              _num("grc-rmax", GRC_R_RANGE[1])], style=row),
                    dcc.Checklist(id="grc-weighting",
                                  options=[{"label": " Per-sulfonate electron weighting (_cx "
                                                     "files): F(Q)·N⟨f⟩²/N⟨f⟩²_ref",
                                            "value": "on"}],
                                  value=[], inputStyle={"marginRight": "4px"},
                                  style={"fontSize": "0.9rem", "marginBottom": "4px"}),
                    html.Div([html.Span("Reference", style=small),
                              dcc.Dropdown(id="grc-weight-ref", placeholder="any loaded _cx file (plotted or not)",
                                           style={"flex": "1", "fontSize": "0.85rem"})],
                             style=row),
                    dcc.Checklist(id="grc-area-std",
                                  options=[{"label": " Internal standard: scale each weighted "
                                                     "G to the reference's bond-peak area",
                                            "value": "on"}],
                                  value=[], inputStyle={"marginRight": "4px"},
                                  style={"fontSize": "0.9rem", "marginBottom": "4px"}),
                    dcc.RadioItems(id="grc-area-metric", value="fit",
                                   options=[{"label": " Fitted (Gaussian + linear background)",
                                             "value": "fit"},
                                            {"label": " Raw area (includes −4πρ0 r)",
                                             "value": "raw"}],
                                   inputStyle={"marginRight": "4px"},
                                   labelStyle={"display": "block", "fontSize": "0.85rem"},
                                   style={"marginLeft": "18px", "marginBottom": "4px"}),
                    html.Div([html.Span("Fit window (Å)", style=small),
                              _num("grc-fit-lo", GRC_FIT_WINDOW[0]),
                              html.Span("–", style={"margin": "0 4px"}),
                              _num("grc-fit-hi", GRC_FIT_WINDOW[1])], style=row),
                    html.Div([html.Span("Raw-area window (Å)", style=small),
                              _num("grc-area-lo", GRC_AREA_WINDOW[0]),
                              html.Span("–", style={"margin": "0 4px"}),
                              _num("grc-area-hi", GRC_AREA_WINDOW[1])], style=row),
                    dcc.Checklist(id="grc-markers",
                                  options=[{"label": f" Markers at {marker_txt} Å", "value": "on"}],
                                  value=["on"], inputStyle={"marginRight": "4px"},
                                  style={"fontSize": "0.9rem"}),
                ),
                _section(
                    "💾 Export",
                    folder_picker("grc-output-folder", "/path/to/output"),
                    html.Div([html.Span("File name", style=small),
                              dcc.Input(id="grc-output-stem", type="text", value="gr_comparison",
                                        style={"width": "220px"})],
                             style={**row, "marginTop": "8px"}),
                    dcc.Checklist(id="grc-formats",
                                  options=[{"label": " PNG", "value": "png"},
                                           {"label": " SVG", "value": "svg"},
                                           {"label": " CSV, all curves in one file", "value": "csv"},
                                           {"label": " CSV, one file per curve", "value": "csv_each"}],
                                  value=["png", "svg", "csv"], inline=True,
                                  inputStyle={"marginRight": "4px"},
                                  labelStyle={"marginRight": "14px", "fontSize": "0.9rem"}),
                    dcc.Checklist(id="grc-csv-full",
                                  options=[{"label": " CSV: full r range (untick: plotted r range only)",
                                            "value": "full"}],
                                  value=["full"], inputStyle={"marginRight": "4px"},
                                  style={"margin": "6px 0 0 0", "fontSize": "0.9rem"}),
                    dcc.Checklist(id="grc-overwrite",
                                  options=[{"label": " Overwrite existing files",
                                            "value": "overwrite"}],
                                  value=[], inputStyle={"marginRight": "4px"},
                                  style={"margin": "6px 0", "fontSize": "0.9rem"}),
                    dbc.Button("Export", id="grc-export-btn", color="primary", size="sm"),
                    html.Div(id="grc-export-status", style={"fontSize": "0.85rem",
                                                            "marginTop": "8px",
                                                            "whiteSpace": "pre-wrap"}),
                ),
            ], width=4),
            dbc.Col([
                html.Div(id="grc-status", style={"fontSize": "0.85rem", "marginBottom": "6px",
                                                 "whiteSpace": "pre-wrap"}),
                dbc.Card([
                    dbc.CardHeader("G(r) comparison"),
                    dbc.CardBody(dcc.Graph(
                        id="grc-graph", style={"height": "620px"},
                        config={"displayModeBar": True,
                                "toImageButtonOptions": {"format": "png", "scale": 4}},
                    )),
                ]),
                dcc.Store(id="grc-curve-store", data={}),
                dbc.Card([
                    dbc.CardHeader("Curves"),
                    dbc.CardBody([
                        html.Div(id="grc-curve-table"),
                        html.Div("Order: weighting → s → factor → offset (y = G·s·factor + "
                                 "offset). s: internal std (the Fitted/raw internal standard "
                                 "when it is on, else 1), 1, or a manual value; use 1 for "
                                 "curves without the bond peak, such as bulk water. factor: a "
                                 "number or + − × ÷ expression, e.g. 9.32, 1/12.2, 12.2-10.9. "
                                 "Hidden curves are neither plotted nor exported.",
                                 style=_HINT_STYLE),
                    ]),
                ], className="mt-3"),
                dcc.Store(id="grc-diff-store", data=[]),
                dbc.Card([
                    dbc.CardHeader("Differences"),
                    dbc.CardBody([
                        html.Div(id="grc-diff-table"),
                        dbc.Button("+ Add difference", id="grc-diff-add", color="secondary",
                                   size="sm", className="mt-1"),
                        html.Div("A − k×B from the curves as set in the Curves table "
                                 "(weighted, × s, × factor), recomputed on every change. A and B "
                                 "can be hidden. B is interpolated onto A's r grid; only the r "
                                 "range both have is kept. For water vs hydration: H hydrated − "
                                 "H dry, with water at s = 1 and factor Δλ (shown in the status "
                                 "line). Exported with the curves; the CSV records each recipe.",
                                 style=_HINT_STYLE),
                    ]),
                ], className="mt-3"),
            ], width=8),
        ]),
    ])


def layout():
    if not HAS_PDFGETX:
        return dbc.Container(fluid=True, children=[
            html.Div(_missing_notice(), style={"marginTop": "16px"}),
            _gr_compare_panel(),
        ])

    def graph(gid, title):
        """A plot in a titled card, like the Scattering 2D & 1D tab's."""
        return dbc.Card([
            dbc.CardHeader(title),
            dbc.CardBody(dcc.Graph(
                id=gid, style={"height": "360px"},
                config={"displayModeBar": True,
                        "toImageButtonOptions": {"format": "png", "scale": 4}},
            )),
        ])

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
                            html.Div(id="pdf-rpoly-porder", style={**_HINT_STYLE, "marginTop": 0}),
                            html.Div([_field(k) for k in FIELD_PARAMS],
                                     style={"marginTop": "8px"}),
                            html.Div("Q in Å⁻¹, r in Å. bgscale is used only with a "
                                     "background. qmax ≤ qmaxinst. rmin and rmax set only "
                                     "the G(r) plot's range: saved files always run from "
                                     "r = 0 to 30 Å (or to rmax, if larger).",
                                     style=_HINT_STYLE),
                        ),

                        _corrections_section(),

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
                                     "redoes it next to the .chi files). In Explicit "
                                     "Compton mode it writes <name>_cx.iq/.sq/.fq/.gr and "
                                     "<name>_cx.cfg instead. Existing files are overwritten.",
                                     style=_HINT_STYLE),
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
            _gr_compare_panel(),
        ],
    )


layout = layout()
