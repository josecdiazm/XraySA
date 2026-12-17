# XraySA

X-ray Scattering Analysis Tools — a Dash web app for reducing and analyzing fixed-energy and resonant X-ray scattering (SAXS/WAXS/GI-SWAXS) data from synchrotron beamlines.

## Tabs

| Tab | Description |
|---|---|
| **PTable** | Periodic table element lookup |
| **XAS Calculations** | Sample-stack transmission/attenuation calculations across an energy range, via [XrayDB](https://xraypy.github.io/XrayDB/)<ul><li>Add/remove sample rows, each with its own formula, density, and thickness; an edge table lists every absorption edge found per sample</li><li>Fluorescence emission plot: check edges in the table to overlay their emission lines as detector-resolution-broadened Gaussians, each labeled by line name, alongside an elastic (Rayleigh) scattering marker at the edge energy</li></ul> |
| **Multi-position** | Combine detector images taken at several detector positions (e.g. shifted to fill Pilatus module gaps).<ul><li><b>Canvas stitch</b>: choose N images and their masks (non-zero = bad pixel) from folders, give each an integer (row, col) canvas offset, and write the mean of the unmasked pixels (0 where uncovered) as a float32 TIFF plus <code>_coverage.npy</code> (positions per pixel) and <code>_uncovered.npy</code> (to OR with the stitched-image mask); reproduces the NSLS-II 28-ID-1 beamline <code>_sum.tiff</code> bit-for-bit</li><li>A one-click 28-ID Pilatus 3-position preset (offsets, canvas, per-position masks)</li><li><b>Stitch all samples in folder</b> (background job with progress + log): finds every set of TIFF/EDF/CBF images whose names differ only in their <code>pos&lt;N&gt;</code> token (optionally in subfolders, e.g. <code>Data/&lt;sample&gt;/dark_sub</code>) and writes <code>&lt;sample&gt;_sum.tiff</code> per set; sets with a missing/extra position or a clashing output name are skipped with a message</li></ul> |
| **Scattering 2D & 1D** | The core scattering tool: upload a detector image (and optionally a `.poni` calibration file), set up pyFAI geometry, and run azimuthal integration.<ul><li>Live 2-D views in both pixel space and remapped qx/qy space, plus 1-D I(q) and cake (q vs. χ) plots</li><li>Hot-pixel masking (square/circular regions by center + size), independent of intensity thresholding</li><li>An accumulating azimuthal wedge region list (add/remove/clear), each drawn on the q-space image and producing its own I(q) curve</li><li>Q-range filtering, multiple output units, and CSV export</li></ul> |
| **Grazing Incidence (GI-SWAXS)** | Promotes the shared pyFAI integrator to a `FiberIntegrator` for grazing-incidence geometry (incident/tilt angle, sample orientation).<ul><li>qxy/qz detector image with an adjustable display range, azimuthal wedges, and accumulating vertical/horizontal line-cut regions (each mirrorable about qxy=0/qz=0)</li><li>Combined 1-D plot overlaying every azimuthal/vertical/horizontal curve, with its own Q-range trim</li></ul> |
| **Resonant Scattering** | Load a folder of detector images spanning an energy series (energy parsed from each filename); per-file 2-D/1-D preview with the wavelength overridden from that file's own energy, an ROI accumulator on the pixel-space image, a background NEXAFS job (ROI intensity vs. energy), and a background energy-colored 1-D overlay across the whole series |
| **Batch SWAXS** | Run 1-D and/or 2-D q-space processing over a whole folder of detector images in the background (with a live progress bar); choose either the Scattering 2D & 1D (azimuthal) or Grazing Incidence (fiber) integrator, reusing that tab's geometry/regions |
| **SWAXS Merging** | Average multiple integrated profiles and merge/splice two averaged profiles together.<ul><li><b>Combine passes</b>: groups repeated passes of each sample from a folder of <code>.chi</code> files (sample = name up to <code>_YYYYMMDD-HHMMSS_</code>), lists them with timestamps and gaps (1 or &gt;2 passes flagged, per-file tick boxes), checks identical Q grid and poni/mask/polarization/npt/wavelength headers, reports scale (median I2/I1, Q 15–25) and shape RMS (Q 0.5–25 and 0.5–3) with outliers highlighted, plots the passes, (I2−I1)/2 and scale vs time of day, and writes <code>&lt;sample&gt;_avg.chi</code> (plain mean, header with sources and metrics) plus a metrics CSV, never overwriting unless asked</li></ul> |
| **PDF Reduction** | One sample's 1-D pattern (e.g. an XraySA <code>.chi</code>) to I(Q), S(Q), F(Q) and G(r) with diffpy.pdfgetx (PDFgetX3, x-ray mode): optional background with scale, composition, qmin/qmax/qmaxinst, rpoly and r grid; live sliders for bgscale, qmax, qmaxinst and rpoly; saves <code>.iq/.sq/.fq/.gr</code> identical to the <code>pdfgetx3</code> command line plus a <code>.cfg</code> with every setting. Needs diffpy.pdfgetx installed separately (see below).<ul><li><b>PDF Differences</b>: from a folder of <code>.gr</code> files, ΔG(r) = s·K_M·G_M − K_H·G_H − (λ_M − λ_H)·w·K_w·G_water with K = (Σnᵢ Zᵢ)²/Σnᵢ per formula unit from each file's (editable) reduction composition; s is an internal standard fitted so s·K_M·G_M matches K_H·G_H over an editable window (default 1.30–1.60 Å, on by default); with the optional <code>xraylib</code> package (not in requirements) it also shows the Compton coherent fraction k = ⟨f²⟩/(⟨f²⟩+C) over Q 15–20 Å⁻¹ for each composition, the predicted s_k = k_H/k_M (amber when s/s_k is outside 0.7–1.3) and the water factor w = k_H/k_w (editable; 1 without xraylib); refuses files with a different r grid or qmin/qmax/qmaxinst/rpoly; plots K·G, the water term and ΔG(r) (switchable markers at 2.0–4.8 Å); saves <code>&lt;M&gt;_minus_&lt;H&gt;_diff.gr</code> (header with inputs, K, s and its window, k, w, λ, settings) and a CSV of all curves, scaled and unscaled, never overwriting unless asked. Works without diffpy.pdfgetx</li></ul> |

## Setup

Requires Python 3.

**macOS / Linux:**

```bash
git clone https://github.com/josecdiazm/XraySA.git
cd XraySA
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
git clone https://github.com/josecdiazm/XraySA.git
cd XraySA
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Optional: PDF Reduction tab.** It needs diffpy.pdfgetx (PDFgetX3), which is free for academic research but licensed separately and not part of XraySA or `requirements.txt`. Request it at <https://www.diffpy.org/products/pdfgetx.html>, then, with the venv active, install the wheel for your Python into it:

```bash
pip install --find-links=/path/to/pdfgetx-wheels diffpy_pdfgetx
```

Without it, the tab shows these instructions and the rest of the app works as usual.

Notes for Windows:
- If `Activate.ps1` fails because script execution is disabled, run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once, then
  retry the activation line.
- If `python` isn't recognized, or points to an unexpected install (e.g.
  MSYS2/Git Bash's Python instead of a normal Windows one), check
  `Get-Command python -All` to see every `python.exe` on your PATH, and
  either reorder PATH or invoke the correct one directly by its full path,
  e.g. `& "C:\Users\<you>\AppData\Local\Programs\Python\Python3xx\python.exe" -m venv venv`.
- The clone URL above uses HTTPS, not SSH — it works with no GitHub login
  or SSH key needed, since this repo is public. If you get a
  `Permission denied (publickey)` error, you're likely using an
  `git@github.com:...`-style SSH URL instead; switch to the HTTPS one shown
  here.

## Running

```bash
python app.py
```

The app runs at [http://127.0.0.1:8050](http://127.0.0.1:8050).

## Updating

If you cloned this repo with `git`, pull the latest changes and reinstall
dependencies (in case new ones were added):

```bash
cd XraySA
git pull
pip install -r requirements.txt
```

If you instead downloaded a ZIP of the repo rather than using `git clone`,
there's no update command — download a fresh ZIP from
[the repo's main branch](https://github.com/josecdiazm/XraySA/archive/refs/heads/main.zip)
and replace the old folder. If you expect to update regularly, it's worth
switching to `git clone` once so future updates are just `git pull`.

## Notes

- Built on [pyFAI](https://pyfai.readthedocs.io/) for detector calibration/azimuthal integration and [fabio](https://fabio.readthedocs.io/) for reading detector image formats (edf, cbf, tif, etc.), in addition to `.npy`/`.npz`.
- Batch SWAXS uses Dash's background callbacks (`dash[diskcache]`) for progress bars on long-running batch jobs.
- Folder inputs (Batch SWAXS, SWAXS Merging) can be filled via a native folder-picker dialog, cross-platform through tkinter, run in a subprocess to avoid freezing the app.
- File inputs (Resonant Scattering, SWAXS Merging, Batch SWAXS) also support drag-and-drop as an alternative to browsing.
- This is a local-only tool (server and browser on the same machine) — it is not hardened for exposure on a network.
