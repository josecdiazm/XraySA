"""
PDF reduction (I(Q) -> S(Q) -> F(Q) -> G(r)) through diffpy.pdfgetx, the
library behind PDFgetX3.

diffpy.pdfgetx is licensed software (free for academic use, separate
download from Columbia/diffpy). It is imported optionally: it is NOT in
requirements.txt, and nothing from its distribution lives in this repo.
HAS_PDFGETX is False when it isn't installed, and the PDF Reduction tab
says so instead of failing.

The reduction runs the uploaded files through PDFGetter exactly as the
pdfgetx3 command line does (files on disk, background found through
config.datapath), so the saved .iq/.sq/.fq/.gr are identical to
`pdfgetx3 --format=QA ... sample.chi` output, header included.
"""

from __future__ import annotations

import io
import os
import re
import tempfile

import numpy as np

try:
    from diffpy.pdfgetx import PDFConfig, PDFGetter, loaddata
    from diffpy.pdfgetx.version import __version__ as PDFGETX_VERSION
    HAS_PDFGETX = True
except Exception:          # not installed (or a broken install)
    PDFConfig = PDFGetter = loaddata = None
    PDFGETX_VERSION = None
    HAS_PDFGETX = False

OUTPUT_TYPES = ("iq", "sq", "fq", "gr")

# Defaults agreed for the 28-ID Ni reference reduction.
DEFAULTS = {
    "composition": "",
    "bgscale": 1.0,
    "qmin": 0.5,
    "qmaxinst": 22.6,
    "qmax": 22.0,
    "rpoly": 1.2,
    "rmin": 0.0,
    "rmax": 30.0,
    "rstep": 0.01,
}

# Data formats the tab accepts (pdfgetx3 --format values).
DATAFORMATS = {"QA": "Q (Å⁻¹)", "Qnm": "Q (nm⁻¹)"}


class PDFReductionError(ValueError):
    """Bad inputs or a pdfgetx failure, with a message fit for the UI."""


def _number(params: dict, key: str) -> float:
    value = params.get(key)
    if value is None or value == "":
        raise PDFReductionError(f"{key} is empty")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise PDFReductionError(f"{key} is not a number: {value!r}")


def build_config(params: dict, *, background_name: str | None, datapath: str | None):
    """PDFConfig from the tab's settings (same keys as the CLI options)."""
    composition = (params.get("composition") or "").strip()
    if not composition:
        raise PDFReductionError("composition is empty (e.g. Ni, or C10H16O5S for a polymer)")
    qmin, qmax, qmaxinst = (_number(params, k) for k in ("qmin", "qmax", "qmaxinst"))
    rmin, rmax, rstep = (_number(params, k) for k in ("rmin", "rmax", "rstep"))
    if not qmin < qmax:
        raise PDFReductionError(f"qmin ({qmin}) must be below qmax ({qmax})")
    if qmax > qmaxinst:
        raise PDFReductionError(f"qmax ({qmax}) must not exceed qmaxinst ({qmaxinst})")
    if rstep <= 0 or not rmin < rmax:
        raise PDFReductionError("need rmin < rmax and rstep > 0")

    cfg = PDFConfig()
    cfg.mode = "xray"
    cfg.dataformat = params.get("dataformat") or "QA"
    cfg.composition = composition
    cfg.qmin, cfg.qmax, cfg.qmaxinst = qmin, qmax, qmaxinst
    cfg.rpoly = _number(params, "rpoly")
    cfg.rmin, cfg.rmax, cfg.rstep = rmin, rmax, rstep
    if background_name:
        cfg.datapath = [datapath]
        cfg.backgroundfiles = [background_name]
        cfg.bgscales = [_number(params, "bgscale")]
    cfg.outputtypes = list(OUTPUT_TYPES)
    return cfg


def format_cfg(cfg, inputfile: str) -> str:
    """
    pdfgetx3 configuration file for this reduction: the same [DEFAULT]
    block pdfgetx3 writes at the top of its outputs, with every output
    type listed, so `pdfgetx3 -c <name>.cfg` (run next to the .chi files)
    redoes it.
    """
    buf = io.StringIO()
    cfg.writeConfigHeaderfp(buf, inputfile=inputfile, outputtype=", ".join(OUTPUT_TYPES))
    return buf.getvalue()


_HEADER_FORMAT = re.compile(r"^#\s*pdfgetx3_dataformat\s*=\s*(\S+)", re.MULTILINE)


def inspect_chi(text: str) -> dict:
    """
    Quick look at an uploaded pattern: {"n", "xmin", "xmax", "dataformat"}.
    dataformat is the XraySA .chi header's pdfgetx3_dataformat (QA / Qnm /
    twotheta) or None. Raises PDFReductionError when no data block is found.
    """
    if not HAS_PDFGETX:
        raise PDFReductionError("diffpy.pdfgetx is not installed")
    with tempfile.TemporaryDirectory(prefix="xraysa_pdf_") as tmp:
        path = os.path.join(tmp, "data.chi")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        try:
            x, _y = loaddata(path, usecols=(0, 1), unpack=True)
        except Exception as exc:
            raise PDFReductionError(f"no 2-column data block found ({exc})") from exc
    m = _HEADER_FORMAT.search(text)
    return {"n": int(len(x)), "xmin": float(np.min(x)), "xmax": float(np.max(x)),
            "dataformat": m.group(1) if m else None}


def _safe_name(name: str, fallback: str) -> str:
    base = os.path.basename(name or "") or fallback
    return base if base not in (".", "..") else fallback


def reduce_pdf(sample_text: str, sample_name: str, params: dict, *,
               background_text: str | None = None, background_name: str | None = None,
               output_dir: str | None = None, stem: str | None = None) -> dict:
    """
    Run one reduction. The texts are the uploaded .chi files' contents;
    they are written to a private temp folder under their own names, so
    pdfgetx records the same inputfile / backgroundfiles names the command
    line would.

    Returns {"raw": (q, I), "background": (q, bgscale*I) or None,
             "iq"/"sq"/"fq"/"gr": (x, y), "config_text": str}.
    With output_dir, also writes <stem>.iq/.sq/.fq/.gr and <stem>.cfg there
    and adds "written": [paths].
    """
    if not HAS_PDFGETX:
        raise PDFReductionError("diffpy.pdfgetx is not installed")
    sample_name = _safe_name(sample_name, "sample.chi")
    background_name = _safe_name(background_name, "background.chi") if background_text else None

    with tempfile.TemporaryDirectory(prefix="xraysa_pdf_") as tmp:
        sample_dir = os.path.join(tmp, "sample")
        bg_dir = os.path.join(tmp, "background")
        os.makedirs(sample_dir)
        sample_path = os.path.join(sample_dir, sample_name)
        with open(sample_path, "w", encoding="utf-8") as fh:
            fh.write(sample_text)
        if background_name:
            os.makedirs(bg_dir)
            with open(os.path.join(bg_dir, background_name), "w", encoding="utf-8") as fh:
                fh.write(background_text)

        cfg = build_config(params, background_name=background_name, datapath=bg_dir)
        try:
            raw = loaddata(sample_path, usecols=(0, 1), unpack=True)
            bg = (loaddata(os.path.join(bg_dir, background_name), usecols=(0, 1), unpack=True)
                  if background_name else None)
            pg = PDFGetter(cfg)
            pg(filename=sample_path)
        except PDFReductionError:
            raise
        except Exception as exc:
            raise PDFReductionError(f"pdfgetx: {exc}") from exc

        result = {
            "raw": (np.asarray(raw[0]), np.asarray(raw[1])),
            "background": (None if bg is None
                           else (np.asarray(bg[0]), cfg.bgscales[0] * np.asarray(bg[1]))),
            "config_text": format_cfg(cfg, sample_name),
        }
        for kind in OUTPUT_TYPES:
            x, y = getattr(pg, kind)
            result[kind] = (np.array(x), np.array(y))

        if output_dir is not None:
            if not os.path.isdir(output_dir):
                raise PDFReductionError(f"output folder not found: {output_dir}")
            stem = (stem or "").strip() or os.path.splitext(sample_name)[0]
            written = []
            for kind in OUTPUT_TYPES:
                path = os.path.join(output_dir, f"{stem}.{kind}")
                pg.writeOutput(path, kind)
                written.append(path)
            path = os.path.join(output_dir, f"{stem}.cfg")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(result["config_text"])
            written.append(path)
            result["written"] = written
    return result
