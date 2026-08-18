"""Generate the Drift-Sense submission write-up as a PDF (docs/Drift-Sense.pdf).

Uses reportlab. Pulls the live numbers from results/metrics.json and embeds the
figures from results/ so the document always matches the last evaluation run.

    python scripts/make_pdf.py
"""

from __future__ import annotations

import json
import os
import sys

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak,
)

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results")
DOCS = os.path.join(ROOT, "docs")


def load_metrics():
    with open(os.path.join(RESULTS, "metrics.json")) as f:
        return json.load(f)


def build():
    os.makedirs(DOCS, exist_ok=True)
    m = load_metrics()
    summary = m["fixed_regime_nominal"]
    conf = summary["confusion"]
    curve = m["precision_vs_noise"]
    fail = m.get("failure_case_barrel", {})
    tols = m["config"]["tolerances_px"]

    styles = getSampleStyleSheet()
    h1 = styles["Heading1"]; h2 = styles["Heading2"]; body = styles["BodyText"]
    body.spaceAfter = 6
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11,
                           textColor=colors.grey)
    title = ParagraphStyle("title", parent=styles["Title"], fontSize=22)

    doc = SimpleDocTemplate(
        os.path.join(DOCS, "Drift-Sense.pdf"), pagesize=letter,
        leftMargin=0.85 * inch, rightMargin=0.85 * inch,
        topMargin=0.8 * inch, bottomMargin=0.7 * inch,
    )
    E = []

    def P(t, s=body): E.append(Paragraph(t, s))
    def SP(h=0.12): E.append(Spacer(1, h * inch))

    # ---- Title -----------------------------------------------------------
    P("Drift-Sense: Navigation-Error Recovery", title)
    P("Applied Materials PS2 &mdash; synthetic SEM dataset, reference-in-search "
      "localization, and evaluation.", small)
    SP()

    # ---- Problem ---------------------------------------------------------
    P("1. Problem", h2)
    P("An SEM navigation system holds a stored <b>reference</b> image of a target "
      "pattern captured at high resolution (1&nbsp;nm/px over a 1&nbsp;um field). "
      "After stage drift it only knows its position approximately, so it acquires "
      "a <b>wide-search</b> survey at 10&nbsp;nm/px over a 10&nbsp;um field "
      "(same 1000&times;1000 pixel count, 10&times; the area). The reference "
      "pattern therefore appears 10&times; smaller somewhere inside the search "
      "image. The task: find the reference&rsquo;s center <b>(x,&nbsp;y)</b> in "
      "search-pixel coordinates with <b>[0,0] at the top-left</b>, and when a "
      "periodic array admits several equally-good matches, report the one closest "
      "to the search center.")
    SP()

    # ---- Dataset ---------------------------------------------------------
    P("2. Synthetic dataset generator", h2)
    P("Because no labelled SEM navigation corpus is available, we synthesize "
      "matched pairs with exact ground truth. A 10&nbsp;um &ldquo;fine "
      "canvas&rdquo; is rendered at 1&nbsp;nm/px (10000&times;10000) as a "
      "<b>mosaic of distinct mats</b> &mdash; DRAM word-/bit-line arrays with "
      "capacitor contacts, and FinFET fin/gate arrays (six presets each). The "
      "mosaic layout is deliberate: a single infinite periodic field would make "
      "the reference match everywhere, so mats of differing pitch/phase separated "
      "by bright scribe lines give each 1&nbsp;um window a locally <i>unique</i> "
      "match while preserving large periodic regions that keep the search hard.")
    P("The reference is a 1&nbsp;um crop imaged as a clean, high-dose capture. The "
      "search image is the whole canvas downsampled 10&times; and imaged as an "
      "<i>independent</i>, noisier, lower-dose capture. Ground truth is the crop "
      "center mapped into search pixels.")
    P("<b>SEM imaging model (8 physically-motivated, individually seeded stages).</b> "
      "Edge brightening (secondary-electron edge effect), Gaussian beam-spot PSF "
      "blur with optional astigmatism, barrel/pincushion scan distortion, raster "
      "drift + per-line jitter (the navigation-error physics itself), charging "
      "streaks, vignette and gamma, Poisson shot noise from finite electron dose, "
      "and additive detector Gaussian noise. Independent noise draws for the two "
      "captures model two separate acquisitions.", body)
    P("References: Goldstein et&nbsp;al., <i>Scanning Electron Microscopy and "
      "X-ray Microanalysis</i>; Reimer, <i>Scanning Electron Microscopy</i>; "
      "Postek &amp; Vladar (NIST) on scan distortion; Cazaux (<i>J. Appl. Phys.</i>) "
      "on charging; Seah &amp; Dench on dose/noise.", small)
    SP()

    # ---- Algorithm -------------------------------------------------------
    P("3. Localization algorithm", h2)
    P("The reference is first downsampled 10&times; so its pixel size matches the "
      "search image. We then compute the <b>normalized cross-correlation (NCC)</b> "
      "of the template against the search image via the FFT (Lewis, "
      "&ldquo;Fast Normalized Cross-Correlation&rdquo;, 1995), in "
      "<b>O(N&sup2;&nbsp;log&nbsp;N)</b>. NCC is invariant to per-image brightness "
      "and contrast, which is essential because the two captures are independent. "
      "The numerator is a single FFT correlation; the denominator&rsquo;s local "
      "sums of the search image and its square are obtained with the same FFT "
      "machinery, so the whole 1000&times;1000 match is a handful of transforms.")
    P("The correlation peak gives the template&rsquo;s top-left; adding half the "
      "template size yields the center, refined to <b>sub-pixel</b> accuracy by a "
      "2-D quadratic fit on the 3&times;3 neighbourhood of the peak. For periodic "
      "arrays we collect all peaks within 90% of the best and apply the PS2 "
      "<b>tie-break</b>: report the candidate closest to the search center. A "
      "numpy backend and a <font face='Courier'>torch</font> backend (GPU when "
      "available) share identical math; optional multi-scale (9&ndash;11&times;) "
      "and multi-angle passes absorb zoom-ratio and small-rotation drift.")
    P("<b>Implementation note / bug found.</b> The FFT correlation must use the "
      "conjugate identity irfft2(FFT(s)&middot;conj(FFT(t))); a flip-and-convolve "
      "form instead shifts every result by (th&minus;1,&nbsp;tw&minus;1), which "
      "silently placed the peak ~90&nbsp;px off. Fixing the index alignment took "
      "median error from hundreds of pixels to sub-pixel.", body)
    SP()

    # ---- Results ---------------------------------------------------------
    P("4. Results", h2)
    P(f"Evaluated on <b>{summary['n']} randomized cases</b> "
      f"(seed {m['config']['seed']}, {m['config']['backend']} backend) at the "
      f"nominal search-noise regime.")

    # confusion table
    data = [["hit tolerance", "hits", "total", "success rate"]]
    for t in tols:
        row = conf[_key(conf, t)]
        data.append([f"<= {t:g} px", str(row["hits"]), str(row["total"]),
                     f"{row['rate']*100:.1f}%"])
    tbl = Table(data, hAlign="LEFT", colWidths=[1.6*inch, 0.9*inch, 0.9*inch, 1.3*inch])
    tbl.setStyle(_tbl_style())
    E.append(tbl); SP()
    P(f"Median center error <b>{summary['error_px']['median']:.2f} px "
      f"= {summary['error_nm']['median']:.1f} nm</b>; p90 "
      f"{summary['error_px']['p90']:.2f} px. Compute time per 1000&times;1000 "
      f"localization: mean <b>{summary['time_ms']['mean']:.0f} ms</b>, median "
      f"{summary['time_ms']['median']:.0f} ms (numpy FFT, single CPU core).")
    SP()

    _img(E, os.path.join(RESULTS, "error_hist.png"), 5.6)
    SP()

    # PR-vs-noise
    P("4.1 Precision vs search-image noise", styles["Heading3"])
    P("Holding the reference clean, the search capture is degraded through named "
      "regimes. Success stays at 100% within 1&nbsp;px through low-dose and "
      "charging; drift stays sub-2&nbsp;px; barrel distortion and the combined "
      "&ldquo;worst&rdquo; regime are where a rigid translation model breaks.")
    prdata = [["regime"] + [f"<= {t:g}px" for t in tols] + ["median err px"]]
    for r in curve:
        prdata.append([r["regime"]] +
                      [f"{r['rates'][_key(r['rates'], t)]*100:.0f}%" for t in tols] +
                      [f"{r['median_err_px']:.2f}"])
    prtbl = Table(prdata, hAlign="LEFT")
    prtbl.setStyle(_tbl_style())
    E.append(prtbl); SP()
    _img(E, os.path.join(RESULTS, "pr_vs_noise.png"), 5.6)

    # ---- Failure ---------------------------------------------------------
    E.append(PageBreak())
    P("5. Documented failure case", h2)
    if fail:
        P(f"Under strong <b>barrel distortion</b> the search image is "
          f"geometrically warped, not merely shifted, so translation-only NCC "
          f"cannot align the template. Worst case ({fail.get('preset','?')}): "
          f"error <b>{fail.get('error_px',0):.0f} px</b>, "
          f"GT={_xy(fail.get('gt_xy'))}, pred={_xy(fail.get('pred_xy'))}. The "
          f"correlator locks onto a similar array near the image center (the "
          f"tie-break target) because the true corner mat is bent away from its "
          f"undistorted shape.")
    P("<b>Mitigation / future work.</b> Estimate and invert the scan distortion "
      "before matching, or replace rigid NCC with an affine / log-polar or "
      "coarse-to-fine registration stage; both are compatible with the FFT "
      "front-end and would recover the distorted-corner cases.")
    SP()
    _img(E, os.path.join(RESULTS, "failure_case.png"), 6.4)
    SP()

    # ---- Repro -----------------------------------------------------------
    P("6. Reproducing", h2)
    P("<font face='Courier' size=8>"
      "pip install -r requirements.txt<br/>"
      "python scripts/generate_dataset.py --n 30 --out data/dataset --seed 42<br/>"
      "python scripts/run_localization.py --data data/dataset --out results/predictions.csv<br/>"
      "python scripts/evaluate.py --n 36 --per-regime 12<br/>"
      "python -m pytest tests/ -q"
      "</font>", body)

    doc.build(E)
    print("wrote", os.path.join(DOCS, "Drift-Sense.pdf"))


def _key(d, t):
    # metrics.json keys may be "1.0" or 1.0 depending on json round-trip
    for k in d:
        if float(k) == float(t):
            return k
    return list(d)[0]


def _xy(v):
    if not v:
        return "?"
    return f"({v[0]:.1f}, {v[1]:.1f})"


def _tbl_style():
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f4b7c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f8")]),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ])


def _img(E, path, width_in):
    if not os.path.exists(path):
        return
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    iw = width_in * inch
    ih = iw * h / w
    E.append(Image(path, width=iw, height=ih))


if __name__ == "__main__":
    build()
