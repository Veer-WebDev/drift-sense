"""Generate the 9-slide Idea Submission deck as a PDF (docs/DriftSense_KLA_PS02.pdf).

Follows the Applied Materials PS2 Idea Submission Template slide-by-slide:
  1 Team Details      2 Problem Statement   3 Idea Description
  4 Proposed Solution 5 Innovation          6 Results
  7 Technology        8 GitHub & Video      9 References

Pulls live metrics from results/metrics.json and embeds result figures.

    python scripts/make_slides.py
"""

from __future__ import annotations

import json
import os

from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    PageBreak, Flowable,
)

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results")
DOCS = os.path.join(ROOT, "docs")

# ---- EDIT THESE: team details ------------------------------------------------
TEAM = {
    "team_name": "Drift-Sense",
    "members": "Veer Sabharwal (Team Lead / ML + CV)",
    "college": "<your college>",
    "contact": "<email / phone>",
    "github": "https://github.com/Veer-WebDev/drift-sense",
    "video": "(optional) <video link>",
}
# -----------------------------------------------------------------------------

PAGE = landscape(letter)
ACCENT = colors.HexColor("#2f4b7c")
LIGHT = colors.HexColor("#eef2f8")


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontSize=30,
                                textColor=ACCENT, spaceAfter=6),
        "sub": ParagraphStyle("s", parent=ss["Normal"], fontSize=13,
                              textColor=colors.HexColor("#444"), spaceAfter=10),
        "h": ParagraphStyle("h", parent=ss["Heading1"], fontSize=24,
                            textColor=ACCENT, spaceAfter=10),
        "body": ParagraphStyle("b", parent=ss["BodyText"], fontSize=13,
                              leading=18, spaceAfter=6),
        "small": ParagraphStyle("sm", parent=ss["BodyText"], fontSize=10.5,
                               leading=14, textColor=colors.HexColor("#333")),
        "kicker": ParagraphStyle("k", parent=ss["Normal"], fontSize=11,
                                textColor=colors.HexColor("#888")),
    }


class HR(Flowable):
    def __init__(self, width, color=ACCENT, thick=2):
        super().__init__(); self.width = width; self.color = color; self.thick = thick
    def draw(self):
        self.canv.setStrokeColor(self.color); self.canv.setLineWidth(self.thick)
        self.canv.line(0, 0, self.width, 0)


def _img(path, width_in):
    if not os.path.exists(path):
        return None
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    iw = width_in * inch
    return Image(path, width=iw, height=iw * h / w)


def _bul(items, S):
    return [Paragraph("&bull;&nbsp; " + t, S["body"]) for t in items]


def build():
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(RESULTS, "metrics.json")) as f:
        m = json.load(f)
    s = m["fixed_regime_nominal"]
    conf = s["confusion"]
    tols = m["config"]["tolerances_px"]
    fail = m.get("failure_case_barrel", {})

    def rate(t):
        for k in conf:
            if float(k) == float(t):
                return conf[k]["rate"] * 100
        return 0.0

    S = _styles()
    W = PAGE[0] - 1.4 * inch
    doc = SimpleDocTemplate(
        os.path.join(DOCS, "DriftSense_KLA_PS02.pdf"), pagesize=PAGE,
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        topMargin=0.6 * inch, bottomMargin=0.5 * inch,
    )
    E = []

    def slide(no, title, kicker=None):
        E.append(Paragraph(f"Slide {no}", S["kicker"]))
        E.append(Paragraph(title, S["h"]))
        E.append(HR(W)); E.append(Spacer(1, 0.15 * inch))
        if kicker:
            E.append(Paragraph(kicker, S["sub"]))

    # ---- Slide 1: Team ---------------------------------------------------
    E.append(Spacer(1, 1.2 * inch))
    E.append(Paragraph("Drift-Sense", S["title"]))
    E.append(Paragraph("AI-Powered Navigation-Error Recovery for Wafer "
                       "Inspection Tools &mdash; Applied Materials PS2", S["sub"]))
    E.append(HR(W)); E.append(Spacer(1, 0.2 * inch))
    tbl = Table([
        ["Team name", TEAM["team_name"]],
        ["Members / roles", TEAM["members"]],
        ["College", TEAM["college"]],
        ["Contact", TEAM["contact"]],
    ], colWidths=[2.2 * inch, W - 2.2 * inch])
    tbl.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 13),
        ("TEXTCOLOR", (0, 0), (0, -1), ACCENT),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, LIGHT]),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    E.append(tbl)
    E.append(PageBreak())

    # ---- Slide 2: Problem ------------------------------------------------
    slide(2, "Problem Statement")
    E += _bul([
        "Wafer-inspection tools must revisit the exact same site on a die "
        "thousands of times a day with nanometre accuracy.",
        "Stage drift (thermal, vibration, mechanical slack) makes the tool land "
        "several pixels off. Measurements are only comparable if it re-centers.",
        "Every die carries the <b>same repeating layout</b>, so the wrong site "
        "looks almost identical to the right one &mdash; classical template "
        "matching breaks in periodic DRAM/FinFET arrays.",
        "<b>Goal:</b> given a high-res reference (1 nm/px, 1 um) find where it "
        "sits inside a wide 10x survey (10 nm/px, 10 um) and return the center "
        "(x, y); on ties, the match closest to the survey center.",
    ], S)
    E.append(PageBreak())

    # ---- Slide 3: Idea ---------------------------------------------------
    slide(3, "Idea Description")
    E += _bul([
        "We generate a realistic synthetic dataset (no data was provided) and "
        "solve localization with a <b>classical, GPU-ready computer-vision</b> "
        "method rather than a heavy DL model &mdash; it needs no training, "
        "generalizes out-of-distribution by construction, and is fast.",
        "Both DRAM-style (word/bit-lines + contacts) and FinFET-style (fins + "
        "gate bars) architectures are supported; 12 presets total.",
        "<b>Localizer:</b> multi-scale, multi-angle <b>FFT normalized "
        "cross-correlation</b> with sub-pixel peak refinement.",
        "Why better than plain template matching: NCC is illumination-invariant, "
        "the FFT makes a full 1000x1000 search O(N^2 log N), and a "
        "closest-to-center tie-break resolves the periodic-ambiguity problem "
        "the brief highlights.",
    ], S)
    E.append(PageBreak())

    # ---- Slide 4: Proposed Solution + pipeline ---------------------------
    slide(4, "Proposed Solution")
    left = [Paragraph("<b>Dataset generator</b>", S["body"])]
    left += _bul([
        "10 um fine canvas = mosaic of distinct mats (breaks global periodicity "
        "so each window has a unique match).",
        "8-stage SEM imaging model: edge brightening, PSF blur, barrel "
        "distortion, raster drift+jitter, charging, vignette/gamma, Poisson "
        "shot + detector noise.",
        "Independent noise per capture; rotation (+/-3 deg) & scale (+/-5%) "
        "augmentation; ground-truth center recorded.",
    ], S)
    right = [Paragraph("<b>Localization pipeline</b>", S["body"])]
    right += _bul([
        "Downscale reference 10x -> template.",
        "FFT NCC vs. search over scales x angles.",
        "Sub-pixel quadratic peak fit.",
        "Collect near-equal peaks -> closest-to-center tie-break -> (x, y).",
    ], S)
    body = Table([[left, right]], colWidths=[W * 0.5, W * 0.5])
    body.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 12)]))
    E.append(body); E.append(Spacer(1, 0.1 * inch))
    E.append(Paragraph("Pipeline: <b>reference + search &rarr; downscale &rarr; "
                       "FFT-NCC (scales x angles) &rarr; sub-pixel peak &rarr; "
                       "tie-break &rarr; (x, y)</b>. Every augmentation/noise "
                       "choice is cited in CITATIONS.md (see Slide 9).", S["small"]))
    E.append(PageBreak())

    # ---- Slide 5: Innovation ---------------------------------------------
    slide(5, "Innovation & Uniqueness")
    E += _bul([
        "<b>Mosaic-of-mats canvas</b>: instead of one infinite periodic field, "
        "a grid of differing-pitch mats with scribe lines &mdash; a more "
        "realistic die and a locally-unique match, directly targeting the "
        "periodic-ambiguity failure mode.",
        "<b>Physically-motivated, individually-seeded 8-stage SEM model</b>, "
        "every stage backed by 2-3 public references (30% augmentation score).",
        "<b>Scale-and-rotation-robust FFT NCC</b> handles the 10x magnification "
        "gap plus zoom/rotation drift with no training and no GPU required.",
        "<b>Closest-to-center tie-break</b> implements the brief's disambiguation "
        "rule exactly; honest failure-mode analysis under barrel distortion.",
    ], S)
    E.append(PageBreak())

    # ---- Slide 6: Results ------------------------------------------------
    slide(6, "Results")
    aug = m["config"].get("augment")
    E.append(Paragraph(
        f"On <b>{s['n']} randomized cases</b> (both DRAM & FinFET, nominal "
        f"search noise, augmentation {'ON' if aug else 'off'}): "
        f"<b>{rate(1):.0f}% within 1 px</b>, median error "
        f"<b>{s['error_px']['median']:.2f} px = {s['error_nm']['median']:.1f} nm</b>; "
        f"compute <b>{s['time_ms']['mean']:.0f} ms</b> per 1000x1000 pair.",
        S["small"]))
    matrix = [["tolerance"] + [f"<= {t:g}px" for t in tols],
              ["success"] + [f"{rate(t):.0f}%" for t in tols]]
    mt = Table(matrix, colWidths=[1.5 * inch] + [1.3 * inch] * len(tols))
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 11), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    E.append(mt); E.append(Spacer(1, 0.12 * inch))
    imgs = []
    fc = _img(os.path.join(RESULTS, "failure_case.png"), 5.6)
    pr = _img(os.path.join(RESULTS, "pr_vs_noise.png"), 3.4)
    if fc and pr:
        row = Table([[fc, pr]], colWidths=[W * 0.6, W * 0.4])
        row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        E.append(row)
    E.append(Paragraph("Left: success on a mosaic search (green = truth, red = "
                       "prediction). Right: success vs. search noise; rigid NCC "
                       "degrades under barrel distortion (honest failure).", S["small"]))
    E.append(PageBreak())

    # ---- Slide 7: Technology ---------------------------------------------
    slide(7, "Technology & Feasibility")
    E += _bul([
        "<b>Stack:</b> Python, NumPy, SciPy, scikit-image, Pillow, Matplotlib; "
        "optional PyTorch FFT backend (GPU). No cv2 dependency.",
        "<b>Method:</b> classical CV (FFT NCC) &mdash; no training, no model "
        "weights, so nothing to overfit; generalizes to unseen sources.",
        f"<b>Speed:</b> ~{s['time_ms']['mean']:.0f} ms per 1000x1000 pair on a "
        "single CPU core (numpy FFT); faster on GPU via the torch backend.",
        "<b>Hardware:</b> developed on CPU; dataset generation ~3 s per pair. "
        "Inference script runs on a fresh machine with no manual edits.",
    ], S)
    E.append(PageBreak())

    # ---- Slide 8: GitHub & Video -----------------------------------------
    slide(8, "GitHub & Video")
    E += _bul([
        f"<b>GitHub (public):</b> {TEAM['github']}",
        "Contains: README, dataset generator, <b>standalone inference.py</b> "
        "(reference_path search_path &rarr; single x,y), evaluation harness, "
        "unit tests, requirements.txt + pip-freeze, CITATIONS.md, results.",
        f"<b>Video:</b> {TEAM['video']}",
        "Reviewer flow: <font face='Courier' size=9>pip install -r "
        "requirements.txt</font> &rarr; <font face='Courier' size=9>python "
        "inference.py ref.png search.png</font>.",
    ], S)
    E.append(PageBreak())

    # ---- Slide 9: References ---------------------------------------------
    slide(9, "References")
    E += _bul([
        "Goldstein et al., <i>Scanning Electron Microscopy and X-Ray "
        "Microanalysis</i>, Springer, 2018 (SE edge effect, PSF, dose/noise).",
        "Reimer, <i>Scanning Electron Microscopy</i>, Springer, 1998 (image "
        "formation, detector).",
        "Postek & Vladar (NIST), SEM metrology (scan distortion, drift).",
        "Cazaux, <i>Scanning</i> / <i>J. Appl. Phys.</i> (charging streaks).",
        "Mandelman et al., <i>IBM J. Res. Dev.</i>, 2002 (DRAM array); Auth et "
        "al., VLSI 2012 (FinFET); IRDS roadmap (pitches).",
        "Lewis, &ldquo;Fast Normalized Cross-Correlation,&rdquo; 1995; Zitova & "
        "Flusser, <i>Image Vis. Comput.</i>, 2003 (registration).",
        "Full per-choice mapping in <b>CITATIONS.md</b> in the repository.",
    ], S)

    doc.build(E)
    print("wrote", os.path.join(DOCS, "DriftSense_KLA_PS02.pdf"))


if __name__ == "__main__":
    build()
