# Drift-Sense: Navigation-Error Recovery

**Applied Materials PS2 — hackathon submission.**

A scanning-electron-microscope (SEM) navigation system knows roughly where it is,
takes a *wide* low-resolution survey image (10 nm/px, 10 um field of view), and
must re-locate a previously stored *high-resolution* reference pattern
(1 nm/px, 1 um field of view) inside that survey so it can recover from drift and
re-center. This repo provides:

1. a **synthetic dataset generator** that renders physically-realistic DRAM and
   FinFET SEM image pairs with known ground truth, and
2. a **localization algorithm** (FFT normalized cross-correlation, CPU or GPU)
   that reports the reference center `(x, y)` inside the search image, with
   `[0, 0]` at the top-left, and
3. an **evaluation harness** producing a success matrix at 1/2/3/5 px tolerances,
   per-image compute time, a precision-vs-noise sweep, and a documented failure
   case.

## Results (36 randomized cases, DRAM + FinFET, augmented references)

Reference augmentation on (rotation +/-3 deg, scale +/-5%, plus blur), scored
with the rotation/scale-robust multi-scale + multi-angle localizer:

| tolerance | success rate |
|-----------|--------------|
| <= 1 px   | 100%         |
| <= 2 px   | 100%         |
| <= 3 px   | 100%         |
| <= 5 px   | 100%         |

Median center error **0.44 px = 4.4 nm** (p90 0.60 px). The robust localizer runs
25 FFT-NCC passes (5 scales x 5 angles) at **~4.4 s** per 1000x1000 pair on CPU;
the single-pass rigid localizer (no augmentation) is **~175 ms** at
**97% within 1px, median 0.36 px**. Full report in
[`results/report.md`](results/report.md).

![Precision vs noise](results/pr_vs_noise.png)

Honest degradation: accuracy holds through clean / low-dose / charging noise, but
raster **drift** softens sub-pixel accuracy (100% within 3 px, 42% within 1 px) and
strong non-rigid **barrel distortion** breaks the translation model entirely
(documented failure case below).

![Failure case](results/failure_case.png)

## Approach

**Generator (`src/`).** A large 10 um "fine canvas" is rendered at 1 nm/px as a
mosaic of distinct *mats* (DRAM word/bit-line + capacitor-contact arrays, FinFET
fin/gate arrays; 6 presets each in `patterns.py`). The mosaic breaks global
periodicity so a 1 um reference window has a locally *unique* match, while large
periodic regions remain to keep the problem hard. The reference is a 1 um crop
imaged as a clean high-dose capture; the search image is the whole canvas
downsampled 10x and imaged as an independent, noisier capture. An 8-stage,
literature-cited SEM imaging model (`sem_imaging.py`) applies edge brightening,
beam-spot PSF blur, barrel distortion, raster drift/jitter, charging streaks,
vignette/gamma, Poisson shot noise, and detector Gaussian noise. Ground truth is
the crop center expressed in search pixels (`[0,0]` top-left).

**Localizer (`src/localize.py`).** The reference is downscaled 10x to match the
search pixel size, then matched by **normalized cross-correlation computed via
FFT** (Lewis 1995) in `O(N^2 log N)`. NCC is illumination-invariant, which matters
because the two captures are independent. The correlation peak is refined to
sub-pixel accuracy with a 2-D quadratic fit; when a periodic array yields several
near-equal peaks, the candidate closest to the search center is reported, per the
PS2 tie-break rule. A numpy backend and a `torch` backend (GPU when available)
share the same math; optional multi-scale and multi-angle passes absorb zoom-ratio
and small-rotation drift.

## Quick start

```bash
pip install -r requirements.txt

# 1. generate a dataset (images + ground_truth.csv)
#    --arch dram|finfet|both   choose architecture family (default both)
#    augmentation: blur is always on; add rotation / scale jitter to the reference
python scripts/generate_dataset.py --n 30 --out data/dataset --arch both \
    --rotation-deg 3 --scale-jitter 0.05 --seed 42 --preview

# 2. localize a single pair -> prints "x,y" and nothing else (the scoring entry point)
python inference.py path/to/reference.png path/to/search.png
#   ... rotation/scale-robust (multi-scale + multi-angle NCC):  add --robust
#   ... GPU NCC:                                                add --torch

# 2b. or batch-score a whole dataset against ground truth
python scripts/run_localization.py --data data/dataset --out results/predictions.csv
#   ... zoom/rotation-drift robust:  add --multiscale

# 3. full evaluation report (confusion matrix, timing, PR-vs-noise, failure case)
python scripts/evaluate.py --n 36 --per-regime 12 --augment   # --quick for a fast run
```

`inference.py` is the **standalone scoring script**: it takes exactly a reference
path and a search path, imports only from `src/`, needs no edits, and writes a
single `x,y` line (`[0,0]` at the top-left) to stdout.


## Layout

```
inference.py        STANDALONE scoring script: reference_path search_path -> "x,y"
src/
  patterns.py       DRAM / FinFET layout presets + fine-canvas renderer
  sem_imaging.py    8-stage physically-motivated SEM imaging model (cited)
  pipeline.py       generate_sample(): (reference, search, gt_xy, gt_box);
                    blur + rotation + scale augmentation of the reference
  localize.py       FFT-NCC localizer (numpy + torch), subpixel + tie-break
  evaluate.py       confusion matrix, timing, precision-vs-noise harness
scripts/
  generate_dataset.py   write image pairs + ground_truth.csv (--arch, augmentation)
  run_localization.py   run localizer over a dataset or a single pair
  evaluate.py           produce results/report.md + plots + metrics.json
  make_slides.py        build the 9-slide Idea Submission deck (docs/)
tests/                  pytest suite (generator, NCC index alignment, accuracy)
results/                report.md, metrics.json, plots, failure figure
data/demo/              a small pre-generated example dataset
CITATIONS.md            2-3 references per design choice (device + imaging + algo)
docs/                   Idea Submission slide deck + technical PDF write-up
```

## Ground-truth convention

`ground_truth.csv` columns: `case_id, preset, gt_x, gt_y, box_x, box_y, box_w,
box_h`. `(gt_x, gt_y)` is the reference-pattern **center** in wide-search pixels,
`[0, 0]` at the top-left. The box is the reference footprint (100x100 search px).

## Tests

```bash
python -m pytest tests/ -q      # 11 tests: shapes, GT convention, NCC index
                                # alignment, illumination invariance, accuracy
```

## Notes on realism / citations

The imaging stages follow standard SEM references: Goldstein et al.,
*Scanning Electron Microscopy and X-ray Microanalysis*; Reimer, *Scanning
Electron Microscopy*; Postek & Vladar (NIST) on scan distortion; Cazaux on
charging; Seah & Dench on dose/noise. Device geometry follows Mandelman et al.
(DRAM), Auth et al. (FinFET), and the IRDS roadmap; the rotation/scale
augmentation and FFT-NCC algorithm follow Lewis 1995 and Zitova & Flusser 2003.
**Every design choice is mapped to 2-3 references in [`CITATIONS.md`](CITATIONS.md)**,
with a condensed list on the last slide of the Idea Submission deck in `docs/`.

## Honest limitations

The dataset is **synthetic**: it is physically-motivated but not validated against
real tool data, so absolute error numbers should be read as relative comparisons,
not a guarantee on hardware. The localizer uses a rigid translation (+ optional
small rotation/scale) model, so it degrades under strong non-rigid **barrel
distortion**, which is the documented failure case above.
