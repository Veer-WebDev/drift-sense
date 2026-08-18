"""Generate a Drift-Sense dataset: matched (reference, wide-search) image pairs
plus a ground-truth CSV.

Usage:
    python scripts/generate_dataset.py --n 30 --out data/dataset --seed 42

Writes, under --out/:
    reference/case_XXXX.png    1000x1000 high-res reference (1 nm/px)
    search/case_XXXX.png       1000x1000 wide search      (10 nm/px)
    ground_truth.csv           case_id, preset, gt_x, gt_y, box_x, box_y, box_w, box_h
    preview/case_XXXX.png       (optional) GT-overlay preview

Ground-truth coordinates use the PS2 convention: (x, y) is the center of the
reference pattern in wide-search pixels, with [0, 0] at the top-left corner.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline import generate_sample, GenerationParams, NoiseParams

DRAM_PRESETS = ("dram_1x", "dram_dense", "dram_loose", "dram_wide",
                "dram_compact", "dram_legacy")
FINFET_PRESETS = ("finfet_10nm", "finfet_7nm", "finfet_14nm", "finfet_22nm",
                  "finfet_28nm", "finfet_45nm")


def presets_for_arch(arch: str):
    if arch == "dram":
        return DRAM_PRESETS
    if arch == "finfet":
        return FINFET_PRESETS
    # both: interleave so a small --n still covers each family
    out = []
    for d, f in zip(DRAM_PRESETS, FINFET_PRESETS):
        out += [d, f]
    return tuple(out)


def main():
    ap = argparse.ArgumentParser(
        description="Generate synthetic Drift-Sense (reference, search) pairs + ground truth.")
    ap.add_argument("--arch", choices=("dram", "finfet", "both"), default="both",
                    help="die architecture style to generate (default: both)")
    ap.add_argument("--n", type=int, default=30, help="number of pairs")
    ap.add_argument("--out", default=os.path.join("data", "dataset"),
                    help="output directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boundary-bias", type=float, default=0.3,
                    help="fraction of crops nudged toward mat boundaries (harder)")
    ap.add_argument("--rotation-deg", type=float, default=3.0,
                    help="reference-only +/- rotation range in degrees (0 disables)")
    ap.add_argument("--scale-jitter", type=float, default=0.05,
                    help="reference-only +/- magnification jitter (0.05 = +/-5%%)")
    ap.add_argument("--noisy", action="store_true",
                    help="apply a harder, higher-noise search acquisition")
    ap.add_argument("--preview", action="store_true",
                    help="also write GT-overlay preview PNGs")
    args = ap.parse_args()

    ref_dir = os.path.join(args.out, "reference")
    srch_dir = os.path.join(args.out, "search")
    os.makedirs(ref_dir, exist_ok=True)
    os.makedirs(srch_dir, exist_ok=True)
    if args.preview:
        prev_dir = os.path.join(args.out, "preview")
        os.makedirs(prev_dir, exist_ok=True)

    presets = presets_for_arch(args.arch)

    search_np = None
    if args.noisy:
        search_np = NoiseParams(spot_size_nm=7.0, dose=60.0, detector_sigma=0.035,
                                edge_strength=0.25, drift_shear_px=2.0,
                                charging=4.0, vignette=0.2)

    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(args.n):
        preset = presets[i % len(presets)]
        kw = dict(boundary_bias=args.boundary_bias,
                  ref_rotation_deg_range=args.rotation_deg,
                  ref_scale_jitter=args.scale_jitter)
        if search_np is not None:
            kw["search_noise"] = search_np
        params = GenerationParams(**kw)
        s = generate_sample(preset, rng, params)
        cid = f"case_{i:04d}"
        Image.fromarray(s["reference_img"]).save(os.path.join(ref_dir, cid + ".png"))
        Image.fromarray(s["search_img"]).save(os.path.join(srch_dir, cid + ".png"))
        gx, gy = s["gt_xy"]; bx, by, bw, bh = s["gt_box"]
        rows.append([cid, preset,
                     f"{gx:.3f}", f"{gy:.3f}",
                     f"{bx:.3f}", f"{by:.3f}", f"{bw:.3f}", f"{bh:.3f}",
                     f"{s['applied_rotation_deg']:.2f}", f"{s['applied_scale']:.4f}"])
        if args.preview:
            _save_preview(s, os.path.join(prev_dir, cid + ".png"))
        if (i + 1) % 5 == 0 or i + 1 == args.n:
            print(f"  generated {i+1}/{args.n}")

    csv_path = os.path.join(args.out, "ground_truth.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "preset", "gt_x", "gt_y",
                    "box_x", "box_y", "box_w", "box_h",
                    "applied_rotation_deg", "applied_scale"])
        w.writerows(rows)
    print(f"wrote {args.n} pairs ({args.arch}) + {csv_path}")


def _save_preview(sample, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    gx, gy = sample["gt_xy"]; bx, by, bw, bh = sample["gt_box"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(sample["reference_img"], cmap="gray"); axs[0].set_title("reference")
    axs[0].axis("off")
    axs[1].imshow(sample["search_img"], cmap="gray")
    axs[1].add_patch(mpatches.Rectangle((bx, by), bw, bh, fill=False, edgecolor="lime", lw=1.5))
    axs[1].plot([gx], [gy], "+", color="lime", ms=12, mew=2)
    axs[1].set_title("search + GT"); axs[1].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
