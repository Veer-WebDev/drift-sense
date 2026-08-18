"""Run the Drift-Sense localizer on a dataset produced by generate_dataset.py
and write predictions (and optionally accuracy vs the ground-truth CSV).

Usage:
    python scripts/run_localization.py --data data/dataset --out results/predictions.csv
    python scripts/run_localization.py --data data/dataset --torch     # GPU NCC
    python scripts/run_localization.py --ref a.png --search b.png       # single pair

Output CSV columns:
    case_id, pred_x, pred_y, score, n_candidates, time_ms[, gt_x, gt_y, error_px]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from localize import localize, LocalizeConfig


def _load_gray(path):
    return np.asarray(Image.open(path).convert("L"))


def _load_gt(data_dir):
    path = os.path.join(data_dir, "ground_truth.csv")
    gt = {}
    if not os.path.exists(path):
        return gt
    with open(path) as f:
        for row in csv.DictReader(f):
            gt[row["case_id"]] = (float(row["gt_x"]), float(row["gt_y"]))
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="dataset dir with reference/ and search/")
    ap.add_argument("--ref", help="single reference image")
    ap.add_argument("--search", help="single search image")
    ap.add_argument("--out", default=os.path.join("results", "predictions.csv"))
    ap.add_argument("--torch", action="store_true")
    ap.add_argument("--multiscale", action="store_true",
                    help="try scales 9-11x to absorb zoom-ratio drift")
    args = ap.parse_args()

    cfg = LocalizeConfig(use_torch=args.torch)
    if args.multiscale:
        cfg.scales = (0.9, 0.95, 1.0, 1.05, 1.1)
        cfg.angles_deg = (-3.0, -1.5, 0.0, 1.5, 3.0)

    if args.ref and args.search:
        ref = _load_gray(args.ref); srch = _load_gray(args.search)
        t0 = time.perf_counter()
        r = localize(ref, srch, cfg)
        dt = (time.perf_counter() - t0) * 1000
        print(f"pred center = ({r.x:.2f}, {r.y:.2f})  score={r.score:.3f}  "
              f"candidates={r.n_candidates}  time={dt:.0f}ms")
        return

    if not args.data:
        ap.error("provide --data DIR or both --ref and --search")

    ref_paths = sorted(glob.glob(os.path.join(args.data, "reference", "*.png")))
    gt = _load_gt(args.data)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    have_gt = bool(gt)
    rows = []
    errs = []
    for rp in ref_paths:
        cid = os.path.splitext(os.path.basename(rp))[0]
        sp = os.path.join(args.data, "search", cid + ".png")
        if not os.path.exists(sp):
            continue
        ref = _load_gray(rp); srch = _load_gray(sp)
        t0 = time.perf_counter()
        r = localize(ref, srch, cfg)
        dt = (time.perf_counter() - t0) * 1000
        row = [cid, f"{r.x:.3f}", f"{r.y:.3f}", f"{r.score:.4f}",
               r.n_candidates, f"{dt:.1f}"]
        if have_gt and cid in gt:
            gx, gy = gt[cid]
            err = float(np.hypot(r.x - gx, r.y - gy))
            errs.append(err)
            row += [f"{gx:.3f}", f"{gy:.3f}", f"{err:.3f}"]
        rows.append(row)

    header = ["case_id", "pred_x", "pred_y", "score", "n_candidates", "time_ms"]
    if have_gt:
        header += ["gt_x", "gt_y", "error_px"]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

    print(f"localized {len(rows)} pairs -> {args.out}")
    if errs:
        errs = np.array(errs)
        print(f"  median error {np.median(errs):.2f}px  mean {errs.mean():.2f}px")
        for tol in (1, 2, 3, 5):
            print(f"  within {tol}px: {100*np.mean(errs<=tol):.0f}%")


if __name__ == "__main__":
    main()
