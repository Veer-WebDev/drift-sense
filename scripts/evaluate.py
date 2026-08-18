"""Run the full Drift-Sense evaluation and write a report to results/.

Usage:
    python scripts/evaluate.py --n 36 --seed 20260818 [--torch] [--quick]

Outputs (under results/):
    metrics.json           full metrics (confusion matrix, timing, PR curve)
    pr_vs_noise.png        success-rate-vs-noise-regime plot
    error_hist.png         error histogram at the nominal regime
    failure_case.png       worst-error reference / search / overlay triplet
    report.md              human-readable summary table
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from evaluate import (
    evaluate, precision_vs_noise, run_case, noise_regimes,
    PRESETS, TOLERANCES_PX,
)
from localize import localize, LocalizeConfig
from pipeline import generate_sample, GenerationParams

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def _fmt_confusion(conf):
    lines = ["| tolerance | hits | total | success rate |",
             "|-----------|------|-------|--------------|"]
    for tol in TOLERANCES_PX:
        row = conf[tol]
        lines.append(f"| <= {tol:g} px | {row['hits']} | {row['total']} | {row['rate']*100:.1f}% |")
    return "\n".join(lines)


def _fmt_pr(curve):
    hdr = "| regime | " + " | ".join(f"<= {t:g}px" for t in TOLERANCES_PX) + " | median err (px) |"
    sep = "|" + "---|" * (len(TOLERANCES_PX) + 2)
    lines = [hdr, sep]
    for row in curve:
        cells = " | ".join(f"{row['rates'][t]*100:.0f}%" for t in TOLERANCES_PX)
        lines.append(f"| {row['regime']} | {cells} | {row['median_err_px']:.2f} |")
    return "\n".join(lines)


def plot_pr(curve, path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    regimes = [r["regime"] for r in curve]
    x = np.arange(len(regimes))
    for tol in TOLERANCES_PX:
        ax.plot(x, [r["rates"][tol] * 100 for r in curve], marker="o", label=f"<= {tol:g} px")
    ax.set_xticks(x); ax.set_xticklabels(regimes, rotation=30, ha="right")
    ax.set_ylabel("success rate (%)"); ax.set_ylim(-3, 103)
    ax.set_title("Localization success vs search-image noise regime")
    ax.grid(alpha=0.3); ax.legend(title="hit tolerance", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_error_hist(results, path):
    errs = np.array([r.error_px for r in results])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    hit = errs[errs <= 5]
    ax.hist(np.clip(errs, 0, 20), bins=40, color="#3a7ca5", edgecolor="k", linewidth=0.3)
    ax.axvline(5, color="crimson", ls="--", lw=1, label="5 px tolerance")
    ax.set_xlabel("center error (search px)"); ax.set_ylabel("cases")
    ax.set_title(f"Error distribution, nominal regime (n={len(errs)}, "
                 f"{100*np.mean(errs<=1):.0f}% within 1px)")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_failure(sample, res, path):
    ref = sample["reference_img"]; srch = sample["search_img"]
    gx, gy = sample["gt_xy"]; bx, by, bw, bh = sample["gt_box"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
    axs[0].imshow(ref, cmap="gray"); axs[0].set_title("reference (1 nm/px)")
    axs[0].axis("off")
    axs[1].imshow(srch, cmap="gray")
    axs[1].add_patch(mpatches.Rectangle((bx, by), bw, bh, fill=False,
                     edgecolor="lime", lw=1.5, label="ground truth"))
    axs[1].plot([gx], [gy], "+", color="lime", ms=12, mew=2)
    axs[1].plot([res.x], [res.y], "x", color="red", ms=12, mew=2)
    axs[1].set_title(f"search (10 nm/px)  GT=green  pred=red  err={np.hypot(res.x-gx,res.y-gy):.0f}px")
    axs[1].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--per-regime", type=int, default=12)
    ap.add_argument("--torch", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--augment", action="store_true",
                    help="evaluate on rotation/scale-augmented references with "
                         "the multi-scale+multi-angle robust localizer")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    cfg = LocalizeConfig(use_torch=args.torch)
    gen_kw = None
    if args.augment:
        cfg.scales = (0.90, 0.95, 1.0, 1.05, 1.10)
        cfg.angles_deg = (-3.0, -1.5, 0.0, 1.5, 3.0)
        gen_kw = dict(ref_rotation_deg_range=3.0, ref_scale_jitter=0.05)

    n = 12 if args.quick else args.n
    per = 6 if args.quick else args.per_regime

    print(f"[1/3] fixed-regime evaluation: {n} cases (nominal noise"
          f"{', augmented' if args.augment else ''})...")
    results, summary = evaluate(n_cases=n, seed=args.seed, cfg=cfg,
                                regime_name="nominal", gen_params_kw=gen_kw)
    conf = summary["confusion"]
    print(f"      median err {summary['error_px']['median']:.2f}px  "
          f"mean {summary['error_px']['mean']:.2f}px  "
          f"time {summary['time_ms']['median']:.0f}ms")
    for tol in TOLERANCES_PX:
        print(f"      <= {tol:g}px : {conf[tol]['rate']*100:.1f}%")

    print(f"[2/3] precision-vs-noise sweep: {per} cases x {len(noise_regimes())} regimes...")
    curve = precision_vs_noise(n_per_regime=per, seed=args.seed + 1, cfg=cfg,
                               gen_params_kw=gen_kw)

    print("[3/3] rendering plots + failure case...")
    plot_pr(curve, os.path.join(RESULTS, "pr_vs_noise.png"))
    plot_error_hist(results, os.path.join(RESULTS, "error_hist.png"))

    # Dedicated failure figure: the barrel-distortion regime is where rigid
    # translation NCC genuinely breaks (a geometric warp, not a shift), so it is
    # the honest documented failure mode. Find the worst case there.
    print("      rendering a genuine failure case (barrel regime)...")
    barrel_np = dict(noise_regimes())["barrel"]
    frng = np.random.default_rng(args.seed + 7)
    worst_fail = None
    for i in range(max(per, 6)):
        preset = PRESETS[i % len(PRESETS)]
        fkw = dict(search_noise=barrel_np)
        if gen_kw:
            fkw.update(gen_kw)
        params = GenerationParams(**fkw)
        s = generate_sample(preset, frng, params)
        r = localize(s["reference_img"], s["search_img"], cfg)
        gx, gy = s["gt_xy"]
        err = float(np.hypot(r.x - gx, r.y - gy))
        if worst_fail is None or err > worst_fail[0]:
            worst_fail = (err, s, r, preset, i)
    if worst_fail is not None:
        _, sample, wres, fpreset, fidx = worst_fail
        plot_failure(sample, wres, os.path.join(RESULTS, "failure_case.png"))

    metrics = {
        "config": {"n_cases": n, "seed": args.seed, "backend": "torch" if args.torch else "numpy",
                   "augment": bool(args.augment),
                   "presets": list(PRESETS), "tolerances_px": list(TOLERANCES_PX)},
        "fixed_regime_nominal": summary,
        "precision_vs_noise": curve,
        "failure_case_barrel": {"preset": fpreset, "error_px": worst_fail[0],
                                "gt_xy": sample["gt_xy"],
                                "pred_xy": (wres.x, wres.y),
                                "regime": "barrel"},
    }
    with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    report = f"""# Drift-Sense localization report

Backend: **{'torch' if args.torch else 'numpy'}**, {n} randomized cases, seed {args.seed}.
Reference augmentation (rotation +/-3 deg, scale +/-5%): **{'ON' if args.augment else 'off'}**{' (robust multi-scale+multi-angle localizer)' if args.augment else ''}.

## Confusion / success matrix (nominal search noise)

{_fmt_confusion(conf)}

Median center error **{summary['error_px']['median']:.2f} px**
({summary['error_nm']['median']:.1f} nm), mean {summary['error_px']['mean']:.2f} px,
p90 {summary['error_px']['p90']:.2f} px.

## Compute time (1000x1000 localization)

mean **{summary['time_ms']['mean']:.0f} ms**, median {summary['time_ms']['median']:.0f} ms,
p90 {summary['time_ms']['p90']:.0f} ms.

## Precision vs search-image noise

{_fmt_pr(curve)}

![PR vs noise](pr_vs_noise.png)
![Error histogram](error_hist.png)

## Documented failure case (barrel-distortion regime)

Under strong barrel distortion the search image is *geometrically warped*, not
merely shifted, so rigid translation-only NCC cannot align the template. Worst
case here ({fpreset}): error **{worst_fail[0]:.0f} px**,
GT={tuple(round(v,1) for v in sample['gt_xy'])}, pred={tuple(round(v,1) for v in (wres.x, wres.y))}.
The fix is a distortion-corrected or affine/log-polar matching stage (future work).

![Failure case](failure_case.png)
"""
    with open(os.path.join(RESULTS, "report.md"), "w") as f:
        f.write(report)
    print(f"wrote {RESULTS}\\report.md and metrics.json")


if __name__ == "__main__":
    main()
