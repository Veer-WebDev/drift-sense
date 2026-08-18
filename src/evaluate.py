"""Evaluation harness for the Drift-Sense localizer.

Produces the numbers the PS2 brief asks for:

  * A **confusion / success matrix**: fraction of cases whose predicted centre is
    within {1, 2, 3, 5} px of ground truth (the "hit" tolerances), plus the mean
    / median / p90 Euclidean error in search pixels and nanometres.
  * **Compute time** per 1000x1000 localization (mean / median / p90).
  * A **precision-vs-noise** sweep: success rate at each tolerance as the search
    acquisition is degraded through a sequence of named noise regimes, so the
    reader can see the graceful-degradation curve.
  * At least one **explained failure case** (worst errors), saved as an image
    triplet for the write-up.

Everything is deterministic given ``seed`` so the report is reproducible.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np

from pipeline import (
    generate_sample, GenerationParams, NoiseParams,
    PIXEL_SIZE_SEARCH_NM,
)
from localize import localize, LocalizeConfig


PRESETS = ("dram_1x", "dram_dense", "dram_loose",
           "finfet_10nm", "finfet_7nm", "finfet_14nm")

TOLERANCES_PX = (1.0, 2.0, 3.0, 5.0)


# --- Noise regimes for the precision-vs-noise sweep --------------------------
# Each regime is a search-image NoiseParams. They are ordered from a clean
# capture to a heavily-degraded one (lower dose, bigger beam, drift, charging,
# barrel distortion). The reference capture is held at its clean default so the
# sweep isolates *search* degradation, which is what drifts in the field.

def noise_regimes() -> "list[tuple[str, NoiseParams]]":
    return [
        ("clean", NoiseParams(spot_size_nm=4.0, dose=250.0, detector_sigma=0.010,
                              edge_strength=0.25)),
        ("nominal", NoiseParams(spot_size_nm=6.0, dose=120.0, detector_sigma=0.020,
                                edge_strength=0.25)),
        ("low_dose", NoiseParams(spot_size_nm=7.0, dose=45.0, detector_sigma=0.040,
                                 edge_strength=0.22)),
        ("drift", NoiseParams(spot_size_nm=6.0, dose=90.0, detector_sigma=0.025,
                              edge_strength=0.25, drift_shear_px=3.0,
                              drift_jitter_px=0.6)),
        ("charging", NoiseParams(spot_size_nm=6.0, dose=90.0, detector_sigma=0.025,
                                 edge_strength=0.30, charging=6.0, vignette=0.25)),
        ("barrel", NoiseParams(spot_size_nm=6.0, dose=90.0, detector_sigma=0.025,
                               edge_strength=0.25, barrel_k=0.06, gamma=1.2)),
        ("worst", NoiseParams(spot_size_nm=8.0, dose=30.0, detector_sigma=0.055,
                              edge_strength=0.20, drift_shear_px=4.0,
                              drift_jitter_px=1.0, charging=8.0, vignette=0.3,
                              barrel_k=0.05, gamma=1.25)),
    ]


@dataclass
class CaseResult:
    idx: int
    preset: str
    regime: str
    gt_xy: tuple
    pred_xy: tuple
    error_px: float
    error_nm: float
    score: float
    n_candidates: int
    time_ms: float


def run_case(idx, preset, regime_name, search_np, rng, cfg, gen_params_kw=None):
    kw = dict(search_noise=search_np)
    if gen_params_kw:
        kw.update(gen_params_kw)
    params = GenerationParams(**kw)
    sample = generate_sample(preset, rng, params)
    t0 = time.perf_counter()
    res = localize(sample["reference_img"], sample["search_img"], cfg)
    dt = (time.perf_counter() - t0) * 1000.0
    gx, gy = sample["gt_xy"]
    err = float(np.hypot(res.x - gx, res.y - gy))
    return CaseResult(
        idx=idx, preset=preset, regime=regime_name,
        gt_xy=(gx, gy), pred_xy=(res.x, res.y),
        error_px=err, error_nm=err * PIXEL_SIZE_SEARCH_NM,
        score=res.score, n_candidates=res.n_candidates, time_ms=dt,
    ), sample


def confusion_matrix(results, tolerances=TOLERANCES_PX):
    errs = np.array([r.error_px for r in results])
    n = len(errs)
    rows = {}
    for tol in tolerances:
        hits = int(np.sum(errs <= tol))
        rows[tol] = {"hits": hits, "total": n, "rate": hits / n if n else 0.0}
    return rows


def summarize(results):
    errs = np.array([r.error_px for r in results])
    times = np.array([r.time_ms for r in results])
    return {
        "n": len(results),
        "error_px": {
            "mean": float(errs.mean()), "median": float(np.median(errs)),
            "p90": float(np.percentile(errs, 90)), "max": float(errs.max()),
        },
        "error_nm": {
            "mean": float(errs.mean() * PIXEL_SIZE_SEARCH_NM),
            "median": float(np.median(errs) * PIXEL_SIZE_SEARCH_NM),
        },
        "time_ms": {
            "mean": float(times.mean()), "median": float(np.median(times)),
            "p90": float(np.percentile(times, 90)),
        },
        "confusion": confusion_matrix(results),
    }


def evaluate(n_cases=36, seed=20260818, cfg=None, gen_params_kw=None,
             regime_name="nominal", search_np=None):
    """Fixed-regime evaluation over ``n_cases`` randomized presets."""
    cfg = cfg or LocalizeConfig()
    rng = np.random.default_rng(seed)
    if search_np is None:
        search_np = dict(noise_regimes())[regime_name]
    results = []
    for i in range(n_cases):
        preset = PRESETS[i % len(PRESETS)]
        r, _ = run_case(i, preset, regime_name, search_np, rng, cfg, gen_params_kw)
        results.append(r)
    return results, summarize(results)


def precision_vs_noise(n_per_regime=12, seed=99, cfg=None, gen_params_kw=None):
    """Success rate at each tolerance across the noise regimes."""
    cfg = cfg or LocalizeConfig()
    curve = []
    for regime_name, np_ in noise_regimes():
        rng = np.random.default_rng(seed)  # same crops across regimes
        results = []
        for i in range(n_per_regime):
            preset = PRESETS[i % len(PRESETS)]
            r, _ = run_case(i, preset, regime_name, np_, rng, cfg, gen_params_kw)
            results.append(r)
        s = summarize(results)
        curve.append({
            "regime": regime_name,
            "rates": {tol: s["confusion"][tol]["rate"] for tol in TOLERANCES_PX},
            "median_err_px": s["error_px"]["median"],
            "mean_err_px": s["error_px"]["mean"],
        })
    return curve
