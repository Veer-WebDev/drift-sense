"""Reference-in-search localization for the Drift-Sense navigation problem.

Given a high-resolution reference image (1 nm/px) and a wide-search image
(10 nm/px, 10x FOV), find the (x, y) center of the reference pattern inside the
search image, accounting for the known 10x zoom ratio.

Algorithm (classical, GPU-optional, O(N^2 log N) via FFT):

  1. Downscale the reference by SCALE_FACTOR (10x) so its pixel size matches the
     search image (10 nm/px). The pattern now appears at 1:1 scale.
  2. Zero-mean both the down-scaled reference (the template) and the search
     image, then compute the *normalized* cross-correlation (NCC) via FFT. NCC
     is illumination-invariant (mean/contrast changes don't move the peak),
     which matters because reference and search are independent captures.
  3. The NCC peak (x, y) is the top-left of the best match; add half the template
     size to get the center. Refine to sub-pixel with a 2-D quadratic fit on the
     3x3 neighbourhood of the peak.
  4. If several correlation peaks are near-equal (a highly periodic array yields
     many similar matches), report the candidate whose center is closest to the
     search-image center, per the PS2 tie-break rule.

Optional robustness:
  * multi-scale : try a few scales around 10x (e.g. 9-11x) to absorb calibration
                  drift in the zoom ratio.
  * multi-angle : try a few small rotations to absorb 1-3 deg raster rotation.

The correlation is done with numpy.fft by default and torch.fft on CUDA when
available and requested, for the throughput measurement on 1k x 1k images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import zoom


SCALE_FACTOR = 10


@dataclass
class LocalizeConfig:
    scale_factor: float = float(SCALE_FACTOR)
    scales: tuple[float, ...] = (1.0,)          # multipliers on scale_factor
    angles_deg: tuple[float, ...] = (0.0,)      # small template rotations
    peak_rel_threshold: float = 0.9             # candidates >= this * best peak
    max_candidates: int = 12
    subpixel: bool = True
    use_torch: bool = False                     # GPU NCC when available


@dataclass
class LocalizeResult:
    x: float
    y: float
    score: float
    n_candidates: int
    all_candidates: list                        # [(x, y, score), ...]


def _zero_mean(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return a - a.mean()


def _downscale_reference(reference: np.ndarray, scale: float) -> np.ndarray:
    """Downscale reference so its pixel size matches the search image."""
    ref = reference.astype(np.float32) / 255.0
    factor = 1.0 / scale
    tmpl = zoom(ref, factor, order=1).astype(np.float32)
    return tmpl


def _ncc_fft_numpy(search: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Normalized cross-correlation map via FFT (numpy).

    Returns an array the size of ``search`` where entry (y, x) is the NCC of the
    template's top-left placed at (y, x). Uses the standard local-sum
    normalization (Lewis, "Fast Normalized Cross-Correlation", 1995).
    """
    s = search.astype(np.float32) / 255.0
    t = template.astype(np.float32)
    th, tw = t.shape
    H, W = s.shape

    t0 = t - t.mean()
    t_norm = np.sqrt((t0 * t0).sum()) + 1e-8

    # Sliding cross-correlation via the FFT conjugate identity:
    #   corr(s, t0)[y, x] = sum_{a,b} s[y+a, x+b] * t0[a, b]
    #                     = irfft2( FFT(s) * conj(FFT(t0)) )[y, x]
    # with t0 zero-padded at the top-left. For the valid region (y <= H-th,
    # x <= W-tw) there is no circular wraparound, so the index (y, x) is exactly
    # the template top-left position. (Using a flip+convolution instead shifts
    # the result by (th-1, tw-1); the conjugate form keeps indices aligned.)
    fs = np.fft.rfft2(s, s=(H, W))
    ft = np.fft.rfft2(t0, s=(H, W))
    num = np.fft.irfft2(fs * np.conj(ft), s=(H, W))

    # Local sums of s and s^2 over the template window (same conjugate identity).
    ones = np.ones((th, tw), dtype=np.float32)
    f_ones = np.fft.rfft2(ones, s=(H, W))
    local_sum = np.fft.irfft2(fs * np.conj(f_ones), s=(H, W))
    fs2 = np.fft.rfft2(s * s, s=(H, W))
    local_sum2 = np.fft.irfft2(fs2 * np.conj(f_ones), s=(H, W))

    n = th * tw
    denom_s = local_sum2 - (local_sum * local_sum) / n
    denom_s = np.clip(denom_s, 0.0, None)
    denom = np.sqrt(denom_s) * t_norm + 1e-8
    ncc = num / denom

    # Only positions where the full template fits are valid.
    valid = np.full((H, W), -1.0, dtype=np.float32)
    valid[: H - th + 1, : W - tw + 1] = ncc[: H - th + 1, : W - tw + 1]
    return valid


def _ncc_fft_torch(search: np.ndarray, template: np.ndarray):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = torch.from_numpy(search.astype(np.float32) / 255.0).to(dev)
    t = torch.from_numpy(template.astype(np.float32)).to(dev)
    th, tw = t.shape
    H, W = s.shape
    t0 = t - t.mean()
    t_norm = torch.sqrt((t0 * t0).sum()) + 1e-8
    fs = torch.fft.rfft2(s, s=(H, W))
    ft = torch.fft.rfft2(t0, s=(H, W))
    num = torch.fft.irfft2(fs * torch.conj(ft), s=(H, W))
    ones = torch.ones((th, tw), device=dev)
    f_ones = torch.fft.rfft2(ones, s=(H, W))
    local_sum = torch.fft.irfft2(fs * torch.conj(f_ones), s=(H, W))
    fs2 = torch.fft.rfft2(s * s, s=(H, W))
    local_sum2 = torch.fft.irfft2(fs2 * torch.conj(f_ones), s=(H, W))
    n = th * tw
    denom_s = torch.clamp(local_sum2 - (local_sum * local_sum) / n, min=0.0)
    denom = torch.sqrt(denom_s) * t_norm + 1e-8
    ncc = num / denom
    valid = torch.full((H, W), -1.0, device=dev)
    valid[: H - th + 1, : W - tw + 1] = ncc[: H - th + 1, : W - tw + 1]
    return valid.detach().cpu().numpy()


def _subpixel_peak(ncc: np.ndarray, py: int, px: int) -> tuple[float, float]:
    """2-D quadratic sub-pixel refinement around integer peak (py, px)."""
    H, W = ncc.shape
    if py <= 0 or py >= H - 1 or px <= 0 or px >= W - 1:
        return float(py), float(px)
    c = ncc[py, px]
    dx = (ncc[py, px + 1] - ncc[py, px - 1]) / 2.0
    dxx = ncc[py, px + 1] - 2 * c + ncc[py, px - 1]
    dy = (ncc[py + 1, px] - ncc[py - 1, px]) / 2.0
    dyy = ncc[py + 1, px] - 2 * c + ncc[py - 1, px]
    ox = -dx / dxx if abs(dxx) > 1e-6 else 0.0
    oy = -dy / dyy if abs(dyy) > 1e-6 else 0.0
    ox = float(np.clip(ox, -1.0, 1.0))
    oy = float(np.clip(oy, -1.0, 1.0))
    return py + oy, px + ox


def _find_candidates(ncc: np.ndarray, template_shape, cfg: LocalizeConfig):
    """Return candidate centers (x, y, score) from NCC peaks above threshold,
    non-max-suppressed by the template footprint."""
    th, tw = template_shape
    best = float(ncc.max())
    thr = cfg.peak_rel_threshold * best
    work = ncc.copy()
    cands = []
    for _ in range(cfg.max_candidates):
        idx = int(np.argmax(work))
        py, px = divmod(idx, work.shape[1])
        score = float(work[py, px])
        if score < thr or score < 0:
            break
        ry, rx = _subpixel_peak(ncc, py, px) if cfg.subpixel else (py, px)
        cx = rx + tw / 2.0
        cy = ry + th / 2.0
        cands.append((float(cx), float(cy), score))
        # suppress a template-sized neighbourhood
        y0 = max(py - th // 2, 0); y1 = min(py + th // 2, work.shape[0])
        x0 = max(px - tw // 2, 0); x1 = min(px + tw // 2, work.shape[1])
        work[y0:y1, x0:x1] = -1.0
    return cands, best


def localize(reference: np.ndarray, search: np.ndarray, cfg: LocalizeConfig | None = None) -> LocalizeResult:
    """Locate the reference pattern center inside the search image.

    Returns the best center (x, y) in search-pixel coordinates ([0,0] top-left).
    Ties among near-equal periodic matches are broken toward the search center.
    """
    cfg = cfg or LocalizeConfig()
    H, W = search.shape
    center_xy = np.array([W / 2.0, H / 2.0])

    all_cands: list[tuple[float, float, float]] = []
    ncc_fn = _ncc_fft_torch if cfg.use_torch else _ncc_fft_numpy

    for smul in cfg.scales:
        scale = cfg.scale_factor * smul
        template = _downscale_reference(reference, scale)
        if template.shape[0] >= H or template.shape[1] >= W:
            continue
        for ang in cfg.angles_deg:
            tmpl = template
            if abs(ang) > 1e-3:
                from scipy.ndimage import rotate as _rot
                tmpl = _rot(template, ang, reshape=False, order=1, mode="reflect").astype(np.float32)
            ncc = ncc_fn(search, tmpl)
            cands, _ = _find_candidates(ncc, tmpl.shape, cfg)
            all_cands.extend(cands)

    if not all_cands:
        return LocalizeResult(W / 2.0, H / 2.0, 0.0, 0, [])

    best_score = max(c[2] for c in all_cands)
    thr = cfg.peak_rel_threshold * best_score
    near = [c for c in all_cands if c[2] >= thr]
    # Tie-break: among near-equal peaks, the one closest to the search center.
    near.sort(key=lambda c: np.hypot(c[0] - center_xy[0], c[1] - center_xy[1]))
    x, y, score = near[0]
    return LocalizeResult(float(x), float(y), float(score), len(near), all_cands)
