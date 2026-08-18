"""Physically-motivated SEM (scanning electron microscope) imaging model.

Turns a clean layout intensity field into a realistic SEM-like grayscale image
by applying, in acquisition order:

  1. Edge brightening        -- secondary-electron (SE) yield rises at feature
                                edges/sidewalls (the "edge effect"). Modelled as
                                a positive gradient-magnitude term added before
                                blur. Ref: Goldstein et al., *Scanning Electron
                                Microscopy and X-ray Microanalysis*; Reimer,
                                *Scanning Electron Microscopy*.
  2. Beam-spot PSF blur      -- finite probe size + aberrations blur the image.
                                Gaussian PSF, optional astigmatism (anisotropic
                                sigma_x != sigma_y). Ref: Reimer (SEM optics);
                                Goldstein et al. (probe size / resolution).
  3. Geometric distortion    -- barrel/pincushion from scan-field non-linearity.
                                Ref: Postek & Vladar, NIST SEM metrology work on
                                scan distortion.
  4. Raster drift + jitter   -- stage drift / thermal / vibration during the
                                raster scan produce a slow shear plus per-line
                                jitter. This is the *navigation-error* physics
                                the whole PS2 is about. Ref: Applied Materials
                                Drift-Sense brief; NIST SEM drift studies.
  5. Charging streaks        -- insulating regions accumulate charge and produce
                                bright horizontal streaks/banding. Ref: Cazaux,
                                *J. Appl. Phys.* on SEM charging; Reimer.
  6. Vignette + gamma        -- detector/collection-efficiency falloff toward the
                                field edge and a display/detector gamma. Ref:
                                general SEM detector response literature.
  7. Poisson shot noise      -- finite electron dose: pixel counts are Poisson.
                                Ref: Goldstein et al. (dose/noise); Seah & Dench.
  8. Detector Gaussian noise -- readout/amplifier noise, additive Gaussian.

Every stage is individually toggleable and seeded, so the dataset generator can
sweep one knob at a time for the precision-recall-vs-noise study the PS2 asks
for. Reference and wide-search images are imaged with *independent* noise draws
(they are two separate captures), which is enforced by the caller passing two
different RNGs / dose levels.

All functions operate on float32 arrays in [0, 1] (values may transiently exceed
[0, 1] mid-pipeline; the final image is clipped by the caller).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


# --------------------------------------------------------------------------- #
# 1. Edge brightening (SE edge effect)
# --------------------------------------------------------------------------- #
def add_edge_brightening(img: np.ndarray, strength: float = 0.35, sigma_px: float = 1.2) -> np.ndarray:
    """Add a gradient-magnitude term to brighten feature edges.

    SE yield increases where the surface normal tilts toward the detector, i.e.
    at sidewalls/edges. Approximated by the smoothed gradient magnitude.
    """
    if strength <= 0:
        return img
    gy, gx = np.gradient(gaussian_filter(img, sigma_px))
    edge = np.hypot(gx, gy)
    m = edge.max()
    if m > 0:
        edge = edge / m
    return img + strength * edge


# --------------------------------------------------------------------------- #
# 2. Beam-spot PSF blur (+ astigmatism)
# --------------------------------------------------------------------------- #
def gaussian_psf_blur(
    img: np.ndarray,
    spot_size_nm: float,
    pixel_size_nm: float,
    astigmatism_ratio: float = 1.0,
) -> np.ndarray:
    """Blur by a Gaussian probe. ``astigmatism_ratio`` stretches sigma along x.

    spot_size_nm is treated as the Gaussian sigma in nm; convert to pixels.
    """
    sigma_px = max(spot_size_nm / max(pixel_size_nm, 1e-6), 0.0)
    if sigma_px <= 0:
        return img.astype(np.float32, copy=True)
    sigma_y = sigma_px
    sigma_x = sigma_px * astigmatism_ratio
    return gaussian_filter(img, sigma=(sigma_y, sigma_x)).astype(np.float32)


# --------------------------------------------------------------------------- #
# 3. Barrel / pincushion distortion
# --------------------------------------------------------------------------- #
def apply_barrel_distortion(img: np.ndarray, k: float) -> np.ndarray:
    """Radial distortion. k>0 barrel, k<0 pincushion. Normalised radius."""
    if abs(k) < 1e-9:
        return img.astype(np.float32, copy=True)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    nx = (xx - cx) / cx
    ny = (yy - cy) / cy
    r2 = nx * nx + ny * ny
    factor = 1.0 + k * r2
    src_x = cx + (nx * factor) * cx
    src_y = cy + (ny * factor) * cy
    out = map_coordinates(img, [src_y.ravel(), src_x.ravel()], order=1, mode="reflect")
    return out.reshape(h, w).astype(np.float32)


# --------------------------------------------------------------------------- #
# 4. Raster drift + jitter  (the navigation-error physics)
# --------------------------------------------------------------------------- #
def apply_raster_drift(
    img: np.ndarray,
    shear_amplitude_px: float,
    jitter_std_px: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Model slow drift (row-dependent horizontal shear that grows down the
    frame) plus per-row random jitter, as accumulated during a raster scan."""
    if shear_amplitude_px <= 0 and jitter_std_px <= 0:
        return img.astype(np.float32, copy=True)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # linear drift: shift grows from 0 at top to shear_amplitude at bottom
    drift = shear_amplitude_px * (yy / max(h - 1, 1))
    if jitter_std_px > 0:
        row_jit = rng.normal(0.0, jitter_std_px, size=h).astype(np.float32)
        drift = drift + row_jit[:, None]
    src_x = xx + drift
    out = map_coordinates(img, [yy.ravel(), src_x.ravel()], order=1, mode="reflect")
    return out.reshape(h, w).astype(np.float32)


# --------------------------------------------------------------------------- #
# 5. Charging streaks
# --------------------------------------------------------------------------- #
def add_charging_streaks(
    img: np.ndarray,
    streak_prob: float,
    intensity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bright horizontal streaks from local charge accumulation.

    ``streak_prob`` is the expected number of streaks (Poisson); each streak is a
    few rows tall with a bright additive bias that decays along the row.
    """
    if streak_prob <= 0 or intensity <= 0:
        return img.astype(np.float32, copy=True)
    out = img.astype(np.float32, copy=True)
    h, w = img.shape[:2]
    n = rng.poisson(streak_prob)
    for _ in range(int(n)):
        row = int(rng.integers(0, h))
        thick = int(rng.integers(1, 4))
        start = int(rng.integers(0, w))
        amp = intensity * 0.05 * float(rng.uniform(0.5, 1.5))
        decay = np.linspace(1.0, 0.0, max(w - start, 1), dtype=np.float32)
        out[row:row + thick, start:] += amp * decay[None, :]
    return out


# --------------------------------------------------------------------------- #
# 6. Vignette + gamma
# --------------------------------------------------------------------------- #
def apply_vignette(img: np.ndarray, strength: float) -> np.ndarray:
    """Multiplicative radial falloff. strength in [0,1]; 0 = none."""
    if strength <= 0:
        return img.astype(np.float32, copy=True)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    mask = 1.0 - strength * np.clip(r / np.sqrt(2.0), 0.0, 1.0) ** 2
    return (img * mask).astype(np.float32)


def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    if gamma == 1.0:
        return img.astype(np.float32, copy=True)
    base = np.clip(img, 0.0, None)
    return np.power(base, gamma).astype(np.float32)


# --------------------------------------------------------------------------- #
# 7 + 8. Shot + detector noise (dose-dependent)
# --------------------------------------------------------------------------- #
def add_shot_and_detector_noise(
    img: np.ndarray,
    dose: float,
    detector_noise_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Poisson shot noise scaled by electron dose, plus additive Gaussian.

    Higher ``dose`` = more electrons per pixel = higher SNR. We interpret the
    normalised intensity as a mean electron count of ``dose * intensity`` and
    draw Poisson counts, then renormalise. ``detector_noise_sigma`` is in the
    same normalised units (fraction of full scale) after conversion.
    """
    out = img.astype(np.float32, copy=True)
    if dose and dose > 0:
        lam = np.clip(out, 0.0, None) * dose
        counts = rng.poisson(lam).astype(np.float32)
        out = counts / dose
    if detector_noise_sigma and detector_noise_sigma > 0:
        out = out + rng.normal(0.0, detector_noise_sigma, size=out.shape).astype(np.float32)
    return out


# --------------------------------------------------------------------------- #
# High-level convenience: full acquisition of a reference-resolution crop
# --------------------------------------------------------------------------- #
def image_reference(
    clean: np.ndarray,
    pixel_size_nm: float,
    spot_size_nm: float,
    dose: float,
    rng: np.random.Generator,
    *,
    detector_noise_sigma: float = 3.0,
    drift_jitter_px: float = 0.0,
    edge_strength: float = 0.35,
    astigmatism_ratio: float = 1.0,
) -> np.ndarray:
    """Apply a compact SEM acquisition chain and return a uint8 image.

    Used by the slide-asset generator and quick demos. The dataset generator
    calls the individual stages directly for finer control.
    """
    img = add_edge_brightening(clean, strength=edge_strength)
    img = gaussian_psf_blur(img, spot_size_nm, pixel_size_nm, astigmatism_ratio)
    if drift_jitter_px > 0:
        img = apply_raster_drift(img, shear_amplitude_px=0.0, jitter_std_px=drift_jitter_px, rng=rng)
    img = add_shot_and_detector_noise(img, dose, detector_noise_sigma / 255.0, rng)
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
