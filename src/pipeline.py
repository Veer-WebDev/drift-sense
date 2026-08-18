"""Drift-Sense synthetic dataset generator.

Produces a matched (reference, wide-search) grayscale image pair plus the
ground-truth location of the reference pattern inside the wide-search image.

Geometry (from the Applied Materials PS2 brief):

  * Reference    : 1000x1000 px at PIXEL_SIZE_REF_NM   = 1 nm/px  (1 um FOV).
  * Wide-search  : 1000x1000 px at PIXEL_SIZE_SEARCH_NM = 10 nm/px (10 um FOV),
                   i.e. the same pixel count over 10x the physical area, so the
                   reference pattern appears shrunk by SCALE_FACTOR = 10 inside
                   the search image.

Method:

  1. Render a large "fine canvas" of the chosen die layout at 1 nm/px covering
     the full 10 um search field (so the periodic pattern repeats naturally).
  2. The reference crop is a 1000x1000 (1 um) window of that fine canvas, imaged
     as a high-resolution, higher-dose capture.
  3. The wide-search image is the entire fine canvas resized 10x down to
     1000x1000 (10 nm/px), imaged as a separate, noisier, lower-dose capture,
     with optional drift/distortion/charging.
  4. Ground truth is the *center* of the reference window expressed in
     wide-search pixel coordinates: gt = (crop_center_fine / SCALE_FACTOR), with
     [0,0] at top-left (the PS2 CSV convention).

Reference and wide-search are imaged with independent RNGs (separate captures).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import zoom, rotate

from patterns import get_preset, generate_canvas, CONTACT_LEVEL
import sem_imaging


PIXEL_SIZE_REF_NM = 1.0
PIXEL_SIZE_SEARCH_NM = 10.0
SCALE_FACTOR = 10
REF_SIZE_PX = 1000
SEARCH_SIZE_PX = 1000
FINE_SIZE_PX = SEARCH_SIZE_PX * SCALE_FACTOR  # 10000 px at 1 nm/px = 10 um


@dataclass
class NoiseParams:
    """SEM acquisition parameters. Reference and search each get their own set;
    the search is noisier by default (the PS2 says test search images are
    noisier). Every field maps to a literature-justified stage in sem_imaging."""

    spot_size_nm: float = 3.0            # beam PSF sigma (nm)
    astigmatism_ratio: float = 1.0       # sigma_x / sigma_y
    dose: float = 300.0                  # electrons/px scale (higher = cleaner)
    detector_sigma: float = 0.01         # additive Gaussian (fraction of scale)
    edge_strength: float = 0.35
    vignette: float = 0.0
    gamma: float = 1.0
    barrel_k: float = 0.0
    charging: float = 0.0                # expected streak count
    drift_shear_px: float = 0.0          # slow raster drift (search px)
    drift_jitter_px: float = 0.0


@dataclass
class GenerationParams:
    """Controls the geometry / augmentation of a generated pair."""

    boundary_bias: float = 0.0           # 0 = crop anywhere; 1 = force near a
                                         # mat/tile boundary (harder localization)
    rotation_deg_range: float = 0.0      # small polygon rotation (0..this), deg
    linewidth_bias_nm_range: float = 0.0 # +/- CD variation applied to reference
    ref_rotation_deg_range: float = 0.0  # reference-only in-plane rotation
                                         # (+/- this many deg) about the crop
                                         # center; models stage/raster rotation
                                         # between the two captures. GT center is
                                         # rotation-invariant so it is unchanged.
    ref_scale_jitter: float = 0.0        # reference-only zoom-ratio error: the
                                         # reference is rescaled by a factor drawn
                                         # from 1 +/- this (e.g. 0.03 = +/-3%),
                                         # modelling magnification miscalibration.
    n_mats: int = 12                     # fine canvas is an n_mats x n_mats grid
                                         # of distinct mats (varied preset+phase)
                                         # so global periodicity is broken and the
                                         # reference has a locally-unique match
    mat_boundary_nm: float = 40.0        # bright scribe/boundary between mats
    ref_noise: NoiseParams = field(default_factory=NoiseParams)
    search_noise: NoiseParams = field(
        default_factory=lambda: NoiseParams(
            spot_size_nm=6.0, dose=120.0, detector_sigma=0.02, edge_strength=0.25
        )
    )


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def _rescale_keep_size(img: np.ndarray, factor: float) -> np.ndarray:
    """Zoom ``img`` by ``factor`` about its center, then center-crop or pad back
    to the original shape. Used for reference-only magnification jitter so the
    crop center (the ground truth) is preserved."""
    h, w = img.shape
    z = zoom(img, factor, order=1).astype(np.float32)
    zh, zw = z.shape
    out = np.empty((h, w), dtype=np.float32)
    if zh >= h:
        sy = (zh - h) // 2
        z = z[sy:sy + h, :]
    if zw >= w:
        sx = (zw - w) // 2
        z = z[:, sx:sx + w]
    zh, zw = z.shape
    # pad if the rescaled image is smaller than target (factor < 1)
    py0 = (h - zh) // 2
    px0 = (w - zw) // 2
    out[:] = np.pad(z, ((py0, h - zh - py0), (px0, w - zw - px0)), mode="reflect") \
        if (zh < h or zw < w) else z
    return out


def generate_fine_canvas(
    preset_name: str,
    rng: np.random.Generator,
    params: GenerationParams,
) -> np.ndarray:
    """Render the full 10 um fine canvas (float32 [0,1]).

    The canvas is tiled into an ``n_mats`` x ``n_mats`` grid of distinct "mats".
    Every mat is the *same architecture family* as ``preset_name`` but uses a
    different preset variant and an independent phase, and mats are separated by
    a bright scribe/boundary line. This mirrors how a real die is a mosaic of
    functional blocks rather than one infinite periodic field: it breaks global
    periodicity so a 1 um reference window has a locally *unique* best match,
    while still leaving large periodic regions where naive matching can fail
    (the intended hard case).
    """
    from patterns import (
        DRAM_PRESET_NAMES, FINFET_PRESET_NAMES, get_preset as _gp,
    )

    base = get_preset(preset_name)
    family = DRAM_PRESET_NAMES if base.kind == "dram" else FINFET_PRESET_NAMES

    n = max(int(params.n_mats), 1)
    canvas = np.empty((FINE_SIZE_PX, FINE_SIZE_PX), dtype=np.float32)
    edges = np.linspace(0, FINE_SIZE_PX, n + 1).astype(int)
    lw_bias_global = 0.0
    if params.linewidth_bias_nm_range > 0:
        lw_bias_global = float(rng.uniform(-params.linewidth_bias_nm_range, params.linewidth_bias_nm_range))

    for iy in range(n):
        for ix in range(n):
            y0, y1 = edges[iy], edges[iy + 1]
            x0, x1 = edges[ix], edges[ix + 1]
            side = max(y1 - y0, x1 - x0)
            # pick a family variant for this mat (varies phase + pitch)
            mat_preset_name = family[int(rng.integers(0, len(family)))]
            mat_preset = _gp(mat_preset_name)
            tile = generate_canvas(
                side, mat_preset, PIXEL_SIZE_REF_NM, rng,
                linewidth_bias_nm=lw_bias_global,
            )
            canvas[y0:y1, x0:x1] = tile[: y1 - y0, : x1 - x0]

    # Bright scribe boundaries between mats (a few nm wide at 1 nm/px).
    if params.mat_boundary_nm > 0:
        bw = max(int(params.mat_boundary_nm), 1)
        for e in edges[1:-1]:
            canvas[max(e - bw // 2, 0): e + bw // 2, :] = CONTACT_LEVEL
            canvas[:, max(e - bw // 2, 0): e + bw // 2] = CONTACT_LEVEL

    if params.rotation_deg_range > 0:
        ang = float(rng.uniform(-params.rotation_deg_range, params.rotation_deg_range))
        if abs(ang) > 1e-3:
            canvas = rotate(canvas, ang, reshape=False, order=1, mode="reflect").astype(np.float32)
    return canvas


def _pick_crop_origin(rng: np.random.Generator, params: GenerationParams) -> tuple[int, int]:
    """Choose the top-left (x0, y0) of the 1 um reference window in fine-canvas
    coordinates. With boundary_bias>0, bias toward positions whose 10x-downscaled
    location sits near a search-pixel boundary (harder subpixel case)."""
    max0 = FINE_SIZE_PX - REF_SIZE_PX
    x0 = int(rng.integers(0, max0 + 1))
    y0 = int(rng.integers(0, max0 + 1))
    if params.boundary_bias > 0 and rng.uniform() < params.boundary_bias:
        # nudge so the center lands near a half-pixel in search space
        x0 = int(round(x0 / SCALE_FACTOR) * SCALE_FACTOR + SCALE_FACTOR // 2)
        y0 = int(round(y0 / SCALE_FACTOR) * SCALE_FACTOR + SCALE_FACTOR // 2)
        x0 = min(max(x0, 0), max0)
        y0 = min(max(y0, 0), max0)
    return x0, y0


def _image_reference_crop(crop: np.ndarray, np_: NoiseParams, rng: np.random.Generator) -> np.ndarray:
    img = sem_imaging.add_edge_brightening(crop, strength=np_.edge_strength)
    img = sem_imaging.gaussian_psf_blur(img, np_.spot_size_nm, PIXEL_SIZE_REF_NM, np_.astigmatism_ratio)
    img = sem_imaging.add_shot_and_detector_noise(img, np_.dose, np_.detector_sigma, rng)
    return img


def _image_search(fine: np.ndarray, np_: NoiseParams, rng: np.random.Generator) -> np.ndarray:
    """Downscale the fine canvas 10x and apply the search acquisition chain."""
    search = zoom(fine, 1.0 / SCALE_FACTOR, order=1).astype(np.float32)
    # ensure exact 1000x1000
    search = search[:SEARCH_SIZE_PX, :SEARCH_SIZE_PX]
    img = sem_imaging.add_edge_brightening(search, strength=np_.edge_strength)
    img = sem_imaging.gaussian_psf_blur(img, np_.spot_size_nm, PIXEL_SIZE_SEARCH_NM, np_.astigmatism_ratio)
    if np_.barrel_k:
        img = sem_imaging.apply_barrel_distortion(img, np_.barrel_k)
    if np_.drift_shear_px or np_.drift_jitter_px:
        img = sem_imaging.apply_raster_drift(img, np_.drift_shear_px, np_.drift_jitter_px, rng)
    if np_.charging:
        img = sem_imaging.add_charging_streaks(img, np_.charging, intensity=2.0, rng=rng)
    if np_.vignette:
        img = sem_imaging.apply_vignette(img, np_.vignette)
    if np_.gamma != 1.0:
        img = sem_imaging.apply_gamma(img, np_.gamma)
    img = sem_imaging.add_shot_and_detector_noise(img, np_.dose, np_.detector_sigma, rng)
    return img


def generate_sample(
    preset_name: str,
    rng: np.random.Generator,
    params: GenerationParams | None = None,
) -> dict:
    """Generate one (reference, wide-search, gt) sample.

    Returns a dict with:
      reference_img : uint8 (1000,1000)   high-res 1 nm/px reference
      search_img    : uint8 (1000,1000)   wide 10 nm/px search
      gt_xy         : (x, y) float        true center of the reference pattern
                                          in search pixels, [0,0] top-left
      gt_box        : (x0, y0, w, h)      reference footprint in search pixels
      mat_rects     : list                (kept for API parity; empty here)
      preset        : str
    """
    params = params or GenerationParams()
    # Independent RNG streams for the two captures (separate acquisitions).
    ref_rng = np.random.default_rng(rng.integers(0, 2**32 - 1))
    search_rng = np.random.default_rng(rng.integers(0, 2**32 - 1))

    fine = generate_fine_canvas(preset_name, rng, params)
    x0, y0 = _pick_crop_origin(rng, params)
    crop = fine[y0:y0 + REF_SIZE_PX, x0:x0 + REF_SIZE_PX].astype(np.float32)

    # Reference-only geometric augmentation (rotation + scale), applied about the
    # crop center so the ground-truth center is preserved. These model the raster
    # rotation and magnification miscalibration between the reference and search
    # captures that the localizer must tolerate (see CITATIONS.md).
    applied_rot = 0.0
    applied_scale = 1.0
    if params.ref_rotation_deg_range > 0:
        applied_rot = float(rng.uniform(-params.ref_rotation_deg_range,
                                        params.ref_rotation_deg_range))
        if abs(applied_rot) > 1e-3:
            crop = rotate(crop, applied_rot, reshape=False, order=1,
                          mode="reflect").astype(np.float32)
    if params.ref_scale_jitter > 0:
        applied_scale = float(rng.uniform(1.0 - params.ref_scale_jitter,
                                          1.0 + params.ref_scale_jitter))
        if abs(applied_scale - 1.0) > 1e-4:
            crop = _rescale_keep_size(crop, applied_scale)

    reference_img = _to_uint8(_image_reference_crop(crop, params.ref_noise, ref_rng))
    search_img = _to_uint8(_image_search(fine, params.search_noise, search_rng))

    # GT: center of the reference window in *search* coordinates.
    cx_fine = x0 + REF_SIZE_PX / 2.0
    cy_fine = y0 + REF_SIZE_PX / 2.0
    gt_x = cx_fine / SCALE_FACTOR
    gt_y = cy_fine / SCALE_FACTOR
    gt_box = (x0 / SCALE_FACTOR, y0 / SCALE_FACTOR, REF_SIZE_PX / SCALE_FACTOR, REF_SIZE_PX / SCALE_FACTOR)

    return {
        "reference_img": reference_img,
        "search_img": search_img,
        "gt_xy": (float(gt_x), float(gt_y)),
        "gt_box": gt_box,
        "mat_rects": [],
        "applied_rotation_deg": applied_rot,
        "applied_scale": applied_scale,
        "preset": preset_name,
    }
