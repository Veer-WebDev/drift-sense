"""Unit tests for the Drift-Sense synthetic generator and FFT-NCC localizer.

Run:  python -m pytest tests/ -q      (from the repo root)
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline import (
    generate_sample, GenerationParams, NoiseParams,
    REF_SIZE_PX, SEARCH_SIZE_PX, SCALE_FACTOR,
)
from localize import localize, LocalizeConfig, _ncc_fft_numpy, _downscale_reference
import patterns


# --------------------------------------------------------------------------- #
# Generator                                                                   #
# --------------------------------------------------------------------------- #

def test_sample_shapes_and_dtype():
    rng = np.random.default_rng(0)
    s = generate_sample("dram_1x", rng)
    assert s["reference_img"].shape == (REF_SIZE_PX, REF_SIZE_PX)
    assert s["search_img"].shape == (SEARCH_SIZE_PX, SEARCH_SIZE_PX)
    assert s["reference_img"].dtype == np.uint8
    assert s["search_img"].dtype == np.uint8


def test_gt_inside_search_and_topleft_convention():
    rng = np.random.default_rng(1)
    for _ in range(5):
        s = generate_sample("finfet_10nm", rng)
        gx, gy = s["gt_xy"]
        # center must lie inside the search image
        assert 0 <= gx <= SEARCH_SIZE_PX
        assert 0 <= gy <= SEARCH_SIZE_PX
        # box is half the reference footprint away from the center
        bx, by, bw, bh = s["gt_box"]
        assert abs((bx + bw / 2) - gx) < 1e-3
        assert abs((by + bh / 2) - gy) < 1e-3
        # reference footprint downscales to 100 px at 10x
        assert abs(bw - REF_SIZE_PX / SCALE_FACTOR) < 1e-6


def test_presets_exist():
    assert set(patterns.DRAM_PRESET_NAMES)
    assert set(patterns.FINFET_PRESET_NAMES)
    for name in patterns.DRAM_PRESET_NAMES + patterns.FINFET_PRESET_NAMES:
        p = patterns.get_preset(name)
        assert p.kind in ("dram", "finfet")


def test_augmentation_records_applied_transform_and_holds_gt():
    """Rotation/scale augmentation of the reference must be recorded and must
    NOT move the ground-truth center (GT is defined on the search image)."""
    rng = np.random.default_rng(5)
    p = GenerationParams(ref_rotation_deg_range=3.0, ref_scale_jitter=0.05)
    saw_rot = saw_scale = False
    for _ in range(8):
        s = generate_sample("dram_1x", rng, p)
        assert "applied_rotation_deg" in s and "applied_scale" in s
        assert abs(s["applied_rotation_deg"]) <= 3.0 + 1e-6
        assert abs(s["applied_scale"] - 1.0) <= 0.05 + 1e-6
        assert s["reference_img"].shape == (REF_SIZE_PX, REF_SIZE_PX)
        gx, gy = s["gt_xy"]
        assert 0 <= gx <= SEARCH_SIZE_PX and 0 <= gy <= SEARCH_SIZE_PX
        saw_rot |= abs(s["applied_rotation_deg"]) > 1e-6
        saw_scale |= abs(s["applied_scale"] - 1.0) > 1e-6
    assert saw_rot and saw_scale


def test_robust_localizer_handles_rotated_scaled_reference():
    """The multi-scale + multi-angle localizer stays sub-2px on augmented refs."""
    rng = np.random.default_rng(9)
    p = GenerationParams(ref_rotation_deg_range=3.0, ref_scale_jitter=0.05,
                         boundary_bias=0.3)
    cfg = LocalizeConfig(scales=(0.95, 1.0, 1.05), angles_deg=(-3.0, 0.0, 3.0))
    errs = []
    for _ in range(4):
        s = generate_sample("finfet_10nm", rng, p)
        r = localize(s["reference_img"], s["search_img"], cfg)
        gx, gy = s["gt_xy"]
        errs.append(np.hypot(r.x - gx, r.y - gy))
    assert np.sum(np.array(errs) <= 2.0) >= 3


# --------------------------------------------------------------------------- #
# NCC index alignment (the bug that was fixed)                                #
# --------------------------------------------------------------------------- #

def test_ncc_peak_index_alignment():
    """A template that is an exact sub-window of the search must peak at the
    correct top-left index (no (th-1, tw-1) flip/convolution offset)."""
    rng = np.random.default_rng(3)
    search = rng.random((200, 200)).astype(np.float32)
    y0, x0 = 57, 91
    tmpl = search[y0:y0 + 40, x0:x0 + 40].copy()
    ncc = _ncc_fft_numpy((search * 255).astype(np.uint8), tmpl)
    idx = int(np.argmax(ncc)); py, px = divmod(idx, ncc.shape[1])
    assert (py, px) == (y0, x0)
    assert ncc[py, px] > 0.999


def test_ncc_is_illumination_invariant():
    """Adding a constant / scaling contrast must not move the NCC peak."""
    rng = np.random.default_rng(4)
    search = rng.random((160, 160)).astype(np.float32)
    y0, x0 = 33, 77
    tmpl = search[y0:y0 + 32, x0:x0 + 32].copy()
    bright = np.clip(search * 0.5 + 0.3, 0, 1)
    ncc = _ncc_fft_numpy((bright * 255).astype(np.uint8), tmpl)
    idx = int(np.argmax(ncc)); py, px = divmod(idx, ncc.shape[1])
    assert (py, px) == (y0, x0)


# --------------------------------------------------------------------------- #
# End-to-end localization                                                     #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("preset", ["dram_1x", "dram_dense", "finfet_10nm", "finfet_7nm"])
def test_localize_subpixel_accuracy(preset):
    rng = np.random.default_rng(42)
    cfg = LocalizeConfig()
    errs = []
    for _ in range(4):
        s = generate_sample(preset, rng, GenerationParams(boundary_bias=0.3))
        r = localize(s["reference_img"], s["search_img"], cfg)
        gx, gy = s["gt_xy"]
        errs.append(np.hypot(r.x - gx, r.y - gy))
    errs = np.array(errs)
    # at least 3 of 4 must be within 2 px (allow one hard edge crop)
    assert np.sum(errs <= 2.0) >= 3


def test_localize_returns_center_in_bounds():
    rng = np.random.default_rng(7)
    s = generate_sample("dram_dense", rng)
    r = localize(s["reference_img"], s["search_img"])
    assert 0 <= r.x <= SEARCH_SIZE_PX
    assert 0 <= r.y <= SEARCH_SIZE_PX
    assert 0.0 <= r.score <= 1.5


def test_tiebreak_prefers_center():
    """With a synthetic perfectly-periodic search, ties should resolve toward
    the search center."""
    rng = np.random.default_rng(11)
    # single strong template replicated -> many equal peaks
    tmpl = rng.random((40, 40)).astype(np.float32)
    search = np.tile(tmpl, (5, 5)).astype(np.float32)  # 200x200, period 40
    cfg = LocalizeConfig(peak_rel_threshold=0.95)
    from localize import _ncc_fft_numpy
    # localize expects a reference at 10x; fake by upscaling template to 400px
    ref = np.kron(tmpl, np.ones((10, 10))) * 255
    r = localize(ref.astype(np.uint8), (search * 255).astype(np.uint8), cfg)
    cx, cy = search.shape[1] / 2, search.shape[0] / 2
    # predicted center should be one of the periodic matches near the middle
    assert abs(r.x - cx) <= 40 and abs(r.y - cy) <= 40
