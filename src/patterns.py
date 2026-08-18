"""Procedural DRAM- and FinFET-style layout generators.

All patterns are rendered as grayscale intensity fields on a coordinate grid at
a caller-specified pixel size (nm/px). Rendering is analytic and vectorised over
1-D coordinate axes, so a large "fine canvas" (e.g. 10000x10000 at 1 nm/px) is
cheap in both time and memory: we never allocate O(N^2) intermediate line masks.

Design intent for the Drift-Sense (Applied Materials PS2) navigation problem:

* DRAM-style  -- a periodic array of horizontal *word lines* and vertical
  *bit lines* crossing at right angles, with a *storage-node contact* dot at
  every intersection. This mirrors the folded/open bit-line memory-cell array
  described in JEDEC DRAM device literature and public DRAM layout write-ups
  (see README citations: EE Times Hynix DRAM layout; IRDS More-Moore).

* FinFET-style -- a dense set of parallel vertical *fins* crossed by one or more
  horizontal *gate* bars, following the fin/gate/contact stack described in the
  IBM FinFET device-structure publication and the IRDS/ITRS roadmaps.

Only publicly known structural characteristics are used; no proprietary fab data.

Intensity convention: background (substrate) is a mid-low grey; raised/con-
ductive features (lines, gates, contacts) are brighter, matching secondary-
electron SEM contrast where edges and raised metal read brighter than recessed
dielectric. Values are float32 in [0, 1]; the SEM imaging model adds edge
brightening, blur and noise on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- #
# Preset definitions
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DramPreset:
    """Geometry for a DRAM-style word/bit-line + contact array (nm units)."""

    name: str
    word_pitch_nm: float          # vertical spacing of horizontal word lines
    bit_pitch_nm: float           # horizontal spacing of vertical bit lines
    word_linewidth_nm: float
    bit_linewidth_nm: float
    contact_radius_nm: float
    kind: str = "dram"


@dataclass(frozen=True)
class FinfetPreset:
    """Geometry for a FinFET-style fin + gate array (nm units)."""

    name: str
    fin_pitch_nm: float           # horizontal spacing of vertical fins
    fin_width_nm: float
    gate_pitch_nm: float          # vertical spacing of horizontal gate bars
    gate_width_nm: float
    contact_radius_nm: float
    kind: str = "finfet"


# Pitches are chosen in a plausible public range. Real nodes are far smaller,
# but the *ratio* of pitch to the 1 nm reference / 10 nm search pixel size is
# what governs periodicity and aliasing, which is the point of the exercise.
DRAM_PRESETS = {
    "dram_1x": DramPreset("dram_1x", 90.0, 70.0, 22.0, 18.0, 14.0),
    "dram_dense": DramPreset("dram_dense", 60.0, 48.0, 16.0, 13.0, 10.0),
    "dram_loose": DramPreset("dram_loose", 130.0, 110.0, 34.0, 28.0, 20.0),
    "dram_wide": DramPreset("dram_wide", 150.0, 90.0, 30.0, 20.0, 18.0),
    "dram_compact": DramPreset("dram_compact", 72.0, 72.0, 18.0, 18.0, 12.0),
    "dram_legacy": DramPreset("dram_legacy", 180.0, 140.0, 44.0, 36.0, 26.0),
}

FINFET_PRESETS = {
    "finfet_10nm": FinfetPreset("finfet_10nm", 48.0, 12.0, 120.0, 40.0, 12.0),
    "finfet_7nm": FinfetPreset("finfet_7nm", 36.0, 9.0, 100.0, 34.0, 10.0),
    "finfet_14nm": FinfetPreset("finfet_14nm", 64.0, 16.0, 140.0, 48.0, 14.0),
    "finfet_22nm": FinfetPreset("finfet_22nm", 90.0, 24.0, 180.0, 64.0, 18.0),
    "finfet_28nm": FinfetPreset("finfet_28nm", 112.0, 30.0, 220.0, 80.0, 22.0),
    "finfet_45nm": FinfetPreset("finfet_45nm", 160.0, 44.0, 300.0, 110.0, 30.0),
}

DRAM_PRESET_NAMES = list(DRAM_PRESETS)
FINFET_PRESET_NAMES = list(FINFET_PRESETS)
ALL_PRESET_NAMES = DRAM_PRESET_NAMES + FINFET_PRESET_NAMES


def get_preset(name: str):
    if name in DRAM_PRESETS:
        return DRAM_PRESETS[name]
    if name in FINFET_PRESETS:
        return FINFET_PRESETS[name]
    raise KeyError(f"unknown preset {name!r}; known: {ALL_PRESET_NAMES}")


# --------------------------------------------------------------------------- #
# Intensity levels (secondary-electron-like grey values, in [0, 1])
# --------------------------------------------------------------------------- #
BG_LEVEL = 0.28          # substrate / recessed dielectric
LINE_LEVEL = 0.62        # metal lines (word/bit) or fins
GATE_LEVEL = 0.72        # gate bars sit slightly brighter than fins
CONTACT_LEVEL = 0.92     # storage-node / source-drain contacts brightest


def _soft_bar(coord_mod: np.ndarray, width: float, edge: float) -> np.ndarray:
    """A periodic bar profile in [0, 1] centred in each period.

    ``coord_mod`` is the coordinate already reduced modulo the pitch and shifted
    so the bar is centred at 0. Returns a smooth (edge-softened) occupancy in
    [0, 1] using a linear ramp of width ``edge`` nm at each side, which gives the
    slight edge blur real SEM linescans show before the PSF is even applied.
    """
    half = width / 2.0
    dist = np.abs(coord_mod)
    if edge <= 0:
        return (dist <= half).astype(np.float32)
    # 1 inside [0, half-edge], ramp to 0 across [half-edge, half+edge]
    inner = half - edge / 2.0
    outer = half + edge / 2.0
    ramp = np.clip((outer - dist) / max(outer - inner, 1e-6), 0.0, 1.0)
    return ramp.astype(np.float32)


def _centered_mod(axis_nm: np.ndarray, pitch: float, phase: float) -> np.ndarray:
    """Reduce a coordinate axis modulo pitch, centred in [-pitch/2, pitch/2)."""
    m = np.mod(axis_nm - phase, pitch)
    m = np.where(m > pitch / 2.0, m - pitch, m)
    return m


def generate_dram_canvas(
    side_px: int,
    preset: DramPreset,
    pixel_size_nm: float,
    rng: np.random.Generator,
    *,
    linewidth_bias_nm: float = 0.0,
    corner_rounding_px: float = 1.5,
    phase_x_nm: float | None = None,
    phase_y_nm: float | None = None,
) -> np.ndarray:
    """Render a DRAM word/bit-line + contact array.

    ``linewidth_bias_nm`` widens (>0) or narrows (<0) every line, modelling the
    +/-20% polygon-scaling / CD (critical-dimension) variation the PS2 deck asks
    for. Contacts scale with the bias too. ``corner_rounding_px`` sets the edge
    softness of the contact dots (SEM corner rounding).
    """
    h = w = side_px
    ys = (np.arange(h, dtype=np.float32) + 0.5) * pixel_size_nm
    xs = (np.arange(w, dtype=np.float32) + 0.5) * pixel_size_nm
    if phase_x_nm is None:
        phase_x_nm = float(rng.uniform(0, preset.bit_pitch_nm))
    if phase_y_nm is None:
        phase_y_nm = float(rng.uniform(0, preset.word_pitch_nm))

    edge = max(pixel_size_nm * 1.0, 2.0)
    word_lw = max(preset.word_linewidth_nm + linewidth_bias_nm, 2.0)
    bit_lw = max(preset.bit_linewidth_nm + linewidth_bias_nm, 2.0)

    ym = _centered_mod(ys, preset.word_pitch_nm, phase_y_nm)          # (h,)
    xm = _centered_mod(xs, preset.bit_pitch_nm, phase_x_nm)           # (w,)
    word = _soft_bar(ym, word_lw, edge)[:, None]                       # (h,1)
    bit = _soft_bar(xm, bit_lw, edge)[None, :]                         # (1,w)

    canvas = np.full((h, w), BG_LEVEL, dtype=np.float32)
    line_occ = np.maximum(word, bit)                                  # broadcast (h,w)
    canvas = canvas + line_occ * (LINE_LEVEL - BG_LEVEL)

    # Contacts: bright dots at each word/bit intersection.
    contact_r = max(preset.contact_radius_nm + linewidth_bias_nm * 0.5, 2.0)
    rr = np.sqrt(ym[:, None] ** 2 + xm[None, :] ** 2)
    soft = max(corner_rounding_px * pixel_size_nm, edge)
    dot = np.clip((contact_r + soft - rr) / max(soft, 1e-6), 0.0, 1.0)
    canvas = np.maximum(canvas, BG_LEVEL + dot * (CONTACT_LEVEL - BG_LEVEL))
    return np.clip(canvas, 0.0, 1.0)


def generate_finfet_canvas(
    side_px: int,
    preset: FinfetPreset,
    pixel_size_nm: float,
    rng: np.random.Generator,
    *,
    linewidth_bias_nm: float = 0.0,
    corner_rounding_px: float = 1.5,
    phase_x_nm: float | None = None,
    phase_y_nm: float | None = None,
) -> np.ndarray:
    """Render a FinFET fin + gate array (vertical fins, horizontal gate bars)."""
    h = w = side_px
    ys = (np.arange(h, dtype=np.float32) + 0.5) * pixel_size_nm
    xs = (np.arange(w, dtype=np.float32) + 0.5) * pixel_size_nm
    if phase_x_nm is None:
        phase_x_nm = float(rng.uniform(0, preset.fin_pitch_nm))
    if phase_y_nm is None:
        phase_y_nm = float(rng.uniform(0, preset.gate_pitch_nm))

    edge = max(pixel_size_nm * 1.0, 2.0)
    fin_w = max(preset.fin_width_nm + linewidth_bias_nm, 2.0)
    gate_w = max(preset.gate_width_nm + linewidth_bias_nm, 3.0)

    xm = _centered_mod(xs, preset.fin_pitch_nm, phase_x_nm)
    ym = _centered_mod(ys, preset.gate_pitch_nm, phase_y_nm)
    fin = _soft_bar(xm, fin_w, edge)[None, :]                         # vertical fins
    gate = _soft_bar(ym, gate_w, edge)[:, None]                       # horizontal gates

    canvas = np.full((h, w), BG_LEVEL, dtype=np.float32)
    canvas = canvas + fin * (LINE_LEVEL - BG_LEVEL)
    canvas = np.maximum(canvas, BG_LEVEL + gate * (GATE_LEVEL - BG_LEVEL))

    # Source/drain contacts sit on the fins between gates.
    contact_r = max(preset.contact_radius_nm + linewidth_bias_nm * 0.5, 2.0)
    soft = max(corner_rounding_px * pixel_size_nm, edge)
    rr = np.sqrt(xm[None, :] ** 2 + ym[:, None] ** 2)
    dot = np.clip((contact_r + soft - rr) / max(soft, 1e-6), 0.0, 1.0)
    # Only where a fin is present (contacts land on fins, not bare substrate).
    dot = dot * (fin > 0.5)
    canvas = np.maximum(canvas, BG_LEVEL + dot * (CONTACT_LEVEL - BG_LEVEL))
    return np.clip(canvas, 0.0, 1.0)


def generate_canvas(
    side_px: int,
    preset,
    pixel_size_nm: float,
    rng: np.random.Generator,
    **kwargs,
) -> np.ndarray:
    """Dispatch to the DRAM or FinFET renderer based on preset kind."""
    if preset.kind == "dram":
        return generate_dram_canvas(side_px, preset, pixel_size_nm, rng, **kwargs)
    if preset.kind == "finfet":
        return generate_finfet_canvas(side_px, preset, pixel_size_nm, rng, **kwargs)
    raise ValueError(f"unknown preset kind {preset.kind!r}")
