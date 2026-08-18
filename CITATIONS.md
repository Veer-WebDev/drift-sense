# Citations & Justification of Design Choices

Every structural parameter, noise model, and augmentation in the Drift-Sense
synthetic dataset generator is grounded in the public literature on
semiconductor device structure and SEM (scanning-electron-microscope) imaging.
This document lists the choices and the references that justify them. It
corresponds to the References slide of the submission PPT/PDF.

The imaging pipeline is implemented in [`src/sem_imaging.py`](src/sem_imaging.py)
and the layout presets in [`src/patterns.py`](src/patterns.py); each stage below
maps to a function there.

---

## 1. Device structure (why DRAM word/bit-lines and FinFET fin/gate arrays)

**Choice.** Reference/search patterns are periodic DRAM arrays (orthogonal
word-lines and bit-lines with a contact/via dot at each crossing) and FinFET
arrays (dense parallel fins crossed by gate bars). Pitches are set in the
10-45 nm range at 1 nm/px.

**Justification.**
- J. A. Mandelman et al., "Challenges and future directions for the scaling of
  dynamic random-access memory (DRAM)," *IBM J. Res. Dev.* 46(2/3), 2002 —
  DRAM cell array = orthogonal word/bit lines with a capacitor contact per cell.
- C. Auth et al., "A 22 nm high performance and low-power CMOS technology
  featuring fully-depleted tri-gate transistors," *VLSI Symp.*, 2012 — FinFET
  fin + gate geometry and pitch scale.
- ITRS / IRDS roadmap, "More Moore" chapter (2013-2022) — canonical feature
  pitches used to set the preset ranges.

## 2. SEM edge brightening (secondary-electron edge effect)

**Choice.** A positive gradient-magnitude term brightens feature edges before
blur (`add_edge_brightening`). Required by the PS2 brief.

**Justification.**
- J. Goldstein et al., *Scanning Electron Microscopy and X-Ray Microanalysis*,
  4th ed., Springer, 2018 — secondary-electron yield rises at edges/sidewalls
  (the "edge effect"), producing bright feature outlines.
- L. Reimer, *Scanning Electron Microscopy: Physics of Image Formation and
  Microanalysis*, 2nd ed., Springer, 1998 — SE emission vs. surface tilt.

## 3. Beam-spot PSF blur (finite probe size + aberrations)

**Choice.** Gaussian point-spread-function blur with optional astigmatism
(anisotropic sigma_x != sigma_y) in `gaussian_psf_blur`. This is the "Gaussian
noise / soft, hazy edges" degradation.

**Justification.**
- Reimer, *Scanning Electron Microscopy* (1998) — probe size and lens
  aberrations set the resolution; the probe is well approximated by a Gaussian.
- Goldstein et al. (2018) — probe-diameter / resolution relationship and the
  effect of astigmatism on the beam profile.

## 4. Geometric (barrel / pincushion) scan distortion

**Choice.** Radial barrel distortion via `apply_barrel_distortion` models
scan-field non-linearity. Used as the documented failure mode.

**Justification.**
- M. T. Postek and A. E. Vladar (NIST), "Modeling for accurate dimensional
  scanning electron microscope metrology," *Scanning* / SPIE proceedings —
  scan-field distortion is a recognized SEM metrology error source.
- S. Babin et al., "Measurement of SEM distortion...," *Proc. SPIE* / *J. Vac.
  Sci. Technol. B* — characterization of spatial distortion in SEM scans.

## 5. Raster drift + per-line jitter (the navigation-error physics)

**Choice.** A slow shear plus per-line random jitter via `apply_raster_drift`,
directly modelling the thermal/vibration stage drift the PS2 is about.

**Justification.**
- Postek and Vladar (NIST) SEM metrology work — thermal drift and vibration
  during raster acquisition displace successive scan lines.
- Applied Materials PS2 "Drift-Sense" brief — motion-stage drift/vibration/
  mechanical slack accumulate between visits (the problem statement itself).

## 6. Charging streaks (insulator charging)

**Choice.** Bright horizontal streaks/banding on high-intensity regions via
`add_charging_streaks`.

**Justification.**
- J. Cazaux, "Charging in scanning electron microscopy from inside and outside,"
  *Scanning* 26(4), 2004; and Cazaux, *J. Appl. Phys.* on SE emission under
  charging — insulating regions accumulate charge and cause bright banding.
- Goldstein et al. (2018), charging-artifact chapter.

## 7. Vignette + gamma (detector collection efficiency & response)

**Choice.** Radial intensity falloff and a display/detector gamma
(`apply_vignette`, `apply_gamma`).

**Justification.**
- Reimer (1998) and Goldstein et al. (2018) — Everhart-Thornley detector
  collection efficiency varies across the field; detector/display response is
  non-linear (gamma).

## 8. Poisson shot noise + additive detector (Gaussian) noise

**Choice.** Pixel counts drawn Poisson from a dose scale, then additive Gaussian
readout noise (`add_shot_and_detector_noise`). This is the "speckle noise that
can push pixel values beyond the true range" degradation; independent draws are
used for the two captures.

**Justification.**
- Goldstein et al. (2018) — image noise is dominated by finite electron dose;
  counts are Poisson, so variance grows with signal ("shot noise").
- M. P. Seah and W. A. Dench, and the general SEM detection-statistics
  literature — dose/SNR relationship and amplifier/readout (Gaussian) noise.
- Speckle as a multiplicative/Poisson-like grain is standard in coherent and
  particle-count imaging (e.g., J. W. Goodman, *Speckle Phenomena in Optics*,
  2007), justifying values exceeding the clean signal range.

## 9. Independent noise on the two captures

**Choice.** Reference and search images use independent RNG streams and
different dose levels; the search is noisier. Required by the PS2 brief.

**Justification.** Two separate physical acquisitions have statistically
independent shot/readout noise (Goldstein et al., 2018). Modelling them with the
same noise field would leak an unrealistic correlation the matcher could exploit.

## 10. Rotation and scale augmentation

**Choice.** Reference-only in-plane rotation (+/-3 deg) and magnification jitter
(+/-5%) about the crop center, so ground-truth center is preserved
(`ref_rotation_deg_range`, `ref_scale_jitter`). Required by the PS2 brief
("blur, rotation, and scaling variations").

**Justification.**
- Postek and Vladar (NIST) — raster rotation and magnification calibration error
  are documented SEM tool-to-tool and visit-to-visit variations.
- Standard image-registration practice (e.g., B. Zitova and J. Flusser, "Image
  registration methods: a survey," *Image Vis. Comput.* 21(11), 2003) treats
  small rotation and scale as the core nuisance transforms a matcher must absorb.

## 11. Localization algorithm (FFT normalized cross-correlation)

**Choice.** Multi-scale/multi-angle FFT NCC with sub-pixel quadratic peak
refinement and a closest-to-center tie-break for periodic arrays.

**Justification.**
- J. P. Lewis, "Fast Normalized Cross-Correlation," *Vision Interface*, 1995 —
  FFT-based NCC with running sums; illumination-invariant template matching in
  O(N^2 log N).
- Zitova and Flusser (2003) — cross-correlation / area-based registration and
  sub-pixel peak localization.
- The closest-to-center tie-break is mandated by the PS2 brief for ambiguous
  periodic matches.
