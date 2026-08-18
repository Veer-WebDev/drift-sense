# Drift-Sense localization report

Backend: **numpy**, 36 randomized cases, seed 20260818.
Reference augmentation (rotation +/-3 deg, scale +/-5%): **ON** (robust multi-scale+multi-angle localizer).

## Confusion / success matrix (nominal search noise)

| tolerance | hits | total | success rate |
|-----------|------|-------|--------------|
| <= 1 px | 36 | 36 | 100.0% |
| <= 2 px | 36 | 36 | 100.0% |
| <= 3 px | 36 | 36 | 100.0% |
| <= 5 px | 36 | 36 | 100.0% |

Median center error **0.44 px**
(4.4 nm), mean 0.43 px,
p90 0.60 px.

## Compute time (1000x1000 localization)

mean **4402 ms**, median 4199 ms,
p90 5156 ms.

## Precision vs search-image noise

| regime | <= 1px | <= 2px | <= 3px | <= 5px | median err (px) |
|---|---|---|---|---|---|
| clean | 100% | 100% | 100% | 100% | 0.41 |
| nominal | 100% | 100% | 100% | 100% | 0.40 |
| low_dose | 100% | 100% | 100% | 100% | 0.40 |
| drift | 42% | 83% | 100% | 100% | 1.35 |
| charging | 100% | 100% | 100% | 100% | 0.41 |
| barrel | 0% | 0% | 0% | 0% | 135.07 |
| worst | 0% | 0% | 0% | 0% | 16.59 |

![PR vs noise](pr_vs_noise.png)
![Error histogram](error_hist.png)

## Documented failure case (barrel-distortion regime)

Under strong barrel distortion the search image is *geometrically warped*, not
merely shifted, so rigid translation-only NCC cannot align the template. Worst
case here (dram_1x): error **604 px**,
GT=(566.2, 937.3), pred=(400.8, 356.1).
The fix is a distortion-corrected or affine/log-polar matching stage (future work).

![Failure case](failure_case.png)
