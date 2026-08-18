# Drift-Sense localization report

Backend: **numpy**, 36 randomized cases, seed 20260818.

## Confusion / success matrix (nominal search noise)

| tolerance | hits | total | success rate |
|-----------|------|-------|--------------|
| <= 1 px | 35 | 36 | 97.2% |
| <= 2 px | 35 | 36 | 97.2% |
| <= 3 px | 35 | 36 | 97.2% |
| <= 5 px | 35 | 36 | 97.2% |

Median center error **0.36 px**
(3.6 nm), mean 9.89 px,
p90 0.58 px.

## Compute time (1000x1000 localization)

mean **178 ms**, median 173 ms,
p90 198 ms.

## Precision vs search-image noise

| regime | <= 1px | <= 2px | <= 3px | <= 5px | median err (px) |
|---|---|---|---|---|---|
| clean | 100% | 100% | 100% | 100% | 0.21 |
| nominal | 100% | 100% | 100% | 100% | 0.20 |
| low_dose | 100% | 100% | 100% | 100% | 0.23 |
| drift | 25% | 75% | 100% | 100% | 1.39 |
| charging | 100% | 100% | 100% | 100% | 0.21 |
| barrel | 25% | 25% | 25% | 33% | 7.22 |
| worst | 0% | 25% | 33% | 42% | 7.15 |

![PR vs noise](pr_vs_noise.png)
![Error histogram](error_hist.png)

## Documented failure case (barrel-distortion regime)

Under strong barrel distortion the search image is *geometrically warped*, not
merely shifted, so rigid translation-only NCC cannot align the template. Worst
case here (dram_loose): error **602 px**,
GT=(875.7, 142.0), pred=(297.7, 311.9).
The fix is a distortion-corrected or affine/log-polar matching stage (future work).

![Failure case](failure_case.png)
