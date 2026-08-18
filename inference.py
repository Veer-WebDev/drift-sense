"""Drift-Sense localization inference (Applied Materials PS2 scoring script).

This is the file Applied Materials runs on their test pairs. It takes a reference
image path and a search image path, and prints a single center coordinate

    x,y

(in wide-search pixels, [0,0] top-left) to stdout. It runs with no manual edits
and depends only on numpy + scipy + Pillow.

Usage:
    python inference.py REFERENCE_PATH SEARCH_PATH
    python inference.py REFERENCE_PATH SEARCH_PATH --json
    python inference.py REFERENCE_PATH SEARCH_PATH --scale 10 --robust

Method: multi-scale / multi-angle FFT normalized cross-correlation with
sub-pixel peak refinement and a closest-to-center tie-break for periodic
layouts. See src/localize.py for the algorithm and README.md for details.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

# Make the algorithm importable whether this file is run from the repo root or
# from inside src/. The localizer has no other project dependencies.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "src")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from localize import localize, LocalizeConfig  # noqa: E402


def load_gray(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Locate a reference pattern inside a search image.")
    ap.add_argument("reference", help="path to the high-resolution reference image")
    ap.add_argument("search", help="path to the wide-search image")
    ap.add_argument("--scale", type=float, default=10.0,
                    help="reference:search resolution ratio (default 10)")
    ap.add_argument("--robust", action="store_true",
                    help="enable multi-scale + multi-angle search (absorbs "
                         "zoom-ratio and small rotation drift; a few x slower)")
    ap.add_argument("--torch", action="store_true", help="use the GPU FFT backend if available")
    ap.add_argument("--json", action="store_true", help="print a JSON object instead of 'x,y'")
    args = ap.parse_args(argv)

    ref = load_gray(args.reference)
    srch = load_gray(args.search)

    cfg = LocalizeConfig(scale_factor=args.scale, use_torch=args.torch)
    if args.robust:
        cfg.scales = (0.90, 0.95, 1.0, 1.05, 1.10)
        cfg.angles_deg = (-3.0, -1.5, 0.0, 1.5, 3.0)

    res = localize(ref, srch, cfg)

    if args.json:
        import json
        print(json.dumps({"x": round(res.x, 3), "y": round(res.y, 3),
                          "score": round(res.score, 4),
                          "n_candidates": res.n_candidates}))
    else:
        # The single required output: reference-pattern center in search pixels.
        print(f"{res.x:.3f},{res.y:.3f}")


if __name__ == "__main__":
    main()
