"""Tune personalized daltonization on the tune split. Author: Anshika.

For every CVD type and every severity 0.1-1.0, fits the error-shift strength and
redistribution weights that maximize distinguishability of annotated pairs (after
simulation) with a naturalness penalty; see chromafix.recolor.tuning. Writes
chromafix/recolor/params/personalized.json, which recolor_matrix(..., "personalized")
reads.

Only split == "tune" images are loaded. Severities are tuned from 1.0 down, each step
starting from the previous step's result.

Usage:
    python -m scripts.tune_personalized                 # full run, ~10-30 min on a laptop
    python -m scripts.tune_personalized --types deutan --severities 0.5 1.0   # quick check
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from chromafix.constants import CVD_TYPES, SEVERITY_GRID
from chromafix.eval.dataset import load_split, read_manifest, split_ids
from chromafix.recolor.personalized import (
    DEFAULT_PARAMS_PATH,
    FIXED_ALPHA,
    FIXED_WEIGHTS,
    ShiftParams,
    params_to_json,
)
from chromafix.recolor.tuning import (
    DEFAULT_MAX_SIDE,
    DEFAULT_NATURALNESS_WEIGHT,
    DEFAULT_PAIR_CAP,
    TuneImage,
    downscale,
    tune_step,
    tuning_score,
)


def load_tune_images(
    manifest: Path, pairs: Path, root: Path, max_side: int
) -> tuple[list[TuneImage], int]:
    """Load and downscale every tune-split image. Returns (images, pairs dropped)."""
    tune_ids = set(split_ids(read_manifest(manifest), "tune"))
    images, dropped = [], 0
    for item in load_split("tune", manifest, pairs, root):
        if item.image_id not in tune_ids:  # belt and braces: never touch test images
            raise RuntimeError(f"{item.image_id} is not in the tune split")
        im, d = downscale(item, max_side)
        images.append(im)
        dropped += d
    return images, dropped


def tune_type(
    images: list[TuneImage],
    cvd_type: str,
    severities: list[float],
    pair_cap: float,
    naturalness_weight: float,
    maxfev: int,
) -> list[dict]:
    """Tune one CVD type at every severity, strongest first, warm-starting each step."""
    steps = []
    prev: ShiftParams | None = None
    for severity in sorted(severities, reverse=True):
        t0 = time.time()
        starts = [prev] if prev else []
        best, score = tune_step(
            images, cvd_type, severity, starts, pair_cap, naturalness_weight, maxfev
        )
        kw = dict(pair_cap=pair_cap, naturalness_weight=naturalness_weight)
        score_none = tuning_score(images, cvd_type, severity, None, **kw)
        score_fixed_shift = tuning_score(
            images, cvd_type, severity, ShiftParams(FIXED_ALPHA, FIXED_WEIGHTS), **kw
        )
        steps.append(
            {
                "severity": severity,
                "alpha": round(best.alpha, 4),
                "w": [round(best.w[0], 4), round(best.w[1], 4)],
                "score": round(score, 4),
                "score_none": round(score_none, 4),
                "score_fixed_shift": round(score_fixed_shift, 4),
            }
        )
        print(
            f"{cvd_type} {severity:.1f}: alpha={best.alpha:.3f} w=({best.w[0]:.3f}, "
            f"{best.w[1]:.3f}) score={score:.3f} (none {score_none:.3f}, "
            f"fixed shift {score_fixed_shift:.3f}) [{time.time() - t0:.0f}s]",
            flush=True,
        )
        prev = best
    return sorted(steps, key=lambda s: s["severity"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--pairs", type=Path, default=Path("data/annotations/pairs.json"))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=DEFAULT_PARAMS_PATH)
    ap.add_argument("--types", nargs="+", default=list(CVD_TYPES), choices=CVD_TYPES)
    ap.add_argument(
        "--severities", nargs="+", type=float, default=[s for s in SEVERITY_GRID if s > 0]
    )
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE)
    ap.add_argument("--pair-cap", type=float, default=DEFAULT_PAIR_CAP)
    ap.add_argument("--naturalness-weight", type=float, default=DEFAULT_NATURALNESS_WEIGHT)
    ap.add_argument("--maxfev", type=int, default=80, help="objective evaluations per step")
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    args = ap.parse_args()
    if any(not 0.0 < s <= 1.0 for s in args.severities):
        ap.error("severities must be in (0, 1]")

    images, dropped = load_tune_images(args.manifest, args.pairs, args.root, args.max_side)
    n_pairs = sum(len(im.pairs) for im in images)
    print(f"Loaded {len(images)} tune images, {n_pairs} pairs ({dropped} dropped when shrunk)")

    job = (args.pair_cap, args.naturalness_weight, args.maxfev)
    if args.workers > 1 and len(args.types) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                t: pool.submit(tune_type, images, t, args.severities, *job) for t in args.types
            }
            table = {t: f.result() for t, f in futures.items()}
    else:
        table = {t: tune_type(images, t, args.severities, *job) for t in args.types}

    # Keep previously tuned types that were not re-run, so partial runs don't lose data.
    if args.out.exists() and set(args.types) != set(CVD_TYPES):
        old = json.loads(args.out.read_text(encoding="utf-8"))["params"]
        table = {t: table.get(t, old.get(t)) for t in CVD_TYPES if t in table or t in old}

    objective = {
        "pair_cap_de00": args.pair_cap,
        "naturalness_weight": args.naturalness_weight,
        "max_side": args.max_side,
        "maxfev": args.maxfev,
    }
    if set(table) != set(CVD_TYPES):
        missing = sorted(set(CVD_TYPES) - set(table))
        raise SystemExit(f"Tuned {sorted(table)} but {missing} have no parameters yet; rerun")
    out = params_to_json(table, [im.image_id for im in images], objective)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
