"""Tune personalized daltonization on the tune split. Author: Anshika.

For every CVD type and every severity 0.1-1.0, fits the error-shift strength and
redistribution weights that maximize distinguishability of annotated pairs (after
simulation) with a naturalness penalty; see chromafix.recolor.tuning. Writes
chromafix/recolor/params/personalized.json, which recolor_matrix(..., "personalized")
reads.

Only split == "tune" images are loaded. Severities are tuned from 1.0 down, each step
starting from the previous step's result; a second
pass from 0.1 up lets each step try its lower neighbour's solution too.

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
    load_params,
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


def _step_record(images, cvd_type, severity, best, score, kw) -> dict:
    return {
        "severity": severity,
        "alpha": round(best.alpha, 4),
        "w": [round(best.w[0], 4), round(best.w[1], 4)],
        "score": round(score, 4),
        "score_none": round(tuning_score(images, cvd_type, severity, None, **kw), 4),
        "score_fixed_shift": round(
            tuning_score(images, cvd_type, severity, ShiftParams(FIXED_ALPHA, FIXED_WEIGHTS), **kw),
            4,
        ),
    }


def tune_type(
    images: list[TuneImage],
    cvd_type: str,
    severities: list[float],
    pair_cap: float,
    naturalness_weight: float,
    maxfev: int,
    passes: tuple[str, ...] = ("down", "up"),
    init: dict[float, ShiftParams] | None = None,
) -> list[dict]:
    """Tune one CVD type at every severity.

    Each pass walks the severities in one direction ("down" from 1.0, then "up" from 0.1)
    and seeds every step with the neighbouring step's result and the step's current best,
    so a step stuck in a local optimum can pick up a better neighbour's solution. A step's
    score never goes down between passes.
    """
    kw = dict(pair_cap=pair_cap, naturalness_weight=naturalness_weight)
    best: dict[float, tuple[ShiftParams, float]] = {}
    for s, p in (init or {}).items():
        if s in severities:
            best[s] = (p, tuning_score(images, cvd_type, s, p, **kw))
    for direction in passes:
        prev: ShiftParams | None = None
        for severity in sorted(severities, reverse=direction == "down"):
            t0 = time.time()
            starts = [p for p in (prev, best.get(severity, (None,))[0]) if p is not None]
            params, score = tune_step(
                images, cvd_type, severity, starts, pair_cap, naturalness_weight, maxfev
            )
            if severity in best and best[severity][1] >= score:
                params, score = best[severity]
            best[severity] = (params, score)
            print(
                f"[{direction}] {cvd_type} {severity:.1f}: alpha={params.alpha:.3f} "
                f"w=({params.w[0]:.3f}, {params.w[1]:.3f}) score={score:.3f} "
                f"[{time.time() - t0:.0f}s]",
                flush=True,
            )
            prev = params
    return [_step_record(images, cvd_type, s, *best[s], kw) for s in sorted(severities)]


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
    ap.add_argument(
        "--passes", nargs="+", default=["down", "up"], choices=["down", "up"],
        help="sweep directions over the severities, in order",
    )  # fmt: skip
    ap.add_argument(
        "--init-from", type=Path, help="existing personalized.json to use as start points"
    )
    args = ap.parse_args()
    if any(not 0.0 < s <= 1.0 for s in args.severities):
        ap.error("severities must be in (0, 1]")

    images, dropped = load_tune_images(args.manifest, args.pairs, args.root, args.max_side)
    n_pairs = sum(len(im.pairs) for im in images)
    print(f"Loaded {len(images)} tune images, {n_pairs} pairs ({dropped} dropped when shrunk)")

    init: dict[str, dict[float, ShiftParams]] = {t: {} for t in args.types}
    if args.init_from:
        old = load_params(args.init_from)
        for t in args.types:
            init[t] = dict(zip(old.severities[t].tolist(), old.params[t], strict=True))
    job = (args.pair_cap, args.naturalness_weight, args.maxfev, tuple(args.passes))
    if args.workers > 1 and len(args.types) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                t: pool.submit(tune_type, images, t, args.severities, *job, init[t])
                for t in args.types
            }
            table = {t: f.result() for t, f in futures.items()}
    else:
        table = {t: tune_type(images, t, args.severities, *job, init[t]) for t in args.types}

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
