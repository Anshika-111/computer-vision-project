"""Objective and optimizer for tuning personalized daltonization. Author: Anshika.

Used by ``scripts/tune_personalized.py``. Only tune-split images may be passed in
(CLAUDE.md Section 7); every metric comes from ``chromafix.eval.metrics``.

Objective for one CVD type and severity, averaged over annotated tune images:

    score = mean_pairs(min(pair_de00, cap)) - naturalness_weight * naturalness

* ``pair_de00`` is ``pair_distinguishability`` of the recolored image, simulated at the
  same type and severity (higher is better).
* The cap stops pairs that are already easy to tell apart from dominating: once a pair is
  ``cap`` CIEDE2000 units apart, more separation earns nothing, so the optimizer spends
  its effort on the confusable pairs.
* ``naturalness`` is the mean per-pixel CIEDE2000 to the original (lower is better).

Images are downscaled before tuning (longest side ``max_side``) so one objective
evaluation over 30 images takes about a second; polygons are scaled to match. Region
means and per-pixel averages barely change with resolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from chromafix.eval.annotations import pair_masks
from chromafix.eval.dataset import DatasetImage
from chromafix.eval.metrics import naturalness, pair_distinguishability
from chromafix.recolor.daltonize import daltonization_matrix
from chromafix.recolor.personalized import (
    ALPHA_BOUNDS,
    FIXED_ALPHA,
    FIXED_WEIGHTS,
    WEIGHT_BOUNDS,
    ShiftParams,
    shift_matrix,
)

DEFAULT_PAIR_CAP = 20.0
# Chosen on the tune split: with 0.5 the penalty outweighs every pair gain and tuning
# returns the identity even at full severity; 0.1 still backs off at mild severities.
DEFAULT_NATURALNESS_WEIGHT = 0.1
DEFAULT_MAX_SIDE = 256


@dataclass(frozen=True)
class TuneImage:
    """A downscaled tune-split image with its pairs rescaled to match.

    Attributes:
        image_id: Dataset id.
        img: Linear RGB, float32, (h, w, 3).
        pairs: Pair dicts with polygons in this image's pixel coordinates.
    """

    image_id: str
    img: np.ndarray
    pairs: list[dict]


def downscale(item: DatasetImage, max_side: int = DEFAULT_MAX_SIDE) -> tuple[TuneImage, int]:
    """Shrink an image (area averaging in linear RGB) and rescale its pair polygons.

    Args:
        item: A tune-split image from ``load_split("tune")``.
        max_side: Longest side after resizing. Images already this small are kept.

    Returns:
        (TuneImage, number of pairs dropped because they vanished or overlapped).
    """
    h, w = item.img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    img = item.img
    if (nh, nw) != (h, w):
        img = cv2.resize(item.img, (nw, nh), interpolation=cv2.INTER_AREA)
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    sx, sy = nw / w, nh / h
    kept, dropped = [], 0
    for pair in item.pairs:
        new = dict(pair)
        for key in ("a", "b"):
            new[key] = [
                [min(max(x * sx, 0.0), nw - 1.0), min(max(y * sy, 0.0), nh - 1.0)]
                for x, y in pair[key]
            ]
        try:
            pair_masks(new, (nh, nw))
        except ValueError:
            dropped += 1
            continue
        kept.append(new)
    return TuneImage(item.image_id, img, kept), dropped


def recolor_with(img: np.ndarray, cvd_type: str, severity: float, params: ShiftParams):
    """Personalized daltonization of ``img`` with explicit parameters, clipped to [0, 1]."""
    m = daltonization_matrix(cvd_type, severity, shift_matrix(cvd_type, params))
    return np.clip(img.astype(np.float64) @ m.T, 0.0, 1.0).astype(np.float32)


def image_score(
    original: np.ndarray,
    recolored: np.ndarray,
    pairs: list[dict],
    cvd_type: str,
    severity: float,
    pair_cap: float = DEFAULT_PAIR_CAP,
    naturalness_weight: float = DEFAULT_NATURALNESS_WEIGHT,
) -> float:
    """Tuning score of one recolored image (higher is better). See the module docstring."""
    d = pair_distinguishability(recolored, pairs, cvd_type, severity)
    pair_term = float(np.mean(np.minimum(d, pair_cap)))
    return pair_term - naturalness_weight * naturalness(original, recolored)


def tuning_score(
    images: list[TuneImage],
    cvd_type: str,
    severity: float,
    params: ShiftParams | None,
    pair_cap: float = DEFAULT_PAIR_CAP,
    naturalness_weight: float = DEFAULT_NATURALNESS_WEIGHT,
) -> float:
    """Mean tuning score over annotated images.

    Args:
        images: Downscaled tune images; images without pairs are ignored.
        cvd_type: "protan", "deutan", or "tritan".
        severity: Severity for both recoloring and the simulated viewer.
        params: Error-shift parameters, or None to score the unmodified images.
        pair_cap: Cap on each pair's CIEDE2000 distance.
        naturalness_weight: Weight of the naturalness penalty.

    Returns:
        Mean score. Higher is better.
    """
    scores = []
    for im in images:
        if not im.pairs:
            continue
        out = im.img if params is None else recolor_with(im.img, cvd_type, severity, params)
        scores.append(
            image_score(im.img, out, im.pairs, cvd_type, severity, pair_cap, naturalness_weight)
        )
    if not scores:
        raise ValueError("No annotated tune images to score")
    return float(np.mean(scores))


def _to_params(x: np.ndarray) -> ShiftParams:
    return ShiftParams(float(x[0]), (float(x[1]), float(x[2])))


def tune_step(
    images: list[TuneImage],
    cvd_type: str,
    severity: float,
    starts: list[ShiftParams] | None = None,
    pair_cap: float = DEFAULT_PAIR_CAP,
    naturalness_weight: float = DEFAULT_NATURALNESS_WEIGHT,
    maxfev: int = 80,
) -> tuple[ShiftParams, float]:
    """Find (alpha, w1, w2) maximizing the tuning score at one type and severity.

    Every start point is scored and the best one seeds a bounded Powell search, so the
    result never scores below the fixed-method parameters (always among the starts).
    The objective is bumpy (clipping, capped pairs), so a few strengths are tried as starts.

    Args:
        images: Downscaled tune images.
        cvd_type: "protan", "deutan", or "tritan".
        severity: Severity to tune for.
        starts: Extra start points, e.g. the neighbouring severity's result.
        pair_cap: Cap on each pair's CIEDE2000 distance.
        naturalness_weight: Weight of the naturalness penalty.
        maxfev: Budget of objective evaluations for the search.

    Returns:
        (best parameters, their score).
    """
    candidates = [ShiftParams(a, FIXED_WEIGHTS) for a in (FIXED_ALPHA, 0.0, 0.5, 1.5)]
    candidates += list(starts or [])

    def score(p: ShiftParams) -> float:
        return tuning_score(images, cvd_type, severity, p, pair_cap, naturalness_weight)

    scored = [(score(p), p) for p in candidates]
    best_score, best = max(scored, key=lambda t: t[0])
    res = minimize(
        lambda x: -score(_to_params(x)),
        np.array([best.alpha, *best.w]),
        method="Powell",
        bounds=[ALPHA_BOUNDS, WEIGHT_BOUNDS, WEIGHT_BOUNDS],
        options={"maxfev": maxfev, "xtol": 1e-2, "ftol": 1e-3},
    )
    if -res.fun > best_score:
        best, best_score = _to_params(res.x), float(-res.fun)
    return best, best_score
