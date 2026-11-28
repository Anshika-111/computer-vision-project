"""Training loop pieces for neural recoloring (no file I/O). Author: Anshika.

``scripts/train_neural.py`` loads images and saves checkpoints; this module holds the
parts that tests can run quickly on synthetic data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from chromafix.constants import CVD_TYPES, EVAL_SEVERITIES
from chromafix.profile import CVDProfile
from chromafix.recolor.neural.losses import recolor_loss
from chromafix.recolor.neural.model import ProfileColorNet
from chromafix.recolor.neural.torch_color import profile_features, profile_matrices
from chromafix.recolor.tuning import TuneImage, image_score

MIN_TRAIN_SEVERITY = 0.1


def random_profiles(n: int, rng: np.random.Generator) -> tuple[list[str], list[float]]:
    """Random CVD types (uniform) and severities (uniform in [0.1, 1.0])."""
    types = [CVD_TYPES[k] for k in rng.integers(0, len(CVD_TYPES), n)]
    sev = rng.uniform(MIN_TRAIN_SEVERITY, 1.0, n).round(3).tolist()
    return types, sev


def random_crops(
    images: Sequence[np.ndarray], batch: int, crop: int, rng: np.random.Generator
) -> torch.Tensor:
    """A batch of random crops (with random flips) as a (B, 3, crop, crop) tensor.

    Args:
        images: Linear RGB arrays (H, W, 3), each at least ``crop`` on both sides.
        batch: Number of crops.
        crop: Crop side in pixels.
        rng: Random generator.
    """
    out = np.empty((batch, crop, crop, 3), dtype=np.float32)
    for k in range(batch):
        img = images[rng.integers(0, len(images))]
        h, w = img.shape[:2]
        y, x = rng.integers(0, h - crop + 1), rng.integers(0, w - crop + 1)
        patch = img[y : y + crop, x : x + crop]
        if rng.random() < 0.5:
            patch = patch[:, ::-1]
        out[k] = patch
    return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()


def train_step(
    model: ProfileColorNet,
    opt: torch.optim.Optimizer,
    batch: torch.Tensor,
    rng: np.random.Generator,
    n_pairs: int = 4096,
    naturalness_weight: float = 0.25,
) -> dict[str, float]:
    """One optimizer step on a batch with random profiles. Returns logged loss terms."""
    types, sev = random_profiles(batch.shape[0], rng)
    feats = profile_features(types, sev).to(batch.device)
    mats = profile_matrices(types, sev).to(batch.device)
    model.train()
    out = model(batch, feats)
    loss, logs = recolor_loss(batch, out, mats, n_pairs, naturalness_weight)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return {"loss": float(loss.detach()), **logs}


def recolor_numpy(model: ProfileColorNet, img: np.ndarray, profile: CVDProfile) -> np.ndarray:
    """Run the model on one (H, W, 3) linear image (used for tune-split selection)."""
    model.eval()
    dev = next(model.parameters()).device
    feats = profile_features([profile.type], [profile.severity]).to(dev)
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).permute(2, 0, 1)[None]
    with torch.no_grad():
        y = model(x.to(dev), feats)
    return y[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)


def tune_split_score(
    model: ProfileColorNet,
    images: Sequence[TuneImage],
    severities: Sequence[float] = EVAL_SEVERITIES,
) -> float:
    """Model-selection score on downscaled tune-split images (higher is better).

    Same objective as personalized tuning (chromafix.recolor.tuning.image_score),
    averaged over CVD types and the evaluation severities.
    """
    scores = []
    for im in images:
        if not im.pairs:
            continue
        for t in CVD_TYPES:
            for s in severities:
                out = recolor_numpy(model, im.img, CVDProfile(t, float(s)))
                scores.append(image_score(im.img, out, im.pairs, t, float(s)))
    if not scores:
        raise ValueError("No annotated tune images to score")
    return float(np.mean(scores))
