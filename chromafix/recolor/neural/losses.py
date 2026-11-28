"""Unlabeled training loss for neural recoloring. Author: Anshika.

No ground-truth recolorings exist, so the loss only asks for two things:

* **Contrast preservation.** For random pixel pairs (i, j), the color difference a CVD
  viewer sees between the recolored pixels should match the difference a normal viewer
  sees between the originals: |ΔE(S y_i, S y_j) - ΔE(x_i, x_j)|. Pairs the viewer would
  confuse get pushed apart; pairs that were already fine stay put.
* **Naturalness.** Mean ΔE between recolored and original pixels, so the image does not
  drift further than needed.

    loss = contrast + naturalness_weight * naturalness

ΔE here is the differentiable ΔE76 stand-in from ``torch_color``.
"""

from __future__ import annotations

import torch

from chromafix.recolor.neural.torch_color import delta_e_t, linear_to_lab_t, simulate_t


def sample_pairs(b: int, h: int, w: int, n: int, generator: torch.Generator | None = None):
    """Random flat pixel indices (i, j), shape (B, n) each."""
    i = torch.randint(0, h * w, (b, n), generator=generator)
    j = torch.randint(0, h * w, (b, n), generator=generator)
    return i, j


def recolor_loss(
    original: torch.Tensor,
    recolored: torch.Tensor,
    sim_mats: torch.Tensor,
    n_pairs: int = 4096,
    naturalness_weight: float = 0.25,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Training loss for one batch.

    Args:
        original: Linear RGB, (B, 3, H, W).
        recolored: Model output, same shape.
        sim_mats: (B, 3, 3) simulation matrices for each sample's profile.
        n_pairs: Pixel pairs sampled per image for the contrast term.
        naturalness_weight: Weight of the naturalness term.
        generator: Optional RNG for reproducible pair sampling.

    Returns:
        (scalar loss, {"contrast": ..., "naturalness": ...} as floats for logging).
    """
    b, _, h, w = original.shape
    lab_orig = linear_to_lab_t(original).flatten(2)  # (B, 3, HW)
    lab_rec = linear_to_lab_t(recolored).flatten(2)
    lab_seen = linear_to_lab_t(simulate_t(recolored, sim_mats)).flatten(2)

    i, j = sample_pairs(b, h, w, n_pairs, generator)
    i, j = i.to(original.device), j.to(original.device)

    def take(lab: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return torch.gather(lab, 2, idx.unsqueeze(1).expand(b, 3, idx.shape[1]))

    target = delta_e_t(take(lab_orig, i), take(lab_orig, j))
    seen = delta_e_t(take(lab_seen, i), take(lab_seen, j))
    contrast = torch.nn.functional.smooth_l1_loss(seen, target, beta=1.0)
    natural = delta_e_t(lab_rec, lab_orig).mean()
    loss = contrast + naturalness_weight * natural
    return loss, {"contrast": float(contrast.detach()), "naturalness": float(natural.detach())}
