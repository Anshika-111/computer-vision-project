"""Differentiable color math in PyTorch for training the neural recolorer. Author: Anshika.

Training needs gradients to flow through CVD simulation and the color-difference loss,
so this module mirrors two chromafix functions in torch:

* ``simulate_t`` applies the same Machado matrices as ``chromafix.simulate`` (the matrices
  are taken from ``simulation_matrix``, not retyped).
* ``linear_to_lab_t`` matches ``chromafix.color.linear_to_lab`` (D65, 2° observer; the
  constants come from scikit-image, which ``linear_to_lab`` uses). Tests check both.

``delta_e_t`` is Euclidean distance in Lab (ΔE76), a smooth stand-in for CIEDE2000 that
CLAUDE.md Section 5 allows during training. Reported numbers always use ``delta_e00``.
"""

from __future__ import annotations

import numpy as np
import torch
from skimage.color.colorconv import _illuminants, xyz_from_rgb

from chromafix.constants import CVD_TYPES
from chromafix.simulate import simulation_matrix

_XYZ_FROM_RGB = torch.tensor(np.asarray(xyz_from_rgb), dtype=torch.float32)
_WHITE_D65 = torch.tensor(_illuminants["D65"]["2"], dtype=torch.float32)
_EPS = (6.0 / 29.0) ** 3
_KAPPA = (29.0 / 6.0) ** 2 / 3.0


def profile_matrices(cvd_types: list[str], severities: list[float]) -> torch.Tensor:
    """Simulation matrices for a batch of profiles.

    Args:
        cvd_types: One CVD type per sample ("normal" allowed).
        severities: One severity per sample.

    Returns:
        (B, 3, 3) float32 tensor, row-major, acting on linear RGB column vectors.
    """
    mats = [simulation_matrix(t, float(s)) for t, s in zip(cvd_types, severities, strict=True)]
    return torch.tensor(np.stack(mats), dtype=torch.float32)


def profile_features(cvd_types: list[str], severities: list[float]) -> torch.Tensor:
    """Conditioning vector per sample: one-hot CVD type (3) + severity (1).

    "normal" is all zeros with severity 0.

    Returns:
        (B, 4) float32 tensor.
    """
    feats = torch.zeros(len(cvd_types), len(CVD_TYPES) + 1)
    for i, (t, s) in enumerate(zip(cvd_types, severities, strict=True)):
        if t in CVD_TYPES:
            feats[i, CVD_TYPES.index(t)] = 1.0
            feats[i, -1] = float(s)
    return feats


def apply_matrices(img: torch.Tensor, mats: torch.Tensor) -> torch.Tensor:
    """Apply one 3x3 matrix per sample to a (B, 3, H, W) linear image (no clipping)."""
    return torch.einsum("bij,bjhw->bihw", mats.to(img), img)


def simulate_t(img: torch.Tensor, mats: torch.Tensor) -> torch.Tensor:
    """CVD simulation, clipped to [0, 1] like ``chromafix.simulate.simulate``.

    Args:
        img: Linear RGB, (B, 3, H, W).
        mats: (B, 3, 3) from ``profile_matrices``.

    Returns:
        Linear RGB, (B, 3, H, W).
    """
    return apply_matrices(img, mats).clamp(0.0, 1.0)


def _linear_to_srgb_t(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def _srgb_to_linear_t(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_lab_t(img: torch.Tensor) -> torch.Tensor:
    """Linear RGB (B, 3, H, W) to CIELAB (B, 3, H, W), matching ``linear_to_lab``.

    ``linear_to_lab`` encodes to 8-bit-style sRGB and lets scikit-image decode it again;
    the encode/decode pair is kept here so both functions agree to float precision.
    """
    rgb = _srgb_to_linear_t(_linear_to_srgb_t(img))
    xyz = torch.einsum("ij,bjhw->bihw", _XYZ_FROM_RGB.to(img), rgb)
    xyz = xyz / _WHITE_D65.to(img).view(1, 3, 1, 1)
    f = torch.where(xyz > _EPS, xyz.clamp_min(1e-12) ** (1 / 3), _KAPPA * xyz + 4.0 / 29.0)
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    return torch.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=1)


def delta_e_t(lab1: torch.Tensor, lab2: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Euclidean Lab distance (ΔE76), smoothed at 0 so its gradient is defined."""
    return torch.sqrt(((lab1 - lab2) ** 2).sum(dim=dim) + 1e-6)
