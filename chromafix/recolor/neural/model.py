"""Profile-conditioned per-pixel color network for neural recoloring. Author: Anshika.

A small MLP applied to every pixel independently (1x1 convolutions), conditioned on the
viewer's profile (one-hot CVD type + severity). It predicts a correction that is scaled
by severity and added to the input:

    out = clip(x + severity * tanh(f(x, profile)) * max_shift)

so severity 0 (and the "normal" profile) is exactly the identity, and the correction grows
smoothly with severity. Being per-pixel, it is a learned nonlinear color mapping (like a
nonlinear daltonization), runs on a laptop CPU, and works on any image size.
"""

from __future__ import annotations

import torch
from torch import nn

from chromafix.constants import CVD_TYPES

N_PROFILE = len(CVD_TYPES) + 1  # one-hot type + severity


class ProfileColorNet(nn.Module):
    """Per-pixel recoloring MLP.

    Args:
        hidden: Width of the hidden layers.
        layers: Number of hidden layers.
        max_shift: Largest change per channel, in linear RGB.
    """

    def __init__(self, hidden: int = 64, layers: int = 3, max_shift: float = 0.5):
        super().__init__()
        self.config = {"hidden": hidden, "layers": layers, "max_shift": max_shift}
        blocks: list[nn.Module] = []
        width = 3 + N_PROFILE
        for _ in range(layers):
            blocks += [nn.Conv2d(width, hidden, 1), nn.SiLU()]
            width = hidden
        blocks.append(nn.Conv2d(width, 3, 1))
        self.net = nn.Sequential(*blocks)
        nn.init.zeros_(self.net[-1].weight)  # start as the identity
        nn.init.zeros_(self.net[-1].bias)
        self.max_shift = max_shift

    def forward(self, img: torch.Tensor, profile: torch.Tensor) -> torch.Tensor:
        """Recolor a batch.

        Args:
            img: Linear RGB, (B, 3, H, W), values in [0, 1].
            profile: (B, 4) from ``torch_color.profile_features``.

        Returns:
            Linear RGB, (B, 3, H, W), clipped to [0, 1].
        """
        b, _, h, w = img.shape
        cond = profile.to(img).view(b, N_PROFILE, 1, 1).expand(b, N_PROFILE, h, w)
        delta = torch.tanh(self.net(torch.cat([img, cond], dim=1))) * self.max_shift
        severity = profile[:, -1].to(img).view(b, 1, 1, 1)
        return (img + severity * delta).clamp(0.0, 1.0)
