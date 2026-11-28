"""Neural recoloring inference: load the checkpoint and recolor an image. Author: Anshika.

Keeps the CLAUDE.md Section 6 contract: neural_recolor() raises NeuralModelUnavailable
when models/neural_recolor.pt is missing or torch is not installed, so the server answers
503 and the frontend hides "neural".

The checkpoint is trained on Colab by scripts/train_neural.py and shared through the team
Drive (models/ is not in git). Set CHROMAFIX_NEURAL_MODEL to load it from another path.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from chromafix.profile import CVDProfile

# Repo root / models / neural_recolor.pt (the package is installed editable from the repo).
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "neural_recolor.pt"
# Rows processed per forward pass, to bound memory on 1024 px images.
_CHUNK_ROWS = 256


class NeuralModelUnavailable(RuntimeError):
    """Raised when models/neural_recolor.pt is missing or torch is not installed."""


def model_path() -> Path:
    """Checkpoint path: $CHROMAFIX_NEURAL_MODEL if set, else models/neural_recolor.pt."""
    return Path(os.environ.get("CHROMAFIX_NEURAL_MODEL", DEFAULT_MODEL_PATH))


@lru_cache(maxsize=2)
def _load(path: Path, mtime: float):
    import torch

    from chromafix.recolor.neural.model import ProfileColorNet

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = ProfileColorNet(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_model(path: Path | None = None):
    """Load (and cache) the trained network.

    Raises:
        NeuralModelUnavailable: torch missing, checkpoint missing, or unreadable.
    """
    path = Path(path or model_path())
    try:
        import torch  # noqa: F401
    except ImportError:
        raise NeuralModelUnavailable(
            'Neural recoloring needs PyTorch: pip install -e ".[neural]"'
        ) from None
    if not path.exists():
        raise NeuralModelUnavailable(
            f"Neural recoloring is not available: {path} is missing "
            "(train it with scripts/train_neural.py or copy it from the team Drive)."
        )
    try:
        return _load(path, path.stat().st_mtime)
    except Exception as exc:  # corrupt or incompatible checkpoint
        raise NeuralModelUnavailable(f"Could not load {path}: {exc}") from exc


def neural_recolor(img: np.ndarray, profile: CVDProfile) -> np.ndarray:
    """Recolor an image with the profile-conditioned network.

    Args:
        img: Linear RGB, shape (H, W, 3), values in [0, 1].
        profile: The viewer's CVD profile. "normal" or severity 0 returns the input.

    Returns:
        Linear RGB, float32, shape (H, W, 3), clipped to [0, 1].

    Raises:
        NeuralModelUnavailable: models/neural_recolor.pt is missing or torch is not
            installed.
    """
    model = load_model()
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"img must have shape (H, W, 3), got {img.shape}")
    if profile.type == "normal" or profile.severity <= 0.0:
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    import torch

    from chromafix.recolor.neural.torch_color import profile_features

    feats = profile_features([profile.type], [profile.severity])
    x = torch.from_numpy(np.clip(img, 0.0, 1.0).astype(np.float32)).permute(2, 0, 1)[None]
    out = torch.empty_like(x)
    with torch.no_grad():
        for r in range(0, x.shape[2], _CHUNK_ROWS):
            out[:, :, r : r + _CHUNK_ROWS] = model(x[:, :, r : r + _CHUNK_ROWS], feats)
    return out[0].permute(1, 2, 0).numpy().clip(0.0, 1.0).astype(np.float32)
