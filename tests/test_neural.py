"""Tests for neural recoloring (torch color math, model, loss, training, infer). Author: Anshika.

Skipped when PyTorch is not installed (pip install -e ".[dev,neural]").
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chromafix.color import linear_to_lab, save_image  # noqa: E402
from chromafix.constants import CVD_TYPES  # noqa: E402
from chromafix.profile import CVDProfile  # noqa: E402
from chromafix.recolor import NeuralModelUnavailable, recolor  # noqa: E402
from chromafix.recolor.neural import infer  # noqa: E402
from chromafix.recolor.neural.losses import recolor_loss  # noqa: E402
from chromafix.recolor.neural.model import ProfileColorNet  # noqa: E402
from chromafix.recolor.neural.torch_color import (  # noqa: E402
    linear_to_lab_t,
    profile_features,
    profile_matrices,
    simulate_t,
)
from chromafix.recolor.neural.train import (  # noqa: E402
    random_crops,
    recolor_numpy,
    train_step,
    tune_split_score,
)
from chromafix.recolor.tuning import TuneImage  # noqa: E402
from chromafix.simulate import confusion_direction, simulate  # noqa: E402
from scripts.train_neural import save_checkpoint  # noqa: E402

RNG = np.random.default_rng(4391)
IMG = RNG.uniform(size=(12, 10, 3)).astype(np.float32)


def to_t(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img).permute(2, 0, 1)[None].float()


def from_t(x: torch.Tensor) -> np.ndarray:
    return x[0].permute(1, 2, 0).detach().numpy()


def confusable_images(n: int = 4, size: int = 48) -> list[np.ndarray]:
    """Patches of colors that differ along each CVD type's confusion line."""
    out = []
    for k in range(n):
        img = np.full((size, size, 3), 0.4, dtype=np.float32)
        d = 0.15 * confusion_direction(CVD_TYPES[k % 3])
        img[:, : size // 2] -= d
        img[:, size // 2 :] += d
        out.append(np.clip(img, 0, 1))
    return out


# --- torch color math matches the numpy reference ----------------------------------


def test_torch_lab_matches_linear_to_lab():
    assert np.allclose(from_t(linear_to_lab_t(to_t(IMG))), linear_to_lab(IMG), atol=2e-3)


@pytest.mark.parametrize("cvd_type", CVD_TYPES)
def test_torch_simulation_matches_simulate(cvd_type):
    mats = profile_matrices([cvd_type], [0.6])
    assert np.allclose(from_t(simulate_t(to_t(IMG), mats)), simulate(IMG, cvd_type, 0.6), atol=1e-5)


def test_profile_features():
    f = profile_features(["deutan", "normal"], [0.7, 0.0])
    assert f.tolist() == [[0, 1, 0, pytest.approx(0.7)], [0, 0, 0, 0]]


# --- model ------------------------------------------------------------------------


def test_untrained_model_is_identity_and_severity_zero_always_is():
    model = ProfileColorNet()
    x = to_t(IMG)
    assert torch.allclose(model(x, profile_features(["protan"], [0.8])), x)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    y = model(x, profile_features(["protan"], [0.0]))
    assert torch.allclose(y, x)
    y = model(x, profile_features(["protan"], [1.0]))
    assert y.min() >= 0 and y.max() <= 1 and not torch.allclose(y, x)


def test_gradients_flow_through_simulation():
    model = ProfileColorNet()
    x = to_t(confusable_images(1)[0])
    loss, _ = recolor_loss(x, model(x, profile_features(["deutan"], [1.0])),
                           profile_matrices(["deutan"], [1.0]), n_pairs=256)  # fmt: skip
    loss.backward()
    assert model.net[-1].weight.grad.abs().sum() > 0


def test_training_reduces_the_loss():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    images = confusable_images()
    model = ProfileColorNet(hidden=32, layers=2)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    # Score on a fixed batch: each training step draws new random profiles, so its own
    # loss is too noisy to compare.
    held = random_crops(images, 12, 32, np.random.default_rng(5))
    types, sev = ["protan", "deutan", "tritan"] * 4, [1.0] * 12

    def held_loss() -> float:
        with torch.no_grad():
            out = model(held, profile_features(types, sev))
            gen = torch.Generator().manual_seed(0)
            return float(
                recolor_loss(held, out, profile_matrices(types, sev), 2048, generator=gen)[0]
            )

    before = held_loss()
    for _ in range(200):
        train_step(model, opt, random_crops(images, 8, 32, rng), rng, 512)
    assert held_loss() < 0.97 * before


def test_random_crops_shape():
    batch = random_crops(confusable_images(2, 40), 5, 16, np.random.default_rng(1))
    assert batch.shape == (5, 3, 16, 16) and batch.dtype == torch.float32


def test_tune_split_score_runs_on_tune_images():
    img = confusable_images(1, 32)[0]
    pair = {"pair_id": "charts_0001_p0", "a": [[1, 1], [12, 1], [12, 30]],
            "b": [[19, 1], [30, 1], [30, 30]]}  # fmt: skip
    score = tune_split_score(ProfileColorNet(), [TuneImage("charts_0001", img, [pair])], [1.0])
    assert np.isfinite(score)


# --- inference --------------------------------------------------------------------


@pytest.fixture
def trained_model(tmp_path, monkeypatch):
    torch.manual_seed(1)
    model = ProfileColorNet(hidden=16, layers=2)
    with torch.no_grad():
        model.net[-1].weight.normal_(0, 0.5)
    path = tmp_path / "neural_recolor.pt"
    save_checkpoint(path, model, {"step": 0})
    monkeypatch.setenv("CHROMAFIX_NEURAL_MODEL", str(path))
    return model


def test_missing_model_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMAFIX_NEURAL_MODEL", str(tmp_path / "missing.pt"))
    with pytest.raises(NeuralModelUnavailable):
        recolor(IMG, CVDProfile("deutan", 0.5), "neural")


def test_corrupt_model_raises(tmp_path, monkeypatch):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    monkeypatch.setenv("CHROMAFIX_NEURAL_MODEL", str(bad))
    with pytest.raises(NeuralModelUnavailable):
        infer.neural_recolor(IMG, CVDProfile("deutan", 0.5))


def test_neural_recolor_contract(trained_model):
    p = CVDProfile("tritan", 0.9)
    out = recolor(IMG, p, "neural")
    assert out.shape == IMG.shape and out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 1
    assert np.allclose(out, recolor_numpy(trained_model, IMG, p), atol=1e-6)
    assert np.allclose(recolor(IMG, CVDProfile.normal(), "neural"), IMG)


def test_neural_recolor_chunks_large_images(trained_model, monkeypatch):
    monkeypatch.setattr(infer, "_CHUNK_ROWS", 5)
    p = CVDProfile("deutan", 0.5)
    img = RNG.uniform(size=(23, 7, 3)).astype(np.float32)
    assert np.allclose(
        infer.neural_recolor(img, p), recolor_numpy(trained_model, img, p), atol=1e-6
    )


def test_train_script_writes_a_loadable_checkpoint(tmp_path, monkeypatch):
    folder = tmp_path / "photos"
    folder.mkdir()
    for k, img in enumerate(confusable_images(3, 40)):
        save_image(folder / f"{k}.png", img)
    out = tmp_path / "model.pt"
    cmd = [sys.executable, "-m", "scripts.train_neural", "--images", str(folder), "--out", str(out),
           "--steps", "3", "--batch", "2", "--crop", "32", "--pairs", "64", "--no-tune-eval",
           "--device", "cpu"]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, cwd=Path(__file__).parents[1])
    monkeypatch.setenv("CHROMAFIX_NEURAL_MODEL", str(out))
    assert infer.neural_recolor(IMG, CVDProfile("protan", 0.5)).shape == IMG.shape
