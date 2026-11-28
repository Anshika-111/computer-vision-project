"""Tests for personalized daltonization: parameters, matrices, tuning. Author: Anshika."""

import csv
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from chromafix.color import save_image
from chromafix.constants import CVD_TYPES
from chromafix.eval.dataset import DatasetImage, read_manifest, split_ids
from chromafix.eval.metrics import pair_distinguishability
from chromafix.profile import CVDProfile
from chromafix.recolor import daltonize, recolor_matrix
from chromafix.recolor.personalized import (
    DEFAULT_PARAMS_PATH,
    FIXED_ALPHA,
    FIXED_WEIGHTS,
    ShiftParams,
    load_params,
    params_to_json,
    parse_params,
    shift_matrix,
)
from chromafix.recolor.tuning import downscale, tune_step, tuning_score
from chromafix.simulate import confusion_direction, simulation_matrix

# chromafix.recolor re-exports the daltonize() function, which shadows the module name.
dz = importlib.import_module("chromafix.recolor.daltonize")

RNG = np.random.default_rng(4391)
IMG = RNG.uniform(size=(16, 20, 3)).astype(np.float32)
FIXED = ShiftParams(FIXED_ALPHA, FIXED_WEIGHTS)


def table_json(steps: dict[str, list[tuple[float, float, float, float]]] | None = None) -> dict:
    """personalized.json content; default = fixed parameters at 0.5 and 1.0 for every type."""
    steps = steps or {t: [(0.5, 1.0, 0.7, 0.7), (1.0, 1.0, 0.7, 0.7)] for t in CVD_TYPES}
    table = {
        t: [{"severity": s, "alpha": a, "w": [w1, w2]} for s, a, w1, w2 in v]
        for t, v in steps.items()
    }
    return params_to_json(table, ["charts_0001"], {"pair_cap_de00": 20.0})


@pytest.fixture
def params_file(tmp_path, monkeypatch):
    """Point recolor_matrix at a temporary personalized.json and return a writer for it."""
    path = tmp_path / "personalized.json"
    monkeypatch.setattr(dz, "PERSONALIZED_PARAMS_PATH", path)

    def write(content: dict) -> Path:
        path.write_text(json.dumps(content))
        dz._cached_params.cache_clear()
        return path

    return write


def per_pixel_personalized(img, cvd_type, severity, params):
    """Reference implementation, one pixel at a time."""
    s = simulation_matrix(cvd_type, severity)
    e = shift_matrix(cvd_type, params)
    out = np.empty(img.shape, dtype=np.float64)
    for idx in np.ndindex(img.shape[:-1]):
        px = img[idx].astype(np.float64)
        out[idx] = px + e @ (px - s @ px)
    return np.clip(out, 0.0, 1.0)


# --- Parameters ---------------------------------------------------------------------


@pytest.mark.parametrize("cvd_type", CVD_TYPES)
def test_fixed_params_reproduce_fidaner_shift(cvd_type):
    assert np.array_equal(shift_matrix(cvd_type, FIXED), dz.error_shift_matrix(cvd_type))


def test_alpha_zero_is_identity():
    for t in CVD_TYPES:
        e = shift_matrix(t, ShiftParams(0.0, (0.3, 0.9)))
        assert np.array_equal(dz.daltonization_matrix(t, 0.7, e), np.eye(3))


def test_interpolation_between_and_below_steps():
    table = parse_params(
        table_json({t: [(0.2, 1.0, 0.0, 1.0), (0.6, 2.0, 1.0, 0.0)] for t in CVD_TYPES})
    )
    assert table.at("deutan", 0.2) == ShiftParams(1.0, (0.0, 1.0))
    mid = table.at("deutan", 0.4)
    assert mid.alpha == pytest.approx(1.5) and mid.w == pytest.approx((0.5, 0.5))
    assert table.at("deutan", 1.0) == ShiftParams(2.0, (1.0, 0.0))  # held past the last step
    low = table.at("deutan", 0.1)
    assert low.alpha == pytest.approx(0.5) and low.w == (0.0, 1.0)  # fades toward identity
    assert table.at("deutan", 0.0).alpha == 0.0


def test_parse_rejects_bad_files():
    good = table_json()
    for bad in (
        {**good, "split": "test"},
        {**good, "version": 99},
        {**good, "params": {"protan": good["params"]["protan"]}},
    ):
        with pytest.raises(ValueError):
            parse_params(bad)
    broken = json.loads(json.dumps(good))
    broken["params"]["deutan"][0]["alpha"] = -1.0
    with pytest.raises(ValueError):
        parse_params(broken)


# --- recolor_matrix(..., "personalized") ----------------------------------------------


def test_missing_params_file_means_not_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(dz, "PERSONALIZED_PARAMS_PATH", tmp_path / "nope.json")
    with pytest.raises(NotImplementedError, match="tune_personalized"):
        recolor_matrix(CVDProfile("protan", 0.5), "personalized")


@pytest.mark.parametrize("cvd_type", CVD_TYPES)
def test_personalized_with_fixed_params_at_full_severity_equals_fixed(params_file, cvd_type):
    params_file(table_json())
    p = CVDProfile(cvd_type, 1.0)
    assert np.allclose(recolor_matrix(p, "personalized"), recolor_matrix(p, "fixed"))


@pytest.mark.parametrize("cvd_type", CVD_TYPES)
@pytest.mark.parametrize("severity", [0.3, 0.75])
def test_personalized_contract(params_file, cvd_type, severity):
    params_file(table_json({t: [(0.5, 1.4, 0.2, 0.9), (1.0, 0.8, 0.6, 0.4)] for t in CVD_TYPES}))
    profile = CVDProfile(cvd_type, severity)
    m = recolor_matrix(profile, "personalized")
    assert m.shape == (3, 3) and m.dtype == np.float64
    corners = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T.astype(np.float32)
    for img in (IMG, corners):
        out = daltonize(img, profile, "personalized")
        assert out.dtype == np.float32 and out.min() >= 0.0 and out.max() <= 1.0
    params = dz.personalized_table().at(cvd_type, severity)
    ref = per_pixel_personalized(IMG, cvd_type, severity, params)
    assert np.max(np.abs(daltonize(IMG, profile, "personalized") - ref)) < 1e-5


def test_personalized_depends_on_severity(params_file):
    params_file(table_json())
    a = recolor_matrix(CVDProfile("deutan", 0.3), "personalized")
    b = recolor_matrix(CVDProfile("deutan", 0.9), "personalized")
    assert not np.allclose(a, b)
    assert np.array_equal(recolor_matrix(CVDProfile("deutan", 0.0), "personalized"), np.eye(3))
    assert np.array_equal(recolor_matrix(CVDProfile.normal(), "personalized"), np.eye(3))


def test_params_file_is_reloaded_when_it_changes(params_file):
    path = params_file(table_json())
    before = recolor_matrix(CVDProfile("protan", 1.0), "personalized")
    params_file(table_json({t: [(1.0, 2.0, 0.7, 0.7)] for t in CVD_TYPES}))
    import os

    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
    assert not np.allclose(before, recolor_matrix(CVDProfile("protan", 1.0), "personalized"))


# --- Tuning -------------------------------------------------------------------------


def confusable_image(cvd_type: str, size: int = 64) -> DatasetImage:
    """Left and right halves differ only along the type's confusion line."""
    base = np.array([0.35, 0.35, 0.35])
    step = 0.12 * confusion_direction(cvd_type)
    img = np.empty((size, size, 3), dtype=np.float32)
    img[:, : size // 2] = np.clip(base - step, 0, 1)
    img[:, size // 2 :] = np.clip(base + step, 0, 1)
    h = size - 1
    pair = {
        "pair_id": "charts_0001_p0",
        "a": [[2, 2], [size // 2 - 3, 2], [size // 2 - 3, h - 2], [2, h - 2]],
        "b": [[size // 2 + 2, 2], [h - 2, 2], [h - 2, h - 2], [size // 2 + 2, h - 2]],
    }
    return DatasetImage("charts_0001", "charts", img, [pair])


def test_downscale_rescales_polygons_and_drops_vanishing_pairs():
    item = confusable_image("deutan", size=128)
    tiny = {
        "pair_id": "charts_0001_p1",
        "a": [[0, 0], [1, 0], [0, 1]],
        "b": [[1, 1], [1, 0], [0, 1]],
    }
    item = DatasetImage(item.image_id, item.category, item.img, item.pairs + [tiny])
    small, dropped = downscale(item, max_side=32)
    assert small.img.shape == (32, 32, 3) and small.img.dtype == np.float32
    assert len(small.pairs) == 1 and dropped == 1
    xs = [x for x, _ in small.pairs[0]["b"]]
    assert max(xs) <= 31 and min(xs) >= 16


# Machado tritan barely shifts colors at mild severity, so test it at full strength.
@pytest.mark.parametrize(("cvd_type", "severity"), [("deutan", 0.6), ("tritan", 1.0)])
def test_tuning_improves_on_none_and_never_loses_to_fixed_shift(cvd_type, severity):
    images = [downscale(confusable_image(cvd_type), 64)[0]]
    best, score = tune_step(images, cvd_type, severity, maxfev=40)
    assert score >= tuning_score(images, cvd_type, severity, FIXED) - 1e-9
    assert score > tuning_score(images, cvd_type, severity, None)
    im = images[0]
    out = daltonize(im.img, CVDProfile(cvd_type, severity), "none")
    before = pair_distinguishability(out, im.pairs, cvd_type, severity)[0]
    m = dz.daltonization_matrix(cvd_type, severity, shift_matrix(cvd_type, best))
    after_img = np.clip(im.img @ m.T, 0, 1)
    assert pair_distinguishability(after_img, im.pairs, cvd_type, severity)[0] > before


def write_dataset(root: Path) -> tuple[Path, Path]:
    """Tiny dataset: two tune images on disk, one test image whose file is missing."""
    rows, entries = [], []
    for i, (cvd_type, split) in enumerate(
        [("deutan", "tune"), ("protan", "tune"), ("tritan", "test")]
    ):
        item = confusable_image(cvd_type, 48)
        image_id = f"charts_{i + 1:04d}"
        f = f"data/images/charts/{image_id}.png"
        if split == "tune":
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            save_image(root / f, item.img)
        pair = dict(item.pairs[0], pair_id=f"{image_id}_p0")
        entries.append({"image_id": image_id, "pairs": [pair]})
        rows.append([image_id, "charts", f, "team", "", "own", "A", "indoor", split, "1"])
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "category", "file", "source", "source_url", "license",
                    "photographer", "lighting", "split", "has_pairs"])  # fmt: skip
        w.writerows(rows)
    pairs = root / "pairs.json"
    pairs.write_text(json.dumps(entries))
    return manifest, pairs


def test_tune_script_end_to_end_uses_only_tune_images(tmp_path):
    # The test image's file does not exist: touching it would raise FileNotFoundError.
    manifest, pairs = write_dataset(tmp_path)
    out = tmp_path / "personalized.json"
    cmd = [
        sys.executable, "-m", "scripts.tune_personalized", "--manifest", str(manifest),
        "--pairs", str(pairs), "--root", str(tmp_path), "--out", str(out),
        "--severities", "0.5", "1.0", "--maxfev", "10", "--workers", "1",
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, cwd=Path(__file__).parents[1])
    table = load_params(out)
    assert set(table.params) == set(CVD_TYPES)
    assert table.image_ids == ("charts_0001", "charts_0002")
    assert list(table.severities["deutan"]) == [0.5, 1.0]


def test_committed_params_were_tuned_on_tune_split_only():
    if not DEFAULT_PARAMS_PATH.exists():
        pytest.skip("personalized.json not tuned yet")
    tune = set(split_ids(read_manifest("data/manifest.csv"), "tune"))
    ids = load_params(DEFAULT_PARAMS_PATH).image_ids
    assert ids and set(ids) <= tune
