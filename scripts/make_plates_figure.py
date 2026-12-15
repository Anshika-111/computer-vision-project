"""Render the report's screening-plate figure (normal view vs. CVD view). Author: Anshika.

Picks the highest-contrast difficulty-1 plate for each CVD type plus one control plate,
renders each as normal vision sees it, then simulates the target type at severity 1.0.
Needs no dataset images; plates are regenerated from the fixed seed.

Usage:
    python -m scripts.make_plates_figure --out results/report/figures/screening_plates.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from chromafix.color import delta_e00, linear_to_lab, linear_to_srgb  # noqa: E402
from chromafix.constants import SEED  # noqa: E402
from chromafix.screening import generate_plates, render_plate, validate_plates  # noqa: E402
from chromafix.simulate import simulate  # noqa: E402

TITLES = {"normal": "Control", "protan": "Protan", "deutan": "Deutan", "tritan": "Tritan"}
# The control plate is shown to a deutan viewer: it stays readable because it differs in lightness.
SIM_TYPE = {"normal": "deutan", "protan": "protan", "deutan": "deutan", "tritan": "tritan"}


def contrast(plate) -> float:
    """Figure-vs-background CIEDE2000 for normal vision."""
    a = linear_to_lab(np.array(plate.figure_rgb, dtype=np.float32)[None, None])
    b = linear_to_lab(np.array(plate.background_rgb, dtype=np.float32)[None, None])
    return float(np.ravel(delta_e00(a, b))[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/report/figures/screening_plates.pdf"))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    plates = validate_plates(generate_plates(10, seed=args.seed, n_controls=6))
    pick = {}
    for p in plates:
        if p.is_control:
            pick.setdefault("normal", p)
        elif p.difficulty == 1 and (
            p.target_type not in pick or contrast(p) > contrast(pick[p.target_type])
        ):
            pick[p.target_type] = p

    fig, ax = plt.subplots(2, 4, figsize=(3.35, 1.95), dpi=300)
    for j, key in enumerate(TITLES):
        img = render_plate(pick[key], size=300).astype(np.float32)
        views = [img, simulate(img, SIM_TYPE[key], 1.0)]
        for i, view in enumerate(views):
            a = ax[i, j]
            a.imshow(np.clip(linear_to_srgb(np.clip(view, 0, 1)), 0, 1))
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
        ax[0, j].set_title(TITLES[key], fontsize=5.5, pad=2)
    ax[0, 0].set_ylabel("Normal", fontsize=5.5, labelpad=1)
    ax[1, 0].set_ylabel("CVD view", fontsize=5.5, labelpad=1)
    plt.subplots_adjust(wspace=0.04, hspace=0.04, left=0.07, right=0.995, top=0.9, bottom=0.01)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out)
    plt.savefig(args.out.with_suffix(".png"), dpi=200)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
