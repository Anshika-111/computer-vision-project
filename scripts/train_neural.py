"""Train the neural recoloring network (run on Colab with a GPU). Author: Anshika.

Trains chromafix.recolor.neural.model.ProfileColorNet on unlabeled photos (a COCO subset)
with random CVD profiles and the contrast-preservation + naturalness loss in
chromafix.recolor.neural.losses. Every --eval-every steps the model is scored on the tune
split (never the test split) and the best checkpoint is kept.

Output: models/neural_recolor.pt (not in git; share it through the team Drive).

Usage (see notebooks/train_neural_colab.ipynb):
    python -m scripts.train_neural --images /content/coco/val2017 --steps 4000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from chromafix.color import load_image
from chromafix.constants import SEED
from chromafix.eval.dataset import load_split
from chromafix.recolor.neural.infer import DEFAULT_MODEL_PATH
from chromafix.recolor.neural.model import ProfileColorNet
from chromafix.recolor.neural.train import random_crops, train_step, tune_split_score
from chromafix.recolor.tuning import downscale

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def load_training_images(folder: Path, max_images: int, max_side: int, min_side: int, rng):
    """Load up to ``max_images`` photos as linear RGB, shrunk to ``max_side``."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise SystemExit(f"No images found under {folder}")
    rng.shuffle(files)
    images = []
    for path in files:
        if len(images) >= max_images:
            break
        img = load_image(path)
        h, w = img.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1:
            img = cv2.resize(
                img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
        if min(img.shape[:2]) >= min_side:
            images.append(np.clip(img, 0, 1).astype(np.float32))
    return images


def save_checkpoint(path: Path, model: ProfileColorNet, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": model.config, "state_dict": state, "info": info}, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="folder of training photos")
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--max-images", type=int, default=3000)
    ap.add_argument("--max-side", type=int, default=256, help="shrink photos to this side")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pairs", type=int, default=4096, help="pixel pairs per crop")
    ap.add_argument("--naturalness-weight", type=float, default=0.25)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=500, help="0 = only at the end")
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--annotations", type=Path, default=Path("data/annotations/pairs.json"))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--no-tune-eval", action="store_true", help="skip tune-split selection")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    images = load_training_images(args.images, args.max_images, args.max_side, args.crop, rng)
    print(f"Loaded {len(images)} training images on {args.device}", flush=True)

    tune = []
    if not args.no_tune_eval:
        items = load_split("tune", args.manifest, args.annotations, args.root, annotated_only=True)
        tune = [downscale(item)[0] for item in items]
        print(f"Model selection on {len(tune)} tune-split images", flush=True)

    model = ProfileColorNet(args.hidden, args.layers).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    best = -np.inf
    t0 = time.time()
    info = {"args": {k: str(v) for k, v in vars(args).items()}, "train_images": len(images)}

    def evaluate(step: int) -> None:
        nonlocal best
        model.cpu()
        score = tune_split_score(model, tune) if tune else float(step)
        model.to(args.device)
        print(f"step {step}: tune score {score:.3f}", flush=True)
        if score > best:
            best = score
            save_checkpoint(args.out, model, {**info, "step": step, "tune_score": score})
            print(f"  saved {args.out}", flush=True)

    for step in range(1, args.steps + 1):
        batch = random_crops(images, args.batch, args.crop, rng).to(args.device)
        logs = train_step(model, opt, batch, rng, args.pairs, args.naturalness_weight)
        sched.step()
        if step % 100 == 0 or step == 1:
            rate = step / (time.time() - t0)
            print(f"step {step}: " + json.dumps({k: round(v, 3) for k, v in logs.items()})
                  + f" ({rate:.1f} steps/s)", flush=True)  # fmt: skip
        if args.eval_every and step % args.eval_every == 0 and step != args.steps:
            evaluate(step)
    evaluate(args.steps)
    print(f"Best tune score {best:.3f}; checkpoint at {args.out}")


if __name__ == "__main__":
    main()
