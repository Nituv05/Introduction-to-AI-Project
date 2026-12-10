"""Evaluate trained checkpoints on external emotion-folder datasets (RQ5).

    python -m fer.evaluate --runs runs/*_frac1_seed* \
        --external rafdb=data/external/rafdb jaffe=data/external/jaffe webcam=webcam_set

Writes ``external_<name>.json`` into each run directory. CLIP runs are
handled by ``fer.clip_eval --external`` instead (they have no best.pt).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fer import CLASSES
from fer.data.folder import load_image_folder
from fer.data.transforms import build_transforms
from fer.metrics import summarize
from fer.models.factory import load_checkpoint
from fer.train import pick_device


@torch.no_grad()
def predict_images(model, spec, images, device, batch_size: int = 128) -> np.ndarray:
    """Softmax probabilities for a list of 48x48 grayscale PIL images."""
    tf = build_transforms(spec.img_size, spec.in_chans, spec.mean, spec.std, train=False)
    probs = []
    for start in range(0, len(images), batch_size):
        x = torch.stack([tf(img) for img in images[start:start + batch_size]]).to(device)
        probs.append(torch.softmax(model(x).float(), dim=1).cpu().numpy())
    return np.concatenate(probs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="run directories containing best.pt")
    parser.add_argument("--external", nargs="+", required=True, metavar="NAME=DIR")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = pick_device(args.device)
    datasets = {}
    for item in args.external:
        name, _, folder = item.partition("=")
        images, labels, _ = load_image_folder(folder)
        datasets[name] = (images, labels)
        print(f"{name}: {len(labels)} images, classes={sorted(set(labels.tolist()))}")

    for run in args.runs:
        ckpt = Path(run) / "best.pt"
        if not ckpt.exists():
            print(f"skip {run}: no best.pt")
            continue
        model, spec, _ = load_checkpoint(ckpt, device)
        for name, (images, labels) in datasets.items():
            probs = predict_images(model, spec, images, device)
            metrics = summarize(labels, probs.argmax(axis=1), CLASSES)
            (Path(run) / f"external_{name}.json").write_text(json.dumps(metrics, indent=2))
            print(f"{Path(run).name} on {name}: accuracy={metrics['accuracy']:.4f} "
                  f"macro_f1(present)={metrics['macro_f1_present']:.4f}")


if __name__ == "__main__":
    main()
