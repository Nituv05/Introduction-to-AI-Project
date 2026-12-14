"""Slide figures that show faces (FER2013 test faces, synthetic FFER faces).

    python scripts/face_figures.py --runs runs_paper

Writes results/figures/faces_*.pdf (+png). These files contain face images, so they are
git-ignored (FER2013 licence): share them with the slides, not through the public repo.
Nothing is trained; predictions and Grad-CAM come from the saved seed-0 checkpoints.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "demo"))
import analyze as A  # noqa: E402  (puts src/ on sys.path, sets the figure style)
from app import LoadedModel  # noqa: E402

from fer import CLASSES  # noqa: E402
from fer.data.ferplus import VOTE_COLUMNS, ferplus_label  # noqa: E402
from fer.data.folder import load_image_folder  # noqa: E402
from fer.train import pick_device  # noqa: E402

plt = A.plt
CMAP = "inferno"


def _face_axis(ax, img, title=None, color=A.INK, size=8):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=size, color=color)


def class_examples(d, out: Path, rng) -> None:
    """One clear test face per emotion (at least 8 of 10 votes on the label)."""
    test = np.flatnonzero(d["split"] == "test")
    fig, axes = plt.subplots(1, 8, figsize=(8.0, 1.35), layout="constrained")
    for k, ax in enumerate(axes):
        cand = [i for i in test if d["labels"][i] == k and d["votes"][i][k] >= 8]
        cand = cand or [i for i in test if d["labels"][i] == k]
        i = rng.choice(cand)
        _face_axis(ax, d["images"][i], f"{CLASSES[k]}\n{int(d['votes'][i][k])}/{int(d['votes'][i].sum())} votes")
    A.save(fig, out, "faces_classes")


def pipeline_face(d, out: Path) -> None:
    """One 48x48 test face (nearest-neighbour upscaled, to keep the pixels visible) for the pipeline slide."""
    test = np.flatnonzero(d["split"] == "test")
    i = next(i for i in test if d["labels"][i] == CLASSES.index("happiness") and d["votes"][i].max() == 10)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(d["images"][i]).resize((192, 192), Image.Resampling.NEAREST).save(out / "faces_pipeline.png")
    print(f"  figure {out / 'faces_pipeline'}.png")


def majority_examples(fer_csv: str, plus_csv: str, out: Path, rng) -> None:
    """Three real vote rows: unanimous (kept), split (kept), no majority (dropped)."""
    plus = pd.read_csv(plus_csv)
    votes = plus[VOTE_COLUMNS].to_numpy(float)
    has_img = plus["Image name"].notna().to_numpy()
    usage = plus["Usage"].to_numpy()
    labels = np.array([ferplus_label(v) for v in votes])
    clean = votes.copy()
    clean[clean <= 1] = 0
    singles = (votes == 1).sum(1)
    pick = {
        "Kept: unanimous": np.flatnonzero(has_img & (labels >= 0) & (votes.max(1) == 10) & (usage == "PublicTest")),
        "Kept: majority after removing single votes": np.flatnonzero(
            has_img & (labels >= 0) & (singles >= 2) & (votes.max(1) <= 6) & (usage == "PublicTest")),
        "Dropped: no emotion has more than half": np.flatnonzero(
            has_img & (labels < 0) & (clean[:, :8].max(1) >= 3) & (clean[:, 8:].sum(1) == 0) & (usage == "PublicTest")),
    }
    fer = pd.read_csv(fer_csv, usecols=["pixels"])
    names = ["neu", "hap", "sur", "sad", "ang", "dis", "fea", "con", "unk", "NF"]
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 3.2), gridspec_kw={"height_ratios": [1.15, 1]}, layout="constrained")
    for col, (title, cand) in enumerate(pick.items()):
        i = int(rng.choice(cand))
        img = np.array(fer.pixels.iloc[i].split(), dtype=np.uint8).reshape(48, 48)
        _face_axis(axes[0, col], img, title, size=7.5)
        v, c = votes[i], clean[i]
        x = np.arange(len(names))
        axes[1, col].bar(x, v, color="#d0d0d0", width=0.75, label="single vote (removed)")
        axes[1, col].bar(x, c, color=A.COLORS["vgg_cnn"], width=0.75, label="votes kept")
        axes[1, col].axhline(c.sum() / 2, color="#d55e00", linestyle="--", linewidth=1, label="half of kept votes")
        axes[1, col].set_xticks(x, names, fontsize=6, rotation=60)
        axes[1, col].set_ylim(0, 10.5)
        axes[1, col].grid(axis="x", visible=False)
        lab = labels[i]
        axes[1, col].set_title(f"label: {CLASSES[lab]}" if lab >= 0 else "image dropped", fontsize=7.5,
                               color=A.INK if lab >= 0 else "#d55e00")
    axes[1, 0].set_ylabel("Votes")
    handles, labs = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labs, frameon=False, loc="outside lower center", ncols=3, fontsize=7)
    A.save(fig, out, "faces_majority")


def gradcam_examples(d, models: list, out: Path, rng) -> None:
    """Face, then the Grad-CAM (true class) of each model overlaid on it, for three emotions."""
    test = np.flatnonzero(d["split"] == "test")
    emotions = ["happiness", "surprise", "disgust"]
    fig, axes = plt.subplots(len(emotions), 1 + len(models), figsize=(1.25 * (1 + len(models)) + 0.6, 1.3 * len(emotions)),
                             layout="constrained")
    for r, emo in enumerate(emotions):
        k = CLASSES.index(emo)
        # a face every model classifies correctly, so the maps explain right answers
        for i in rng.permutation([i for i in test if d["labels"][i] == k and d["votes"][i][k] >= 6]):
            face = Image.fromarray(d["images"][i])
            res = [m(face, with_cam=True) for m in models]
            if all(int(np.argmax(p)) == k for p, _ in res):
                break
        _face_axis(axes[r, 0], d["images"][i])
        axes[r, 0].set_ylabel(emo, fontsize=8)
        for c, ((p, cam), m) in enumerate(zip(res, models), start=1):
            big = np.asarray(face.resize((96, 96), Image.Resampling.BICUBIC))
            cam96 = np.asarray(Image.fromarray(cam.astype(np.float32)).resize((96, 96), Image.Resampling.BILINEAR))
            _face_axis(axes[r, c], big)
            im = axes[r, c].imshow(np.clip(cam96, 0, 1), cmap=CMAP, alpha=0.5, vmin=0, vmax=1)
            if r == 0:
                axes[r, c].set_title(m.label, fontsize=8)
    axes[0, 0].set_title("input", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.7, label="Grad-CAM (normalised)")
    A.save(fig, out, "faces_gradcam")


def ffer_examples(ffer_root: str, model, out: Path, rng) -> None:
    """One synthetic FFER face per emotion with the model's answer (first correct and wrong ones found)."""
    images, labels, paths = load_image_folder(ffer_root)
    present = sorted(set(labels.tolist()))
    fig, axes = plt.subplots(1, len(present), figsize=(1.15 * len(present), 1.55), layout="constrained")
    for ax, k in zip(axes, present):
        i = int(rng.choice(np.flatnonzero(labels == k)))
        p, _ = model(images[i], with_cam=False)
        pred = int(np.argmax(p))
        ok = pred == k
        orig = Image.open(paths[i]).convert("RGB")
        ax.imshow(orig)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"ref: {CLASSES[k]}\nViT: {CLASSES[pred]} ({p[pred]:.0%})", fontsize=7,
                     color="#007a3d" if ok else "#d55e00")
    A.save(fig, out, "faces_ffer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs_paper", type=Path)
    parser.add_argument("--out", default="results/figures", type=Path)
    parser.add_argument("--cache", default="data/ferplus_majority.npz")
    parser.add_argument("--fer2013-csv", default="data/fer2013.csv")
    parser.add_argument("--ferplus-csv", default="data/fer2013new.csv")
    parser.add_argument("--ffer", default="data/external/ffer_faces")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    d = np.load(args.cache)
    class_examples(d, args.out, np.random.default_rng(args.seed))
    pipeline_face(d, args.out)
    majority_examples(args.fer2013_csv, args.ferplus_csv, args.out, np.random.default_rng(args.seed))
    device = pick_device(args.device)
    models = []
    for name in ["vgg_cnn", "resnet18", "convnext_tiny", "vit_small"]:
        m = LoadedModel(str(args.runs / f"{name}_frac1_seed0" / "best.pt"), device)
        m.label = A.LABELS[name]
        models.append(m)
    gradcam_examples(d, models, args.out, np.random.default_rng(args.seed))
    if Path(args.ffer).exists():
        ffer_examples(args.ffer, models[-1], args.out, np.random.default_rng(args.seed))


if __name__ == "__main__":
    main()
