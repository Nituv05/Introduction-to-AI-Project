"""Extra figures for the slides, from results already on disk (no training, no face images).

    python scripts/slide_figures.py --runs runs_paper

Writes results/figures/slides_*.pdf (and .png).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze as A  # noqa: E402  (puts src/ on sys.path, sets the figure style)

from fer import CLASSES  # noqa: E402
from fer.data.ferplus import load_ferplus  # noqa: E402

TRAINED = ["vgg_cnn", "resnet18", "convnext_tiny", "vit_small"]


def class_counts(data, out: Path) -> None:
    counts = [int(((data.split == "train") & (data.labels == k)).sum()) for k in range(len(CLASSES))]
    fig, ax = A.plt.subplots(figsize=(5.2, 2.6), layout="constrained")
    colors = [A.COLORS["vgg_cnn"] if k < 2 else A.AXIS for k in range(len(CLASSES))]
    ax.barh(CLASSES, counts, color=colors)
    for k, c in enumerate(counts):
        ax.text(c + 120, k, f"{c:,}", va="center", fontsize=8, color=A.INK)
    ax.invert_yaxis()
    ax.set_xlabel("Training images")
    ax.set_xlim(0, max(counts) * 1.15)
    ax.grid(axis="y", visible=False)
    A.save(fig, out, "slides_class_counts")


def agreement_hist(data, out: Path) -> None:
    test = data.split == "test"
    agree = data.agreement()[test]
    bins = [0.0, 0.6, 0.7, 0.8, 0.9, 1.0001]
    labels = ["<60%", "60–70%", "70–80%", "80–90%", "≥90%"]
    n = [int(((agree >= lo) & (agree < hi)).sum()) for lo, hi in zip(bins[:-1], bins[1:])]
    fig, ax = A.plt.subplots(figsize=(4.6, 2.6), layout="constrained")
    ax.bar(labels, np.array(n) / test.sum() * 100, color=[A.AXIS] * 4 + [A.COLORS["vgg_cnn"]])
    for k, v in enumerate(n):
        ax.text(k, v / test.sum() * 100 + 1, f"{v / test.sum() * 100:.0f}%", ha="center", fontsize=8)
    ax.set_ylabel("Share of test images (%)")
    ax.set_xlabel("Votes for the winning emotion")
    ax.grid(axis="x", visible=False)
    A.save(fig, out, "slides_agreement")


def learning_levels(runs: pd.DataFrame, out: Path) -> None:
    test = runs[(runs.split == "test") & ((runs.fraction == 1.0) | (runs.model == "clip_zeroshot"))]
    acc = test.groupby("model").accuracy.agg(["mean", "std"])
    order = ["clip_zeroshot", "clip_linear", "vgg_cnn", "resnet18", "convnext_tiny", "vit_small"]
    names = ["CLIP zero-shot\n(no training)", "CLIP probe\n(1 linear layer)", "CNN\n(from scratch)",
             "ResNet-18\n(fine-tuned)", "ConvNeXt-T\n(fine-tuned)", "ViT-S/16\n(fine-tuned)"]
    order, names = zip(*[(m, n) for m, n in zip(order, names) if m in acc.index])
    fig, ax = A.plt.subplots(figsize=(6.4, 2.8), layout="constrained")
    vals = [acc.loc[m, "mean"] * 100 for m in order]
    errs = [0 if np.isnan(acc.loc[m, "std"]) else acc.loc[m, "std"] * 100 for m in order]
    ax.bar(names, vals, yerr=errs, capsize=3, color=[A.COLORS[m] for m in order])
    for k, v in enumerate(vals):
        ax.text(k, v + 2, f"{v:.1f}", ha="center", fontsize=8, color=A.INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy (%)")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", visible=False)
    A.save(fig, out, "slides_learning_levels")


def per_class(runs_dir: Path, out: Path) -> None:
    """Recall, precision and F1 per emotion (mean +- std over three seeds) for the scratch CNN and ViT-S/16."""
    rows = []
    for m in ["vgg_cnn", "vit_small"]:
        for s in range(3):
            p = np.load(runs_dir / f"{m}_frac1_seed{s}" / "predictions_test.npz")
            y, yh = p["labels"], p["probs"].argmax(1)
            for k, c in enumerate(CLASSES):
                tp = ((yh == k) & (y == k)).sum()
                prec, rec = tp / max((yh == k).sum(), 1), tp / (y == k).sum()
                rows.append({"model": m, "seed": s, "class": c, "n": int((y == k).sum()), "precision": prec,
                             "recall": rec, "f1": 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)})
    raw = pd.DataFrame(rows)
    df = raw.groupby(["model", "class"], sort=False)[["precision", "recall", "f1", "n"]].mean().reset_index()
    sd = raw.groupby(["model", "class"], sort=False)[["precision", "recall", "f1"]].std().reset_index()
    df.merge(sd, on=["model", "class"], suffixes=("", "_std")).to_csv(
        ROOT / "results" / "tables" / "per_class_precision_recall.csv", index=False)
    fig, axes = A.plt.subplots(1, 3, figsize=(9.6, 2.9), layout="constrained", sharey=True)
    x = np.arange(len(CLASSES))
    support = df[df.model == "vit_small"].set_index("class").loc[CLASSES, "n"]
    for ax, metric, title in zip(axes, ["recall", "precision", "f1"], ["Recall", "Precision", "F1"]):
        for k, m in enumerate(["vgg_cnn", "vit_small"]):
            v = df[df.model == m].set_index("class").loc[CLASSES, metric] * 100
            e = sd[sd.model == m].set_index("class").loc[CLASSES, metric] * 100
            ax.bar(x + (k - 0.5) * 0.38, v, width=0.38, color=A.COLORS[m], label=A.LABELS[m],
                   yerr=e, error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": A.INK_2})
        ax.set_xticks(x, [f"{c}\n(n={int(n)})" for c, n in zip(CLASSES, support)], fontsize=6.5, rotation=40, ha="right",
                      rotation_mode="anchor")
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncols=2)
    A.save(fig, out, "slides_per_class")


def occlusion(out: Path) -> None:
    """Happiness recall on clean faces and with the eye or mouth band covered (results/tables/rq5_occlusion_recall.csv)."""
    path = ROOT / "results" / "tables" / "rq5_occlusion_recall.csv"
    if not path.exists():
        print("occlusion: run scripts/rq5.py robustness first, skipped")
        return
    df = pd.read_csv(path)
    conds = [("clean", "Clean"), ("cover_eyes", "Eyes covered"), ("cover_mouth", "Mouth covered")]
    fig, ax = A.plt.subplots(figsize=(4.4, 2.6), layout="constrained")
    x = np.arange(len(conds))
    for k, m in enumerate(TRAINED):
        sub = df[df.model == m].set_index("condition")
        v = [sub.loc[c, "recall_happiness"] * 100 for c, _ in conds]
        bars = ax.bar(x + (k - 1.5) * 0.2, v, width=0.19, color=A.COLORS[m], label=A.LABELS[m])
        ax.bar_label(bars, fmt="%.0f", fontsize=6.5, padding=1)
    ax.set_xticks(x, [n for _, n in conds])
    ax.set_ylabel("Happiness recall (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)
    A.save(fig, out, "slides_occlusion_happiness")


def curves(runs_dir: Path, out: Path) -> None:
    fig, ax = A.plt.subplots(figsize=(4.8, 2.7), layout="constrained")
    for m in TRAINED:
        h = pd.read_csv(runs_dir / f"{m}_frac1_seed0" / "history.csv")
        ax.plot(h.epoch, h.val_accuracy * 100, color=A.COLORS[m], marker=A.MARKERS[m], markevery=5, ms=4, label=A.LABELS[m])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.legend(frameon=False, loc="lower right")
    A.save(fig, out, "slides_curves")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs_paper", type=Path)
    parser.add_argument("--out", default="results/figures", type=Path)
    parser.add_argument("--fer2013-csv", default="data/fer2013.csv")
    parser.add_argument("--ferplus-csv", default="data/fer2013new.csv")
    parser.add_argument("--cache", default="data/ferplus_majority.npz")
    args = parser.parse_args()
    data = load_ferplus(args.fer2013_csv, args.ferplus_csv, "majority", args.cache)
    runs = A.load_runs(args.runs)
    runs = runs[~((runs.model == "clip_linear") & (runs.fraction == 1.0) & (runs.seed != 0))]
    class_counts(data, args.out)
    agreement_hist(data, args.out)
    learning_levels(runs, args.out)
    per_class(args.runs, args.out)
    occlusion(args.out)
    curves(args.runs, args.out)


if __name__ == "__main__":
    main()
