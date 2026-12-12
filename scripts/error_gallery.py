"""Error analysis: which confusions a model makes, and whether humans made the same call.

    python scripts/error_gallery.py --runs runs/vit_small_frac1_seed0 runs/vgg_cnn_frac1_seed0 \
        runs/resnet18_frac1_seed0 runs/convnext_tiny_frac1_seed0

The first run is analysed; the other runs are only used to count errors shared by every model
(shared errors point at ambiguous or mislabelled images rather than at one architecture).

Writes to results/errors/ (the CSVs are small and can be committed; the gallery shows FER2013
faces, so share it through the team Drive rather than the public repository):
    <run>_errors.csv    every misclassified test image: label, prediction, confidence,
                        annotator vote share for both, agreement, how many runs got it wrong
    <run>_pairs.csv     confusion pairs ranked by count, with the share of errors where at least
                        one annotator (or >= 30% of them) chose the model's answer
    <run>_gallery.png   the most confident errors of the top pairs (default 6 x 5 = 30 images)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer import CLASSES  # noqa: E402
from fer.data.ferplus import load_ferplus  # noqa: E402
from fer.results import load_predictions  # noqa: E402


def analyse(runs: list[Path], data, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = [load_predictions(r, split) for r in runs]
    ref = preds[0]
    for other in preds[1:]:
        assert np.array_equal(ref["positions"], other["positions"]), "runs must share the same test set"
    y, pos = ref["labels"], ref["positions"]
    pred, conf = ref["probs"].argmax(1), ref["probs"].max(1)
    n_wrong = np.sum([q["probs"].argmax(1) != y for q in preds], axis=0)
    votes = data.vote_distribution()[pos]
    agreement = data.agreement()[pos]

    wrong = np.flatnonzero(pred != y)
    errors = pd.DataFrame({
        "position": pos[wrong],
        "label": [CLASSES[i] for i in y[wrong]],
        "pred": [CLASSES[i] for i in pred[wrong]],
        "confidence": conf[wrong].round(4),
        "votes_label": votes[wrong, y[wrong]].round(3),
        "votes_pred": votes[wrong, pred[wrong]].round(3),
        "agreement": agreement[wrong].round(3),
        "runs_wrong": n_wrong[wrong],
        "n_runs": len(runs),
    }).sort_values("confidence", ascending=False)

    pairs = (errors.assign(any_human=errors.votes_pred > 0, many_humans=errors.votes_pred >= 0.3,
                           all_runs_wrong=errors.runs_wrong == len(runs))
             .groupby(["label", "pred"])
             .agg(count=("position", "size"), mean_confidence=("confidence", "mean"),
                  share_any_annotator=("any_human", "mean"), share_30pct_annotators=("many_humans", "mean"),
                  share_all_runs_wrong=("all_runs_wrong", "mean"), mean_agreement=("agreement", "mean"))
             .reset_index().sort_values("count", ascending=False))
    pairs.insert(3, "share_of_errors", pairs["count"] / len(errors))
    return errors, pairs.round(3)


def gallery(errors: pd.DataFrame, pairs: pd.DataFrame, data, n_pairs: int, per_pair: int, title: str, out: Path) -> None:
    top = pairs.head(n_pairs)
    fig, axes = plt.subplots(len(top), per_pair, figsize=(1.55 * per_pair + 1.2, 1.75 * len(top)), squeeze=False)
    for row, pair in enumerate(top.itertuples()):
        chosen = errors[(errors.label == pair.label) & (errors.pred == pair.pred)].head(per_pair)
        for col in range(per_pair):
            ax = axes[row, col]
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col >= len(chosen):
                continue
            e = chosen.iloc[col]
            ax.imshow(data.images[int(e.position)], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"p={e.confidence:.2f}  #{int(e.position)}\nhuman {e.votes_label:.0%} / {e.votes_pred:.0%}", fontsize=7)
        axes[row, 0].set_ylabel(f"{pair.label[:4]} → {pair.pred[:4]}\n({pair.count} errors)", fontsize=8)
    fig.suptitle(f"{title}: most confident errors per confusion pair\n"
                 "p = model confidence; human = annotator vote share for true label / predicted label", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="first run is analysed; others count shared errors")
    parser.add_argument("--split", default="test")
    parser.add_argument("--pairs", type=int, default=6, help="confusion pairs in the gallery")
    parser.add_argument("--per-pair", type=int, default=5, help="images per pair")
    parser.add_argument("--out", type=Path, default=Path("results/errors"))
    parser.add_argument("--fer2013-csv", default="data/fer2013.csv")
    parser.add_argument("--ferplus-csv", default="data/fer2013new.csv")
    parser.add_argument("--cache", default="data/ferplus_majority.npz")
    args = parser.parse_args()

    data = load_ferplus(args.fer2013_csv, args.ferplus_csv, "majority", args.cache)
    errors, pairs = analyse(args.runs, data, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.runs[0].name
    errors.to_csv(args.out / f"{name}_errors.csv", index=False)
    pairs.to_csv(args.out / f"{name}_pairs.csv", index=False)
    gallery(errors, pairs, data, args.pairs, args.per_pair, name, args.out / f"{name}_gallery.png")

    n = len(errors)
    print(f"{name}: {n} errors on {args.split}")
    print(f"  at least one annotator chose the model's answer: {(errors.votes_pred > 0).mean():.0%}")
    print(f"  >= 30% of annotators chose it:                   {(errors.votes_pred >= 0.3).mean():.0%}")
    if len(args.runs) > 1:
        print(f"  {f'wrong in all {len(args.runs)} runs given:':<49s}{(errors.runs_wrong == len(args.runs)).mean():.0%}")
    print("  top confusion pairs:")
    for p in pairs.head(args.pairs).itertuples():
        print(f"    {p.label:>9s} -> {p.pred:<9s} {p.count:4d} ({p.share_of_errors:.0%} of errors), "
              f"annotator agrees in {p.share_any_annotator:.0%}")
    print(f"  wrote {args.out}/{name}_{{errors,pairs}}.csv and _gallery.png")


if __name__ == "__main__":
    main()
