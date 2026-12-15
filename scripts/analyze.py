"""Build every table and figure of the report from runs/ and results/rq4/.

    python scripts/analyze.py --runs runs --out results

Outputs
    results/tables/*.csv          numbers for the team / appendix
    report/tables/*.tex           LaTeX tables included by report/main.tex
    results/figures/*.pdf (+png)  figures included by report/main.tex

Sections whose inputs do not exist yet are skipped with a message, so the
script can be run at any point of the project.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fer import CLASSES  # noqa: E402
from fer.data.ferplus import load_ferplus  # noqa: E402
from fer.metrics import (  # noqa: E402
    accuracy_by_agreement, confusion_matrix, confusion_similarity, human_confusion,
    mcnemar, paired_bootstrap, row_normalize,
)
from fer.results import load_external, load_predictions, load_runs, model_key  # noqa: E402

# Fixed model order and colours (validated categorical palette; colour follows the model, never its rank).
MODELS = ["vgg_cnn", "resnet18_scratch", "resnet18", "convnext_tiny", "vit_small", "clip_linear", "clip_zeroshot"]
LABELS = {"vgg_cnn": "CNN (scratch)", "resnet18_scratch": "ResNet-18 (scratch)", "resnet18": "ResNet-18",
          "convnext_tiny": "ConvNeXt-T", "vit_small": "ViT-S/16", "clip_linear": "CLIP probe", "clip_zeroshot": "CLIP zero-shot"}
# The scratch control shares ResNet-18's colour and marker (same architecture), drawn dashed and hollow.
COLORS = {"vgg_cnn": "#257de0", "resnet18_scratch": "#f47230", "resnet18": "#f47230", "convnext_tiny": "#00b894",
          "vit_small": "#f2a600", "clip_linear": "#ee7fac", "clip_zeroshot": "#008a17"}
MARKERS = {"vgg_cnn": "o", "resnet18_scratch": "s", "resnet18": "s", "convnext_tiny": "D", "vit_small": "^",
           "clip_linear": "v", "clip_zeroshot": "x"}
SCRATCH_CONTROL = {"resnet18_scratch"}


def line_style(m: str) -> dict:
    """Matplotlib line/marker keywords for model m (dashed and hollow for the scratch control)."""
    if m in SCRATCH_CONTROL:
        return {"linestyle": "--", "markerfacecolor": "white"}
    return {}
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK_2, GRID, AXIS = "#0b0b0b", "#5c5c5c", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42,
})


def ordered(models) -> list[str]:
    return [m for m in MODELS if m in set(models)]


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figure {out / name}.pdf")


def pm(mean: float, std: float, scale: float = 100) -> str:
    """mean +- std; a single seed has no std, so print the mean alone (seed count is in its own column)."""
    if np.isnan(std):
        return f"{mean * scale:.1f}"
    return f"{mean * scale:.1f} $\\pm$ {std * scale:.1f}"


def write_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = "l" + "c" * (df.shape[1] - 1)
    lines = [r"\begin{table}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{adjustbox}{max width=\columnwidth}",  # shrink only if wider than the column
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(df.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(str(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")
    print(f"  table  {path}")


# ---------------------------------------------------------------- learning-rate sweep

def lr_sweep(fair_dirs: list[Path], out: Path, tex: Path) -> None:
    """Validation accuracy of every learning rate in the fair protocol's sweep (seed 0)."""
    files = [f for d in fair_dirs for f in sorted(d.glob("selected_*.json"))]
    if not files:
        print(f"LR sweep: no selected_*.json in {fair_dirs}, skipped")
        return
    rows = []
    for f in files:
        sel = json.loads(f.read_text())
        sweep_meta = sorted((f.parent / "sweep").glob(f"{sel['model']}_frac1_seed0_lr*/meta.json"))
        key = model_key(json.loads(sweep_meta[0].read_text())) if sweep_meta else sel["model"]
        for lr, acc in sel["sweep_val_accuracy"].items():
            rows.append({"model": key, "lr": float(lr), "val_accuracy": acc, "selected": float(lr) == sel["lr"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "lr_sweep.csv", index=False)
    lrs = sorted(df.lr.unique())

    def lr_tex(lr: float) -> str:
        mant, exp = f"{lr:.0e}".split("e")
        return f"${mant}\\cdot10^{{{int(exp)}}}$" if mant != "1" else f"$10^{{{int(exp)}}}$"

    table = {"Model": [LABELS[m] for m in ordered(df.model.unique())]}
    for lr in lrs:
        col = []
        for m in ordered(df.model.unique()):
            r = df[(df.model == m) & (df.lr == lr)]
            v = f"{r.val_accuracy.iloc[0] * 100:.1f}" if len(r) else "--"
            col.append(f"\\textbf{{{v}}}" if len(r) and r.selected.iloc[0] else v)
        table[lr_tex(lr)] = col
    write_latex(pd.DataFrame(table), tex / "lr_sweep.tex",
                "Learning-rate selection: validation accuracy (\\%, seed 0) for each value of the shared grid; "
                "the selected value is in bold.", "tab:lr")


def recipe_sensitivity(pilot_dir: Path, runs: pd.DataFrame, out: Path, tex: Path) -> None:
    """Full-data test accuracy under the pilot (hand-picked per-model recipes) vs. the fair protocol."""
    pilot = load_runs(pilot_dir) if pilot_dir.exists() else pd.DataFrame()
    if pilot.empty or runs.empty:
        print("Recipe sensitivity: no pilot runs, skipped")
        return

    def full(df: pd.DataFrame) -> pd.DataFrame:
        df = df[(df.split == "test") & (df.fraction == 1.0) & df.model.isin(["vgg_cnn", "resnet18", "convnext_tiny", "vit_small"])]
        return df.groupby("model").agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"), n=("seed", "nunique"))

    a, b = full(pilot), full(runs)
    models = ordered(set(a.index) & set(b.index))
    df = pd.DataFrame({"model": models,
                       "pilot_acc": [a.acc_mean[m] for m in models], "pilot_seeds": [a.n[m] for m in models],
                       "fair_acc": [b.acc_mean[m] for m in models], "fair_seeds": [b.n[m] for m in models]})
    df["pilot_rank"] = df.pilot_acc.rank(ascending=False).astype(int)
    df["fair_rank"] = df.fair_acc.rank(ascending=False).astype(int)
    df.to_csv(out / "tables" / "recipe_sensitivity.csv", index=False)
    write_latex(pd.DataFrame({
        "Model": [LABELS[m] for m in models],
        "Pilot": [f"{pm(a.acc_mean[m], a.acc_std[m])} (\\#{r})" for m, r in zip(models, df.pilot_rank)],
        "Shared recipe": [f"{pm(b.acc_mean[m], b.acc_std[m])} (\\#{r})" for m, r in zip(models, df.fair_rank)],
    }), tex / "recipe_sensitivity.tex",
        "Recipe sensitivity: full-data test accuracy (\\%) and rank with hand-picked per-model recipes "
        "(pilot; one seed for ConvNeXt-T and ViT-S/16) and with the shared recipe of Section~\\ref{sec:method}.",
        "tab:recipe")


# ---------------------------------------------------------------- RQ1

def rq1(runs: pd.DataFrame, out: Path, tex: Path) -> None:
    test = runs[(runs.split == "test") & ((runs.fraction == 1.0) | (runs.model == "clip_zeroshot"))]
    if test.empty:
        print("RQ1: no full-data runs yet, skipped")
        return
    g = test.groupby("model").agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                                  f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                                  seeds=("seed", "nunique"), n_params=("n_params", "first"))
    g = g.loc[ordered(g.index)]
    g.to_csv(out / "tables" / "rq1.csv")
    table = pd.DataFrame({
        "Model": [LABELS[m] for m in g.index],
        "Params (M)": [f"{p / 1e6:.1f}" if pd.notna(p) else "--" for p in g.n_params],
        "Accuracy (\\%)": [pm(a, s) for a, s in zip(g.acc_mean, g.acc_std)],
        "Macro-F1 (\\%)": [pm(a, s) for a, s in zip(g.f1_mean, g.f1_std)],
        "Seeds": g.seeds.astype(int).tolist(),
    })
    write_latex(table, tex / "rq1.tex", "FERPlus test results with the full training set (mean $\\pm$ std over seeds).", "tab:rq1")

    # Significance: best model vs every other one, on *every pair of seeds*. Comparing seed 0
    # only would let one lucky or unlucky seed decide the verdict.
    best = g.acc_mean.idxmax()
    preds = {m: [load_predictions(d) for d in test[test.model == m].sort_values("seed").run_dir] for m in g.index}
    rows = []
    for m in ordered(g.index):
        if m == best:
            continue
        for ref in preds[best]:
            for other in preds[m]:
                assert np.array_equal(ref["positions"], other["positions"]), "runs must share the same test set"
                y, a, b = ref["labels"], ref["probs"].argmax(1), other["probs"].argmax(1)
                mc, bs = mcnemar(y, a, b), paired_bootstrap(y, a, b, n_boot=1000)
                rows.append({"model_a": best, "model_b": m, "delta_acc": bs["delta"], "ci_low": bs["ci_low"],
                             "ci_high": bs["ci_high"], "bootstrap_p": bs["p_value"], "mcnemar_p": mc["p_value"]})
    sig = pd.DataFrame(rows)
    sig.to_csv(out / "tables" / "rq1_significance.csv", index=False)
    summary = sig.groupby("model_b", sort=False).agg(
        delta_mean=("delta_acc", "mean"), delta_min=("delta_acc", "min"), delta_max=("delta_acc", "max"),
        p_min=("mcnemar_p", "min"), p_max=("mcnemar_p", "max"),
        n_sig=("mcnemar_p", lambda p: int((p < 0.05).sum())), n_pairs=("mcnemar_p", "size")).reset_index()
    summary.to_csv(out / "tables" / "rq1_significance_summary.csv", index=False)

    def p_range(lo: float, hi: float) -> str:
        return f"{lo:.2g}" if np.isclose(lo, hi) else f"{lo:.2g}--{hi:.2g}"

    write_latex(pd.DataFrame({
        "Comparison": [f"{LABELS[best]} vs {LABELS[r.model_b]}" for r in summary.itertuples()],
        "$\\Delta$Acc (pp)": [f"{r.delta_mean * 100:+.1f}" + ("" if r.n_pairs == 1 else f" [{r.delta_min * 100:+.1f}, {r.delta_max * 100:+.1f}]")
                              for r in summary.itertuples()],
        "McNemar $p$": [p_range(r.p_min, r.p_max) for r in summary.itertuples()],
        "Sig.\\ pairs": [f"{r.n_sig}/{r.n_pairs}" for r in summary.itertuples()],
    }), tex / "rq1_significance.tex",
        f"{LABELS[best]} vs.\\ the other models over all pairs of seeds: mean accuracy difference [min, max], "
        "McNemar $p$-value range, and number of seed pairs with $p<0.05$.", "tab:rq1sig")


# ---------------------------------------------------------------- RQ2

def rq2(runs: pd.DataFrame, out: Path, tex: Path) -> None:
    test = runs[runs.split == "test"]
    curves = test[test.model != "clip_zeroshot"].groupby(["model", "fraction"]).accuracy.agg(["mean", "std", "count"]).reset_index()
    curves = curves[curves.groupby("model").fraction.transform("nunique") >= 2]
    if curves.empty:
        print("RQ2: need at least two fractions per model, skipped")
        return
    curves.to_csv(out / "tables" / "rq2.csv", index=False)
    f1 = test[test.model != "clip_zeroshot"].groupby(["model", "fraction"]).macro_f1.agg(["mean", "std", "count"]).reset_index()
    f1[f1.model.isin(curves.model)].to_csv(out / "tables" / "rq2_macro_f1.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for m in ordered(curves.model):
        c = curves[curves.model == m].sort_values("fraction")
        x, y, s = c.fraction.values * 100, c["mean"].values * 100, c["std"].fillna(0).values * 100
        ax.fill_between(x, y - s, y + s, color=COLORS[m], alpha=0.15, linewidth=0)
        ax.plot(x, y, color=COLORS[m], marker=MARKERS[m], markersize=5, label=LABELS[m], **line_style(m))
    zs = test[test.model == "clip_zeroshot"]
    if not zs.empty:
        ax.axhline(zs.accuracy.mean() * 100, color=COLORS["clip_zeroshot"], linestyle="--", linewidth=1.2,
                   label=LABELS["clip_zeroshot"])
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"])
    ax.set_xlabel("Training data used (%)")
    ax.set_ylabel("Test accuracy (%)")
    # Legend above the plot: end labels would collide where models finish close together.
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_xlim(0.8, 130)
    save(fig, out / "figures", "rq2_data_efficiency")

    wide = curves.assign(cell=[pm(a, s) for a, s in zip(curves["mean"], curves["std"])]).pivot(index="model", columns="fraction", values="cell")
    wide = wide.loc[ordered(wide.index)]
    wide.columns = [f"{c * 100:g}\\%" for c in wide.columns]
    wide.insert(0, "Model", [LABELS[m] for m in wide.index])
    write_latex(wide.fillna("--"), tex / "rq2.tex", "Test accuracy (\\%) vs. fraction of FERPlus training data.", "tab:rq2")


# ---------------------------------------------------------------- same-architecture control

def pretraining(runs: pd.DataFrame, out: Path, tex: Path) -> None:
    """ResNet-18 from ImageNet weights vs. from random weights, paired by seed (same label subset)."""
    test = runs[(runs.split == "test") & runs.model.isin(["resnet18", "resnet18_scratch"])]
    if test.model.nunique() < 2:
        print("pretraining: no ResNet-18 scratch runs, skipped")
        return
    rows = []
    for (frac, seed), g in test.groupby(["fraction", "seed"]):
        if g.model.nunique() < 2:
            continue
        pre, scr = (g[g.model == m].iloc[0] for m in ("resnet18", "resnet18_scratch"))
        a, b = load_predictions(pre.run_dir), load_predictions(scr.run_dir)
        assert np.array_equal(a["positions"], b["positions"]), "runs must share the same test set"
        y = a["labels"]
        rows.append({"fraction": frac, "seed": seed, "acc_pretrained": pre.accuracy, "acc_scratch": scr.accuracy,
                     "f1_pretrained": pre.macro_f1, "f1_scratch": scr.macro_f1, "gain": pre.accuracy - scr.accuracy,
                     "f1_gain": pre.macro_f1 - scr.macro_f1,
                     "mcnemar_p": mcnemar(y, a["probs"].argmax(1), b["probs"].argmax(1))["p_value"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "pretraining_effect.csv", index=False)
    g = df.groupby("fraction")
    table = pd.DataFrame({
        "Labels": [f"{f * 100:g}\\%" for f in g.groups],
        "ImageNet init.": [pm(x.acc_pretrained.mean(), x.acc_pretrained.std()) for _, x in g],
        "Random init.": [pm(x.acc_scratch.mean(), x.acc_scratch.std()) for _, x in g],
        "Gain (pp)": [f"{x.gain.mean() * 100:+.1f} [{x.gain.min() * 100:+.1f}, {x.gain.max() * 100:+.1f}]" for _, x in g],
        "Macro-F1 gain (pp)": [f"{x.f1_gain.mean() * 100:+.1f}" for _, x in g],
        "Sig.\\ pairs": [f"{int((x.mcnemar_p < 0.05).sum())}/{len(x)}" for _, x in g],
    })
    write_latex(table, tex / "pretraining.tex",
                "Same-architecture control: ResNet-18 at 128\\,px from ImageNet weights vs.\\ from random weights, "
                "same protocol, test accuracy (\\%, mean $\\pm$ std over three seeds). Gain: mean [min, max] over the "
                "three seed pairs, each pair trained on the same label subset; Sig.\\ pairs: McNemar $p<0.05$.",
                "tab:pretrain")


def budget(long_dir: Path, fair_dir: Path, scratch_dir: Path, out: Path, tex: Path) -> None:
    """Seed 0 with the standard budget vs. twice the budget without early stopping (runs_fair_long/)."""
    if not long_dir.exists():
        print(f"budget: no {long_dir}, skipped")
        return
    rows = []
    for frac in ("1", "0.01"):
        for init, std_dir in (("ImageNet", fair_dir), ("Random", scratch_dir)):
            tag = "pretrained" if init == "ImageNet" else "scratch"
            std_m = std_dir / "final" / f"resnet18_frac{frac}_seed0" / "metrics.json"
            long_m = long_dir / f"resnet18_frac{frac}_seed0_{tag}" / "metrics.json"
            if not (std_m.exists() and long_m.exists()):
                continue
            a, b = (json.loads(m.read_text())["test"] for m in (std_m, long_m))
            rows.append({"fraction": float(frac), "init": init, "acc_standard": a["accuracy"], "acc_double": b["accuracy"]})
    if not rows:
        print("budget: no matching runs, skipped")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "budget.csv", index=False)
    table = pd.DataFrame({
        "Labels": [f"{f * 100:g}\\%" for f in df.fraction],
        "Initialisation": df.init.tolist(),
        "Standard budget": [f"{v * 100:.1f}" for v in df.acc_standard],
        "Twice the budget": [f"{v * 100:.1f}" for v in df.acc_double],
        "Change": [f"{(b - a) * 100:+.1f}" for a, b in zip(df.acc_standard, df.acc_double)],
    })
    write_latex(table, tex / "budget.tex",
                "ResNet-18, seed 0: test accuracy (\\%) with the standard budget (30 epochs or 1{,}500 updates, early "
                "stopping) and with twice the budget (60 epochs or 3{,}000 updates, no early stopping); both select the "
                "epoch with the best validation accuracy.", "tab:budget")


# ---------------------------------------------------------------- RQ3

def rq3(runs: pd.DataFrame, data, out: Path, tex: Path) -> None:
    test = runs[(runs.split == "test") & (runs.fraction == 1.0)]
    if test.empty or data is None:
        print("RQ3: needs full-data runs and the FERPlus CSVs, skipped")
        return
    k = len(CLASSES)
    test_pos = data.indices("test")
    human = human_confusion(data.votes[test_pos], data.labels[test_pos], k)
    agreement = data.agreement()

    sims, agree_rows, model_cms = [], [], {}
    for m in ordered(test.model):
        cms = []
        for run_dir in test[test.model == m].run_dir:
            p = load_predictions(run_dir)
            pred = p["probs"].argmax(1)
            cms.append(row_normalize(confusion_matrix(p["labels"], pred, k)))
            # Raw votes include single-vote outliers, so agreement can fall below 0.5.
            bins = (0.0, 0.6, 0.7, 0.8, 0.9, 1.0001)
            for r in accuracy_by_agreement(p["labels"], pred, agreement[p["positions"]], bins):
                agree_rows.append({"model": m, **r})
        model_cms[m] = np.mean(cms, axis=0)
        sims.append({"model": m, **confusion_similarity(model_cms[m], human)})
    sims = pd.DataFrame(sims)
    sims.to_csv(out / "tables" / "rq3_similarity.csv", index=False)
    write_latex(pd.DataFrame({
        "Model": [LABELS[m] for m in sims.model],
        "Spearman $\\rho$": [f"{r:.2f}" for r in sims.spearman_rho],
        "$p$": [f"{p:.2g}" for p in sims.p_value],
    }), tex / "rq3.tex", "Rank correlation between off-diagonal model confusions and human annotator confusions (FERPlus test).", "tab:rq3")

    # Human vs best model confusion heatmaps.
    best = test.groupby("model").accuracy.mean().idxmax()
    short = ["neu", "hap", "sur", "sad", "ang", "dis", "fea", "con"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained")
    for ax, mat, title in [(axes[0], human, "Human annotators (vote share)"), (axes[1], model_cms[best], f"{LABELS[best]} (prediction share)")]:
        im = ax.imshow(mat, cmap=SEQ_CMAP, vmin=0, vmax=1)
        ax.set_xticks(range(k), short, rotation=45)
        ax.set_yticks(range(k), short)
        ax.set_xlabel("Voted / predicted")
        ax.set_title(title)
        ax.grid(False)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{mat[i, j] * 100:.0f}", ha="center", va="center", fontsize=6,
                        color="#ffffff" if mat[i, j] > 0.55 else INK)
    axes[0].set_ylabel("Label")
    # Outline the confusions discussed in the text: sadness->neutral, fear->surprise, contempt->neutral.
    for ax in axes:
        for i, j in [(3, 0), (6, 2), (7, 0)]:
            ax.add_patch(matplotlib.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#d55e00", linewidth=1.8))
    fig.colorbar(im, ax=axes, shrink=0.8, label="Share of row")
    save(fig, out / "figures", "rq3_confusions")

    # How many annotators chose the model's (wrong) answer? Raw votes include single votes,
    # which the majority rule ignores, so "1 vote" is the weakest possible support.
    support = []
    for m in ordered(test.model):
        for run_dir in test[test.model == m].sort_values("seed").run_dir:
            p = load_predictions(run_dir)
            pred = p["probs"].argmax(1)
            wrong = pred != p["labels"]
            votes_for_pred = data.votes[p["positions"][wrong], pred[wrong]]
            support.append({"model": m, "errors": int(wrong.sum()),
                            **{f"votes_{b}": float(f(votes_for_pred).mean()) for b, f in
                               [("0", lambda v: v == 0), ("1", lambda v: v == 1), ("2", lambda v: v == 2), ("3plus", lambda v: v >= 3)]}})
    support = pd.DataFrame(support).groupby("model", sort=False).mean().reset_index()
    support.to_csv(out / "tables" / "rq3_error_support.csv", index=False)
    write_latex(pd.DataFrame({
        "Model": [LABELS[m] for m in support.model],
        "Errors": [f"{e:.0f}" for e in support.errors],
        "0 votes": [f"{v * 100:.0f}" for v in support.votes_0],
        "1 vote": [f"{v * 100:.0f}" for v in support.votes_1],
        "2 votes": [f"{v * 100:.0f}" for v in support.votes_2],
        "$\\geq$3 votes": [f"{v * 100:.0f}" for v in support.votes_3plus],
    }), tex / "rq3_error_support.tex",
        "Misclassified test images by the number of the 10 annotators who chose the model's (wrong) answer "
        "(\\% of errors; mean of three seeds; errors per seed in the second column).", "tab:rq3support")

    # Every seed sees the same test images, so bin sizes are identical across seeds.
    agree = (pd.DataFrame(agree_rows)
             .groupby(["model", "agreement_low", "agreement_high"], as_index=False)
             .agg(accuracy=("accuracy", "mean"), n=("n", "first")))
    agree.to_csv(out / "tables" / "rq3_agreement.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for m in ordered(agree.model):
        a = agree[agree.model == m]
        centers = (a.agreement_low + a.agreement_high) / 2 * 100
        ax.plot(centers, a.accuracy * 100, color=COLORS[m], marker=MARKERS[m], markersize=5, label=LABELS[m], **line_style(m))
    ax.set_xlabel("Annotator agreement on the label (%)")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False)
    save(fig, out / "figures", "rq3_accuracy_by_agreement")


# ---------------------------------------------------------------- RQ4

def rq4(rq4_dir: Path, out: Path, tex: Path) -> None:
    files = sorted(rq4_dir.glob("*_frac1_seed*_*.csv"))
    if not files:
        print("RQ4: no results/rq4/*.csv yet (run fer.explain), skipped")
        return
    frames = []
    for f in files:
        model, _, rest = f.stem.partition("_frac1_seed")
        df = pd.read_csv(f)
        frames.append(df[df.regions_found].assign(model=model, regions=rest.split("_", 1)[1]))
    df = pd.concat(frames)
    regions = ["eyes", "brows", "nose", "mouth"]
    dens = df.groupby(["regions", "model", "label"])[[f"density_{r}" for r in regions]].mean().reset_index()
    dens.to_csv(out / "tables" / "rq4_density.csv", index=False)

    kind = "landmarks" if (dens.regions == "landmarks").any() else "grid"
    d = dens[dens.regions == kind]
    pairs = [("happiness", "mouth"), ("surprise", "eyes"), ("disgust", "nose"), ("contempt", "nose")]
    n_img = df[df.regions == kind].groupby("label").position.nunique()
    write_latex(pd.DataFrame({
        "Emotion $\\to$ region": [f"{c.capitalize()} $\\to$ {r} ({n_img.get(c, 0)})" for c, r in pairs],
        **{LABELS[m]: [f"{d[(d.model == m) & (d.label == c)][f'density_{r}'].iloc[0]:.2f}" for c, r in pairs]
           for m in ordered(d.model)},
    }), tex / "rq4_density.tex",
        f"Grad-CAM density $\\delta$ (heat share / area share; 1 = no preference) for selected emotion--region pairs, "
        f"{kind} regions, seed 0; images per emotion in brackets.", "tab:rq4density")
    models = ordered(d.model)
    region_colors = {"eyes": "#257de0", "brows": "#f47230", "nose": "#00b894", "mouth": "#f2a600"}
    fig, axes = plt.subplots(len(models), 1, figsize=(7.0, 1.9 * len(models)), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    x = np.arange(len(CLASSES))
    width = 0.2
    for ax, m in zip(axes[:, 0], models):
        dm = d[d.model == m].set_index("label").reindex(CLASSES)
        for i, r in enumerate(regions):
            ax.bar(x + (i - 1.5) * width, dm[f"density_{r}"], width * 0.9, color=region_colors[r], label=r)
        ax.axhline(1.0, color=INK_2, linewidth=0.8, linestyle=":")
        ax.set_ylabel(f"{LABELS[m]}\nheat density")
    axes[0, 0].legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    axes[-1, 0].set_xticks(x, CLASSES)
    fig.suptitle(f"Grad-CAM heat density per face region ({kind} regions); dotted 1.0 = proportional to area")
    save(fig, out / "figures", "rq4_region_density")

    # Mean CAM per emotion, one row per model.
    cams = sorted(rq4_dir.glob(f"*_frac1_seed0_{kind}_mean_cams.npz"),
                  key=lambda f: MODELS.index(f.name.split("_frac1_")[0]) if f.name.split("_frac1_")[0] in MODELS else 99)
    if cams:
        fig, axes = plt.subplots(len(cams), len(CLASSES), figsize=(7.0, 1.0 * len(cams) + 0.3), squeeze=False)
        for row, f in enumerate(cams):
            model = f.name.split("_frac1_")[0]
            maps = np.load(f)["cams"]
            for col, cls in enumerate(CLASSES):
                ax = axes[row, col]
                ax.imshow(maps[col], cmap=SEQ_CMAP, vmin=0, vmax=max(maps[col].max(), 1e-6))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if row == 0:
                    ax.set_title(cls, fontsize=7)
                if col == 0:
                    ax.set_ylabel(LABELS.get(model, model), fontsize=7)
        save(fig, out / "figures", "rq4_mean_cams")


# ---------------------------------------------------------------- RQ5

def rq5(runs_dir: Path, out: Path, tex: Path, runs: pd.DataFrame | None = None) -> None:
    ext = load_external(runs_dir)
    if ext.empty:
        print("RQ5: no external_*.json yet (run fer.evaluate / clip_eval --external), skipped")
        return
    ext = ext[(ext.fraction == 1.0) | (ext.model == "clip_zeroshot")]
    g = (ext.groupby(["model", "dataset"])
         .agg(mean=("accuracy", "mean"), std=("accuracy", "std"), f1=("macro_f1", "mean"), n=("n", "first"), seeds=("seed", "nunique"))
         .reset_index())
    g.to_csv(out / "tables" / "rq5.csv", index=False)
    table = pd.DataFrame({"Model": [LABELS[m] for m in ordered(g.model)]})
    if runs is not None and not runs.empty:
        test = runs[(runs.split == "test") & (runs.fraction == 1.0)].groupby("model").accuracy.agg(["mean", "std"])
        table["FERPlus test"] = [pm(test.loc[m, "mean"], test.loc[m, "std"]) if m in test.index else "--" for m in ordered(g.model)]
    short = {"ffer": "FFER", "webcam": "Webcam"}
    for d in sorted(g.dataset.unique()):
        sub = g[g.dataset == d].set_index("model")
        n = int(sub.n.iloc[0])
        table[f"{short.get(d, d.capitalize())} acc."] = [pm(sub.loc[m, "mean"], sub.loc[m, "std"]) if m in sub.index else "--" for m in ordered(g.model)]
        table[f"{short.get(d, d.capitalize())} F1"] = [f"{sub.loc[m, 'f1'] * 100:.1f}" if m in sub.index else "--" for m in ordered(g.model)]
        print(f"RQ5: {d}: {n} images")
    names = {"ffer": "synthetic FFER faces", "webcam": "webcam set"}
    sizes = ", ".join(f"{names.get(d, d)}: {int(g[g.dataset == d].n.iloc[0]):,} images" for d in sorted(g.dataset.unique()))
    write_latex(table, tex / "rq5.tex",
                f"Accuracy and macro-F1 over the classes present (\\%) on data not seen in training ({sizes}), "
                "next to the FERPlus test accuracy; mean of three seeds.", "tab:rq5")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs", type=Path)
    parser.add_argument("--rq4-dir", default="results/rq4", type=Path)
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument("--tex", default="report/tables", type=Path)
    parser.add_argument("--fer2013-csv", default="data/fer2013.csv")
    parser.add_argument("--ferplus-csv", default="data/fer2013new.csv")
    parser.add_argument("--cache", default="data/ferplus_majority.npz")
    parser.add_argument("--fair-dir", default="runs_fair", type=Path, help="for the learning-rate sweep table")
    parser.add_argument("--scratch-dir", default="runs_fair_scratch", type=Path, help="ResNet-18 scratch control (fair protocol)")
    parser.add_argument("--long-dir", default="runs_fair_long", type=Path, help="twice-the-budget check")
    parser.add_argument("--pilot-runs", default="runs", type=Path, help="pilot grid, for the recipe-sensitivity table")
    args = parser.parse_args()
    (args.out / "tables").mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs)
    if not runs.empty:
        # A linear probe on the full training set has no randomness (the seed only picks
        # subsets), so its three "seeds" are identical copies: keep one, or std would read 0.
        dup = (runs.model == "clip_linear") & (runs.fraction == 1.0) & (runs.seed != 0)
        runs = runs[~dup]
    print(f"{runs.run.nunique() if not runs.empty else 0} runs found in {args.runs}")
    data = None
    if Path(args.cache).exists() or Path(args.fer2013_csv).exists():
        data = load_ferplus(args.fer2013_csv, args.ferplus_csv, "majority", args.cache)
    lr_sweep([d for d in (args.fair_dir, args.scratch_dir) if d.exists()], args.out, args.tex)
    if not runs.empty:
        if args.pilot_runs.resolve() != args.runs.resolve():
            recipe_sensitivity(args.pilot_runs, runs, args.out, args.tex)
        rq1(runs, args.out, args.tex)
        rq2(runs, args.out, args.tex)
        pretraining(runs, args.out, args.tex)
        budget(args.long_dir, args.fair_dir, args.scratch_dir, args.out, args.tex)
        rq3(runs, data, args.out, args.tex)
    rq4(args.rq4_dir, args.out, args.tex)
    rq5(args.runs, args.out, args.tex, runs)


if __name__ == "__main__":
    main()
