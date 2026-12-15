"""Fair training protocol: one recipe for every model, learning rate tuned on validation.

Every trained model gets the same budget (30 epochs, batch 64, same augmentation, dropout,
weight decay, label smoothing, early stopping). The only per-model choice is the learning
rate, picked from the same grid (configs/fair/base.yaml: lr_grid) on the *validation* split:

  1. sweep:  train seed 0 once per learning rate in the grid;
  2. select: keep the learning rate with the best validation accuracy;
  3. final:  train seeds 1 and 2 at that learning rate (seed 0 is reused from the sweep);
  4. rq2 (--rq2): data-efficiency subsets (1/5/10/25%) x 3 seeds at the selected learning rate.

The test split is never used for any choice. Finished runs are skipped, so re-running resumes.

    # Kaggle session A: python scripts/run_fair.py --models vgg_cnn resnet18 --rq2 --set fer2013_csv=...
    # Kaggle session B: python scripts/run_fair.py --models convnext_tiny --set fer2013_csv=...
    # Kaggle session C: python scripts/run_fair.py --models vit_small --set fer2013_csv=...
    # Locally, after unzipping all three sessions into one runs_fair/:
    python scripts/run_fair.py --assemble runs_paper --main-runs runs
    python scripts/analyze.py --runs runs_paper

Layout
    runs_fair/sweep/<model>_frac1_seed0_lr<lr>/   one run per learning rate (metrics only)
    runs_fair/selected_<model>.json               chosen learning rate and the sweep's val accuracies
    runs_fair/final/<model>_frac<f>_seed<s>/      runs the paper reports
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fer.train import load_config  # noqa: E402

MODELS = ["vgg_cnn", "resnet18", "convnext_tiny", "vit_small"]
FINAL_SEEDS = [0, 1, 2]
RQ2_MODELS = ["vgg_cnn", "resnet18"]
RQ2_FRACTIONS = [0.01, 0.05, 0.1, 0.25]


def train(model: str, overrides: list[str], dry_run: bool) -> None:
    cmd = [sys.executable, "-m", "fer.train", "--config", str(ROOT / "configs" / "fair" / f"{model}.yaml"), "--set", *overrides]
    if dry_run:
        print("  would run:", model, " ".join(o for o in overrides if o.split("=")[0] in {"lr", "seed", "train_fraction"}))
        return
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
    subprocess.run(cmd, check=True, env=env)


def out_dir(model: str, extra: list[str]) -> tuple[dict, Path]:
    cfg = load_config(ROOT / "configs" / "fair" / f"{model}.yaml", extra)
    return cfg, Path(cfg["out_dir"])


def run_model(model: str, extra: list[str], dry_run: bool) -> None:
    cfg, out = out_dir(model, extra)
    sweep_dir, final_dir = out / "sweep", out / "final"

    # 1. sweep at seed 0
    val_acc = {}
    for lr in cfg["lr_grid"]:
        tag = f"lr{lr:g}"
        run = sweep_dir / f"{model}_frac1_seed0_{tag}"
        if not (run / "metrics.json").exists():
            print(f"[{model}] sweep lr={lr:g}", flush=True)
            train(model, [*extra, f"lr={lr:.1e}", "seed=0", f"out_dir={sweep_dir}", f"tag={tag}"], dry_run)
        if (run / "meta.json").exists():
            val_acc[lr] = json.loads((run / "meta.json").read_text())["best_val"]
    if len(val_acc) < len(cfg["lr_grid"]):
        if dry_run:
            for seed in FINAL_SEEDS[1:]:
                print(f"  would run: {model} seed={seed} at the selected lr")
        return

    # 2. select on validation accuracy only
    best_lr = max(val_acc, key=val_acc.get)
    selection = {"model": model, "lr": best_lr, "val_accuracy": val_acc[best_lr],
                 "sweep_val_accuracy": {f"{lr:g}": acc for lr, acc in val_acc.items()}}
    (out / f"selected_{model}.json").write_text(json.dumps(selection, indent=2))
    print(f"[{model}] selected lr={best_lr:g}; val accuracy " + ", ".join(f"{lr:g}: {a:.4f}" for lr, a in val_acc.items()), flush=True)

    # 3. final seeds at the selected learning rate. Seed 0 is the selected sweep run; once it
    # is copied, no sweep checkpoint is needed (metrics.json stays, so nothing is retrained).
    final_dir.mkdir(parents=True, exist_ok=True)
    seed0 = final_dir / f"{model}_frac1_seed0"
    if not seed0.exists():
        shutil.copytree(sweep_dir / f"{model}_frac1_seed0_lr{best_lr:g}", seed0)
    for ckpt in sweep_dir.glob(f"{model}_frac1_seed0_lr*/best.pt"):
        ckpt.unlink()
    for seed in FINAL_SEEDS[1:]:
        if not (final_dir / f"{model}_frac1_seed{seed}" / "metrics.json").exists():
            print(f"[{model}] final seed={seed} lr={best_lr:g}", flush=True)
            train(model, [*extra, f"lr={best_lr:.1e}", f"seed={seed}", f"out_dir={final_dir}", "tag=null"], dry_run)


def run_rq2(model: str, extra: list[str], dry_run: bool) -> None:
    """Data-efficiency subsets with the same recipe and the learning rate selected on full data."""
    _, out = out_dir(model, extra)
    selected = out / f"selected_{model}.json"
    if not selected.exists():
        if dry_run:
            print(f"  would run: {model} {len(RQ2_FRACTIONS) * len(FINAL_SEEDS)} RQ2 subset runs at the selected lr")
            return
        raise SystemExit(f"{selected} is missing: run the sweep for {model} first")
    lr = json.loads(selected.read_text())["lr"]
    for fraction in RQ2_FRACTIONS:
        for seed in FINAL_SEEDS:
            if not (out / "final" / f"{model}_frac{fraction:g}_seed{seed}" / "metrics.json").exists():
                print(f"[{model}] rq2 fraction={fraction:g} seed={seed} lr={lr:g}", flush=True)
                train(model, [*extra, f"lr={lr:.1e}", f"train_fraction={fraction}", f"seed={seed}",
                              f"out_dir={out / 'final'}", "tag=null", "keep_checkpoint=false"], dry_run)


def assemble(target: Path, main_runs: Path, fair_dir: Path, extra_dirs: list[Path] = ()) -> None:
    """Symlink the runs the paper uses into one directory for scripts/analyze.py: every
    fair-protocol run, plus main-grid runs of models the fair protocol did not train (CLIP)."""
    finals = sorted((fair_dir / "final").glob("*/metrics.json"))
    if not finals:
        raise SystemExit(f"no finished runs in {fair_dir / 'final'}")
    fair_models = {p.parent.name.split("_frac")[0] for p in finals}
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    runs = [p.parent for p in finals]
    runs += [r for r in sorted(main_runs.iterdir())
             if r.name.split("_frac")[0] not in fair_models and (r / "metrics.json").exists()]
    for run in runs:
        (target / run.name).symlink_to(run.resolve(), target_is_directory=True)
    print(f"{target}: {len(runs)} runs; trained models from the fair protocol: {sorted(fair_models)}")
    # Extra fair-protocol directories (the ResNet-18 scratch control): link each run under the
    # name of its configuration, e.g. resnet18_scratch_frac1_seed0, so it never shadows a main run.
    from fer.results import model_key
    for extra in extra_dirs:
        extra_runs = sorted(p.parent for p in (extra / "final").glob("*/metrics.json"))
        for run in extra_runs:
            meta = json.loads((run / "meta.json").read_text())
            name = model_key(meta) + run.name[len(meta["model"]):]
            (target / name).symlink_to(run.resolve(), target_is_directory=True)
        print(f"{target}: + {len(extra_runs)} runs from {extra}")
    missing = [m for m in MODELS if m not in fair_models]
    if missing:
        print(f"  WARNING: no fair-protocol runs yet for {missing}: they are left out of the analysis")
    no_rq2 = [m for m in RQ2_MODELS if m in fair_models and not any("_frac1_" not in p.parent.name
                                                                    for p in finals if p.parent.name.startswith(m))]
    if no_rq2:
        print(f"  WARNING: no RQ2 subsets for {no_rq2}: run session A with --rq2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--rq2", action="store_true", help=f"also run the RQ2 subsets for {RQ2_MODELS}")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every run (data paths)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--assemble", type=Path, default=None, metavar="DIR", help="build the paper's run directory and exit")
    parser.add_argument("--main-runs", type=Path, default=Path("runs"))
    parser.add_argument("--fair-dir", type=Path, default=Path("runs_fair"))
    parser.add_argument("--extra-fair-dirs", type=Path, nargs="*", default=[],
                        help="more fair-protocol directories for --assemble, e.g. runs_fair_scratch")
    args = parser.parse_args()

    if args.assemble:
        assemble(args.assemble, args.main_runs, args.fair_dir, args.extra_fair_dirs)
        return
    # Full-data runs first: if the session runs out of time, RQ1 is complete and only RQ2 is cut.
    for model in args.models:
        run_model(model, args.set, args.dry_run)
    if args.rq2:
        for model in [m for m in RQ2_MODELS if m in args.models]:
            run_rq2(model, args.set, args.dry_run)


if __name__ == "__main__":
    main()
