"""Run (a shard of) the RQ1 + RQ2 experiment grid; finished runs are skipped.

    python scripts/run_grid.py --dry-run                   # list all runs
    python scripts/run_grid.py --worker 0 --n-workers 5    # this teammate's share

Sharding lets each teammate run part of the grid on their own Kaggle/Colab
account; copy every ``runs/<name>/`` folder back into one ``runs/``
directory before the analysis.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SEEDS = [0, 1, 2]
RQ1_MODELS = ["vgg_cnn", "resnet18", "convnext_tiny", "vit_small"]  # full data
RQ2_MODELS = ["vgg_cnn", "resnet18"]                                # + CLIP probe via fer.clip_eval
RQ2_FRACTIONS = [0.01, 0.05, 0.1, 0.25]                             # 1.0 is already in RQ1
HEAVY_MODELS = ["convnext_tiny", "vit_small"]                       # one seed in --quick mode


def grid(quick: bool = False) -> list[tuple[str, float, int]]:
    """All (model, fraction, seed) runs. ``quick`` keeps 3 seeds for the cheap models
    but runs the two expensive backbones once (36 -> 32 runs, ~30% less GPU time)."""
    runs = [(m, 1.0, s) for m in RQ1_MODELS for s in SEEDS if not (quick and m in HEAVY_MODELS and s != 0)]
    runs += [(m, f, s) for m in RQ2_MODELS for f in RQ2_FRACTIONS for s in SEEDS]
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these models")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quick", action="store_true", help="one seed for ConvNeXt-T and ViT-S")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra overrides for every run")
    args = parser.parse_args()

    runs = [r for r in grid(args.quick) if args.only is None or r[0] in args.only]
    # Round-robin assignment spreads each model's (similarly priced) seeds over different workers.
    mine = runs[args.worker::args.n_workers]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
    for model, fraction, seed in mine:
        name = f"{model}_frac{fraction:g}_seed{seed}"
        if (Path(args.out_dir) / name / "metrics.json").exists():
            print(f"done    {name}")
            continue
        cmd = [sys.executable, "-m", "fer.train", "--config", str(ROOT / "configs" / f"{model}.yaml"),
               "--set", f"train_fraction={fraction}", f"seed={seed}", f"out_dir={args.out_dir}", *args.set]
        print(("would run " if args.dry_run else "run     ") + name)
        if not args.dry_run:
            subprocess.run(cmd, check=True, env=env)
    print(f"worker {args.worker}/{args.n_workers}: {len(mine)} of {len(runs)} runs")


if __name__ == "__main__":
    main()
