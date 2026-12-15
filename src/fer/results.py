"""One on-disk format for every run (trained nets and CLIP alike).

A run directory contains:
    meta.json              model, fraction, seed, n_params, timings, config
    metrics.json           {split: summarize(...)} for val / test
    predictions_<split>.npz  probs (N, C), labels (N,), positions (N,)
    external_<name>.json   optional, from evaluate.py (RQ5)

``load_runs`` flattens all of them into a DataFrame for the analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fer import CLASSES
from fer.metrics import summarize


def model_key(meta: dict) -> str:
    """Name of the configuration a run belongs to: the model name, plus ``_scratch`` for a
    pretrained architecture trained from random weights (the same-architecture control)."""
    name = meta["model"]
    if name != "vgg_cnn" and meta.get("config", {}).get("pretrained") is False:
        return f"{name}_scratch"
    return name


def write_run(out_dir: str | Path, meta: dict, predictions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
    """Save predictions per split and their metrics; returns the metrics dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for split, (probs, labels, positions) in predictions.items():
        np.savez_compressed(out_dir / f"predictions_{split}.npz", probs=probs, labels=labels, positions=positions)
        metrics[split] = summarize(labels, probs.argmax(axis=1), CLASSES)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def load_predictions(run_dir: str | Path, split: str = "test") -> dict[str, np.ndarray]:
    with np.load(Path(run_dir) / f"predictions_{split}.npz") as f:
        return {k: f[k] for k in f.files}


def load_runs(runs_dir: str | Path) -> pd.DataFrame:
    """One row per (run, split) with headline metrics and run metadata."""
    rows = []
    for metrics_path in sorted(Path(runs_dir).glob("*/metrics.json")):
        run_dir = metrics_path.parent
        meta = json.loads((run_dir / "meta.json").read_text())
        for split, m in json.loads(metrics_path.read_text()).items():
            rows.append({
                "run": run_dir.name,
                "run_dir": str(run_dir),
                "model": model_key(meta),
                "fraction": float(meta["train_fraction"]),
                "seed": int(meta["seed"]),
                "n_params": meta.get("n_params"),
                "split": split,
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
            })
    return pd.DataFrame(rows)


def load_external(runs_dir: str | Path) -> pd.DataFrame:
    """One row per (run, external dataset) for RQ5."""
    rows = []
    for path in sorted(Path(runs_dir).glob("*/external_*.json")):
        meta = json.loads((path.parent / "meta.json").read_text())
        m = json.loads(path.read_text())
        rows.append({
            "run": path.parent.name,
            "model": model_key(meta),
            "fraction": float(meta["train_fraction"]),
            "seed": int(meta["seed"]),
            "dataset": path.stem.removeprefix("external_"),
            "n": m["n"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1_present"],
        })
    return pd.DataFrame(rows)
