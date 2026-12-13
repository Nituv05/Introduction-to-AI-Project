"""Train one model on FERPlus and save predictions for analysis.

    python -m fer.train --config configs/resnet18.yaml --set seed=1 train_fraction=0.1

Every model shares the protocol in configs/base.yaml (AdamW, warmup + cosine
LR, the same augmentation, model selection on the validation split), so
RQ1/RQ2 compare models rather than training recipes.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from fer import CLASSES
from fer.data.datasets import FERPlusDataset
from fer.data.ferplus import load_ferplus
from fer.data.subsample import stratified_subsample
from fer.data.transforms import build_transforms
from fer.metrics import accuracy, macro_f1
from fer.models.factory import build_model, count_parameters, load_checkpoint, save_checkpoint
from fer.results import write_run


def load_config(path: str | Path, overrides: list[str] | tuple[str, ...] = ()) -> dict:
    """``base.yaml`` (next to the file) <- the file <- ``key=value`` overrides."""
    path = Path(path)
    cfg: dict = {}
    base = path.parent / "base.yaml"
    if base.exists() and base.resolve() != path.resolve():
        cfg.update(yaml.safe_load(base.read_text()) or {})
    cfg.update(yaml.safe_load(path.read_text()) or {})
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        cfg[key.strip()] = yaml.safe_load(value)
    return cfg


def run_name(cfg: dict) -> str:
    name = f"{cfg['model']}_frac{cfg['train_fraction']:g}_seed{cfg['seed']}"
    return f"{name}_{cfg['tag']}" if cfg.get("tag") else name


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    """Softmax probabilities, labels and dataset positions for every sample."""
    model.eval()
    probs, labels, positions = [], [], []
    for x, y, pos in loader:
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
        positions.append(pos.numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(positions)


def warmup_cosine(total_steps: int, warmup_steps: int):
    """LR multiplier: linear warmup, then cosine decay to 0."""
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return factor


def train(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    device = pick_device(cfg.get("device"))
    if device.type == "cuda":
        # Memory stats need an initialized CUDA runtime and the cap requires an indexed device.
        torch.cuda.init()
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        # Shared GPUs: cap this process (max_gpu_gb) so it fails with an OOM error instead of
        # taking memory other users need. The peak actually used is logged in meta.json.
        torch.cuda.reset_peak_memory_stats(device)
        if cfg.get("max_gpu_gb"):
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, cfg["max_gpu_gb"] * 2**30 / total), device)
    out_dir = Path(cfg["out_dir"]) / run_name(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    data = load_ferplus(cfg["fer2013_csv"], cfg["ferplus_csv"], cfg["label_policy"], cfg.get("cache_path"))
    train_pos = data.indices("train")
    train_pos = train_pos[stratified_subsample(data.labels[train_pos], cfg["train_fraction"], cfg["seed"])]

    model, spec = build_model(cfg["model"], cfg["num_classes"], cfg["pretrained"], cfg["drop_rate"], cfg.get("img_size"))
    model.to(device)
    n_params = count_parameters(model)
    print(f"[{run_name(cfg)}] device={device} train={len(train_pos)} params={n_params / 1e6:.2f}M input={spec.img_size}px")

    tf_train = build_transforms(spec.img_size, spec.in_chans, spec.mean, spec.std, train=True)
    tf_eval = build_transforms(spec.img_size, spec.in_chans, spec.mean, spec.std, train=False)
    loader_kw = dict(
        batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda", persistent_workers=cfg["num_workers"] > 0,
    )
    train_loader = DataLoader(
        FERPlusDataset(data, train_pos, tf_train), shuffle=True,
        drop_last=len(train_pos) > cfg["batch_size"], **loader_kw,
    )
    eval_loaders = {
        split: DataLoader(FERPlusDataset(data, data.indices(split), tf_eval), shuffle=False, **loader_kw)
        for split in ("val", "test")
    }

    # Small subsets (RQ2) would otherwise get only a handful of updates: guarantee
    # a minimum number of optimisation steps, and evaluate about `epochs` times in total.
    steps_per_epoch = len(train_loader)
    epochs = max(cfg["epochs"], math.ceil(cfg["min_steps"] / steps_per_epoch))
    eval_every = max(1, round(epochs / cfg["epochs"]))
    total_steps = epochs * steps_per_epoch

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(total_steps, max(1, int(cfg["warmup_frac"] * total_steps)))
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score, bad_evals, history = -math.inf, 0, []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)

        if epoch % eval_every and epoch != epochs:
            continue
        probs, labels, _ = predict(model, eval_loaders["val"], device)
        preds = probs.argmax(axis=1)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(seen, 1),
            "val_accuracy": accuracy(labels, preds),
            "val_macro_f1": macro_f1(labels, preds, len(CLASSES)),
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_s": time.time() - started,
        }
        history.append(row)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

        score = row[f"val_{cfg['select_metric']}"]
        if score > best_score:
            best_score, bad_evals = score, 0
            save_checkpoint(out_dir / "best.pt", model, cfg["model"], spec, cfg)
        else:
            bad_evals += 1
            if cfg["patience"] and bad_evals >= cfg["patience"]:
                print(f"early stop: no val improvement in {bad_evals} evaluations")
                break
    train_seconds = time.time() - started

    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    model, _, _ = load_checkpoint(out_dir / "best.pt", device)
    predictions = {split: predict(model, loader, device) for split, loader in eval_loaders.items()}
    meta = {
        "model": cfg["model"], "train_fraction": cfg["train_fraction"], "seed": cfg["seed"],
        "n_params": n_params, "n_train": int(len(train_pos)), "img_size": spec.img_size,
        "epochs_run": history[-1]["epoch"], "best_val": best_score, "train_seconds": train_seconds,
        "device": str(device), "config": cfg,
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None,
    }
    metrics = write_run(out_dir, meta, predictions)
    if not cfg.get("keep_checkpoint", True):
        (out_dir / "best.pt").unlink()
    peak = f" peak_gpu={meta['peak_gpu_gb']}GB" if meta["peak_gpu_gb"] is not None else ""
    print(f"[{run_name(cfg)}] test accuracy={metrics['test']['accuracy']:.4f} macro_f1={metrics['test']['macro_f1']:.4f}{peak}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file, e.g. configs/resnet18.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config entries")
    args = parser.parse_args()
    train(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
