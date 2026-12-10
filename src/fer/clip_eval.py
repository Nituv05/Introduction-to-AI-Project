"""CLIP zero-shot and linear-probe baselines (RQ1, RQ2, RQ5).

    python -m fer.clip_eval --config configs/clip.yaml
    python -m fer.clip_eval --config configs/clip.yaml --external rafdb=data/external/rafdb webcam=webcam_set

Image features are computed once per split and cached, so the whole RQ2
grid of linear probes (5 fractions x 3 seeds) takes minutes, not hours.
Outputs use the same run format as fer.train (see fer/results.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from fer import CLASSES
from fer.data.ferplus import load_ferplus
from fer.data.folder import load_image_folder
from fer.data.subsample import stratified_subsample
from fer.metrics import accuracy, summarize
from fer.results import write_run
from fer.train import load_config, pick_device

# Adjective forms read more naturally in prompts than the FERPlus class nouns.
EMOTION_WORDS = ["neutral", "happy", "surprised", "sad", "angry", "disgusted", "fearful", "contemptuous"]
# Prompt ensembling (Radford et al., 2021): average text embeddings over templates.
TEMPLATES = [
    "a photo of a {} face.",
    "a close-up photo of a person looking {}.",
    "a grayscale photo of a {} facial expression.",
    "a face that looks {}.",
]


@torch.no_grad()
def encode_images(model, preprocess, images, device, batch_size: int) -> np.ndarray:
    """L2-normalised CLIP embeddings for a list of PIL images (grayscale is replicated to RGB)."""
    feats = []
    for start in range(0, len(images), batch_size):
        batch = torch.stack([preprocess(img.convert("RGB")) for img in images[start:start + batch_size]])
        f = model.encode_image(batch.to(device)).float()
        feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


@torch.no_grad()
def text_classifier(model, tokenizer, device) -> np.ndarray:
    """(num_classes, dim) zero-shot weights: one averaged prompt embedding per emotion."""
    weights = []
    for word in EMOTION_WORDS:
        tokens = tokenizer([t.format(word) for t in TEMPLATES]).to(device)
        emb = torch.nn.functional.normalize(model.encode_text(tokens).float(), dim=-1).mean(dim=0)
        weights.append(torch.nn.functional.normalize(emb, dim=0).cpu().numpy())
    return np.stack(weights).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_probe(x_train, y_train, x_val, y_val, cs, seed: int) -> tuple[LogisticRegression, float]:
    """Multinomial logistic regression; the L2 strength is chosen on the val split."""
    best, best_acc = None, -1.0
    for c in cs:
        clf = LogisticRegression(C=c, max_iter=3000, random_state=seed)
        clf.fit(x_train, y_train)
        acc = accuracy(y_val, clf.predict(x_val))
        if acc > best_acc:
            best, best_acc = clf, acc
    return best, best_acc


def probe_proba(clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    """Probabilities over all 8 classes, even if a tiny subset missed a class."""
    out = np.zeros((len(x), len(CLASSES)), dtype=np.float32)
    out[:, clf.classes_] = clf.predict_proba(x)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/clip.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--external", nargs="*", default=[], metavar="NAME=DIR",
                        help="also evaluate on emotion-folder datasets (RQ5)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)

    import open_clip

    device = pick_device(cfg.get("device"))
    model, _, preprocess = open_clip.create_model_and_transforms(cfg["clip_model"], pretrained=cfg["clip_pretrained"])
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(cfg["clip_model"])
    tag = f"{cfg['clip_model']}_{cfg['clip_pretrained']}".replace("/", "-")

    data = load_ferplus(cfg["fer2013_csv"], cfg["ferplus_csv"], cfg["label_policy"], cfg.get("cache_path"))
    feats_dir = Path(cfg["features_dir"])
    feats_dir.mkdir(parents=True, exist_ok=True)
    feats, positions = {}, {}
    for split in ("train", "val", "test"):
        positions[split] = data.indices(split)
        path = feats_dir / f"{tag}_{cfg['label_policy']}_{split}.npy"
        if path.exists():
            feats[split] = np.load(path)
        else:
            from PIL import Image
            imgs = [Image.fromarray(data.images[p]) for p in positions[split]]
            feats[split] = encode_images(model, preprocess, imgs, device, cfg["batch_size"])
            np.save(path, feats[split])
        print(f"{split}: {feats[split].shape}")
    labels = {s: data.labels[positions[s]] for s in positions}

    external = {}
    for item in args.external:
        name, _, folder = item.partition("=")
        imgs, ext_labels, _ = load_image_folder(folder)
        external[name] = (encode_images(model, preprocess, imgs, device, cfg["batch_size"]), ext_labels)

    out_root = Path(cfg["out_dir"])
    clip_meta = {"clip_model": cfg["clip_model"], "clip_pretrained": cfg["clip_pretrained"], "n_params": None}

    # Zero-shot: no training images at all (fraction 0).
    text_w = text_classifier(model, tokenizer, device)
    scale = float(model.logit_scale.exp().item())
    zs_dir = out_root / "clip_zeroshot_frac0_seed0"
    metrics = write_run(
        zs_dir,
        {"model": "clip_zeroshot", "train_fraction": 0.0, "seed": 0, "n_train": 0, **clip_meta},
        {s: (softmax(scale * feats[s] @ text_w.T), labels[s], positions[s]) for s in ("val", "test")},
    )
    print(f"zero-shot test accuracy={metrics['test']['accuracy']:.4f}")
    for name, (x, y) in external.items():
        m = summarize(y, (x @ text_w.T).argmax(axis=1), CLASSES)
        (zs_dir / f"external_{name}.json").write_text(json.dumps(m, indent=2))

    # Linear probes on frozen features.
    for fraction in cfg["fractions"]:
        for seed in cfg["seeds"]:
            sub = stratified_subsample(labels["train"], fraction, seed)
            clf, val_acc = fit_probe(feats["train"][sub], labels["train"][sub], feats["val"], labels["val"],
                                     cfg["probe_C"], seed)
            run_dir = out_root / f"clip_linear_frac{fraction:g}_seed{seed}"
            metrics = write_run(
                run_dir,
                {"model": "clip_linear", "train_fraction": fraction, "seed": seed, "n_train": int(len(sub)),
                 "probe_C": clf.C, "best_val": val_acc, **clip_meta},
                {s: (probe_proba(clf, feats[s]), labels[s], positions[s]) for s in ("val", "test")},
            )
            np.savez(run_dir / "probe.npz", coef=clf.coef_, intercept=clf.intercept_, classes=clf.classes_)
            for name, (x, y) in external.items():
                m = summarize(y, probe_proba(clf, x).argmax(axis=1), CLASSES)
                (run_dir / f"external_{name}.json").write_text(json.dumps(m, indent=2))
            print(f"linear probe frac={fraction:g} seed={seed} C={clf.C} test accuracy={metrics['test']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
