"""RQ5: does the system hold up outside the FERPlus test set?

Three parts, all with the trained checkpoints (no training):

  speed       time face detection + preprocessing + one forward pass per model
              (seed 0) on this machine's CPU and, if present, Apple MPS / CUDA
  robustness  FERPlus test images under image perturbations
              (fer.robustness.CONDITIONS) for every full-data checkpoint
  tables      turn the CSVs from both into LaTeX tables and a figure

    python scripts/rq5.py speed      --runs runs_paper
    python scripts/rq5.py robustness --runs runs_paper
    python scripts/rq5.py tables

The real webcam set is evaluated separately (scripts/finish_rq5.sh), and its
table comes from analyze.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze as A  # noqa: E402  (also puts src/ on sys.path and sets the figure style)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from fer import CLASSES  # noqa: E402
from fer import robustness as R  # noqa: E402
from fer.data.ferplus import load_ferplus  # noqa: E402
from fer.data.transforms import build_transforms, face_crop_to_fer  # noqa: E402
from fer.evaluate import predict_images  # noqa: E402
from fer.metrics import confusion_matrix, summarize  # noqa: E402
from fer.models.factory import load_checkpoint  # noqa: E402

TRAINED = ["vgg_cnn", "resnet18_scratch", "resnet18", "convnext_tiny", "vit_small"]


DATASET_NAMES = {"ffer": "synthetic faces (FFER)", "webcam": "our webcam set"}


def checkpoints(runs: Path, seeds=(0, 1, 2), models=None) -> list[tuple[str, int, Path]]:
    out = []
    for m in models or TRAINED:
        for s in seeds:
            ckpt = runs / f"{m}_frac1_seed{s}" / "best.pt"
            if ckpt.exists():
                out.append((m, s, ckpt))
            else:
                print(f"missing {ckpt}, skipped")
    return out


def test_images(args) -> tuple[list[Image.Image], np.ndarray]:
    data = load_ferplus(args.fer2013_csv, args.ferplus_csv, "majority", args.cache)
    idx = data.indices("test")
    return [Image.fromarray(data.images[i]) for i in idx], data.labels[idx]


# ---------------------------------------------------------------- speed

def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def speed(args) -> None:
    import cv2

    from fer.face import FaceDetector

    images, _ = test_images(args)
    face = images[0]
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    elif torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    # Face detection on a 640x480 frame holding one upscaled test face (the demo's default camera size).
    frame = np.full((480, 640, 3), 128, np.uint8)
    big = cv2.resize(np.asarray(face), (240, 240), interpolation=cv2.INTER_CUBIC)
    frame[120:360, 200:440] = big[..., None]
    detector = FaceDetector()
    for _ in range(5):
        detector.largest_crop(frame)
    t0 = time.perf_counter()
    n_det = 50
    for _ in range(n_det):
        crop, _ = detector.largest_crop(frame)
    detect_ms = (time.perf_counter() - t0) / n_det * 1000
    print(f"face detection: {detect_ms:.1f} ms/frame (face found: {crop is not None})")

    rows = []
    for m, _, ckpt in checkpoints(args.runs, seeds=(0,)):
        for device in devices:
            model, spec, _ = load_checkpoint(ckpt, device)
            model.eval()
            tf = build_transforms(spec.img_size, spec.in_chans, spec.mean, spec.std, train=False)
            crop_rgb = np.asarray(face.convert("RGB"))

            def step():
                x = tf(face_crop_to_fer(crop_rgb, bgr=False)).unsqueeze(0).to(device)
                with torch.no_grad():
                    p = torch.softmax(model(x).float(), 1)
                _sync(device)
                return p

            for _ in range(args.warmup):
                step()
            t0 = time.perf_counter()
            for _ in range(args.repeats):
                step()
            ms = (time.perf_counter() - t0) / args.repeats * 1000
            rows.append({"model": m, "device": device.type, "img_size": spec.img_size,
                         "n_params": sum(p.numel() for p in model.parameters()),
                         "model_ms": ms, "detect_ms": detect_ms,
                         "fps_end_to_end": 1000 / (ms + detect_ms)})
            print(f"{m:14s} {device.type:4s} {ms:6.1f} ms/face  ~{1000 / (ms + detect_ms):5.1f} fps with detection")
    out = args.out / "rq5"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "speed.csv", index=False)
    meta = {"cpu": _cpu_name(), "torch": torch.__version__}
    (out / "speed_machine.txt").write_text("\n".join(f"{k}: {v}" for k, v in meta.items()) + "\n")
    print(f"wrote {out / 'speed.csv'}  ({meta['cpu']})")


def _cpu_name() -> str:
    import platform
    import subprocess

    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return platform.processor() or platform.machine()


# ---------------------------------------------------------------- robustness

def robustness(args) -> None:
    from fer.train import pick_device

    images, labels = test_images(args)
    device = pick_device(args.device)
    conditions = {c: R.apply(c, images) for c in R.CONDITIONS}
    rows, cms = [], []
    for m, s, ckpt in checkpoints(args.runs, models=args.models):
        model, spec, _ = load_checkpoint(ckpt, device)
        model.eval()
        for c, imgs in conditions.items():
            pred = predict_images(model, spec, imgs, device).argmax(1)
            met = summarize(labels, pred, CLASSES)
            cm = confusion_matrix(labels, pred, len(CLASSES))
            recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
            rows.append({"model": m, "seed": s, "condition": c, "accuracy": met["accuracy"],
                         "macro_f1": met["macro_f1"], **{f"recall_{k}": r for k, r in zip(CLASSES, recall)}})
            print(f"{m:14s} seed{s} {c:13s} acc={met['accuracy']:.4f} f1={met['macro_f1']:.4f}")
    out = args.out / "rq5"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if args.models and (out / "robustness.csv").exists():
        # Only some models were evaluated: keep the stored rows of the others.
        old = pd.read_csv(out / "robustness.csv")
        df = pd.concat([old[~old.model.isin(args.models)], df], ignore_index=True)
    df.to_csv(out / "robustness.csv", index=False)
    # A few examples of each condition (on a mean face, not on any one person) for the slides.
    mean_face = Image.fromarray(np.mean([np.asarray(i, float) for i in images], 0).astype(np.uint8))
    strip = np.hstack([np.asarray(R.apply(c, [mean_face])[0]) for c in R.CONDITIONS])
    Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.Resampling.NEAREST) \
        .save(out / "conditions_strip.png")
    print(f"wrote {out / 'robustness.csv'}")


# ---------------------------------------------------------------- tables and figure

NAMES = {"clean": "Clean", "dark": "Dim light", "bright": "Over-exposed", "low_contrast": "Low contrast",
         "blur": "Blur", "noise": "Gaussian noise", "low_res": "Low resolution (16 px)", "tilt": "Head tilt 25°",
         "cover_eyes": "Eyes covered", "cover_mouth": "Mouth covered"}


def tables(args) -> None:
    out, tex = args.out, args.tex
    rob = out / "rq5" / "robustness.csv"
    if rob.exists():
        df = pd.read_csv(rob)
        g = df.groupby(["model", "condition"]).agg(acc=("accuracy", "mean"), sd=("accuracy", "std"),
                                                    f1=("macro_f1", "mean")).reset_index()
        clean = g[g.condition == "clean"].set_index("model").acc
        g["drop"] = g.apply(lambda r: r.acc - clean[r.model], axis=1)
        g.to_csv(out / "tables" / "rq5_robustness.csv", index=False)
        models = A.ordered(g.model)
        conds = [c for c in R.CONDITIONS if c in set(g.condition)]
        cell = {(r.model, r.condition): r for r in g.itertuples()}
        table = pd.DataFrame({"Condition": [NAMES[c].replace("°", "$^\\circ$") for c in conds]})
        for m in models:
            table[A.LABELS[m]] = [
                f"{cell[m, c].acc * 100:.1f}" if c == "clean" else f"{cell[m, c].acc * 100:.1f} ({cell[m, c].drop * 100:+.1f})"
                for c in conds]
        A.write_latex(table, tex / "rq5_robustness.tex",
                      "Test accuracy (\\%) under image perturbations, mean of three seeds; "
                      "in brackets the change from clean images.", "tab:rq5robust")

        # Recall of the emotions whose cues Grad-CAM located (RQ4) when that region is covered.
        rec = df.groupby(["model", "condition"])[[f"recall_{k}" for k in CLASSES]].mean().reset_index()
        rec.to_csv(out / "tables" / "rq5_occlusion_recall.csv", index=False)
        occ = pd.DataFrame({"Emotion": ["Happiness", "Surprise", "Disgust", "Fear"]})
        for m in models:
            r = rec[rec.model == m].set_index("condition")
            occ[A.LABELS[m]] = [
                " / ".join(f"{r.loc[c, f'recall_{k}'] * 100:.0f}" for c in ("clean", "cover_eyes", "cover_mouth"))
                for k in ("happiness", "surprise", "disgust", "fear")]
        A.write_latex(occ, tex / "rq5_occlusion.tex",
                      "Recall (\\%) on clean images / eyes covered / mouth covered, mean of three seeds.",
                      "tab:rq5occ")

        fig, ax = A.plt.subplots(figsize=(6.6, 3.0), layout="constrained")
        others = [c for c in conds if c != "clean"]
        y = np.arange(len(others))
        for k, m in enumerate(models):
            vals = [cell[m, c].drop * 100 for c in others]
            ax.scatter(vals, y + (k - (len(models) - 1) / 2) * 0.14, edgecolors=A.COLORS[m], marker=A.MARKERS[m],
                       facecolors="white" if m in A.SCRATCH_CONTROL else A.COLORS[m], s=22, label=A.LABELS[m], zorder=3)
        ax.axvline(0, color=A.AXIS, lw=1)
        ax.set_yticks(y, [NAMES[c] for c in others])
        ax.invert_yaxis()
        ax.set_xlabel("Change in test accuracy vs. clean images (points)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncols=4)
        A.save(fig, out / "figures", "rq5_robustness")

    spd = out / "rq5" / "speed.csv"
    if spd.exists():
        s = pd.read_csv(spd)
        s.to_csv(out / "tables" / "rq5_speed.csv", index=False)
        devs = list(dict.fromkeys(s.device))
        table = pd.DataFrame({"Model": [A.LABELS[m] for m in A.ordered(s.model)]})
        table["Input"] = [f"{int(s[s.model == m].img_size.iloc[0])} px" for m in A.ordered(s.model)]
        for d in devs:
            sub = s[s.device == d].set_index("model")
            table[f"{d.upper()} ms"] = [f"{sub.loc[m, 'model_ms']:.1f}" for m in A.ordered(s.model)]
            table[f"{d.upper()} fps"] = [f"{sub.loc[m, 'fps_end_to_end']:.0f}" for m in A.ordered(s.model)]
        machine = (out / "rq5" / "speed_machine.txt").read_text().splitlines()[0].removeprefix("cpu: ")
        A.write_latex(table, tex / "rq5_speed.tex",
                      f"Time per face (model only, batch 1; mean of 100 runs after 20 warm-up runs) and estimated frames per "
                      f"second, $1000/(t_{{\\mathrm{{detect}}}}+t_{{\\mathrm{{model}}}})$ with face detection "
                      f"{s.detect_ms.iloc[0]:.1f} ms per 640$\\times$480 frame, on a laptop ({machine}); "
                      "camera capture, drawing and Grad-CAM are not included.",
                      "tab:rq5speed")
    external(args)


def external(args) -> None:
    """Per-emotion recall and prediction share on external datasets (fer.evaluate --external)."""
    import json

    rows = []
    for f in sorted(args.runs.glob("*_frac1_seed*/external_*.json")):
        model, seed = f.parent.name.split("_frac1_seed")
        cm = np.asarray(json.loads(f.read_text())["confusion_matrix"], dtype=float)
        dataset = f.stem.removeprefix("external_")
        for k, c in enumerate(CLASSES):
            if cm[k].sum() == 0:
                continue
            rows.append({"model": model, "seed": int(seed), "dataset": dataset, "emotion": c,
                         "recall": cm[k, k] / cm[k].sum(), "pred_share": cm[:, k].sum() / cm.sum(),
                         "true_share": cm[k].sum() / cm.sum(), "to_neutral": cm[k, 0] / cm[k].sum()})
    if not rows:
        return
    df = pd.DataFrame(rows)
    g = df.groupby(["dataset", "model", "emotion"]).mean(numeric_only=True).reset_index()
    g.to_csv(args.out / "tables" / "rq5_external_per_class.csv", index=False)
    for d in sorted(g.dataset.unique()):
        sub = g[g.dataset == d]
        emos = [c for c in CLASSES if c in set(sub.emotion)]
        table = pd.DataFrame({"Emotion": [c.capitalize() for c in emos]})
        for m in A.ordered(sub.model):
            r = sub[sub.model == m].set_index("emotion")
            table[A.LABELS[m]] = [f"{r.loc[c, 'recall'] * 100:.0f}" for c in emos]
        vit = sub[sub.model == "vit_small"].set_index("emotion") if "vit_small" in set(sub.model) else None
        if vit is not None:
            table[r"ViT $\to$ neutral"] = ["--" if c == "neutral" else f"{vit.loc[c, 'to_neutral'] * 100:.0f}" for c in emos]
        A.write_latex(table, args.tex / f"rq5_{d}_per_class.tex",
                      f"Recall (\%) per emotion on {DATASET_NAMES.get(d, d)}, mean of three seeds; last column: "
                      "share of images ViT-S/16 predicts as neutral.", f"tab:rq5{d}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["speed", "robustness", "tables"])
    parser.add_argument("--runs", default="runs_paper", type=Path)
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument("--tex", default="report/tables", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--models", nargs="+", default=None, choices=TRAINED,
                        help="robustness: evaluate only these models and keep the other rows of robustness.csv")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--fer2013-csv", default="data/fer2013.csv")
    parser.add_argument("--ferplus-csv", default="data/fer2013new.csv")
    parser.add_argument("--cache", default="data/ferplus_majority.npz")
    args = parser.parse_args()
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    {"speed": speed, "robustness": robustness, "tables": tables}[args.part](args)


if __name__ == "__main__":
    main()
