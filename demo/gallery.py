"""Demo on images instead of a webcam: browse faces, see each model's prediction and Grad-CAM.

    # held-out FERPlus test faces (never used for training or model selection), 5 per emotion
    python demo/gallery.py --checkpoints runs_fair/final/vit_small_frac1_seed2/best.pt --ferplus-test 5

    # any folder of emotion sub-folders, e.g. the synthetic FFER set
    python demo/gallery.py --checkpoints ... --images data/external/ffer

    # no window: save a grid of predictions as a PNG (for slides)
    python demo/gallery.py --checkpoints ... --images data/external/ffer --per-class 3 --save-grid results/demo/ffer_gallery.png

Keys (interactive)
    n / space / right   next image          p / left   previous image
    m   switch model    g   toggle Grad-CAM    s   save a screenshot    q / Esc   quit

Faces go through exactly the same preprocessing as training and the webcam demo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import COLORS, LoadedModel, draw_panel  # noqa: E402  (also puts src/ on sys.path)

from fer import CLASSES  # noqa: E402
from fer.train import pick_device  # noqa: E402

VIEW = 420  # displayed face size in pixels


def ferplus_test(cache: str, per_class: int, seed: int):
    """Random held-out test faces: (48x48 PIL image, label, name)."""
    d = np.load(cache)
    rng = np.random.default_rng(seed)
    test = np.flatnonzero(d["split"] == "test")
    items = []
    for k, c in enumerate(CLASSES):
        idx = test[d["labels"][test] == k]
        for i in rng.permutation(idx)[:per_class]:
            items.append((Image.fromarray(d["images"][i]), k, f"FERPlus test #{i}"))
    return items


def image_folder(root: str, per_class: int | None, seed: int):
    from fer.data.folder import load_image_folder

    images, labels, paths = load_image_folder(root)
    rng = np.random.default_rng(seed)
    keep = []
    for k in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == k)
        keep += list(rng.permutation(idx)[:per_class] if per_class else idx)
    return [(images[i], int(labels[i]), Path(paths[i]).name) for i in keep]


def render(item, model: LoadedModel, show_cam: bool) -> tuple[np.ndarray, np.ndarray]:
    """Left: the face (with Grad-CAM if asked), true and predicted label. Returns (view, probs)."""
    face48, label, name = item
    probs, cam = model(face48, with_cam=show_cam)
    face = cv2.resize(np.asarray(face48.convert("L")), (VIEW, VIEW), interpolation=cv2.INTER_CUBIC)
    face = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
    if cam is not None:
        heat = cv2.applyColorMap((cv2.resize(cam, (VIEW, VIEW)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        face = cv2.addWeighted(face, 0.55, heat, 0.45, 0)
    pred = int(np.argmax(probs))
    ok = pred == label
    bar = np.full((70, VIEW, 3), 30, np.uint8)
    cv2.putText(bar, f"true: {CLASSES[label]}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(bar, f"pred: {CLASSES[pred]} {probs[pred]:.0%}", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (90, 220, 90) if ok else (80, 80, 240), 2, cv2.LINE_AA)
    cv2.rectangle(face, (0, 0), (VIEW - 1, VIEW - 1), COLORS[CLASSES[pred]], 4)
    left = np.vstack([face, bar])
    return left, probs


def save_grid(items, model: LoadedModel, out: Path, cols: int) -> None:
    tiles = []
    for item in items:
        left, _ = render(item, model, show_cam=False)
        tiles.append(cv2.resize(left, (left.shape[1] // 2, left.shape[0] // 2), interpolation=cv2.INTER_AREA))
    rows = []
    blank = np.full_like(tiles[0], 255)
    for r in range(0, len(tiles), cols):
        row = tiles[r:r + cols] + [blank] * (cols - len(tiles[r:r + cols]))
        rows.append(np.hstack(row))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    correct = sum(int(np.argmax(model(i[0], with_cam=False)[0]) == i[1]) for i in items)
    print(f"saved {out}: {correct}/{len(items)} correct with {model.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="folder with one sub-folder per emotion")
    src.add_argument("--ferplus-test", type=int, metavar="K", help="K random held-out FERPlus test faces per emotion")
    parser.add_argument("--per-class", type=int, default=None, help="with --images: at most this many images per emotion")
    parser.add_argument("--cache", default="data/ferplus_majority.npz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-grid", default=None, help="write a PNG grid of predictions and exit (no window)")
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = pick_device(args.device)
    models = [LoadedModel(p, device) for p in args.checkpoints]
    items = (ferplus_test(args.cache, args.ferplus_test, args.seed) if args.ferplus_test
             else image_folder(args.images, args.per_class, args.seed))
    print(f"{len(items)} images")
    if args.save_grid:
        save_grid(items, models[0], Path(args.save_grid), args.cols)
        return

    i, current, show_cam = 0, 0, False
    while True:
        left, probs = render(items[i], models[current], show_cam)
        panel = draw_panel(left.shape[0], probs, models[current].name, 0.0, False, show_cam)
        cv2.putText(panel, f"{i + 1}/{len(items)}  n/p:next/prev", (10, left.shape[0] - 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
        view = np.hstack([left, panel])
        cv2.imshow("Facial emotion recognition: gallery", view)
        key = cv2.waitKeyEx(0)
        k = key & 0xFF
        if k in (ord("q"), 27):
            break
        if k in (ord("n"), ord(" ")) or key in (63235, 65363, 2555904):  # right arrow (macOS / Linux / Windows)
            i = (i + 1) % len(items)
        elif k == ord("p") or key in (63234, 65361, 2424832):  # left arrow
            i = (i - 1) % len(items)
        elif k == ord("m"):
            current = (current + 1) % len(models)
        elif k == ord("g"):
            show_cam = not show_cam
        elif k == ord("s"):
            Path("results/demo").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(f"results/demo/gallery_{i}.png", view)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
