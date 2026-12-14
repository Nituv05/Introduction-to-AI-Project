"""Export the demo as one self-contained HTML page (no Python needed to view it).

    python demo/export_html.py \
        --checkpoints runs_fair/final/vit_small_frac1_seed2/best.pt runs_fair/final/vgg_cnn_frac1_seed1/best.pt \
        --images data/external/ffer_faces --per-class 8 --ferplus-test 5 \
        --out results/demo/demo.html

For every face the page shows the original image, the 48x48 grayscale input the
model actually sees, each model's eight probabilities and its Grad-CAM for the
predicted class. The page embeds face images: keep it local (results/demo/ is
git-ignored) and do not publish it.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import LoadedModel  # noqa: E402  (also puts src/ on sys.path)

from fer import CLASSES  # noqa: E402
from fer.train import pick_device  # noqa: E402

SIZE = 224  # pixels of the images embedded in the page


def data_uri(img: np.ndarray | Image.Image, quality: int = 88) -> str:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def cam_overlay(face48: Image.Image, cam: np.ndarray) -> np.ndarray:
    gray = cv2.resize(np.asarray(face48.convert("L")), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap((np.clip(cv2.resize(cam, (SIZE, SIZE)), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 0.5, heat, 0.5, 0)
    return out[..., ::-1]  # BGR -> RGB


def folder_items(root: str, per_class: int, seed: int):
    from fer.data.folder import load_image_folder

    images, labels, paths = load_image_folder(root)
    rng = np.random.default_rng(seed)
    for k in sorted(set(labels.tolist())):
        for i in rng.permutation(np.flatnonzero(labels == k))[:per_class]:
            orig = Image.open(paths[i]).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
            yield images[i], int(labels[i]), orig, Path(paths[i]).name


def ferplus_items(cache: str, per_class: int, seed: int):
    d = np.load(cache)
    rng = np.random.default_rng(seed)
    test = np.flatnonzero(d["split"] == "test")
    for k in range(len(CLASSES)):
        for i in rng.permutation(test[d["labels"][test] == k])[:per_class]:
            face = Image.fromarray(d["images"][i])
            yield face, k, face.resize((SIZE, SIZE), Image.Resampling.BICUBIC), f"test #{i}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--images", default=None, help="emotion-folder dataset (e.g. face crops of FFER)")
    parser.add_argument("--images-name", default="AI-generated faces (FFER)")
    parser.add_argument("--per-class", type=int, default=8)
    parser.add_argument("--ferplus-test", type=int, default=0, metavar="K", help="also K FERPlus test faces per emotion")
    parser.add_argument("--cache", default="data/ferplus_majority.npz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="results/demo/demo.html")
    args = parser.parse_args()

    device = pick_device(args.device)
    models = [LoadedModel(p, device) for p in args.checkpoints]
    sources = []  # real faces first: that is what the model was built for
    if args.ferplus_test:
        sources.append(("Real faces (FERPlus test)", ferplus_items(args.cache, args.ferplus_test, args.seed)))
    if args.images:
        sources.append((args.images_name, folder_items(args.images, args.per_class, args.seed)))

    datasets = []
    for ds_name, items in sources:
        rows = []
        for face48, label, orig, name in items:
            row = {"name": name, "label": label, "orig": data_uri(orig),
                   "input": data_uri(face48.resize((SIZE, SIZE), Image.Resampling.NEAREST)), "models": []}
            for m in models:
                probs, cam = m(face48, with_cam=True)
                row["models"].append({"probs": [round(float(p), 4) for p in probs], "cam": data_uri(cam_overlay(face48, cam))})
            rows.append(row)
        datasets.append({"name": ds_name, "items": rows})
        acc = ", ".join(f"{m.name}: {sum(int(np.argmax(r['models'][j]['probs']) == r['label']) for r in rows)}/{len(rows)}"
                        for j, m in enumerate(models))
        print(f"{ds_name}: {len(rows)} faces; {acc}")

    payload = {"classes": CLASSES, "models": [m.name for m in models], "datasets": datasets}
    template = (Path(__file__).parent / "demo_template.html").read_text()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("/*__DATA__*/null", json.dumps(payload)))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
