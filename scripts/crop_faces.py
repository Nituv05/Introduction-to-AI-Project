"""Crop faces from an emotion-folder dataset exactly as the webcam demo does.

    python scripts/crop_faces.py data/external/ffer data/external/ffer_faces

External images (e.g. the synthetic FFER set: 64x64 portraits with hair and
shoulders) are framed differently from FER2013's tight face crops. The demo
first finds the largest face with the Haar cascade and adds a 10% margin, so we
apply the same step here; images where no face is found are skipped and counted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer.data.folder import IMAGE_SUFFIXES  # noqa: E402
from fer.face import FaceDetector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--upscale", type=int, default=256, help="resize the shorter side to this before detection")
    parser.add_argument("--margin", type=float, default=0.1, help="same margin as demo/app.py")
    args = parser.parse_args()

    detector = FaceDetector()
    total = kept = 0
    for class_dir in sorted(p for p in Path(args.src).iterdir() if p.is_dir()):
        out = Path(args.dst) / class_dir.name
        out.mkdir(parents=True, exist_ok=True)
        n_in = n_out = 0
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            n_in += 1
            img = cv2.imread(str(path))
            if img is None:
                continue
            scale = args.upscale / min(img.shape[:2])
            if scale > 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            crop, _ = detector.largest_crop(img, margin=args.margin)
            if crop is None:
                continue
            cv2.imwrite(str(out / path.name), crop)
            n_out += 1
        print(f"{class_dir.name:10s} {n_out:5d} / {n_in:5d} faces found")
        total += n_in
        kept += n_out
    print(f"total      {kept:5d} / {total:5d} ({kept / max(total, 1):.1%})")


if __name__ == "__main__":
    main()
