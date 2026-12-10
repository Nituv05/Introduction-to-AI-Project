"""Turn RAF-DB and JAFFE into ``<out>/<emotion>/<image>`` face-crop folders (RQ5).

    python scripts/prepare_external.py rafdb --src ~/Downloads/basic --out data/external/rafdb
    python scripts/prepare_external.py jaffe --src ~/Downloads/jaffe --out data/external/jaffe

RAF-DB (basic): uses the *test* images listed in EmoLabel/list_patition_label.txt
(labels 1-7) and the aligned 100x100 faces in Image/aligned/ when present.
JAFFE: the expression code is in the file name (e.g. KA.HA1.29.tiff); faces are
cropped with the same Haar detector as the demo.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RAFDB_LABELS = {1: "surprise", 2: "fear", 3: "disgust", 4: "happiness", 5: "sadness", 6: "anger", 7: "neutral"}
JAFFE_CODES = {"AN": "anger", "DI": "disgust", "FE": "fear", "HA": "happiness", "NE": "neutral", "SA": "sadness", "SU": "surprise"}


def prepare_rafdb(src: Path, out: Path) -> int:
    label_file = src / "EmoLabel" / "list_patition_label.txt"
    count = 0
    for line in label_file.read_text().splitlines():
        if not line.strip():
            continue
        name, label = line.split()
        if not name.startswith("test"):
            continue
        stem = Path(name).stem
        aligned = src / "Image" / "aligned" / f"{stem}_aligned.jpg"
        image = aligned if aligned.exists() else src / "Image" / "original" / name
        dest = out / RAFDB_LABELS[int(label)]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(image, dest / image.name)
        count += 1
    return count


def prepare_jaffe(src: Path, out: Path) -> int:
    import cv2

    from fer.face import FaceDetector

    detector = FaceDetector(min_size=60)
    count = 0
    for path in sorted(src.glob("*.tiff")):
        code = path.name.split(".")[1][:2].upper()
        if code not in JAFFE_CODES:
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        crop, _ = detector.largest_crop(gray, margin=0.1)
        if crop is None:
            print(f"no face found in {path.name}, skipped")
            continue
        dest = out / JAFFE_CODES[code]
        dest.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest / f"{path.stem}.png"), crop)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["rafdb", "jaffe"])
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    n = (prepare_rafdb if args.dataset == "rafdb" else prepare_jaffe)(args.src.expanduser(), args.out)
    print(f"{args.dataset}: wrote {n} images to {args.out}")


if __name__ == "__main__":
    main()
