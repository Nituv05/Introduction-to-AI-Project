"""Real-time webcam emotion recognition demo.

    python demo/app.py --checkpoints runs/vgg_cnn_frac1_seed0/best.pt runs/resnet18_frac1_seed0/best.pt

Keys
    m       switch to the next model (compare scratch CNN vs. transfer model live)
    g       toggle the Grad-CAM overlay (where the model looks, RQ4)
    c       toggle capture mode; then 0-7 saves the current face crop as that
            emotion into --capture-dir (builds the webcam test set for RQ5)
    s       save a screenshot
    q / Esc quit

Faces go through exactly the same preprocessing as training
(fer.data.transforms), which matters more for live accuracy than the model.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fer import CLASSES  # noqa: E402
from fer.data.transforms import build_transforms, face_crop_to_fer  # noqa: E402
from fer.explain import gradcam_for  # noqa: E402
from fer.face import FaceDetector  # noqa: E402
from fer.models.factory import load_checkpoint  # noqa: E402
from fer.train import pick_device  # noqa: E402

PANEL_W = 300
COLORS = {  # BGR, one fixed colour per emotion so bars are easy to follow
    "neutral": (180, 180, 180), "happiness": (60, 200, 255), "surprise": (255, 200, 60),
    "sadness": (200, 120, 40), "anger": (60, 60, 230), "disgust": (60, 160, 60),
    "fear": (200, 80, 200), "contempt": (100, 140, 200),
}


class LoadedModel:
    def __init__(self, path: str, device: torch.device):
        self.model, self.spec, cfg = load_checkpoint(path, device)
        self.name = f"{cfg['model']} (seed {cfg['seed']})"
        self.transform = build_transforms(self.spec.img_size, self.spec.in_chans, self.spec.mean, self.spec.std, train=False)
        self.cam = gradcam_for(cfg["model"], self.model)
        self.device = device

    def __call__(self, face48, with_cam: bool):
        x = self.transform(face48).unsqueeze(0).to(self.device)
        if with_cam:
            cams, probs = self.cam(x)
            return probs[0], cams[0]
        with torch.no_grad():
            return torch.softmax(self.model(x).float(), dim=1)[0].cpu().numpy(), None


def draw_panel(frame_h: int, probs: np.ndarray | None, model_name: str, fps: float, capture: bool, show_cam: bool):
    panel = np.full((frame_h, PANEL_W, 3), 30, dtype=np.uint8)
    cv2.putText(panel, model_name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    status = f"{fps:4.1f} fps" + ("  CAM" if show_cam else "") + ("  CAPTURE" if capture else "")
    cv2.putText(panel, status, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 255, 160), 1, cv2.LINE_AA)
    for i, name in enumerate(CLASSES):
        y = 90 + i * 34
        p = 0.0 if probs is None else float(probs[i])
        label = f"{i} {name}" if capture else name
        cv2.putText(panel, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (10, y + 6), (10 + int(p * (PANEL_W - 70)), y + 18), COLORS[name], -1)
        cv2.putText(panel, f"{p:.0%}", (PANEL_W - 55, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(panel, "m:model g:cam c:capture q:quit", (10, frame_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", default=None, help="play a video file instead of the webcam (backup for live demos)")
    parser.add_argument("--margin", type=float, default=0.1, help="extra border around the detected face")
    parser.add_argument("--smooth", type=int, default=5, help="average probabilities over this many frames")
    parser.add_argument("--capture-dir", default="webcam_set")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = pick_device(args.device)
    models = [LoadedModel(p, device) for p in args.checkpoints]
    detector = FaceDetector()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("could not open the camera/video; on macOS allow camera access for your terminal")

    current, show_cam, capture = 0, False, False
    history = collections.deque(maxlen=max(1, args.smooth))
    fps, last = 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.video:
            frame = cv2.flip(frame, 1)  # mirror view feels natural on a webcam
        crop, box = detector.largest_crop(frame, margin=args.margin)
        probs = None
        if crop is not None and crop.size:
            face48 = face_crop_to_fer(crop, bgr=True)
            p, cam = models[current](face48, with_cam=show_cam)
            history.append(p)
            probs = np.mean(history, axis=0)
            x, y, w, h = box
            if cam is not None:
                heat = cv2.applyColorMap((cv2.resize(cam, (w, h)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
                frame[y:y + h, x:x + w] = cv2.addWeighted(frame[y:y + h, x:x + w], 0.55, heat, 0.45, 0)
            top = int(probs.argmax())
            cv2.rectangle(frame, (x, y), (x + w, y + h), COLORS[CLASSES[top]], 2)
            cv2.putText(frame, f"{CLASSES[top]} {probs[top]:.0%}", (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[CLASSES[top]], 2, cv2.LINE_AA)
        else:
            history.clear()

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        view = np.hstack([frame, draw_panel(frame.shape[0], probs, models[current].name, fps, capture, show_cam)])
        cv2.imshow("Facial emotion recognition", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            current = (current + 1) % len(models)
            history.clear()
        elif key == ord("g"):
            show_cam = not show_cam
        elif key == ord("c"):
            capture = not capture
        elif key == ord("s"):
            Path("results").mkdir(exist_ok=True)
            cv2.imwrite(f"results/demo_{int(now)}.png", view)
        elif capture and ord("0") <= key <= ord("7") and crop is not None:
            out = Path(args.capture_dir) / CLASSES[key - ord("0")]
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{int(now * 1000)}.png"), crop)  # raw colour crop; evaluation re-applies the FER transform
            print(f"saved {CLASSES[key - ord('0')]} ({len(list(out.glob('*.png')))} images)")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
