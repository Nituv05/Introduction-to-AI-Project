"""Grad-CAM and "where does the model look?" statistics (RQ4).

    python -m fer.explain --run runs/resnet18_frac1_seed0 --per-class 150

For each test image we compute Grad-CAM for the *true* class and measure
which share of the heat falls in the eyes, brows, nose and mouth. Regions
come from MediaPipe Face Mesh landmarks (``--regions landmarks``) or, as a
robustness check, from a fixed grid on the roughly centred FER2013 crop
(``--regions grid``). Because regions differ in size, we also report
*density* = heat share / area share (1.0 = no preference for that region).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

from fer import CLASSES
from fer.data.ferplus import load_ferplus
from fer.data.transforms import FER_SIZE, build_transforms
from fer.models.factory import load_checkpoint
from fer.train import pick_device

REGIONS = ["eyes", "brows", "nose", "mouth"]


# ---------------------------------------------------------------- Grad-CAM

class GradCAM:
    """Minimal Grad-CAM (Selvaraju et al., 2017) using hooks on one layer.

    ``reshape`` converts token outputs (ViT) to a (B, C, h, w) map.
    """

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module, reshape=None):
        self.model, self.reshape = model, reshape
        self.activations = self.gradients = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:  # plain no_grad inference (e.g. the demo with CAM off) must still work
            output.register_hook(lambda grad: setattr(self, "gradients", grad))

    def __call__(self, x: torch.Tensor, target: torch.Tensor | None = None):
        """Return (cams in [0, 1] of shape (B, H, W) at input resolution, softmax probs)."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = logits.argmax(dim=1)
            logits.gather(1, target.view(-1, 1)).sum().backward()
        acts, grads = self.activations.detach(), self.gradients.detach()
        if self.reshape is not None:
            acts, grads = self.reshape(acts), self.reshape(grads)
        weights = grads.mean(dim=(2, 3), keepdim=True)            # channel importance
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (B, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).max(dim=1).values.clamp_min(1e-8).view(-1, 1, 1)
        return cam.cpu().numpy(), torch.softmax(logits.detach().float(), dim=1).cpu().numpy()

    def close(self) -> None:
        self._handle.remove()


def gradcam_for(model_name: str, model: torch.nn.Module, layer: str = "mid") -> GradCAM:
    """Pick the Grad-CAM layer of each architecture.

    ``layer="last"`` is the classic choice (last spatial layer), but for the CNNs it is only
    6x6 (scratch CNN) or 4x4 (ResNet-18, ConvNeXt-T) on FER-sized faces: too coarse to tell
    the eyes from the nose. ``layer="mid"`` (default) takes the stage before, giving
    12x12 / 7-8x7-8 maps, closer to ViT-S/16's 14x14 token grid, so region statistics are
    comparable across models.
    """
    if layer not in ("mid", "last"):
        raise ValueError(f"layer must be 'mid' or 'last', not {layer!r}")
    last = layer == "last"
    if model_name == "vgg_cnn":
        # features[-2]: last ReLU before the final pool (6x6); features[19]: end of block 3 (12x12)
        return GradCAM(model, model.features[-2] if last else model.features[19])
    if model_name == "resnet18":
        return GradCAM(model, model.layer4[-1] if last else model.layer3[-1])
    if model_name == "convnext_tiny":
        return GradCAM(model, model.stages[-1] if last else model.stages[-2])
    if model_name == "vit_small":
        n_prefix = getattr(model, "num_prefix_tokens", 1)

        def tokens_to_map(t: torch.Tensor) -> torch.Tensor:
            t = t[:, n_prefix:]
            side = int(round(t.shape[1] ** 0.5))
            return t.reshape(t.shape[0], side, side, t.shape[2]).permute(0, 3, 1, 2)

        return GradCAM(model, model.blocks[-1].norm1, reshape=tokens_to_map)
    raise ValueError(f"no Grad-CAM layer known for {model_name!r}")


# ---------------------------------------------------------------- face regions

# MediaPipe Face Mesh landmark indices (468-point topology).
LANDMARKS = {
    "eyes": [[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
             [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]],
    "brows": [[46, 53, 52, 65, 55, 70, 63, 105, 66, 107],
              [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]],
    "nose": [[168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 129, 358, 48, 278]],
    "mouth": [[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]],
}

# Fallback boxes (x0, y0, x1, y1) on the 48x48 crop, for FER2013's roughly centred faces.
GRID_BOXES = {
    "eyes": [(8, 16, 22, 24), (26, 16, 40, 24)],
    "brows": [(7, 10, 22, 16), (26, 10, 41, 16)],
    "nose": [(19, 21, 29, 33)],
    "mouth": [(13, 33, 35, 44)],
}


def _polygon_mask(points: np.ndarray, size: int, grow: int) -> np.ndarray:
    from scipy.spatial import ConvexHull

    hull = points[ConvexHull(points).vertices]
    canvas = Image.new("L", (size, size), 0)
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in hull], fill=1)
    if grow:
        canvas = canvas.filter(ImageFilter.MaxFilter(2 * grow + 1))
    return np.asarray(canvas, dtype=bool)


FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


class LandmarkRegions:
    """Region masks from MediaPipe face landmarks, found on an upscaled copy of the 48x48 face.

    Uses the MediaPipe Tasks FaceLandmarker (current releases; the model file is
    downloaded once to ``model_path``) and falls back to the legacy Face Mesh
    API on old releases. Both use the same 468-point mesh indices.
    """

    def __init__(self, upscale: int = 4, model_path: str | Path = "data/face_landmarker.task"):
        import mediapipe as mp

        self.mp = mp
        self.upscale = upscale
        if hasattr(mp, "solutions"):
            self.legacy = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.3)
            return
        from mediapipe.tasks.python import BaseOptions, vision

        model_path = Path(model_path)
        if not model_path.exists():
            import urllib.request

            model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(FACE_LANDMARKER_URL, model_path)
        self.legacy = None
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=0.3,
        ))

    def _landmarks(self, rgb: np.ndarray):
        if self.legacy is not None:
            result = self.legacy.process(rgb)
            return result.multi_face_landmarks[0].landmark if result.multi_face_landmarks else None
        result = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        return result.face_landmarks[0] if result.face_landmarks else None

    def __call__(self, gray48: np.ndarray, size: int = FER_SIZE) -> dict[str, np.ndarray] | None:
        big = Image.fromarray(gray48).resize((FER_SIZE * self.upscale,) * 2, Image.Resampling.BICUBIC).convert("RGB")
        lm = self._landmarks(np.ascontiguousarray(np.asarray(big)))
        if lm is None:
            return None
        xy = np.array([[p.x * size, p.y * size] for p in lm])
        masks = {}
        for region, groups in LANDMARKS.items():
            mask = np.zeros((size, size), dtype=bool)
            for idx in groups:
                mask |= _polygon_mask(xy[idx], size, grow=1)
            masks[region] = mask
        return masks


def grid_regions(size: int = FER_SIZE) -> dict[str, np.ndarray]:
    masks = {}
    for region, boxes in GRID_BOXES.items():
        mask = np.zeros((size, size), dtype=bool)
        for x0, y0, x1, y1 in boxes:
            mask[y0:y1, x0:x1] = True
        masks[region] = mask
    return masks


def region_stats(cam: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Heat share and density (share / area share) per region, plus the rest of the face."""
    total = cam.sum() + 1e-8
    union = np.zeros_like(cam, dtype=bool)
    out = {}
    for region in REGIONS:
        m = masks[region] & ~union  # regions must not double count overlapping pixels
        union |= m
        share, area = cam[m].sum() / total, m.mean()
        out[f"share_{region}"] = float(share)
        out[f"density_{region}"] = float(share / area) if area > 0 else float("nan")
    out["share_other"] = float(cam[~union].sum() / total)
    return out


# ---------------------------------------------------------------- CLI

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run directory containing best.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-class", type=int, default=150, help="max images per class")
    parser.add_argument("--regions", choices=["landmarks", "grid"], default="landmarks")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", default="results/rq4")
    parser.add_argument("--device", default=None)
    parser.add_argument("--layer", choices=["mid", "last"], default="mid",
                        help="CNN layer for Grad-CAM: mid (finer maps, default) or last (classic, coarse)")
    args = parser.parse_args()

    device = pick_device(args.device)
    run = Path(args.run)
    model, spec, cfg = load_checkpoint(run / "best.pt", device)
    cam_fn = gradcam_for(cfg["model"], model, args.layer)
    tf = build_transforms(spec.img_size, spec.in_chans, spec.mean, spec.std, train=False)
    data = load_ferplus(cfg["fer2013_csv"], cfg["ferplus_csv"], cfg["label_policy"], cfg.get("cache_path"))

    rng = np.random.default_rng(0)
    positions = data.indices(args.split)
    chosen = np.concatenate([
        rng.permutation(positions[data.labels[positions] == c])[:args.per_class] for c in range(len(CLASSES))
    ])

    regions = LandmarkRegions() if args.regions == "landmarks" else None
    fixed = grid_regions() if regions is None else None
    rows, mean_cams, counts = [], np.zeros((len(CLASSES), FER_SIZE, FER_SIZE)), np.zeros(len(CLASSES))
    for start in range(0, len(chosen), args.batch_size):
        batch = chosen[start:start + args.batch_size]
        x = torch.stack([tf(Image.fromarray(data.images[p])) for p in batch]).to(device)
        y = torch.as_tensor(data.labels[batch], device=device)
        cams, probs = cam_fn(x, target=y)
        for pos, cam, prob in zip(batch, cams, probs):
            cam48 = np.asarray(Image.fromarray(cam.astype(np.float32)).resize((FER_SIZE, FER_SIZE), Image.Resampling.BILINEAR))
            label = int(data.labels[pos])
            mean_cams[label] += cam48
            counts[label] += 1
            masks = regions(data.images[pos]) if regions is not None else fixed
            row = {"position": int(pos), "label": CLASSES[label], "pred": CLASSES[int(prob.argmax())],
                   "correct": bool(prob.argmax() == label), "regions_found": masks is not None}
            if masks is not None:
                row.update(region_stats(cam48, masks))
            rows.append(row)
    cam_fn.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{run.name}_{args.regions}" + ("_lastlayer" if args.layer == "last" else "")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    np.savez_compressed(out_dir / f"{name}_mean_cams.npz",
                        cams=mean_cams / np.maximum(counts, 1)[:, None, None], classes=np.array(CLASSES))
    print(f"wrote {out_dir / name}.csv ({len(df)} images, regions found for {df['regions_found'].mean():.1%})")


if __name__ == "__main__":
    main()
