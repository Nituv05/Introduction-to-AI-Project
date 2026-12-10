"""Model zoo for RQ1: one name -> (model, preprocessing spec).

CLIP (zero-shot and linear probe) is not trained end-to-end, so it lives in
``fer/clip_eval.py`` instead of here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelSpec:
    """How inputs must be prepared for a model."""

    img_size: int
    in_chans: int
    mean: tuple[float, ...]
    std: tuple[float, ...]


# name -> (timm model id or None for our own CNN, default input size)
MODELS = {
    "vgg_cnn": (None, 48),
    "resnet18": ("resnet18.a1_in1k", 112),
    "convnext_tiny": ("convnext_tiny.fb_in1k", 128),
    "vit_small": ("vit_small_patch16_224.augreg_in21k_ft_in1k", 224),
}


class VGGStyleCNN(nn.Module):
    """Small VGG-style CNN trained from scratch on 48x48 grayscale faces.

    Four blocks of (conv-BN-ReLU) x2 + max-pool: 48 -> 24 -> 12 -> 6 -> 3,
    then global average pooling and a linear classifier (~4.7M parameters).
    """

    def __init__(self, num_classes: int, in_chans: int = 1, widths=(64, 128, 256, 512), drop_rate: float = 0.3):
        super().__init__()
        layers, c_in = [], in_chans
        for c_out in widths:
            layers += [
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(drop_rate),
            nn.Linear(c_in, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    drop_rate: float = 0.0,
    img_size: int | None = None,
) -> tuple[nn.Module, ModelSpec]:
    """Create a classifier and the preprocessing it expects.

    Pretrained models get 3-channel input (the grayscale face is replicated)
    and the normalisation statistics they were pretrained with.
    """
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    timm_id, default_size = MODELS[name]
    size = img_size or default_size

    if timm_id is None:
        model = VGGStyleCNN(num_classes, in_chans=1, drop_rate=drop_rate or 0.3)
        return model, ModelSpec(size, 1, (0.5,), (0.5,))

    import timm

    kwargs = {"img_size": size} if name.startswith("vit") else {}
    model = timm.create_model(
        timm_id, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate, **kwargs
    )
    cfg = model.pretrained_cfg
    return model, ModelSpec(size, 3, tuple(cfg["mean"]), tuple(cfg["std"]))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model: nn.Module, model_name: str, spec: ModelSpec, config: dict) -> None:
    torch.save({"model": model.state_dict(), "model_name": model_name, "spec": vars(spec), "config": config}, path)


def load_checkpoint(path, device: str | torch.device = "cpu") -> tuple[nn.Module, ModelSpec, dict]:
    """Rebuild a trained model from ``best.pt`` (no internet / pretrained download needed)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    spec = ModelSpec(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ckpt["spec"].items()})
    cfg = ckpt["config"]
    model, _ = build_model(
        ckpt["model_name"], cfg["num_classes"], pretrained=False,
        drop_rate=cfg.get("drop_rate", 0.0), img_size=spec.img_size,
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), spec, cfg
