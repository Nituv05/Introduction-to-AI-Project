"""Model, transform, Grad-CAM and end-to-end training smoke tests (CPU, no downloads)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from fer.data.transforms import build_transforms, expand_box, face_crop_to_fer  # noqa: E402
from fer.models.factory import build_model  # noqa: E402


def test_expand_box_is_square_and_clipped():
    assert expand_box(10, 10, 20, 20, 0.0, 100, 100) == (10, 10, 20, 20)
    x, y, w, h = expand_box(0, 0, 40, 30, 0.1, 100, 100)
    assert (x, y) == (0, 0) and w <= 100 and h <= 100
    assert expand_box(20, 20, 40, 40, 0.25, 200, 200) == (10, 10, 60, 60)


def test_face_crop_to_fer():
    crop = np.random.default_rng(0).integers(0, 256, (120, 100, 3), dtype=np.uint8)
    img = face_crop_to_fer(crop)
    assert img.mode == "L" and img.size == (48, 48)


@pytest.mark.parametrize("in_chans,size", [(1, 48), (3, 112)])
def test_transforms_shape(in_chans, size):
    img = Image.fromarray(np.zeros((48, 48), dtype=np.uint8))
    for train in (True, False):
        x = build_transforms(size, in_chans, (0.5,) * 3, (0.5,) * 3, train=train)(img)
        assert x.shape == (in_chans, size, size)


def test_vgg_cnn_forward_and_gradcam():
    from fer.explain import gradcam_for, region_stats, grid_regions

    model, spec = build_model("vgg_cnn", 8, pretrained=False)
    assert (spec.img_size, spec.in_chans) == (48, 1)
    x = torch.randn(2, 1, 48, 48)
    assert model(x).shape == (2, 8)
    model.eval()
    cam = gradcam_for("vgg_cnn", model)
    cams, probs = cam(x, target=torch.tensor([1, 2]))
    assert cams.shape == (2, 48, 48) and probs.shape == (2, 8)
    assert cams.min() >= 0 and cams.max() <= 1 + 1e-6
    with torch.no_grad():  # hook must not break plain inference
        model(x)
    stats = region_stats(np.ones((48, 48)), grid_regions())
    shares = [v for k, v in stats.items() if k.startswith("share_")]
    assert sum(shares) == pytest.approx(1.0)
    assert stats["density_mouth"] == pytest.approx(1.0)  # uniform heat -> density 1 everywhere


def test_timm_models_build_offline():
    pytest.importorskip("timm")
    for name, size in [("resnet18", 112), ("convnext_tiny", 128)]:
        model, spec = build_model(name, 8, pretrained=False)
        assert spec.in_chans == 3 and spec.img_size == size
        assert model(torch.randn(1, 3, size, size)).shape == (1, 8)


def test_train_end_to_end(fer_csvs, tmp_path):
    """One tiny training run through the real entry point, then checkpoint reload."""
    from fer.models.factory import load_checkpoint
    from fer.train import train

    fer_path, plus_path, _ = fer_csvs
    cfg = {
        "model": "vgg_cnn", "pretrained": False, "num_classes": 8, "img_size": None,
        "fer2013_csv": str(fer_path), "ferplus_csv": str(plus_path), "cache_path": None,
        "label_policy": "majority", "train_fraction": 0.5, "seed": 0,
        "epochs": 2, "min_steps": 4, "batch_size": 8, "lr": 1e-3, "weight_decay": 0.0,
        "warmup_frac": 0.1, "label_smoothing": 0.0, "drop_rate": 0.1, "amp": False,
        "patience": 0, "select_metric": "accuracy", "num_workers": 0, "device": "cpu",
        "out_dir": str(tmp_path / "runs"), "keep_checkpoint": True, "tag": None,
    }
    metrics = train(cfg)
    run = tmp_path / "runs" / "vgg_cnn_frac0.5_seed0"
    assert {"val", "test"} <= set(metrics)
    assert json.loads((run / "meta.json").read_text())["n_train"] == 32  # ceil(half of 8 or 7 images) = 4 per class
    with np.load(run / "predictions_test.npz") as f:
        assert f["probs"].shape == (16, 8)
        np.testing.assert_allclose(f["probs"].sum(axis=1), 1.0, rtol=1e-5)
    model, spec, cfg_loaded = load_checkpoint(run / "best.pt")
    assert cfg_loaded["model"] == "vgg_cnn" and spec.in_chans == 1

    from fer.results import load_runs
    df = load_runs(tmp_path / "runs")
    assert set(df.split) == {"val", "test"} and (df.model == "vgg_cnn").all()


def test_model_key_separates_the_scratch_control():
    """A pretrained architecture trained from random weights gets its own configuration name."""
    from fer.results import model_key

    assert model_key({"model": "resnet18", "config": {"pretrained": True}}) == "resnet18"
    assert model_key({"model": "resnet18", "config": {"pretrained": False}}) == "resnet18_scratch"
    assert model_key({"model": "vgg_cnn", "config": {"pretrained": False}}) == "vgg_cnn"  # always from scratch
    assert model_key({"model": "clip_linear"}) == "clip_linear"  # CLIP runs have no such flag
