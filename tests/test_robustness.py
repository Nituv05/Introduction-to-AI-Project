import numpy as np
from PIL import Image

from fer import robustness


def face(seed: int = 0) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (48, 48), dtype=np.uint8))


def test_every_condition_keeps_a_48x48_grayscale_image():
    for name in robustness.CONDITIONS:
        out = robustness.apply(name, [face()])[0]
        assert out.size == (48, 48) and out.mode == "L", name


def test_clean_is_identity():
    img = face()
    np.testing.assert_array_equal(np.asarray(robustness.apply("clean", [img])[0]), np.asarray(img))


def test_occlusion_covers_only_its_rows():
    img = face()
    out = np.asarray(robustness.apply("cover_mouth", [img])[0])
    lo, hi = robustness.MOUTH_ROWS
    assert len(np.unique(out[lo:hi])) == 1
    np.testing.assert_array_equal(out[:lo], np.asarray(img)[:lo])


def test_noise_is_repeatable_per_image():
    imgs = [face(0), face(1)]
    a = robustness.apply("noise", imgs)
    b = robustness.apply("noise", imgs)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_dark_lowers_brightness():
    img = face()
    assert np.asarray(robustness.apply("dark", [img])[0]).mean() < np.asarray(img).mean()
