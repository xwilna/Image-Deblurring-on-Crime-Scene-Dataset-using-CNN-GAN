import numpy as np

from src.blur import apply_blur, gaussian_kernel, motion_kernel
from src.classical import unsharp_mask, wiener_deconvolution
from src.dataset import make_synthetic_scene
from src.metrics import psnr


def _scene():
    return make_synthetic_scene(np.random.default_rng(7), size=128)


def test_wiener_improves_over_blurred_gaussian():
    sharp = _scene()
    kernel = gaussian_kernel(9, 2.0)
    blurred = apply_blur(sharp, kernel)
    restored = wiener_deconvolution(blurred, kernel)
    assert psnr(sharp, restored) > psnr(sharp, blurred)


def test_wiener_improves_over_blurred_motion():
    sharp = _scene()
    kernel = motion_kernel(15, 30)
    blurred = apply_blur(sharp, kernel)
    restored = wiener_deconvolution(blurred, kernel)
    assert psnr(sharp, restored) > psnr(sharp, blurred)


def test_unsharp_output_in_range():
    out = unsharp_mask(_scene())
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_synthetic_scene_shape_and_range():
    img = _scene()
    assert img.shape == (128, 128, 3)
    assert 0.0 <= img.min() and img.max() <= 1.0
