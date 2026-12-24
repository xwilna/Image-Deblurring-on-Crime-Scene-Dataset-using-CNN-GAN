import numpy as np
import pytest

from src.blur import apply_blur, gaussian_kernel, motion_kernel
from src.metrics import psnr, ssim


def test_kernels_normalised():
    assert gaussian_kernel(9, 2.0).sum() == pytest.approx(1.0)
    assert motion_kernel(15, 30).sum() == pytest.approx(1.0)


def test_gaussian_kernel_rejects_even_size():
    with pytest.raises(ValueError):
        gaussian_kernel(8, 2.0)


def test_blur_preserves_constant_image_and_range():
    img = np.full((32, 32, 3), 0.5)
    out = apply_blur(img, gaussian_kernel(9, 2.0))
    assert np.allclose(out, 0.5, atol=1e-6)


def test_blur_reduces_variance():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 1, (64, 64))
    assert apply_blur(img, gaussian_kernel(9, 2.0)).std() < img.std()


def test_psnr_ssim_identity():
    img = np.random.default_rng(0).uniform(0, 1, (32, 32, 3))
    assert psnr(img, img) == float("inf")
    assert ssim(img, img) == pytest.approx(1.0, abs=1e-6)


def test_ssim_drops_with_blur():
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 1, (64, 64))
    blurred = apply_blur(img, gaussian_kernel(9, 2.0))
    assert ssim(img, blurred) < 0.9
    assert psnr(img, blurred) < 30
