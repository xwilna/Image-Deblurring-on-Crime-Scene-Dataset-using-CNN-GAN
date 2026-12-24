"""Synthetic blur generation (NumPy only).

Images are float arrays in [0, 1], shape (H, W) or (H, W, C).
Blur is applied as circular convolution via FFT, which makes the
exact PSF available for Wiener deconvolution in ``classical.py``.
(Circular wrap-around at borders is a known simplification; see README.)
"""
from __future__ import annotations

import numpy as np


def gaussian_kernel(size: int = 9, sigma: float = 2.0) -> np.ndarray:
    """2-D Gaussian PSF, normalised to sum to 1."""
    if size % 2 == 0:
        raise ValueError("kernel size must be odd")
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def motion_kernel(length: int = 15, angle_deg: float = 0.0) -> np.ndarray:
    """Linear motion-blur PSF of given length/angle, normalised."""
    if length < 1:
        raise ValueError("length must be >= 1")
    size = length if length % 2 == 1 else length + 1
    kernel = np.zeros((size, size))
    theta = np.deg2rad(angle_deg)
    centre = size // 2
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, length * 4):
        x = int(round(centre + t * np.cos(theta)))
        y = int(round(centre + t * np.sin(theta)))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] += 1.0
    return kernel / kernel.sum()


def _convolve_fft(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    padded = np.zeros(image.shape[:2])
    padded[:kh, :kw] = kernel
    padded = np.roll(padded, (-kh // 2, -kw // 2), axis=(0, 1))
    kernel_fft = np.fft.fft2(padded)
    if image.ndim == 2:
        return np.real(np.fft.ifft2(np.fft.fft2(image) * kernel_fft))
    out = np.empty_like(image, dtype=float)
    for c in range(image.shape[2]):
        out[..., c] = np.real(np.fft.ifft2(np.fft.fft2(image[..., c]) * kernel_fft))
    return out


def apply_blur(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Blur an image with a PSF; output clipped to [0, 1]."""
    return np.clip(_convolve_fft(np.asarray(image, dtype=float), kernel), 0.0, 1.0)


def add_gaussian_noise(image: np.ndarray, sigma: float = 0.01,
                       rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return np.clip(image + rng.normal(0, sigma, image.shape), 0.0, 1.0)
