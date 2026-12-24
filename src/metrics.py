"""PSNR and SSIM implemented in NumPy (no skimage dependency).

SSIM follows Wang et al. (2004) with an 11x11 Gaussian window
(sigma=1.5), computed per channel and averaged.
"""
from __future__ import annotations

import numpy as np

from .blur import gaussian_kernel, _convolve_fft


def psnr(reference: np.ndarray, estimate: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((np.asarray(reference, float) - np.asarray(estimate, float)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(data_range**2 / mse)


def _ssim_channel(x: np.ndarray, y: np.ndarray, data_range: float) -> float:
    window = gaussian_kernel(11, 1.5)
    mu_x = _convolve_fft(x, window)
    mu_y = _convolve_fft(y, window)
    mu_x2, mu_y2, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y
    sigma_x2 = _convolve_fft(x**2, window) - mu_x2
    sigma_y2 = _convolve_fft(y**2, window) - mu_y2
    sigma_xy = _convolve_fft(x * y, window) - mu_xy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return float(np.mean(ssim_map))


def ssim(reference: np.ndarray, estimate: np.ndarray, data_range: float = 1.0) -> float:
    x = np.asarray(reference, float)
    y = np.asarray(estimate, float)
    if x.ndim == 2:
        return _ssim_channel(x, y, data_range)
    return float(np.mean([_ssim_channel(x[..., c], y[..., c], data_range)
                          for c in range(x.shape[2])]))
