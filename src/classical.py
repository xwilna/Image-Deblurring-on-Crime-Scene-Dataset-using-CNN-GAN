"""Classical (non-learned) deblurring baselines, runnable with NumPy only.

* ``wiener_deconvolution`` — frequency-domain Wiener filter; needs the
  blur PSF (known exactly for our synthetic blur, estimated in practice).
* ``unsharp_mask`` — simple sharpening; needs no PSF but cannot undo
  real blur, only boosts edges.
"""
from __future__ import annotations

import numpy as np

from .blur import apply_blur, gaussian_kernel


def _kernel_fft(kernel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    kh, kw = kernel.shape
    padded = np.zeros(shape)
    padded[:kh, :kw] = kernel
    padded = np.roll(padded, (-kh // 2, -kw // 2), axis=(0, 1))
    return np.fft.fft2(padded)


def wiener_deconvolution(blurred: np.ndarray, kernel: np.ndarray,
                         balance: float = 0.01) -> np.ndarray:
    """Wiener deconvolution. ``balance`` ~ noise-to-signal power ratio."""
    image = np.asarray(blurred, dtype=float)
    h = _kernel_fft(kernel, image.shape[:2])
    wiener = np.conj(h) / (np.abs(h) ** 2 + balance)
    if image.ndim == 2:
        out = np.real(np.fft.ifft2(np.fft.fft2(image) * wiener))
    else:
        out = np.empty_like(image)
        for c in range(image.shape[2]):
            out[..., c] = np.real(np.fft.ifft2(np.fft.fft2(image[..., c]) * wiener))
    return np.clip(out, 0.0, 1.0)


def unsharp_mask(image: np.ndarray, amount: float = 1.5,
                 sigma: float = 2.0) -> np.ndarray:
    """Sharpen: image + amount * (image - blurred image)."""
    image = np.asarray(image, dtype=float)
    blurred = apply_blur(image, gaussian_kernel(9, sigma))
    return np.clip(image + amount * (image - blurred), 0.0, 1.0)
