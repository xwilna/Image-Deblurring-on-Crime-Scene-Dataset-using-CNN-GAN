"""Paired sharp/blurred dataset construction.

Two sources of sharp images:
1. A folder of real images you provide (``build_pairs_from_folder``) —
   e.g. frames extracted from your own footage. Nothing is downloaded.
2. Procedurally generated synthetic scenes (``make_synthetic_scene``) —
   shapes, gradients and texture with sharp edges; used for the
   runnable classical-baseline evaluation in this repo because no
   crime-scene/surveillance dataset is (or should be) bundled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .blur import apply_blur, gaussian_kernel, motion_kernel

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def make_synthetic_scene(rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """One synthetic RGB scene in [0, 1]: gradient sky, shapes, texture."""
    # Vertical gradient background with random colours.
    top = rng.uniform(0.1, 0.9, 3)
    bottom = rng.uniform(0.1, 0.9, 3)
    t = np.linspace(0, 1, size)[:, None, None]
    img = (top[None, None, :] * (1 - t) + bottom[None, None, :] * t)
    img = np.repeat(img, size, axis=1).copy()
    # Fine texture so blur has high frequencies to destroy.
    img += rng.normal(0, 0.03, img.shape)

    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    for _ in range(rng.integers(6, 14)):
        colour = tuple(int(c) for c in rng.integers(0, 256, 3))
        x0, y0 = rng.integers(0, size - 20, 2)
        w, h = rng.integers(8, 45, 2)
        shape = rng.integers(0, 3)
        if shape == 0:
            draw.rectangle([x0, y0, x0 + w, y0 + h], fill=colour)
        elif shape == 1:
            draw.ellipse([x0, y0, x0 + w, y0 + h], fill=colour)
        else:
            draw.line([x0, y0, x0 + w, y0 + h], fill=colour, width=int(rng.integers(1, 5)))
    # Text-like bars (sharp high-contrast edges, like signage/plates).
    for _ in range(rng.integers(2, 5)):
        x0, y0 = rng.integers(0, size - 30, 2)
        for i in range(rng.integers(3, 8)):
            draw.rectangle([x0 + i * 6, y0, x0 + i * 6 + 3, y0 + 8],
                           fill=(0, 0, 0) if rng.random() < 0.5 else (255, 255, 255))
    return np.asarray(pil, dtype=float) / 255.0


def random_blur_kernel(rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Random Gaussian or motion PSF, as used for training pairs."""
    if rng.random() < 0.5:
        sigma = float(rng.uniform(1.0, 3.0))
        return gaussian_kernel(9, sigma), f"gaussian_sigma_{sigma:.2f}"
    length = int(rng.integers(7, 22))
    angle = float(rng.uniform(0, 180))
    return motion_kernel(length, angle), f"motion_len_{length}_angle_{angle:.0f}"


def build_pairs_from_folder(sharp_dir: str | Path, out_dir: str | Path,
                            size: int = 128, seed: int = 42) -> int:
    """Create paired sharp/blurred PNGs from a folder of sharp images.

    Writes ``out_dir/sharp/*.png`` and ``out_dir/blurred/*.png`` with
    matching filenames. Returns the number of pairs.
    """
    sharp_dir, out_dir = Path(sharp_dir), Path(out_dir)
    (out_dir / "sharp").mkdir(parents=True, exist_ok=True)
    (out_dir / "blurred").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = sorted(p for p in sharp_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for path in paths:
        img = Image.open(path).convert("RGB").resize((size, size))
        sharp = np.asarray(img, dtype=float) / 255.0
        kernel, _ = random_blur_kernel(rng)
        blurred = apply_blur(sharp, kernel)
        img.save(out_dir / "sharp" / f"{path.stem}.png")
        Image.fromarray((blurred * 255).astype(np.uint8)).save(
            out_dir / "blurred" / f"{path.stem}.png")
    return len(paths)
