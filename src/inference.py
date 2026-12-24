"""Deblur a single image.

Classical methods run anywhere (NumPy/Pillow only)::

    python -m src.inference blurred.png out.png --method unsharp
    python -m src.inference blurred.png out.png --method wiener --sigma 2.0
    python -m src.inference blurred.png out.png --method wiener --motion 15 --angle 30

Learned model (needs PyTorch + a trained checkpoint)::

    python -m src.inference blurred.png out.png --method unet \\
        --checkpoint artifacts/generator.pt
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image

from .blur import gaussian_kernel, motion_kernel
from .classical import unsharp_mask, wiener_deconvolution


def deblur_classical(image: np.ndarray, method: str, sigma: float = 2.0,
                     motion: int | None = None, angle: float = 0.0,
                     balance: float = 0.01) -> np.ndarray:
    if method == "unsharp":
        return unsharp_mask(image)
    if method == "wiener":
        kernel = (motion_kernel(motion, angle) if motion
                  else gaussian_kernel(9, sigma))
        return wiener_deconvolution(image, kernel, balance=balance)
    raise ValueError(f"unknown classical method: {method}")


def deblur_unet(image: np.ndarray, checkpoint: str) -> np.ndarray:
    from .model import TORCH_AVAILABLE, build_generator
    if not TORCH_AVAILABLE:
        raise SystemExit("PyTorch not installed: pip install -r requirements-torch.txt")
    import torch

    generator = build_generator()
    generator.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    generator.eval()
    tensor = torch.from_numpy((image * 2 - 1).astype(np.float32)).permute(2, 0, 1)[None]
    with torch.no_grad():
        out = generator(tensor)[0].permute(1, 2, 0).numpy()
    return np.clip((out + 1) / 2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--method", choices=["unsharp", "wiener", "unet"],
                        default="unsharp")
    parser.add_argument("--sigma", type=float, default=2.0,
                        help="Gaussian PSF sigma for --method wiener")
    parser.add_argument("--motion", type=int, default=None,
                        help="motion-blur length for --method wiener")
    parser.add_argument("--angle", type=float, default=0.0)
    parser.add_argument("--balance", type=float, default=0.01)
    parser.add_argument("--checkpoint", default="artifacts/generator.pt")
    args = parser.parse_args()

    image = np.asarray(Image.open(args.input).convert("RGB"), dtype=float) / 255.0
    if args.method == "unet":
        result = deblur_unet(image, args.checkpoint)
    else:
        result = deblur_classical(image, args.method, sigma=args.sigma,
                                  motion=args.motion, angle=args.angle,
                                  balance=args.balance)
    Image.fromarray((result * 255).astype(np.uint8)).save(args.output)
    print(f"wrote {args.output} ({args.method})")


if __name__ == "__main__":
    main()
