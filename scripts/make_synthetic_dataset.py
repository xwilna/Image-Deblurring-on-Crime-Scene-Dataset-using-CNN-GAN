"""Build a paired sharp/blurred dataset.

From procedurally generated synthetic scenes (default, no downloads)::

    python scripts/make_synthetic_dataset.py --n 500 --out data/pairs

Or from your own sharp images (e.g. frames you extracted)::

    python scripts/make_synthetic_dataset.py --sharp-dir path/to/images --out data/pairs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.blur import apply_blur
from src.dataset import build_pairs_from_folder, make_synthetic_scene, random_blur_kernel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sharp-dir", default=None)
    parser.add_argument("--out", default="data/pairs")
    args = parser.parse_args()

    if args.sharp_dir:
        count = build_pairs_from_folder(args.sharp_dir, args.out,
                                        size=args.size, seed=args.seed)
        print(f"wrote {count} pairs to {args.out}")
        return

    out = Path(args.out)
    (out / "sharp").mkdir(parents=True, exist_ok=True)
    (out / "blurred").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for i in range(args.n):
        sharp = make_synthetic_scene(rng, size=args.size)
        kernel, _ = random_blur_kernel(rng)
        blurred = apply_blur(sharp, kernel)
        Image.fromarray((sharp * 255).astype(np.uint8)).save(out / "sharp" / f"{i:05d}.png")
        Image.fromarray((blurred * 255).astype(np.uint8)).save(out / "blurred" / f"{i:05d}.png")
    print(f"wrote {args.n} synthetic pairs to {args.out}")


if __name__ == "__main__":
    main()
