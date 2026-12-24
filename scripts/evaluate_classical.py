"""Evaluate classical deblurring on synthetic blurred scenes (real run).

Generates N seeded synthetic sharp scenes (128x128), blurs each with a
known Gaussian (sigma=2) or motion (len=15, angle=30) PSF plus light
noise, then measures PSNR/SSIM of: the blurred input, unsharp masking,
and Wiener deconvolution with the true PSF. Writes artifacts/metrics.json
and a sample comparison strip artifacts/sample_comparison.png.

    python scripts/evaluate_classical.py [--n 32] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.blur import add_gaussian_noise, apply_blur, gaussian_kernel, motion_kernel
from src.classical import unsharp_mask, wiener_deconvolution
from src.dataset import make_synthetic_scene
from src.metrics import psnr, ssim

CONDITIONS = {
    "gaussian_sigma_2": gaussian_kernel(9, 2.0),
    "motion_len_15_angle_30": motion_kernel(15, 30.0),
}
METHODS = ("blurred_input", "unsharp_mask", "wiener_true_psf")


def evaluate(n: int = 32, seed: int = 42, size: int = 128,
             noise_sigma: float = 0.01) -> tuple[dict, list]:
    rng = np.random.default_rng(seed)
    scenes = [make_synthetic_scene(rng, size=size) for _ in range(n)]
    results: dict = {}
    sample = None
    for cond_name, kernel in CONDITIONS.items():
        scores = {m: {"psnr": [], "ssim": []} for m in METHODS}
        for i, sharp in enumerate(scenes):
            blurred = add_gaussian_noise(apply_blur(sharp, kernel), noise_sigma, rng)
            outputs = {
                "blurred_input": blurred,
                "unsharp_mask": unsharp_mask(blurred),
                "wiener_true_psf": wiener_deconvolution(blurred, kernel),
            }
            for method, out in outputs.items():
                scores[method]["psnr"].append(psnr(sharp, out))
                scores[method]["ssim"].append(ssim(sharp, out))
            if cond_name == "motion_len_15_angle_30" and i == 0:
                sample = [sharp, blurred, outputs["unsharp_mask"],
                          outputs["wiener_true_psf"]]
        results[cond_name] = {
            method: {
                "psnr_db_mean": round(float(np.mean(v["psnr"])), 3),
                "psnr_db_std": round(float(np.std(v["psnr"])), 3),
                "ssim_mean": round(float(np.mean(v["ssim"])), 4),
                "ssim_std": round(float(np.std(v["ssim"])), 4),
            }
            for method, v in scores.items()
        }
    return results, sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()

    results, sample = evaluate(n=args.n, seed=args.seed)
    payload = {
        "evaluation": "classical baselines on procedurally generated synthetic scenes",
        "n_images": args.n,
        "image_size": 128,
        "seed": args.seed,
        "noise_sigma": 0.01,
        "note": ("Synthetic scenes (shapes/gradients/texture), NOT crime-scene or "
                 "surveillance imagery. Wiener uses the true PSF; real footage "
                 "would need PSF estimation and scores would be lower."),
        "results": results,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))
    if sample is not None:
        strip = np.concatenate(sample, axis=1)  # sharp | blurred | unsharp | wiener
        Image.fromarray((np.clip(strip, 0, 1) * 255).astype(np.uint8)).save(
            out / "sample_comparison.png")
    for cond, methods in results.items():
        for method, m in methods.items():
            print(f"{cond:26s} {method:16s} PSNR={m['psnr_db_mean']:.2f} dB  "
                  f"SSIM={m['ssim_mean']:.4f}")
    print(f"wrote {out}/metrics.json")


if __name__ == "__main__":
    main()
