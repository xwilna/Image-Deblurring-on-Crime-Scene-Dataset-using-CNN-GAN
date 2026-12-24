"""Train the U-Net generator (+ optional PatchGAN) on paired images.

Requires PyTorch (requirements-torch.txt) and paired data built by
``scripts/make_synthetic_dataset.py`` or ``src.dataset.build_pairs_from_folder``:

    python -m src.train --data data/pairs --epochs 50 --gan

Loss: L1 (weight 100) + adversarial BCE (weight 1) when --gan is set,
following the DeblurGAN recipe. Without --gan it trains a plain U-Net
with L1 loss, which is a sensible, stable starting point.

NOTE: this script was not executed for the metrics in artifacts/
(no GPU/PyTorch in the build environment). The measured baseline in
this repo is the classical Wiener/unsharp evaluation; see README.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .model import TORCH_AVAILABLE, build_discriminator, build_generator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/pairs",
                        help="folder with sharp/ and blurred/ subfolders")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gan", action="store_true",
                        help="add PatchGAN adversarial loss")
    parser.add_argument("--out", default="artifacts/generator.pt")
    args = parser.parse_args()

    if not TORCH_AVAILABLE:
        raise SystemExit(
            "PyTorch not installed. pip install -r requirements-torch.txt\n"
            "For a no-torch baseline, run: python scripts/evaluate_classical.py"
        )
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image

    sharp_dir, blurred_dir = Path(args.data) / "sharp", Path(args.data) / "blurred"
    names = sorted(p.name for p in sharp_dir.glob("*.png"))
    if not names:
        raise SystemExit(f"No pairs in {args.data}. Build them first "
                         "(scripts/make_synthetic_dataset.py).")

    def load(folder, name):
        arr = np.asarray(Image.open(folder / name).convert("RGB"), dtype=np.float32)
        return torch.from_numpy(arr / 127.5 - 1.0).permute(2, 0, 1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = build_generator().to(device)
    discriminator = build_discriminator().to(device) if args.gan else None
    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = (torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
             if discriminator else None)
    l1, bce = nn.L1Loss(), nn.BCEWithLogitsLoss()

    for epoch in range(args.epochs):
        order = np.random.permutation(len(names))
        total = 0.0
        for i in range(0, len(names), args.batch_size):
            batch = [names[j] for j in order[i:i + args.batch_size]]
            blurred = torch.stack([load(blurred_dir, n) for n in batch]).to(device)
            sharp = torch.stack([load(sharp_dir, n) for n in batch]).to(device)
            fake = generator(blurred)

            if discriminator is not None:
                opt_d.zero_grad()
                loss_d = (bce(discriminator(sharp), torch.ones_like(discriminator(sharp)))
                          + bce(discriminator(fake.detach()),
                                torch.zeros_like(discriminator(fake.detach())))) / 2
                loss_d.backward()
                opt_d.step()

            opt_g.zero_grad()
            loss_g = 100.0 * l1(fake, sharp)
            if discriminator is not None:
                loss_g = loss_g + bce(discriminator(fake),
                                      torch.ones_like(discriminator(fake)))
            loss_g.backward()
            opt_g.step()
            total += float(loss_g)
        print(f"epoch {epoch + 1}/{args.epochs}  generator loss {total:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
