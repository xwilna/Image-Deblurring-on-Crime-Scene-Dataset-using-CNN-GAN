"""U-Net generator + PatchGAN discriminator (DeblurGAN-style), PyTorch.

PyTorch is an OPTIONAL dependency (see requirements-torch.txt) and is
imported lazily/guarded: importing this module without torch installed
raises a clear ImportError only when you actually build a model, so the
classical baseline and tests run with NumPy/Pillow alone.

Architecture notes (vs. the original notebook's plain encoder-decoder):
  * U-Net skip connections preserve fine detail lost in downsampling.
  * Residual bottleneck blocks.
  * PatchGAN discriminator + L1 + adversarial loss (DeblurGAN recipe),
    instead of pure MSE which produces over-smoothed outputs.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without torch
    torch = None
    nn = None
    TORCH_AVAILABLE = False


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for the U-Net/GAN models. "
            "Install it with: pip install -r requirements-torch.txt"
        )


if TORCH_AVAILABLE:

    class _ConvBlock(nn.Module):
        def __init__(self, in_c, out_c, stride=1):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_c, out_c, 4, stride=stride, padding=1, bias=False),
                nn.InstanceNorm2d(out_c),
                nn.LeakyReLU(0.2, inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class _UpBlock(nn.Module):
        def __init__(self, in_c, out_c):
            super().__init__()
            self.block = nn.Sequential(
                nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class _ResidualBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.InstanceNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.InstanceNorm2d(channels),
            )

        def forward(self, x):
            return torch.relu(x + self.block(x))

    class UNetGenerator(nn.Module):
        """Blurred RGB (in [-1, 1]) -> deblurred RGB (in [-1, 1])."""

        def __init__(self, base_channels: int = 32, n_residual: int = 4):
            super().__init__()
            c = base_channels
            self.enc1 = _ConvBlock(3, c, stride=2)        # 128 -> 64
            self.enc2 = _ConvBlock(c, c * 2, stride=2)    # 64 -> 32
            self.enc3 = _ConvBlock(c * 2, c * 4, stride=2)  # 32 -> 16
            self.bottleneck = nn.Sequential(
                *[_ResidualBlock(c * 4) for _ in range(n_residual)])
            self.dec3 = _UpBlock(c * 4, c * 2)            # 16 -> 32
            self.dec2 = _UpBlock(c * 4, c)                # 32 -> 64 (after skip concat)
            self.dec1 = _UpBlock(c * 2, c)                # 64 -> 128 (after skip concat)
            self.out = nn.Sequential(nn.Conv2d(c, 3, 3, padding=1), nn.Tanh())

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            b = self.bottleneck(e3)
            d3 = self.dec3(b)
            d2 = self.dec2(torch.cat([d3, e2], dim=1))
            d1 = self.dec1(torch.cat([d2, e1], dim=1))
            # Global residual: predict the correction, not the whole image.
            return torch.tanh(x + self.out(d1))

    class PatchGANDiscriminator(nn.Module):
        """Classifies overlapping patches as real/fake (DeblurGAN style)."""

        def __init__(self, base_channels: int = 32):
            super().__init__()
            c = base_channels
            self.net = nn.Sequential(
                nn.Conv2d(3, c, 4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                _ConvBlock(c, c * 2, stride=2),
                _ConvBlock(c * 2, c * 4, stride=2),
                nn.Conv2d(c * 4, 1, 3, padding=1),
            )

        def forward(self, x):
            return self.net(x)


def build_generator(base_channels: int = 32):
    _require_torch()
    return UNetGenerator(base_channels=base_channels)


def build_discriminator(base_channels: int = 32):
    _require_torch()
    return PatchGANDiscriminator(base_channels=base_channels)
