# Image Deblurring with CNN/GAN

> **خلاصه فارسی:** این پروژه روش‌های رفع تاری تصویر را بررسی می‌کند: تولید تاری مصنوعی (گوسی و حرکتی)، یک خط مبنای کلاسیک قابل اجرا (دکانولوشن وینر و شارپنینگ) با معیارهای واقعی PSNR/SSIM روی تصاویر مصنوعی، و تعریف مدل U-Net + PatchGAN (به سبک DeblurGAN) با PyTorch برای آموزش روی داده‌های جفتی. توجه: نسخهٔ اولیهٔ این مخزن ادعای داده‌های نظارتی/صحنهٔ جرم داشت، اما نوت‌بوک آن در عمل روی دیتاست پرندگان آموزش دیده بود؛ این موضوع در ادامه به‌صورت شفاف توضیح داده شده است.

Deblurring blurred images — with an honest account of what the original
notebook actually did, a **runnable classical baseline with measured
metrics**, and a properly structured U-Net/GAN implementation ready to
train on paired data.

## ⚠️ Honest history: what the original notebook actually did

The original README described DeblurGANv2 / U-Net deblurring of
surveillance / crime-scene imagery. Inspecting the notebook itself
shows something different:

| Claimed | Actually in the notebook |
|---|---|
| Crime-scene / surveillance dataset | A **Birds** image dataset loaded from Google Drive (2,750 train / 250 test, 128×128) |
| DeblurGANv2 / GAN training | **No GAN, no discriminator** — a plain TensorFlow/Keras encoder–decoder |
| U-Net | **No skip connections** — a bottleneck autoencoder-style CNN |
| Real blur | Synthetic Gaussian blur, kernel (9, 9), σ = 5 |
| — | 50 epochs, saved validation loss ≈ 0.0048 (MSE) |

The original notebook is kept in this repository for reference. This
upgrade does not pretend those results were about surveillance imagery,
and no crime-scene dataset is bundled or downloaded here.

## What this version contains

```
src/
  blur.py        Gaussian & motion PSF generation, FFT blur, noise
  dataset.py     paired sharp/blurred builder (your images or synthetic scenes)
  classical.py   Wiener deconvolution + unsharp masking (NumPy only)
  metrics.py     PSNR & SSIM (NumPy implementation)
  model.py       U-Net generator (skip connections, residual bottleneck)
                 + PatchGAN discriminator — PyTorch, guarded import
  train.py       L1 (+ optional adversarial) training loop
  inference.py   CLI: classical methods anywhere; U-Net with a checkpoint
scripts/
  make_synthetic_dataset.py   build paired data
  evaluate_classical.py       measured baseline evaluation
tests/           12 tests, run without PyTorch
artifacts/
  metrics.json            measured classical-baseline results
  sample_comparison.png   sharp | blurred | unsharp | Wiener (motion blur)
```

## Measured results (classical baseline, actually run)

`scripts/evaluate_classical.py` generates 32 seeded synthetic scenes
(128×128; shapes, gradients, texture, text-like bars — **not** photos,
and not surveillance imagery), blurs each with a known PSF plus light
Gaussian noise (σ = 0.01), and measures PSNR/SSIM against the sharp
original. Full numbers in [`artifacts/metrics.json`](artifacts/metrics.json).

| Blur | Method | PSNR (dB) ↑ | SSIM ↑ |
|---|---|---:|---:|
| Gaussian σ=2 | blurred input | 20.86 | 0.530 |
| Gaussian σ=2 | unsharp mask | 21.92 | 0.489 |
| Gaussian σ=2 | **Wiener (true PSF)** | **23.95** | **0.612** |
| Motion len=15, 30° | blurred input | 19.56 | 0.488 |
| Motion len=15, 30° | unsharp mask | 19.18 | 0.403 |
| Motion len=15, 30° | **Wiener (true PSF)** | **23.45** | **0.554** |

Takeaways: Wiener deconvolution with the correct PSF recovers
~3–4 dB; unsharp masking only boosts edges (helps PSNR slightly under
Gaussian blur, hurts under motion blur, and lowers SSIM in both cases —
it amplifies noise/ringing rather than undoing blur). On real footage
the PSF is unknown and must be estimated, so expect lower gains.

**The U-Net/GAN was not trained for these numbers** (no GPU/PyTorch in
the build environment). `src/model.py` + `src/train.py` are complete
and unit-tested for import/shape behaviour when PyTorch is present,
but any learned-model metrics would need a real training run — none
are claimed here.

## Quick start

```bash
pip install -r requirements.txt          # numpy, Pillow, pytest

# reproduce the baseline evaluation
python scripts/evaluate_classical.py

# deblur one image (classical)
python -m src.inference blurred.png out.png --method unsharp
python -m src.inference blurred.png out.png --method wiener --motion 15 --angle 30

# build paired training data (synthetic scenes, or --sharp-dir your/images)
python scripts/make_synthetic_dataset.py --n 500 --out data/pairs

# train the learned model (needs PyTorch)
pip install -r requirements-torch.txt
python -m src.train --data data/pairs --epochs 50 --gan
python -m src.inference blurred.png out.png --method unet \
    --checkpoint artifacts/generator.pt

python -m pytest tests/ -q
```

## Ethics & limitations for surveillance imagery

- **Deblurring cannot create information.** Learned models (especially
  GANs) can hallucinate plausible-looking detail — faces, plates, text —
  that was never in the recording. Output must never be treated as
  evidence of identity or treated as a recovered original.
- **Consent & legality:** only process footage you own or are legally
  authorised to process. Enhancing third-party surveillance imagery can
  raise privacy and legal issues depending on jurisdiction.
- **Domain gap:** models trained on synthetic blur of unrelated images
  (birds, synthetic shapes) do not transfer reliably to CCTV footage
  with compression artefacts, low light, and unknown motion blur.
- **Classical methods are safer defaults** for any sensitive use: they
  are deterministic, explainable, and do not invent content, though
  they can amplify noise and ring at edges.
- Circular-convolution FFT blur wraps at image borders — a
  simplification to be aware of when building training pairs.

## References

- Kupyn et al., *DeblurGAN: Blind Motion Deblurring Using Conditional
  Adversarial Networks* (2018); *DeblurGAN-v2* (2019).
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical
  Image Segmentation* (2015).
- Wang et al., *Image Quality Assessment: From Error Visibility to
  Structural Similarity* (2004) — SSIM.
