# Data

No dataset is bundled with this repository — in particular, **no
crime-scene or surveillance imagery** is included or downloaded.

Generate paired sharp/blurred data either from synthetic scenes:

```bash
python scripts/make_synthetic_dataset.py --n 500 --out data/pairs
```

or from sharp images you own and have the right to use:

```bash
python scripts/make_synthetic_dataset.py --sharp-dir path/to/images --out data/pairs
```

Generated pairs land in `data/pairs/` (git-ignored).
