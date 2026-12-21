from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MIN_IMAGES = 29


def load():
    z = np.load(ROOT / "Data" / "meta.npz")
    fake, gen = z["label"] == "1", z["model_name"]
    family = fake & (z["subset"] == "Systematic")
    counts = Counter(gen[family])
    big = np.array(sorted(g for g, c in counts.items() if c >= MIN_IMAGES))
    big = np.random.default_rng(0).permutation(big)
    n_train = len(big) // 3
    train_gens, pool = big[:n_train], big[n_train:]
    small = [g for g, c in counts.items() if c < MIN_IMAGES]
    real = np.random.default_rng(1).permutation(np.flatnonzero(~fake))
    train_idx = np.flatnonzero(family & np.isin(gen, np.concatenate([train_gens, small])))
    return {
        "gen": gen, "arch": z["architecture"], "fake": fake,
        "pool": {g: np.flatnonzero(family & (gen == g)) for g in pool},
        "other": {g: np.flatnonzero(fake & ~family & (gen == g))
                  for g in np.unique(gen[fake & ~family])},
        "train": np.concatenate([train_idx, real[:len(real) // 2]]),
        "real_test": real[len(real) // 2:],
        "train_gens": train_gens,
    }
