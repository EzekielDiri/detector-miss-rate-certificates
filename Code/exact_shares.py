"""Exact share of outside generators above the level for every number of new images."""
import numpy as np
from scipy.stats import binom, hypergeom

from experiments import ALPHAS, SIZES, rank
from split import ROOT, load

ALPHA = ALPHAS[0]


def share(scores, m):
    # chance, over all draws of m images, that their r-th lowest leaves a miss rate above the level
    s = np.sort(scores)
    n = len(s)
    low = int(np.sum(np.searchsorted(s, s, side="left") / n <= ALPHA))
    return hypergeom.cdf(rank(m, ALPHA) - 1, n, low, m)


def main():
    d = load()
    z = np.load(ROOT / "Results" / "scores.npz")
    for det in ("resnet", "clip"):
        for m in SIZES:
            value = np.mean([share(z[f"{det}_base"][idx], m) for idx in d["other"].values()])
            bound = binom.cdf(rank(m, ALPHA) - 1, m, ALPHA)
            print(f"{det}  m={m:3d}  share {value:.4f}  bound {bound:.4f}")
            assert value <= bound


if __name__ == "__main__":
    main()
