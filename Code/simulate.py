import json

import numpy as np
from scipy.stats import norm

from certify import direct, ratio, split_quantiles, transfer
from split import ROOT

ALPHA = BETA = DELTA = 0.1
GENERATORS = 284
IMAGES = 29
SPREADS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
DRAWS = 2000


def coverage(t, spread):
    # share of new generators with miss rate at most alpha, scores are N(mu, 1) and mu is N(0, spread^2)
    return norm.sf((t - norm.ppf(ALPHA)) / spread)


def main():
    rng = np.random.default_rng(0)
    out = []
    for spread in SPREADS:
        cov = {"pooled": [], "transfer": [], "quantiles": [], "ratio": []}
        for _ in range(DRAWS):
            x = rng.normal(size=(GENERATORS, IMAGES)) + spread * rng.normal(size=(GENERATORS, 1))
            x.sort(axis=1)
            t = {"pooled": direct(x.ravel(), ALPHA, DELTA),
                 "transfer": transfer(list(x), ALPHA, BETA, DELTA),
                 "quantiles": split_quantiles(list(x), ALPHA, BETA),
                 "ratio": ratio(x, ALPHA, BETA, DELTA, int(ALPHA * IMAGES))}
            for m, v in t.items():
                cov[m].append(coverage(v, spread))
        for m, v in cov.items():
            v = np.array(v)
            out.append({"spread": spread, "method": m, "coverage": float(v.mean()),
                        "confidence": float(np.mean(v >= 1 - BETA))})
        print(spread, "done", flush=True)
    (ROOT / "Results" / "simulation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
