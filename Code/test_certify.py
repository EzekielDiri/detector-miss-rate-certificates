import numpy as np
from scipy.stats import binom, norm

from certify import allowed_misses, direct, hedged, ratio, ratio_any_k, split_quantiles, transfer


def test_allowed_misses():
    assert allowed_misses(21, 0.1, 0.1) == -1
    assert allowed_misses(22, 0.1, 0.1) == 0
    k = allowed_misses(200, 0.1, 0.05)
    assert binom.cdf(k, 200, 0.1) <= 0.05 < binom.cdf(k + 1, 200, 0.1)


def test_direct_and_hedged():
    rng = np.random.default_rng(0)
    fail_d, fail_h = [], []
    for _ in range(20000):
        y = rng.normal(size=30)
        fail_d.append(norm.cdf(direct(y, 0.1, 0.1)) > 0.1)
        fail_h.append(norm.cdf(hedged(0.0, y[:10])) > 0.1)
    assert abs(np.mean(fail_d) - binom.cdf(0, 30, 0.1)) < 0.01
    assert abs(np.mean(fail_h) - 0.9 ** 10) < 0.01


def test_transfer():
    rng = np.random.default_rng(1)
    bad = []
    for _ in range(300):
        groups = [rng.normal(rng.normal(), 1, 60) for _ in range(300)]
        t = transfer(groups, 0.1, 0.2, 0.1)
        bad.append(np.mean(norm.cdf(t - rng.normal(size=4000)) > 0.1) > 0.2)
    assert np.mean(bad) <= 0.12


def violation_rate(threshold, trials=600, groups=150, n=29, seed=2):
    rng = np.random.default_rng(seed)
    bad = []
    for _ in range(trials):
        x = np.sort(rng.normal(size=(groups, n)) + rng.normal(size=(groups, 1)), axis=1)
        t = threshold(x)
        # share of new generators whose miss rate exceeds 0.1
        bad.append(norm.cdf(t - norm.ppf(0.1)) > 0.1)
    return np.mean(bad)


def test_ratio():
    assert violation_rate(lambda x: ratio(x, 0.1, 0.1, 0.1, 2)) <= 0.12
    assert violation_rate(lambda x: ratio_any_k(x, 0.1, 0.1, 0.1)) <= 0.12
    rng = np.random.default_rng(3)
    for _ in range(200):
        x = np.sort(rng.normal(size=(120, 29)) + rng.normal(size=(120, 1)), axis=1)
        assert ratio(x, 0.1, 0.1, 0.1, 0) >= transfer(list(x), 0.1, 0.1, 0.1)


def test_split_quantiles():
    groups = [np.arange(29) + i for i in range(19)]
    # third smallest in each group, second smallest across the 19 groups
    assert split_quantiles(groups, 0.1, 0.1) == 3
    assert split_quantiles(groups[:5], 0.1, 0.1) == -np.inf


if __name__ == "__main__":
    test_allowed_misses()
    test_direct_and_hedged()
    test_transfer()
    test_ratio()
    test_split_quantiles()
    print("ok")
