import math

import numpy as np
from scipy.stats import binom


def allowed_misses(n, eps, level):
    # largest k with P(Bin(n, eps) <= k) <= level, -1 if there is none
    return int(np.searchsorted(binom.cdf(np.arange(n + 1), n, eps), level, side="right")) - 1


def direct(scores, alpha, level):
    k = allowed_misses(len(scores), alpha, level)
    return -np.inf if k < 0 else np.partition(scores, k)[k]


def transfer(groups, alpha, beta, delta):
    # two level bound of Park et al. with the failure budget halved
    tau = np.array([direct(g, alpha, beta / 2) for g in groups])
    return direct(tau, beta / 2, delta)


def ratio(samples, alpha, beta, delta, k):
    # samples: one row of n sorted scores per calibration generator
    gamma = binom.sf(k, samples.shape[1], alpha)
    return direct(samples[:, k], beta * gamma, delta)


def ratio_any_k(samples, alpha, beta, delta):
    # valid for a k chosen from the data
    top = math.ceil(alpha * samples.shape[1]) + 1
    return max(ratio(samples, alpha, beta, delta / (top + 1), k) for k in range(top + 1))


def split_quantiles(groups, alpha, beta):
    # quantile of quantiles of Duchi et al.
    tau = []
    for g in groups:
        j = math.floor(alpha * (len(g) + 1) + 1e-9)
        tau.append(np.partition(g, j - 1)[j - 1] if j else -np.inf)
    j = math.floor(beta * (len(tau) + 1) + 1e-9)
    return np.sort(tau)[j - 1] if j else -np.inf


def hedged(threshold, sample, r=1):
    return min(threshold, np.partition(sample, r - 1)[r - 1])


def miss(scores, t):
    return float(np.mean(scores < t))
