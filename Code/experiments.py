import json
import math

import numpy as np
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

from certify import allowed_misses, direct, ratio, ratio_any_k, split_quantiles, transfer
from split import MIN_IMAGES, ROOT, load

DETECTORS = ["resnet", "clip", "spectrum"]
VARIANTS = ["base", "jpeg60", "resize"]
METHODS = ["fixed", "pooled", "weighted", "transfer", "quantiles", "ratio", "ratio_any"]
ALPHAS = [0.1, 0.2]
BETA = DELTA = LEVEL = 0.1
SIZES = [1, 2, 5, 10, 15, 20, 22, 30, 50, 100]
CALIBRATORS = [25, 50, 100, 200, 400]
ORDERS = range(9)
SPLITS = 1000
SAMPLE_SPLITS = 200


def miss_of(sorted_scores, t):
    return np.searchsorted(sorted_scores, t, side="left") / len(sorted_scores)


def weighted_quantile(groups, alpha):
    # each generator carries the same total weight
    s = np.concatenate(groups)
    w = np.concatenate([np.full(len(g), 1 / len(g)) for g in groups])
    order = np.argsort(s, kind="stable")
    bound = alpha * (len(groups) + 1) - 1
    i = np.searchsorted(np.cumsum(w[order]), bound + 1e-9, side="right")
    return s[order][i]


def subsample(groups, rng):
    # n images of every generator, each row sorted
    return np.sort([rng.choice(g, MIN_IMAGES, replace=False) for g in groups], axis=1)


def order_k(alpha):
    return math.floor(alpha * MIN_IMAGES)


def thresholds(subs, alpha, methods):
    # every method sees the same n images of each calibration generator
    make = {
        "fixed": lambda: 0.0,
        "pooled": lambda: direct(subs.ravel(), alpha, DELTA),
        "weighted": lambda: weighted_quantile(list(subs), alpha),
        "transfer": lambda: transfer(subs, alpha, BETA, DELTA),
        "quantiles": lambda: split_quantiles(subs, alpha, BETA),
        "ratio": lambda: ratio(subs, alpha, BETA, DELTA, order_k(alpha)),
        "ratio_any": lambda: ratio_any_k(subs, alpha, BETA, DELTA),
    }
    return {m: make[m]() for m in methods}


def rank(m, alpha):
    return max(1, allowed_misses(m, alpha, LEVEL) + 1)


def splits(n, k, count, seed):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        p = rng.permutation(n)
        yield p[:k], p[k:]


def summarise(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


def within_family(cal_pool, test_pool, others, real, alpha, k, count=SPLITS, methods=METHODS):
    ordered = [np.sort(g) for g in test_pool]
    far = [np.sort(g) for g in others]
    real = np.sort(real)
    rows = {m: [] for m in methods}
    rng = np.random.default_rng(5)
    for cal, test in splits(len(cal_pool), k, count, 2):
        t = thresholds(subsample([cal_pool[i] for i in cal], rng), alpha, methods)
        for m in methods:
            miss = np.array([miss_of(ordered[i], t[m]) for i in test])
            out = np.array([miss_of(g, t[m]) for g in far])
            covered = np.mean(miss <= alpha)
            rows[m].append({
                "covered": covered, "miss": miss.mean(), "split_ok": covered >= 1 - BETA,
                "false_alarm": 1 - miss_of(real, t[m]),
                "other_covered": np.mean(out <= alpha), "other_miss": out.mean(),
                "threshold": t[m],
            })
    result = {m: summarise(v) for m, v in rows.items()}
    per_split = {m: {key: [float(r[key]) for r in v] for key in ("covered", "false_alarm")}
                 for m, v in rows.items()}
    for m in methods:
        per = np.array([[miss_of(g, r["threshold"]) for g in far] for r in rows[m]])
        result[m]["family_miss"] = per.mean(0).tolist()
    return result, per_split


def order_sweep(pool, real, alpha, k, count=300):
    ordered = [np.sort(g) for g in pool]
    real = np.sort(real)
    rng = np.random.default_rng(6)
    rows = {j: [] for j in ORDERS}
    for cal, test in splits(len(pool), k, count, 2):
        subs = subsample([pool[i] for i in cal], rng)
        for j in ORDERS:
            t = ratio(subs, alpha, BETA, DELTA, j)
            covered = np.mean([miss_of(ordered[i], t) <= alpha for i in test])
            rows[j].append({"covered": covered, "split_ok": covered >= 1 - BETA,
                            "false_alarm": 1 - miss_of(real, t)})
    return [{"k": j, "gamma": float(binom.sf(j, MIN_IMAGES, alpha)), **summarise(v)}
            for j, v in rows.items()]


def with_samples(pool, others, real, alpha, k):
    real = np.sort(real)
    rng = np.random.default_rng(3)
    cells = {}
    for cal, test in splits(len(pool), k, SAMPLE_SPLITS, 4):
        t_r = ratio(subsample([pool[i] for i in cal], rng), alpha, BETA, DELTA, order_k(alpha))
        for group, members in (("family", [pool[i] for i in test]), ("other", others)):
            orders = [rng.permutation(len(g)) for g in members]
            for m in SIZES:
                if group == "family" and m > 20:
                    continue
                r = rank(m, alpha)
                need = allowed_misses(m, alpha, LEVEL) >= 0
                acc = {name: [] for name in ("ratio", "direct", "hedged")}
                for g, order in zip(members, orders):
                    y = np.partition(g[order[:m]], r - 1)[r - 1]
                    rest = np.sort(g[order[m:]])
                    whole = np.sort(g)
                    used = {"ratio": t_r, "direct": y if need else -np.inf, "hedged": min(t_r, y)}
                    for name, t in used.items():
                        miss = miss_of(rest, t)
                        acc[name].append((miss > alpha, miss, 1 - miss_of(real, t), y < t_r,
                                          miss_of(whole, t) > alpha))
                for name, v in acc.items():
                    cells.setdefault((group, m, name), []).append(np.mean(v, axis=0))
    out = []
    for (group, m, name), v in cells.items():
        violation, miss, alarm, changed, on_all = np.mean(v, axis=0)
        r = rank(m, alpha)
        out.append({"group": group, "m": m, "method": name, "rank": r,
                    "free_bound": float(binom.cdf(r - 1, m, alpha)),
                    "violation": violation, "miss": miss, "false_alarm": alarm,
                    "changed": changed, "violation_all_images": on_all})
    return out


def main():
    d = load()
    z = np.load(ROOT / "Results" / "scores.npz")
    names = list(d["other"])
    res = {"families": names,
           "family_size": [len(d["other"][n]) for n in names],
           "pool_size": len(d["pool"]), "real_test": len(d["real_test"]),
           "auc": {}, "within": [], "per_split": [], "orders": [], "samples": [],
           "calibrators": [], "shift": []}
    k = len(d["pool"]) // 2
    for det in DETECTORS:
        score = {v: z[f"{det}_{v}"].astype(float) for v in VARIANTS}
        pool = {v: [score[v][i] for i in d["pool"].values()] for v in VARIANTS}
        other = {v: [score[v][d["other"][n]] for n in names] for v in VARIANTS}
        real = {v: score[v][d["real_test"]] for v in VARIANTS}
        for v in VARIANTS:
            auc = lambda pos: float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(real[v]))],
                                                  np.r_[pos, real[v]]))
            res["auc"][f"{det}_{v}"] = {"pool": auc(np.concatenate(pool[v])),
                                        "families": [auc(g) for g in other[v]]}
        base = (pool["base"], other["base"], real["base"])
        for alpha in ALPHAS:
            r, per = within_family(pool["base"], pool["base"], other["base"], real["base"], alpha, k)
            res["within"].append({"detector": det, "alpha": alpha, "methods": r})
            res["per_split"].append({"detector": det, "alpha": alpha, "methods": per})
            res["orders"].append({"detector": det, "alpha": alpha,
                                  "rows": order_sweep(base[0], base[2], alpha, k)})
            res["samples"].append({"detector": det, "alpha": alpha,
                                   "cells": with_samples(*base, alpha, k)})
            for size in CALIBRATORS:
                r, _ = within_family(pool["base"], pool["base"], other["base"], real["base"], alpha,
                                     size, 300, ["transfer", "quantiles", "ratio"])
                res["calibrators"].append({"detector": det, "alpha": alpha, "k": size, "methods": r})
            print(det, alpha, "done", flush=True)
        for v in VARIANTS[1:]:
            for source in ("base", v):
                r, _ = within_family(pool[source], pool[v], other[v], real[v], 0.1, k, 300)
                res["shift"].append({"detector": det, "test": v, "calibration": source, "methods": r})
        print(det, "shift done", flush=True)
    (ROOT / "Results" / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
