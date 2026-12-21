import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

from certify import allowed_misses
from experiments import splits as splits_of, subsample
from split import ROOT, load

OUT = ROOT / "Figures"
ONE, TWO = 3.45, 7.1
DETECTORS = ["resnet", "clip", "spectrum"]
NAMES = {"resnet": "ResNet-18", "clip": "CLIP linear", "spectrum": "Spectrum linear"}
LABEL = {"fixed": "Score 0", "pooled": "Pooled", "weighted": "HCP", "transfer": "Union bound",
         "quantiles": "Quantiles", "ratio": "Ratio (ours)"}
COLOUR = {"fixed": "#999999", "pooled": "#E69F00", "weighted": "#CC79A7", "transfer": "#009E73",
          "quantiles": "#56B4E9", "ratio": "#0033A0"}
STYLE = {"fixed": "-", "pooled": "--", "transfer": "-.", "quantiles": ":", "ratio": "-"}
MARK = {"pooled": "s", "transfer": "^", "quantiles": "D", "ratio": "o"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "lines.markersize": 3.5, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def pick(rows, **want):
    return next(r for r in rows if all(r[k] == v for k, v in want.items()))


def method():
    d = load()
    s = np.load(ROOT / "Results" / "scores.npz")["clip_base"].astype(float)
    pool = [s[i] for i in d["pool"].values()]
    cal, _ = next(splits_of(len(pool), len(pool) // 2, 1, 2))
    subs = subsample([pool[i] for i in cal], np.random.default_rng(5))
    k, n = 2, subs.shape[1]
    tau = np.sort(subs[:, k])
    level = 0.1 * binom.sf(k, n, 0.1)
    order = allowed_misses(len(tau), level, 0.1) + 1
    t_r = tau[order - 1]
    glide = s[d["other"]["glide"]]
    few = glide[np.random.default_rng(3).choice(len(glide), 22, replace=False)]
    t_h = min(t_r, np.sort(few)[0])
    real = s[d["real_test"]]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TWO, 2.1), sharex=True)
    rows = np.random.default_rng(4).choice(len(subs), 8, replace=False)
    for y, j in enumerate(rows, 1):
        a.plot(subs[j], np.full(n, y), "o", ms=2.2, mfc="none", mec="#777777", mew=0.5)
        a.plot(subs[j, k], y, "|", ms=9, mew=1.6, color="black")
    a.set_yticks(range(1, 9))
    a.set_ylim(0.3, 8.7)
    a.invert_yaxis()
    a.set_ylabel("Calibration generator")

    b.step(tau, np.arange(1, len(tau) + 1), where="post", color="black", lw=1)
    b.plot([-11, t_r, t_r], [order, order, -8], color="#555555", lw=0.7, ls=":")
    b.plot(t_r, order, "o", ms=4, color="black")
    b.annotate("$t_R$", (t_r, order), (t_r - 4.3, 75), arrowprops={"arrowstyle": "-", "lw": 0.5})
    b.set_ylim(-8, 292)
    b.set_ylabel("Order of $\\tau_j$")

    hi = np.ceil(max(subs[rows].max(), glide.max())) + 0.5
    bins = np.linspace(-11, hi, 80)
    c.hist(real, bins, density=True, color="#BBBBBB", label="Real")
    c.hist(glide, bins, density=True, histtype="step", color="black", lw=0.8, label="GLIDE")
    top = c.get_ylim()[1] * 1.3
    c.set_ylim(0, top)
    for t, style, name, side in ((t_r, "-", "$t_R$", "left"), (t_h, "--", "$t_h$", "right")):
        c.axvline(t, color="black", lw=0.8, ls=style)
        c.text(t + (0.25 if side == "left" else -0.25), top * 0.96, name, ha=side, va="top")
    c.set_yticks([])
    c.set_ylabel("Density")
    c.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), handlelength=1.2)

    a.set_xlim(-11, hi)
    for ax, tag in zip((a, b, c), "abc"):
        ax.set_xlabel(f"Detector score\n({tag})")
    fig.tight_layout(w_pad=1.2)
    save(fig, "method")


def samples():
    images = np.load(ROOT / "Data" / "images224.npy", mmap_mode="r")
    rows = (("Real", (18129, 6155, 6082, 14097), None),
            ("Pool", (2731, 4930, 50315, 29333), None),
            ("Outside", (61049, 69254, 67896, 67534), ("DiT", "BigGAN", "GLIDE", "StyleGANXL")))
    fig, axes = plt.subplots(3, 4, figsize=(ONE, 2.72))
    for line, (label, picks, names) in zip(axes, rows):
        for i, (ax, idx) in enumerate(zip(line, picks)):
            ax.imshow(np.array(images[idx]))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if names:
                ax.set_xlabel(names[i], fontsize=7, labelpad=2)
        line[0].set_ylabel(label)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, "samples")


def histograms(res):
    d = load()
    z = np.load(ROOT / "Results" / "scores.npz")
    pool = np.concatenate(list(d["pool"].values()))
    other = np.concatenate(list(d["other"].values()))
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 1.85))
    for ax, det in zip(axes, DETECTORS):
        s = z[f"{det}_base"].astype(float)
        methods = pick(res["within"], detector=det, alpha=0.1)["methods"]
        marks = [methods[m]["threshold"] for m in ("pooled", "quantiles", "ratio", "transfer")]
        lo = min(np.quantile(s, 0.003), min(marks)) - 0.3
        hi = np.quantile(s, 0.995)
        bins = np.linspace(lo, hi, 60)
        for idx, colour, label in ((d["real_test"], "#009E73", "Real"),
                                   (pool, "#0033A0", "Diffusion pool"),
                                   (other, "#D55E00", "Outside generators")):
            ax.hist(s[idx], bins, density=True, histtype="step", color=colour, lw=0.9, label=label)
        for m in ("pooled", "quantiles", "ratio", "transfer"):
            ax.axvline(methods[m]["threshold"], color="black", lw=0.8, ls=STYLE[m], label=LABEL[m] + " threshold")
        ax.set_title(NAMES[det])
        ax.set_xlabel("Detector score")
        ax.set_yticks([])
    axes[0].set_ylabel("Density")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(w_pad=0.6)
    save(fig, "scores")


def splits(res):
    methods = ["fixed", "pooled", "weighted", "transfer", "quantiles", "ratio"]
    fig, axes = plt.subplots(2, 3, figsize=(TWO, 2.0), sharey="row")
    for col, det in enumerate(DETECTORS):
        per = pick(res["per_split"], detector=det, alpha=0.1)["methods"]
        for row, key in enumerate(("covered", "false_alarm")):
            ax = axes[row, col]
            bp = ax.boxplot([per[m][key] for m in methods], whis=(5, 95), showfliers=False,
                            patch_artist=True, widths=0.6, medianprops={"color": "black", "lw": 0.9},
                            boxprops={"lw": 0.6}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
            for patch, m in zip(bp["boxes"], methods):
                patch.set_facecolor(COLOUR[m])
            ax.set_ylim(-0.06, 1.06)
            ax.set_yticks([0, 0.5, 1])
            ax.grid(axis="y", lw=0.3, color="#DDDDDD")
            ax.set_axisbelow(True)
            if row == 0:
                ax.axhline(0.9, color="#B00020", lw=0.8, ls="--")
                ax.set_title(NAMES[det])
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels([LABEL[m] for m in methods], rotation=45, ha="right")
    axes[0, 0].set_ylabel("Share within\nlevel")
    axes[1, 0].set_ylabel("False alarm\nrate")
    fig.tight_layout(w_pad=0.5, h_pad=0.6)
    save(fig, "splits")


def simulation():
    rows = json.loads((ROOT / "Results" / "simulation.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(ONE, 2.8), sharex=True)
    for m in ("pooled", "transfer", "quantiles", "ratio"):
        sel = [r for r in rows if r["method"] == m]
        x = [r["spread"] for r in sel]
        for ax, key in zip(axes, ("coverage", "confidence")):
            ax.plot(x, [r[key] for r in sel], color=COLOUR[m], marker=MARK[m], label=LABEL[m])
    for ax, text in zip(axes, ("Mean share with\nmiss rate $\\leq$ 0.1",
                               "Share of calibrations\nreaching 0.9")):
        ax.axhline(0.9, color="#B00020", lw=0.8, ls="--")
        ax.set_ylabel(text)
        ax.grid(lw=0.3, color="#DDDDDD")
    axes[0].set_ylim(0.55, 1.02)
    axes[1].set_ylim(-0.04, 1.06)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(x, [f"{v:g}" for v in x])
    axes[1].set_xlabel("Standard deviation between generator means")
    axes[0].legend(ncol=2, loc="lower right")
    fig.tight_layout(h_pad=0.5)
    save(fig, "simulation")


def orders(res):
    fig, axes = plt.subplots(2, 1, figsize=(ONE, 3.1), sharex=True, sharey=True)
    colours = {"resnet": "#0033A0", "clip": "#009E73", "spectrum": "#D55E00"}
    marks = {"resnet": "o", "clip": "s", "spectrum": "^"}
    for ax, alpha in zip(axes, (0.1, 0.2)):
        for det in DETECTORS:
            rows = pick(res["orders"], detector=det, alpha=alpha)["rows"]
            ax.plot([r["k"] for r in rows], [r["false_alarm"] for r in rows], color=colours[det],
                    marker=marks[det], label=NAMES[det])
        ax.axvline(int(alpha * 29), color="#555555", lw=0.8, ls=":")
        ax.set_title(f"$\\alpha$ = {alpha}")
        ax.set_ylabel("False alarm rate")
        ax.grid(lw=0.3, color="#DDDDDD")
    axes[0].set_ylim(-0.02, 1.06)
    axes[1].set_xlabel("Order $k$ of the calibration statistic")
    fig.tight_layout(h_pad=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    save(fig, "orders")


def calibrators(res):
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 1.65), sharey=True)
    for ax, det in zip(axes, DETECTORS):
        rows = [r for r in res["calibrators"] if r["detector"] == det and r["alpha"] == 0.1]
        x = [r["k"] for r in rows]
        for m in ("transfer", "quantiles", "ratio"):
            ax.plot(x, [r["methods"][m]["false_alarm"] for r in rows], color=COLOUR[m], marker=MARK[m],
                    label=LABEL[m])
        ax.set_title(NAMES[det])
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
        ax.set_xlabel("Calibration generators $K$")
        ax.set_ylim(-0.04, 1.05)
        ax.grid(lw=0.3, color="#DDDDDD")
    axes[0].set_ylabel("False alarm rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout(w_pad=0.5)
    save(fig, "calibrators")


def hedging(res):
    fig, axes = plt.subplots(2, 1, figsize=(ONE, 3.2), sharex=True)
    colours = {"resnet": "#0033A0", "clip": "#009E73"}
    for det, mark in (("resnet", "o"), ("clip", "s")):
        cells = [c for c in pick(res["samples"], detector=det, alpha=0.1)["cells"] if c["group"] == "other"]
        hedged = sorted((c for c in cells if c["method"] == "hedged"), key=lambda c: c["m"])
        x = [c["m"] for c in hedged]
        for ax, key in zip(axes, ("violation", "false_alarm")):
            ax.plot(x, [c[key] for c in hedged], color=colours[det], marker=mark, label=NAMES[det])
        alone = pick(cells, method="ratio", m=1)
        axes[1].axhline(alone["false_alarm"], color=colours[det], lw=0.8, ls=":")
    axes[0].plot(x, [c["free_bound"] for c in hedged], color="black", ls="--", lw=0.9, label="Bound $F(r-1;m,\\alpha)$")
    axes[0].set_ylabel("Generators with\nmiss rate > 0.1")
    axes[1].set_ylabel("False alarm rate\non real images")
    for ax in axes:
        ax.set_ylim(-0.03, 1.03)
        ax.grid(lw=0.3, color="#DDDDDD")
    axes[1].set_xscale("log")
    axes[1].set_xticks([1, 2, 5, 10, 22, 50, 100], ["1", "2", "5", "10", "22", "50", "100"])
    axes[1].minorticks_off()
    axes[1].set_xlabel("Images $m$ from the new generator")
    axes[0].legend(loc="upper right")
    fig.tight_layout(h_pad=0.5)
    save(fig, "hedging")


def main():
    OUT.mkdir(exist_ok=True)
    res = json.loads((ROOT / "Results" / "results.json").read_text())
    method()
    if (ROOT / "Data" / "images224.npy").exists():
        samples()
    histograms(res)
    splits(res)
    simulation()
    orders(res)
    calibrators(res)
    hedging(res)


if __name__ == "__main__":
    main()
