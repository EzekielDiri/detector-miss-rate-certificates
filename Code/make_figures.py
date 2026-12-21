import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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


def density(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / sd


def method():
    """Steps of the certificates, drawn with made-up scores."""
    rng = np.random.default_rng(7)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TWO, 2.0))

    for y, mean, tag in ((0, 1.0, "1"), (1, 0.3, "2"), (2, 1.5, "3"), (4, 0.7, "K")):
        scores = np.sort(rng.normal(mean, 1.1, 12))
        # keep the circles apart so the two below the bar can be counted
        for i in range(1, len(scores)):
            scores[i] = max(scores[i], scores[i - 1] + 0.34)
        a.plot(scores, np.full(len(scores), y), "o", ms=3, mfc="none", mec="#666666", mew=0.6)
        a.plot(scores[2], y, "|", ms=9, mew=1.8, color="black")
        a.text(scores[2], y - 0.27, f"$\\tau_{tag}$", ha="center", va="bottom", fontsize=7)
    a.set_yticks([0, 1, 2, 3, 4], ["1", "2", "3", "$\\vdots$", "$K$"])
    a.tick_params(axis="y", length=0)
    a.set_ylim(4.4, -0.9)
    a.set_ylabel("Calibration generator")
    a.set_title("1. One score per generator", fontsize=8)
    a.set_xlabel("Score\n(a)")

    kept = np.sort(rng.normal(0, 1.2, 284))
    t = kept[10]
    heights, _, _ = b.hist(kept, 30, color="#BBBBBB")
    b.axvline(t, color="black", lw=0.8)
    top = heights.max() * 1.45
    b.set_ylim(0, top)
    b.text(t + 0.15, top * 0.95, "$t_R$, the $(k^*+1)$th lowest", va="top", fontsize=7)
    b.set_ylabel("Count")
    b.set_title("2. Threshold from those scores", fontsize=8)
    b.set_xlabel("Kept scores $\\tau_j$\n(b)")

    x = np.linspace(-6, 6, 400)
    images = np.array([-1.5, -0.1, 0.9, 1.7, 2.9])
    t_r, t_h = -0.4, images.min()
    c.fill_between(x, density(x, -2.6, 1.1), color="#CCCCCC")
    c.plot(x, density(x, 1.4, 1.6), color="black", lw=0.9)
    c.plot(images, np.full(len(images), -0.05), "o", ms=3, color="black")
    c.axvline(t_r, color="black", lw=0.8)
    c.axvline(t_h, color="black", lw=0.8, ls="--")
    c.text(t_r + 0.2, 1.08, "$t_R$", va="top")
    c.text(t_h - 0.2, 1.08, "$t_h$", ha="right", va="top")
    c.text(-4.2, 0.62, "real", ha="right", fontsize=7)
    c.text(3.0, 0.43, "new\ngenerator", fontsize=7)
    c.annotate("flagged", (5.9, 0.88), (1.3, 0.88), va="center",
               arrowprops={"arrowstyle": "->", "lw": 0.6}, fontsize=7)
    c.set_ylim(-0.11, 1.12)
    c.set_yticks([])
    c.set_ylabel("Density")
    c.set_title("3. Lower it with new images", fontsize=8)
    c.set_xlabel("Score\n(c)")

    for ax in (a, b, c):
        ax.set_xticks([])
        ax.spines[["top", "right"]].set_visible(False)
    b.set_yticks([])
    fig.tight_layout(w_pad=1.5)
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
    axes[0].legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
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
