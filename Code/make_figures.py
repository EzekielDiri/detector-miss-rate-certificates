import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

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


def box(ax, x, y, w, h, text, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fill, ec="#333333", lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.2, linespacing=1.25)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "#333333", "shrinkA": 0, "shrinkB": 0})


def method():
    fig, ax = plt.subplots(figsize=(TWO, 2.35))
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 66)
    ax.axis("off")
    blue, green, sand = "#DCE8F7", "#DDF0E4", "#FBEBCB"
    box(ax, 2, 40, 40, 20, "$K$ calibration generators\n$n$ images of each,\nscored by the detector", blue)
    box(ax, 55, 40, 40, 20, "One order statistic\nper generator\n$\\tau_j$ = $(k{+}1)$th smallest score", blue)
    box(ax, 108, 40, 40, 20, "Binomial order statistic\nof $\\tau_1,\\ldots,\\tau_K$ at level\n$\\beta\\gamma$, $\\gamma=P(\\mathrm{Bin}(n,\\alpha)\\geq k{+}1)$",
        blue)
    box(ax, 161, 40, 36, 20, "Ratio threshold $t_R$\nvalid for a new\ngenerator with no\nimages from it", green)
    box(ax, 2, 6, 40, 20, "$m$ images of\nthe new generator", sand)
    box(ax, 55, 6, 40, 20, "$Y_{(r)}$ = $r$th smallest\nof their $m$ scores", sand)
    box(ax, 108, 6, 40, 20, "Hedged threshold\n$t_h=\\min(t_R,\\,Y_{(r)})$", green)
    box(ax, 161, 6, 36, 20, "Image flagged as\ngenerated if its\nscore $\\geq$ threshold", "#EEEEEE")
    for x in (43, 96, 149):
        arrow(ax, (x, 50), (x + 11, 50))
    for x in (43, 96):
        arrow(ax, (x, 16), (x + 11, 16))
    arrow(ax, (149, 16), (160, 16))
    arrow(ax, (179, 39), (179, 27))
    arrow(ax, (165, 39), (146, 27))
    save(fig, "method")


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
    fig, axes = plt.subplots(2, 3, figsize=(TWO, 3.5), sharey="row")
    for col, det in enumerate(DETECTORS):
        per = pick(res["per_split"], detector=det, alpha=0.1)["methods"]
        for row, key in enumerate(("covered", "false_alarm")):
            ax = axes[row, col]
            bp = ax.boxplot([per[m][key] for m in methods], whis=(5, 95), showfliers=False,
                            patch_artist=True, widths=0.6, medianprops={"color": "black", "lw": 0.9},
                            boxprops={"lw": 0.6}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
            for patch, m in zip(bp["boxes"], methods):
                patch.set_facecolor(COLOUR[m])
            ax.set_ylim(-0.04, 1.04)
            ax.grid(axis="y", lw=0.3, color="#DDDDDD")
            ax.set_axisbelow(True)
            if row == 0:
                ax.axhline(0.9, color="#B00020", lw=0.8, ls="--")
                ax.set_title(NAMES[det])
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels([LABEL[m] for m in methods], rotation=45, ha="right")
    axes[0, 0].set_ylabel("Test generators with\nmiss rate $\\leq$ 0.1")
    axes[1, 0].set_ylabel("False alarm rate\non real images")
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
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 1.9), sharey=True)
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
    histograms(res)
    splits(res)
    simulation()
    orders(res)
    calibrators(res)
    hedging(res)


if __name__ == "__main__":
    main()
