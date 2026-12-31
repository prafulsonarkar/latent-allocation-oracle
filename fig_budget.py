"""
fig_budget.py -- Fig. 2: oracle ceiling against mean budget for all 12 codec-dataset pairs (CPU, ~1 min).
Uses exactly the oracle of make_tables.py (hi side of the bisection, mean size never above B) on the same test halves,
so the B = 64 points equal Table 2.     python fig_budget.py  -> paper1_out/fig_ceiling_vs_budget.(pdf|png) + .csv
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_tables as MT
from paper1_figures import INK, MUTED, GRID, LABEL_FS, TICK_FS, LEGEND_FS, PANEL_FS, DPI

BUDGETS = [32, 48, 64, 96, 128]
COLOR = {"imagenet": "#7d4fc4", "cifar10": "#2a78d6", "celeba": "#eb6834", "chestxray14": "#1baf7a"}
MARKER = {"imagenet": "D", "cifar10": "o", "celeba": "s", "chestxray14": "^"}
NAMES = {"imagenet": "ImageNet", "cifar10": "CIFAR-10", "celeba": "CelebA", "chestxray14": "ChestX-ray14"}
CODECS = [("Ours", "spectral_rd_", "_64"), ("One-D-Piece", "odp_s256_", ""), ("KARL (fixed budget)", "karl_", ""),
          ("FlexTok", "flextok_", "")]
UPSCALED = {"odp_s256_", "karl_", "flextok_"}


def ceiling(D, dg, b):
    R = np.broadcast_to(dg, D.shape)
    return MT.agg(MT.pick(D, MT.equal_slope(D, R, b))) - MT.agg(D[:, list(dg).index(b)])


def main():
    out = "paper1_out"; os.makedirs(out, exist_ok=True)
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    rows = []
    for k, (ax, (codec, pre, suf)) in enumerate(zip(axs, CODECS)):
        for ds in NAMES:
            p = os.path.join("results", f"{pre}{ds}{suf}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p); D = z["mse"]; dg = z["d_grid"].astype(float)
            D = D[MT.split(len(D))[1]]
            bs = [b for b in BUDGETS if b in dg and b > dg[0]]          # no room to reallocate at the grid minimum
            ys = [ceiling(D, dg, b) for b in bs]
            lab = NAMES[ds]
            ax.plot(bs, ys, "-", color=COLOR[ds], marker=MARKER[ds], markersize=6, linewidth=2, label=lab)
            rows += [[codec, NAMES[ds], b, f"{y:.3f}"] for b, y in zip(bs, ys)]
        ax.set_xscale("log", base=2); ax.set_xticks(BUDGETS); ax.set_xticklabels([str(b) for b in BUDGETS])
        ax.minorticks_off(); ax.tick_params(labelsize=TICK_FS, colors=INK)
        ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("Mean budget", fontsize=LABEL_FS, color=INK)
        ax.text(0.5, -0.33, f"({'abcd'[k]}) {codec}", transform=ax.transAxes, ha="center", va="top",
                fontsize=PANEL_FS, color=INK)
    axs[0].set_ylabel("Oracle ceiling (dB)", fontsize=LABEL_FS, color=INK)
    axs[0].set_ylim(0, 0.95)
    hs = {}
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(l, h)
    order = ["ImageNet", "CIFAR-10", "CelebA", "ChestX-ray14"]
    fig.legend([hs[l] for l in order], order, frameon=False, fontsize=LEGEND_FS, ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, 1.06))
    fig.subplots_adjust(wspace=0.08, bottom=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_ceiling_vs_budget.{ext}"), dpi=DPI, bbox_inches="tight")
    with open(os.path.join(out, "fig_ceiling_vs_budget.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["codec", "dataset", "budget", "ceiling_db"]); w.writerows(rows)
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
