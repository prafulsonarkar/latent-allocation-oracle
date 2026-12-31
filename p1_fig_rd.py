"""
p1_fig_rd.py -- R-D curve figure for the Paper 1 revision (CPU only, results/*.npz).
(a) aggregate PSNR vs number of tokens for every codec-dataset pair
(b) per-image curves of our VAE on CelebA: median and 10-90% band within each quintile of MSE at 64 dims
    python p1_fig_rd.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paper1_figures import INK, MUTED, LABEL_FS, LEGEND_FS, PANEL_FS, SEED, DPI

OUT = "paper1_out"
NAMES = {"imagenet": "ImageNet", "cifar10": "CIFAR-10", "celeba": "CelebA", "chestxray14": "ChestX-ray14"}
COLOR = {"imagenet": "#7d4fc4", "cifar10": "#2a78d6", "celeba": "#eb6834", "chestxray14": "#1baf7a"}  # as fig_budget.py
MARKER = {"imagenet": "D", "cifar10": "o", "celeba": "s", "chestxray14": "^"}
CODECS = [("spectral_rd_", "_64", "Ours", "-"), ("odp_s256_", "", "One-D-Piece", "--"),
          ("karl_", "", "KARL (fixed budget)", ":"), ("flextok_", "", "FlexTok", "-.")]


def label_below(ax, text):
    ax.text(0.5, -0.24, text, transform=ax.transAxes, ha="center", va="top", fontsize=PANEL_FS, color=INK)


def test(path):
    z = np.load(path)
    te = np.random.default_rng(SEED).permutation(len(z["mse"]))
    te = te[len(te) // 2:]
    return z["mse"][te], z["d_grid"].astype(float)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    for pre, suf, codec, ls in CODECS:
        for ds in NAMES:
            p = f"results/{pre}{ds}{suf}.npz"
            if not os.path.exists(p):
                continue
            cur, dg = test(p)
            a.plot(dg, 10 * np.log10(1 / cur.mean(0)), ls, color=COLOR[ds], marker=MARKER[ds], markersize=5,
                   linewidth=1.6)
    a.set_xscale("log", base=2)
    a.set_xticks([8, 16, 32, 64, 128, 256]); a.set_xticklabels(["8", "16", "32", "64", "128", "256"])
    a.set_xlabel("Number of tokens or latent dimensions"); a.set_ylabel("Aggregate PSNR (dB)")
    a.axvline(64, color=MUTED, linewidth=1)
    hc = [Line2D([], [], color=INK, linestyle=ls, linewidth=1.6) for _, _, _, ls in CODECS]
    hd = [Line2D([], [], color=COLOR[d], marker=MARKER[d], linestyle="none", markersize=7) for d in NAMES]
    fig.legend(hc + hd, [c for _, _, c, _ in CODECS] + list(NAMES.values()), ncol=4, frameon=False,
               fontsize=LEGEND_FS, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    label_below(a, "(a)")

    cur, dg = test("results/spectral_rd_celeba_64.npz")
    i64 = list(dg).index(64)
    q = np.digitize(cur[:, i64], np.quantile(cur[:, i64], [0.2, 0.4, 0.6, 0.8]))
    shades = plt.cm.Oranges(np.linspace(0.35, 0.95, 5))
    for k in range(5):
        ps = 10 * np.log10(1 / cur[q == k])
        lo, med, hi = np.percentile(ps, [10, 50, 90], axis=0)
        b.fill_between(dg, lo, hi, color=shades[k], alpha=0.18, linewidth=0)
        b.plot(dg, med, color=shades[k], marker="s", markersize=4,
               label=f"Q{k + 1}" + (" (easiest)" if k == 0 else " (hardest)" if k == 4 else ""))
    b.set_xscale("log", base=2)
    b.set_xticks([8, 16, 32, 64, 128, 256]); b.set_xticklabels(["8", "16", "32", "64", "128", "256"])
    b.set_xlabel("Number of latent dimensions"); b.set_ylabel("Per-image PSNR (dB)")
    b.axvline(64, color=MUTED, linewidth=1)
    b.legend(title="MSE quintile at 64", fontsize=10, title_fontsize=10, frameon=False, loc="upper left")
    label_below(b, "(b)")
    fig.subplots_adjust(wspace=0.25)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_rd_curves.{ext}"), dpi=DPI, bbox_inches="tight")
    print("saved paper1_out/fig_rd_curves.(pdf|png)")


if __name__ == "__main__":
    main()
