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
from paper1_figures import COLOR, MARKER, INK, MUTED, LABEL_FS, LEGEND_FS, PANEL_FS, SEED, panel_label, DPI

OUT = "paper1_out"
NAMES = {"cifar10": "CIFAR-10", "celeba": "CelebA", "chestxray14": "ChestX-ray14"}
CODECS = [("spectral_rd_", "_64", "Ours", "-"), ("odp_s256_", "", "One-D-Piece", "--"), ("karl_", "", "KARL (fixed T)", ":"),
          ("flextok_", "", "FlexTok", "-.")]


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
            a.plot(dg, 10 * np.log10(1 / cur.mean(0)), ls, color=COLOR[ds], marker=MARKER[ds], markersize=6,
                   label=f"{codec}, {NAMES[ds]}")
    a.set_xscale("log", base=2)
    a.set_xticks([8, 16, 32, 64, 128, 256]); a.set_xticklabels(["8", "16", "32", "64", "128", "256"])
    a.set_xlabel("Number of tokens or latent dimensions"); a.set_ylabel("Aggregate PSNR (dB)")
    a.axvline(64, color=MUTED, linewidth=1)
    a.legend(fontsize=11, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(1.1, -0.3))
    panel_label(a, "(a)")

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
    b.legend(title="MSE quintile at 64\n(line: median; band: 10-90%)", fontsize=11, title_fontsize=11, frameon=False, loc="upper left")
    panel_label(b, "(b)")
    fig.subplots_adjust(wspace=0.25)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_rd_curves.{ext}"), dpi=DPI, bbox_inches="tight")
    print("saved paper1_out/fig_rd_curves.(pdf|png)")


if __name__ == "__main__":
    main()
