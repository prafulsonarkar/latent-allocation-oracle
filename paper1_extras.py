"""
paper1_extras.py -- the two missing pieces of the Paper 1 draft (CPU only, a few minutes).

1. Worst-case analysis (Section V-C): for every codec-dataset pair at mean budget 64, under fixed, equal-distortion
   (ED), equal-slope (ES, oracle) and -- for our VAE -- c_norm allocation:
     mean      aggregate PSNR over all test images
     hard20    aggregate PSNR over the hardest 20% of images (highest MSE at the fixed budget; the SAME images for
               every rule, so the rules are compared on one set)
     p5        5th percentile of per-image PSNR
   with 95% bootstrap CIs for ES - ED (mean and hard20).
   -> paper1_out/table11_worst_case.csv
2. Figures (Dr. Sharma's rules: no titles, panel labels below, large sans fonts, one-line captions in LaTeX):
     fig_ceiling_vs_budget.pdf/png  -- oracle ceiling vs mean budget, colour = dataset, line style = codec
     fig_ed_vs_es_hist.pdf/png       -- latent sizes chosen by (a) ED and (b) ES, our VAE on CelebA

Run from D:\\new_vae_research:   python paper1_extras.py
Needs results/spectral_rd_<ds>_64.npz, odp_s256_<ds>.npz, karl_<ds>.npz, cnorm_<ds>_64.npz (whichever exist).
"""
import argparse, csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import spectral_rd_vae_test as srd
from paper1_figures import COLOR, MARKER, INK, MUTED, GRID, LABEL_FS, TICK_FS, LEGEND_FS, PANEL_FS, SEED, save, panel_label
from rule_test import equal_slope, equal_distortion


def cnorm_alloc(c, d_grid, d_avg):   # same rule as cnorm_analysis.cnorm_alloc (copied to avoid the opencv import)
    g = np.log(np.asarray(d_grid, float))
    lo, hi = 1e-3, 1e4
    for _ in range(100):
        s = np.sqrt(lo * hi)
        idx = np.abs(np.log(np.clip(s * (0.5 + c), d_grid[0], d_grid[-1]))[:, None] - g[None, :]).argmin(1)
        if np.asarray(d_grid)[idx].mean() > d_avg:
            hi = s
        else:
            lo = s
    return np.abs(np.log(np.clip(lo * (0.5 + c), d_grid[0], d_grid[-1]))[:, None] - g[None, :]).argmin(1)

B = 64
BUDGETS = [32, 48, 64, 96, 128]
NAMES = {"cifar10": "CIFAR-10", "celeba": "CelebA", "chestxray14": "ChestX-ray14"}
CODECS = [("spectral_rd_", "_64", "Ours", "-"), ("odp_s256_", "", "One-D-Piece", "--"), ("karl_", "", "KARL (fixed T)", ":"),
          ("flextok_", "", "FlexTok", "-.")]


def agg(m):
    return 10 * np.log10(1 / m.mean())


def load(path):
    z = np.load(path)
    te = np.random.default_rng(SEED).permutation(len(z["mse"]))
    te = te[len(te) // 2:]
    return z["mse"][te], z["d_grid"].astype(float), te


def summarise(cur, idx, hard):
    m = cur[np.arange(len(cur)), idx]
    return agg(m), agg(m[hard]), np.percentile(10 * np.log10(1 / m), 5)


def worst_case(cur, dg, extra, boot, rng):
    R = np.broadcast_to(dg, cur.shape).copy()
    i64 = list(dg).index(B)
    def all_rules(c):
        hard = c[:, i64] >= np.quantile(c[:, i64], 0.8)
        rules = {"fixed": np.full(len(c), i64), "ED": equal_distortion(c, R[:len(c)], B), "ES": equal_slope(c, R[:len(c)], B)}
        rules.update({k: f(c) for k, f in extra.items()})
        return {k: summarise(c, v, hard) for k, v in rules.items()}
    pt = all_rules(cur)
    d_mean, d_hard = [], []
    for _ in range(boot):
        ix = rng.integers(0, len(cur), len(cur))
        r = all_rules(cur[ix])
        d_mean.append(r["ES"][0] - r["ED"][0]); d_hard.append(r["ES"][1] - r["ED"][1])
    return pt, np.percentile(d_mean, [2.5, 97.5]), np.percentile(d_hard, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(1)
    rows, curves = [], []
    for pre, suf, codec, ls in CODECS:
        for ds in NAMES:
            p = os.path.join(a.results, f"{pre}{ds}{suf}.npz")
            if not os.path.exists(p):
                continue
            cur, dg, te = load(p)
            if B not in dg:
                continue
            c = None
            cp = os.path.join(a.results, f"cnorm_{ds}_64.npz")
            if codec == "Ours" and os.path.exists(cp):
                C = np.load(cp)
                if "c_three" in C.files and len(C["c_three"]) == len(np.load(p)["mse"]):
                    c = C["c_three"][te]
            pt, ci_m, ci_h = worst_case(cur, dg, {}, a.boot, rng)
            if c is not None:                                   # c_norm: point estimate (no bootstrap)
                i64 = list(dg).index(B)
                hard = cur[:, i64] >= np.quantile(cur[:, i64], 0.8)
                pt["c_norm"] = summarise(cur, cnorm_alloc(c, list(dg), B), hard)
            print(f"\n{codec} / {NAMES[ds]}  (n = {len(cur)}; hard20 = the 20% of images with the highest MSE at fixed {B})")
            print(f"  {'rule':8s} {'mean PSNR':>10s} {'hard20 PSNR':>12s} {'p5 PSNR':>9s}")
            for k, (mn, hd, p5) in pt.items():
                print(f"  {k:8s} {mn:10.2f} {hd:12.2f} {p5:9.2f}")
                rows.append([codec, NAMES[ds], len(cur), k, f"{mn:.3f}", f"{hd:.3f}", f"{p5:.3f}"])
            print(f"  ES - ED: mean {pt['ES'][0] - pt['ED'][0]:+.3f} dB [{ci_m[0]:+.3f}, {ci_m[1]:+.3f}] | "
                  f"hard20 {pt['ES'][1] - pt['ED'][1]:+.3f} dB [{ci_h[0]:+.3f}, {ci_h[1]:+.3f}]")
            rows.append([codec, NAMES[ds], len(cur), "ES-ED CI", f"{ci_m[0]:.3f}..{ci_m[1]:.3f}", f"{ci_h[0]:.3f}..{ci_h[1]:.3f}", ""])
            ceil = [agg(cur[np.arange(len(cur)), equal_slope(cur, np.broadcast_to(dg, cur.shape).copy(), b)])
                    - agg(cur[:, int(np.abs(dg - b).argmin())]) if (b in dg and b > dg[0]) else np.nan for b in BUDGETS]   # skip the grid minimum (no room to reallocate)
            curves.append((codec, ds, ls, ceil, cur, dg))
    with open(os.path.join(a.out, "table11_worst_case.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["codec", "dataset", "n_test", "rule", "mean_psnr", "hard20_psnr", "p5_psnr"])
        w.writerows(rows)

    # ---- Figure: ceiling vs budget (colour = dataset, line style = codec; direct labels at the right end)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for codec, ds, ls, ceil, _, _ in curves:
        x = [b for b, v in zip(BUDGETS, ceil) if np.isfinite(v)]
        y = [v for v in ceil if np.isfinite(v)]
        ax.plot(x, y, ls, color=COLOR[ds], marker=MARKER[ds], markersize=7, linewidth=2,
                label=f"{codec}, {NAMES[ds]}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS); ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlabel("Mean budget (latent dimensions / tokens)")
    ax.set_ylabel("Oracle ceiling (dB)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=LEGEND_FS - 1, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, "fig_ceiling_vs_budget")

    # ---- Figure: ED vs ES latent sizes, our VAE on CelebA (fall back to the first available pair)
    pick = next((c for c in curves if c[0] == "Ours" and c[1] == "celeba"), curves[0] if curves else None)
    if pick:
        codec, ds, _, _, cur, dg = pick
        R = np.broadcast_to(dg, cur.shape).copy()
        sizes = {"ED": dg[equal_distortion(cur, R, B)], "ES": dg[equal_slope(cur, R, B)]}
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, (k, lab) in zip(axs, (("ED", "(a) Equal distortion"), ("ES", "(b) Equal slope (oracle)"))):
            frac = [(sizes[k] == g).mean() * 100 for g in dg]
            ax.bar(range(len(dg)), frac, color=COLOR[ds], width=0.8, zorder=2)
            ax.grid(axis="x", visible=False)
            ax.set_xticks(range(len(dg))); ax.set_xticklabels([str(int(g)) for g in dg], rotation=0)
            ax.set_xlabel("Latent size assigned")
            panel_label(ax, lab)
        axs[0].set_ylabel("Images (%)")
        fig.subplots_adjust(wspace=0.08, bottom=0.25)
        save(fig, "fig_ed_vs_es_hist")
    print(f"\nsaved {a.out}/table11_worst_case.csv, fig_ceiling_vs_budget.(pdf|png), fig_ed_vs_es_hist.(pdf|png)")


if __name__ == "__main__":
    main()
