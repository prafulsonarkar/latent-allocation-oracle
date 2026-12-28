"""
paper1_figures.py -- tables and figures for Paper 1 (the allocation-ceiling analysis paper),
built only from the saved results/*.npz files. No GPU, no model loading.

Inputs (from nested_vae_spectral.py eval / rate):
  results/spectral_rd_{cifar10,celeba,chestxray14}_64.npz     required
  results/rate_{cifar10,celeba,chestxray14}_64.npz            optional (Table 2)

Outputs (paper1_out/):
  table1_ceiling.csv / .tex     per dataset: spreads, rho(alpha,k), fixed / spectral / oracle PSNR
  table2_rate.csv / .tex        per HF quintile: KL at fixed d (only if rate files exist)
  table3_ceiling_budget.csv     oracle ceiling at several mean budgets
  fig1_rd_curves.(pdf|png)      PSNR vs d per dataset, median and 10-90% band over images
  fig2_ceiling_budget.(pdf|png) oracle ceiling vs mean budget
  fig3_ceiling_spread.(pdf|png) ceiling vs spread of k (3 points - descriptive only)
  fig4_alpha_k.(pdf|png)        alpha vs k per dataset, small multiples

Figure style follows the thesis rules: no titles above figures, panel labels below panels,
large fonts set by named constants, 300 dpi.

  python paper1_figures.py
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import spectral_rd_vae_test as srd

# ------------------------------------------------------------------ style (named constants)
LABEL_FS, TICK_FS, LEGEND_FS, PANEL_FS, ANNOT_FS = 13, 11, 11, 13, 10
DPI = 300
DATASETS = [("cifar10", "CIFAR-10"), ("celeba", "CelebA"), ("chestxray14", "ChestX-ray14")]
COLOR = {"cifar10": "#2a78d6", "celeba": "#eb6834", "chestxray14": "#1baf7a"}   # validated, fixed order
MARKER = {"cifar10": "o", "celeba": "s", "chestxray14": "^"}                   # secondary encoding
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BUDGETS = [32, 48, 64, 96, 128]
D_AVG, SEED = 64, 0
OUT = "paper1_out"

plt.rcParams.update({"font.family": "sans-serif", "font.size": TICK_FS, "axes.labelsize": LABEL_FS,
                     "xtick.labelsize": TICK_FS, "ytick.labelsize": TICK_FS, "legend.fontsize": LEGEND_FS,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})


def agg_psnr(curves, idx):
    m = curves[np.arange(len(idx)), idx]
    return 10 * np.log10(1 / m.mean())


def analyse_quiet(z):
    """Same computation and split as spectral_rd_vae_test.analyse, returned as numbers."""
    alpha, logvar, band, mse = z["alpha"], z["logvar"], z["band"], z["mse"]
    grid = z["d_grid"].tolist()
    fit_idx = [i for i, d in enumerate(grid) if 16 <= d <= 256]
    k, la = srd.fit_power(mse, grid, fit_idx)
    perm = np.random.default_rng(SEED).permutation(len(alpha))
    cal, te = perm[: len(perm) // 2], perm[len(perm) // 2:]
    c1, c0 = np.polyfit(alpha[cal], k[cal], 1)
    X = lambda ix: np.c_[np.ones(len(ix)), logvar[ix], alpha[ix], band[ix]]
    B = np.linalg.lstsq(X(cal), la[cal], rcond=None)[0]
    dg = np.asarray(grid, float)
    pred = np.exp(X(te) @ B)[:, None] * dg[None, :] ** (-np.clip(c0 + c1 * alpha[te], 0.02, None)[:, None])
    cur = mse[te]

    def at(d_avg):
        fixed = np.full(len(te), int(np.abs(dg - d_avg).argmin()))
        return (agg_psnr(cur, fixed), agg_psnr(cur, srd.lagrange_alloc(pred, grid, d_avg)),
                agg_psnr(cur, srd.lagrange_alloc(cur, grid, d_avg)))

    f, s, o = at(D_AVG)
    return dict(n=len(alpha), alpha_m=alpha.mean(), alpha_sd=alpha.std(), k_m=k.mean(), k_sd=k.std(),
                rho=spearmanr(alpha[te], k[te]).correlation, fixed=f, spectral=s, oracle=o,
                ceiling=o - f, captured=(s - f) / max(o - f, 1e-9),
                budgets={b: (lambda r: r[2] - r[0])(at(b)) for b in BUDGETS},
                k=k, alpha=alpha, mse=mse, grid=grid)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def panel_label(ax, s):
    ax.text(0.5, -0.30, s, transform=ax.transAxes, ha="center", va="top", fontsize=PANEL_FS, color=INK)


def main():
    os.makedirs(OUT, exist_ok=True)
    R = {}
    for key, name in DATASETS:
        p = f"results/spectral_rd_{key}_64.npz"
        if os.path.exists(p):
            R[key] = analyse_quiet(np.load(p))
        else:
            print("missing", p)
    if not R:
        raise SystemExit("no results/spectral_rd_*.npz found - run from the folder that contains results/")
    names = dict(DATASETS)

    # ---------------- Table 1
    cols = ["dataset", "n", "alpha_mean", "alpha_sd", "k_mean", "k_sd", "rho_alpha_k",
            f"fixed_psnr_d{D_AVG}", "spectral_psnr", "oracle_psnr", "oracle_ceiling_dB", "share_captured"]
    rows = [[names[k], r["n"], r["alpha_m"], r["alpha_sd"], r["k_m"], r["k_sd"], r["rho"], r["fixed"],
             r["spectral"], r["oracle"], r["ceiling"], r["captured"]] for k, r in R.items()]
    with open(os.path.join(OUT, "table1_ceiling.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        w.writerows([[r[0], r[1]] + [f"{v:.3f}" for v in r[2:]] for r in rows])
    with open(os.path.join(OUT, "table1_ceiling.tex"), "w") as f:
        f.write("\\begin{tabular}{lccccccc}\n\\hline\n"
                "Dataset & $\\alpha$ & $k$ & $\\rho(\\alpha,k)$ & Fixed & Spectral & Oracle & Ceiling \\\\\n"
                " & mean $\\pm$ sd & mean $\\pm$ sd & & (dB) & (dB) & (dB) & (dB) \\\\\n\\hline\n")
        for r in rows:
            f.write(f"{r[0]} & {r[2]:.2f} $\\pm$ {r[3]:.2f} & {r[4]:.3f} $\\pm$ {r[5]:.3f} & {r[6]:.2f} & "
                    f"{r[7]:.2f} & {r[8]:.2f} & {r[9]:.2f} & +{r[10]:.2f} \\\\\n")
        f.write(f"\\hline\n\\end{{tabular}}\n% mean budget d = {D_AVG}; test half (seed {SEED}); "
                f"aggregate PSNR\n")

    # ---------------- Table 3: ceiling vs budget
    with open(os.path.join(OUT, "table3_ceiling_budget.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dataset"] + [f"d_avg={b}" for b in BUDGETS])
        for k, r in R.items():
            w.writerow([names[k]] + [f"{r['budgets'][b]:.3f}" for b in BUDGETS])

    # ---------------- Table 2: rate (optional)
    rate_rows = []
    for key, name in DATASETS:
        p = f"results/rate_{key}_64.npz"
        if not os.path.exists(p):
            continue
        z = np.load(p)
        q = np.digitize(z["hf"], np.quantile(z["hf"], [.2, .4, .6, .8]))
        kl = [z["kl_d"][q == j].mean() for j in range(5)]
        rate_rows.append([name, int(z["d"]), spearmanr(z["hf"], z["kl_d"]).correlation] + kl + [kl[4] / kl[0]])
    if rate_rows:
        with open(os.path.join(OUT, "table2_rate.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "d", "rho_hf_kl", "KL_Q1", "KL_Q2", "KL_Q3", "KL_Q4", "KL_Q5", "Q5_over_Q1"])
            w.writerows([[r[0], r[1]] + [f"{v:.3f}" for v in r[2:]] for r in rate_rows])
        with open(os.path.join(OUT, "table2_rate.tex"), "w") as f:
            f.write("\\begin{tabular}{lcccccccc}\n\\hline\nDataset & $d$ & $\\rho$(HF, KL) & Q1 & Q2 & Q3 & Q4 & "
                    "Q5 & Q5/Q1 \\\\\n\\hline\n")
            for r in rate_rows:
                f.write(f"{r[0]} & {r[1]} & {r[2]:.2f} & " + " & ".join(f"{v:.0f}" for v in r[3:8]) +
                        f" & {r[8]:.2f}$\\times$ \\\\\n")
            f.write("\\hline\n\\end{tabular}\n% KL in nats at a fixed number of dims; quintiles by "
                    "high-frequency energy fraction\n")

    # ---------------- Fig 1: R-D curves, median + 10-90 band
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for key, r in R.items():
        ps = 10 * np.log10(1 / r["mse"])
        g = np.asarray(r["grid"])
        med, lo, hi = np.median(ps, 0), np.percentile(ps, 10, 0), np.percentile(ps, 90, 0)
        ax.fill_between(g, lo, hi, color=COLOR[key], alpha=0.15, linewidth=0)
        ax.plot(g, med, color=COLOR[key], marker=MARKER[key], markersize=6,
                markeredgecolor="white", markeredgewidth=1.2, label=names[key])
        ax.annotate(names[key], (g[-1], med[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=ANNOT_FS, color=INK)
    ax.set_xscale("log", base=2)
    ticks = [d for d in R[next(iter(R))]["grid"] if d in (8, 16, 32, 64, 128, 256)]
    ax.set_xticks(ticks); ax.set_xticklabels([str(d) for d in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Latent dimensions d"); ax.set_ylabel("PSNR (dB)")   # direct labels replace a legend
    save(fig, "fig1_rd_curves")

    # ---------------- Fig 2: ceiling vs budget
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for key, r in R.items():
        ax.plot(BUDGETS, [r["budgets"][b] for b in BUDGETS], color=COLOR[key], marker=MARKER[key],
                markersize=7, markeredgecolor="white", markeredgewidth=1.2, label=names[key])
    ax.set_xscale("log", base=2); ax.set_xticks(BUDGETS); ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Mean latent budget (dims per image)"); ax.set_ylabel("Oracle gain over fixed d (dB)")
    ax.legend(frameon=False)
    save(fig, "fig2_ceiling_budget")

    # ---------------- Fig 3: ceiling vs spread of k (and alpha)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for ax, (field, xl, lab) in zip(axes, [("k_sd", "Spread of k across images (sd)", "(a)"),
                                           ("alpha_sd", "Spread of α across images (sd)", "(b)")]):
        for key, r in R.items():
            ax.scatter(r[field], r["ceiling"], s=70, color=COLOR[key], marker=MARKER[key],
                       edgecolor="white", linewidth=1.2, zorder=3)
            ax.annotate(names[key], (r[field], r["ceiling"]), xytext=(0, -16), textcoords="offset points",
                        ha="center", fontsize=ANNOT_FS, color=INK)
        xs = [r[field] for r in R.values()]
        pad = 0.25 * (max(xs) - min(xs) + 1e-9)
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_xlabel(xl); ax.set_ylabel(f"Oracle ceiling at d = {D_AVG} (dB)")
        ax.set_ylim(0, 1.2 * max(r["ceiling"] for r in R.values()))
        panel_label(ax, lab)
    fig.tight_layout()
    save(fig, "fig3_ceiling_spread")

    # ---------------- Fig 4: alpha vs k, small multiples
    fig, axes = plt.subplots(1, len(R), figsize=(3.3 * len(R), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, r), lab in zip(axes, R.items(), "abc"):
        idx = np.random.default_rng(1).choice(len(r["k"]), min(3000, len(r["k"])), replace=False)
        ax.scatter(r["alpha"][idx], r["k"][idx], s=5, color=COLOR[key], alpha=0.35, linewidth=0)
        ax.text(0.04, 0.95, f"ρ = {r['rho']:.2f}", transform=ax.transAxes, va="top",
                fontsize=ANNOT_FS, color=INK)
        ax.set_xlabel("Spectral slope α")
        panel_label(ax, f"({lab}) {names[key]}")
    axes[0].set_ylabel("Error exponent k")
    fig.tight_layout()
    save(fig, "fig4_alpha_k")

    # ---------------- console summary
    print(f"\n{'dataset':14s} {'ceiling':>8s} {'spectral':>9s} {'captured':>9s} {'rho':>6s} {'k sd':>6s}")
    for key, r in R.items():
        print(f"{names[key]:14s} {r['ceiling']:+8.2f} {r['spectral'] - r['fixed']:+9.2f} "
              f"{100 * r['captured']:8.0f}% {r['rho']:6.2f} {r['k_sd']:6.3f}")
    print(f"\nceiling vs budget (dB): " + "; ".join(
        f"{names[k]} " + " ".join(f"{b}:{r['budgets'][b]:+.2f}" for b in BUDGETS) for k, r in R.items()))
    print(f"\nwrote tables and figures to {OUT}/")


if __name__ == "__main__":
    main()
