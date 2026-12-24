"""
cnorm_analysis.py -- the complexity estimator c_norm (as defined in complexity_pipeline_11.pptx),
evaluated on exactly the test images behind Paper 1's per-image R-D curves. CPU only, no training.

c_norm (deck slides 3-6), corrected as the provenance audit requires:
  f_edge = Canny edge pixels / (H*W)                      (OpenCV, on the 64x64 grey image)
  f_var  = Var(x)        x in [0,1], all pixels and channels
  f_freq = sum |F|_uv * d_uv / sum |F|_uv                  d = radial frequency / max radius, grey image
  f_rms  = std(x)
  each metric min-max normalised with TRAIN-split statistics only (test values clipped to [0,1]),
  c_raw = mean of the 4, c_norm = (c_raw - c_min) / (c_max - c_min) with train c_min, c_max.

Variants (fixed in advance, see VARIANTS): deck4 (the deck), three (duplicate rms removed), edge_only.
The best variant is chosen on the calibration half only; all reported numbers are test-half numbers.

Analyses (per dataset, using results/spectral_rd_<ds>_64.npz):
  1. does c_norm predict per-image difficulty?  Spearman with log MSE at d=64, curve level a, slope k
  2. how much of the oracle ceiling does a c_norm allocator capture?  the allocator follows the deck's
     linear rule d = s*(0.5 + c_norm), s set so the mean is the budget, snapped to the d grid;
     compared with fixed d, the variance allocator, the spectral predictor and the oracle,
     on the same calibration/test split as Paper 1's Table I
  3. quality equalisation: PSNR gap between c_norm quintiles Q1 and Q5 under each allocation
  4. agreement between c_norm quintiles and the high-frequency quintiles used in Paper 2

Outputs:
  results/cnorm_<ds>_64.npz            c_norm, c_raw, the 4 raw metrics, hf, for the test images (npz order)
  paper1_out/table5_cnorm.csv / .tex          analyses 1-3 per variant (test half)
  paper1_out/table5_cnorm_selection.csv       calibration-half correlations and the selected variant
  paper1_out/table6_cnorm_equalisation.csv    PSNR per quintile, per variant and allocation

Run from D:\\new_vae_research (needs opencv:  pip install opencv-python):
  python cnorm_analysis.py --cifar_root D:\\new_vae_research\\data --celeba_root D:\\new_vae_research\\celeba64 --chestx_root <folder>
Any dataset whose root is not given is skipped.
"""
import argparse, csv, os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from scipy.stats import spearmanr

import cv2
import spectral_rd_vae_test as srd
from nested_vae_spectral import get_datasets
from paper1_figures import analyse_quiet, agg_psnr, SEED, D_AVG

NAMES = {"cifar10": "CIFAR-10", "celeba": "CelebA", "chestxray14": "ChestX-ray14"}
METRICS = ["edge", "var", "freq", "rms"]


# ------------------------------------------------------------------ the four metrics (deck slide 3)
def metrics_batch(x, canny_lo, canny_hi):
    """x: (B,3,H,W) tensor in [0,1]. Returns (B,4) raw metrics and (B,) high-frequency fraction."""
    x = x.numpy().astype(np.float64)
    B, _, H, W = x.shape
    grey = x.mean(1)
    flat = x.reshape(B, -1)
    var, rms = flat.var(1), flat.std(1)
    edge = np.array([(cv2.Canny(np.round(g * 255).astype(np.uint8), canny_lo, canny_hi) > 0).mean() for g in grey])
    F = np.abs(np.fft.fftshift(np.fft.fft2(grey), axes=(1, 2)))
    yy, xx = np.mgrid[:H, :W]
    d = np.sqrt((yy - H // 2) ** 2 + (xx - W // 2) ** 2)
    d = d / d.max()
    freq = (F * d).sum((1, 2)) / (F.sum((1, 2)) + 1e-12)
    # Paper 2's HF quintile measure: fraction of mean-removed power above 8 cycles/image
    P = np.abs(np.fft.fft2(grey - grey.mean((1, 2), keepdims=True))) ** 2
    fy, fx = np.fft.fftfreq(H) * H, np.fft.fftfreq(W) * W
    R = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    hf = (P * (R > 8)).sum((1, 2)) / (P.sum((1, 2)) + 1e-12)
    return np.stack([edge, var, freq, rms], 1), hf


def collect(ds, a, n):
    out, hfs = [], []
    for xb, *_ in DataLoader(ds, 256, shuffle=False, num_workers=a.workers):
        m, h = metrics_batch(xb, a.canny_lo, a.canny_hi)
        out.append(m); hfs.append(h)
        if n and sum(len(o) for o in out) >= n:
            break
    return np.concatenate(out)[:n or None], np.concatenate(hfs)[:n or None]


def cnorm_from(m_test, m_train, cols=(0, 1, 2, 3)):
    """Deck recipe on a subset of the metrics (column indices into METRICS)."""
    cols = list(cols)
    lo, hi = m_train[:, cols].min(0), m_train[:, cols].max(0)
    norm = lambda m: np.clip((m[:, cols] - lo) / np.maximum(hi - lo, 1e-12), 0, 1)
    c_train, c_test = norm(m_train).mean(1), norm(m_test).mean(1)
    cmin, cmax = c_train.min(), c_train.max()
    return np.clip((c_test - cmin) / max(cmax - cmin, 1e-12), 0, 1), c_test


# ------------------------------------------------------------------ allocator following the deck's linear rule
def cnorm_alloc(c, d_grid, d_avg):
    """d_i = s * (0.5 + c_i), snapped to the nearest grid value in log scale, s bisected so mean(d) = d_avg."""
    g = np.log(np.asarray(d_grid, float))
    lo, hi = 1e-3, 1e4
    for _ in range(100):
        s = np.sqrt(lo * hi)
        idx = np.abs(np.log(np.clip(s * (0.5 + c), d_grid[0], d_grid[-1]))[:, None] - g[None, :]).argmin(1)
        if np.asarray(d_grid)[idx].mean() > d_avg:
            hi = s
        else:
            lo = s
    return idx


def quintiles(c):
    """Rank-based quintile labels 0..4 (equal-sized even when many values tie, e.g. edge density = 0)."""
    r = np.argsort(np.argsort(c, kind="stable"), kind="stable")
    return (r * 5) // len(c)


def quintile_gap(c, curves, idx):
    q = quintiles(c)
    ps = [10 * np.log10(1 / curves[q == j][np.arange((q == j).sum()), idx[q == j]].mean()) for j in range(5)]
    return ps, ps[0] - ps[4]


# ------------------------------------------------------------------ variants
# Fixed BEFORE seeing any result. The variant reported as "selected" is the one with the highest Spearman
# correlation with log MSE@64 on the CALIBRATION half; every reported number comes from the TEST half.
VARIANTS = {
    "deck4":     (0, 1, 2, 3),   # deck definition: edge, var, freq, rms (var and rms are the same information)
    "three":     (0, 1, 2),      # duplicate removed: edge, var, freq
    "edge_only": (0,),           # single best-motivated structural metric
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar_root"); ap.add_argument("--celeba_root"); ap.add_argument("--chestx_root")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper1_out")
    ap.add_argument("--n_stats", type=int, default=20000, help="train images used for the min/max statistics")
    ap.add_argument("--canny_lo", type=int, default=100)
    ap.add_argument("--canny_hi", type=int, default=200)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    roots = {"cifar10": a.cifar_root, "celeba": a.celeba_root, "chestxray14": a.chestx_root}
    os.makedirs(a.out, exist_ok=True)
    rows, eq_rows, sel_rows = [], [], []
    rho = lambda u, v: spearmanr(u, v).correlation

    for ds, root in roots.items():
        p = os.path.join(a.results, f"spectral_rd_{ds}_64.npz")
        if not root or not os.path.exists(p):
            print(f"[{NAMES[ds]}] skipped (root not given or {p} missing)")
            continue
        Z = np.load(p)
        n = len(Z["mse"])
        tr, ev = get_datasets(ds, root, 64, n_eval=n)
        if len(ev) != n:
            raise SystemExit(f"[{ds}] {len(ev)} test images but the npz has {n} rows -- different root or split")
        sub = Subset(tr, np.random.default_rng(0).permutation(len(tr))[:a.n_stats].tolist())
        print(f"[{NAMES[ds]}] metrics on {len(sub)} train and {n} test images ...", flush=True)
        m_train, _ = collect(sub, a, 0)
        m_test, hf = collect(ev, a, n)
        lv = np.log(m_test[:, 1] + 1e-12)
        if np.abs(lv - Z["logvar"]).max() > 1e-3:
            raise SystemExit(f"[{ds}] image order does not match the npz (log-variance mismatch "
                             f"{np.abs(lv - Z['logvar']).max():.3g}); use the same --root as the eval run")

        cs = {v: cnorm_from(m_test, m_train, cols) for v, cols in VARIANTS.items()}
        np.savez(os.path.join(a.results, f"cnorm_{ds}_64.npz"), c_norm=cs["deck4"][0], c_raw=cs["deck4"][1],
                 metrics=m_test, metric_names=np.array(METRICS), hf=hf,
                 **{f"c_{v}": c for v, (c, _) in cs.items()})

        grid = Z["d_grid"].tolist()
        mse = Z["mse"]
        fit_idx = [i for i, d in enumerate(grid) if 16 <= d <= 256]
        k, la = srd.fit_power(mse, grid, fit_idx)
        lm64 = np.log(mse[:, grid.index(D_AVG)])
        perm = np.random.default_rng(SEED).permutation(n)
        cal, te = perm[: n // 2], perm[n // 2:]
        R = analyse_quiet(Z)
        cur = mse[te]
        dg = np.asarray(grid, float)
        fixed = np.full(len(te), int(np.abs(dg - D_AVG).argmin()))
        i_o = srd.lagrange_alloc(cur, grid, D_AVG)
        i_v = srd.variance_alloc(Z["logvar"][te], grid, D_AVG)
        f = agg_psnr(cur, fixed)
        g_o, g_v, g_s = agg_psnr(cur, i_o) - f, agg_psnr(cur, i_v) - f, R["spectral"] - R["fixed"]
        _, gap_fixed = quintile_gap(cs["deck4"][0][te], cur, fixed)

        cal_rho = {v: rho(c[cal], lm64[cal]) for v, (c, _) in cs.items()}
        cal_rho["hf"] = rho(hf[cal], lm64[cal])
        best = max(VARIANTS, key=lambda v: cal_rho[v])
        sel_rows.append([NAMES[ds]] + [f"{cal_rho[v]:+.3f}" for v in list(VARIANTS) + ["hf"]] + [best])
        print(f"  calibration rho(measure, log MSE@64): " + "  ".join(f"{v} {cal_rho[v]:+.3f}" for v in cal_rho)
              + f"   -> selected: {best}")

        qd, qh = quintiles(cs["deck4"][0]), quintiles(hf)
        for v, (c, _) in cs.items():
            i_c = cnorm_alloc(c[te], grid, D_AVG)
            g_c = agg_psnr(cur, i_c) - f
            _, gap_c = quintile_gap(c[te], cur, i_c)
            _, gap_f = quintile_gap(c[te], cur, fixed)
            _, gap_or = quintile_gap(c[te], cur, i_o)
            rows.append(dict(dataset=NAMES[ds], variant=v, selected=(v == best), n_test=len(te),
                             rho_lmse64=rho(c[te], lm64[te]), rho_loga=rho(c[te], la[te]), rho_k=rho(c[te], k[te]),
                             rho_hf=rho(c[te], hf[te]), gain=g_c, ceiling=g_o, captured=g_c / max(g_o, 1e-9),
                             gap_fixed=gap_f, gap_alloc=gap_c, gap_oracle=gap_or,
                             gap_closed=(gap_f - gap_c) / max(gap_f - gap_or, 1e-9),
                             gain_var=g_v, gain_spectral=g_s, rho_hf_lmse64=rho(hf[te], lm64[te]),
                             same_quintile_hf_deck4=(qd == qh).mean(), rho_var_rms=rho(m_test[:, 1], m_test[:, 3])))
            ps_f, _ = quintile_gap(c[te], cur, fixed)
            ps_c, _ = quintile_gap(c[te], cur, i_c)
            ps_o, _ = quintile_gap(c[te], cur, i_o)
            for name, ps in (("fixed", ps_f), ("alloc", ps_c), ("oracle", ps_o)):
                eq_rows.append([NAMES[ds], v, name] + [f"{x:.2f}" for x in ps] + [f"{ps[0] - ps[4]:.2f}"])
            r = rows[-1]
            print(f"  {v:9s}{'*' if v == best else ' '} test: rho(logMSE) {r['rho_lmse64']:+.2f}  rho(log a) "
                  f"{r['rho_loga']:+.2f}  rho(k) {r['rho_k']:+.2f} | alloc {g_c:+.3f} dB of {g_o:+.3f} "
                  f"({100*r['captured']:.0f}%) | Q1-Q5 gap {gap_f:.2f} -> {gap_c:.2f} (oracle {gap_or:.2f}, "
                  f"{100*r['gap_closed']:.0f}% of oracle reduction)")
        print(f"  references: variance alloc {g_v:+.3f} dB | spectral {g_s:+.3f} dB | "
              f"rho(HF, logMSE) test {rho(hf[te], lm64[te]):+.2f}")

    if not rows:
        raise SystemExit("nothing analysed")
    keys = list(rows[0])
    with open(os.path.join(a.out, "table5_cnorm.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(keys)
        w.writerows([[f"{r[k]:.3f}" if isinstance(r[k], float) else r[k] for k in keys] for r in rows])
    with open(os.path.join(a.out, "table5_cnorm_selection.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset"] + [f"cal_rho_{v}" for v in VARIANTS] + ["cal_rho_hf", "selected"])
        w.writerows(sel_rows)
    tex = [r"\begin{tabular}{llcccccc}", r"\toprule",
           r"Dataset & Variant & $\rho(c,\log\mathrm{MSE}_{64})$ & $\rho(c,\log a)$ & $\rho(c,k)$ & "
           r"Alloc. (dB) & Captured & Gap closed \\", r"\midrule"]
    for r in rows:
        tex.append(f"{r['dataset']} & {r['variant'].replace('_', ' ')}{'$^*$' if r['selected'] else ''} & "
                   f"{r['rho_lmse64']:+.2f} & {r['rho_loga']:+.2f} & {r['rho_k']:+.2f} & {r['gain']:+.2f} & "
                   f"{100*r['captured']:.0f}\\% & {100*r['gap_closed']:.0f}\\% \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "table5_cnorm.tex"), "w").write("\n".join(tex) + "\n")
    with open(os.path.join(a.out, "table6_cnorm_equalisation.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "variant", "allocation", "Q1", "Q2", "Q3", "Q4", "Q5", "Q1_minus_Q5"])
        w.writerows(eq_rows)
    print(f"\nsaved {a.out}/table5_cnorm.(csv|tex), table5_cnorm_selection.csv, table6_cnorm_equalisation.csv, "
          f"{a.results}/cnorm_<ds>_64.npz   (* = selected on the calibration half)")


if __name__ == "__main__":
    main()
