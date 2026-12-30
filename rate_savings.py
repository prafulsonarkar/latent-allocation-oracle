"""
rate_savings.py -- the oracle ceiling expressed as RATE as well as dB, with bootstrap CIs and the c_norm
allocator (CPU only; about 5-10 minutes with the default 1000 bootstrap draws).

For each curve file, on the same test half as Table I (perm seed 0, second half):
  ceiling_db     oracle PSNR - fixed PSNR at a mean budget of 64
  envelope_db    same, after replacing each curve by its running minimum (removes gain from non-monotone curves)
  saving_pct     100 * (1 - B/64), B = smallest mean size at which the oracle matches fixed-64 PSNR
  fixed_equiv    fixed size whose aggregate PSNR equals the oracle PSNR at mean 64
  cnorm_*        the same gain / saving for the c_norm allocator d_i = s(0.5 + c_i) (our VAE only; needs
                 results/cnorm_<ds>_64.npz from cnorm_analysis.py; variants 'three' and 'deck4')
Every gain and saving gets a 95% percentile bootstrap CI (test images resampled with replacement).
For datasets with both models it also reports One-D-Piece minus ours (independent bootstraps).

Run from D:\\new_vae_research:   python rate_savings.py            (--boot 1000 by default)
Also reads results/karl_<ds>.npz and results/flextok_<ds>.npz when present. Their grids differ (KARL has no 8,
FlexTok only powers of two), so compare all models with  --grid 16,32,64,128,256
Output: paper1_out/table8_rate_savings[_grid...].csv, paper1_out/table8b_model_minus_ours[_grid...].csv
"""
import argparse, csv, glob, os
import numpy as np
from paper1_figures import agg_psnr, SEED

D_AVG = 64
CNORM_VARIANTS = ("three", "deck4")


def _mse_at(cur, idx):
    return cur[np.arange(len(idx)), idx].mean()


def oracle_idx_for_rate(cur, dg, d_avg):
    """Lagrangian allocation with mean size <= d_avg (same rule as srd.lagrange_alloc)."""
    lo, hi = 1e-14, 1e2
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if dg[np.argmin(cur + mid * dg[None, :], axis=1)].mean() > d_avg:
            lo = mid
        else:
            hi = mid
    return np.argmin(cur + hi * dg[None, :], axis=1)     # hi side of the bisection: mean size never exceeds d_avg


def oracle_rate_for_mse(cur, dg, target):
    """Smallest mean size the Lagrangian oracle needs to reach aggregate MSE <= target."""
    lo, hi = 1e-14, 1e2                    # small lam -> high rate, low MSE
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if _mse_at(cur, np.argmin(cur + mid * dg[None, :], axis=1)) <= target:
            lo = mid
        else:
            hi = mid
    return dg[np.argmin(cur + lo * dg[None, :], axis=1)].mean()


def cnorm_idx(c, dg, s):
    g = np.log(dg)
    return np.abs(np.log(np.clip(s * (0.5 + c), dg[0], dg[-1]))[:, None] - g[None, :]).argmin(1)


def cnorm_idx_for_rate(c, dg, d_avg):       # same rule as cnorm_analysis.cnorm_alloc
    lo, hi = 1e-3, 1e4
    for _ in range(60):
        s = np.sqrt(lo * hi)
        if dg[cnorm_idx(c, dg, s)].mean() > d_avg:
            hi = s
        else:
            lo = s
    return cnorm_idx(c, dg, lo)


def cnorm_rate_for_mse(cur, c, dg, target):
    lo, hi = 1e-3, 1e4                      # larger s -> more rate, lower MSE
    for _ in range(60):
        s = np.sqrt(lo * hi)
        if _mse_at(cur, cnorm_idx(c, dg, s)) <= target:
            hi = s
        else:
            lo = s
    idx = cnorm_idx(c, dg, hi)
    return dg[idx].mean() if _mse_at(cur, idx) <= target else np.nan


def stats(cur, dg, i64, cn):
    """All numbers for one (possibly resampled) set of test curves. cn: {variant: c values} or {}."""
    f_mse = cur[:, i64].mean()
    f = 10 * np.log10(1 / f_mse)
    o = agg_psnr(cur, oracle_idx_for_rate(cur, dg, D_AVG))
    env = np.minimum.accumulate(cur, axis=1)
    r = dict(fixed=f, oracle=o, ceiling_db=o - f,
             envelope_db=agg_psnr(env, oracle_idx_for_rate(env, dg, D_AVG)) - 10 * np.log10(1 / env[:, i64].mean()),
             saving_pct=100 * (1 - oracle_rate_for_mse(cur, dg, f_mse) / D_AVG))
    for v, c in cn.items():
        g = agg_psnr(cur, cnorm_idx_for_rate(c, dg, D_AVG)) - f
        r[f"cnorm_{v}_db"] = g
        r[f"cnorm_{v}_captured_pct"] = 100 * g / max(r["ceiling_db"], 1e-9)
        r[f"cnorm_{v}_saving_pct"] = 100 * (1 - cnorm_rate_for_mse(cur, c, dg, f_mse) / D_AVG)
    return r


PREFIXES = {"odp_s256_": "odp", "karl_": "karl", "flextok_": "flextok"}


def load(path, results, keep=None):
    z = np.load(path)
    mse, grid = z["mse"], z["d_grid"].tolist()
    if keep:                                   # restrict every model to a common grid for a fair comparison
        cols = [i for i, d in enumerate(grid) if d in keep]
        missing = sorted(set(keep) - set(grid))
        if missing:
            raise SystemExit(f"{os.path.basename(path)} has no curve points at {missing}")
        mse, grid = mse[:, cols], [grid[i] for i in cols]
    te = np.random.default_rng(SEED).permutation(len(mse))
    te = te[len(te) // 2:]
    cn = {}
    name = os.path.splitext(os.path.basename(path))[0]
    if name.startswith("spectral_rd_"):
        ds = name[len("spectral_rd_"):-len("_64")]
        cp = os.path.join(results, f"cnorm_{ds}_64.npz")
        if os.path.exists(cp):
            C = np.load(cp)
            for v in CNORM_VARIANTS:
                if f"c_{v}" in C.files and len(C[f"c_{v}"]) == len(mse):
                    cn[v] = C[f"c_{v}"][te]
        model, ds_ = "ours", ds
    else:
        pre = next(p for p in PREFIXES if name.startswith(p))
        model, ds_ = PREFIXES[pre], name[len(pre):]
    return name, model, ds_, mse[te], np.asarray(grid, float), grid.index(D_AVG), cn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap draws (0 = point estimates only)")
    ap.add_argument("--grid", default=None,
                    help="common grid for all models, e.g. 16,32,64,128,256 (needed when FlexTok/KARL are included)")
    a = ap.parse_args()
    keep = [int(v) for v in a.grid.split(",")] if a.grid else None
    if keep and D_AVG not in keep:
        raise SystemExit(f"--grid must contain {D_AVG}")
    tag = "_grid" + "-".join(map(str, keep)) if keep else ""
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.results, "spectral_rd_*_64.npz"))) + \
        sorted(f for p in PREFIXES for f in glob.glob(os.path.join(a.results, p + "*.npz")))
    if not files:
        raise SystemExit(f"no curve files under {a.results}/")
    rows, boots, info = [], {}, {}
    for p in files:
        name, model, ds, cur, dg, i64, cn = load(p, a.results, keep)
        pt = stats(cur, dg, i64, cn)
        fa = 10 * np.log10(1 / cur.mean(0))
        pt["fixed_equiv"] = np.interp(pt["oracle"], fa, dg)
        pt["monotone_pct"] = 100 * np.mean(np.all(np.diff(cur, axis=1) <= 0, axis=1))
        rng = np.random.default_rng(1)
        B = []
        for b in range(a.boot):
            ix = rng.integers(0, len(cur), len(cur))
            B.append(stats(cur[ix], dg, i64, {v: c[ix] for v, c in cn.items()}))
            if (b + 1) % 250 == 0:
                print(f"  {name}: {b + 1}/{a.boot} bootstrap draws", flush=True)
        boots[(model, ds)] = B
        info[(model, ds)] = name
        ci = lambda k: np.nanpercentile([x[k] for x in B], [2.5, 97.5]) if B else (np.nan, np.nan)
        print(f"\n{name}  (n = {len(cur)} test images, {a.boot} bootstrap draws)")
        print(f"  fixed {pt['fixed']:.2f} dB | oracle {pt['oracle']:.2f} dB | fixed size matching oracle {pt['fixed_equiv']:.1f}"
              f" | monotone curves {pt['monotone_pct']:.0f}%")
        keys = ["ceiling_db", "envelope_db", "saving_pct"] + \
               [f"cnorm_{v}_{s}" for v in cn for s in ("db", "captured_pct", "saving_pct")]
        row = dict(curves=name, n=len(cur), fixed=pt["fixed"], oracle=pt["oracle"],
                   fixed_equiv=pt["fixed_equiv"], monotone_pct=pt["monotone_pct"])
        for k in keys:
            lo, hi = ci(k)
            print(f"  {k:26s} {pt[k]:8.3f}   95% CI [{lo:.3f}, {hi:.3f}]")
            row[k], row[k + "_lo"], row[k + "_hi"] = pt[k], lo, hi
        rows.append(row)

    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    p8 = os.path.join(a.out, f"table8_rate_savings{tag}.csv")
    with open(p8, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    diff_rows = []
    for (m, ds), B in boots.items():
        if m == "ours" or ("ours", ds) not in boots or not B:
            continue
        Bo = boots[("ours", ds)]
        print(f"\n{m} minus ours on {ds} (independent bootstraps)")
        for k in ("ceiling_db", "saving_pct"):
            d = np.array([x[k] for x in B]) - np.array([x[k] for x in Bo])
            r = np.array([x["ceiling_db"] for x in B]) / np.array([x["ceiling_db"] for x in Bo])
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {k:12s} diff {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
            diff_rows.append([m, ds, k, f"{d.mean():.3f}", f"{lo:.3f}", f"{hi:.3f}"])
        rlo, rhi = np.percentile(r, [2.5, 97.5])
        print(f"  ceiling ratio {np.median(r):.2f}x  95% CI [{rlo:.2f}, {rhi:.2f}]")
        diff_rows.append([m, ds, "ceiling_ratio", f"{np.median(r):.3f}", f"{rlo:.3f}", f"{rhi:.3f}"])
    if diff_rows:
        with open(os.path.join(a.out, f"table8b_model_minus_ours{tag}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "dataset", "quantity", "estimate", "ci_lo", "ci_hi"])
            w.writerows(diff_rows)
    print(f"\nsaved {p8}" + (f" and table8b_model_minus_ours{tag}.csv" if diff_rows else ""))


if __name__ == "__main__":
    main()
