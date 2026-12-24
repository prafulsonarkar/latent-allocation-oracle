"""
rule_test.py -- is KARL's headroom caused by its allocation RULE (equal distortion) rather than by prediction error?
CPU only, a few minutes.

Three allocators at the same mean token count, all on the test half (perm seed 0):
  KARL            one eps for every image (KARL's own equal-L1-target policy)          [KARL files only]
  equal-dist.     ORACLE with the true per-image MSE, but KARL's rule: every image gets the fewest tokens that
                  bring its MSE below one common threshold (threshold tuned to the mean token count)
  equal-slope     ORACLE with the true per-image MSE and the Lagrangian rule (the Table I oracle)
  KARL -> equal-dist.  = what perfect knowledge of MSE adds while keeping KARL's rule (prediction + L1/MSE mismatch)
  equal-dist. -> equal-slope = what changing the RULE adds (the theory prediction: equal slopes beat equal distortion)
For truncation curves (our VAE, One-D-Piece, KARL fixed-T) there is no KARL column; the same two oracles are
compared at a mean budget of 64, plus fixed allocation.
95% percentile bootstrap CIs (images resampled).

Run from D:\\new_vae_research:   python rule_test.py
Output: paper1_out/table10_rule_test.csv  (v2: also fixed_to_ed = ED minus fixed allocation, with CI)
"""
import argparse, csv, glob, os
import numpy as np
from paper1_figures import SEED

D_AVG = 64


def psnr(m):
    return 10 * np.log10(1 / m.mean())


def pick(D, idx):
    return D[np.arange(len(D)), idx]


def equal_slope(D, R, target):
    lo, hi = 1e-14, 1e2
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if pick(R, np.argmin(D + mid * R, 1)).mean() > target:
            lo = mid
        else:
            hi = mid
    return np.argmin(D + hi * R, 1)


def equal_distortion(D, R, target):
    """Fewest tokens with MSE <= t (best available point if none reaches t); t bisected so mean rate <= target."""
    big = R.max() + 1
    def idx(t):
        ok = D <= t
        cand = np.where(ok, R, big)
        i = np.argmin(cand + 1e-9 * D, 1)                  # fewest tokens, ties -> lower MSE
        none = ~ok.any(1)
        i[none] = np.argmin(D[none], 1)
        return i
    lo, hi = D.min() * 0.5, D.max() * 2                   # small t -> high rate
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if pick(R, idx(mid)).mean() > target:
            lo = mid
        else:
            hi = mid
    return idx(hi)


def evaluate(D, R, target, karl_col=None, fixed_col=None):
    r = {}
    if fixed_col is not None:
        r["fixed"] = psnr(D[:, fixed_col])
    i_es, i_ed = equal_slope(D, R, target), equal_distortion(D, R, target)
    r["rate_es"], r["rate_ed"] = pick(R, i_es).mean(), pick(R, i_ed).mean()
    r["es"], r["ed"] = psnr(pick(D, i_es)), psnr(pick(D, i_ed))
    if karl_col is not None:
        r["karl"] = psnr(D[:, karl_col])
    return r


def run(name, D, R, target, karl_col, boot, rng, fixed_col=None):
    pt = evaluate(D, R, target, karl_col, fixed_col)
    B = []
    for _ in range(boot):
        ix = rng.integers(0, len(D), len(D))
        B.append(evaluate(D[ix], R[ix], R[ix][:, karl_col].mean() if karl_col is not None else target, karl_col, fixed_col))
    gaps = [("ed_to_es", lambda x: x["es"] - x["ed"])]
    if fixed_col is not None:                      # is equal distortion really below fixed allocation?
        gaps += [("fixed_to_ed", lambda x: x["ed"] - x["fixed"])]
    if karl_col is not None:
        gaps = [("karl_to_es", lambda x: x["es"] - x["karl"]), ("karl_to_ed", lambda x: x["ed"] - x["karl"])] + gaps
    out = dict(name=name, target=target, **pt)
    for g, f in gaps:
        v = np.array([f(x) for x in B])
        out[g], out[g + "_lo"], out[g + "_hi"] = f(pt), *np.percentile(v, [2.5, 97.5])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, rng = [], np.random.default_rng(1)
    files = sorted(glob.glob(os.path.join(a.results, "spectral_rd_*_64.npz"))) + \
        sorted(glob.glob(os.path.join(a.results, "odp_s256_*.npz"))) + sorted(glob.glob(os.path.join(a.results, "karl_*.npz"))) + \
        sorted(glob.glob(os.path.join(a.results, "flextok_*.npz")))
    for p in files:
        z = np.load(p)
        name = os.path.splitext(os.path.basename(p))[0]
        te = np.random.default_rng(SEED).permutation(len(z["mse"]))
        te = te[len(te) // 2:]
        cur, dg = z["mse"][te], z["d_grid"].astype(float)
        R = np.broadcast_to(dg, cur.shape).copy()
        if D_AVG in dg:
            rows.append(run(name + " (truncation)", cur, R, D_AVG, None, a.boot, rng, list(dg).index(D_AVG)))
        if "karl_mse" in z.files:
            km, ka = z["karl_mse"][te], z["karl_active"][te].astype(float)
            for j, e in enumerate(z["eps"]):
                if j and np.allclose(km[:, j], km[:, j - 1]):
                    continue                                   # eps rounded into the same bin as the previous one
                rows.append(run(f"{name} (KARL eps {e:.2f})", km, ka, ka[:, j].mean(), j, a.boot, rng))
    for r in rows:
        line = f"{r['name']:40s} mean tokens {r['target']:6.1f} |"
        if "fixed" in r:
            line += f" fixed {r['fixed']:.2f}"
        if "karl" in r:
            line += f" KARL {r['karl']:.2f}"
        line += f" equal-dist. {r['ed']:.2f} (rate {r['rate_ed']:.1f}) equal-slope {r['es']:.2f} (rate {r['rate_es']:.1f})"
        print(line)
        for g in ("karl_to_es", "karl_to_ed", "ed_to_es", "fixed_to_ed"):
            if g in r:
                print(f"      {g:11s} {r[g]:+.3f} dB  95% CI [{r[g + '_lo']:+.3f}, {r[g + '_hi']:+.3f}]")
    keys = ["name", "target", "fixed", "karl", "ed", "rate_ed", "es", "rate_es"] + \
        [g + s for g in ("karl_to_es", "karl_to_ed", "ed_to_es", "fixed_to_ed") for s in ("", "_lo", "_hi")]
    with open(os.path.join(a.out, "table10_rule_test.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.3f}" if isinstance(r.get(k), (float, np.floating)) else r.get(k, "")) for k in keys})
    print(f"\nsaved {a.out}/table10_rule_test.csv")


if __name__ == "__main__":
    main()
