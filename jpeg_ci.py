"""
jpeg_ci.py -- the c_norm / JPEG-size rows of the paper's c_norm table, with the paper's confidence intervals
(CPU only; needs results/jpeg_<ds>_64.npz from `jpeg_allocator.py sizes`).
  share, percentile scaling: rule s(0.5 + c) with c rescaled by the 1st/99th percentiles of the calibration half,
      CIs from rate_savings.stats (rule re-fitted in each of 1000 draws, seed 1)
  best mapping: deciles fitted on the calibration half (p1_revision.bin_alloc), 300 draws, seed 3
    python jpeg_ci.py
"""
import numpy as np
from scipy.stats import spearmanr
import rate_savings as RS
import p1_revision as P
from rule_test_v2 import equal_slope

agg = lambda m: 10 * np.log10(1 / np.mean(m))
pick = lambda D, i: D[np.arange(len(D)), i]


def main():
    rng_best = np.random.default_rng(3)
    for ds in ["cifar10", "celeba", "chestxray14"]:
        z = np.load(f"results/spectral_rd_{ds}_64.npz"); n = len(z["mse"])
        C = np.load(f"results/cnorm_{ds}_64.npz")["c_three"]
        J = np.log(np.load(f"results/jpeg_{ds}_64.npz")["jpeg_bytes"])
        p = np.random.default_rng(0).permutation(n); cal, te = p[:n // 2], p[n // 2:]
        pct = lambda x: np.clip((x - np.percentile(x[cal], 1)) / (np.percentile(x[cal], 99) - np.percentile(x[cal], 1)), 0, 1)
        dg = z["d_grid"].astype(float); cur = z["mse"][te]; i64 = list(dg).index(64)
        R = np.broadcast_to(dg, cur.shape).copy()
        cn = {"cnorm_train": C[te], "cnorm_pct": pct(C)[te], "jpeg_pct": pct(J)[te]}
        pt = RS.stats(cur, dg, i64, cn); rng = np.random.default_rng(1); B = []
        for _ in range(1000):
            ix = rng.integers(0, len(cur), len(cur))
            B.append(RS.stats(cur[ix], dg, i64, {k: v[ix] for k, v in cn.items()}))
        print(f"\n{ds}  (Spearman JPEG vs c_norm, test half: {spearmanr(J[te], C[te]).correlation:.2f})")
        for v in cn:
            out = []
            for s in ("db", "captured_pct", "saving_pct"):
                k = f"cnorm_{v}_{s}"; lo, hi = np.nanpercentile([x[k] for x in B], [2.5, 97.5])
                out.append(f"{s} {pt[k]:.3f} [{lo:.3f}, {hi:.3f}]")
            print(f"  {v:12s} rho {spearmanr(cn[v], np.log(cur[:, i64])).correlation:.2f} | " + " | ".join(out))
        ceil = agg(pick(cur, equal_slope(cur, R, 64))) - agg(cur[:, i64])
        for name, sc in (("c_norm", C), ("JPEG", J)):
            ib = P.bin_alloc(sc[cal], z["mse"][cal], sc[te], dg, 10); sh = []
            for _ in range(300):
                ix = rng_best.integers(0, len(cur), len(cur)); cu = cur[ix]
                ce = agg(pick(cu, equal_slope(cu, R[ix], 64))) - agg(cu[:, i64])
                sh.append(100 * (agg(pick(cu, ib[ix])) - agg(cu[:, i64])) / ce)
            b = 100 * (agg(pick(cur, ib)) - agg(cur[:, i64])) / ceil
            print(f"  best mapping {name:6s} {b:.1f} [{np.percentile(sh, 2.5):.1f}, {np.percentile(sh, 97.5):.1f}]")


if __name__ == "__main__":
    main()
