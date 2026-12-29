"""
p1_revision2.py -- the remaining numbers added in the second and third revisions of Paper 1.
CPU only; reads results/*.npz (including lpips_vae_celeba.npz and lpips_odp_celeba.npz).
    python p1_revision2.py

  S5.4  KARL: share of images with another point at the same token count; "no more tokens" split;
        share of CelebA images at 32 tokens for eps = 0.10
  S5.6  LPIPS: rate saving of the LPIPS and MSE oracles; agreement, chance agreement, within one grid step;
        monotone curves and running-minimum check; LPIPS oracle scored in PSNR (both codecs)
  S5.5  c_norm: share of images at exactly 64 under s(0.5+c); 5-95th percentile of oracle sizes;
        bootstrap interval of the best-mapping share (mapping fixed, test images resampled)
  S5.1  VAE saturation: aggregate PSNR gain from 192 to 256 dimensions on the test half
"""
import numpy as np
from rule_test_v2 import equal_slope
from paper1_figures import SEED
import p1_revision as P

B = 64


def halves(n):
    p = np.random.default_rng(SEED).permutation(n)
    return p[: n // 2], p[n // 2:]


def pick(D, i):
    return D[np.arange(len(D)), i]


def agg(m):
    return 10 * np.log10(1 / np.mean(m))


def rate_at(cur, dg, target):
    """Smallest mean size at which the Lagrangian oracle reaches mean distortion <= target (bisection on lambda)."""
    lo, hi = 1e-14, 1e3
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if pick(cur, np.argmin(cur + mid * dg[None, :], 1)).mean() <= target:
            lo = mid
        else:
            hi = mid
    return dg[np.argmin(cur + lo * dg[None, :], 1)].mean()


def karl():
    print("\n=== Section 5.4: KARL ===")
    for ds in ["celeba", "cifar10"]:
        z = np.load(f"results/karl_{ds}.npz")
        _, te = halves(len(z["karl_mse"]))
        D, R, eps = z["karl_mse"][te], z["karl_active"][te].astype(float), np.round(z["eps"], 2)
        keep = [j for j in range(len(eps)) if not (j > 0 and np.array_equal(R[:, j], R[:, j - 1]))]
        Du, Ru = D[:, keep], R[:, keep]                     # drop eps = 0.09 (identical to 0.08)
        for j, e in zip(keep, eps[keep]):
            k, t = D[:, j], R[:, j]
            es = pick(D, equal_slope(D, R, t.mean()))
            same = np.where(R == t[:, None], D, np.inf).min(1)
            le = np.where(R <= t[:, None], D, np.inf).min(1)
            share_same = 100 * np.mean((Ru == t[:, None]).sum(1) > 1)
            print(f"  {ds:8s} eps {e:.2f}: headroom {agg(es) - agg(k):.3f} | eps part (same tokens) {agg(same) - agg(k):.3f}"
                  f" -> allocation {agg(es) - agg(same):.3f} | eps part (no more tokens) {agg(le) - agg(k):.3f}"
                  f" -> allocation {agg(es) - agg(le):.3f} | images with another point at the same count {share_same:.0f}%")
        j10 = list(eps).index(0.10)
        print(f"  {ds}: images at 32 tokens for eps = 0.10: {100 * np.mean(R[:, j10] == 32):.0f}%")


def lpips():
    print("\n=== Section 5.6: LPIPS ===")
    for name in ["lpips_vae_celeba", "lpips_odp_celeba"]:
        z = np.load(f"results/{name}.npz")
        _, te = halves(len(z["lpips"]))
        LP, MS, dg = z["lpips"][te], z["mse"][te], z["d_grid"].astype(float)
        i64 = list(dg).index(B)
        R = np.broadcast_to(dg, LP.shape).copy()
        eL, eM = equal_slope(LP, R, B), equal_slope(MS, R, B)
        sL = 100 * (1 - rate_at(LP, dg, LP[:, i64].mean()) / B)
        sM = 100 * (1 - rate_at(MS, dg, MS[:, i64].mean()) / B)
        pL = np.bincount(eL, minlength=len(dg)) / len(eL)
        pM = np.bincount(eM, minlength=len(dg)) / len(eM)
        env = np.minimum.accumulate(LP, axis=1)
        g = LP[:, i64].mean() - pick(LP, eL).mean()
        ge = env[:, i64].mean() - pick(env, equal_slope(env, R, B)).mean()
        print(f"  {name}: rate saving LPIPS oracle {sL:.1f}%, MSE oracle {sM:.1f}%")
        print(f"    same size {100 * np.mean(eL == eM):.0f}% (chance {100 * (pL * pM).sum():.0f}%), "
              f"within one grid step {100 * np.mean(np.abs(eL - eM) <= 1):.0f}%")
        print(f"    monotone LPIPS curves {100 * np.mean(np.all(np.diff(LP, axis=1) <= 0, axis=1)):.0f}%; "
              f"LPIPS gain {g:.4f}, after running minimum {ge:.4f}")
        print(f"    LPIPS oracle scored in aggregate PSNR: {agg(pick(MS, eL)) - agg(MS[:, i64]):+.2f} dB")


def cnorm(boot=300):
    print("\n=== Section 5.5 / 5.1: c_norm and saturation ===")
    rng = np.random.default_rng(3)
    for ds in ["cifar10", "celeba", "chestxray14"]:
        z = np.load(f"results/spectral_rd_{ds}_64.npz")
        C = np.load(f"results/cnorm_{ds}_64.npz")["c_three"]
        cal, te = halves(len(z["mse"]))
        dg = z["d_grid"].astype(float)
        i64 = list(dg).index(B)
        cur, c = z["mse"][te], C[te]
        R = np.broadcast_to(dg, cur.shape).copy()
        es = equal_slope(cur, R, B)
        ic = P.cnorm_alloc(c, dg, B)
        ib = P.bin_alloc(C[cal], z["mse"][cal], c, dg, 10)
        m = cur.mean(0)
        sat = 10 * np.log10(m[list(dg).index(192)] / m[list(dg).index(256)])
        shares = []
        for _ in range(boot):
            ix = rng.integers(0, len(cur), len(cur))
            cu = cur[ix]
            ceil = agg(pick(cu, equal_slope(cu, R[ix], B))) - agg(cu[:, i64])
            shares.append(100 * (agg(pick(cu, ib[ix])) - agg(cu[:, i64])) / ceil)
        ceil = agg(pick(cur, es)) - agg(cur[:, i64])
        best = 100 * (agg(pick(cur, ib)) - agg(cur[:, i64])) / ceil
        lo, hi = np.percentile(shares, [2.5, 97.5])
        print(f"  {ds:12s} 192->256 gain {sat:.2f} dB | oracle sizes 5-95th pct {np.percentile(dg[es], 5):.0f}-"
              f"{np.percentile(dg[es], 95):.0f} | c_norm rule: exactly 64 for {100 * np.mean(dg[ic] == 64):.0f}% | "
              f"best-mapping share {best:.1f}% [{lo:.1f}, {hi:.1f}]")


if __name__ == "__main__":
    karl()
    lpips()
    cnorm()
