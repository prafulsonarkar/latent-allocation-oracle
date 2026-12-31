"""
p1_audit.py -- reanalyses added after the pre-submission audit (CPU only; reads results/*.npz).

  karl      KARL in its native (halting) mode against its fixed-budget mode, same checkpoint      (audit B1, B2)
  ed        equal distortion minus fixed: budgets 32/64/128, common grid, mean per-image PSNR       (audit B3)
  perimage  oracle gain in aggregate and in mean per-image PSNR; share of images made worse          (audit M1)
  spectral  the spectral R-D predictor (fitted on the calibration half) as a third simple allocator  (audit M2)
  ratio     codec / VAE ceiling ratios on the SAME images, paired bootstrap                          (audit M5)
  easy      easiest 80% and hardest 20% of images: oracle minus fixed                               (audit m4)
  jpeg      best-mapping shares of c_norm and JPEG and their paired difference                     (audit m4)
  ksplit    KARL headroom split into eps choice and allocation, both definitions                    (audit M3)
  hardsel   hardest 20% selected on neighbouring sizes instead of the compared size                 (audit m14)

    python p1_audit.py              (all sections, 1000 bootstrap draws; about 15 min on a laptop)
    python p1_audit.py karl ed      (selected sections)
Outputs: printed tables and paper1_out/audit_<section>.csv. Test half = second half of
np.random.default_rng(0).permutation(n), as everywhere in the paper. In every bootstrap draw lambda, tau, the
hardest-20% set and every allocation that must meet the budget (spectral predictor, best mappings) are re-solved, so
the mean size is exactly B in each draw. Sections spectral and ratio import spectral_rd_vae_test / rate_savings and
jpeg imports p1_revision; spectral_rd_vae_test needs PyTorch to be installed (it is not used on GPU here).
Significance marks: [+] / [-] interval above / below zero, [n.s.] interval includes zero; no correction for multiple
comparisons is applied.
"""
import csv, os, sys
import numpy as np

RES, OUT, BOOT = "results", "paper1_out", 1000
agg = lambda m: 10 * np.log10(1 / np.mean(m))
mpsnr = lambda m: np.mean(10 * np.log10(1 / m))
pick = lambda D, i: D[np.arange(len(D)), i]
PAIRS = [("spectral_rd_cifar10_64", "Ours", "CIFAR-10"), ("spectral_rd_celeba_64", "Ours", "CelebA"),
         ("spectral_rd_chestxray14_64", "Ours", "ChestX-ray14"), ("odp_s256_celeba", "One-D-Piece", "CelebA"),
         ("odp_s256_cifar10", "One-D-Piece", "CIFAR-10 (upscaled 8x)"), ("karl_celeba", "KARL (fixed budget)", "CelebA"),
         ("karl_cifar10", "KARL (fixed budget)", "CIFAR-10 (upscaled 8x)"), ("flextok_celeba", "FlexTok", "CelebA"),
         ("odp_s256_imagenet", "One-D-Piece", "ImageNet (val)"), ("karl_imagenet", "KARL (fixed budget)", "ImageNet (val)"),
         ("odp_s256_chestxray14", "One-D-Piece", "ChestX-ray14"), ("karl_chestxray14", "KARL (fixed budget)", "ChestX-ray14")]


def split(n):
    p = np.random.default_rng(0).permutation(n)
    return p[:n // 2], p[n // 2:]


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
    big = R.max() + 1
    def idx(t):
        ok = D <= t
        i = np.argmin(np.where(ok, R, big) + 1e-9 * D, 1)
        none = ~ok.any(1)
        i[none] = np.argmin(D[none], 1)
        return i
    lo, hi = D.min() * 0.5, D.max() * 2
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if pick(R, idx(mid)).mean() > target:
            lo = mid
        else:
            hi = mid
    return idx(hi)


def ci(f, n, rng, boot=None):
    """Point estimate on all n test images and percentile CI over bootstrap resamples (f takes an index array)."""
    pt = f(np.arange(n))
    bs = np.array([f(rng.integers(0, n, n)) for _ in range(boot or BOOT)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return pt, lo, hi


fmt = lambda t, d=2: f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def sign(t):
    return " [+]" if t[1] > 0 else (" [-]" if t[2] < 0 else " [n.s.]")


def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"audit_{name}.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def load(f):
    z = np.load(os.path.join(RES, f + ".npz"))
    cal, te = split(len(z["mse"]))
    return z, z["mse"][te].astype(float), z["d_grid"].astype(float), cal, te


# ------------------------------------------------------------------------------------------------ sections
def karl():
    print("\n=== KARL: native (halting) mode against fixed-budget mode, same checkpoint ===")
    print("  (fixed budget between grid sizes: the first column interpolates dB in log tokens, which no mix of the")
    print("   available sizes can reach; the second interpolates MSE linearly in tokens, which a mix of two sizes can.)")
    rng, rows = np.random.default_rng(11), []
    for ds, name in (("celeba", "CelebA"), ("cifar10", "CIFAR-10 (upscaled 8x)"), ("imagenet", "ImageNet (val)"),
                     ("chestxray14", "ChestX-ray14")):
        z, D, dg, _, te = load(f"karl_{ds}")
        KM, KA = z["karl_mse"][te].astype(float), z["karl_active"][te].astype(float)
        R = np.broadcast_to(dg, D.shape)
        i64 = list(dg).index(64)
        # (a) oracle over the halting operating points at a mean of 64 tokens, against fixed budget 64
        g = lambda ix: agg(pick(KM[ix], equal_slope(KM[ix], KA[ix], 64))) - agg(D[ix, i64])
        h = lambda ix: agg(pick(KM[ix], equal_slope(KM[ix], KA[ix], 64))) - agg(pick(D[ix], equal_slope(D[ix], R[ix], 64)))
        a, b = ci(g, len(D), rng), ci(h, len(D), rng)
        # split the total into the mode change and the gain of the oracle over a fixed size WITHIN halting mode.
        # fixed size in halting mode = each image at exactly 64 tokens with its best eps (optimistic; interpolated in
        # log tokens / log MSE, as fixed_in_halting_codec in karl_oracle.py)
        fh = np.empty(len(KM))
        for i in range(len(KM)):
            u = np.unique(KA[i]); dm = np.array([KM[i][KA[i] == v].min() for v in u])
            fh[i] = np.exp(np.interp(np.log(64), np.log(u), np.log(dm)))
        mode = lambda ix: agg(fh[ix]) - agg(D[ix, i64])
        within = lambda ix: agg(pick(KM[ix], equal_slope(KM[ix], KA[ix], 64))) - agg(fh[ix])
        m_, w_ = ci(mode, len(D), rng), ci(within, len(D), rng)
        print(f"  {name}: oracle over halting points (mean 64 tokens) - fixed budget 64 = {fmt(a)} dB, of which")
        print(f"      mode change (fixed 64 in halting mode, best eps per image, optimistic - fixed budget 64) = {fmt(m_)} dB")
        print(f"      oracle over halting points - fixed 64 in halting mode = {fmt(w_)} dB")
        print(f"      halting oracle - fixed-budget oracle = {fmt(b)} dB")
        rows.append([name, "all eps", 64, "halting oracle - fixed budget", *np.round(a, 3)])
        rows.append([name, "all eps", 64, "mode change: fixed in halting mode (best eps) - fixed budget", *np.round(m_, 3)])
        rows.append([name, "all eps", 64, "halting oracle - fixed in halting mode (best eps)", *np.round(w_, 3)])
        rows.append([name, "all eps", 64, "halting oracle - fixed-budget oracle", *np.round(b, 3)])
        # (b) KARL itself at each eps, against the fixed-budget oracle and fixed allocation at the same mean tokens
        for j, e in enumerate(z["eps"]):
            T = KA[:, j].mean()
            if not dg[0] < T < dg[-1] or (j and np.allclose(KA[:, j], KA[:, j - 1])):
                continue
            fo = lambda ix: agg(KM[ix, j]) - agg(pick(D[ix], equal_slope(D[ix], R[ix], KA[ix, j].mean())))
            ff = lambda ix: agg(KM[ix, j]) - np.interp(np.log(KA[ix, j].mean()), np.log(dg),
                                                       [agg(D[ix, k]) for k in range(len(dg))])
            fl = lambda ix: agg(KM[ix, j]) - 10 * np.log10(1 / np.interp(KA[ix, j].mean(), dg, D[ix].mean(0)))
            x, y, l = ci(fo, len(D), rng), ci(ff, len(D), rng), ci(fl, len(D), rng)
            print(f"    eps {e:.2f} ({T:5.1f} tokens): KARL - fixed-budget oracle {fmt(x)}{sign(x)} | KARL - fixed budget, "
                  f"dB interpolated in log tokens (conservative) {fmt(y)} | MSE interpolated linearly in tokens {fmt(l)}")
            rows.append([name, f"{e:.2f}", round(T, 1), "KARL - fixed budget, MSE interpolated linearly", *np.round(l, 3)])
            rows.append([name, f"{e:.2f}", round(T, 1), "KARL - fixed-budget oracle", *np.round(x, 3)])
            rows.append([name, f"{e:.2f}", round(T, 1), "KARL - fixed budget, interpolated", *np.round(y, 3)])
    write("karl", ["dataset", "eps", "mean_tokens", "comparison", "db", "ci_lo", "ci_hi"], rows)


def ed():
    print("\n=== Equal distortion minus fixed allocation (dB) ===")
    print("  (about 40 intervals with no correction for multiple comparisons: marks whose interval ends near zero,")
    print("   e.g. FlexTok at B = 32, should not be leaned on)")
    rng, rows = np.random.default_rng(12), []
    for f, codec, ds in PAIRS:
        _, D, dg, _, _ = load(f)
        out = []
        settings = [(f"B={B}", D, dg, B) for B in (32, 64, 128)]
        cg = [g for g in (32, 64, 128, 256) if g in dg]
        settings.append(("common grid, B=64", D[:, [list(dg).index(g) for g in cg]], np.array(cg, float), 64))
        for lab, DD, gg, B in settings:
            if B not in gg or B <= gg[0] or len(gg) < 4:
                out.append(f"{lab}: n/a"); continue
            Rg = np.broadcast_to(gg, DD.shape); iB = list(gg).index(B)
            t = ci(lambda ix: agg(pick(DD[ix], equal_distortion(DD[ix], Rg[ix], B))) - agg(DD[ix, iB]), len(DD), rng)
            u = ci(lambda ix: mpsnr(pick(DD[ix], equal_distortion(DD[ix], Rg[ix], B))) - mpsnr(DD[ix, iB]), len(DD), rng)
            out.append(f"{lab}: aggregate {t[0]:+.2f}{sign(t)}, mean per-image {u[0]:+.2f}{sign(u)}")
            rows.append([codec, ds, lab, "aggregate PSNR", *np.round(t, 3)])
            rows.append([codec, ds, lab, "mean per-image PSNR", *np.round(u, 3)])
        print(f"  {codec:20s} {ds:23s}\n      " + "\n      ".join(out))
    write("ed", ["codec", "dataset", "setting", "metric", "db", "ci_lo", "ci_hi"], rows)


def perimage():
    print("\n=== Oracle minus fixed at B = 64: aggregate vs mean per-image PSNR ===")
    rng, rows = np.random.default_rng(13), []
    for f, codec, ds in PAIRS:
        _, D, dg, _, _ = load(f)
        R = np.broadcast_to(dg, D.shape); i64 = list(dg).index(64)
        def both(ix):
            es = equal_slope(D[ix], R[ix], 64)
            return agg(pick(D[ix], es)) - agg(D[ix, i64]), mpsnr(pick(D[ix], es)) - mpsnr(D[ix, i64])
        a = ci(lambda ix: both(ix)[0], len(D), rng)
        m = ci(lambda ix: both(ix)[1], len(D), rng)
        es = equal_slope(D, R, 64)
        worse = 100 * np.mean(pick(D, es) > D[:, i64] * (1 + 1e-9))
        better = 100 * np.mean(pick(D, es) < D[:, i64] * (1 - 1e-9))
        # an oracle for mean per-image PSNR: equal slope on log MSE (each image's PSNR is -10 log10 MSE)
        lg = lambda ix: mpsnr(pick(D[ix], equal_slope(np.log(D[ix]), R[ix], 64))) - mpsnr(D[ix, i64])
        L = ci(lg, len(D), rng)
        print(f"  {codec:20s} {ds:23s} aggregate {fmt(a, 3)} | mean per-image {fmt(m, 3)} | images worse {worse:.0f}%, "
              f"better {better:.0f}%, unchanged {100 - worse - better:.0f}% | log-MSE oracle, mean per-image {fmt(L, 3)}")
        rows.append([codec, ds, *np.round(a, 3), *np.round(m, 3), round(worse, 1), round(better, 1), *np.round(L, 3)])
    write("perimage", ["codec", "dataset", "agg_db", "agg_lo", "agg_hi", "mean_db", "mean_lo", "mean_hi", "pct_worse",
                       "pct_better", "logmse_oracle_mean_db", "lo", "hi"], rows)


def spectral():
    print("\n=== Spectral R-D predictor (power law fitted on the calibration half), our VAE, B = 64 ===")
    import spectral_rd_vae_test as srd
    import p1_revision as P
    rng, rows = np.random.default_rng(14), []
    for ds, name in (("cifar10", "CIFAR-10"), ("celeba", "CelebA"), ("chestxray14", "ChestX-ray14")):
        z = np.load(os.path.join(RES, f"spectral_rd_{ds}_64.npz")); dg = list(z["d_grid"]); mse = z["mse"]
        al, lv, band = z["alpha"], z["logvar"], z["band"]
        k, la = srd.fit_power(mse, dg, [i for i, d in enumerate(dg) if 16 <= d <= 256])
        cal, te = split(len(al))
        c1, c0 = np.polyfit(al[cal], k[cal], 1)
        X = lambda ix: np.c_[np.ones(len(ix)), lv[ix], al[ix], band[ix]]
        Bc = np.linalg.lstsq(X(cal), la[cal], rcond=None)[0]
        k_hat, la_hat = np.clip(c0 + c1 * al[te], 0.02, None), X(te) @ Bc
        pred = np.exp(la_hat)[:, None] * np.asarray(dg, float)[None, :] ** (-k_hat[:, None])
        D = mse[te]; dga = np.asarray(dg, float); R = np.broadcast_to(dga, D.shape); i64 = dg.index(64)
        C = np.load(os.path.join(RES, f"cnorm_{ds}_64.npz"))["c_three"]
        J = np.log(np.load(os.path.join(RES, f"jpeg_{ds}_64.npz"))["jpeg_bytes"])
        def shares(ix):                                   # every allocation re-solved on the resample
            d = D[ix]; f = agg(d[:, i64]); ce = agg(pick(d, equal_slope(d, R[ix], 64))) - f
            sp = agg(pick(d, srd.lagrange_alloc(pred[ix], dg, 64))) - f
            bc = agg(pick(d, P.bin_alloc(C[cal], mse[cal], C[te][ix], dga, 10))) - f
            bj = agg(pick(d, P.bin_alloc(J[cal], mse[cal], J[te][ix], dga, 10))) - f
            return sp, 100 * sp / ce, 100 * (sp - bc) / ce, 100 * (sp - bj) / ce
        full = shares(np.arange(len(D)))
        bs = np.array([shares(rng.integers(0, len(D), len(D))) for _ in range(BOOT)])
        t = [(full[q], *np.percentile(bs[:, q], [2.5, 97.5])) for q in range(4)]
        print(f"  {name:13s} gain {fmt(t[0], 3)} dB | share {t[1][0]:.1f}% [{t[1][1]:.1f}, {t[1][2]:.1f}] | "
              f"spectral - c_norm best mapping {fmt(t[2], 1)}{sign(t[2])} points | spectral - JPEG best mapping "
              f"{fmt(t[3], 1)}{sign(t[3])} points")
        rows.append([name, *np.round(t[0], 3), *np.round(t[1], 1), *np.round(t[2], 1), *np.round(t[3], 1)])
    write("spectral", ["dataset", "gain_db", "lo", "hi", "share_pct", "share_lo", "share_hi", "minus_cnorm_best_pts", "lo",
                       "hi", "minus_jpeg_best_pts", "lo", "hi"], rows)


def ratio():
    print("\n=== Codec / VAE on the SAME test images (paired bootstrap), B = 64: native grid and common grid ===")
    import rate_savings as RS
    rng, rows = np.random.default_rng(15), []
    for vae, other, codec, ds in (("spectral_rd_celeba_64", "odp_s256_celeba", "One-D-Piece", "CelebA"),
                                  ("spectral_rd_celeba_64", "karl_celeba", "KARL (fixed budget)", "CelebA"),
                                  ("spectral_rd_celeba_64", "flextok_celeba", "FlexTok", "CelebA"),
                                  ("spectral_rd_cifar10_64", "odp_s256_cifar10", "One-D-Piece", "CIFAR-10 (upscaled 8x)"),
                                  ("spectral_rd_cifar10_64", "karl_cifar10", "KARL (fixed budget)", "CIFAR-10 (upscaled 8x)"),
                                  ("spectral_rd_chestxray14_64", "odp_s256_chestxray14", "One-D-Piece", "ChestX-ray14"),
                                  ("spectral_rd_chestxray14_64", "karl_chestxray14", "KARL (fixed budget)", "ChestX-ray14")):
        zo = np.load(os.path.join(RES, other + ".npz")); _, te = split(len(zo["mse"]))
        zv = np.load(os.path.join(RES, vae + ".npz"))
        A0, ga0 = zv["mse"][te].astype(float), zv["d_grid"].astype(float)
        O0, go0 = zo["mse"][te].astype(float), zo["d_grid"].astype(float)
        for grid_name in ("native", "common"):
            if grid_name == "common":
                cg = [g for g in (32, 64, 128, 256) if g in ga0 and g in go0]
                A, ga = A0[:, [list(ga0).index(g) for g in cg]], np.array(cg, float)
                O, go = O0[:, [list(go0).index(g) for g in cg]], np.array(cg, float)
            else:
                A, ga, O, go = A0, ga0, O0, go0
            st = lambda D, g, ix: RS.stats(D[ix], g, list(g).index(64), {})
            def all4(ix):
                a, o = st(A, ga, ix), st(O, go, ix)
                return o["ceiling_db"] / a["ceiling_db"], o["ceiling_db"] - a["ceiling_db"], o["saving_pct"] - a["saving_pct"]
            full = all4(np.arange(len(te)))
            bs = np.array([all4(rng.integers(0, len(te), len(te))) for _ in range(BOOT)])
            t = [(full[q], *np.percentile(bs[:, q], [2.5, 97.5])) for q in range(3)]
            a, o = st(A, ga, np.arange(len(te))), st(O, go, np.arange(len(te)))
            print(f"  {codec:20s} {ds:23s} {grid_name:6s} grid, n = {len(te)}: VAE {a['ceiling_db']:.3f} dB / "
                  f"{a['saving_pct']:.1f}%, codec {o['ceiling_db']:.3f} dB / {o['saving_pct']:.1f}% | ratio {t[0][0]:.2f} "
                  f"[{t[0][1]:.2f}, {t[0][2]:.2f}] | difference {fmt(t[1], 3)} dB | saving difference {fmt(t[2], 1)}{sign(t[2])} points")
            rows.append([codec, ds, grid_name, len(te), *np.round(t[0], 3), *np.round(t[1], 3), *np.round(t[2], 2)])
    print("  Note: all matched images lie within the first 2,000 evaluation images, which were also used to select the")
    print("  VAE checkpoint (see the paper's Section 4).")
    write("ratio", ["codec", "dataset", "grid", "n_same_images", "ratio", "lo", "hi", "diff_db", "lo", "hi",
                    "saving_diff_pts", "lo", "hi"], rows)


def easy():
    print("\n=== Oracle minus fixed at B = 64, by difficulty (MSE at 64 under fixed allocation) ===")
    rng, rows = np.random.default_rng(16), []
    for f, codec, ds in PAIRS:
        _, D, dg, _, _ = load(f)
        R = np.broadcast_to(dg, D.shape); i64 = list(dg).index(64)
        def part(ix, hard_part):
            d = D[ix]; es = equal_slope(d, R[ix], 64)
            h = d[:, i64] >= np.quantile(d[:, i64], 0.8)
            s = h if hard_part else ~h
            return agg(pick(d[s], es[s])) - agg(d[s, i64])
        e, h = ci(lambda ix: part(ix, False), len(D), rng), ci(lambda ix: part(ix, True), len(D), rng)
        print(f"  {codec:20s} {ds:23s} easiest 80% {fmt(e)}{sign(e)} | hardest 20% {fmt(h)}{sign(h)}")
        rows.append([codec, ds, *np.round(e, 3), *np.round(h, 3)])
    write("easy", ["codec", "dataset", "easy80_db", "lo", "hi", "hard20_db", "lo", "hi"], rows)


def jpeg():
    print("\n=== Best-mapping shares of c_norm and JPEG, and paired JPEG minus c_norm (re-solved in each draw) ===")
    import p1_revision as P
    rng, rows = np.random.default_rng(17), []
    for ds, name in (("cifar10", "CIFAR-10"), ("celeba", "CelebA"), ("chestxray14", "ChestX-ray14")):
        z, D, dg, cal, te = load(f"spectral_rd_{ds}_64")
        C = np.load(os.path.join(RES, f"cnorm_{ds}_64.npz"))["c_three"]
        J = np.log(np.load(os.path.join(RES, f"jpeg_{ds}_64.npz"))["jpeg_bytes"])
        R = np.broadcast_to(dg, D.shape); i64 = list(dg).index(64)
        def three(ix):
            d = D[ix]; f = agg(d[:, i64]); ce = agg(pick(d, equal_slope(d, R[ix], 64))) - f
            bc = agg(pick(d, P.bin_alloc(C[cal], z["mse"][cal], C[te][ix], dg, 10))) - f
            bj = agg(pick(d, P.bin_alloc(J[cal], z["mse"][cal], J[te][ix], dg, 10))) - f
            return 100 * bc / ce, 100 * bj / ce, 100 * (bj - bc) / ce
        full = three(np.arange(len(D)))
        bs = np.array([three(rng.integers(0, len(D), len(D))) for _ in range(BOOT)])
        t = [(full[q], *np.percentile(bs[:, q], [2.5, 97.5])) for q in range(3)]
        print(f"  {name:13s} c_norm {t[0][0]:.1f}% [{t[0][1]:.1f}, {t[0][2]:.1f}] | JPEG {t[1][0]:.1f}% [{t[1][1]:.1f}, "
              f"{t[1][2]:.1f}] | JPEG - c_norm {fmt(t[2], 1)}{sign(t[2])} points")
        rows.append([name, *np.round(t[0], 1), *np.round(t[1], 1), *np.round(t[2], 2)])
    write("jpeg", ["dataset", "cnorm_best_pct", "lo", "hi", "jpeg_best_pct", "lo", "hi", "jpeg_minus_cnorm_pts", "lo", "hi"], rows)


def ksplit():
    print("\n=== KARL headroom split into eps choice and allocation, both definitions (dB, 95% CI) ===")
    print("  same tokens: best point with exactly KARL's token count | no more tokens: best point with at most that count")
    rng, rows = np.random.default_rng(18), []
    for ds, name in (("celeba", "CelebA"), ("cifar10", "CIFAR-10 (upscaled 8x)"), ("imagenet", "ImageNet (val)"),
                     ("chestxray14", "ChestX-ray14")):
        z, _, _, _, te = load(f"karl_{ds}")
        KM, KA = z["karl_mse"][te].astype(float), z["karl_active"][te].astype(float)
        for j, e in enumerate(z["eps"]):
            if j and np.allclose(KA[:, j], KA[:, j - 1]):
                continue
            def parts(ix):
                D, Rr, t = KM[ix], KA[ix], KA[ix, j]
                k = D[:, j]; es = pick(D, equal_slope(D, Rr, t.mean()))
                same = np.where(Rr == t[:, None], D, np.inf).min(1)
                le = np.where(Rr <= t[:, None], D, np.inf).min(1)
                return agg(es) - agg(k), agg(same) - agg(k), agg(es) - agg(same), agg(le) - agg(k), agg(es) - agg(le)
            full = parts(np.arange(len(KM)))
            bs = np.array([parts(rng.integers(0, len(KM), len(KM))) for _ in range(BOOT)])
            t = [(full[q], *np.percentile(bs[:, q], [2.5, 97.5])) for q in range(5)]
            print(f"  {name:23s} eps {e:.2f}: headroom {fmt(t[0])} | same tokens: eps {fmt(t[1])}, allocation {fmt(t[2])} | "
                  f"no more tokens: eps {fmt(t[3])}, allocation {fmt(t[4])}")
            rows.append([name, f"{e:.2f}", *[round(x, 3) for q in t for x in q]])
    write("ksplit", ["dataset", "eps"] + [f"{a}_{b}" for a in ("headroom", "eps_same", "alloc_same", "eps_nomore", "alloc_nomore")
                                          for b in ("db", "lo", "hi")], rows)


def hardsel():
    print("\n=== Hardest 20%: oracle minus fixed at B = 64, hardest set selected on different sizes ===")
    rng, rows = np.random.default_rng(19), []
    for f, codec, ds in PAIRS:
        _, D, dg, _, _ = load(f)
        R = np.broadcast_to(dg, D.shape); i64 = list(dg).index(64)
        lo_i, hi_i = i64 - 1, min(i64 + 1, len(dg) - 1)
        def part(ix, sel):
            d = D[ix]; es = equal_slope(d, R[ix], 64)
            score = d[:, i64] if sel == "64" else np.sqrt(d[:, lo_i] * d[:, hi_i])
            h = score >= np.quantile(score, 0.8)
            return agg(pick(d[h], es[h])) - agg(d[h, i64])
        a, b = ci(lambda ix: part(ix, "64"), len(D), rng), ci(lambda ix: part(ix, "nb"), len(D), rng)
        print(f"  {codec:20s} {ds:23s} selected on MSE at 64 {fmt(a)} | on MSE at {int(dg[lo_i])} and {int(dg[hi_i])} {fmt(b)}")
        rows.append([codec, ds, *np.round(a, 3), *np.round(b, 3)])
    write("hardsel", ["codec", "dataset", "sel64_db", "lo", "hi", "neighbour_db", "lo", "hi"], rows)


SECTIONS = dict(karl=karl, ed=ed, perimage=perimage, spectral=spectral, ratio=ratio, easy=easy, jpeg=jpeg,
                ksplit=ksplit, hardsel=hardsel)

if __name__ == "__main__":
    for s in (sys.argv[1:] or SECTIONS):
        SECTIONS[s]()
