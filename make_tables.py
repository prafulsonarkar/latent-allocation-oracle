"""
make_tables.py -- writes the LaTeX bodies of the paper's main tables straight from results/*.npz (CPU only), so that
no number is typed by hand. One bootstrap per pair (1000 draws, seed 1), with lambda, tau, s, the hardest-20% set and
every budget re-solved in each draw; the oracle never exceeds the budget.

    python make_tables.py            -> paper1_out/tables/*.tex  (+ a printed summary)
Tables: ceiling (Table 2), rule (Table 3), worst (Table 4), p5 (appendix), karl (Table 5), karl_all (appendix),
karl_mode (native mode against fixed budget).
"""
import os
import numpy as np
import rate_savings as RS     # same rate-saving definition as Table 8 (oracle_rate_for_mse)

RES, OUT, BOOT = "results", os.path.join("paper1_out", "tables"), 1000
agg = lambda m: 10 * np.log10(1 / np.mean(m))
mps = lambda m: np.mean(10 * np.log10(1 / m))
pick = lambda D, i: D[np.arange(len(D)), i]
DAG = r"$^{\dagger}$"
PAIRS = [  # file, codec label, dataset label (in table order)
    ("spectral_rd_cifar10_64", "Ours", "CIFAR-10"), ("spectral_rd_celeba_64", "Ours", "CelebA"),
    ("spectral_rd_chestxray14_64", "Ours", "ChestX-ray14"),
    ("odp_s256_imagenet", "One-D-Piece", "ImageNet"), ("odp_s256_celeba", "One-D-Piece", "CelebA"),
    ("odp_s256_chestxray14", "One-D-Piece", "ChestX-ray14"), ("odp_s256_cifar10", "One-D-Piece", "CIFAR-10" + DAG),
    ("karl_imagenet", "KARL (fixed budget)", "ImageNet"), ("karl_celeba", "KARL (fixed budget)", "CelebA"),
    ("karl_chestxray14", "KARL (fixed budget)", "ChestX-ray14"), ("karl_cifar10", "KARL (fixed budget)", "CIFAR-10" + DAG),
    ("flextok_celeba", "FlexTok", "CelebA")]
KARL = [("imagenet", "ImageNet"), ("celeba", "CelebA"), ("chestxray14", "ChestX-ray14"), ("cifar10", "CIFAR-10" + DAG)]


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


def size_at_psnr(D, R, psnr):
    """Smallest mean size at which the oracle reaches a given aggregate PSNR (linear between lambda steps)."""
    lam = np.geomspace(1e-14, 1e2, 400)
    pts = [(pick(R, i).mean(), agg(pick(D, i))) for i in (np.argmin(D + l * R, 1) for l in lam)]
    r, p = map(np.array, zip(*sorted(set(pts))))
    keep = np.maximum.accumulate(p) == p
    return float(np.interp(psnr, p[keep], r[keep]))


def stats(D, dg, B=64):
    R = np.broadcast_to(dg, D.shape); iB = list(dg).index(B)
    f, es, ed = D[:, iB], pick(D, equal_slope(D, R, B)), pick(D, equal_distortion(D, R, B))
    h = f >= np.quantile(f, 0.8)
    pf, pe, pd = (10 * np.log10(1 / x) for x in (f, es, ed))
    return dict(fixed=agg(f), es=agg(es), ed=agg(ed), ceil=agg(es) - agg(f), save=RS.stats(D, dg, iB, {})["saving_pct"],
                ed_fixed=agg(ed) - agg(f), es_ed=agg(es) - agg(ed), mean_gain=mps(es) - mps(f),
                h_fixed=agg(f[h]), h_ed=agg(ed[h]), h_es=agg(es[h]), h_es_ed=agg(es[h]) - agg(ed[h]),
                p5_fixed=np.percentile(pf, 5), p5_ed=np.percentile(pd, 5), p5_es=np.percentile(pe, 5))


def boot(fn, n, rng):
    full = fn(np.arange(n))
    bs = [fn(rng.integers(0, n, n)) for _ in range(BOOT)]
    return {k: (full[k], *np.percentile([b[k] for b in bs], [2.5, 97.5])) for k in full}


f2 = lambda t, d=2: f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"
def s2(t, d=2):
    g = lambda x: f"${x:+.{d}f}$" if x < 0 else f"$+{x:.{d}f}$"
    return f"{g(t[0])} [{g(t[1])}, {g(t[2])}]"


def grouped(rows, codecs):
    out, prev = [], None
    for codec, line in zip(codecs, rows):
        if prev is not None and codec != prev:
            out.append(r"\midrule")
        n = codecs.count(codec)
        lab = (rf"\multirow{{{n}}}{{*}}{{{codec}}}" if n > 1 else codec) if codec != prev else ""
        out.append(f"{lab} & {line} \\\\"); prev = codec
    return "\n".join(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(1)
    S, codecs = {}, []
    for f, codec, ds in PAIRS:
        z = np.load(os.path.join(RES, f + ".npz")); _, te = split(len(z["mse"]))
        D, dg = z["mse"][te].astype(float), z["d_grid"].astype(float)
        S[f] = boot(lambda ix: stats(D[ix], dg), len(D), rng); codecs.append(codec)
        t = S[f]; print(f"{f:28s} ceiling {f2(t['ceil'], 3)} | saving {f2(t['save'], 1)} | ED-fixed {s2(t['ed_fixed'])} | ES-ED {f2(t['es_ed'])}")
    ds_of = {f: ds for f, _, ds in PAIRS}
    T = lambda key: [f"{ds_of[f]} & " + key(S[f]) for f, _, _ in PAIRS]
    open(os.path.join(OUT, "ceiling.tex"), "w").write(grouped(T(lambda t: f"{t['fixed'][0]:.2f} & {t['es'][0]:.2f} & {f2(t['ceil'], 3)} & "
                                                              f"{f2(t['save'], 1)} & {f2(t['mean_gain'])}"), codecs))
    open(os.path.join(OUT, "rule.tex"), "w").write(grouped(T(lambda t: f"{t['fixed'][0]:.2f} & {t['ed'][0]:.2f} & {t['es'][0]:.2f} & "
                                                           f"{s2(t['ed_fixed'])} & {f2(t['es_ed'])}"), codecs))
    open(os.path.join(OUT, "worst.tex"), "w").write(grouped(T(lambda t: f"{t['fixed'][0]:.2f} & {t['ed'][0]:.2f} & {t['es'][0]:.2f} & "
                                                            f"{t['h_fixed'][0]:.2f} & {t['h_ed'][0]:.2f} & {t['h_es'][0]:.2f} & {s2(t['h_es_ed'])}"), codecs))
    open(os.path.join(OUT, "p5.tex"), "w").write(grouped(T(lambda t: f"{t['p5_fixed'][0]:.2f} & {t['p5_ed'][0]:.2f} & {t['p5_es'][0]:.2f}"), codecs))

    # ------------------------------------------------------------------ KARL, halting mode
    rows_all, rows_main, rows_mode = [], [], []
    for ds, name in KARL:
        z = np.load(os.path.join(RES, f"karl_{ds}.npz")); _, te = split(len(z["mse"]))
        KM, KA = z["karl_mse"][te].astype(float), z["karl_active"][te].astype(float)
        D, dg = z["mse"][te].astype(float), z["d_grid"].astype(float)
        keep = [j for j in range(len(z["eps"])) if not (j and np.allclose(KA[:, j], KA[:, j - 1]))]
        T_ = KA.mean(0)
        above = [j for j in keep if T_[j] > 64]; below = [j for j in keep if T_[j] < 64]
        main = ([above[-1]] if above else []) + ([below[0]] if below else [])
        for j in keep:
            if T_[j] < 32.5 and j != keep[0] and T_[keep[keep.index(j) - 1]] < 32.5:
                continue                                      # every image already at the 32-token floor
            def one(ix):
                d, r, t = KM[ix], KA[ix], KA[ix, j]
                k = agg(d[:, j]); es = agg(pick(d, equal_slope(d, r, t.mean())))
                same = agg(np.where(r == t[:, None], d, np.inf).min(1))
                ed = agg(pick(d, equal_distortion(d, r, t.mean())))
                return dict(karl=k, head=es - k, eps=same - k, alloc=es - same, ed_es=es - ed)
            b = boot(one, len(KM), rng)
            line = (f"{name} & {z['eps'][j]:.2f} & {T_[j]:.1f} & {b['karl'][0]:.2f} & {f2(b['head'])} & {f2(b['eps'])} & "
                    f"{f2(b['alloc'])}")
            rows_all.append(line + r" \\")
            if j in main:
                rows_main.append(line + f" & {f2(b['ed_es'])} \\\\")
        rows_all.append(r"\midrule")
        # native mode against fixed budget at a mean of 64 tokens
        fh = np.empty(len(KM))
        for i in range(len(KM)):
            u = np.unique(KA[i]); dm = np.array([KM[i][KA[i] == v].min() for v in u])
            fh[i] = np.exp(np.interp(np.log(64), np.log(u), np.log(dm)))
        i64 = list(dg).index(64)
        def mode(ix):
            ho = agg(pick(KM[ix], equal_slope(KM[ix], KA[ix], 64)))
            fo = agg(pick(D[ix], equal_slope(D[ix], np.broadcast_to(dg, D[ix].shape), 64)))
            return dict(total=ho - agg(D[ix, i64]), mode=agg(fh[ix]) - agg(D[ix, i64]), within=ho - agg(fh[ix]), vs_fo=ho - fo)
        b = boot(mode, len(KM), rng)
        rows_mode.append(f"{name} & {s2(b['total'])} & {s2(b['mode'])} & {s2(b['within'])} & {s2(b['vs_fo'])} \\\\")
        print(f"KARL {name}: total {s2(b['total'])} = mode {s2(b['mode'])} + within {s2(b['within'])}")
    open(os.path.join(OUT, "karl.tex"), "w").write("\n".join(rows_main))
    open(os.path.join(OUT, "karl_all.tex"), "w").write("\n".join(rows_all[:-1]))
    open(os.path.join(OUT, "karl_mode.tex"), "w").write("\n".join(rows_mode))
    print(f"wrote {OUT}/*.tex")




def edsweep():
    """Appendix table: equal distortion minus fixed across budgets, grids and metrics (from p1_audit.py ed)."""
    import csv
    rows = list(csv.DictReader(open(os.path.join("paper1_out", "audit_ed.csv"))))
    cell = {}
    for r in rows:
        lo, hi, v = float(r["ci_lo"]), float(r["ci_hi"]), float(r["db"])
        mark = "" if lo <= 0 <= hi else ("$^{+}$" if lo > 0 else "$^{-}$")
        cell[(r["codec"], r["dataset"], r["setting"], r["metric"])] = f"${v:+.2f}${mark}"
    order = [("Ours", "CIFAR-10"), ("Ours", "CelebA"), ("Ours", "ChestX-ray14"), ("One-D-Piece", "ImageNet (val)"),
             ("One-D-Piece", "CelebA"), ("One-D-Piece", "ChestX-ray14"), ("One-D-Piece", "CIFAR-10 (upscaled 8x)"),
             ("KARL (fixed budget)", "ImageNet (val)"), ("KARL (fixed budget)", "CelebA"),
             ("KARL (fixed budget)", "ChestX-ray14"), ("KARL (fixed budget)", "CIFAR-10 (upscaled 8x)"), ("FlexTok", "CelebA")]
    sets = ["B=32", "B=64", "B=128", "common grid, B=64"]
    out = []
    for c, d in order:
        vals = [cell.get((c, d, st, m), "--") for st in sets for m in ("aggregate PSNR", "mean per-image PSNR")]
        dl = d.replace(" (val)", "").replace(" (upscaled 8x)", DAG)
        out.append(f"{c} & {dl} & " + " & ".join(vals) + r" \\")
    open(os.path.join(OUT, "edsweep.tex"), "w").write("\n".join(out))
    print("wrote edsweep.tex")


if __name__ == "__main__":
    main()
    if os.path.exists(os.path.join("paper1_out", "audit_ed.csv")):
        edsweep()                       # needs `python p1_audit.py ed` first
    else:
        print("skipped edsweep.tex: run `python p1_audit.py ed` first")
