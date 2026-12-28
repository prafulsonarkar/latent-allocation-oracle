"""
p1_revision.py -- extra analyses asked for in the internal review of Paper 1 (Dec 2026).
CPU only; reads results/*.npz.  Run from the repository root:  python p1_revision.py --boot 1000

B1 KARL headroom split into a same-token-count part (choice of eps only) and an allocation part
B2 KARL: every eps setting (appendix table)
B3 equal distortion minus fixed, with 95% CIs (Table 3 supplement)
B4 5th-percentile PSNR and complexity-quintile gaps (tables for numbers now only in the text)
B5 envelope check for KARL (fixed-T grid and eps operating points)
B6 Table 4 (hardest 20%) at 1000 bootstrap draws
B7 c_norm: best per-bin allocation fitted on the calibration half, scored on the test half
B8 rate of our VAE in nats (per-image KL at 64 dims)
"""
import argparse, csv, os
import numpy as np
from rule_test_v2 import equal_slope, equal_distortion
from paper1_figures import SEED

B = 64
DS = {"cifar10": "CIFAR-10", "celeba": "CelebA", "chestxray14": "ChestX-ray14"}


def agg(m):
    return 10 * np.log10(1 / np.mean(m))


def pick(D, i):
    return D[np.arange(len(D)), i]


def halves(n):
    p = np.random.default_rng(SEED).permutation(n)
    return p[: n // 2], p[n // 2:]


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def fmt(v, c):
    return f"{v:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]"


# ---------------------------------------------------------------- B1, B2, B5
def karl(res, boot, rng, rows):
    print("\n=== B1/B2  KARL: headroom = same-count (eps choice) + allocation ===")
    for ds in ["cifar10", "celeba"]:
        z = np.load(os.path.join(res, f"karl_{ds}.npz"))
        _, te = halves(len(z["karl_mse"]))
        D, R = z["karl_mse"][te], z["karl_active"][te].astype(float)
        prev = None
        for j, e in enumerate(z["eps"]):
            if prev is not None and np.array_equal(R[:, j], prev):
                print(f"  {DS[ds]} eps {e:.2f}: identical to previous eps (skipped)")
                continue
            prev = R[:, j]

            def parts(Dx, Rx):
                k, t = Dx[:, j], Rx[:, j]
                es = pick(Dx, equal_slope(Dx, Rx, t.mean()))
                ed = pick(Dx, equal_distortion(Dx, Rx, t.mean()))
                same = np.where(Rx == t[:, None], Dx, np.inf).min(1)
                return agg(es) - agg(k), agg(same) - agg(k), agg(ed) - agg(k)
            pt = parts(D, R)
            bs = np.array([parts(D[ix], R[ix]) for ix in (rng.integers(0, len(D), len(D)) for _ in range(boot))])
            alloc = bs[:, 0] - bs[:, 1]
            print(f"  {DS[ds]:9s} eps {e:.2f}  tokens {R[:, j].mean():6.1f}  KARL {agg(D[:, j]):6.2f} dB | headroom {fmt(pt[0], ci(bs[:, 0]))}"
                  f" | same-count {fmt(pt[1], ci(bs[:, 1]))} | allocation {fmt(pt[0] - pt[1], ci(alloc))}"
                  f" | KARL->ED {pt[2]:+.3f}  share same-count {100 * pt[1] / max(pt[0], 1e-9):.0f}%")
            rows.append(["B1B2", DS[ds], f"{e:.2f}", f"{R[:, j].mean():.1f}", f"{agg(D[:, j]):.2f}", f"{pt[0]:.3f}", f"{pt[1]:.3f}",
                         f"{pt[0] - pt[1]:.3f}", f"{ci(alloc)[0]:.3f}", f"{ci(alloc)[1]:.3f}"])
        # B5 envelope on the fixed-T grid
        cur, dg = z["mse"][te], z["d_grid"].astype(float)
        mono = np.mean(np.all(np.diff(cur, axis=1) <= 0, axis=1))
        env = np.minimum.accumulate(cur, axis=1)
        Rg = np.broadcast_to(dg, cur.shape).copy()
        i64 = list(dg).index(B)
        c_raw = agg(pick(cur, equal_slope(cur, Rg, B))) - agg(cur[:, i64])
        c_env = agg(pick(env, equal_slope(env, Rg, B))) - agg(env[:, i64])
        print(f"  B5 {DS[ds]} KARL fixed-T: monotone curves {100 * mono:.0f}% | ceiling {c_raw:.3f} dB, envelope {c_env:.3f} dB, removes {c_raw - c_env:+.3f}")
        rows.append(["B5", DS[ds], "", "", "", f"{c_raw:.3f}", f"{c_env:.3f}", f"{100 * mono:.0f}", "", ""])


# ---------------------------------------------------------------- B3, B4, B6
def rules(res, boot, rng, rows):
    print("\n=== B3/B4/B6  ED - fixed with CIs; hardest 20%; 5th percentile ===")
    files = [(f"spectral_rd_{d}_64", "Ours", d) for d in DS] + [(f"odp_s256_{d}", "One-D-Piece", d) for d in ["cifar10", "celeba"]] + \
            [(f"karl_{d}", "KARL", d) for d in ["cifar10", "celeba"]] + [("flextok_celeba", "FlexTok", "celeba")]
    for f, codec, ds in files:
        z = np.load(os.path.join(res, f + ".npz"))
        _, te = halves(len(z["mse"]))
        cur, dg = z["mse"][te], z["d_grid"].astype(float)
        i64 = list(dg).index(B)

        def all_(c):
            Rg = np.broadcast_to(dg, c.shape).copy()
            hard = c[:, i64] >= np.quantile(c[:, i64], 0.8)
            out = {}
            for name, idx in [("fixed", np.full(len(c), i64)), ("ED", equal_distortion(c, Rg, B)), ("ES", equal_slope(c, Rg, B))]:
                m = pick(c, idx)
                out[name] = (agg(m), agg(m[hard]), np.percentile(10 * np.log10(1 / m), 5), dg[idx].mean())
            return out
        pt = all_(cur)
        bs = [all_(cur[ix]) for ix in (rng.integers(0, len(cur), len(cur)) for _ in range(boot))]

        def d(a, b, k):
            return pt[a][k] - pt[b][k], ci([x[a][k] - x[b][k] for x in bs])
        edf, esf, ese = d("ED", "fixed", 0), d("ES", "fixed", 0), d("ES", "ED", 0)
        hed, hes, hese = d("ED", "fixed", 1), d("ES", "fixed", 1), d("ES", "ED", 1)
        p_ed, p_es = d("ED", "fixed", 2), d("ES", "fixed", 2)
        print(f"  {codec:11s} {DS[ds]:12s} mean sizes fixed/ED/ES {pt['fixed'][3]:.1f}/{pt['ED'][3]:.1f}/{pt['ES'][3]:.1f}")
        print(f"      aggregate: ED-fixed {fmt(*edf)}  ES-fixed {fmt(*esf)}  ES-ED {fmt(*ese)}")
        print(f"      hardest20: ED-fixed {fmt(*hed)}  ES-fixed {fmt(*hes)}  ES-ED {fmt(*hese)}")
        print(f"      p5 PSNR:   fixed {pt['fixed'][2]:.2f}  ED {pt['ED'][2]:.2f}  ES {pt['ES'][2]:.2f}  | ED-fixed {fmt(*p_ed)}  ES-fixed {fmt(*p_es)}")
        rows.append(["B3B4B6", codec, DS[ds], f"{pt['ED'][3]:.1f}", f"{edf[0]:.3f}", f"{edf[1][0]:.3f}", f"{edf[1][1]:.3f}",
                     f"{hese[0]:.3f}", f"{hese[1][0]:.3f}", f"{hese[1][1]:.3f}", f"{pt['fixed'][2]:.2f}", f"{pt['ED'][2]:.2f}", f"{pt['ES'][2]:.2f}"])


# ---------------------------------------------------------------- B4 quintiles, B7 c_norm mapping
def cnorm_alloc(c, dg, d_avg):
    g = np.log(dg)
    def idx(s):
        return np.abs(np.log(np.clip(s * (0.5 + c), dg[0], dg[-1]))[:, None] - g[None, :]).argmin(1)
    lo, hi = 1e-3, 1e4
    for _ in range(100):
        s = np.sqrt(lo * hi)
        if dg[idx(s)].mean() > d_avg:
            hi = s
        else:
            lo = s
    return idx(lo)


def bin_alloc(c_fit, D_fit, c_te, dg, nb):
    """Best size per c_norm bin: equal slope over bin-mean curves, fitted on the calibration half."""
    edges = np.quantile(c_fit, np.linspace(0, 1, nb + 1)[1:-1])
    bf, bt = np.digitize(c_fit, edges), np.digitize(c_te, edges)
    curves = np.stack([D_fit[bf == b].mean(0) for b in range(nb)])
    # greedy marginal allocation on the bin-mean curves, image by image, so the test mean size is exactly B.
    # Within a bin, images with higher c_norm are upgraded first.
    lev = np.zeros(len(c_te), int)
    order = {b: np.where(bt == b)[0][np.argsort(-c_te[bt == b])] for b in range(nb)}
    budget = B * len(c_te) - dg[0] * len(c_te)
    while True:
        best, bb = 0.0, None
        for b in range(nb):
            ids = order[b]
            if len(ids) == 0:
                continue
            k = lev[ids].min()
            if k + 1 >= len(dg):
                continue
            gain = (curves[b, k] - curves[b, k + 1]) / (dg[k + 1] - dg[k])
            if gain > best:
                best, bb = gain, b
        if bb is None:
            break
        ids = order[bb]
        k = lev[ids].min()
        todo = ids[lev[ids] == k]
        step = dg[k + 1] - dg[k]
        n = int(min(len(todo), budget // step))
        if n == 0:
            break
        lev[todo[:n]] += 1
        budget -= n * step
        if n < len(todo):
            break
    return lev


def cnorm(res, rows):
    print("\n=== B4/B7  c_norm: quintile gaps and best per-bin mapping ===")
    for ds in DS:
        z = np.load(os.path.join(res, f"spectral_rd_{ds}_64.npz"))
        C = np.load(os.path.join(res, f"cnorm_{ds}_64.npz"))
        cal, te = halves(len(z["mse"]))
        dg = z["d_grid"].astype(float)
        i64 = list(dg).index(B)
        cur, c = z["mse"][te], C["c_three"][te]
        Rg = np.broadcast_to(dg, cur.shape).copy()
        fixed = agg(cur[:, i64])
        es = equal_slope(cur, Rg, B)
        ceil = agg(pick(cur, es)) - fixed
        ic = cnorm_alloc(c, dg, B)
        g = agg(pick(cur, ic)) - fixed
        q = np.digitize(c, np.quantile(c, [0.2, 0.4, 0.6, 0.8]))

        def gap(idx):
            m = pick(cur, idx)
            return agg(m[q == 0]) - agg(m[q == 4])
        print(f"  {DS[ds]:12s} ceiling {ceil:.3f} | c_norm (0.5+c rule) {g:.3f} dB = {100 * g / ceil:.1f}% (mean size {dg[ic].mean():.1f})")
        print(f"      Q1-Q5 gap (quintiles of c_norm): fixed {gap(np.full(len(cur), i64)):.2f}  c_norm {gap(ic):.2f}  oracle {gap(es):.2f}")
        rows.append(["B4q", DS[ds], f"{gap(np.full(len(cur), i64)):.2f}", f"{gap(ic):.2f}", f"{gap(es):.2f}"])
        for nb in [5, 10, 20]:
            ib = bin_alloc(C["c_three"][cal], z["mse"][cal], c, dg, nb)
            gb = agg(pick(cur, ib)) - fixed
            print(f"      best mapping, {nb:2d} bins fitted on calibration half: {gb:+.3f} dB = {100 * gb / ceil:.1f}% of ceiling (test mean size {dg[ib].mean():.1f})")
            rows.append(["B7", DS[ds], nb, f"{gb:.3f}", f"{100 * gb / ceil:.1f}", f"{dg[ib].mean():.1f}"])
        ib = bin_alloc(c, cur, c, dg, 10)        # fitted on the test half itself (optimistic, as in the review)
        gb = agg(pick(cur, ib)) - fixed
        print(f"      best mapping, 10 bins fitted on the TEST half (optimistic): {gb:+.3f} dB = {100 * gb / ceil:.1f}%")
        # how wide is the 0.5 + c rule?
        print(f"      size range used by the 0.5+c rule: {np.percentile(dg[ic], 5):.0f}-{np.percentile(dg[ic], 95):.0f} (5th-95th pct); oracle {np.percentile(dg[es], 5):.0f}-{np.percentile(dg[es], 95):.0f}")


# ---------------------------------------------------------------- B8
def rate(res, rows):
    print("\n=== B8  rate of our VAE in nats (KL at 64 dims, test half) ===")
    for ds in DS:
        r = np.load(os.path.join(res, f"rate_{ds}_64.npz"))
        _, te = halves(len(r["kl_d"]))
        kl = r["kl_d"][te]
        p5, p50, p95 = np.percentile(kl, [5, 50, 95])
        bits = kl / np.log(2)
        print(f"  {DS[ds]:12s} d={int(r['d'])}: KL mean {kl.mean():.1f} nats ({bits.mean():.0f} bits), 5th-95th {p5:.0f}-{p95:.0f} nats, "
              f"ratio p95/p5 {p95 / p5:.2f}; at 256 dims mean {r['kl_full'][te].mean():.0f} nats")
        rows.append(["B8", DS[ds], f"{kl.mean():.1f}", f"{p5:.0f}", f"{p95:.0f}", f"{r['kl_full'][te].mean():.0f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(1)
    rows = []
    karl(a.results, a.boot, rng, rows)
    rules(a.results, a.boot, rng, rows)
    cnorm(a.results, rows)
    rate(a.results, rows)
    with open(os.path.join(a.out, "table_revision.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    print(f"\nsaved {a.out}/table_revision.csv")


if __name__ == "__main__":
    main()
