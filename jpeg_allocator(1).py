"""
Note: point estimates match the paper; its CIs re-select the rule scale in each draw (rate_savings.stats),
so they are narrower than the fixed-rule CIs printed here. "c_norm" uses training min-max scaling, "c_norm_pct" and
"JPEG" use the 1st/99th percentiles of the calibration half; the best mapping does not depend on the scaling.
jpeg_allocator.py -- JPEG file size as a training-free complexity score (Paper 1 revision; answers
"why only c_norm?").  Same images, order and halves as results/spectral_rd_<ds>_64.npz.

Step 1 (lab PC, CPU is enough; needs the image folders used for the VAE):
  python jpeg_allocator.py sizes --dataset cifar10     --root <CIFAR-10 root>
  python jpeg_allocator.py sizes --dataset celeba      --root D:/new_vae_research/celeba64
  python jpeg_allocator.py sizes --dataset chestxray14 --root <ChestX-ray14 64x64 folder>
      -> results/jpeg_<ds>_64.npz  (JPEG bytes per image at quality 75, the 64x64 image the VAE sees)
Step 2 (any PC, CPU):
  python jpeg_allocator.py analyse --boot 1000
      -> paper1_out/table_jpeg.csv and a printed comparison with c_norm
"""
import argparse, csv, io, os
import numpy as np

B = 64
SEED = 0          # same split seed as paper1_figures.SEED


def _pick(D, i):
    return D[np.arange(len(D)), i]


def equal_slope(D, R, target):
    """Copy of rule_test_v2.equal_slope (copied so this script needs no other file)."""
    lo, hi = 1e-14, 1e2
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if _pick(R, np.argmin(D + mid * R, 1)).mean() > target:
            lo = mid
        else:
            hi = mid
    return np.argmin(D + hi * R, 1)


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


def sizes(a):
    from PIL import Image
    from nested_vae_spectral import get_datasets
    _, ev = get_datasets(a.dataset, a.root, 64, n_eval=a.n_eval)
    out = np.zeros(len(ev))
    for i in range(len(ev)):
        x = ev[i][0]                                             # tensor 3x64x64 in [0, 1]
        arr = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=a.quality)
        out[i] = buf.tell()
        if i % 2000 == 0:
            print(f"  {i}/{len(ev)}", flush=True)
    os.makedirs(a.results, exist_ok=True)
    p = os.path.join(a.results, f"jpeg_{a.dataset}_64.npz")
    np.savez(p, jpeg_bytes=out, quality=a.quality)
    ref = np.load(os.path.join(a.results, f"spectral_rd_{a.dataset}_64.npz"))["mse"]
    print(f"saved {p} ({len(out)} images); spectral_rd file has {len(ref)} images "
          f"-- these must be equal, otherwise stop")


def analyse(a):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1)
    agg = lambda m: 10 * np.log10(1 / np.mean(m))
    pick = lambda D, i: D[np.arange(len(D)), i]
    rows = []
    for ds in ["cifar10", "celeba", "chestxray14"]:
        jp = os.path.join(a.results, f"jpeg_{ds}_64.npz")
        if not os.path.exists(jp):
            print("missing", jp); continue
        z = np.load(os.path.join(a.results, f"spectral_rd_{ds}_64.npz"))
        J = np.log(np.load(jp)["jpeg_bytes"])
        C = np.load(os.path.join(a.results, f"cnorm_{ds}_64.npz"))["c_three"]
        n = len(z["mse"]); assert len(J) == n, "image sets differ"
        p = np.random.default_rng(SEED).permutation(n); cal, te = p[: n // 2], p[n // 2:]
        lo, hi = np.percentile(J[cal], [1, 99])                  # normalise on the calibration half
        j01 = np.clip((J - lo) / (hi - lo), 0, 1)
        dg = z["d_grid"].astype(float); i64 = list(dg).index(B)
        cur = z["mse"][te]; R = np.broadcast_to(dg, cur.shape).copy()
        ceil = agg(pick(cur, equal_slope(cur, R, B))) - agg(cur[:, i64])

        def share(idx, ix=None):
            c = cur if ix is None else cur[ix]
            i = idx if ix is None else idx[ix]
            ce = ceil if ix is None else agg(pick(c, equal_slope(c, R[ix], B))) - agg(c[:, i64])
            return 100 * (agg(pick(c, i)) - agg(c[:, i64])) / ce
        clo, chi = np.percentile(C[cal], [1, 99])                # same percentile scaling for c_norm
        c01 = np.clip((C - clo) / (chi - clo), 0, 1)
        res = {}
        for name, score in (("JPEG", j01), ("c_norm", C), ("c_norm_pct", c01)):
            rule = cnorm_alloc(score[te], dg, B)
            best = bin_alloc(score[cal], z["mse"][cal], score[te], dg, 10)
            rho = spearmanr(score[te], np.log(cur[:, i64])).correlation
            bs = [share(rule, ix) for ix in (rng.integers(0, len(cur), len(cur)) for _ in range(a.boot))]
            res[name] = (rho, share(rule), np.percentile(bs, [2.5, 97.5]), share(best), dg[rule].mean())
        print(f"\n{ds}: ceiling {ceil:.3f} dB")
        for name, (rho, sh, ci, bm, ms) in res.items():
            print(f"  {name:10s} Spearman with log MSE@64 {rho:.2f} | s(0.5+c) rule share {sh:.1f}% [{ci[0]:.1f}, {ci[1]:.1f}]"
                  f" (mean size {ms:.1f}) | best mapping {bm:.1f}%")
            rows.append([ds, name, f"{rho:.3f}", f"{sh:.2f}", f"{ci[0]:.2f}", f"{ci[1]:.2f}", f"{bm:.2f}"])
        print(f"  Spearman(JPEG, c_norm) = {spearmanr(J[te], C[te]).correlation:.2f}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "table_jpeg.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["dataset", "score", "spearman_logmse64", "rule_share", "ci_lo", "ci_hi", "best_mapping_share"])
        w.writerows(rows)
    print(f"\nsaved {a.out}/table_jpeg.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sizes", "analyse"])
    ap.add_argument("--dataset", choices=["cifar10", "celeba", "chestxray14"])
    ap.add_argument("--root"); ap.add_argument("--n_eval", type=int, default=10000)
    ap.add_argument("--quality", type=int, default=75)
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    {"sizes": sizes, "analyse": analyse}[a.cmd](a)
