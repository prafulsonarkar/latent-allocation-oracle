"""
lpips_oracle.py -- does the oracle picture change if distortion is LPIPS instead of MSE?  (Paper 1 revision, R#44)

Runs on CelebA for two codecs: our nested-dropout VAE (64x64) and One-D-Piece-S-256 (256x256).
The same images, order and test half as results/spectral_rd_celeba_64.npz and results/odp_s256_celeba.npz.

Needs the Paper 1 version of nested_vae_spectral.py (D_GRID with 48, d_max 256, `rate` command).

Step 1 (lab PC, GPU), one command per codec:
  pip install lpips
  python lpips_oracle.py vae --root D:/data/celeba64 --ckpt runs/celeba_64/best.pt
  python lpips_oracle.py odp --root D:/Download/img_align_celeba/img_align_celeba --odp_repo One-D-Piece
      -> results/lpips_vae_celeba.npz, results/lpips_odp_celeba.npz  (per-image LPIPS and MSE at every size)
  Each prints a check: its MSE must match the saved MSE file (max difference printed). If it does not, stop.

Step 2 (any PC, CPU):
  python lpips_oracle.py analyse --boot 1000
      -> paper1_out/table_lpips.csv and a printed summary
"""
import argparse, csv, os, sys, time
import numpy as np

B = 64


# ------------------------------------------------------------------ step 1: per-image LPIPS curves (GPU)
def lpips_net(dev):
    import lpips
    return lpips.LPIPS(net="alex", verbose=False).to(dev).eval()


def run_vae(a):
    import torch
    from torch.utils.data import DataLoader
    from nested_vae_spectral import NestedVAE, get_datasets, make_recon_fn, D_GRID
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev)
    model = NestedVAE(d_max=ck["args"]["d_max"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    recon = make_recon_fn(model)
    _, ev = get_datasets("celeba", a.root, 64, n_eval=a.n_eval)
    el = DataLoader(ev, 256, shuffle=False, num_workers=a.workers)
    ref = os.path.join(a.results, "spectral_rd_celeba_64.npz")         # use exactly the grid of the saved MSE curves
    grid = [int(d) for d in np.load(ref)["d_grid"]] if os.path.exists(ref) else [d for d in D_GRID if d <= model.d_max]
    net = lpips_net(dev)
    L, M = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, (x, *_) in enumerate(el):
            x = x.to(dev)
            lr, mr = [], []
            for d in grid:
                y = recon(x, d).clamp(0, 1)
                lr.append(net(y * 2 - 1, x * 2 - 1).flatten().cpu().numpy())
                mr.append(((y - x) ** 2).flatten(1).mean(1).cpu().numpy())
            L.append(np.stack(lr, 1)); M.append(np.stack(mr, 1))
            if i % 10 == 0:
                print(f"  {sum(len(l) for l in L)} images, {time.time() - t0:.0f}s", flush=True)
    save(a, "lpips_vae_celeba", np.concatenate(L), np.concatenate(M), grid, "spectral_rd_celeba_64")


def run_odp(a):
    import torch
    from odp_oracle import build_model, load_images, GRID
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(a.odp_repo, dev)
    X = load_images("celeba", a.root, a.n_odp)
    net = lpips_net(dev)
    L, M = [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(X), a.bs):
            x = X[i:i + a.bs].to(dev)
            _, r = model.encode(x)
            tok = r["min_encoding_indices"]
            lr, mr = [], []
            for n_tok in GRID:
                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                    y = model.decode_tokens(tok[:, :, :n_tok])
                y = y.float().clamp(0, 1)
                lr.append(net(y * 2 - 1, x * 2 - 1).flatten().cpu().numpy())
                mr.append(((y - x) ** 2).flatten(1).mean(1).cpu().numpy())
            L.append(np.stack(lr, 1)); M.append(np.stack(mr, 1))
            if (i // a.bs) % 20 == 0:
                print(f"  {i + len(x)}/{len(X)} images, {time.time() - t0:.0f}s", flush=True)
    save(a, "lpips_odp_celeba", np.concatenate(L), np.concatenate(M), list(GRID), "odp_s256_celeba")


def save(a, name, lp, mse, grid, ref):
    os.makedirs(a.results, exist_ok=True)
    p = os.path.join(a.results, name + ".npz")
    np.savez(p, lpips=lp, mse=mse, d_grid=np.array(grid))
    print("saved", p, lp.shape)
    rp = os.path.join(a.results, ref + ".npz")
    if os.path.exists(rp):
        r = np.load(rp)["mse"]
        if r.shape == mse.shape:
            print(f"  CHECK against {ref}.npz: max |MSE difference| = {np.abs(r - mse).max():.2e} "
                  f"(should be ~1e-6 or less; if large, the images or their order differ -- stop)")
        else:
            print(f"  CHECK FAILED: shape {mse.shape} vs {r.shape} in {ref}.npz -- the image set differs")


# ------------------------------------------------------------------ step 2: analysis (CPU)
def analyse(a):
    from rule_test_v2 import equal_slope, equal_distortion
    from paper1_figures import SEED
    rng = np.random.default_rng(1)
    rows = []
    for name, codec in (("lpips_vae_celeba", "Ours"), ("lpips_odp_celeba", "One-D-Piece")):
        p = os.path.join(a.results, name + ".npz")
        if not os.path.exists(p):
            print("missing", p); continue
        z = np.load(p)
        te = np.random.default_rng(SEED).permutation(len(z["lpips"]))
        te = te[len(te) // 2:]
        LP, MS, dg = z["lpips"][te], z["mse"][te], z["d_grid"].astype(float)
        i64 = list(dg).index(B)

        def stats(lp, ms):
            R = np.broadcast_to(dg, lp.shape).copy()
            pick = lambda D, i: D[np.arange(len(D)), i]
            psnr = lambda m: 10 * np.log10(1 / m.mean())
            es_l, ed_l = equal_slope(lp, R, B), equal_distortion(lp, R, B)     # allocate on LPIPS
            es_m = equal_slope(ms, R, B)                                       # allocate on MSE
            f_l, f_m = lp[:, i64].mean(), psnr(ms[:, i64])
            return dict(
                fixed_lpips=f_l,
                es_lpips_gain=f_l - pick(lp, es_l).mean(),        # LPIPS oracle: reduction in mean LPIPS
                ed_lpips_gain=f_l - pick(lp, ed_l).mean(),        # LPIPS equal distortion
                esmse_lpips_gain=f_l - pick(lp, es_m).mean(),     # MSE oracle, scored in LPIPS
                eslpips_psnr_gain=psnr(pick(ms, es_l)) - f_m,     # LPIPS oracle, scored in PSNR
                es_vs_ed=pick(lp, ed_l).mean() - pick(lp, es_l).mean(),
                share=100 * (f_l - pick(lp, es_l).mean()) / f_l,
                agree=100 * np.mean(es_l == es_m))
        pt = stats(LP, MS)
        bs = [stats(LP[ix], MS[ix]) for ix in (rng.integers(0, len(LP), len(LP)) for _ in range(a.boot))]
        ci = {k: np.percentile([b[k] for b in bs], [2.5, 97.5]) for k in pt}
        print(f"\n{codec} / CelebA (n = {len(LP)}), B = {B}")
        print(f"  fixed mean LPIPS {pt['fixed_lpips']:.4f}")
        for k, lab in [("es_lpips_gain", "LPIPS oracle: LPIPS reduction"), ("share", "  as % of fixed LPIPS"),
                       ("ed_lpips_gain", "LPIPS equal distortion: LPIPS reduction"),
                       ("es_vs_ed", "LPIPS oracle minus LPIPS equal distortion"),
                       ("esmse_lpips_gain", "MSE oracle scored in LPIPS: reduction"),
                       ("eslpips_psnr_gain", "LPIPS oracle scored in PSNR: gain (dB)"),
                       ("agree", "images where LPIPS and MSE oracles pick the same size (%)")]:
            print(f"  {lab:58s} {pt[k]:+.4f}  [{ci[k][0]:+.4f}, {ci[k][1]:+.4f}]")
            rows.append([codec, k, f"{pt[k]:.5f}", f"{ci[k][0]:.5f}", f"{ci[k][1]:.5f}"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "table_lpips.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["codec", "quantity", "value", "ci_lo", "ci_hi"]); w.writerows(rows)
    print(f"\nsaved {a.out}/table_lpips.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["vae", "odp", "analyse"])
    ap.add_argument("--root"); ap.add_argument("--ckpt"); ap.add_argument("--odp_repo", default="One-D-Piece")
    ap.add_argument("--n_eval", type=int, default=10000); ap.add_argument("--n_odp", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    {"vae": run_vae, "odp": run_odp, "analyse": analyse}[a.cmd](a)
