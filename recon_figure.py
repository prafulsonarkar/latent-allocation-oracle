"""
recon_figure.py -- reconstruction figure for Paper 1 (our VAE, CelebA, B = 64).
Rows: test images from the easiest and hardest MSE quintile at 64 dimensions.
Columns: original | fixed (64) | equal distortion | equal-slope oracle, each labelled with its size and PSNR.
The allocations are those of the paper (same test half, same rules, mean size 64).

Lab PC (GPU or CPU; only 6 images are decoded):
  python recon_figure.py --root D:/new_vae_research/celeba64 --ckpt runs/celeba_64/best.pt
      -> paper1_out/fig_recon.pdf and .png
"""
import argparse, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nested_vae_spectral import NestedVAE, get_datasets, make_recon_fn
from rule_test_v2 import equal_slope, equal_distortion
from paper1_figures import SEED, DPI

B = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    ap.add_argument("--n_per_group", type=int, default=2)
    ap.add_argument("--pick", choices=["mixed", "differ", "extreme"], default="mixed")
    a = ap.parse_args()

    z = np.load(os.path.join(a.results, "spectral_rd_celeba_64.npz"))
    mse, dg = z["mse"], z["d_grid"].astype(int)
    te = np.random.default_rng(SEED).permutation(len(mse))[len(mse) // 2:]
    cur = mse[te]; R = np.broadcast_to(dg.astype(float), cur.shape).copy()
    i64 = list(dg).index(B)
    es, ed = equal_slope(cur, R, B), equal_distortion(cur, R, B)
    q = np.quantile(cur[:, i64], [0.2, 0.8])
    rows = []
    for mask, name in ((cur[:, i64] <= q[0], "easy"), (cur[:, i64] >= q[1], "hard")):
        cand = np.where(mask)[0]
        far = np.abs(np.log(dg[es[cand]] / B))                 # oracle moves furthest from 64
        gap = np.abs(np.log(dg[ed[cand]] / dg[es[cand]]))      # equal distortion and oracle disagree
        if a.pick in ("extreme", "mixed"):
            n = a.n_per_group
            rows += [(int(k), name) for k in cand[np.argsort(-far)][:n]]
        if a.pick in ("differ", "mixed"):
            n = a.n_per_group
            rows += [(int(k), name + ", rules differ" if a.pick == "mixed" else name)
                     for k in cand[np.lexsort((-far, -gap))][:n]]
    for k, name in rows:
        print(f"test image {k} ({name}): ED size {dg[ed[k]]}, oracle size {dg[es[k]]}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev)
    model = NestedVAE(d_max=ck["args"]["d_max"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    recon = make_recon_fn(model)
    _, ev = get_datasets("celeba", a.root, 64, n_eval=len(mse))

    cols = ["Original", f"Fixed ({B})", "Equal distortion", "Oracle (equal slope)"]
    fig, ax = plt.subplots(len(rows), 4, figsize=(8, 2.1 * len(rows)))
    with torch.no_grad():
        for r, (k, name) in enumerate(rows):
            x = ev[int(te[k])][0].unsqueeze(0).to(dev)
            sizes = [None, B, int(dg[ed[k]]), int(dg[es[k]])]
            imgs = [x] + [recon(x, d).clamp(0, 1) for d in sizes[1:]]
            for c, (im, d) in enumerate(zip(imgs, sizes)):
                a_ = ax[r, c]
                a_.imshow(im[0].permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
                a_.set_xticks([]); a_.set_yticks([])
                if d is not None:
                    m = ((im - x) ** 2).mean().item()
                    check = mse[te[k], list(dg).index(d)]
                    if abs(m - check) > 1e-6 + 1e-3 * check:
                        print(f"WARNING image {te[k]} d={d}: MSE {m:.6f} differs from saved {check:.6f} -- check images/order")
                    a_.set_xlabel(f"d = {d}, {10 * np.log10(1 / m):.1f} dB", fontsize=12)
                if r == 0:
                    a_.set_title(cols[c], fontsize=13)
            ax[r, 0].set_ylabel(name, fontsize=13)
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_recon.{ext}"), dpi=DPI, bbox_inches="tight")
    print("saved", os.path.join(a.out, "fig_recon.(pdf|png)"))


if __name__ == "__main__":
    main()
