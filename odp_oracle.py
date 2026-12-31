"""
odp_oracle.py -- Paper 1's oracle-ceiling analysis applied to a published adaptive tokenizer,
One-D-Piece (Miwa et al., arXiv:2501.10064; weights turing-motors/One-D-Piece-S-256, Apache-2.0).

One-D-Piece encodes a 256x256 image into 256 ordered 1-D tokens (trained with Tail Token Drop), so,
exactly like our nested-dropout VAE, the first L tokens can be decoded for any L. For every test image we
decode L in {8,16,32,48,64,96,128,192,256} tokens, record the per-image MSE curve, and run the SAME
analysis as Table I (paper1_figures.analyse_quiet): fixed L=64 vs the Lagrangian oracle at a mean of
64 tokens, ceilings at other budgets, and the level/slope decomposition.

Output: results/odp_s256_<ds>.npz (same keys as spectral_rd_*), paper1_out/table7_odp_ceiling.csv

Setup on the lab PC (once), from D:\\new_vae_research, venv active:
  git clone https://github.com/turingmotors/One-D-Piece
  pip install omegaconf einops huggingface_hub
Run (GPU; do it when no training job is running -- 8 GB is enough for the S model):
  python odp_oracle.py --celeba_root D:\\Download\\img_align_celeba\\img_align_celeba --chestx_root <ChestX original folder> --cifar_root D:\\new_vae_research\\data
Images are taken from the same hash-based test split as Paper 1 (first --n images), resized to 256x256.
"""
import argparse, csv, glob, hashlib, os, sys, time
import numpy as np
import torch
from PIL import Image

import spectral_rd_vae_test as srd
from paper1_figures import analyse_quiet, BUDGETS

GRID = [8, 16, 32, 48, 64, 96, 128, 192, 256]
NAMES = {"cifar10": "CIFAR-10", "celeba": "CelebA", "chestxray14": "ChestX-ray14", "imagenet": "ImageNet (val)"}


def is_eval(path):   # identical to nested_vae_spectral._is_eval
    return int(hashlib.md5(os.path.splitext(os.path.basename(path))[0].encode()).hexdigest(), 16) % 10 == 0


def load_images(ds, root, n):
    import torchvision.transforms as T
    if ds == "cifar10":
        import torchvision
        ev = torchvision.datasets.CIFAR10(root, train=False, download=False)
        pil = [ev[i][0] for i in range(min(n, len(ev)))]
    else:
        files = sorted(f for ext in ("jpg", "jpeg", "png")
                       for f in glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True))
        files = files[:n] if ds == "imagenet" else [f for f in files if is_eval(f)][:n]   # ImageNet val: no training split
        if not files:
            raise SystemExit(f"no images under {root}")
        pil = [Image.open(f).convert("RGB") for f in files]
    out = []
    for im in pil:
        if ds == "celeba" and min(im.size) >= 178:
            im = T.CenterCrop(178)(im)                 # same face crop as Paper 1
        if ds == "chestxray14":
            im = im.convert("L").convert("RGB")
        im = T.CenterCrop(256)(T.Resize(256, interpolation=T.InterpolationMode.BICUBIC, antialias=True)(im))
        out.append(T.ToTensor()(im))
    return torch.stack(out)


def build_model(repo, dev):
    sys.path.insert(0, os.path.abspath(repo))
    from omegaconf import OmegaConf
    from modeling.one_d_piece import OneDPiece
    from huggingface_hub import hf_hub_download
    cfg = OmegaConf.load(os.path.join(repo, "configs", "one-d-piece_s256.yaml"))
    cfg.model.vq_model.finetune_decoder = True
    cfg.model.vq_model.strict_length_assertion = False
    m = OneDPiece(cfg)
    w = torch.load(hf_hub_download("turing-motors/One-D-Piece-S-256", "pytorch_model.bin"), map_location="cpu")
    m.load_state_dict(w)
    return m.eval().requires_grad_(False).to(dev)


@torch.no_grad()
def curves(model, X, dev, bs):
    mse, alpha, logvar, band = [], [], [], []
    t0 = time.time()
    for i in range(0, len(X), bs):
        x = X[i:i + bs].to(dev)
        _, r = model.encode(x)
        tok = r["min_encoding_indices"]
        row = []
        for L in GRID:
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                y = model.decode_tokens(tok[:, :, :L])
            row.append(((y.float().clamp(0, 1) - x) ** 2).flatten(1).mean(1).cpu().numpy())
        mse.append(np.stack(row, 1))
        alpha.append(srd.spectral_slope_batch(x))
        band.append(srd.band_energies(x))
        logvar.append(torch.log(x.flatten(1).var(1) + 1e-12).cpu().numpy())
        if i == 0 or (i // bs) % 20 == 0:
            print(f"    {i + len(x)}/{len(X)} images, {time.time() - t0:.0f}s", flush=True)
    return (np.concatenate(alpha), np.concatenate(logvar), np.concatenate(band), np.concatenate(mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar_root"); ap.add_argument("--celeba_root"); ap.add_argument("--chestx_root")
    ap.add_argument("--imagenet_root", help="folder made by imagenet_val_export.py")
    ap.add_argument("--odp_repo", default="One-D-Piece")
    ap.add_argument("--n", type=int, default=2000, help="test images per dataset")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.results, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    model = build_model(a.odp_repo, dev)
    print(f"One-D-Piece-S-256 loaded on {dev} ({sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params)")
    rows = []
    for ds, root in (("cifar10", a.cifar_root), ("celeba", a.celeba_root), ("chestxray14", a.chestx_root),
                     ("imagenet", a.imagenet_root)):
        if not root:
            continue
        X = load_images(ds, root, a.n)
        print(f"[{NAMES[ds]}] {len(X)} test images at 256x256", flush=True)
        alpha, logvar, band, mse = curves(model, X, dev, a.bs)
        p = os.path.join(a.results, f"odp_s256_{ds}.npz")
        np.savez(p, alpha=alpha, logvar=logvar, band=band, mse=mse, d_grid=np.array(GRID))
        Z = np.load(p)
        R = analyse_quiet(Z)
        dc = R["decomp"]
        ps = 10 * np.log10(1 / mse.mean(0))
        print("  aggregate PSNR vs tokens: " + "  ".join(f"{L}:{v:.2f}" for L, v in zip(GRID, ps)))
        print(f"  fixed 64 tokens {R['fixed']:.2f} dB | oracle {R['oracle']:.2f} dB | CEILING {R['ceiling']:+.3f} dB")
        print("  ceiling by mean budget: " + "  ".join(f"{b}:{R['budgets'][b]:+.2f}" for b in BUDGETS))
        print(f"  rho(log a, k) {dc['rho_ak']:.2f} | level-only {dc['a_only']:+.3f} | slope-only {dc['k_only']:+.3f} | "
              f"curve shape {100 * (1 - dc['both'] / max(dc['oracle'], 1e-9)):.0f}% of ceiling")
        ours = os.path.join(a.results, f"spectral_rd_{ds}_64.npz")
        ours_c = analyse_quiet(np.load(ours))["ceiling"] if os.path.exists(ours) else float("nan")
        print(f"  our nested VAE (64x64) ceiling for comparison: {ours_c:+.3f} dB")
        rows.append([NAMES[ds], len(X), f"{R['fixed']:.2f}", f"{R['oracle']:.2f}", f"{R['ceiling']:.3f}",
                     f"{ours_c:.3f}", f"{dc['rho_ak']:.2f}"] + [f"{R['budgets'][b]:.3f}" for b in BUDGETS])
    with open(os.path.join(a.out, "table7_odp_ceiling.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "n", "fixed64_psnr", "oracle_psnr", "ceiling_db", "ours_vae_ceiling_db", "rho_loga_k"]
                   + [f"ceiling_budget{b}" for b in BUDGETS])
        w.writerows(rows)
    print(f"\nsaved {a.out}/table7_odp_ceiling.csv and {a.results}/odp_s256_<ds>.npz")


if __name__ == "__main__":
    main()
