"""
karl_oracle.py -- Paper 1's oracle analysis on KARL (Duggal et al., arXiv:2507.07995; code github.com/ShivamDuggal4/karl),
plus a direct test of KARL's OWN learned allocation against the oracle.

Fixed: every test image is encoded with a fixed token budget T in GRID (target error eps = 0, all tokens used),
  giving a per-image curve. This is non-adaptive KARL.
KARL: every image is encoded with T = 256 and one target L1 error eps for all images; KARL halts tokens itself,
  so each image gets its own token count. This is KARL's learned allocation.
IMPORTANT (smoke test, n=32): KARL's adaptive codec (T=256, then halt) beats encoding with T tokens directly, and
  the eps condition itself changes quality at the SAME token count (32 tokens under a strict eps is ~2 dB better
  than 32 tokens under a loose eps). So "KARL vs fixed-T truncation" mixes codec quality with allocation, and a
  fixed-rate baseline inside the halting codec is not well defined. What we report:
  headroom = oracle(eps pts) - KARL: how much an ideal per-image choice of eps would add on top of KARL's single
             eps at the same mean token count. This is the robust number.
  fixed(best eps)  = every image at exactly that token count with its best eps (OPTIMISTIC baseline, upper bound
             for any fixed-rate allocation in this codec; shown for reference only).
  fixed(trunc), oracle(all pts): truncation baseline and the oracle over every point, for completeness.

Checkpoint: karl_small, VQGAN base, quantized latents, ImageNet-1K (the only ImageNet-1K KARL release).

Setup (once, in D:\\new_vae_research, venv active):
  1. Download https://github.com/ShivamDuggal4/karl/archive/refs/heads/main.zip, extract, rename the folder to karl
  2. pip install gdown omegaconf einops
  3. cd karl  &&  python base_tokenizers/pretrained_models/download.py  &&  cd ..
     (downloads vqgan.ckpt from Google Drive and vae.ckpt from Dropbox into karl/base_tokenizers/pretrained_models)
  4. Download the ImageNet karl_small_vqgan_quantized_latents.pth (Dropbox link in the KARL README, change dl=0 to dl=1)
     and save it as karl/kolmogorov_tokenizers/pretrained_models/imagenet/karl_small_vqgan_quantized_latents.pth
Run (GPU, when no training is running):
  python karl_oracle.py --celeba_root D:\\Download\\img_align_celeba\\img_align_celeba --cifar_root D:\\new_vae_research\\data > karl_out.txt 2>&1
Smoke test first:  add  --n 32   (default --n 1000, fp16; about 2-3 h for two datasets on a Quadro RTX 4000)
Output: results/karl_<ds>.npz, paper1_out/table9_karl.csv
"""
import argparse, contextlib, csv, inspect, io, os, sys, textwrap, time, types
import numpy as np
import torch
import torch.nn as nn

import spectral_rd_vae_test as srd
from paper1_figures import analyse_quiet, agg_psnr, SEED
from odp_oracle import load_images, NAMES

# KARL works in blocks of 32 tokens: its halting keeps 32, 64, ... tokens, and a fixed budget of 48 decodes WORSE
# than 32 for ~80% of images (smoke test), so 16/48 are off its operating range. It never goes below 32 tokens.
GRID = [32, 64, 96, 128, 160, 192, 224, 256]
EPS = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]   # CelebA/CIFAR: above 0.10 (nearly) every image sits at 32 tokens;
#   ImageNet needs larger eps to reach a mean of 64 tokens: use --eps
D_AVG = 64


def build_model(repo, ckpt, dev):
    repo = os.path.abspath(repo)
    ckpt = os.path.abspath(ckpt) if ckpt else os.path.join(
        repo, "kolmogorov_tokenizers", "pretrained_models", "imagenet", "karl_small_vqgan_quantized_latents.pth")
    try:
        import pytorch_lightning  # noqa: F401
    except ImportError:          # only VQModel's base class is used; a plain nn.Module is enough for inference
        pl = types.ModuleType("pytorch_lightning")
        pl.LightningModule = nn.Module
        sys.modules["pytorch_lightning"] = pl
    for m in ("utils", "modules"):   # make sure KARL's own packages are the ones imported
        if m in sys.modules and not os.path.abspath(getattr(sys.modules[m], "__file__", "") or "").startswith(repo):
            del sys.modules[m]
    sys.path[:0] = [repo, os.path.join(repo, "base_tokenizers")]
    cwd = os.getcwd()
    os.chdir(repo)                   # KARL loads its configs and the VQGAN checkpoint by relative path
    try:
        import kolmogorov_tokenizers
        from kolmogorov_tokenizers import karl_vqgan
        # KARL's eval path prints `loss.item()`, which only works for batch size 1, and uses tensor.get_device(),
        # which fails on CPU; patch both (no change to the computation).
        for fn in ("forward_executer", "prepare_decoder_latents"):
            src = textwrap.dedent(inspect.getsource(getattr(karl_vqgan.KARLTokenizer, fn)))
            src = (src.replace("iter_rec_loss.item()", "iter_rec_loss.mean().item()")
                      .replace("x.get_device()", "x.device").replace("latent_embeddings.get_device()", "latent_embeddings.device"))
            ns = {}
            exec(compile(src, karl_vqgan.__file__, "exec"), karl_vqgan.__dict__, ns)
            setattr(karl_vqgan.KARLTokenizer, fn, ns[fn])
        m = kolmogorov_tokenizers.karl_small(base_tokenizer_args={"id": "vqgan", "is_requires_grad": False},
                                             quantize_latent=True, train_stage="latent_distillation_pretrain")
        sd = torch.load(ckpt, map_location="cpu")
        sd = sd.get("ema", sd)
        missing, unexpected = m.load_state_dict(sd, strict=False)
    finally:
        os.chdir(cwd)
    missing = [k for k in missing if not k.startswith("base_tokenizer.")]
    unexpected = [k for k in unexpected if not k.startswith("gan_losses.")]
    if missing:
        raise SystemExit(f"checkpoint does not match karl_small/vqgan/quantized: {len(missing)} missing keys, e.g. {missing[:3]}")
    print(f"KARL loaded: {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M params; "
          f"{len(unexpected)} unexpected keys ignored")
    return m.eval().requires_grad_(False).to(dev)


FP16 = True


@torch.no_grad()
def run(model, x, budgets, eps):
    """Reconstruct x for each budget in `budgets` with target error eps -> (mse [B,len], active tokens [B,len])."""
    halts = []
    h = model.halting_mlp.register_forward_hook(lambda mod, inp, out: halts.append(out.detach()))
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                torch.autocast("cuda", dtype=torch.float16, enabled=FP16 and x.is_cuda):
            _, recs, _ = model.encode(x, input_token_budget=list(budgets), desired_reconstruction_quality=float(eps))
    finally:
        h.remove()
    mse = torch.stack([((r.float().clamp(0, 1) - x) ** 2).flatten(1).mean(1) for r in recs], 1)
    active = torch.stack([(torch.sigmoid(o.float()) <= 0.75).flatten(1).sum(1) for o in halts], 1)  # KARL masks p > 0.75
    return mse.cpu().numpy(), active.cpu().numpy()


def lagrange_points(D, R, target):
    """Per-image choice among arbitrary (rate, distortion) points: argmin D + lam R, mean rate <= target."""
    lo, hi = 1e-14, 1e2
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if R[np.arange(len(R)), np.argmin(D + mid * R, 1)].mean() > target:
            lo = mid
        else:
            hi = mid
    return np.argmin(D + hi * R, 1)


def fixed_in_halting_codec(karl_mse, karl_act, r):
    """MSE each image would get with exactly r tokens in KARL's adaptive (T=256 + halting) codec using its best eps at
    each token count (optimistic), interpolated in log-rate / log-MSE; images whose points do not reach r are clamped."""
    out, clamped = np.empty(len(karl_mse)), 0
    for i in range(len(karl_mse)):
        ra, d = karl_act[i].astype(float), karl_mse[i]
        u = np.unique(ra)
        dm = np.array([d[ra == v].min() for v in u])
        clamped += not (u[0] <= r <= u[-1])
        out[i] = np.exp(np.interp(np.log(r), np.log(u), np.log(dm)))
    return out, clamped / len(karl_mse)


def compare(cur, grid, karl_mse, karl_act):
    """Rows per eps, all at KARL's mean token count r:
       r, fixed-T truncation PSNR, fixed-r in KARL's halting codec, KARL (one eps for all), oracle over eps points,
       oracle over all points, fraction of images clamped."""
    dg = np.asarray(grid, float)
    fa = 10 * np.log10(1 / cur.mean(0))
    Rf = np.broadcast_to(dg, cur.shape)
    Ra = karl_act.astype(float)
    Du, Ru = np.concatenate([cur, karl_mse], 1), np.concatenate([Rf, Ra], 1)
    pick = lambda D, idx: D[np.arange(len(D)), idx].mean()
    rows = []
    for j in range(karl_mse.shape[1]):
        r = Ra[:, j].mean()
        p_t = np.interp(np.log(r), np.log(dg), fa) if dg[0] <= r <= dg[-1] else np.nan
        fh, cl = fixed_in_halting_codec(karl_mse, karl_act, r)
        p_h = 10 * np.log10(1 / fh.mean())
        p_k = 10 * np.log10(1 / karl_mse[:, j].mean())
        p_oh = 10 * np.log10(1 / pick(karl_mse, lagrange_points(karl_mse, Ra, r)))
        p_ou = 10 * np.log10(1 / pick(Du, lagrange_points(Du, Ru, r)))
        rows.append((r, p_t, p_h, p_k, p_oh, p_ou, cl))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar_root"); ap.add_argument("--celeba_root"); ap.add_argument("--chestx_root")
    ap.add_argument("--imagenet_root", help="folder made by imagenet_val_export.py")
    ap.add_argument("--karl_repo", default="karl"); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--fp32", action="store_true", help="disable fp16 autocast (slower)")
    ap.add_argument("--eps", default=None, help="comma-separated target L1 errors, e.g. 0.03,0.04,...,0.20 (default: EPS)")
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper1_out")
    a = ap.parse_args()
    global FP16, EPS
    FP16 = not a.fp32
    if a.eps:
        EPS = [float(e) for e in a.eps.split(",")]
    a.results, a.out = os.path.abspath(a.results), os.path.abspath(a.out)
    roots = {k: (os.path.abspath(v) if v else None) for k, v in
             (("cifar10", a.cifar_root), ("celeba", a.celeba_root), ("chestxray14", a.chestx_root),
              ("imagenet", a.imagenet_root))}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.results, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    model = build_model(a.karl_repo, a.ckpt, dev)
    rows = []
    for ds, root in roots.items():
        if not root:
            continue
        X = load_images(ds, root, a.n)
        print(f"[{NAMES[ds]}] {len(X)} test images at 256x256", flush=True)
        mse, act, kmse, kact, alpha, logvar, band = [], [], [], [], [], [], []
        t0 = time.time()
        for i in range(0, len(X), a.bs):
            x = X[i:i + a.bs].to(dev)
            m, ac = run(model, x, GRID, 0.0)
            mse.append(m); act.append(ac)
            km, ka = zip(*[run(model, x, [256], e) for e in EPS])
            kmse.append(np.concatenate(km, 1)); kact.append(np.concatenate(ka, 1))
            alpha.append(srd.spectral_slope_batch(x)); band.append(srd.band_energies(x))
            logvar.append(torch.log(x.flatten(1).var(1) + 1e-12).cpu().numpy())
            if i == 0 or (i // a.bs) % 10 == 0:
                el = time.time() - t0
                print(f"    {i + len(x)}/{len(X)} images, {el:.0f}s (about {el / (i + len(x)) * (len(X) - i - len(x)) / 60:.0f} min left)", flush=True)
        mse, act, kmse, kact = map(np.concatenate, (mse, act, kmse, kact))
        p = os.path.join(a.results, f"karl_{ds}.npz")
        np.savez(p, alpha=np.concatenate(alpha), logvar=np.concatenate(logvar), band=np.concatenate(band),
                 mse=mse, d_grid=np.array(GRID), active=act, eps=np.array(EPS), karl_mse=kmse, karl_active=kact)
        R = analyse_quiet(np.load(p))
        ps = 10 * np.log10(1 / mse.mean(0))
        print("  fixed-budget PSNR vs tokens: " + "  ".join(f"{L}:{v:.2f}" for L, v in zip(GRID, ps)))
        print("  mean ACTIVE tokens at eps=0: " + "  ".join(f"{L}:{v:.1f}" for L, v in zip(GRID, act.mean(0)))
              + "   (should equal the budget)")
        print(f"  fixed-budget curves monotone for {100 * np.mean(np.all(np.diff(mse, axis=1) <= 0, axis=1)):.0f}% of images")
        print(f"  truncation ORACLE at 64 (fixed-budget points only): fixed {R['fixed']:.2f} | oracle {R['oracle']:.2f} | "
              f"ceiling {R['ceiling']:+.3f} dB")
        te = np.random.default_rng(SEED).permutation(len(mse)); te = te[len(te) // 2:]
        C = compare(mse[te], GRID, kmse[te], kact[te])
        print("  test half, all PSNRs at KARL's mean token count (dB); see the note at the top of karl_oracle.py")
        print("     eps   tokens   fixed(trunc)  fixed(best eps)    KARL   oracle(eps pts)  oracle(all pts)   HEADROOM  clamped")
        for e, (r, pt, ph, pk, poh, pou, cl) in zip(EPS, C):
            print(f"    {e:4.2f}  {r:7.1f}  {pt:12.2f}  {ph:15.2f}  {pk:6.2f}  {poh:15.2f}  {pou:15.2f}   {poh - pk:+8.2f}  {100 * cl:5.0f}%")
            rows.append([NAMES[ds], len(te), e] + [f"{v:.3f}" for v in (r, pt, ph, pk, poh, pou, cl)])
    with open(os.path.join(a.out, "table9_karl.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "n_test", "eps", "karl_mean_tokens", "fixed_truncation_psnr", "fixed_best_eps_optimistic_psnr",
                    "karl_psnr", "oracle_eps_points_psnr", "oracle_all_points_psnr", "frac_clamped"])
        w.writerows(rows)
    print(f"\nsaved {a.out}/table9_karl.csv and {a.results}/karl_<ds>.npz")


if __name__ == "__main__":
    main()
