"""
flextok_oracle.py -- Paper 1's oracle-ceiling analysis on FlexTok (Bachmann et al., arXiv:2502.13967, ICML 2025;
code github.com/apple/ml-flextok; weights EPFL-VILAB/flextok_d12_d12_in1k, Apple research licence).

FlexTok resamples an image into 256 ordered 1-D tokens trained with nested dropout, so the first k tokens can be
decoded for any k. Its decoder is a rectified-flow model, i.e. the reconstruction depends on the noise seed. We use
the SAME seed for every k of an image, so the per-image curve compares token counts, not noise draws.

NEEDS LINUX + a CUDA GPU: FlexTok compiles flex_attention with torch.compile/Triton, which does not run on native
Windows. Use Google Colab / Kaggle (free T4) or WSL2.

On the lab PC first (CPU):  python export_eval256.py --celeba_root ... --cifar_root ... --n 500
Then on the Linux machine, with eval256_*.npz and this file in the working directory:
  git clone https://github.com/apple/ml-flextok && pip install -e ml-flextok
  python flextok_oracle.py --n 8          # smoke test: check the PSNR rises with tokens and note the time
  python flextok_oracle.py                # full run on every eval256_*.npz found
Output: flextok_<ds>.npz (mse, d_grid) -> copy into results\\ on the lab PC and run rate_savings.py there.
"""
import argparse, glob, os, re, time
import numpy as np
import torch

GRID = [8, 16, 32, 64, 128, 256]   # powers of two: token counts FlexTok's nested dropout certainly covers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EPFL-VILAB/flextok_d12_d12_in1k")
    ap.add_argument("--inputs", default="eval256_*.npz")
    ap.add_argument("--n", type=int, default=None, help="use only the first n images of each file")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20); ap.add_argument("--cfg", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from flextok.flextok_wrapper import FlexTokFromHub
    dev = "cuda"
    model = FlexTokFromHub.from_pretrained(a.model).eval().requires_grad_(False).to(dev)
    print(f"{a.model} loaded ({sum(p.numel() for p in model.parameters()) / 1e6:.0f} M params); "
          f"{a.steps} steps, guidance {a.cfg}, grid {GRID}", flush=True)
    files = sorted(glob.glob(a.inputs))
    if not files:
        raise SystemExit(f"no files match {a.inputs}; run export_eval256.py on the lab PC first")
    for f in files:
        ds = re.match(r"eval256_(.+)_\d+\.npz", os.path.basename(f)).group(1)
        X = torch.from_numpy(np.load(f)["images"][: a.n]).permute(0, 3, 1, 2).float() / 255
        print(f"[{ds}] {len(X)} images", flush=True)
        mse = np.zeros((len(X), len(GRID)))
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(X), a.bs):
                x = X[i:i + a.bs].to(dev)
                toks = model.tokenize(x * 2 - 1)                         # FlexTok works in [-1, 1]
                for j, k in enumerate(GRID):
                    g = torch.Generator(device=dev).manual_seed(a.seed * 100003 + i)   # same noise for every k
                    y = model.detokenize([t[:, :k] for t in toks], timesteps=a.steps, guidance_scale=a.cfg,
                                         perform_norm_guidance=True, generator=g, verbose=False)
                    y = ((y.float() + 1) / 2).clamp(0, 1)
                    mse[i:i + len(x), j] = ((y - x) ** 2).flatten(1).mean(1).cpu().numpy()
                done = i + len(x)
                el = time.time() - t0
                print(f"    {done}/{len(X)} images, {el:.0f}s (about {el / done * (len(X) - done) / 60:.0f} min left)", flush=True)
        ps = 10 * np.log10(1 / mse.mean(0))
        print("  aggregate PSNR vs tokens: " + "  ".join(f"{k}:{v:.2f}" for k, v in zip(GRID, ps)))
        print(f"  curves monotone for {100 * np.mean(np.all(np.diff(mse, axis=1) <= 0, axis=1)):.0f}% of images")
        out = f"flextok_{ds}.npz"
        np.savez(out, mse=mse, d_grid=np.array(GRID), steps=a.steps, cfg=a.cfg, seed=a.seed, model=a.model)
        print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
