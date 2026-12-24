"""
export_eval256.py -- save the exact test images used by odp_oracle.py / karl_oracle.py (same hash split, same crop,
256x256) into one uint8 file, so the FlexTok run can happen on another machine (Colab / Kaggle / WSL).

Run on the lab PC (CPU only):
  python export_eval256.py --celeba_root D:\\Download\\img_align_celeba\\img_align_celeba --cifar_root D:\\new_vae_research\\data --n 500
Output: eval256_<ds>_<n>.npz  (images uint8 [n,256,256,3]); about 100 MB per 500 images.
"""
import argparse
import numpy as np
from odp_oracle import load_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar_root"); ap.add_argument("--celeba_root"); ap.add_argument("--chestx_root")
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    for ds, root in (("cifar10", a.cifar_root), ("celeba", a.celeba_root), ("chestxray14", a.chestx_root)):
        if not root:
            continue
        X = load_images(ds, root, a.n)
        u8 = (X.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
        p = f"eval256_{ds}_{len(u8)}.npz"
        np.savez_compressed(p, images=u8)
        print(f"saved {p}  {u8.shape}")


if __name__ == "__main__":
    main()
