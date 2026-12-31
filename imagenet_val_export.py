"""
imagenet_val_export.py -- save the first N images of the ImageNet-1k validation split as PNG files, so that
odp_oracle.py and karl_oracle.py can be run on images from the distribution the pretrained codecs were trained on.

Source: the Hugging Face copy of ILSVRC 2012 (https://huggingface.co/datasets/ILSVRC/imagenet-1k). It is gated:
  1. Log in at huggingface.co, open the page above and accept the ImageNet terms of access.
  2. On the lab PC:   pip install datasets   then   huggingface-cli login   (paste a read token).
Run:
  python imagenet_val_export.py --out D:\\new_vae_research\\imagenet_val --n 2000
Only the first N images are downloaded (streaming), not the whole 6.4 GB split. Images are written losslessly as
val_00000.png ... in stream order, with their class labels in labels.csv. The codec scripts take the first n files in
sorted order, so the same images are used by One-D-Piece (n = 2000) and KARL (n = 1000).
"""
import argparse, csv, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    from datasets import load_dataset
    os.makedirs(a.out, exist_ok=True)
    ds = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)
    rows = []
    for i, ex in enumerate(ds):
        if i >= a.n:
            break
        ex["image"].convert("RGB").save(os.path.join(a.out, f"val_{i:05d}.png"))
        rows.append([f"val_{i:05d}.png", ex["label"], *ex["image"].size])
        if i % 250 == 0:
            print(f"  {i}/{a.n}", flush=True)
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "label", "width", "height"]); w.writerows(rows)
    print(f"saved {len(rows)} images and labels.csv to {a.out}; {len(set(r[1] for r in rows))} different classes")


if __name__ == "__main__":
    main()
