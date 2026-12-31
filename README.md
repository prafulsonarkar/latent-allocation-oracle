# latent-allocation-oracle

Code and per-image results for the paper

**An Oracle Analysis of Per-Image Latent Allocation in Adaptive Image Tokenizers**
Praful Sonarkar, Pooja Jain, Richa Makhijani, Gaurav Sharma
(submitted to the Journal of Visual Communication and Image Representation)

The paper measures how much any per-image token allocator can gain over a fixed token count. For each image it
computes a Lagrangian (equal-slope) oracle on that image's rate–distortion curve at a mean budget of 64 tokens. It then
compares the oracle with fixed allocation, equal-distortion allocation, KARL's learned allocator and two training-free
complexity scores (c_norm and JPEG file size).

Every number in the paper can be regenerated from the files in `results/` without a GPU. Only the reconstruction
figure (Fig. 4) needs the trained VAE checkpoint and a GPU (`recon_figure.py`).

## Repository layout

| File | What it does |
|---|---|
| `nested_vae_spectral.py` | Trains the nested-dropout VAE (64x64) and writes its per-image R–D curves (`train`, `eval` commands) |
| `spectral_rd_vae_test.py` | Helper module imported by `nested_vae_spectral.py` |
| `export_eval256.py` | Exports the evaluation images at 256x256 for the pretrained tokenizers |
| `odp_oracle.py` | Per-image R–D curves for One-D-Piece-S-256 |
| `karl_oracle.py` | Per-image R–D curves for KARL (small) |
| `flextok_oracle.py` | Per-image R–D curves for FlexTok (CelebA) |
| `paper1_figures.py` | Shared settings and helper functions (seed, budget, PSNR aggregation, plotting), imported by the other scripts |
| `rule_test.py` | Equal-slope and equal-distortion allocation functions, imported by `ceiling_by_budget.py` and `paper1_extras.py` |
| `rate_savings.py` | Oracle ceilings, rate savings, common-grid results, c_norm gain |
| `rule_test_v2.py` | Equal-slope vs equal-distortion vs fixed allocation; KARL headroom |
| `paper1_extras.py` | Hardest-20% (worst-case) analysis |
| `ceiling_by_budget.py` | Oracle ceiling as a function of the mean budget (earlier version, three datasets) |
| `fig_budget.py` | Fig. 2: oracle ceiling against mean budget for all 12 pairs, with the same oracle as `make_tables.py` |
| `cnorm_analysis.py` | c_norm calibration (Spearman correlations) and complexity-quintile gaps |
| `p1_revision.py` | Revision analyses: KARL headroom split into eps choice and allocation, all eps settings, equal-distortion vs fixed with CIs, 5th-percentile and quintile tables, KARL envelope, best mapping of c_norm, rate in nats |
| `p1_revision2.py` | Remaining revision numbers: KARL split with "no more tokens", LPIPS rate savings and agreement, running-minimum check, best-mapping intervals, saturation |
| `jpeg_allocator.py` | JPEG file size as a second training-free complexity score (`sizes` needs the image folders, `analyse` runs on CPU) |
| `make_tables.py` | Writes the LaTeX bodies of Tables 2–5 and the appendix tables directly from `results/*.npz` (1000 draws, CPU) |
| `p1_audit.py` | Reanalyses after the pre-submission audit: KARL native vs fixed-budget mode, equal distortion across budgets/grids/metrics, mean per-image PSNR, spectral predictor, matched-image codec ratios, easiest 80%, KARL splits, hardest-set selection (CPU) |
| `imagenet_val_export.py` | Saves the first 2,000 ImageNet-1k validation images (Hugging Face `ILSVRC/imagenet-1k`, gated) for the in-distribution runs of One-D-Piece and KARL (`--imagenet_root`; KARL also `--eps`) |
| `kl_oracle.py` | Oracle and equal distortion for our VAE with rate measured as KL divergence (nats) instead of dimensions (CPU) |
| `jpeg_ci.py` | JPEG-size and percentile-scaling rows of the c_norm table, with the paper's confidence intervals (CPU) |
| `recon_figure.py` | Reconstruction figure: fixed, equal-distortion and oracle sizes for CelebA images (needs the VAE checkpoint) |
| `app/app.py` | Interactive Gradio app over the per-image results (CPU only); see `app/README.md` |
| `p1_fig_rd.py` | Figure of the rate–distortion curves (aggregate, and per-image by quintile) |
| `lpips_oracle.py` | LPIPS version of the oracle on CelebA (our VAE and One-D-Piece); `vae`/`odp` need a GPU, `analyse` runs on CPU |

## results/

| File | Contents |
|---|---|
| `spectral_rd_{cifar10,celeba,chestxray14}_64.npz` | Per-image MSE on the token grid, our VAE |
| `rate_{cifar10,celeba,chestxray14}_64.npz` | Per-image KL rate of our VAE (`kl_grid`: KL of the first d dimensions for every d on the grid) |
| `odp_s256_{cifar10,celeba}.npz` | Per-image MSE, One-D-Piece-S-256 |
| `karl_{cifar10,celeba}.npz` | Per-image MSE, KARL |
| `flextok_celeba.npz` | Per-image MSE, FlexTok |
| `cnorm_{cifar10,celeba,chestxray14}_64.npz` | Per-image c_norm features and scores |
| `odp_s256_imagenet.npz`, `karl_imagenet.npz` | One-D-Piece (2,000 images) and KARL (1,000 images, eps 0.03–0.25) on ImageNet-1k validation images |
| `odp_s256_chestxray14.npz`, `karl_chestxray14.npz` | One-D-Piece (2,000) and KARL (1,000, eps 0.03–0.25) on the original-resolution ChestX-ray14 evaluation images, the same images as our VAE's |
| `jpeg_{cifar10,celeba,chestxray14}_64.npz` | JPEG file size (bytes, quality 75) of each 64x64 image, same order as `spectral_rd_*` |
| `lpips_vae_celeba.npz`, `lpips_odp_celeba.npz` | Per-image LPIPS and MSE on the size grid, CelebA |
| `cnorm_out2.txt` | Output log of `cnorm_analysis.py` |
| `table*.csv` | Tables written by the analysis scripts |

## Reproducing the paper's numbers (CPU only)

Run from the repository root:

```
python ceiling_by_budget.py
python rule_test_v2.py --boot 1000
python rate_savings.py --boot 1000
python rate_savings.py --boot 1000 --grid 32,64,128,256
python paper1_extras.py --boot 300
python p1_revision.py --boot 1000
python p1_revision2.py
python p1_fig_rd.py
python lpips_oracle.py analyse --boot 1000
python jpeg_allocator.py analyse --boot 1000
python jpeg_ci.py
python kl_oracle.py
python p1_audit.py
python make_tables.py
python fig_budget.py
```

`cnorm_analysis.py` needs the image folders of the three datasets. Its output is already saved as
`results/cnorm_out2.txt`.

All analyses use the second half of `np.random.default_rng(0).permutation(N)` as the test half, a mean budget of
B = 64 and percentile bootstrap confidence intervals.

## Regenerating the R–D curves (GPU)

```
python nested_vae_spectral.py train --dataset cifar10 --root <path to CIFAR-10>
python nested_vae_spectral.py eval  --dataset cifar10 --root <path to CIFAR-10> --ckpt runs/cifar10_64/best.pt
```

Repeat with `--dataset celeba` and `--dataset chestxray14`. The reconstruction figure is then
`python recon_figure.py --root <CelebA 64x64 folder> --ckpt runs/celeba_64/best.pt --n_per_group 1`. Usage for the folder datasets, including the one-time
resize step, is given at the top of `nested_vae_spectral.py`. The scripts for One-D-Piece, KARL and FlexTok need the
official code and pretrained weights of those tokenizers; usage is given at the top of each script.

## Datasets

CIFAR-10, CelebA and NIH ChestX-ray14 are publicly available and are not included here.

## Requirements

Python 3, PyTorch, NumPy, SciPy, Matplotlib, Pillow and OpenCV (`cv2`, used by `cnorm_analysis.py`). The tokenizer scripts additionally need the dependencies of the
corresponding official repositories.

## Funding

This work was supported by the Visvesvaraya PhD Scheme Phase 2, Ministry of Electronics and Information Technology
(MeitY), Government of India.
