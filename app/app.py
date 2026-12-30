"""
Interactive companion to the paper
"An Oracle Analysis of Per-Image Latent Allocation in Adaptive Image Tokenizers".

Runs on CPU from the per-image results in results/ (no models, no images needed):
    pip install gradio numpy matplotlib
    python app.py            (from the repository root, or with RESULTS=<path to results>)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

RES = os.environ.get("RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
if not os.path.isdir(RES):
    RES = "results"
SEED = 0
COLOR = {"Fixed": "#6b6a64", "Equal distortion": "#eb6834", "Oracle (equal slope)": "#2a78d6"}
PAIRS = {
    "Ours (nested-dropout VAE) / CIFAR-10": ("spectral_rd_cifar10_64", "cnorm_cifar10_64"),
    "Ours (nested-dropout VAE) / CelebA": ("spectral_rd_celeba_64", "cnorm_celeba_64"),
    "Ours (nested-dropout VAE) / ChestX-ray14": ("spectral_rd_chestxray14_64", "cnorm_chestxray14_64"),
    "One-D-Piece / CelebA": ("odp_s256_celeba", None),
    "One-D-Piece / CIFAR-10 (upscaled)": ("odp_s256_cifar10", None),
    "KARL, fixed T / CelebA": ("karl_celeba", None),
    "KARL, fixed T / CIFAR-10 (upscaled)": ("karl_cifar10", None),
    "FlexTok / CelebA": ("flextok_celeba", None),
}


# ------------------------------------------------------------------ allocation rules (as in the paper)
def pick(D, i):
    return D[np.arange(len(D)), i]


def agg_psnr(m):
    return 10 * np.log10(1 / np.mean(m))


def equal_slope(D, R, target):
    lo, hi = 1e-14, 1e2
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if pick(R, np.argmin(D + mid * R, 1)).mean() > target:
            lo = mid
        else:
            hi = mid
    return np.argmin(D + hi * R, 1), hi


def equal_distortion(D, R, target):
    big = R.max() + 1
    def idx(t):
        ok = D <= t
        i = np.argmin(np.where(ok, R, big) + 1e-9 * D, 1)
        none = ~ok.any(1)
        i[none] = np.argmin(D[none], 1)
        return i
    lo, hi = D.min() * 0.5, D.max() * 2
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if pick(R, idx(mid)).mean() > target:
            lo = mid
        else:
            hi = mid
    return idx(hi), hi


def cnorm_alloc(c, dg, target):
    g = np.log(dg)
    idx = lambda s: np.abs(np.log(np.clip(s * (0.5 + c), dg[0], dg[-1]))[:, None] - g[None, :]).argmin(1)
    lo, hi = 1e-3, 1e4
    for _ in range(100):
        s = np.sqrt(lo * hi)
        if dg[idx(s)].mean() > target:
            hi = s
        else:
            lo = s
    return idx(lo)


_cache = {}


def load(pair):
    if pair not in _cache:
        f, c = PAIRS[pair]
        z = np.load(os.path.join(RES, f + ".npz"))
        n = len(z["mse"])
        te = np.random.default_rng(SEED).permutation(n)[n // 2:]
        C = np.load(os.path.join(RES, c + ".npz"))["c_three"][te] if c else None
        _cache[pair] = (z["mse"][te], z["d_grid"].astype(float), C)
    return _cache[pair]


def allocate(pair, B):
    cur, dg, C = load(pair)
    R = np.broadcast_to(dg, cur.shape).copy()
    fixed = np.full(len(cur), int(np.argmin(np.abs(dg - B))))
    ed, t = equal_distortion(cur, R, B)
    es, lam = equal_slope(cur, R, B)
    out = {"Fixed": fixed, "Equal distortion": ed, "Oracle (equal slope)": es}
    if C is not None:
        out["c_norm rule"] = cnorm_alloc(C, dg, B)
    return cur, dg, out, lam, t


# ------------------------------------------------------------------ tab 1: overview
def overview(pair, B):
    B = int(B)
    cur, dg, al, lam, _ = allocate(pair, B)
    if B not in dg or B <= dg[0]:
        return None, f"Choose a budget on this codec's grid above its smallest size: {[int(d) for d in dg[1:]]}"
    hard = cur[:, list(dg).index(B)] >= np.quantile(cur[:, list(dg).index(B)], 0.8)
    rows = ["| Rule | Mean size | Aggregate PSNR (dB) | vs fixed (dB) | Hardest 20% PSNR (dB) | Easiest 80% PSNR (dB) |",
            "|---|---|---|---|---|---|"]
    f = agg_psnr(pick(cur, al["Fixed"]))
    for k, i in al.items():
        m = pick(cur, i)
        rows.append(f"| {k} | {dg[i].mean():.1f} | {agg_psnr(m):.2f} | {agg_psnr(m) - f:+.3f} | {agg_psnr(m[hard]):.2f} | {agg_psnr(m[~hard]):.2f} |")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(dg, [agg_psnr(cur[:, j]) for j in range(len(dg))], "-o", color="#1f1f1e", label="Fixed size for every image")
    for k in ["Equal distortion", "Oracle (equal slope)"]:
        ax.plot(dg[al[k]].mean(), agg_psnr(pick(cur, al[k])), "*", ms=14, color=COLOR[k], label=k)
    ax.axvline(B, color="#b5b4ad", lw=1)
    ax.set_xscale("log", base=2); ax.set_xticks(dg); ax.set_xticklabels([int(d) for d in dg])
    ax.set_xlabel("Mean number of tokens / dimensions"); ax.set_ylabel("Aggregate PSNR (dB)")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3); fig.tight_layout()
    txt = (f"**{pair}**, {len(cur)} test images, mean budget B = {B}.\n\n" + "\n".join(rows) +
           "\n\nThe oracle gives each image the size that minimizes MSE + λ·size, with one λ for all images. "
           "Equal distortion gives every image the fewest tokens that reach one common error. "
           "By construction the oracle cannot do worse than either rule on these curves; only the size of the gap is a result."
           + ("\n\n*CIFAR-10 here is upscaled 8x to 256x256: treat with reserve.*" if "upscaled" in pair else "")
           + ("\n\n*FlexTok: one noise seed, 250 images; sizes are selected and scored with the same noise, so the ceiling may be too high.*" if "FlexTok" in pair else ""))
    return fig, txt


# ------------------------------------------------------------------ tab 2: where the tokens go
def sizes_tab(pair, B):
    B = int(B)
    cur, dg, al, _, _ = allocate(pair, B)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    w = 0.38; x = np.arange(len(dg))
    for o, k in ((-w / 2, "Equal distortion"), (w / 2, "Oracle (equal slope)")):
        axs[0].bar(x + o, np.bincount(al[k], minlength=len(dg)) / len(cur) * 100, w, color=COLOR[k], label=k)
    axs[0].set_xticks(x); axs[0].set_xticklabels([int(d) for d in dg])
    axs[0].set_xlabel("Size given to an image"); axs[0].set_ylabel("% of test images"); axs[0].legend(frameon=False, fontsize=9)
    j = int(np.argmin(np.abs(dg - B)))
    psnr_fixed = 10 * np.log10(1 / cur[:, j])
    rng = np.random.default_rng(0); jit = rng.uniform(-0.15, 0.15, len(cur))
    axs[1].scatter(psnr_fixed, al["Oracle (equal slope)"] + jit, s=3, alpha=0.3, color=COLOR["Oracle (equal slope)"])
    axs[1].set_yticks(x); axs[1].set_yticklabels([int(d) for d in dg])
    axs[1].set_xlabel(f"Per-image PSNR at fixed size {int(dg[j])} (dB)"); axs[1].set_ylabel("Oracle size")
    for a in axs: a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ tab 3: one image
def one_image(pair, B, k):
    B = int(B); k = int(k)
    cur, dg, al, lam, t = allocate(pair, B)
    k = min(k, len(cur) - 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(dg, cur[k], "-o", color="#1f1f1e", label=f"R–D curve of test image {k}")
    for name in ["Fixed", "Equal distortion", "Oracle (equal slope)"]:
        i = al[name][k]
        ax.plot(dg[i], cur[k, i], "*", ms=15, color=COLOR[name], label=f"{name}: size {int(dg[i])}")
    ax.axhline(t, color=COLOR["Equal distortion"], ls=":", lw=1, label="Common error target (equal distortion)")
    i = al["Oracle (equal slope)"][k]
    xs = np.linspace(dg[max(i - 2, 0)], dg[min(i + 2, len(dg) - 1)], 60)
    ys = cur[k, i] - lam * (xs - dg[i])
    keep = ys > cur[k].min() * 0.8
    ax.plot(xs[keep], ys[keep], "--", color=COLOR["Oracle (equal slope)"], lw=1.2, label="Line of slope −λ (same λ for all images)")
    ax.set_xscale("log", base=2); ax.set_xticks(dg); ax.set_xticklabels([int(d) for d in dg])
    ax.set_yscale("log"); ax.set_ylim(cur[k].min() * 0.8, cur[k].max() * 1.25)
    ax.set_xlabel("Number of tokens / dimensions"); ax.set_ylabel("MSE")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
    q = np.mean(cur[:, int(np.argmin(np.abs(dg - B)))] <= cur[k, int(np.argmin(np.abs(dg - B)))]) * 100
    return fig, f"Image {k} is harder than {q:.0f}% of the test images (by MSE at size {int(dg[np.argmin(np.abs(dg - B))])})."


# ------------------------------------------------------------------ tab 4: c_norm
SCORES = ["c_norm, training min-max scaling", "c_norm, percentile scaling", "log JPEG size, percentile scaling"]


def score_values(pair, which):
    """Complexity score of each test image, scaled to [0, 1] as in the paper."""
    f, c = PAIRS[pair]
    if not c:
        return None
    n = len(np.load(os.path.join(RES, f + ".npz"))["mse"])
    p = np.random.default_rng(SEED).permutation(n); cal, te = p[:n // 2], p[n // 2:]
    if which.startswith("log JPEG"):
        jp = os.path.join(RES, c.replace("cnorm_", "jpeg_") + ".npz")
        if not os.path.exists(jp):
            return None
        x = np.log(np.load(jp)["jpeg_bytes"])
    else:
        x = np.load(os.path.join(RES, c + ".npz"))["c_three"]
        if which == SCORES[0]:
            return x[te]
    lo, hi = np.percentile(x[cal], [1, 99])                      # calibration half sets the percentiles
    return np.clip((x - lo) / (hi - lo), 0, 1)[te]


def cnorm_tab(pair, B, which=SCORES[0]):
    B = int(B)
    cur, dg, al, _, _ = allocate(pair, B)
    C = score_values(pair, which)
    if "c_norm rule" not in al or C is None:
        return None, "The complexity scores are computed only for our VAE (CIFAR-10, CelebA, ChestX-ray14)."
    al["c_norm rule"] = cnorm_alloc(C, dg, B)
    j = list(dg).index(B) if B in dg else int(np.argmin(np.abs(dg - B)))
    f = agg_psnr(cur[:, j]); ceil = agg_psnr(pick(cur, al["Oracle (equal slope)"])) - f
    g = agg_psnr(pick(cur, al["c_norm rule"])) - f
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    rng = np.random.default_rng(0)
    ax.scatter(C, dg[al["Oracle (equal slope)"]] * np.exp(rng.uniform(-0.08, 0.08, len(C))), s=3, alpha=0.3,
               color=COLOR["Oracle (equal slope)"], label="Oracle size")
    o = np.argsort(C)
    ax.plot(C[o], dg[al["c_norm rule"]][o], color="#eb6834", lw=2, label="rule s(0.5 + c)")
    ax.set_yscale("log", base=2); ax.set_yticks(dg); ax.set_yticklabels([int(d) for d in dg])
    ax.set_xlabel(which); ax.set_ylabel("Size")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3); fig.tight_layout()
    return fig, (f"Oracle ceiling {ceil:.3f} dB; the rule with **{which}** gains {g:.3f} dB = {100 * g / ceil:.1f}% of it. "
                 f"{100 * np.mean(dg[al['c_norm rule']] == B):.0f}% of images keep exactly {B} under the rule. "
                 "The share of the simple rule depends strongly on how the score is scaled; compare the three choices.")


# ------------------------------------------------------------------ tab 5: rate as KL (our VAE)
def kl_tab(pair):
    f, c = PAIRS[pair]
    rp = os.path.join(RES, f.replace("spectral_rd_", "rate_") + ".npz")
    if not c or not os.path.exists(rp) or "kl_grid" not in np.load(rp).files:
        return "Rate as KL divergence is available only for our VAE (needs results/rate_*_64.npz with kl_grid)."
    cur, dg, _ = load(pair)
    n = len(np.load(os.path.join(RES, f + ".npz"))["mse"])
    te = np.random.default_rng(SEED).permutation(n)[n // 2:]
    K = np.load(rp)["kl_grid"][te]; i64 = list(dg).index(64); T = K[:, i64].mean()
    Rd = np.broadcast_to(dg, cur.shape).copy()
    es_k, _ = equal_slope(cur, K, T); ed_k, _ = equal_distortion(cur, K, T); es_d, _ = equal_slope(cur, Rd, 64)
    fx = agg_psnr(cur[:, i64])
    rows = ["| Rate measured as | Oracle - fixed (dB) | Equal distortion - fixed (dB) |", "|---|---|---|",
            f"| KL divergence (budget {T:.1f} nats) | {agg_psnr(pick(cur, es_k)) - fx:+.3f} | {agg_psnr(pick(cur, ed_k)) - fx:+.3f} |"]
    ed_d, _ = equal_distortion(cur, Rd, 64)
    rows.append(f"| Number of dimensions (budget 64) | {agg_psnr(pick(cur, es_d)) - fx:+.3f} | {agg_psnr(pick(cur, ed_d)) - fx:+.3f} |")
    same = np.mean(es_k == es_d) * 100; near = np.mean(np.abs(es_k - es_d) <= 1) * 100
    return ("\n".join(rows) + f"\n\nThe two oracles give the same size to {same:.0f}% of images, and sizes at most one grid step "
            f"apart to {near:.0f}%. So counting dimensions instead of nats changes the size of the gain only slightly.")


# ------------------------------------------------------------------ UI
with gr.Blocks(title="Oracle analysis of per-image latent allocation") as demo:
    gr.Markdown("## An Oracle Analysis of Per-Image Latent Allocation in Adaptive Image Tokenizers\n"
                "How much better than a fixed token count can per-image allocation be? "
                "All numbers are recomputed live from the paper's per-image results (test halves).")
    with gr.Row():
        pair = gr.Dropdown(list(PAIRS), value="Ours (nested-dropout VAE) / CelebA", label="Codec / dataset")
        B = gr.Dropdown([32, 48, 64, 96, 128], value=64, label="Mean budget B")
    with gr.Tab("Overview"):
        p1, t1 = gr.Plot(), gr.Markdown()
    with gr.Tab("Where the tokens go"):
        p2 = gr.Plot()
    with gr.Tab("One image"):
        k = gr.Slider(0, 4999, value=0, step=1, label="Test image")
        p3, t3 = gr.Plot(), gr.Markdown()
    with gr.Tab("Complexity scores"):
        sc = gr.Radio(SCORES, value=SCORES[0], label="Score and scaling")
        p4, t4 = gr.Plot(), gr.Markdown()
    with gr.Tab("Rate as KL (our VAE)"):
        t5 = gr.Markdown()
    gr.Markdown("Code and data: https://github.com/prafulsonarkar/latent-allocation-oracle")

    def all_(pair, B, k, which):
        return (*overview(pair, B), sizes_tab(pair, B), *one_image(pair, B, k), *cnorm_tab(pair, B, which), kl_tab(pair))
    for w in (pair, B):
        w.change(all_, [pair, B, k, sc], [p1, t1, p2, p3, t3, p4, t4, t5])
    sc.change(cnorm_tab, [pair, B, sc], [p4, t4])
    k.change(one_image, [pair, B, k], [p3, t3])
    demo.load(all_, [pair, B, k, sc], [p1, t1, p2, p3, t3, p4, t4, t5])

if __name__ == "__main__":
    demo.launch()
