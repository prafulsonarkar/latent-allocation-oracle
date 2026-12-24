"""
ceiling_by_budget.py -- exact numbers behind fig_ceiling_vs_budget (same computation as paper1_extras.py).
CPU only, seconds.  Run from D:\\new_vae_research:   python ceiling_by_budget.py
Output: printed table + paper1_out/table12_ceiling_by_budget.csv
"""
import csv, os
import numpy as np
from paper1_figures import SEED
from rule_test import equal_slope

BUDGETS = [32, 48, 64, 96, 128]
FILES = [("Ours", "spectral_rd_{}_64.npz"), ("One-D-Piece", "odp_s256_{}.npz"), ("KARL (fixed T)", "karl_{}.npz"),
         ("FlexTok", "flextok_{}.npz")]
NAMES = {"cifar10": "CIFAR-10", "celeba": "CelebA", "chestxray14": "ChestX-ray14"}


def agg(m):
    return 10 * np.log10(1 / m.mean())


def main(results="results", out="paper1_out"):
    os.makedirs(out, exist_ok=True)
    rows = []
    print(f"{'codec':16s} {'dataset':13s} " + " ".join(f"{'B=' + str(b):>8s}" for b in BUDGETS))
    for codec, pat in FILES:
        for ds in NAMES:
            p = os.path.join(results, pat.format(ds))
            if not os.path.exists(p):
                continue
            z = np.load(p)
            te = np.random.default_rng(SEED).permutation(len(z["mse"]))
            cur, dg = z["mse"][te[len(te) // 2:]], z["d_grid"].astype(float)
            R = np.broadcast_to(dg, cur.shape).copy()
            vals = []
            for b in BUDGETS:
                if b in dg and b > dg[0]:
                    i = equal_slope(cur, R, b)
                    vals.append(agg(cur[np.arange(len(cur)), i]) - agg(cur[:, list(dg).index(b)]))
                else:
                    vals.append(np.nan)
            print(f"{codec:16s} {NAMES[ds]:13s} " + " ".join(f"{v:8.3f}" if np.isfinite(v) else f"{'-':>8s}" for v in vals))
            rows.append([codec, NAMES[ds]] + [f"{v:.3f}" if np.isfinite(v) else "" for v in vals])
    with open(os.path.join(out, "table12_ceiling_by_budget.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["codec", "dataset"] + [f"B{b}" for b in BUDGETS])
        w.writerows(rows)
    print(f"\nsaved {out}/table12_ceiling_by_budget.csv  ('-' = budget not on the grid or at its minimum)")


if __name__ == "__main__":
    main()
