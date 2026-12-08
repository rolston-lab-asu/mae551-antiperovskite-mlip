"""Paired learning curves (full vs frozen5) per test split, with zero-shot as a reference line.

Reads every results/finetune/<strategy>/n<B>/seed<s>/eval/metrics.json that exists (works on a
partial grid); with several seeds, plots mean and min-max band.
Usage: python scripts/plot_learning_curves.py  ->  results/figures/learning_curves.png + .csv
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["id_test", "ood_test"]
METRICS = [("force_mae", 1000, "Force MAE (meV/Å)"),
           ("force_rel", 1, "Relative force error"),
           ("energy_mae_centered", 1, "Centered energy MAE (meV/atom)")]
STYLE = {"full": ("#1f6fb4", "o"), "frozen5": ("#d9822b", "s")}

rows = []
for f in sorted((ROOT / "results/finetune").glob("*/n*/seed*/eval/metrics.json")):
    strategy, budget, seed = f.parts[-5], int(f.parts[-4][1:]), int(f.parts[-3][4:])
    m = json.load(open(f))
    for s in SPLITS:
        rows.append({"strategy": strategy, "budget": budget, "seed": seed, "split": s,
                     **{k: m[s][k] for k, _, _ in METRICS}})
zs = json.load(open(ROOT / "results/zeroshot_mp0b3_medium/metrics.json"))

out = ROOT / "results/figures"
out.mkdir(parents=True, exist_ok=True)
with open(out / "learning_curves.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(sorted(rows, key=lambda r: (r["strategy"], r["budget"], r["seed"], r["split"])))

fig, axes = plt.subplots(len(SPLITS), len(METRICS), figsize=(13, 7), sharex=True)
for i, split in enumerate(SPLITS):
    for j, (key, scale, label) in enumerate(METRICS):
        ax = axes[i, j]
        for strategy, (color, marker) in STYLE.items():
            by_b = defaultdict(list)
            for r in rows:
                if r["strategy"] == strategy and r["split"] == split:
                    by_b[r["budget"]].append(r[key] * scale)
            if not by_b:
                continue
            b = np.array(sorted(by_b))
            v = [np.array(by_b[x]) for x in b]
            ax.plot(b, [x.mean() for x in v], marker=marker, color=color, label=strategy)
            ax.fill_between(b, [x.min() for x in v], [x.max() for x in v], color=color, alpha=0.2, lw=0)
        ax.axhline(zs[split][key] * scale, color="0.4", ls="--", lw=1, label="zero-shot")
        ax.set_xscale("log")
        ax.set_title(f"{split} — {label}", fontsize=9)
        if i == len(SPLITS) - 1:
            ax.set_xlabel("Fine-tuning frames")
axes[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "learning_curves.png", dpi=200)
print(f"{len(rows) // len(SPLITS)} runs ->", out / "learning_curves.png")
