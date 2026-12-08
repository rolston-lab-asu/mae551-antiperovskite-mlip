"""Split each Li3OX decomposition-reaction error (Li3OX -> Li2O + LiX) into its two parts.

reaction error (meV/atom of Li3OX) = refs term - Li3OX term, where
  refs term  = (3 e[Li2O] + 2 e[LiX]) / 5   (Li2O, LiX are SEEN compositions: in the training pool)
  Li3OX term = e[Li3OX]                     (HELD-OUT composition)
and e[s] = (E_MACE - E_DFT)/N for structure s (raw_energy_difference_meV_per_atom in structures.csv).
Checked: zero-shot Li3OCl gives 9.4 = mace - DFT reaction energy in reactions.csv (-5.3 - -14.7).
Usage: python scripts/li3ox_error_decomposition.py -> results/figures/report/li3ox_error_decomposition.csv
"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIX = {"Cl": "licl", "Br": "libr", "I": "lii"}


def load(tag):
    return {r["stage"]: float(r["raw_energy_difference_meV_per_atom"])
            for r in csv.DictReader(open(ROOT / f"results/reactions/{tag}/structures.csv"))}


def terms(d, x):
    b = f"vasp_work/2026-09-06/li3o{x.lower()}"
    refs = (3 * d[f"{b}/refs/li2o_final"] + 2 * d[f"{b}/refs/{LIX[x]}_final"]) / 5
    ap = d[f"{b}/final_static"]
    return refs, ap, refs - ap


rows = [("zeroshot", 0, x, *terms(load("zeroshot"), x)) for x in LIX]
for strat in ("full", "frozen5"):
    for b in (25, 50, 100, 200, 400, 800, 1600, 3632):
        for x in LIX:
            r = np.mean([terms(load(f"{strat}_n{b}_s{s}"), x) for s in range(3)], axis=0)
            rows.append((strat, b, x, *r))
for b in (200, 3632):                       # Exp 6 multihead replay: seed 0 only
    for x in LIX:
        rows.append(("replay", b, x, *terms(load(f"replay_n{b}_s0"), x)))
out = ROOT / "results/figures/report/li3ox_error_decomposition.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["strategy", "frames", "X", "refs_term_meV_atom", "Li3OX_term_meV_atom", "reaction_error_meV_atom"])
    w.writerows([(s, b, x, f"{r:.1f}", f"{a:.1f}", f"{e:.1f}") for s, b, x, r, a, e in rows])
print("->", out)
