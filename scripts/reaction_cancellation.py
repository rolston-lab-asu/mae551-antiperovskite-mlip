"""Per-reaction, per-run error decomposition for all 42 decomposition reactions (no training, existing outputs only).
For reaction  candidate -> sum_p coef_p * product_p  (external/reaction_benchmark/prepared/dataset.json) with per-atom structure
errors e_s = (E_MACE - E_DFT)/N  (raw_energy_difference_meV_per_atom in results/reactions/<tag>/structures.csv):
  d_ref = sum_p coef_p * n_p * e_p / n_cand      (n = atoms per formula unit)
  d_A   = e_cand
  d_r   = d_ref - d_A                             (= MACE - DFT reaction energy per atom of candidate; validated against reactions.csv)
  C     = |d_ref| + |d_A| - |d_r|                 (secondary diagnostic: depends on the elemental energy-reference convention)
Writes results/figures/report/reaction_cancellation_all.csv (zero-shot + every full/frozen5/replay/uni run found) and prints a validation line.
Usage: python scripts/reaction_cancellation.py"""
import csv, json, glob, math
from collections import Counter
from functools import reduce
from pathlib import Path
R = Path(__file__).resolve().parents[1]
ds = json.load(open(R / "external/reaction_benchmark/prepared/dataset.json"))
S = ds["structures"]
def atoms_per_fu(stage):
    c = Counter(S[stage]["symbols"]); return len(S[stage]["symbols"]) // reduce(math.gcd, c.values())
RX = ds["selection"]["reactions"]
assert len({r["formula"] for r in RX}) == len(RX) == 42
def load_struct(tag):
    return {r["stage"]: float(r["raw_energy_difference_meV_per_atom"]) for r in csv.DictReader(open(R / "results/reactions" / tag / "structures.csv"))}
def load_rx(tag):
    return {r["formula"]: r for r in csv.DictReader(open(R / "results/reactions" / tag / "reactions.csv"))}
rows, maxdev = [], 0.0
tags = ["zeroshot"] + sorted(Path(p).name for p in glob.glob(str(R / "results/reactions/*_n*_s[0-9]")))
for tag in tags:
    e, rx = load_struct(tag), load_rx(tag)
    assert set(rx) == {r["formula"] for r in RX}, tag
    strat, bud, seed = ("zeroshot", 0, -1) if tag == "zeroshot" else (tag.rsplit("_n", 1)[0], int(tag.split("_n")[1].split("_")[0]), int(tag.rsplit("_s", 1)[1]))
    for r in RX:
        key = r["candidate_stage"]
        stages = [p["stage"] for p in r["products"]]
        # statics may be reported under a different stage key; require presence
        for s in [key] + stages: assert s in e, (tag, s)
        n_c = atoms_per_fu(key)
        d_ref = sum(p["coefficient"] * atoms_per_fu(p["stage"]) * e[p["stage"]] for p in r["products"]) / n_c
        d_A = e[key]; d_r = d_ref - d_A
        row = rx[r["formula"]]
        maxdev = max(maxdev, abs(d_r - float(row["error_meV_per_atom"])))
        dft = float(row["raw_dft_decomp_meV_per_atom"])
        rows.append({"strategy": strat, "budget": bud, "seed": seed, "reaction": r["formula"], "dft_meV_atom": round(dft, 3),
                     "d_ref": round(d_ref, 3), "d_A": round(d_A, 3), "d_r": round(d_r, 3), "C": round(abs(d_ref) + abs(d_A) - abs(d_r), 3),
                     "sign_agree": row["same_reaction_sign"]})
print(f"validation: max |d_r(decomposition) - error(reactions.csv)| = {maxdev:.4f} meV/atom over {len(rows)} reaction-run rows")
out = R / "results/figures/report/reaction_cancellation_all.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", out, len(rows))
