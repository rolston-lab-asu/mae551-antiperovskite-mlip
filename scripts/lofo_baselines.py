"""GRACE-3L-OMAT-large-ft-AM (and MACE-MP-0b3 zero-shot for reference) on the LOFO held-out families: reaction MAE per family from
results/foundation_reactions/*.csv, and force MAE on the LOFO matched held-out frames from results/foundation_frames/<model>/{id_test,ood_test}.xyz
(frames keyed by run+step; the same matched-frame rule as lofo_analysis.py). Reads existing outputs only. Needs ase (.venv).
Writes results/figures/report/lofo_baselines.csv (no DFT energies). Usage: .venv/Scripts/python.exe scripts/lofo_baselines.py"""
import csv, json, math, re
import numpy as np
from collections import Counter, defaultdict
from functools import reduce
from pathlib import Path
from ase.io import read
R = Path(__file__).resolve().parents[1]; OUT = R / "results/figures/report"
ds = json.load(open(R / "external/reaction_benchmark/prepared/dataset.json")); S = ds["structures"]; RX = ds["selection"]["reactions"]
FAM = {"F1": ["Na3OCl", "Na3OBr", "Na3OI", "Na3OF"], "F5": ["Li3OCl", "Li3OBr", "Li3OI"], "F8": ["Na2OHCl", "Na2OHBr", "Na2OHI"],
       "F9": ["Na2O3HN", "Na2O4HN", "Na2OH3N", "Na2OH5B", "Na2OHBF4", "Na2OHCN", "Na3O2H", "Na3O2SN", "Na3O3N", "Na3O3SN", "Na3O4N", "Na3OBF4", "Na3OCN", "Na3OH", "Na3OH2N", "Na3OH4B", "Na3SBF4"],
       "F10": ["Na3OSCN", "Na3S2CN", "Na2OSHCN"]}
def red(c):
    g = reduce(math.gcd, c.values()); return tuple(sorted((k, v // g) for k, v in c.items()))
def parse(f):
    c = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f): c[el] += int(n) if n else 1
    return c
key = {red(parse(c)): F for F, cs in FAM.items() for c in cs}
rxfam = {r["formula"]: key.get(red(Counter(S[r["candidate_stage"]]["symbols"]))) for r in RX}
rows = []
for model in ("GRACE-3L-OMAT-large-ft-AM", "MACE-MP-0b3"):
    rx = {r["formula"]: r for r in csv.DictReader(open(R / f"results/foundation_reactions/{model}.csv"))}
    for F in FAM:
        fs = [f for f, g in rxfam.items() if g == F]
        err = [abs(float(rx[f]["error_meV_per_atom"])) for f in fs]
        rows.append({"model": model, "fold": F, "metric": "reaction_MAE_meV_atom", "n": len(fs), "value": round(float(np.mean(err)), 2),
                     "sign_flips": ";".join(f for f in fs if rx[f]["same_reaction_sign"] != "True")})
# matched LOFO frames
def matched_keys(F):
    by = defaultdict(list)
    for x in csv.DictReader(open(R / f"results/lofo/{F}/full/n200/seed0/eval/frames.csv")):
        if x["split"] == "ood_test": by[x["run"]].append(x)
    keep = []
    for rs in by.values():
        rs.sort(key=lambda r: int(r["step"])); n = len(rs)
        if n == 1 or n >= 5: keep += rs[int(round(0.8 * n)):] if n >= 5 else rs
    return {(x["run"], x["step"]) for x in keep if float(x["Fmax_dft"]) > 1e-3}
mk = {F: matched_keys(F) for F in ("F7", "F8", "F9", "F10")}
for model in ("GRACE-3L-OMAT-large-ft-AM", "mace-omat-0-medium"):
    acc = {F: [0.0, 0, 0] for F in mk}
    for split in ("id_test", "ood_test"):
        for at in read(R / f"results/foundation_frames/{model}/{split}.xyz", ":"):
            k = (at.info["run"], str(at.info["step"]))
            for F, ks in mk.items():
                if k in ks:
                    d = np.abs(at.arrays["REF_forces"] - at.arrays["MACE_forces"]).mean(); n = len(at)
                    acc[F][0] += d * n; acc[F][1] += n; acc[F][2] += 1
    for F, (s, n, c) in acc.items():
        rows.append({"model": model, "fold": F, "metric": "matched_force_MAE_meV_A", "n": f"{c}/{len(mk[F])}", "value": round(1000 * s / n, 2) if n else "N/A", "sign_flips": ""})
with open(OUT / "lofo_baselines.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
