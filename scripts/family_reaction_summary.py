"""Exploratory (post hoc) per-family reaction-error change from the EXISTING course runs, no new training.
For each chemical family (LOFO_PROTOCOL.md): mean |reaction error| zero-shot vs full fine-tuning (3 seeds), D = FT - ZS
(positive = fine-tuning worsens), and 'new flips' = reactions whose zero-shot sign agreed with DFT but whose fine-tuned sign
disagrees in >=1 / >=2 seeds, with |DFT| >= 0 / 5 / 10 meV/atom. Writes results/figures/report/family_reaction_summary.csv.
Usage: python scripts/family_reaction_summary.py   (reads results/reactions/*, local files only)"""
import csv, glob, collections, statistics as st
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
FAM = {}
def put(f, names):
    for n in names: FAM[n] = f
put("F1 Na3OX", ["Na3OCl", "Na3OBr", "Na3OI", "Na3OF"]); put("F2 Na3SX", ["Na3SCl", "Na3SBr", "Na3SI"])
put("F3 Na3SeX", ["Na3SeCl", "Na3SeBr", "Na3SeI"]); put("F4 Na3TeX", ["Na3TeCl", "Na3TeBr", "Na3TeI"])
put("F5 Li3OX", ["Li3OCl", "Li3OBr", "Li3OI"]); put("F6 K3OX", ["K3OCl", "K3OBr", "K3OI"])
put("F8 Na2OHX", ["Na2OH(Cl)", "Na2OH(Br)", "Na2OH(I)"]); put("F10 SCN", ["Na3O(SCN)", "Na3S(SCN)", "Na2OH(SCN)"])
put("F9 molecular non-SCN", ["Na3O(NH2)", "Na3O(BH4)", "Na3O(NO2)", "Na2OH(BH4)", "Na2OH(NH2)", "Na2OH(NO2)", "Na3O(OH)", "Na3O(NO3)",
    "Na3S(BF4)", "Na2OH(NO3)", "Na3O(H)", "Na3O(CN)", "Na3O(BF4)", "Na3S(NO2)", "Na3S(NO3)", "Na2OH(CN)", "Na2OH(BF4)"])
def load(d):
    return {r["formula"]: (float(r["raw_dft_decomp_meV_per_atom"]), float(r["error_meV_per_atom"]), r["same_reaction_sign"] == "True")
            for r in csv.DictReader(open(R / "reactions" / d / "reactions.csv"))}
zs = load("zeroshot"); assert set(FAM) == set(zs)
rows = []
for strat in ("full", "frozen5"):
  for n in (200, 1600, 3632):
    dirs = sorted(Path(d).name for d in glob.glob(str(R / "reactions" / f"{strat}_n{n}_s[012]")))
    assert [d[-2:] for d in dirs] == ["s0", "s1", "s2"], (strat, n, dirs)   # all three seeds present
    runs = [load(d) for d in dirs]
    assert all(abs(x[r][0] - zs[r][0]) < 1e-6 for x in runs for r in zs)   # same DFT labels in every run
    agg = collections.defaultdict(list)
    for r in zs: agg[FAM[r]].append(r)
    for f in sorted(agg):
        rs = agg[f]
        z = st.mean(abs(zs[r][1]) for r in rs); ft = st.mean(st.mean(abs(x[r][1]) for x in runs) for r in rs)
        row = {"strategy": strat, "budget": n, "family": f, "n_reactions": len(rs), "mae_zeroshot": round(z, 2), "mae_finetuned": round(ft, 2), "D": round(ft - z, 2)}
        for thr in (0, 5, 10):
            row[f"robust_flips_ge2seeds_abs{thr}"] = ";".join(r for r in rs if zs[r][2] and abs(zs[r][0]) >= thr and sum(not x[r][2] for x in runs) >= 2)
        rows.append(row)
out = R / "figures/report/family_reaction_summary.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    if r["strategy"] == "full": print(r["budget"], r["family"], r["mae_zeroshot"], "->", r["mae_finetuned"], "D", r["D"], r["robust_flips_ge2seeds_abs10"])
