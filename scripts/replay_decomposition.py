"""Li3OX target/reference error decomposition for full, single-head control (uni) and multihead replay over seeds 0-2 at 200 and 3,632 frames
(native energy reference, as in the course report's Table li3ox). Reads results/figures/report/reaction_cancellation_all.csv (local file with DFT
energies; only error terms are read and written). Per halide X: refs term d_ref (sum_p coef*n_p*e_p/n_cand), target term d_A = e[Li3OX], reaction error d_r = d_ref - d_A.
Writes results/figures/report/replay_decomposition.csv (no DFT energies). Usage: python scripts/replay_decomposition.py"""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(R / "results/figures/report/reaction_cancellation_all.csv")))
by = defaultdict(list)
for r in rows:
    if r["reaction"] in ("Li3OCl", "Li3OBr", "Li3OI"):
        if r["strategy"] == "zeroshot": by[("zeroshot", 0, r["reaction"])].append(r)
        elif r["strategy"] in ("full", "uni", "replay") and r["budget"] in ("200", "3632"): by[(r["strategy"], int(r["budget"]), r["reaction"])].append(r)
out = []
for (s, b, f), rs in sorted(by.items()):
    assert len(rs) == (1 if s == "zeroshot" else 3), (s, b, f, len(rs))
    row = {"model": s, "budget": b, "reaction": f, "n_seeds": len(rs)}
    for k, name in (("d_ref", "refs_term"), ("d_A", "Li3OX_term"), ("d_r", "reaction_error")):
        v = [float(r[k]) for r in rs]; row[name + "_mean"] = round(st.mean(v), 1); row[name + "_min"] = round(min(v), 1); row[name + "_max"] = round(max(v), 1)
    out.append(row)
with open(R / "results/figures/report/replay_decomposition.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out: print(r["model"], r["budget"], r["reaction"], "refs", r["refs_term_mean"], f"[{r['refs_term_min']},{r['refs_term_max']}]", "target", r["Li3OX_term_mean"], f"[{r['Li3OX_term_min']},{r['Li3OX_term_max']}]", "rx", r["reaction_error_mean"])
