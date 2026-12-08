"""LOFO analysis under the frozen v4 protocol (report/preprint/LOFO_PROTOCOL.md). Reads existing outputs only; runs no model.
Reaction part (folds F1, F5, F8, F9, F10; F7 has no reactions): for each reaction whose candidate belongs to the held-out family,
d_ref, d_A, d_r as in scripts/reaction_cancellation.py (e = per-atom MACE-DFT error; one energy-reference convention),
primary D_r = |d_r(FT)| - |d_r(ZS)|; secondary I_ref = |d_ref(ZS)| - |d_ref(FT)|, L_C = C(ZS) - C(FT), C = |d_ref|+|d_A|-|d_r|.
Robust flip = ZS sign right, FT wrong, |DFT| >= thr (thr 10 primary; 0 and 5 sensitivity) in >= 2 of 3 seeds.
Lost cancellation = D_r > 0, I_ref > 0, L_C > 0 jointly in >= 2 of 3 seeds. Same rules applied to the course-split models (full) for the same reactions.
Force part (F7, F8, F9, F10): matched held-out frames (statics kept, runs >= 5 frames keep from round(0.8 n); same rule as the paper), force MAE of the
fine-tuned model vs zero-shot on the SAME frames and predict-zero-force MAE; all-eligible-frame zero-shot is N/A for F8/F9 (not evaluated; no laptop evals).
Writes results/figures/report/lofo_reaction_detail_LOCAL.csv (HAS DFT energies: keep local, do not commit) and lofo_summary.csv, lofo_force.csv (no DFT energies).
Usage: python scripts/lofo_analysis.py"""
import csv, json, math, re, statistics as st
from collections import Counter, defaultdict
from functools import reduce
from pathlib import Path
R = Path(__file__).resolve().parents[1]
OUT = R / "results/figures/report"
ds = json.load(open(R / "external/reaction_benchmark/prepared/dataset.json")); S = ds["structures"]; RX = ds["selection"]["reactions"]
FAM = {"F1": ["Na3OCl", "Na3OBr", "Na3OI", "Na3OF"], "F5": ["Li3OCl", "Li3OBr", "Li3OI"], "F7": ["K2OHCl", "K2OHBr", "K2OHI"],
       "F8": ["Na2OHCl", "Na2OHBr", "Na2OHI"],
       "F9": ["Na2O3HN", "Na2O4HN", "Na2OH3N", "Na2OH5B", "Na2OHBF4", "Na2OHCN", "Na3O2H", "Na3O2SN", "Na3O3N", "Na3O3SN", "Na3O4N",
              "Na3OBF4", "Na3OCN", "Na3OH", "Na3OH2N", "Na3OH4B", "Na3SBF4"], "F10": ["Na3OSCN", "Na3S2CN", "Na2OSHCN"]}
EXPECT_RX = {"F1": 4, "F5": 3, "F7": 0, "F8": 3, "F9": 17, "F10": 3}
def red(c):
    g = reduce(math.gcd, c.values()); return tuple(sorted((k, v // g) for k, v in c.items()))
def parse(f):
    c = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f): c[el] += int(n) if n else 1
    return c
FAMKEY = {red(parse(c)): F for F, cs in FAM.items() for c in cs}
def apf(stage):
    c = Counter(S[stage]["symbols"]); return len(S[stage]["symbols"]) // reduce(math.gcd, c.values())
RXFAM = {}
for r in RX:
    RXFAM[r["formula"]] = FAMKEY.get(red(Counter(S[r["candidate_stage"]]["symbols"])))
cnt = Counter(RXFAM.values()); print("reactions per fold family:", {k: cnt.get(k, 0) for k in EXPECT_RX}, "other:", cnt.get(None, 0))
assert all(cnt.get(k, 0) == v for k, v in EXPECT_RX.items()), cnt
def decomp(tag, root):
    st_ = {r["stage"]: float(r["raw_energy_difference_meV_per_atom"]) for r in csv.DictReader(open(root / tag / "structures.csv"))}
    rx = {r["formula"]: r for r in csv.DictReader(open(root / tag / "reactions.csv"))}
    out = {}
    for r in RX:
        k = r["candidate_stage"]; n_c = apf(k)
        d_ref = sum(p["coefficient"] * apf(p["stage"]) * st_[p["stage"]] for p in r["products"]) / n_c
        d_A = st_[k]; d_r = d_ref - d_A; row = rx[r["formula"]]
        assert abs(d_r - float(row["error_meV_per_atom"])) < 1e-6
        out[r["formula"]] = {"d_ref": d_ref, "d_A": d_A, "d_r": d_r, "C": abs(d_ref) + abs(d_A) - abs(d_r), "dft": float(row["raw_dft_decomp_meV_per_atom"]),
                             "ok": row["same_reaction_sign"] == "True"}
    return out
ZS = decomp("zeroshot", R / "results/reactions")
detail, summ = [], []
def classify(fold, kind, bud, tagfn, root):
    fam = [f for f, F in RXFAM.items() if F == fold]
    runs = {s: decomp(tagfn(s), root) for s in range(3)}
    row = {"fold": fold, "model": kind, "budget": bud, "n_reactions": len(fam)}
    zs_err = st.mean(abs(ZS[f]["d_r"]) for f in fam); ft_err = st.mean(st.mean(abs(runs[s][f]["d_r"]) for f in fam) for s in range(3))
    row["zs_mean_abs_err"] = round(zs_err, 2); row["ft_mean_abs_err"] = round(ft_err, 2)
    degr, lost, flips = [], [], {0: [], 5: [], 10: []}
    for f in fam:
        Ds, Is, Ls, fl = [], [], [], []
        for s in range(3):
            a, z = runs[s][f], ZS[f]
            D, I, L = abs(a["d_r"]) - abs(z["d_r"]), abs(z["d_ref"]) - abs(a["d_ref"]), z["C"] - a["C"]
            Ds.append(D); Is.append(I); Ls.append(L); fl.append(z["ok"] and not a["ok"])
            detail.append({"fold": fold, "model": kind, "budget": bud, "seed": s, "reaction": f, "dft_meV_atom": round(z["dft"], 3), "D_r": round(D, 3),
                           "I_ref": round(I, 3), "L_C": round(L, 3), "zs_sign_ok": z["ok"], "ft_sign_ok": a["ok"]})
        if sum(d > 0 for d in Ds) >= 2: degr.append(f)
        if sum(d > 0 and i > 0 and l > 0 for d, i, l in zip(Ds, Is, Ls)) >= 2: lost.append(f)
        for thr in flips:
            if abs(ZS[f]["dft"]) >= thr and sum(fl) >= 2: flips[thr].append(f)
    row["n_degraded_ge2seeds"] = len(degr); row["degraded"] = ";".join(degr)
    row["n_lost_cancellation"] = len(lost); row["lost_cancellation"] = ";".join(lost)
    for thr in flips: row[f"n_robust_flip_thr{thr}"] = len(flips[thr]); row[f"robust_flip_thr{thr}"] = ";".join(flips[thr])
    summ.append(row)
for F in ("F1", "F5", "F8", "F9", "F10"):
    for bud in (200, 1600):
        classify(F, "lofo_full", bud, lambda s, F=F, b=bud: f"full_n{b}_s{s}", R / f"results/reactions_lofo/{F}")
        classify(F, "course_full", bud, lambda s, b=bud: f"full_n{b}_s{s}", R / "results/reactions")
with open(OUT / "lofo_reaction_detail_LOCAL.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(detail[0])); w.writeheader(); w.writerows(detail)
with open(OUT / "lofo_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
# ---- forces (matched held-out frames)
fr = {}
for line in open(R / "data/frames.jsonl"):
    d = json.loads(line)
    if "aimd" in d["run"]: continue
    fr[(d["run"], str(d["step"]))] = d["forces"]
def matched(rows):
    by = defaultdict(list)
    for r in rows: by[r["run"]].append(r)
    keep = []
    for rs in by.values():
        rs.sort(key=lambda r: int(r["step"])); n = len(rs)
        if n == 1 or n >= 5: keep += rs[int(round(0.8 * n)):] if n >= 5 else rs
    return [r for r in keep if float(r["Fmax_dft"]) > 1e-3]
def wmean(rows, key): return 1000 * sum(key(r) * int(r["natoms"]) for r in rows) / sum(int(r["natoms"]) for r in rows)
zsr = {(x["run"], x["step"]): x for x in csv.DictReader(open(R / "results/zeroshot_mp0b3_medium/frames.csv"))}
fo = []
for F in ("F7", "F8", "F9", "F10"):
    for bud in (200, 1600):
        vals = []
        for s in range(3):
            rows = matched([x for x in csv.DictReader(open(R / f"results/lofo/{F}/full/n{bud}/seed{s}/eval/frames.csv")) if x["split"] == "ood_test"])
            ids = [(x["run"], x["step"]) for x in rows]; assert all(i in zsr for i in ids), (F, "zero-shot frames missing")
            zero = wmean(rows, lambda r: sum(abs(v) for fv in fr[(r["run"], r["step"])] for v in fv) / (3 * int(r["natoms"])))
            vals.append((len(rows), wmean(rows, lambda r: float(r["F_mae"])), wmean([zsr[i] for i in ids], lambda r: float(r["F_mae"])), zero))
        assert len({v[0] for v in vals}) == 1
        fo.append({"fold": F, "budget": bud, "n_matched_frames": vals[0][0], "ft_F_mae_mean": round(st.mean(v[1] for v in vals), 2),
                   "ft_F_mae_min": round(min(v[1] for v in vals), 2), "ft_F_mae_max": round(max(v[1] for v in vals), 2),
                   "zeroshot_F_mae": round(vals[0][2], 2), "predict_zero_F_mae": round(vals[0][3], 2), "gain_vs_zs_pct": round(100 * (vals[0][2] - st.mean(v[1] for v in vals)) / vals[0][2], 1)})
with open(OUT / "lofo_force.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(fo[0])); w.writeheader(); w.writerows(fo)
for r in summ: print({k: r[k] for k in ("fold", "model", "budget", "n_reactions", "zs_mean_abs_err", "ft_mean_abs_err", "n_degraded_ge2seeds", "n_lost_cancellation", "n_robust_flip_thr10", "n_robust_flip_thr5", "n_robust_flip_thr0")})
for r in fo: print(r)
