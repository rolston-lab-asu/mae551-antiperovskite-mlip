"""Model-aware elemental offset diagnostic on the ACTUAL training subsets (no model is run; needs results/zeroshot_pool/pool_zs.csv from scripts/zs_pool_energies.py).
For each budget in {200, 3632} and seed in {0,1,2}: training frames = data/splits/seed*/n*/train.xyz (validation, test, held-out compositions and reaction
statics are NOT used; asserted). Residual r_i = (E_DFT - E_pre)/N_i  [eV/atom]; fit r_i = sum_Z (n_iZ/N_i) a_Z by minimum-norm least squares;
candidate E0_new,Z = E0_foundation,Z + a_Z (a_Z in eV per atom of Z; regression parameters, NOT physical isolated-atom energies).
Reports rank, singular values, condition number, offsets, RMS before/after, per-composition residuals, K-containing vs K-free residuals, spread across seeds.
Writes results/figures/report/e0_train_fit_summary.csv, e0_train_offsets.csv, e0_train_percomp_residuals.csv. Usage: python scripts/e0_offset_fit.py"""
import csv, json, re
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[1]; OUT = R / "results/figures/report"
sp = {}
for line in open(R / "data/frames.jsonl"):
    d = json.loads(line)
    if "aimd" not in d["run"]: sp[(d["run"], str(d["step"]))] = Counter(d["species"])
pool = {}
for r in csv.DictReader(open(R / "results/zeroshot_pool/pool_zs.csv")):
    pool[(r["run"], r["step"])] = (r["comp"], int(r["natoms"]), float(r["E_dft"]), float(r["E_pred"]))
assert len(pool) == 3632
rxruns = {st.replace("vasp_work/", "", 1) for rr in json.load(open(R / "external/reaction_benchmark/prepared/dataset.json"))["selection"]["reactions"] for st in [rr["candidate_stage"]] + [p["stage"] for p in rr["products"]]}
ood = {(m.group(1), m.group(2)) for m in re.finditer(r'run=(\S+) step=(\d+)', open(R / "data/splits/ood_test.xyz").read())}
idt = {(m.group(1), m.group(2)) for m in re.finditer(r'run=(\S+) step=(\d+)', open(R / "data/splits/id_test.xyz").read())}
def keys(path): return [(m.group(1), m.group(2)) for m in re.finditer(r'run=(\S+) step=(\d+)', open(path).read())]
foundation = {}
log = (R / "results/finetune/full/n200/seed0/train.log").read_text()
m = re.search(r"Atomic Energies used \(z: eV\) for head Default: (\{.*?\})", log); E0f = {int(k): v for k, v in eval(m.group(1)).items()}
Z = {1: "H", 3: "Li", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 16: "S", 17: "Cl", 19: "K", 34: "Se", 35: "Br", 52: "Te", 53: "I"}
summ, offs, comp_rows = [], [], []
fits = {}
for bud in (200, 3632):
    for s in range(3):
        tr = keys(R / f"data/splits/seed{s}/n{bud}/train.xyz"); va = set(keys(R / f"data/splits/seed{s}/n{bud}/valid.xyz"))
        trs = set(tr)
        assert not (trs & va) and not (trs & ood) and not (trs & idt) and not any(k[0] in rxruns for k in trs), (bud, s)
        els = sorted(Z.values()); idx = {e: i for i, e in enumerate(els)}
        A = np.zeros((len(tr), len(els))); y = np.zeros(len(tr)); hasK = np.zeros(len(tr), bool); cmp_ = []
        for i, k in enumerate(tr):
            c, n, ed, ep = pool[k]; y[i] = (ed - ep) / n; cmp_.append(c)
            for e, v in sp[k].items(): A[i, idx[e]] = v / n
            hasK[i] = sp[k].get("K", 0) > 0
        used = A.any(axis=0); Au = A[:, used]
        a_u, *_ = np.linalg.lstsq(Au, y, rcond=None); sv = np.linalg.svd(Au, compute_uv=False)
        a = np.zeros(len(els)); a[used] = a_u; res = y - A @ a
        rank = int((sv > sv[0] * 1e-8).sum())
        rms = lambda v: 1000 * float(np.sqrt((v ** 2).mean())) if len(v) else float("nan")
        summ.append({"budget": bud, "seed": s, "n_train_frames": len(tr), "n_elements": int(used.sum()), "n_distinct_compositions": len(set(cmp_)), "rank": rank,
                     "sv_max": round(float(sv[0]), 3), "sv_min": round(float(sv[-1]), 4), "cond": round(float(sv[0] / sv[-1]), 1),
                     "rms_before_meV": round(rms(y), 2), "rms_after_meV": round(rms(res), 2),
                     "K_frames": int(hasK.sum()), "rms_before_K": round(rms(y[hasK]), 2), "rms_after_K": round(rms(res[hasK]), 2),
                     "rms_before_noK": round(rms(y[~hasK]), 2), "rms_after_noK": round(rms(res[~hasK]), 2)})
        zinv = {v: k for k, v in Z.items()}
        for e in els:
            if used[idx[e]]: offs.append({"budget": bud, "seed": s, "element": e, "a_eV_per_atom": round(float(a[idx[e]]), 5), "E0_foundation_eV": round(E0f[zinv[e]], 5), "E0_new_eV": round(E0f[zinv[e]] + float(a[idx[e]]), 5)})
        agg = defaultdict(list)
        for c, r0, r1 in zip(cmp_, y, res): agg[c].append((r0, r1))
        for c, v in agg.items(): comp_rows.append({"budget": bud, "seed": s, "comp": c, "n": len(v), "mean_resid_before_meV": round(1000 * np.mean([x[0] for x in v]), 2), "mean_resid_after_meV": round(1000 * np.mean([x[1] for x in v]), 2)})
for name, rows in (("e0_train_fit_summary", summ), ("e0_train_offsets", offs), ("e0_train_percomp_residuals", comp_rows)):
    with open(OUT / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in summ: print(r)
# spread of offsets across seeds
by = defaultdict(list)
for o in offs: by[(o["budget"], o["element"])].append(o["a_eV_per_atom"])
print({f"{b}/{e}": (round(np.mean(v), 3), round(np.std(v), 3)) for (b, e), v in sorted(by.items())})
