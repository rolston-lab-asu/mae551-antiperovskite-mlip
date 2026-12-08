"""Post-training elemental alignment + energy-reference diagnostic (reads existing outputs only; no model is run).
Per model, fit per-element energy offsets a_Z (meV/atom of element Z) to its per-atom energy errors on SEEN-composition test frames
(id_test; training-pool predictions were not saved, so this is a PRELIMINARY diagnostic, not the fit protocol of the planned E0 runs):
    min_a sum_frames [ e_f - sum_Z (n_fZ/N_f) a_Z ]^2   (minimum-norm lstsq; rank and conditioning reported).
Because a balanced reaction cancels any per-element constant, D_r = |d_r(FT)| - |d_r(ZS)| and sign flips are INVARIANT to alignment (asserted);
only the target/reference split (d_ref, d_A, C, I_ref, L_C) depends on the energy convention. This script recomputes that split after
aligning each model with its own offsets and reports whether the lost-cancellation classification (D_r>0, I_ref>0, L_C>0 in >=2 of 3 seeds) changes.
Writes results/figures/report/e0_offset_diagnostic.csv and alignment_effect.csv (no DFT energies). Usage: python scripts/elemental_alignment.py"""
import csv, json, math
import numpy as np
from collections import Counter
from functools import reduce
from pathlib import Path
R = Path(__file__).resolve().parents[1]; OUT = R / "results/figures/report"
ds = json.load(open(R / "external/reaction_benchmark/prepared/dataset.json")); S = ds["structures"]; RX = ds["selection"]["reactions"]
comp_cache = {}
def comp_of(stage): return Counter(S[stage]["symbols"])
def apf(stage):
    c = comp_of(stage); return len(S[stage]["symbols"]) // reduce(math.gcd, c.values())
# frame compositions: from data/frames.jsonl species (by run, step)
FRAME_SP = {}
for line in open(R / "data/frames.jsonl"):
    d = json.loads(line)
    if "aimd" not in d["run"]: FRAME_SP[(d["run"], str(d["step"]))] = Counter(d["species"])
def fit(frames_csv):
    rows = [r for r in csv.DictReader(open(frames_csv)) if r["split"] == "id_test"]
    els = sorted({e for r in rows for e in FRAME_SP[(r["run"], r["step"])]})
    A = np.array([[FRAME_SP[(r["run"], r["step"])][e] / int(r["natoms"]) for e in els] for r in rows]); y = np.array([float(r["dE_meV_atom"]) for r in rows])
    a, *_ = np.linalg.lstsq(A, y, rcond=None); sv = np.linalg.svd(A, compute_uv=False)
    rank = int((sv > sv[0] * 1e-8).sum())
    ncomp = len({tuple(sorted(FRAME_SP[(r["run"], r["step"])].items())) for r in rows})
    return dict(zip(els, a)), {"n_frames": len(rows), "n_distinct_compositions": ncomp, "n_elements": len(els), "rank": rank, "cond": float(sv[0] / sv[-1]),
                                "rms_before": float(np.sqrt((y ** 2).mean())), "rms_after": float(np.sqrt(((y - A @ a) ** 2).mean()))}
def struct_err(tag, root):
    return {r["stage"]: float(r["raw_energy_difference_meV_per_atom"]) for r in csv.DictReader(open(root / tag / "structures.csv"))}
def split(e, off=None):
    """d_ref, d_A, d_r, C per reaction from per-atom structure errors e (optionally minus fitted per-element offsets)."""
    def ea(stage):
        if off is None: return e[stage]
        c = comp_of(stage); n = len(S[stage]["symbols"]); return e[stage] - sum(v * off.get(k, 0.0) for k, v in c.items()) / n
    out = {}
    for r in RX:
        k = r["candidate_stage"]; n_c = apf(k)
        d_ref = sum(p["coefficient"] * apf(p["stage"]) * ea(p["stage"]) for p in r["products"]) / n_c; d_A = ea(k); d_r = d_ref - d_A
        out[r["formula"]] = (d_ref, d_A, d_r, abs(d_ref) + abs(d_A) - abs(d_r))
    return out
diag, eff = [], []
zs_off, zs_info = fit(R / "results/zeroshot_mp0b3_medium/frames.csv")
for e, a in sorted(zs_off.items()): diag.append({"model": "zeroshot", "element": e, "offset_meV_atom": round(a, 2), **{k: round(v, 3) if isinstance(v, float) else v for k, v in zs_info.items()}})
print("zero-shot offset fit:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in zs_info.items()}); print({e: round(a, 1) for e, a in zs_off.items()})
ZSe = struct_err("zeroshot", R / "results/reactions"); ZSn = split(ZSe); ZSa = split(ZSe, zs_off)
for bud in (200, 1600, 3632):
    for mode in ("native", "aligned"):
        counts, perrx = Counter(), {}
        for s in range(3):
            tag = f"full_n{bud}_s{s}"; e = struct_err(tag, R / "results/reactions")
            if mode == "aligned":
                off, info = fit(R / f"results/finetune/full/n{bud}/seed{s}/eval/frames.csv"); ft = split(e, off); zs = ZSa
                for el, a in off.items(): diag.append({"model": tag, "element": el, "offset_meV_atom": round(a, 2), **{k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()}})
            else: ft = split(e); zs = ZSn
            for f in ft:
                D = abs(ft[f][2]) - abs(zs[f][2]); I = abs(zs[f][0]) - abs(ft[f][0]); L = zs[f][3] - ft[f][3]
                nat = abs(ZSn[f][2]) - abs(split(e)[f][2])  # native D_r for the invariance check
                assert abs((-D) - nat) < 1e-6, (f, D, nat)
                perrx.setdefault(f, []).append((D, I, L))
        lost = [f for f, v in perrx.items() if sum(d > 0 and i > 0 and l > 0 for d, i, l in v) >= 2]
        degr = [f for f, v in perrx.items() if sum(d > 0 for d, i, l in v) >= 2]
        eff.append({"budget": bud, "convention": mode, "n_degraded_ge2seeds": len(degr), "n_lost_cancellation": len(lost), "lost_cancellation": ";".join(lost)})
with open(OUT / "e0_offset_diagnostic.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(diag[0])); w.writeheader(); w.writerows(diag)
with open(OUT / "alignment_effect.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(eff[0])); w.writeheader(); w.writerows(eff)
for r in eff: print(r)
