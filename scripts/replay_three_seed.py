"""Three-seed replay integration (Exp 6/7, seeds 0-2). Reads only existing outputs; runs no model.
1. Regenerates results/reactions/summary.csv from every results/reactions/<tag>/reactions.csv (same rule as eval_reactions.py).
   Run directories under results/INVALID_* are not in results/reactions and never enter.
2. Checks coverage (3 seeds x 2 budgets x {full, uni, replay}), duplicate tags, and identical evaluation masks (frame counts,
   held-out matched-frame counts, reaction sets) across all runs.
3. Writes results/figures/report/replay3_perseed.csv and replay3_summary.csv (mean and min-max over seeds) and
   report/paper/tables/replay3.tex. No DFT energies are written (only model-predicted Li3OCl/Li3OBr decomposition energies).
Usage: python scripts/replay_three_seed.py"""
import csv, json, glob, statistics as st
from collections import defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[1]
HELD = {"Li3OCl", "Li3OBr", "Li3OI", "K2OHCl", "K2OHBr", "K2OHI", "Na3SeCl", "Na3SeBr", "Na3SeI", "Na3TeCl", "Na3TeBr", "Na3TeI",
        "Na3OSCN", "Na3S2CN", "Na2OSHCN"}  # = make_splits.HELDOUT_FORMULAS
ALIAS = {"Na3O(SCN)": "Na3OSCN", "Na3S(SCN)": "Na3S2CN", "Na2OH(SCN)": "Na2OSHCN"}
QC = ("all_scf_endpoints_pass", "all_normal_footers", "all_forces_below_0p01")
FMIN = 1e-3
def parse(tag):
    return ("zeroshot", 0, -1) if tag == "zeroshot" else (tag.rsplit("_n", 1)[0], int(tag.split("_n")[1].split("_")[0]), int(tag.rsplit("_s", 1)[1]))
# ---- 1. reaction summary regenerated from per-run files
tags = ["zeroshot"] + sorted(Path(p).name for p in glob.glob(str(R / "results/reactions/*_n*_s[0-9]")))
assert len(tags) == len(set(tags))
srows, RX = [], {}
for tag in tags:
    rx = list(csv.DictReader(open(R / "results/reactions" / tag / "reactions.csv"))); RX[tag] = rx
    s, b, sd = parse(tag)
    for subset in ("all", "qc"):
        sel = [r for r in rx if subset == "all" or all(r[k] == "True" for k in QC)]
        for group in ("seen", "heldout"):
            g = [r for r in sel if (ALIAS.get(r["formula"], r["formula"]) in HELD) == (group == "heldout")]
            if g:
                srows.append({"strategy": s, "budget": b, "seed": sd, "subset": subset, "group": group, "n": len(g),
                              "mae": sum(abs(float(r["error_meV_per_atom"])) for r in g) / len(g),
                              "sign_agree": sum(r["same_reaction_sign"] == "True" for r in g) / len(g)})
with open(R / "results/reactions/summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(srows[0])); w.writeheader(); w.writerows(srows)
print("summary.csv rows", len(srows), "from", len(tags), "runs")
# ---- matched held-out frames (same rule as plot_report_figures.matched_ood)
def frames(tag_dir):
    by = defaultdict(list); ids = []
    for r in csv.DictReader(open(tag_dir / "eval/frames.csv")):
        if r["split"] == "ood_test":
            by[r["run"]].append({"step": int(r["step"]), "natoms": int(r["natoms"]), "F": float(r["F_mae"]), "Fm": float(r["Fmax_dft"])})
        if r["split"] == "id_test": ids.append((r["run"], r["step"]))
    keep = []
    for rs in by.values():
        rs.sort(key=lambda r: r["step"]); n = len(rs)
        if n == 1 or n >= 5: keep += rs[int(round(0.8 * n)):] if n >= 5 else rs
    fr = [r for r in keep if r["Fm"] > FMIN]
    return 1000 * sum(r["F"] * r["natoms"] for r in fr) / sum(r["natoms"] for r in fr), len(keep), len(ids)
# ---- 2/3. per-seed metrics for full / uni / replay
per, masks = [], set()
for strat in ("full", "uni", "replay"):
    for bud in (200, 3632):
        for sd in (0, 1, 2):
            tag, d = f"{strat}_n{bud}_s{sd}", R / f"results/finetune/{strat}/n{bud}/seed{sd}"
            m = json.load(open(d / "eval/metrics.json")); hf, nho, nid = frames(d)
            rx = RX[tag]; ho = [r for r in rx if ALIAS.get(r["formula"], r["formula"]) in HELD]; se = [r for r in rx if r not in ho]
            dE = {r["formula"]: float(r["mace_decomp_meV_per_atom"]) for r in rx}
            aimd = json.load(open(R / f"results/aimd/{tag}.json"))
            masks.add((m["id_test"]["n_frames"], m["id_test"]["n_force_frames"], nho, nid, len(rx), len(ho), aimd["n_frames"]))
            per.append({"strategy": strat, "budget": bud, "seed": sd, "F_seen": 1000 * m["id_test"]["force_mae"], "F_held": hf,
                        "rx_seen": st.mean(abs(float(r["error_meV_per_atom"])) for r in se), "rx_held": st.mean(abs(float(r["error_meV_per_atom"])) for r in ho),
                        "flips_all": sum(r["same_reaction_sign"] != "True" for r in rx), "flips_held": sum(r["same_reaction_sign"] != "True" for r in ho),
                        "Li3OCl": dE["Li3OCl"], "Li3OBr": dE["Li3OBr"], "aimd_F": 1000 * aimd["force_mae"]})
assert len(masks) == 1, masks
print("identical evaluation masks across all 18 runs:", masks)
out = R / "results/figures/report"
with open(out / "replay3_perseed.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in per])
keys = ["F_seen", "F_held", "rx_seen", "rx_held", "flips_all", "flips_held", "Li3OCl", "Li3OBr", "aimd_F"]
summ = []
for strat in ("full", "uni", "replay"):
    for bud in (200, 3632):
        g = [r for r in per if r["strategy"] == strat and r["budget"] == bud]
        row = {"strategy": strat, "budget": bud}
        for k in keys:
            v = [r[k] for r in g]; row[k + "_mean"] = round(st.mean(v), 2); row[k + "_min"] = round(min(v), 2); row[k + "_max"] = round(max(v), 2)
            if k.startswith("flips"): row[k + "_seeds"] = "/".join(str(int(x)) for x in v)
        summ.append(row)
with open(out / "replay3_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
NAME = {"full": "Full fine-tuning", "uni": "Single head, replay loss", "replay": "Multihead replay"}
def num(x, p=1):
    s = f"{x:.{p}f}"
    return f"$-${s[1:]}" if s.startswith("-") else s
def mm(r, k, p=1):
    return f"{num(r[k+'_mean'], p)} [{num(r[k+'_min'], p)}, {num(r[k+'_max'], p)}]"
L = ["\\begin{tabular}{llrrrrrrrrr}", "\\toprule",
     "Model & Frames & $F$ seen & $F$ held & Rx seen & Rx held & Flips (42) & Flips (12) & \\ce{Li3OCl} & \\ce{Li3OBr} & AIMD $F$ \\\\",
     "\\midrule"]
# zero-shot row: values from results/zeroshot_mp0b3_medium, reactions/zeroshot, aimd/zeroshot (as in the existing main table)
L.append("Zero-shot & 0 & 49.5 & 85.1 & 25.5 & 51.8 & 1 & 0 & $-5.3$ & $-12.6$ & 26.0 \\\\")
for r in summ:
    bud = str(r["budget"]).replace("3632", "3{,}632")
    L.append(f"{NAME[r['strategy']]} & {bud} & {mm(r,'F_seen')} & {mm(r,'F_held')} & {mm(r,'rx_seen')} & {mm(r,'rx_held')} & "
             f"{r['flips_all_seeds']} & {r['flips_held_seeds']} & {mm(r,'Li3OCl')} & {mm(r,'Li3OBr')} & {mm(r,'aimd_F')} \\\\")
L += ["\\bottomrule", "\\end{tabular}", "% generated by scripts/replay_three_seed.py; mean [min, max] over seeds 0-2"]
(R / "report/paper/tables/replay3.tex").write_text(chr(10).join(L) + chr(10), encoding="utf-8")
for r in summ: print(r["strategy"], r["budget"], {k: r[k] for k in r if k.endswith("_mean") or k.endswith("_seeds")})
