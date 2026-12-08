"""E0 control (Exp 9) analysis: full fine-tune with re-estimated E0 vs full fine-tune with retained foundation E0.
Reads existing outputs only. Prints per-seed + mean table. Usage: python scripts/e0_analysis.py"""
import csv, json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
R = Path(__file__).resolve().parents[1]
HELD = {"Li3OCl","Li3OBr","Li3OI","K2OHCl","K2OHBr","K2OHI","Na3SeCl","Na3SeBr","Na3SeI","Na3TeCl","Na3TeBr","Na3TeI","Na3OSCN","Na3S2CN","Na2OSHCN"}
ALIAS = {"Na3O(SCN)":"Na3OSCN","Na3S(SCN)":"Na3S2CN","Na2OH(SCN)":"Na2OSHCN"}
def one(strat, bud, sd):
    tag = f"{strat}_n{bud}_s{sd}"
    d = R/f"results/finetune/{strat}/n{bud}/seed{sd}"
    m = json.load(open(d/"eval/metrics.json"))
    rx = list(csv.DictReader(open(R/"results/reactions"/tag/"reactions.csv")))
    ho = [r for r in rx if ALIAS.get(r["formula"], r["formula"]) in HELD]
    dE = {r["formula"]: float(r["mace_decomp_meV_per_atom"]) for r in rx}
    li3 = [r for r in rx if r["formula"].startswith("Li3O") and r["formula"] in ("Li3OCl","Li3OBr","Li3OI")]
    return {"F_seen": 1000*m["id_test"]["force_mae"],
            "rx_all": st.mean(abs(float(r["error_meV_per_atom"])) for r in rx),
            "rx_held": st.mean(abs(float(r["error_meV_per_atom"])) for r in ho),
            "flips_all": sum(r["same_reaction_sign"]!="True" for r in rx),
            "flips_held": sum(r["same_reaction_sign"]!="True" for r in ho),
            "Li3OCl": dE["Li3OCl"], "Li3OBr": dE["Li3OBr"],
            "Li3OCl_ok": next(r for r in rx if r["formula"]=="Li3OCl")["same_reaction_sign"]=="True",
            "Li3OBr_ok": next(r for r in rx if r["formula"]=="Li3OBr")["same_reaction_sign"]=="True",
            "aimd_F": 1000*json.load(open(R/f"results/aimd/{tag}.json"))["force_mae"]}
keys = ["F_seen","rx_all","rx_held","flips_all","flips_held","Li3OCl","Li3OBr","aimd_F"]
for bud in (200, 3632):
    print(f"\n=== budget {bud} ===")
    for strat in ("full","e0"):
        rows = [one(strat,bud,s) for s in (0,1,2)]
        print(strat)
        for s,r in enumerate(rows):
            print(f"  seed{s}: " + "  ".join(f"{k}={r[k]:.1f}" for k in keys) + f"  Li3OCl_signOK={r['Li3OCl_ok']} Li3OBr_signOK={r['Li3OBr_ok']}")
        print("  mean : " + "  ".join(f"{k}={st.mean(r[k] for r in rows):.1f}" for k in keys))
