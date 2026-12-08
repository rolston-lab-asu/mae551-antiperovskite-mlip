"""Decomposition-reaction scores of zero-shot foundation models on the paper's 42 reactions (30 seen, 12 held-out).

Inputs: results/foundation_reactions/<model>.csv (one per model, same columns as results/reactions/*/reactions.csv; MACE-MP-0b3 is the
paper's zero-shot file, the others come from Sol single-point runs on the same prepared DFT structures, job 3127180 and the earlier
mlip_quick runs). Output: results/foundation_reactions_scores.json and a printed table. Local pandas only.
Usage: python scripts/score_foundation_reactions.py     (use the project venv: needs ase via make_splits)
"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_splits import HELDOUT_FORMULAS  # noqa: E402
ALIAS = {"Na3O(SCN)": "Na3OSCN", "Na3S(SCN)": "Na3S2CN", "Na2OH(SCN)": "Na2OSHCN"}

out = {}
for f in sorted((ROOT / "results/foundation_reactions").glob("*.csv")):
    d = pd.read_csv(f)
    d["held"] = d.formula.map(lambda x: ALIAS.get(x, x) in HELDOUT_FORMULAS)
    d["ae"] = d.error_meV_per_atom.abs(); d["ok"] = d.same_reaction_sign.astype(str) == "True"
    r = {}
    for name, g in (("seen", d[~d.held]), ("heldout", d[d.held]), ("all", d)):
        r[name] = {"n": len(g), "mae": float(g.ae.mean()), "flips": int((~g.ok).sum()), "flipped": g[~g.ok].formula.tolist()}
    out[f.stem] = r
    print(f"{f.stem:28s} seen {r['seen']['mae']:5.1f} ({r['seen']['flips']} flips)  held-out {r['heldout']['mae']:5.1f} ({r['heldout']['flips']})  all {r['all']['mae']:5.1f}")
json.dump(out, open(ROOT / "results/foundation_reactions_scores.json", "w"), indent=1)
