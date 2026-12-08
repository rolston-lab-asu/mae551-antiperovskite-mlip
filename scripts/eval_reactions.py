"""Experiment 2: balanced decomposition-reaction energies (42 reactions, 71 DFT statics).

Runs external/reaction_benchmark/compare.py (copied read-only from the research repo; see its
PROVENANCE.md) for the zero-shot model and every fine-tuned checkpoint found, then summarises
reaction-energy MAE, split by whether the candidate composition is seen or held out.
None of the 71 structures is in the training pool (checked 2026-11-27: 59 are id_test statics,
12 are ood_test statics). Skips models whose output folder already exists.

Usage: python scripts/eval_reactions.py [--device cuda]
  -> results/reactions/<tag>/{reactions,structures}.csv, results/reactions/summary.csv
"""
import argparse, csv, json, os, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_splits import HELDOUT_FORMULAS  # noqa: E402

BENCH = ROOT / "external/reaction_benchmark/compare.py"
OUT = ROOT / "results/reactions"
QC = ("all_scf_endpoints_pass", "all_normal_footers", "all_forces_below_0p01")
# reaction-table formulas -> split composition labels, where they differ
ALIAS = {"Na3O(SCN)": "Na3OSCN", "Na3S(SCN)": "Na3S2CN", "Na2OH(SCN)": "Na2OSHCN"}


def models(root=None):
    # MAE551_ZEROSHOT overrides the laptop cache path recorded in metrics.json (e.g. on Sol)
    zs = os.environ.get("MAE551_ZEROSHOT") or json.load(open(ROOT / "results/zeroshot_mp0b3_medium/metrics.json"))["model"]
    yield "zeroshot", Path(zs)
    for m in sorted((Path(root) if root else ROOT / "results/finetune").glob("*/n*/seed*/*.model")):
        if not m.name.endswith("_compiled.model"):
            yield m.stem, m  # e.g. full_n400_s0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--root", default=None, help="results root holding <strategy>/n*/seed*/ (LOFO: results/lofo/<fold>)")
    ap.add_argument("--out", default=None, help="output dir (LOFO: results/reactions_lofo/<fold>)")
    a = ap.parse_args()
    global OUT
    if a.out: OUT = Path(a.out)
    rows = []
    for tag, model in models(a.root):
        out = OUT / tag
        if not (out / "reactions.csv").exists():
            subprocess.run([sys.executable, "-W", "ignore", str(BENCH), "evaluate", "--model", str(model),
                            "--device", a.device, "--output", str(out)], check=True, capture_output=True)
        rx = list(csv.DictReader(open(out / "reactions.csv")))
        strat, budget, seed = ("zeroshot", 0, -1) if tag == "zeroshot" else \
            (tag.rsplit("_n", 1)[0], int(tag.split("_n")[1].split("_")[0]), int(tag.rsplit("_s", 1)[1]))
        for subset in ("all", "qc"):
            sel = [r for r in rx if subset == "all" or all(r[k] == "True" for k in QC)]
            for group in ("seen", "heldout"):
                g = [r for r in sel if (ALIAS.get(r["formula"], r["formula"]) in HELDOUT_FORMULAS) == (group == "heldout")]
                if not g:
                    continue
                err = np.array([float(r["error_meV_per_atom"]) for r in g])
                rows.append({"strategy": strat, "budget": budget, "seed": seed, "subset": subset, "group": group,
                             "n": len(g), "mae": float(np.abs(err).mean()),
                             "sign_agree": float(np.mean([r["same_reaction_sign"] == "True" for r in g]))})
        print(tag, "done", flush=True)
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
