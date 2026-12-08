"""Experiment 3: Na3OCl AIMD frames (runs named 800K: started at 800 K, no thermostat (no SMASS), ~460 K mean) as a separate force test (seen composition, unseen thermal state).

The three AIMD runs (10,500 frames, 40-atom cell) were excluded from training and from every split
because they use PREC=Normal and a Gamma-only k-mesh. Their labels are therefore lower-fidelity than
the production set: absolute errors mix model error with label differences, but zero-shot vs.
fine-tuned comparisons on the same labels are fair. Every STRIDE-th frame is used to reduce
correlation between consecutive MD steps. No parameter is fitted on these frames.

Usage: python scripts/eval_aimd.py [--stride 10] [--device cuda]
  -> data/splits/aimd_800K.xyz, results/aimd/<tag>.json, results/aimd/summary.csv
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np
from ase.io import write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_splits import to_atoms  # noqa: E402
from evaluate import run_eval  # noqa: E402
from eval_reactions import models  # noqa: E402

OUT = ROOT / "results/aimd"


def build(stride):
    xyz = ROOT / f"data/splits/aimd_800K_stride{stride}.xyz"
    if not xyz.exists():
        frs = [json.loads(l) for l in open(ROOT / "data/frames.jsonl") if 'aimd' in l[:150]]
        frs = [f for f in frs if "aimd" in f["run"]]
        frs.sort(key=lambda f: (f["run"], f["step"]))
        ats = [to_atoms(f) for i, f in enumerate(frs) if f["step"] % stride == 0]
        write(xyz, ats)
        print(f"{len(frs)} AIMD frames -> {len(ats)} (stride {stride})")
    return xyz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    xyz = build(a.stride)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, model in models():
        res = OUT / f"{tag}.json"
        if not res.exists():
            ats = run_eval(model, xyz, OUT / f"{tag}_pred.xyz", a.device)
            dF = np.concatenate([(x.arrays["MACE_forces"] - x.arrays["REF_forces"]).ravel() for x in ats])
            Fd = np.concatenate([x.arrays["REF_forces"].ravel() for x in ats])
            dE = np.array([(x.info["MACE_energy"] - x.info["REF_energy"]) / len(x) * 1000 for x in ats])
            json.dump({"model": str(model), "n_frames": len(ats),
                       "force_mae": float(np.abs(dF).mean()), "force_rmse": float(np.sqrt((dF ** 2).mean())),
                       "force_rel": float(np.sqrt((dF ** 2).sum() / (Fd ** 2).sum())),
                       "energy_mae_centered": float(np.abs(dE - dE.mean()).mean())}, open(res, "w"), indent=1)
            (OUT / f"{tag}_pred.xyz").unlink()
        m = json.load(open(res))
        strat, budget, seed = ("zeroshot", 0, -1) if tag == "zeroshot" else \
            (tag.rsplit("_n", 1)[0], int(tag.split("_n")[1].split("_")[0]), int(tag.rsplit("_s", 1)[1]))
        rows.append({"strategy": strat, "budget": budget, "seed": seed, "n_frames": m["n_frames"],
                     "force_mae_meV_A": m["force_mae"] * 1000, "force_rel": m["force_rel"],
                     "energy_mae_centered_meV_atom": m["energy_mae_centered"]})
        print(tag, f"F MAE {m['force_mae']*1000:.1f} meV/A  rel {m['force_rel']:.3f}  "
                   f"Ecen {m['energy_mae_centered']:.2f} meV/atom", flush=True)
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
