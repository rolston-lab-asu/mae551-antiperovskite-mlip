"""Turn data/frames.jsonl into MACE-ready extxyz splits.

Partition rules (fixed before any fine-tuning; the SCN family was added to the held-out set
after the zero-shot evaluation, see HELDOUT_FORMULAS):
  * Excluded: PREC=Normal AIMD runs (settings differ from the PREC=Accurate production set).
  * Held-out compositions ("ood_test"): every frame of any formula in HELDOUT_FORMULAS.
    Grouping is by reduced formula, so a reference compound (e.g. KBr) is never split
    across partitions even when it was computed in several directories.
  * Remaining ("seen") compositions, per run: relaxation trajectories are split in time.
    First 70% of steps -> train pool, next 10% dropped as a decorrelation gap,
    last 20% -> id_test. Every static (NSW=0) goes to id_test, because a static is
    near-identical to the final relax step. Runs with < 5 frames go wholly to train pool
    (too short to split in time; reported in the summary).
  * Training budgets: nested, composition-stratified subsets of the train pool
    (round-robin over formulas, random order within each formula), per seed.
  * Validation for early stopping: 10% of each budget subset, drawn from inside it.

Energies: e_free (free energy TOTEN), which is the energy consistent with VASP forces.
Stress: converted from kBar to eV/A^3 with ASE sign convention.
"""
import argparse, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write
from ase.units import GPa

ROOT = Path(__file__).resolve().parents[1]

# Held-out composition families. Chosen to test transfer to (a) a new A-site cation
# family with an existing anion chemistry (Li3OX), (b) a new mixed-anion hydroxide
# family on a different A site (K2OH-X), and (c) heavier chalcogen B sites (Se, Te).
HELDOUT_FORMULAS = {
    "Li3OCl", "Li3OBr", "Li3OI",
    "K2OHCl", "K2OHBr", "K2OHI",
    "Na3SeCl", "Na3SeBr", "Na3SeI", "Na3TeCl", "Na3TeBr", "Na3TeI",
    # SCN-containing antiperovskites in all three frameworks (Na3O, Na3S, Na2OH).
    # Added 2026-11-12 AFTER the zero-shot evaluation and BEFORE any fine-tuning:
    # chosen as the molecular anion where the pretrained model's forces are worst.
    # NaSCN (binary reference) stays in training, consistent with the rule above.
    "Na3OSCN", "Na3S2CN", "Na2OSHCN",
}
BUDGETS = [25, 50, 100, 200, 400, 800, 1600]
SEEDS = [0, 1, 2]


def reduced_label(species):
    """Hand-readable reduced formula, e.g. Na2OHCl. Used only for grouping."""
    c = Counter(species)
    from math import gcd
    from functools import reduce
    g = reduce(gcd, c.values())
    c = {k: v // g for k, v in c.items()}
    order = ["Li", "Na", "K", "O", "S", "Se", "Te", "H", "B", "C", "N", "F", "Cl", "Br", "I"]
    s = "".join(f"{el}{c[el] if c[el] > 1 else ''}" for el in order if el in c)
    # Na2OHX / K2OHX: written as A2O H X by the order above already (e.g. Na2OHCl)
    return s


def to_atoms(fr):
    cell = np.array(fr["cell"])
    at = Atoms(fr["species"], scaled_positions=np.array(fr["frac"]), cell=cell, pbc=True)
    at.info["REF_energy"] = fr["e_free"]
    at.info["e_sigma0"] = fr["e_sigma0"]
    at.arrays["REF_forces"] = np.array(fr["forces"])
    if fr["stress_kbar"] is not None:
        s = -np.array(fr["stress_kbar"]) * 0.1 * GPa  # kBar -> eV/A^3, ASE sign
        at.info["REF_stress"] = s
    at.info["config_type"] = "Default"
    at.info["run"] = fr["run"]; at.info["step"] = fr["step"]
    at.info["comp"] = reduced_label(fr["species"])
    return at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=str(ROOT / "data/frames.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/splits"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    by_run = defaultdict(list)
    for line in open(a.frames):
        fr = json.loads(line)
        if "aimd" in fr["run"]:
            continue
        by_run[fr["run"]].append(fr)

    pool, id_test, ood_test, gap = [], [], [], 0
    short_runs = []
    for run, frs in sorted(by_run.items()):
        frs.sort(key=lambda f: f["step"])
        ats = [to_atoms(f) for f in frs]
        if ats[0].info["comp"] in HELDOUT_FORMULAS:
            ood_test += ats; continue
        if len(ats) == 1:            # static
            id_test += ats; continue
        n = len(ats)
        if n < 5:
            pool += ats; short_runs.append(run); continue
        i70, i80 = int(round(0.7 * n)), int(round(0.8 * n))
        pool += ats[:i70]; gap += i80 - i70; id_test += ats[i80:]

    missing = HELDOUT_FORMULAS - {a.info["comp"] for a in ood_test}
    assert not missing, f"held-out formulas not found in data: {missing}"
    seen = {a.info["comp"] for a in pool}
    assert not seen & HELDOUT_FORMULAS

    write(out / "pool.xyz", pool); write(out / "id_test.xyz", id_test); write(out / "ood_test.xyz", ood_test)

    summary = {"pool": len(pool), "id_test": len(id_test), "ood_test": len(ood_test), "gap_dropped": gap,
               "short_runs_to_pool": short_runs, "pool_compositions": sorted(seen),
               "ood_compositions": sorted({a.info["comp"] for a in ood_test}), "budgets": {}}

    budgets = [b for b in BUDGETS if b <= len(pool)] + ([len(pool)] if len(pool) not in BUDGETS else [])
    for seed in SEEDS:
        rng = random.Random(seed)
        groups = defaultdict(list)
        for i, at in enumerate(pool):
            groups[at.info["comp"]].append(i)
        for g in groups.values():
            rng.shuffle(g)
        comps = sorted(groups); rng.shuffle(comps)
        order = []
        while any(groups.values()):          # round-robin -> nested, stratified
            for c in comps:
                if groups[c]:
                    order.append(groups[c].pop())
        for b in budgets:
            idx = order[:b]
            sub = [pool[i] for i in idx]
            r2 = random.Random(1000 + seed); perm = list(range(len(sub))); r2.shuffle(perm)
            nval = max(5, len(sub) // 10)
            val = [sub[i] for i in perm[:nval]]; tr = [sub[i] for i in perm[nval:]]
            d = out / f"seed{seed}" / f"n{b}"; d.mkdir(parents=True, exist_ok=True)
            write(d / "train.xyz", tr); write(d / "valid.xyz", val)
            summary["budgets"].setdefault(str(b), {})[f"seed{seed}"] = {
                "train": len(tr), "valid": len(val),
                "n_compositions": len({a.info['comp'] for a in sub})}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "budgets"}, indent=1))
    print("budgets:", list(summary["budgets"]))


if __name__ == "__main__":
    main()
