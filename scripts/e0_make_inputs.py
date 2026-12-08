"""Build the per-run E0 files for strategy "e0": E0_new[z] = E0_foundation[z] + a_Z for the 15 training elements (a_Z from results/figures/report/e0_train_offsets.csv,
fitted on the run's own training frames against zero-shot predictions, per-atom normalised); the other 74 foundation elements keep their foundation E0.
Writes results/e0/e0_n<budget>_s<seed>.json ({atomic number: E0 in eV}, all 89 elements) and results/e0/E0_summary.json. Run on Sol (loads the pretrained model).
Usage: python scripts/e0_make_inputs.py"""
import csv, json, os
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[1]
Z = {"H": 1, "Li": 3, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Na": 11, "S": 16, "Cl": 17, "K": 19, "Se": 34, "Br": 35, "Te": 52, "I": 53}
model = torch.load(os.path.expanduser("~/.cache/mace/macemp0b3mediummodel"), map_location="cpu", weights_only=False)
zs = [int(z) for z in model.atomic_numbers]; e0 = model.atomic_energies_fn.atomic_energies.detach().double().squeeze()
if e0.ndim == 2: e0 = e0[0]
assert len(zs) == len(e0) == 89
base = {z: float(v) for z, v in zip(zs, e0)}
out = R / "results/e0"; out.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(R / "results/figures/report/e0_train_offsets.csv"))); summ = {}
for bud in (200, 3632):
    for s in range(3):
        d = dict(base)
        for r in rows:
            if int(r["budget"]) == bud and int(r["seed"]) == s:
                z = Z[r["element"]]; assert abs(base[z] - float(r["E0_foundation_eV"])) < 1e-4, (r["element"], base[z], r["E0_foundation_eV"])
                d[z] = base[z] + float(r["a_eV_per_atom"])
        json.dump({str(z): v for z, v in d.items()}, open(out / f"e0_n{bud}_s{s}.json", "w"), indent=0)
        summ[f"n{bud}_s{s}"] = {str(z): round(d[z] - base[z], 5) for z in d if d[z] != base[z]}
json.dump(summ, open(out / "E0_summary.json", "w"), indent=1)
print("wrote 6 files; shifted elements per run:", {k: len(v) for k, v in summ.items()})
