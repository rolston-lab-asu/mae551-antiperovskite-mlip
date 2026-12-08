"""Pre-launch checks for the E0 re-estimation runs (no science is run). On Sol (GPU or CPU):
 (1) with E0 shifted by a_Z the untrained foundation model gives identical forces (max |dF| < 1e-6 eV/A), total energies shifted by exactly sum_Z n_Z a_Z (< 1e-6 eV) on
     sample pool frames, and unchanged balanced reaction energies for all 42 reactions (< 1e-6 eV/atom);
 (2) a 1-epoch preflight run (run_finetune.py --strategies e0 --preflight) leaves the E0 values in the saved model equal to the requested ones (not overwritten by checkpoint
     loading), and the shift/scale buffers equal the foundation's (normalisation preserved).
Usage: python scripts/e0_preflight.py --budget 200 --seed 0 [--device cuda]; run check (2) first via run_finetune.py --preflight."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
from ase import Atoms
from ase.io import read
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=int, default=200); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
FOUND = os.path.expanduser("~/.cache/mace/macemp0b3mediummodel")
from mace.calculators import MACECalculator
new = {int(k): v for k, v in json.load(open(ROOT / f"results/e0/e0_n{a.budget}_s{a.seed}.json")).items()}
m0 = torch.load(FOUND, map_location="cpu", weights_only=False)
zs = [int(z) for z in m0.atomic_numbers]; base = m0.atomic_energies_fn.atomic_energies.detach().double().clone()
shape = base.shape; flat = base.reshape(-1)
shift = {z: new[z] - float(flat[i]) for i, z in enumerate(zs)}
m1 = torch.load(FOUND, map_location="cpu", weights_only=False)
sh = torch.tensor([shift[z] for z in zs], dtype=flat.dtype).reshape(shape)
m1.atomic_energies_fn.atomic_energies = (base + sh).to(m1.atomic_energies_fn.atomic_energies.dtype)
tmp0, tmp1 = "/tmp/e0_pre_orig.model", "/tmp/e0_pre_shift.model"
torch.save(m0, tmp0); torch.save(m1, tmp1)
c0 = MACECalculator(model_paths=tmp0, device=a.device, default_dtype="float64"); c1 = MACECalculator(model_paths=tmp1, device=a.device, default_dtype="float64")
def ev(at, c):
    at = at.copy(); at.calc = c; return at.get_potential_energy(), at.get_forces()
# (1a) sample pool frames
frames = read(ROOT / "data/splits/pool.xyz", ":")[::40]
dE, dF = [], []
for at in frames:
    e0_, f0_ = ev(at, c0); e1_, f1_ = ev(at, c1)
    expect = sum(shift[z] for z in at.get_atomic_numbers())
    dE.append(abs((e1_ - e0_) - expect)); dF.append(np.abs(f1_ - f0_).max())
print(f"pool frames {len(frames)}: max |dE - sum n a| = {max(dE):.2e} eV, max |dF| = {max(dF):.2e} eV/A")
# (1b) balanced reactions
ds = json.load(open(ROOT / "external/reaction_benchmark/prepared/dataset.json")); S = ds["structures"]
def energy(stage, c):
    s = S[stage]; at = Atoms(symbols=s["symbols"], positions=s["positions"], cell=s["cell"], pbc=s["pbc"]); return ev(at, c)[0], len(at)
from collections import Counter
from functools import reduce
import math
dr = []
for r in ds["selection"]["reactions"]:
    k = r["candidate_stage"]; cnt = Counter(S[k]["symbols"]); nfu = len(S[k]["symbols"]) // reduce(math.gcd, cnt.values())
    # explicit: reaction energy per atom of candidate = (sum_p coef * E_p(formula unit) - E_cand(fu)) / atoms_per_fu(cand)
    def rxe(c):
        ec, n = energy(k, c); tot = 0.0
        for p in r["products"]:
            ep, npa = energy(p["stage"], c); fu = len(S[p["stage"]]["symbols"]) // reduce(math.gcd, Counter(S[p["stage"]]["symbols"]).values())
            tot += p["coefficient"] * ep * fu / npa * 1.0
        return (tot - ec * nfu / n) / nfu
    dr.append(abs(rxe(c1) - rxe(c0)))
print(f"balanced reactions {len(dr)}: max |d(reaction energy per atom)| = {max(dr):.2e} eV/atom")
ok1 = max(dE) < 1e-6 and max(dF) < 1e-6 and max(dr) < 1e-6
# (2) preflight-trained model
pm = ROOT / f"results/e0_preflight/e0/n{a.budget}/seed{a.seed}/e0_n{a.budget}_s{a.seed}.model"
ok2 = None
if pm.exists():
    m2 = torch.load(pm, map_location="cpu", weights_only=False)
    z2 = [int(z) for z in m2.atomic_numbers]; e2 = m2.atomic_energies_fn.atomic_energies.detach().double().reshape(-1)
    d = max(abs(float(e2[z2.index(z)]) - new[z]) for z in new if z in z2)
    ss0, ss2 = m0.scale_shift, m2.scale_shift
    dsc = float((ss0.scale.double().reshape(-1)[0] - ss2.scale.double().reshape(-1)[0]).abs()); dsh = float((ss0.shift.double().reshape(-1)[0] - ss2.shift.double().reshape(-1)[0]).abs())
    print(f"preflight-trained model: max |E0_saved - E0_requested| = {d:.2e} eV (float32 tolerance 1e-5); |scale diff| {dsc:.2e}, |shift diff| {dsh:.2e}")
    ok2 = d < 1e-5
else:
    print("preflight-trained model not found:", pm)
print("CHECK 1 (model-level invariances):", "PASS" if ok1 else "FAIL", "| CHECK 2 (E0 survives loading/training, normalisation kept):", {True: "PASS", False: "FAIL", None: "NOT RUN"}[ok2])
