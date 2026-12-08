"""Experiment 4: short Na3OCl MD (800 K stability; 464 K structure vs AIMD) with zero-shot and fine-tuned models (stability + structure).

Same 40-atom cell and volume as the 800 K AIMD; start from the first frame of the continuation run.
NOTE: the 'aimd_800K' runs were started at 800 K but had no thermostat (no SMASS -> NVE);
the continuation run averages 464 K. Use --temp 464 --outdir results/md_464K for the RDF comparison.
Per model: Langevin NVT at --temp (1 fs, 2 ps equilibration + 10 ps production, frames every 10 fs), then
5 ps NVE from the final NVT state. Reported, with flags fixed before any trajectory was seen:
  * stable: no frame with min interatomic distance < 1.0 A, max |F| > 20 eV/A, or T > 3000 K
  * NVE drift: slope of total energy vs time (meV/atom/ps), float64 models
  * RDF Na-O, Na-Cl, Na-Na (r < L/2) vs the AIMD continuation run, scored by integral |g_MD - g_AIMD| dr
No transport claim: a 40-atom stoichiometric cell for 10 ps does not measure ion conduction.
AIMD labels are PREC=Normal, Gamma-only, so the AIMD RDF is an approximate target.

Usage: python scripts/md_test.py --device cuda [--tags zeroshot full_n200_s0 ...] [--steps-scale 1.0]
  -> results/md/<tag>.json, results/md/rdf_<tag>.npz, results/md/summary.csv
"""
import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np
from ase import units
from ase.constraints import FixCom
from ase.io import read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results/md"
AIMD_RUN = "aimd_na3ocl_800K_continue1"
PAIRS = [("Na", "O"), ("Na", "Cl"), ("Na", "Na")]
DR = 0.05
DEFAULT_TAGS = ["zeroshot", "full_n200_s0", "full_n3632_s0", "full_n3632_s1", "full_n3632_s2",
                "frozen5_n3632_s0"]


def model_paths():
    from eval_reactions import models  # zero-shot path from MAE551_ZEROSHOT; skips *_compiled.model
    return dict(models())


def rdf_accumulate(frames, L):
    """g(r) for PAIRS in a cubic cell of side L, minimum image, r < L/2."""
    edges = np.arange(0, L / 2 + 1e-9, DR)
    r = 0.5 * (edges[1:] + edges[:-1])
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    out = {}
    sym = np.array(frames[0].get_chemical_symbols())
    V = L ** 3
    for a, b in PAIRS:
        ia, ib = np.where(sym == a)[0], np.where(sym == b)[0]
        h = np.zeros(len(r))
        for at in frames:
            p = at.get_positions()
            d = p[ia][:, None, :] - p[ib][None, :, :]
            d -= L * np.round(d / L)
            dist = np.linalg.norm(d, axis=-1)
            if a == b:
                dist = dist[np.triu_indices(len(ia), 1)]
                norm = len(ia) * (len(ia) - 1) / 2 / V
            else:
                dist = dist.ravel()
                norm = len(ia) * len(ib) / V
            h += np.histogram(dist, edges)[0] / (norm * shell)
        out[f"{a}-{b}"] = h / len(frames)
    return r, out


def min_dist(at, L):
    p = at.get_positions()
    d = p[:, None, :] - p[None, :, :]
    d -= L * np.round(d / L)
    dist = np.linalg.norm(d, axis=-1)
    return dist[np.triu_indices(len(at), 1)].min()


def run_md(atoms, calc, L, scale, seed, T0=800.0):
    atoms = atoms.copy()
    atoms.calc = calc
    atoms.set_constraint(FixCom())
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=T0, rng=rng)
    Stationary(atoms)
    n = len(atoms)
    n_eq, n_prod, n_nve, every = int(2000 * scale), int(10000 * scale), int(5000 * scale), 10
    rec = {"T": [], "dmin": [], "fmax": []}
    frames, etot = [], []
    bad = None

    def check(step, stage):
        nonlocal bad
        T = atoms.get_temperature()
        dm = min_dist(atoms, L)
        fm = float(np.abs(atoms.get_forces()).max())
        rec["T"].append(T); rec["dmin"].append(dm); rec["fmax"].append(fm)
        if bad is None and (dm < 1.0 or fm > 20 or T > 3000):
            bad = {"stage": stage, "step": step, "T": T, "dmin": dm, "fmax": fm}

    dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=T0, friction=0.01 / units.fs, fixcm=False, rng=rng)
    for i in range(0, n_eq, every):
        dyn.run(every)
        check(i + every, "nvt_eq")
        if bad: break
    if not bad:
        for i in range(0, n_prod, every):
            dyn.run(every)
            check(n_eq + i + every, "nvt_prod")
            frames.append(atoms.copy())
            if bad: break
    if not bad:
        nve = VelocityVerlet(atoms, 1.0 * units.fs)
        for i in range(0, n_nve, every):
            nve.run(every)
            check(i + every, "nve")
            etot.append(atoms.get_potential_energy() + atoms.get_kinetic_energy())
            if bad: break
    res = {"n_atoms": n, "L": L, "steps": {"nvt_eq": n_eq, "nvt_prod": n_prod, "nve": n_nve},
           "stable": bad is None, "first_violation": bad,
           "T_target": T0, "T_prod_mean": float(np.mean(rec["T"][n_eq // every:n_eq // every + n_prod // every])) if not bad else None,
           "dmin_overall": float(np.min(rec["dmin"])), "fmax_overall": float(np.max(rec["fmax"]))}
    if not bad and len(etot) > 10:
        t_ps = np.arange(1, len(etot) + 1) * every / 1000
        e = np.array(etot) / n * 1000
        res["nve_drift_meV_atom_ps"] = float(np.polyfit(t_ps, e, 1)[0])
        res["nve_std_meV_atom"] = float(np.std(e - np.polyval(np.polyfit(t_ps, e, 1), t_ps)))
        res["nve_T_mean"] = float(np.mean(rec["T"][-len(etot):]))
    return res, frames


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)
    ap.add_argument("--steps-scale", type=float, default=1.0, help="<1 for a smoke test")
    ap.add_argument("--aimd", default=str(ROOT / "data/splits/aimd_800K_stride10.xyz"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=800.0, help="NVT target (K)")
    ap.add_argument("--outdir", default=str(OUT))
    a = ap.parse_args()
    from mace.calculators import MACECalculator

    OUT = Path(a.outdir)
    OUT.mkdir(parents=True, exist_ok=True)
    aimd = [x for x in read(a.aimd, ":") if AIMD_RUN in x.info.get("run", "")]
    L = float(aimd[0].cell[0, 0])
    assert np.allclose(aimd[0].cell, np.eye(3) * L), "expected a cubic AIMD cell"
    r, g_ref = rdf_accumulate(aimd, L)
    np.savez(OUT / "rdf_aimd.npz", r=r, **g_ref)
    print(f"AIMD reference: {len(aimd)} frames of {AIMD_RUN}, L = {L:.3f} A")

    paths = model_paths()
    rows = []
    for tag in a.tags:
        res_f = OUT / f"{tag}.json"
        if a.steps_scale == 1.0 and res_f.exists():
            res = json.load(open(res_f))
        else:
            t0 = time.time()
            calc = MACECalculator(model_paths=str(paths[tag]), device=a.device, default_dtype="float64")
            res, frames = run_md(aimd[0], calc, L, a.steps_scale, a.seed, a.temp)
            res["model"], res["wall_min"] = str(paths[tag]), (time.time() - t0) / 60
            if frames:
                _, g = rdf_accumulate(frames, L)
                np.savez(OUT / f"rdf_{tag}.npz", r=r, **g)
                res["rdf_L1"] = {k: float(np.sum(np.abs(g[k] - g_ref[k])) * DR) for k in g}
                res["rdf_first_peak_A"] = {k: float(r[np.argmax(g[k])]) for k in g}
            res["rdf_first_peak_A_aimd"] = {k: float(r[np.argmax(g_ref[k])]) for k in g_ref}
            if a.steps_scale == 1.0:
                json.dump(res, open(res_f, "w"), indent=1)
        print(tag, json.dumps({k: res.get(k) for k in ("stable", "T_prod_mean", "nve_drift_meV_atom_ps",
                                                         "rdf_L1", "wall_min")}))
        rows.append([tag, res["stable"], res.get("T_prod_mean"), res.get("nve_drift_meV_atom_ps"),
                     res.get("nve_std_meV_atom"), res["dmin_overall"], res["fmax_overall"]]
                    + [res.get("rdf_L1", {}).get(f"{p}-{q}") for p, q in PAIRS])
    if a.steps_scale == 1.0:
        with open(OUT / "summary.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["tag", "stable", "T_prod_mean_K", "nve_drift_meV_atom_ps", "nve_std_meV_atom",
                        "dmin_A", "fmax_eV_A"] + [f"rdf_L1_{p}-{q}" for p, q in PAIRS])
            w.writerows(rows)


if __name__ == "__main__":
    main()
