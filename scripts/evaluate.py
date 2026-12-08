"""Evaluate a MACE model on the fixed test splits (batched, via mace.cli.eval_configs).

Writes <out>/frames.csv (one row per frame) and <out>/metrics.json. Metrics per split and
per composition:
  * energy_mae_raw         |E_pred - E_dft| / N   (meV/atom). Sensitive to per-element
                           reference differences (e.g. K_pv here vs K_sv in MPtrj).
  * energy_mae_centered    same residual minus the composition's mean residual within the
                           split (meV/atom). Removes any per-element constant offset; measures
                           the shape of the potential-energy surface. Needs >=2 frames.
  * force_mae / force_rmse (eV/A per component), only on frames with max DFT |F| > FMIN,
                           because cubic 5-atom cells have exactly zero forces by symmetry.
  * force_rel              RMS|dF| / RMS|F_dft| on the same frames (comparable across splits).
No parameter is fitted on test data.

Usage:
  python scripts/evaluate.py --model ~/.cache/mace/macemp0b3mediummodel --out results/zeroshot
"""
import argparse, csv, json, subprocess, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/splits"
FMIN = 1e-3  # eV/A


def run_eval(model, xyz, out_xyz, device):
    subprocess.run([sys.executable, "-W", "ignore", "-m", "mace.cli.eval_configs",
                    f"--configs={xyz}", f"--model={model}", f"--output={out_xyz}",
                    f"--device={device}", "--batch_size=16", "--default_dtype=float64"],
                   check=True, capture_output=True)
    return read(out_xyz, ":")


def summarize(rows):
    E = np.array([r["dE_raw"] for r in rows])
    by = defaultdict(list)
    for r in rows:
        by[r["comp"]].append(r)
    cen = []
    for rs in by.values():
        if len(rs) >= 2:
            m = np.mean([r["dE_raw"] for r in rs])
            cen += [r["dE_raw"] - m for r in rs]
    fr = [r for r in rows if r["Fmax_dft"] > FMIN]
    out = {"n_frames": len(rows), "n_force_frames": len(fr),
           "energy_mae_raw": float(np.abs(E).mean()),
           "energy_mae_centered": float(np.abs(cen).mean()) if cen else None}
    if fr:
        dF = np.concatenate([r["dF"] for r in fr]); Fd = np.concatenate([r["Fd"] for r in fr])
        out.update(force_mae=float(np.abs(dF).mean()), force_rmse=float(np.sqrt((dF ** 2).mean())),
                   force_rel=float(np.sqrt((dF ** 2).sum() / (Fd ** 2).sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--splits", default=str(SPLITS), help="directory with id_test.xyz and ood_test.xyz (LOFO: data/splits/lofo/<fold>)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    metrics = {"model": str(a.model), "FMIN": FMIN}
    with open(out / "frames.csv", "w", newline="") as fc:
        wr = csv.writer(fc)
        wr.writerow(["split", "comp", "run", "step", "natoms", "E_dft", "E_pred",
                     "dE_meV_atom", "F_mae", "Fmax_dft"])
        for split in ("id_test", "ood_test"):
            ats = run_eval(a.model, Path(a.splits) / f"{split}.xyz", out / f"{split}_pred.xyz", a.device)
            rows = []
            for at in ats:
                n = len(at)
                Fd = at.arrays["REF_forces"]; Fp = at.arrays["MACE_forces"]
                r = {"comp": at.info["comp"], "dE_raw": (at.info["MACE_energy"] - at.info["REF_energy"]) / n * 1000,
                     "dF": (Fp - Fd).ravel(), "Fd": Fd.ravel(),
                     "Fmax_dft": float(np.linalg.norm(Fd, axis=1).max())}
                rows.append(r)
                wr.writerow([split, r["comp"], at.info["run"], at.info["step"], n, at.info["REF_energy"],
                             at.info["MACE_energy"], r["dE_raw"], np.abs(r["dF"]).mean(), r["Fmax_dft"]])
            (out / f"{split}_pred.xyz").unlink()
            by = defaultdict(list)
            for r in rows:
                by[r["comp"]].append(r)
            metrics[split] = {**summarize(rows), "per_comp": {c: summarize(rs) for c, rs in sorted(by.items())}}
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
    for s in ("id_test", "ood_test"):
        m = metrics[s]
        print(f"{s:9s} n={m['n_frames']:5d} (F on {m['n_force_frames']})  "
              f"F_MAE={m.get('force_mae', float('nan'))*1000:6.1f} meV/A  F_rel={m.get('force_rel', float('nan')):.3f}  "
              f"E_raw={m['energy_mae_raw']:6.1f}  E_centered={m['energy_mae_centered']:6.1f} meV/atom")


if __name__ == "__main__":
    main()
