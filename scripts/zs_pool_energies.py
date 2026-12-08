"""Zero-shot (pretrained MACE-MP-0b3-medium) energies of every frame in the course pool (data/splits/pool.xyz, 3,632 frames), for the E0 re-estimation
diagnostic. Energies only are used downstream; training/valid membership per budget and seed comes from data/splits/seed*/n*/{train,valid}.xyz.
Writes results/zeroshot_pool/pool_zs.csv (run, step, comp, natoms, E_dft, E_pred; HAS DFT energies: local only). Run on Sol (GPU):
  MAE551_ZEROSHOT=$HOME/.cache/mace/macemp0b3mediummodel python scripts/zs_pool_energies.py --device cuda"""
import argparse, csv, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import run_eval  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
out = ROOT / "results/zeroshot_pool"; out.mkdir(parents=True, exist_ok=True)
frames = run_eval(os.environ["MAE551_ZEROSHOT"], ROOT / "data/splits/pool.xyz", out / "pool_zs.xyz", a.device)
assert len(frames) == 3632, len(frames)
with open(out / "pool_zs.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["run", "step", "comp", "natoms", "E_dft", "E_pred"])
    for at in frames:
        w.writerow([at.info["run"], at.info["step"], at.info.get("comp", ""), len(at), at.info["REF_energy"], at.info["MACE_energy"]])
print("wrote", len(frames))
