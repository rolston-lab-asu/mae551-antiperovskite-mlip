"""Zero-shot predictions of other foundation models on the fixed test splits (Sol; no fine-tuning, nothing fitted).

Writes <out>/<model>/{id_test,ood_test}.xyz with REF_forces/REF_energy kept and the model's forces/energy stored as
MACE_forces/MACE_energy, the layout scripts/force_rescale_regime.py and evaluate.py already read. Score locally with
scripts/score_foundation_frames.py. Usage (grace312 venv for grace:*, mace312 venv for mace:*):
  python predict_foundation_frames.py OUT_DIR grace:GRACE-3L-OMAT-large-ft-AM grace:GRACE-2L-OMAT mace:/path/model
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1])
for spec in sys.argv[2:]:
    kind, name = spec.split(":", 1)
    if kind == "grace":
        from tensorpotential.calculator import grace_fm; calc = grace_fm(name); tag = name
    else:
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=name, device="cpu", default_dtype="float64"); tag = Path(name).stem
    for split in os.environ.get("SPLITS", "id_test,ood_test").split(","):  # e.g. SPLITS=aimd_800K_stride10 (Exp 3 frames)
        ats = read(ROOT / f"data/splits/{split}.xyz", ":"); res = []
        for i, a in enumerate(ats):
            b = a.copy(); b.info = dict(a.info); b.arrays["REF_forces"] = a.arrays["REF_forces"].copy(); b.calc = calc
            e = float(b.get_potential_energy()); f = np.array(b.get_forces()); assert np.isfinite(e) and np.isfinite(f).all()
            b.calc = None; b.arrays["MACE_forces"] = f; b.info["MACE_energy"] = e; res.append(b)
            if i % 200 == 0: print(tag, split, i, len(ats), flush=True)
        d = out / tag; d.mkdir(parents=True, exist_ok=True); write(d / f"{split}.xyz", res)
        print("wrote", d / f"{split}.xyz", flush=True)
