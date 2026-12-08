"""Score foundation-model zero-shot predictions (results/foundation_frames/<model>/{id_test,ood_test}.xyz, copied from Sol)
on the paper's rule: seen = id_test; held-out = matched last-20% frames of ood_test (as scripts/force_rescale_regime.py);
force MAE on frames with max|F_dft| > 1e-3 eV/A. Local numpy only. Usage: python scripts/score_foundation_frames.py"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from ase.io import read

R = Path(__file__).resolve().parents[1] / "results"
FMIN = 1e-3


def matched(ats):
    by = defaultdict(list)
    for i, a in enumerate(ats):
        by[a.info["run"]].append((int(a.info["step"]), i))
    keep = []
    for rs in by.values():
        rs.sort(); n = len(rs)
        if n == 1: keep += [i for _, i in rs]
        elif n >= 5: keep += [i for _, i in rs[int(round(0.8 * n)):]]
    return [ats[i] for i in sorted(keep)]


def fmae(ats):
    fr = [a for a in ats if np.linalg.norm(a.arrays["REF_forces"], axis=1).max() > FMIN]
    d = np.concatenate([(a.arrays["MACE_forces"] - a.arrays["REF_forces"]).ravel() for a in fr])
    return float(np.abs(d).mean() * 1000), len(fr)


sets = {"MACE-MP-0b3": (R / "force_rescale/zeroshot_seen.xyz", R / "force_rescale/zeroshot_heldout.xyz")}
for d in sorted((R / "foundation_frames").glob("*")):
    sets[d.name] = (d / "id_test.xyz", d / "ood_test.xyz")
out = {}
for k, (s, h) in sets.items():
    ms, ns = fmae(read(s, ":")); mh, nh = fmae(matched(read(h, ":")))
    a = d_aimd = (R / "foundation_frames" / k / "aimd_800K_stride10.xyz")
    ma = fmae(read(a, ":"))[0] if a.exists() else None
    out[k] = {"aimd_force_mae_meV_A": ma, "seen_force_mae_meV_A": ms, "seen_n_frames": ns, "heldout_matched_force_mae_meV_A": mh, "heldout_n_frames": nh}
    print(f"{k:28s} seen {ms:6.1f} (n={ns})  held-out matched {mh:6.1f} (n={nh})")
json.dump(out, open(R / "foundation_frames_scores.json", "w"), indent=1)
