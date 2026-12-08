"""Experiment 5b: regime-matched force-scale control (review follow-up, 2026-12-02). No model is run.

Reads the saved zero-shot predictions (results/force_rescale/zeroshot_{pool,seen,heldout}.xyz, copied from
Sol) and compares scale factors s in F' = s * F_zs: s fitted (L2) on the whole pool, on the late 30% of each
pool run, the L1-optimal scale on the pool, and the test-set oracles (L2 and L1 fitted on the test frames
themselves, an upper bound for any single global scale). Scores force MAE on seen and matched held-out frames.
Usage: python scripts/force_rescale_regime.py
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from ase.io import read

D = Path(__file__).resolve().parents[1] / "results/force_rescale"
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


def late(ats, frac=0.3):
    by = defaultdict(list)
    for i, a in enumerate(ats):
        by[a.info["run"]].append((int(a.info["step"]), i))
    keep = []
    for rs in by.values():
        rs.sort(); n = len(rs)
        if n >= 5: keep += [i for _, i in rs[int(round((1 - frac) * n)):]]
    return [ats[i] for i in sorted(keep)]


def fm(ats):
    fr = [a for a in ats if np.linalg.norm(a.arrays["REF_forces"], axis=1).max() > FMIN]
    return (np.concatenate([a.arrays["REF_forces"].ravel() for a in fr]),
            np.concatenate([a.arrays["MACE_forces"].ravel() for a in fr]))


def l2(d, m): return float(d @ m / (m @ m))


def l1(d, m):  # argmin_s sum |s m - d| = weighted median of d/m with weights |m|
    ok = np.abs(m) > 1e-6
    r, w = d[ok] / m[ok], np.abs(m[ok]); o = np.argsort(r); c = np.cumsum(w[o])
    return float(r[o][np.searchsorted(c, c[-1] / 2)])


def mae(d, m, s=1.0): return float(np.abs(s * m - d).mean() * 1000)


pool = read(D / "zeroshot_pool.xyz", ":")
tests = {"seen": read(D / "zeroshot_seen.xyz", ":"), "heldout": matched(read(D / "zeroshot_heldout.xyz", ":"))}
scales = {"pool_L2": l2(*fm(pool)), "pool_L1": l1(*fm(pool)),
          "pool_late30_L2": l2(*fm(late(pool))), "pool_late30_L1": l1(*fm(late(pool)))}
out = {"scales": scales, "sets": {}}
for name, ats in tests.items():
    d, m = fm(ats)
    r = {"zero_shot_mae": mae(d, m), "predict_zero_force_mae": mae(d, m, 0.0), "n_force_components": int(d.size), "oracle_L2_scale": l2(d, m), "oracle_L1_scale": l1(d, m)}
    for k, s in scales.items(): r[f"mae_{k}"] = mae(d, m, s)
    r["mae_oracle_L2"] = mae(d, m, r["oracle_L2_scale"]); r["mae_oracle_L1"] = mae(d, m, r["oracle_L1_scale"])
    out["sets"][name] = r
print(json.dumps(out, indent=1)); json.dump(out, open(D / "regime_matched.json", "w"), indent=1)
