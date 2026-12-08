"""Experiment 5: is the held-out force gain just a global force rescaling (PES softening correction)?

Baseline: zero-shot forces times one scalar s, F' = s * F_zs, with s fitted by least squares on the
fine-tuning pool only (s = sum F_dft . F_zs / sum |F_zs|^2). Then score s * F_zs on the seen test set,
the matched held-out frames and the AIMD frames, next to zero-shot and fine-tuned models.
Also reports each model's own force slope on each test set (s > 1: predicted forces too small).
Force MAE as in the paper: mean |dF| over components of frames whose max DFT force exceeds FMIN.

Usage: python scripts/force_rescale.py --device cuda  -> results/force_rescale/summary.json
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import run_eval, FMIN  # noqa: E402
from eval_reactions import models  # noqa: E402

OUT = ROOT / "results/force_rescale"
TAGS = ["zeroshot", "full_n200_s0", "full_n3632_s0", "full_n3632_s1", "full_n3632_s2", "frozen5_n3632_s0"]
SCN = {"Na3OSCN", "Na3S2CN", "Na2OSHCN"}


def matched(ats):
    """Same time rule as plot_report_figures.matched_ood: statics kept, last 20% of runs >= 5 frames."""
    by = defaultdict(list)
    for i, a in enumerate(ats):
        by[a.info["run"]].append((int(a.info["step"]), i))
    keep = []
    for rs in by.values():
        rs.sort(); n = len(rs)
        if n == 1:
            keep += [i for _, i in rs]
        elif n >= 5:
            keep += [i for _, i in rs[int(round(0.8 * n)):]]
    return [ats[i] for i in sorted(keep)]


def forces(ats, sel=None):
    fr = [a for a in ats if np.abs(a.arrays["REF_forces"]).max() > FMIN and (sel is None or sel(a))]
    Fd = np.concatenate([a.arrays["REF_forces"].ravel() for a in fr])
    Fm = np.concatenate([a.arrays["MACE_forces"].ravel() for a in fr])
    return Fd, Fm


def stats(Fd, Fm, s_fit=None):
    s_own = float((Fd @ Fm) / (Fm @ Fm))
    out = {"n_comp": int(Fd.size), "mae": float(np.abs(Fm - Fd).mean() * 1000), "slope": s_own,
           "mae_own_slope": float(np.abs(s_own * Fm - Fd).mean() * 1000)}
    if s_fit is not None:
        out["mae_pool_slope"] = float(np.abs(s_fit * Fm - Fd).mean() * 1000)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = dict(models())
    sp = ROOT / "data/splits"
    sets = {"seen": sp / "id_test.xyz", "heldout": sp / "ood_test.xyz", "aimd": sp / "aimd_800K_stride10.xyz"}

    def pred(tag, name, xyz):
        out = OUT / f"{tag}_{name}.xyz"
        if out.exists():
            from ase.io import read
            return read(out, ":")
        return run_eval(paths[tag], xyz, out, a.device)

    zs_pool = pred("zeroshot", "pool", sp / "pool.xyz")
    s_pool = float((lambda d, m: (d @ m) / (m @ m))(*forces(zs_pool)))
    res = {"s_pool_zeroshot": s_pool, "models": {}}
    for tag in TAGS:
        r = {}
        for name, xyz in sets.items():
            ats = pred(tag, name, xyz)
            if name == "heldout":
                ats = matched(ats)
                r["heldout_K2OHX"] = stats(*forces(ats, lambda x: x.info["comp"] not in SCN), s_pool)
                r["heldout_SCN"] = stats(*forces(ats, lambda x: x.info["comp"] in SCN), s_pool)
            r[name] = stats(*forces(ats), s_pool)
        res["models"][tag] = r
        print(tag, json.dumps({k: (round(v["mae"], 1), round(v["slope"], 3), round(v.get("mae_pool_slope", 0), 1))
                               for k, v in r.items()}))
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)
    print("s_pool (zero-shot, fitted on pool) =", round(s_pool, 4))


if __name__ == "__main__":
    main()
