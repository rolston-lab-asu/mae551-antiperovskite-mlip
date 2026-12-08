"""AIMD RDF sampling-variability reference for Experiment 4b (464 K MD vs AIMD).

Splits the AIMD continuation run (the RDF reference used by md_test.py) into its first and second
halves in time, computes the species-resolved RDFs of each half with the same binning as md_test.py
(DR = 0.05 A, r < L/2, minimum image), and reports the L1 distance integral |g_1 - g_2| dr per pair.
This is an empirical sampling-variability reference ("half-split distance"), not a confidence bound:
an MD-vs-AIMD L1 distance below it is smaller than the difference between two halves of the AIMD
trajectory itself.

Usage: python scripts/aimd_rdf_halfsplit.py [--aimd data/splits/aimd_800K_stride10.xyz]
  -> results/md_464K/aimd_halfsplit.json
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from md_test import AIMD_RUN, DR, PAIRS, rdf_accumulate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aimd", default=str(ROOT / "data/splits/aimd_800K_stride10.xyz"))
    ap.add_argument("--out", default=str(ROOT / "results/md_464K/aimd_halfsplit.json"))
    a = ap.parse_args()
    aimd = [x for x in read(a.aimd, ":") if AIMD_RUN in x.info.get("run", "")]
    L = float(aimd[0].cell[0, 0])
    n = len(aimd)
    h1, h2 = aimd[: n // 2], aimd[n // 2:]
    r, g1 = rdf_accumulate(h1, L)
    _, g2 = rdf_accumulate(h2, L)
    _, g_all = rdf_accumulate(aimd, L)
    res = {"run": AIMD_RUN, "n_frames": n, "n_half": [len(h1), len(h2)], "L": L, "dr": DR,
           "halfsplit_L1": {k: float(np.sum(np.abs(g1[k] - g2[k])) * DR) for k in g1},
           "half_vs_full_L1": {k: [float(np.sum(np.abs(g1[k] - g_all[k])) * DR),
                                   float(np.sum(np.abs(g2[k] - g_all[k])) * DR)] for k in g1}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
