"""Does MPtrj (MACE-MP-0b3 pretraining set) contain each paper composition? Composition-level match on reduced formula only.
Run on Sol (pyarrow venv). Reads /scratch/USER/datasets/mptrj_hf/*.parquet read-only; writes results/pretraining_overlap_mptrj.csv.
Usage: python check_pretraining_overlap_mptrj.py SPLITS_SUMMARY_JSON OUT_CSV"""
import csv, glob, json, math, re, sys
from collections import defaultdict
from functools import reduce
import numpy as np
import pyarrow.parquet as pq
from ase.data import atomic_numbers

def parse(name):
    c = defaultdict(int)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", name): c[atomic_numbers[el]] += int(n or 1)
    return c
def red(c):
    g = reduce(math.gcd, c.values()); return tuple(sorted((z, n // g) for z, n in c.items() if n))

s = json.load(open(sys.argv[1]))
role = {n: "seen" for n in s["pool_compositions"]}; role.update({n: "held-out" for n in s["ood_compositions"]})
targets = {red(parse(n)): n for n in role}
hits = defaultdict(set); frames = defaultdict(int)
for f in sorted(glob.glob("/scratch/USER/datasets/mptrj_hf/*.parquet")):
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["numbers", "mp_id"])
        a = t.column("numbers").combine_chunks(); off = a.offsets.to_numpy(); v = a.values.to_numpy()
        rid = np.repeat(np.arange(len(off) - 1), np.diff(off)); M = np.zeros((len(off) - 1, 100), dtype=np.int32)
        np.add.at(M, (rid, v), 1); ids = t.column("mp_id").to_pylist()
        for i in np.unique(M, axis=0, return_index=True)[1]:
            row = M[i]; k = red({z: int(row[z]) for z in np.nonzero(row)[0]})
            if k in targets:
                for j in np.nonzero((M == row).all(1))[0]: hits[k].add(ids[j]); frames[k] += 1
    print("done", f, flush=True)
with open(sys.argv[2], "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["composition", "role", "in_mptrj", "n_mp_ids", "mp_ids", "n_frames"])
    for k, n in sorted(targets.items(), key=lambda x: (role[x[1]], x[1])):
        w.writerow([n, role[n], k in hits, len(hits[k]), ";".join(sorted(hits[k]))[:200], frames[k]])
print("wrote", sys.argv[2])
