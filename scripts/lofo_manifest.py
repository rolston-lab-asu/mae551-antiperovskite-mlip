"""Inventory of every file under results/lofo and results/reactions_lofo (any extension except *.model/*.xyz): sha256, size, category and whether it
is committed. Policy (decided 2026-12-06): commit run configs (run.json), training logs (train.log), aggregate metrics (eval/metrics.json) and
aggregate summaries (summary.csv); keep per-structure files paired with DFT labels (frames.csv, structures.csv, reactions.csv, predictions.json)
local; redundant mace logs (*_run-*.log, *_debug.log) archived outside Git. Writes results/lofo/FILE_MANIFEST.csv. Usage: python scripts/lofo_manifest.py"""
import csv, hashlib, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]
def cat(p):
    n = p.name
    if n in ("run.json", "train.log", "summary.csv") or (n == "metrics.json" and p.parent.name == "eval"): return "config/aggregate", True
    if n in ("frames.csv", "structures.csv", "reactions.csv", "predictions.json"): return "per-structure with DFT labels", False
    if re.search(r"_run-\d+(_debug)?\.log$", n): return "redundant mace log", False
    return "other", False
rows = []
for root in ("results/lofo", "results/reactions_lofo"):
    for p in sorted((R / root).rglob("*")):
        if p.is_file() and p.suffix not in (".model", ".xyz") and p.name != "FILE_MANIFEST.csv":
            c, inc = cat(p)
            rows.append({"path": p.relative_to(R).as_posix(), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "category": c, "in_repo": inc})
with open(R / "results/lofo/FILE_MANIFEST.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), Counter((r["category"], r["in_repo"]) for r in rows))
