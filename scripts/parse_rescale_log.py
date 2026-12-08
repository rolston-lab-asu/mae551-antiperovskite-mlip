"""Recover the Experiment 5 (force rescaling) numbers from the Slurm job log.

scripts/force_rescale.py writes results/force_rescale/summary.json at the end of the run. On Sol job
2706097 the per-model lines were printed but the JSON was not found afterwards, so this script parses
the retained job log (results/force_rescale/mae551_rescale-2706097.out) into a CSV with explicit
provenance. Each log line is `<tag> {"<set>": [mae, slope, mae_pool_slope], ...}` with
  mae             force MAE of the model as is (meV/A, per component, frames with max |F_DFT| > FMIN)
  slope           least-squares factor s_own = F_DFT.F_model / |F_model|^2 on that set
  mae_pool_slope  force MAE after multiplying the model forces by s_pool (fitted on the zero-shot
                  model over the fine-tuning pool; last line of the log)
The CSV is a transcription of the log, not a re-evaluation.

Usage: python scripts/parse_rescale_log.py [--log results/force_rescale/mae551_rescale-2706097.out]
  -> results/force_rescale/summary_from_log.csv
"""
import argparse, csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / "results/force_rescale/mae551_rescale-2706097.out"))
    ap.add_argument("--out", default=str(ROOT / "results/force_rescale/summary_from_log.csv"))
    a = ap.parse_args()
    rows, s_pool = [], None
    for line in open(a.log):
        m = re.match(r"^(\w+) (\{.*\})\s*$", line)
        if m:
            tag, d = m.group(1), json.loads(m.group(2))
            for name, (mae, slope, mae_s) in d.items():
                rows.append([tag, name, mae, slope, mae_s])
        m = re.match(r"^s_pool \(zero-shot, fitted on pool\) = ([0-9.]+)", line)
        if m:
            s_pool = float(m.group(1))
    assert s_pool is not None and rows, "log not recognised"
    with open(a.out, "w", newline="") as fh:
        fh.write(f"# transcribed from {Path(a.log).name} by scripts/parse_rescale_log.py; s_pool = {s_pool}\n")
        w = csv.writer(fh)
        w.writerow(["tag", "set", "mae_meV_A", "own_slope", "mae_after_pool_rescale_meV_A", "pct_change_after_rescale"])
        for tag, name, mae, slope, mae_s in rows:
            w.writerow([tag, name, mae, slope, mae_s, round(100 * (mae_s / mae - 1), 1)])
    print(f"s_pool = {s_pool}; {len(rows)} rows -> {a.out}")
    for r in rows:
        if r[0] == "zeroshot":
            print(r, f"{100 * (r[4] / r[2] - 1):+.1f}%")


if __name__ == "__main__":
    main()
