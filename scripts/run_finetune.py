"""Fine-tune MACE-MP-0b3 (medium) on each budget/seed and evaluate it on the fixed test splits.

Strategies (identical data, hyperparameters and step budget; only trainable parameters differ):
  full     all weights trainable
  frozen5  --freeze 5: node embedding + interaction blocks frozen; product basis + readouts train
  uni      single-head full fine-tuning with the replay run's loss (--loss=universal) and its optimiser
           step count (epochs below), to separate those two changes from replay itself (Experiment 7)
  e0       full with model-aware re-estimated atomic energies (results/e0/e0_n<budget>_s<seed>.json: E0_foundation + per-element offset fitted on the
           run's own training frames against zero-shot predictions; scripts/e0_make_inputs.py); everything else identical to full (Exp 9)
  replay   full + MACE multihead replay (--multiheads_finetuning=True): 1,000 random MPtrj structures
           (mp_traj_combined.xyz, cached in ~/.cache/mace) train a second "pt_head"; lr/EMA pinned to the
           baseline with --force_mh_ft_lr=True; NOTE mace 0.3.17 forces --loss=universal in this mode
Each run is skipped if its metrics.json already exists (safe to re-launch; no retry loop).

Usage: python scripts/run_finetune.py --strategies full frozen5 --budgets 25 50 --seeds 0
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TARGET_STEPS = 3000       # optimizer steps per run, so small budgets are not under-trained
BATCH = 4
REPLAY_N = {"replay": 1000, "replay100": 100, "replay10000": 10000}   # strategy -> number of MPtrj replay structures (Exp 8 sweep)
FREEZE = {"full": None, "e0": None, "frozen5": 5, "frozen6": 6, "replay": None, "uni": None, "replay100": None, "replay10000": None}
UNI_EPOCHS = {200: 439, 3632: 13}   # ~19.8k and ~10.6k steps, matching the replay runs (1,000 extra structures)


def run(strategy, budget, seed, device, fold=None, preflight=False):
    base = ROOT / "data/splits" / ("lofo/" + fold if fold else "")   # fold=None: course split
    d = base / f"seed{seed}" / f"n{budget}"
    out = ROOT / ("results/lofo/" + fold if fold else "results/finetune") / strategy / f"n{budget}" / f"seed{seed}"
    if preflight:
        out = ROOT / "results/e0_preflight" / strategy / f"n{budget}" / f"seed{seed}"
    if (out / "eval/metrics.json").exists():
        print("skip", out); return
    out.mkdir(parents=True, exist_ok=True)
    ntrain = sum(1 for l in open(d / "train.xyz") if l.strip().isdigit())
    epochs = max(10, min(1000, math.ceil(TARGET_STEPS / math.ceil(ntrain / BATCH))))
    if strategy == "uni":
        epochs = UNI_EPOCHS[budget]
    if preflight:
        epochs = 1
    name = f"{strategy}_n{budget}_s{seed}"
    e0arg = str(ROOT / f"results/e0/e0_n{budget}_s{seed}.json") if strategy == "e0" else "foundation"
    if strategy == "e0": assert Path(e0arg).exists(), e0arg
    cmd = [PY, "-W", "ignore", "-m", "mace.cli.run_train",
           f"--name={name}", "--foundation_model=medium-0b3", f"--multiheads_finetuning={strategy in REPLAY_N}", "--foundation_model_elements=True",
           f"--train_file={d / 'train.xyz'}", f"--valid_file={d / 'valid.xyz'}",
           "--energy_key=REF_energy", "--forces_key=REF_forces", "--stress_key=REF_stress",
           f"--E0s={e0arg}", f"--loss={'universal' if strategy == 'uni' else 'weighted'}", "--energy_weight=10.0", "--forces_weight=100.0",
           "--stress_weight=1.0", "--compute_stress=True",
           f"--batch_size={BATCH}", f"--valid_batch_size={BATCH}", "--lr=0.0001",
           "--scheduler_patience=20", "--ema", "--ema_decay=0.99", "--amsgrad",
           f"--max_num_epochs={epochs}", f"--patience={max(10, epochs // 5)}", "--eval_interval=1",
           "--default_dtype=float32", f"--device={device}", f"--seed={seed}",
           f"--model_dir={out}", f"--checkpoints_dir={out / 'checkpoints'}",
           f"--log_dir={out / 'logs'}", f"--results_dir={out / 'results'}", "--save_cpu"]
    if FREEZE[strategy]:
        cmd.append(f"--freeze={FREEZE[strategy]}")
    if strategy in REPLAY_N:
        # --pt_train_file=mp is REQUIRED: mace 0.3.17 only auto-loads the MPtrj replay set for
        # --foundation_model in {small, medium, large}; with "medium-0b3" and no pt_train_file it logs
        # "not a Materials Project model" and trains a single head (= plain full fine-tuning; Sol 2769409).
        cmd += ["--pt_train_file=mp", "--force_mh_ft_lr=True", f"--num_samples_pt={REPLAY_N[strategy]}"]
    t0 = time.time()
    with open(out / "train.log", "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=out)
    if r.returncode != 0:
        print("FAILED", name, "see", out / "train.log"); return
    model = out / f"{name}.model"
    if preflight:
        print("preflight run finished", name, out / f"{name}.model"); return
    ev = subprocess.run([PY, "-W", "ignore", str(ROOT / "scripts/evaluate.py"), "--model", str(model),
                         "--out", str(out / "eval"), "--device", device] + (["--splits", str(base)] if fold else []),
                        capture_output=True, text=True)
    print(name, f"{(time.time() - t0) / 60:.1f} min", ev.stdout.strip() or ev.stderr[-500:])
    json.dump({"cmd": cmd, "epochs": epochs, "ntrain": ntrain, "minutes": (time.time() - t0) / 60},
              open(out / "run.json", "w"), indent=1)
    for ck in (out / "checkpoints").glob("*"):  # keep the final model only
        ck.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["full", "frozen5"])
    ap.add_argument("--budgets", nargs="+", type=int, default=[int(b) for b in json.load(open(ROOT / "data/splits/summary.json"))["budgets"]])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fold", default=None, help="LOFO fold (F1,F5,F7,F8,F9,F10): uses data/splits/lofo/<fold>, writes results/lofo/<fold>")
    ap.add_argument("--preflight", action="store_true", help="1-epoch run into results/e0_preflight (no evaluation) to verify E0 handling")
    a = ap.parse_args()
    for seed in a.seeds:
        for b in a.budgets:
            for s in a.strategies:
                run(s, b, seed, a.device, a.fold, a.preflight)


if __name__ == "__main__":
    main()
