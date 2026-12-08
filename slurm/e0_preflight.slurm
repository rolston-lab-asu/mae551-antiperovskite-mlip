#!/bin/bash
#SBATCH --job-name=mae551_e0pre
#SBATCH --account=grp_nrolston
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-01:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%j.out
# Preflight for the six E0 re-estimation runs (Exp 9): build E0 inputs, 1-epoch dry run, invariance checks. No science, no evaluation.
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
PY=/scratch/USER/venvs/mae551-cu124/bin/python
$PY -u scripts/e0_make_inputs.py
$PY -u scripts/run_finetune.py --strategies e0 --budgets 200 --seeds 0 --preflight
grep -n "Atomic Energies used" results/e0_preflight/e0/n200/seed0/train.log | cut -c1-400
$PY -u scripts/e0_preflight.py --budget 200 --seed 0 --device cuda
