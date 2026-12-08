#!/bin/bash
#SBATCH --job-name=mae551_lofoeval
#SBATCH --account=grp_nrolston
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-06:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%j.out
# Reaction energies for every LOFO model (skips existing). Zero-shot reuses results/reactions/zeroshot.
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MAE551_ZEROSHOT=$HOME/.cache/mace/macemp0b3mediummodel
cd /scratch/USER/mae551
PY=/scratch/USER/venvs/mae551-cu124/bin/python
for f in F1 F5 F7 F8 F9 F10; do $PY -u scripts/eval_reactions.py --device cuda --root results/lofo/$f --out results/reactions_lofo/$f; done
