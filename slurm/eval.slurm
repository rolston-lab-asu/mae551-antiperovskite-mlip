#!/bin/bash
#SBATCH --job-name=mae551_eval
#SBATCH --account=grp_qhong7
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%j.out
# Experiments 2 (reaction energies) and 3 (800 K AIMD force test) on zero-shot + every fine-tuned
# checkpoint in results/finetune. Both scripts skip models already evaluated, so resubmitting is safe.
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MAE551_ZEROSHOT=$HOME/.cache/mace/macemp0b3mediummodel
cd /scratch/USER/mae551
PY=/scratch/USER/venvs/mae551-cu124/bin/python
echo "eval on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
$PY -u scripts/eval_reactions.py --device cuda
$PY -u scripts/eval_aimd.py --device cuda
