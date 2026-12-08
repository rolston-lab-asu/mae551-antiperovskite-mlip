#!/bin/bash
#SBATCH --job-name=mae551_uni
#SBATCH --account=grp_nrolston
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-03:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%A_%a.out
# Experiment 7 (2026-12-02): single-head control for replay, seed 0. Same loss (universal) and about the same
# optimiser steps as the replay runs, no replay data. Array 0 -> n200, 1 -> n3632.
BUDGETS=(200 3632)
i=${SLURM_ARRAY_TASK_ID:-0}; b=${BUDGETS[$i]}
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
echo "task $i: uni n$b seed0 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
/scratch/USER/venvs/mae551-cu124/bin/python -u scripts/run_finetune.py --strategies uni --budgets $b --seeds 0
