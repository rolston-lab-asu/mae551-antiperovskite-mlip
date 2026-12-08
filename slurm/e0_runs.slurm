#!/bin/bash
#SBATCH --job-name=mae551_e0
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
# Experiment 9 (2026-12-06): full fine-tuning with model-aware re-estimated E0 (results/e0/e0_n<budget>_s<seed>.json), budgets 200 and 3632, seeds 0-2.
# Array index i (0-5): seed = i/2, budget = BUDGETS[i%2]. Everything else identical to the "full" strategy (scripts/run_finetune.py).
BUDGETS=(200 3632)
i=${SLURM_ARRAY_TASK_ID:-0}; b=${BUDGETS[$((i%2))]}; s=$((i/2))
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
echo "task $i: e0 n$b seed$s on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
/scratch/USER/venvs/mae551-cu124/bin/python -u scripts/run_finetune.py --strategies e0 --budgets $b --seeds $s
