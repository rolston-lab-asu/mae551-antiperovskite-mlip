#!/bin/bash
#SBATCH --job-name=mae551_uni12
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
# Experiment 7b (2026-12-06): single-head control (uni), seeds 1 and 2, budgets 200 and 3632. Array i: seed = 1 + i/2, budget = (200,3632)[i%2].
BUDGETS=(200 3632)
i=${SLURM_ARRAY_TASK_ID:-0}; b=${BUDGETS[$((i%2))]}; s=$((1 + i/2))
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
echo "task $i: uni n$b seed$s on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
/scratch/USER/venvs/mae551-cu124/bin/python -u scripts/run_finetune.py --strategies uni --budgets $b --seeds $s
