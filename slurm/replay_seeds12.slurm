#!/bin/bash
#SBATCH --job-name=mae551_replay12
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
# Experiment 6b (2026-12-06): multihead replay, seeds 1 and 2, budgets 200 and 3632 (seed 0 = replay.slurm).
# Array index i: seed = 1 + i/2, budget = BUDGETS[i%2]. Same command as replay.slurm.
BUDGETS=(200 3632)
i=${SLURM_ARRAY_TASK_ID:-0}; b=${BUDGETS[$((i%2))]}; s=$((1 + i/2))
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
echo "task $i: replay n$b seed$s on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
ls -la ~/.cache/mace/mp_traj_combinedxyz
/scratch/USER/venvs/mae551-cu124/bin/python -u scripts/run_finetune.py --strategies replay --budgets $b --seeds $s
