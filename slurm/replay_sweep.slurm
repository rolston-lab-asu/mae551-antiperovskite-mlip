#!/bin/bash
#SBATCH --job-name=mae551_sweep
#SBATCH --account=grp_nrolston
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%A_%a.out
# Experiment 8 (2026-12-06): replay-size sweep, seed 0. Array i: strategy = replay100 (i<2) / replay10000 (i>=2), budget = (200,3632)[i%2].
STRATS=(replay100 replay100 replay10000 replay10000)
BUDGETS=(200 3632 200 3632)
i=${SLURM_ARRAY_TASK_ID:-0}; st=${STRATS[$i]}; b=${BUDGETS[$i]}
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
echo "task $i: $st n$b seed0 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
/scratch/USER/venvs/mae551-cu124/bin/python -u scripts/run_finetune.py --strategies $st --budgets $b --seeds 0
