#!/bin/bash
#SBATCH --job-name=mae551_mace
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
#SBATCH --output=/scratch/USER/mae551/logs/%x-%A_%a.out
# Array index i in 0..47 -> seed = i/16, budget = BUDGETS[(i%16)/2], strategy = (frozen5, full)[i%2]
BUDGETS=(25 50 100 200 400 800 1600 3632); STRATS=(frozen5 full)
i=${SLURM_ARRAY_TASK_ID:-0}
seed=$((i / 16)); b=${BUDGETS[$(((i % 16) / 2))]}; s=${STRATS[$((i % 2))]}
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
echo "task $i: $s n$b seed$seed on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
/scratch/USER/venvs/mae551-cu124/bin/python -u scripts/run_finetune.py --strategies $s --budgets $b --seeds $seed
