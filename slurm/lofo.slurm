#!/bin/bash
#SBATCH --job-name=mae551_lofo
#SBATCH --account=grp_nrolston
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%A_%a.out
# LOFO protocol v4 (report/preprint/LOFO_PROTOCOL.md): 6 folds x budgets (200,1600) x seeds (0,1,2), full fine-tune = 36 tasks (--array=0-35).
# i -> fold = FOLDS[i/6], budget = BUDGETS[(i%6)/3], seed = i%3.
FOLDS=(F1 F5 F7 F8 F9 F10); BUDGETS=(200 1600)
i=${SLURM_ARRAY_TASK_ID:-0}; f=${FOLDS[$((i/6))]}; b=${BUDGETS[$(((i%6)/3))]}; s=$((i%3))
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
echo "task $i: fold $f full n$b seed$s on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
/scratch/USER/venvs/mae551-cu124/bin/python -u scripts/run_finetune.py --fold $f --strategies full --budgets $b --seeds $s
