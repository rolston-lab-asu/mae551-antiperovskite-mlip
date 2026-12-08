#!/bin/bash
#SBATCH --job-name=mae551_zspool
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
# Zero-shot energies of the 3,632-frame course pool (E0 re-estimation diagnostic; no training).
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MAE551_ZEROSHOT=$HOME/.cache/mace/macemp0b3mediummodel
cd /scratch/USER/mae551
/scratch/USER/venvs/mae551-cu124/bin/python -u scripts/zs_pool_energies.py --device cuda
