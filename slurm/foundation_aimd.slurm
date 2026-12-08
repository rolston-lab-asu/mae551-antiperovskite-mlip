#!/bin/bash
#SBATCH --job-name=mae551_fm_aimd
#SBATCH --account=grp_nrolston
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-03:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%j.out
export SPLITS=aimd_800K_stride10 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES=""
cd /scratch/USER/mae551
O=/scratch/USER/mae551/results/foundation_frames
/scratch/USER/venvs/grace312/bin/python -u scripts/predict_foundation_frames.py $O grace:GRACE-3L-OMAT-large-ft-AM grace:GRACE-2L-OMAT
/scratch/USER/venvs/mace312/bin/python -u scripts/predict_foundation_frames.py $O mace:/scratch/USER/mace_models/mace-omat-0-medium.model
