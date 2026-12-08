#!/bin/bash
#SBATCH --job-name=mae551_mptrj_overlap
#SBATCH --account=grp_nrolston
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-02:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%j.out
export PYTHONUNBUFFERED=1
cd /scratch/USER/mae551
mkdir -p results
/scratch/USER/venvs/umlip312/bin/python -u scripts/check_pretraining_overlap_mptrj.py data/splits/summary.json results/pretraining_overlap_mptrj.csv
