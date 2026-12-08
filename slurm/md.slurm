#!/bin/bash
#SBATCH --job-name=mae551_md
#SBATCH --account=grp_qhong7
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/USER/mae551/logs/%x-%j.out
# Experiment 4: 800 K Na3OCl MD (stability, NVE drift, RDF vs AIMD) for zero-shot and fine-tuned models.
# Smoke test first:  sbatch --export=NONE,SCALE=0.02 slurm/md.slurm   (results not written)
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MAE551_ZEROSHOT=$HOME/.cache/mace/macemp0b3mediummodel
cd /scratch/USER/mae551
PY=/scratch/USER/venvs/mae551-cu124/bin/python
echo "md on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
$PY -u scripts/md_test.py --device cuda --steps-scale ${SCALE:-1.0} --temp ${TEMP:-800} --outdir results/${OUTDIR:-md}
