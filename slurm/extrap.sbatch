#!/bin/bash
# Depth extrapolation (looped_lm/extrap/README.md): runs `python -m looped_lm.extrap.<MODULE> <args>`
# in the container on one GPU. Submit from the repo root:
#
#   sbatch -J extrap_pilot_s0 slurm/extrap.sbatch train_extrap --preset pilot --run_name pilot_s0 --seed 0
#   sbatch -J extrap_grid slurm/extrap.sbatch grid eval checkpoints/extrap/pilot_s0 --ckpt stage2
#
# A run interrupted by the time limit resumes from its checkpoint when submitted again; one with
# result.json is done. Logs go to slurm/logs/<job name>_<job id>.out.
#SBATCH --job-name=extrap
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%j.out

set -uo pipefail

SCRATCH="/scratch.hpc/${USER}"
SIF="${SIF:-${SCRATCH}/trm.sif}"
MODULE="${1:?usage: sbatch slurm/extrap.sbatch MODULE [args...] (MODULE: train_extrap, grid, audit, edge_order, walk_diag, cost, or a diagnostic)}"
shift
export APPTAINERENV_TRITON_CACHE_DIR="/tmp/${USER}_triton_${SLURM_JOB_ID}"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="/tmp/${USER}_inductor_${SLURM_JOB_ID}"
trap 'rm -rf /tmp/${USER}_triton_${SLURM_JOB_ID} /tmp/${USER}_inductor_${SLURM_JOB_ID}' EXIT

cd "${SLURM_SUBMIT_DIR}"
echo "Job ${SLURM_JOB_ID} on $(hostname), start $(date): looped_lm.extrap.${MODULE} $*"
apptainer exec --nv --bind "${SCRATCH}" "${SIF}" python -m "looped_lm.extrap.${MODULE}" "$@"
status=$?
echo "End $(date), exit status ${status}"
exit ${status}
