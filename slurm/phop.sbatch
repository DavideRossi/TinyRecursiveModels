#!/bin/bash
# p-hop induction (looped_lm/phop/README.md): runs `python -m looped_lm.phop.<MODULE> <args>` in the
# container on one GPU. Submit from the repo root:
#
#   sbatch -J phop_val_6x1 slurm/phop.sbatch train_phop --run_name val_6x1_p16 --p 16 ...
#   sbatch -J phop_L4_s0 slurm/phop.sbatch grid run L4 --seeds 0 --validation   (or slurm/phop_grid.sh)
#
# Logs go to slurm/logs/<job name>_<job id>.out.
#SBATCH --job-name=phop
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
MODULE="${1:?usage: sbatch slurm/phop.sbatch MODULE [args...] (MODULE: train_phop or grid)}"
shift

cd "${SLURM_SUBMIT_DIR}"
echo "Job ${SLURM_JOB_ID} on $(hostname), start $(date): looped_lm.phop.${MODULE} $*"
apptainer exec --nv --bind "${SCRATCH}" "${SIF}" python -m "looped_lm.phop.${MODULE}" "$@"
status=$?
echo "End $(date), exit status ${status}"
exit ${status}
