#!/bin/bash
# Evaluate checkpoints on a stored suite (looped_lm/evaluate.py, README section 3), one after the
# other in one GPU job. Submit from the repo root:
#
#   CHECKPOINTS="checkpoints/looped_lm/RUN_A checkpoints/looped_lm/RUN_B/model_step_10000.pt" \
#   SUITE=looped_lm/data/eval_suite_term_dfs_term OUT_NAME=full sbatch slurm/eval_looped_lm.sbatch --only cfg/ grid/
#
# A run directory evaluates its ckpt_latest.pt, a file that checkpoint. Results go to
# <run dir>/eval/<OUT_NAME>/<checkpoint>_step<N>.json and .csv (fetched with the run, as eval/).
# A checkpoint whose output directory already has a .json is skipped, so submitting the same
# command again finishes the rest. Further arguments go to evaluate.py (e.g. --only, --num).
#SBATCH --job-name=looped_lm_eval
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
CHECKPOINTS="${CHECKPOINTS:?set CHECKPOINTS (run directories or checkpoint files, space-separated)}"
SUITE="${SUITE:-looped_lm/data/eval_suite}"
OUT_NAME="${OUT_NAME:-full}"

cd "${SLURM_SUBMIT_DIR}"
echo "Job ${SLURM_JOB_ID} on $(hostname), start $(date): suite ${SUITE}, output eval/${OUT_NAME}"
status=0
for ck in ${CHECKPOINTS}; do
    if [[ -d "${ck}" ]]; then run_dir="${ck}"; else run_dir="$(dirname "${ck}")"; fi
    out="${run_dir}/eval/${OUT_NAME}"
    if compgen -G "${out}/*.json" > /dev/null; then
        echo "=== ${ck}: already evaluated (${out}), skipping"
        continue
    fi
    echo "=== ${ck} ($(date))"
    apptainer exec --nv --bind "${SCRATCH}" "${SIF}" \
        python -m looped_lm.evaluate --checkpoint "${ck}" --suite "${SUITE}" --out "${out}" "$@" || status=1
done
echo "End $(date), exit status ${status}"
exit ${status}
