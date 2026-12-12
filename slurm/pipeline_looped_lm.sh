#!/bin/bash
# The full recipe for one model config and seed (looped_lm/README.md section 6, "Pipeline"), as a
# chain of Slurm jobs: phase 1, phase 2, curriculum stage 1 (direct), the dfs_sep depth curriculum
# (looped_lm/pipeline.py), each a job of slurm/train_looped_lm.sbatch started when the previous one
# succeeded, then a small job that writes the record NAME_s<SEED>_pipeline.json (which stage
# failed, if any). Jobs are named looped_lm_<run> (logs: slurm/logs/looped_lm_<run>_<job>.out).
# Run from the repo root, on the login node:
#
#   slurm/pipeline_looped_lm.sh NAME SEED [model options...]
#   slurm/pipeline_looped_lm.sh loop_P2C4K2_n4 0 --prelude_layers 2 --core_layers 4 --coda_layers 2 --n_loops 4
#   slurm/pipeline_looped_lm.sh fixed_L12 0 --core_layers 12
#
# The model options go to every stage (width 256 by default: set WIDTH=512 for width 512, as for
# train_looped_lm.sbatch). Submitting the same command again resumes the pipeline: done stages are
# skipped, an interrupted one resumes from its checkpoint; after a failed stage (gate, phase 1's
# end criterion, curriculum) it submits nothing: to run that stage again, move its run directory
# away first. A failed job cancels the jobs after it (--kill-on-invalid-dep).
# Time limits per stage: TIME_P1, TIME_P2, TIME_ST1, TIME_DFSSEP, TIME_ST1TERM, TIME_DFSTERM,
# TIME_TERMCONSOL, TIME_STRIDE (Slurm format). PART: the GPU partition of the training jobs
# (default l40s). PYTHON: the interpreter for looped_lm.pipeline (standard library only; default
# python3).
#
# The terminal-edge recipe (README section 6, "Terminal edges"): stage 1, the dfs_term depth
# curriculum and the consolidation from a given phase 2 checkpoint, with RECIPE=term and
# INIT_FROM set; RECIPE=fullterm runs phases 1 and 2 first (a new seed, no INIT_FROM):
#
#   RECIPE=term INIT_FROM=checkpoints/looped_lm/fixed_L12_p2_s0/model_step_10000.pt \
#       slurm/pipeline_looped_lm.sh fixed_L12 0 --core_layers 12
#   RECIPE=fullterm slurm/pipeline_looped_lm.sh fixed_L12 3 --core_layers 12
#
# The stride recipe (README section 6, "Strides"): one run from a consolidated checkpoint:
#
#   RECIPE=stride INIT_FROM=checkpoints/looped_lm/fixed_L12_termconsol_s0/model_step_10000.pt \
#       slurm/pipeline_looped_lm.sh fixed_L12 0 --core_layers 12
set -euo pipefail

NAME="${1:?usage: $0 NAME SEED [model options...]}"
SEED="${2:?usage: $0 NAME SEED [model options...]}"
shift 2
PYTHON="${PYTHON:-python3}"
SCRATCH="/scratch.hpc/${USER}"
SIF="${SIF:-${SCRATCH}/trm.sif}"
RECIPE="${RECIPE:-main}"
RECIPE_ARGS=(--recipe "${RECIPE}")
if [[ "${RECIPE}" == "term" || "${RECIPE}" == "stride" ]]; then
    RECIPE_ARGS+=(--init_from "${INIT_FROM:?RECIPE=${RECIPE} needs INIT_FROM (the checkpoint to start from)}")
    if [[ ! -f "${INIT_FROM}" ]]; then
        echo "INIT_FROM ${INIT_FROM} not found"
        exit 2
    fi
fi
declare -A TIMES=([p1]="${TIME_P1:-03:00:00}" [p2]="${TIME_P2:-03:00:00}" [st1]="${TIME_ST1:-03:00:00}"
                  [dfssep]="${TIME_DFSSEP:-08:00:00}" [st1term]="${TIME_ST1TERM:-03:00:00}"
                  [dfsterm]="${TIME_DFSTERM:-08:00:00}" [termconsol]="${TIME_TERMCONSOL:-03:00:00}"
                  [stride2]="${TIME_STRIDE:-02:00:00}")

set +e
PLAN=$(${PYTHON} -m looped_lm.pipeline plan "${NAME}" "${SEED}" "${RECIPE_ARGS[@]}")
status=$?
set -e
if [[ ${status} -ne 0 ]]; then
    echo "not submitting (plan exit status ${status})"
    exit ${status}
fi
if [[ -z "${PLAN}" ]]; then
    echo "${NAME} seed ${SEED} (${RECIPE}): every stage is done"
    ${PYTHON} -m looped_lm.pipeline status "${NAME}" "${SEED}" --recipe "${RECIPE}"
    exit 0
fi

dep=""
while read -r stage run opts; do
    # shellcheck disable=SC2086  # opts: the stage's options, one word each
    job=$(RUN_NAME="${run}" SEED="${SEED}" sbatch --parsable --job-name="looped_lm_${run}" --time="${TIMES[${stage}]}" \
          --partition="${PART:-l40s}" \
          ${dep:+--dependency=afterok:${dep} --kill-on-invalid-dep=yes} \
          slurm/train_looped_lm.sbatch ${opts} "$@")
    echo "${stage}: job ${job} (${run})${dep:+, after ${dep}}"
    dep="${job}"
done <<< "${PLAN}"

SUFFIX=""
[[ "${RECIPE}" != "main" ]] && SUFFIX="_${RECIPE}"
job=$(sbatch --parsable --job-name="looped_lm_${NAME}_s${SEED}${SUFFIX}_status" --partition=amdepyc9754 --cpus-per-task=1 --mem=2G \
      --time=00:10:00 --dependency=afterany:${dep} --output="slurm/logs/%x_%j.out" \
      --wrap="apptainer exec --bind ${SCRATCH} ${SIF} python -m looped_lm.pipeline status ${NAME} ${SEED} --recipe ${RECIPE}")
echo "record: job ${job} (writes checkpoints/looped_lm/${NAME}_s${SEED}${SUFFIX}_pipeline.json)"
