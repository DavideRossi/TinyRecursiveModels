#!/bin/bash
# Submit p-hop runs (looped_lm/phop/README.md, looped_lm/phop/grid.py): one GPU job per (model, seed).
# From the repo root:
#
#   slurm/phop_grid.sh L1 L2 ... loop1x8            # the grid, 5 seeds, into checkpoints/phop
#   VALIDATION=1 SEEDS="0 1 2" OUT_DIR=checkpoints/phop_sanford \
#       slurm/phop_grid.sh L4 L5 L6 loop1x6 loop1x6_noinj loop1x6_lin
#   PRESET=a16 SEEDS="0 1 2" OUT_DIR=checkpoints/phop_a16 TIME_PHOP=01:15:00 slurm/phop_grid.sh L1 L2 ...
#   PRESET=a16_long SEEDS="0 1 2" OUT_DIR=checkpoints/phop_a16_long TIME_PHOP=04:00:00 slurm/phop_grid.sh L4 ...
#   (extend runs that ended at their cap: the same command with EXTRA="--steps 300000"; runs that
#   ended on the plateau stop: EXTRA="--plateau_window 0", with the cap or a larger --steps)
#
# Settings (environment): SEEDS (default "0 1 2 3 4"), OUT_DIR (default checkpoints/phop),
# PRESET (grid.PRESETS: "validation", Sanford et al.'s setting: N = 98, k <= 16, 50,000 steps; "a16",
# alphabet 16, N = 512, early stop; "a16_long", constant lr, 200,000 steps, plateau stop),
# VALIDATION=1 (the same as PRESET=validation), TIME_PHOP (default 06:00:00), PART (the GPU
# partition, default l40s), EXTRA (more train_phop
# options, e.g. "--steps 80000"). Submitting again is safe: a run with result.json is not redone
# (except one with a constant lr and a larger --steps that ended at its cap, or on the plateau stop
# with the window now off: it is extended), and
# an interrupted one resumes from its checkpoint.
set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "usage: slurm/phop_grid.sh MODEL [MODEL ...]   (see the header)" >&2
    exit 1
fi
SEEDS="${SEEDS:-0 1 2 3 4}"
OUT_DIR="${OUT_DIR:-checkpoints/phop}"
TIME="${TIME_PHOP:-06:00:00}"
FLAGS=(--out_dir "${OUT_DIR}")
[[ "${VALIDATION:-0}" == 1 ]] && FLAGS+=(--validation)
[[ -n "${PRESET:-}" ]] && FLAGS+=(--preset "${PRESET}")
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"

for m in "$@"; do
    line="${m}:"
    for s in ${SEEDS}; do
        job=$(sbatch --parsable -J "phop_${m}_s${s}" --time="${TIME}" --partition="${PART:-l40s}" \
              slurm/phop.sbatch grid run "${m}" --seeds "${s}" "${FLAGS[@]}" "${EXTRA_ARGS[@]}")
        line+=" s${s}=${job}"
    done
    echo "${line}"
done
