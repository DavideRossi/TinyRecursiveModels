#!/bin/bash
# Submit the p-hop grid (looped_lm/phop/README.md, looped_lm/phop/grid.py): for each model, one GPU
# job per p (its 5 seeds one after the other), chained in increasing p with afterany, so that each
# job can apply the skip-larger-p rule to the results of the previous one. From the repo root:
#
#   slurm/phop_grid.sh                      # the two ladders: L1 ... L8 and loop1x2 ... loop1x8
#   slurm/phop_grid.sh loop2x2 loop2x4      # given models only
#
# Submitting again is safe: finished runs (result.json) and skipped ones are not redone.
set -euo pipefail

MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
    MODELS=(L1 L2 L3 L4 L5 L6 L7 L8 loop1x2 loop1x3 loop1x4 loop1x5 loop1x6 loop1x7 loop1x8)
fi
P_VALUES=(1 2 4 8 16 32)
TIME="${TIME_PHOP:-06:00:00}"

for m in "${MODELS[@]}"; do
    dep=""
    line="${m}:"
    for p in "${P_VALUES[@]}"; do
        job=$(sbatch --parsable -J "phop_${m}_p${p}" --time="${TIME}" ${dep:+--dependency=afterany:${dep}} \
              slurm/phop.sbatch grid run "${m}" "${p}")
        line+=" p${p}=${job}"
        dep="${job}"
    done
    echo "${line}"
done
