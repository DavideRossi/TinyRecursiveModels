#!/bin/bash
# Step time of the looped LM on one GPU (looped_lm/README.md, "Throughput"), STEPS steps per
# configuration (the first 30 are not timed). Submit from the repo root:
#   sbatch slurm/bench_looped_lm.sbatch
# By default the smallest (L = 2, width 256) and largest (L = 16, width 256; L = 8, width 512)
# models of the sweep, with and without torch.compile. SPECS lists other models, separated by
# ";", each "P C K n_loops width" (prelude, core, coda layers, loops, width); COMPILES the modes:
#   SPECS="0 8 0 1 256;2 4 2 2 256;0 12 0 1 256;2 4 2 4 256;0 20 0 1 256" COMPILES=true \
#       sbatch slurm/bench_looped_lm.sbatch
# One JSON line per configuration in the log: median step time, data wait, peak memory.
#SBATCH --job-name=looped_lm_bench
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail

SCRATCH="/scratch.hpc/${USER}"
SIF="${SIF:-${SCRATCH}/trm.sif}"
STEPS="${STEPS:-300}"
SPECS="${SPECS:-0 2 0 1 256;0 16 0 1 256;0 8 0 1 512}"
COMPILES="${COMPILES:-false true}"
export APPTAINERENV_TRITON_CACHE_DIR="/tmp/${USER}_triton_${SLURM_JOB_ID}"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="/tmp/${USER}_inductor_${SLURM_JOB_ID}"
trap 'rm -rf /tmp/${USER}_triton_${SLURM_JOB_ID} /tmp/${USER}_inductor_${SLURM_JOB_ID}' EXIT

cd "${SLURM_SUBMIT_DIR}"
echo "Job ${SLURM_JOB_ID} on $(hostname), start $(date)"
nvidia-smi

IFS=';' read -ra specs <<< "${SPECS}"
for spec in "${specs[@]}"; do
    read -r P C K N W <<< "${spec}"
    for compile in ${COMPILES}; do
        echo "== P ${P} C ${C} K ${K} n_loops ${N} width ${W} compile ${compile}"
        apptainer exec --nv --bind "${SCRATCH}" "${SIF}" \
            python -m looped_lm.train --benchmark true --steps "${STEPS}" --warmup_steps 100 \
                --run_name "bench_P${P}C${C}K${K}n${N}_w${W}_c${compile}" --out_dir "/tmp/${USER}_bench_${SLURM_JOB_ID}" \
                --prelude_layers "${P}" --core_layers "${C}" --coda_layers "${K}" --n_loops "${N}" \
                --width "${W}" --num_heads $((W / 64)) --head_dim 64 \
                --mlp_hidden $((W * 11 / 4)) --compile "${compile}" --num_workers 7 --wandb off
    done
done
rm -rf "/tmp/${USER}_bench_${SLURM_JOB_ID}"
echo "End $(date)"
