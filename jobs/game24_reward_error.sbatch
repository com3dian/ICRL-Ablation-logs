#!/usr/bin/env bash
#SBATCH --job-name=game24-reward-error
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
if [[ ! -f analysis/game24_probe/all_rounds.py ]]; then cd "${SLURM_SUBMIT_DIR:?}"; fi
export OPENBLAS_NUM_THREADS=1
exec ../ICRL-Ablation-/.conda/ablation/bin/python -u -m analysis.game24_probe.all_rounds \
    --per-round "${PER_ROUND:-10}" --seed "${SEED:-222}" --live "$@"
