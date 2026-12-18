#!/usr/bin/env bash
# Submit from the repository root. Use --array=1-4%1 to skip the numeric baseline.
#SBATCH --job-name=game24-hidden-luna-high
#SBATCH --array=0-4%1
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

case "${SLURM_ARRAY_TASK_ID:-}" in
    0) reward_args=(--feedback numeric) ;;
    1) reward_args=(--no_reward) ;;
    2) reward_args=(--reward-polarity flipped) ;;
    3) reward_args=(--reward-polarity random --random-reward-seed 0) ;;
    4) reward_args=(--feedback fr) ;;
    *) echo "Expected a Slurm array index from 0 to 4." >&2; exit 1 ;;
esac

exec bash jobs/game24_hidden_luna_normal.sbatch --reasoning-effort high "${reward_args[@]}" "$@"
