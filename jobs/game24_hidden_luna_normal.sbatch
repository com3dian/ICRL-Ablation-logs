#!/usr/bin/env bash
# Submit from the repository root with sbatch jobs/game24_hidden_luna_normal.sbatch.
# For a smoke test, set SAMPLES=1 and ROUNDS=2 when submitting.
#SBATCH --job-name=game24-hidden-luna-normal
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-game24-hidden-luna-normal-%j.out

set -euo pipefail

cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ ! -f experiments/game24_custom/game24_hidden_icrl.py ]]; then
    echo "Submit from the repository root or set REPO_DIR to its absolute path." >&2
    exit 1
fi

ENV_PREFIX="${ENV_PREFIX:-$PWD/.conda/ablation}"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    echo "Missing Python environment at $ENV_PREFIX. Set ENV_PREFIX or follow the README setup." >&2
    exit 1
fi

export OPENBLAS_NUM_THREADS=1
run_args=(
    --backend cliproxy --model gpt-6-luna
    --env base7 --prompt_variant "${PROMPT_VARIANT:-hidden_rule_notice}"
    --num_samples "${SAMPLES:-100}" --rounds "${ROUNDS:-51}"
    --concurrency "${CONCURRENCY:-3}" --max_tokens "${MAX_TOKENS:-1000}"
)
if [[ -n "${ENV_FILE:-}" ]]; then
    run_args+=(--env_file "$ENV_FILE")
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    run_args+=(--tag "slurm-$SLURM_JOB_ID")
fi

exec "$ENV_PREFIX/bin/python" -u -m experiments.game24_custom.game24_hidden_icrl "${run_args[@]}" "$@"
