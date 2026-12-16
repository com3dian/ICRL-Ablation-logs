#!/usr/bin/env bash
# Sudoku k=20 ICRL, 2 groups (no reward / rule-satisfaction reward 0-100), 100 puzzles x 51 rounds, Qwen4 no thinking, 4096 tokens.
set -u
LLAMA=/home/jayc/jayc/Jayc-Local-tools-llm/inference/engines/2026-12-14_llama_cpp/build/bin/llama-server
GGUF=/home/jayc/jayc/Jayc-Local-tools-llm/inference/models/2026-12-14_qwen4_35b_a3b_ud_iq4_xs/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
ROOT=/home/jayc/jayc/2026/2026-rl-ICL/ICRL-Ablation-logs/experiments/game24_custom   # shared ICRL runner
OUT=/home/jayc/jayc/2026/2026-rl-ICL/ICRL-Ablation-logs/experiments/sudoku/outputs
PY=/home/jayc/miniconda3/envs/vllm/bin/python
MODEL=qwen4-35b-a3b
log() { echo "[$(date '+%H:%M:%S')] $*"; }
$LLAMA --model $GGUF --alias $MODEL --host 127.0.0.1 --port 8000 \
  --ctx-size 131072 --parallel 8 --kv-unified --n-gpu-layers 999 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --jinja --reasoning off > $OUT/llama_server_qwen4_sudoku.log 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  curl -sf 127.0.0.1:8000/health >/dev/null && break
  if ! kill -0 $SERVER 2>/dev/null; then log "FAILED: llama-server exited"; exit 1; fi
  sleep 2
done
log "server ready"
cd $ROOT
OPENAI_API_KEY=EMPTY $PY -u run_many.py --concurrency 8 \
  --common "--backend api --base_url http://127.0.0.1:8000/v1 --model $MODEL --think --max_tokens 4096 --env sudoku_k20" \
  --run noreward="--no_reward" --run reward="" > $OUT/log_qwen4_sudoku_k20.txt 2>&1
log "run_many exited ($?)"
kill $SERVER; wait $SERVER 2>/dev/null
log "server stopped"
