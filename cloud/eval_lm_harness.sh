#!/usr/bin/env bash
# Run official EleutherAI `lm-evaluation-harness` (used by Hugging Face Open LLM Leaderboard)
# against ANY model served by Clover Universal HG Engine (`http://127.0.0.1:8000/v1/chat/completions`).
#
# Usage:
#   ./cloud/eval_lm_harness.sh qwen3.6-35b-a3b "gsm8k,mmlu_pro" http://127.0.0.1:8000/v1/chat/completions
set -euo pipefail

MODEL_ID="${1:-lfm3-omni-2b}"
TASKS="${2:-gsm8k}"
API_URL="${3:-http://127.0.0.1:8000/v1/chat/completions}"
OUT_DIR="${4:-./benchmarks/lm_eval_${MODEL_ID//\//_}}"

python3 -m pip install -q "lm-eval[api]"

lm_eval \
  --model local-chat-completions \
  --model_args "model=${MODEL_ID},base_url=${API_URL},num_concurrent=4,max_retries=3,tokenized_requests=False" \
  --tasks "${TASKS}" \
  --apply_chat_template \
  --output_path "${OUT_DIR}" \
  --log_samples

echo "[clover-hg] Official lm-evaluation-harness results written to ${OUT_DIR}"
