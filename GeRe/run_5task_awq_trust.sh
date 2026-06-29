#!/bin/bash
#SBATCH -J llama3-awq-gere-trust
#SBATCH -o ./log/run-5task-llama31-awq-gere-trust-2.out
#SBATCH --gres=gpu:1
#SBATCH --nodelist=leon05

set -euo pipefail

module load shared apptainer

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$SCRIPT_DIR"

FT_MODE="${FT_MODE:-${1:-gere_trust}}"
ORDER="${ORDER:-7}"
#MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
MODEL="${MODEL:-hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4}"
#MODEL="${MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}"
#MODEL="${MODEL:-TechxGenus/Meta-Llama-3-8B-Instruct-AWQ}"
TOKENIZER_MODEL="${TOKENIZER_MODEL:-$MODEL}"
#TOKENIZER_MODEL="${TOKENIZER_MODEL:-hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
SEED="${SEED:-42}"
W_STRATEGY="${W_STRATEGY:-100}"
SAVE_GENERATIONS_DIR="${SAVE_GENERATIONS_DIR:-./gen_logs}"
SAVE_GENERATIONS_MAX="${SAVE_GENERATIONS_MAX:-200}"
GEN_MAX_NEW_TOKENS="${GEN_MAX_NEW_TOKENS:-8}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-/home/hsin/sdft_gere/GeRe/img/gere_lora_awq.img}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL" | tr '/: ' '___')}"

case "$FT_MODE" in
  gere_trust)
    NUM_INTERPOLATE_PER_BATCH="${NUM_INTERPOLATE_PER_BATCH:-4}"
    OUTPUT_ROOT="${OUTPUT_ROOT:-./ckpts/gere_trust_lora_5tasks_${MODEL_TAG}_2}"
    ;;
  gere)
    NUM_INTERPOLATE_PER_BATCH="${NUM_INTERPOLATE_PER_BATCH:-4}"
    OUTPUT_ROOT="${OUTPUT_ROOT:-./ckpts/gere_lora_5tasks_${MODEL_TAG}}"
    ;;
  sft)
    NUM_INTERPOLATE_PER_BATCH="${NUM_INTERPOLATE_PER_BATCH:-0}"
    OUTPUT_ROOT="${OUTPUT_ROOT:-./ckpts/sft_lora_5tasks_${MODEL_TAG}}"
    ;;
  *)
    echo "Unsupported FT mode: $FT_MODE"
    echo "Usage: sbatch run_5task_awq_trust.sh [sft|gere|gere_trust]"
    exit 1
    ;;
esac

mkdir -p ./log "$SAVE_GENERATIONS_DIR" "$OUTPUT_ROOT"

if [[ ! -f "$CONTAINER_IMAGE" ]]; then
  echo "Container image not found: $CONTAINER_IMAGE"
  exit 1
fi

if [[ "$TOKENIZER_MODEL" == /* ]] && [[ ! -d "$TOKENIZER_MODEL" && ! -f "$TOKENIZER_MODEL" ]]; then
  echo "Tokenizer source not found: $TOKENIZER_MODEL"
  exit 1
fi

echo "Launching 5-task continual learning run"
echo "  ft: $FT_MODE"
echo "  order: $ORDER"
echo "  model: $MODEL"
echo "  tokenizer: $TOKENIZER_MODEL"
echo "  container_image: $CONTAINER_IMAGE"
echo "  output_root: $OUTPUT_ROOT"
echo "  num_interpolate_per_batch: $NUM_INTERPOLATE_PER_BATCH"
echo "  w_strategy: $W_STRATEGY"
echo "  save_generations_dir: $SAVE_GENERATIONS_DIR"

singularity exec --nv "$CONTAINER_IMAGE" \
  python "$SCRIPT_DIR/run_5task_gere_lora.py" \
    --order "$ORDER" \
    --model "$MODEL" \
    --tokenizer "$TOKENIZER_MODEL" \
    --output_root "$OUTPUT_ROOT" \
    --eval_batch_size "$EVAL_BATCH_SIZE" \
    --num_interpolate_per_batch "$NUM_INTERPOLATE_PER_BATCH" \
    --w_strategy "$W_STRATEGY" \
    --seed "$SEED" \
    --save_generations_dir "$SAVE_GENERATIONS_DIR" \
    --save_generations_max "$SAVE_GENERATIONS_MAX" \
    --gen_max_new_tokens "$GEN_MAX_NEW_TOKENS" \
    --ft "$FT_MODE"
