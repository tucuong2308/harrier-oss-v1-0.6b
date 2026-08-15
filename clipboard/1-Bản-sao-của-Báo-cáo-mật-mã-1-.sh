#!/usr/bin/env bash
set -euo pipefail

# Qwen3-Reranker-4B BF16 -> FP8 online quantization with vLLM
# Default model path taken from your screenshot.
MODEL_PATH="${MODEL_PATH:-/home/tl-tim-ipc02/work/host/LLM/Qwen3-Reranker-4B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
GPU_ID="${GPU_ID:-0}"

# Conservative defaults for sharing one RTX 5880 48GB with Qwen3.6-27B-FP8
# and an embedding model.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: vllm not found in PATH."
    exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
    echo "ERROR: Model directory not found: ${MODEL_PATH}"
    exit 1
fi

# Current vLLM uses fp8_per_tensor for online FP8 quantization.
# Older vLLM releases used the fp8 shorthand, so detect it automatically.
QUANTIZATION="$(
python - <<'PY'
try:
    from vllm.config.quantization import ONLINE_QUANT_SHORTHAND_NAMES
    if "fp8_per_tensor" in ONLINE_QUANT_SHORTHAND_NAMES:
        print("fp8_per_tensor")
    else:
        print("fp8")
except Exception:
    print("fp8")
PY
)"

# Qwen3-Reranker needs a score/rerank-specific template when served
# as the original Qwen causal-LM checkpoint.
TEMPLATE_FILE="$(mktemp /tmp/qwen3_reranker.XXXXXX.jinja)"
trap 'rm -f "${TEMPLATE_FILE}"' EXIT

cat > "${TEMPLATE_FILE}" <<'JINJA'
<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
<Instruct>: {{ instruction | default(instruct | default(messages | selectattr("role", "eq", "system") | map(attribute="content") | first | default("Given a web search query, retrieve relevant passages that answer the query", true), true), true) }}
<Query>: {{ messages | selectattr("role", "eq", "query") | map(attribute="content") | first }}
<Document>: {{ messages | selectattr("role", "eq", "document") | map(attribute="content") | first }}<|im_end|>
<|im_start|>assistant
<think>

</think>

JINJA

echo "============================================================"
echo "Qwen3-Reranker-4B / vLLM"
echo "Model       : ${MODEL_PATH}"
echo "GPU         : ${GPU_ID}"
echo "Listen      : http://${HOST}:${PORT}"
echo "Quantization: ${QUANTIZATION}"
echo "VRAM limit  : ${GPU_MEMORY_UTILIZATION}"
echo "Max length  : ${MAX_MODEL_LEN}"
echo "============================================================"

exec vllm serve "${MODEL_PATH}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --served-model-name qwen3-reranker-4b \
    --runner pooling \
    --quantization "${QUANTIZATION}" \
    --dtype auto \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --max-num-batched-tokens "${MAX_BATCHED_TOKENS}" \
    --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' \
    --chat-template "${TEMPLATE_FILE}"
