#!/usr/bin/env bash
set -Eeuo pipefail

# Basic vLLM configuration for harrier-oss-v1-0.6b.
# Override any value before starting, for example:
#   PORT=9000 MAX_MODEL_LEN=4096 ./run-vllm.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CONDA_ENV="${CONDA_ENV:-llm}"
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-harrier}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-auto}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

if ! command -v conda >/dev/null 2>&1; then
  for conda_script in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh" \
    "/opt/conda/etc/profile.d/conda.sh"; do
    if [[ -f "${conda_script}" ]]; then
      # shellcheck disable=SC1090
      source "${conda_script}"
      break
    fi
  done
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda was not found. Install Miniconda/Anaconda first." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

if ! command -v vllm >/dev/null 2>&1; then
  echo "Error: vLLM is not installed in Conda environment '${CONDA_ENV}'." >&2
  echo "Run: conda activate ${CONDA_ENV} && python -m pip install -U vllm" >&2
  exit 1
fi

if [[ ! -s "${MODEL_DIR}/model.safetensors" ]]; then
  echo "Error: model.safetensors was not found in ${MODEL_DIR}." >&2
  echo "If this is a Git clone, run: git lfs pull" >&2
  exit 1
fi

echo "Starting ${SERVED_MODEL_NAME} from ${MODEL_DIR}"
echo "Endpoint: http://${HOST}:${PORT}/v1/embeddings"

exec vllm serve "${MODEL_DIR}" \
  --runner pooling \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --dtype "${DTYPE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --host "${HOST}" \
  --port "${PORT}" \
  "$@"
