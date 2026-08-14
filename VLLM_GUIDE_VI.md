# Chạy Harrier OSS 0.6B bằng vLLM

Hướng dẫn này phục vụ Linux hoặc WSL2 có NVIDIA GPU, với môi trường Conda tên
`llm`. vLLM không hỗ trợ Windows native; trên Windows hãy chạy các lệnh Bash
bên trong WSL2.

## 1. Yêu cầu

- NVIDIA GPU có compute capability 7.5 trở lên.
- NVIDIA driver hoạt động trong Linux/WSL2; kiểm tra bằng `nvidia-smi`.
- Conda hoặc Miniconda.
- Git LFS nếu clone model từ GitHub.

RTX 4060 8 GB có thể chạy model này. Cấu hình mặc định của repo giới hạn context
ở 8.192 token để chừa VRAM cho batching và runtime; model gốc hỗ trợ tối đa
32.768 token.

## 2. Clone đầy đủ model bằng Git LFS

```bash
git lfs install
git clone https://github.com/tucuong2308/harrier-oss-v1-0.6b.git
cd harrier-oss-v1-0.6b
git lfs pull
ls -lh model.safetensors
```

`model.safetensors` phải có kích thước khoảng 1,2 GB. Nếu file chỉ vài trăm byte,
bạn mới tải Git LFS pointer; chạy lại `git lfs pull`.

## 3. Chuẩn bị môi trường Conda `llm`

Nếu môi trường chưa tồn tại:

```bash
conda create -n llm python=3.12 -y
conda activate llm
python -m pip install -U pip
python -m pip install -U vllm
```

Nếu đã có môi trường `llm`:

```bash
conda activate llm
python -m pip install -U vllm
```

Kiểm tra:

```bash
vllm --version
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 4. Khởi động server

Script trong repo sẽ tự tìm Conda, kích hoạt môi trường `llm` và serve chính thư
mục model hiện tại:

```bash
chmod +x run-vllm.sh
./run-vllm.sh
```

Cấu hình mặc định tương đương:

```bash
vllm serve . \
  --runner pooling \
  --served-model-name harrier \
  --dtype auto \
  --gpu-memory-utilization 0.80 \
  --max-model-len 8192 \
  --host 127.0.0.1 \
  --port 8000
```

Không cần truyền `--load-format safetensors`; vLLM tự phát hiện định dạng weight.
`modules.json` và `1_Pooling/config.json` khai báo last-token pooling, còn module
`Normalize` yêu cầu L2-normalization cho embedding.

### Tùy chỉnh script

Mọi cấu hình cơ bản có thể override bằng biến môi trường:

```bash
PORT=9000 \
MAX_MODEL_LEN=4096 \
GPU_MEMORY_UTILIZATION=0.75 \
./run-vllm.sh
```

Các biến hỗ trợ:

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
| `CONDA_ENV` | `llm` | Tên môi trường Conda |
| `MODEL_DIR` | thư mục chứa script | Thư mục model |
| `SERVED_MODEL_NAME` | `harrier` | Tên dùng trong API |
| `HOST` | `127.0.0.1` | Địa chỉ listen |
| `PORT` | `8000` | Cổng HTTP |
| `DTYPE` | `auto` | Kiểu dữ liệu model |
| `GPU_MEMORY_UTILIZATION` | `0.80` | Phần VRAM tối đa vLLM sử dụng |
| `MAX_MODEL_LEN` | `8192` | Context length tối đa |

Tham số bổ sung được chuyển thẳng cho `vllm serve`. Ví dụ đặt API key khi mở
server ra mạng:

```bash
HOST=0.0.0.0 ./run-vllm.sh --api-key "your-secret-key"
```

## 5. Gọi OpenAI-compatible Embeddings API

### Embed query

Query retrieval cần instruction:

```bash
curl http://127.0.0.1:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "harrier",
    "input": [
      "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: cách cài Docker trên Ubuntu"
    ]
  }'
```

### Embed document

Document không thêm instruction:

```bash
curl http://127.0.0.1:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "harrier",
    "input": [
      "Docker có thể được cài trên Ubuntu từ kho phần mềm chính thức của Docker."
    ]
  }'
```

Mỗi kết quả là một vector 1.024 chiều đã được L2-normalize. Dùng cosine
similarity hoặc dot product để xếp hạng; với vector đã normalize, hai cách này
cho cùng thứ tự.

Prefix query khuyến nghị:

```text
Instruct: Given a web search query, retrieve relevant passages that answer the query
Query: <nội dung query>
```

## 6. Xử lý lỗi thường gặp

### CUDA out of memory

Giảm context và VRAM target:

```bash
MAX_MODEL_LEN=4096 GPU_MEMORY_UTILIZATION=0.75 ./run-vllm.sh
```

Đồng thời dừng các tiến trình khác đang dùng GPU và kiểm tra bằng `nvidia-smi`.

### `conda: command not found`

Script tự tìm các vị trí Miniconda/Anaconda thông dụng. Nếu Conda nằm ở vị trí
khác, source file `conda.sh` trước khi chạy:

```bash
source /duong-dan-conda/etc/profile.d/conda.sh
./run-vllm.sh
```

### Không tìm thấy weight

```bash
git lfs install
git lfs pull
ls -lh model.safetensors
```

### Chạy từ `/mnt/c` hoặc `/mnt/d` trong WSL chậm

Để đạt throughput tốt hơn, clone/copy repo vào filesystem Linux, ví dụ
`$HOME/models/harrier-oss-v1-0.6b`, thay vì serve trực tiếp từ ổ Windows.
