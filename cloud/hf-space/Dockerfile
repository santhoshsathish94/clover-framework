# Zero-Cost Hugging Face Space Dockerfile (Runs on Free `cpu-basic` 2 vCPU / 16 GB OR any GPU Space!)
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    CLOVER_POD_MODE=1 \
    CLOVER_POD_CONSOLE=1 \
    CLOVER_CUDA_GPUS=none \
    CLOVER_HG_CACHE=/tmp/clover-hg-cache \
    MODEL_NAME=lfm3-omni-2b

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc libgomp1 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy huggingface_hub hf_transfer tokenizers safetensors

WORKDIR /app
RUN git clone --depth 1 https://github.com/santhoshsathish94/clover-framework.git /app/repo && \
    chmod 0444 /app/repo/AGENTS.md && \
    python3 /app/repo/clover-ai-system/src/tools/clover_hg_serve.py \
      --model lfm3-omni-2b --gpus none --cache-dir /tmp/clover-hg-cache --build-only

ENV CLOVER_AGENTS_MD=/app/repo/AGENTS.md
EXPOSE 7860
CMD ["python3", "/app/repo/clover-ai-system/src/tools/clover_hg_serve.py", "--host", "0.0.0.0", "--port", "7860", "--gpus", "none", "--model", "lfm3-omni-2b"]
