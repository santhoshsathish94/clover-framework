# Clover Universal HG Engine — Multi-Device, Hugging Face & Cloud Deployment (`cloud/`)

Run **Clover's 100% Native C11 SIMD + GPU `HG4-16R` / `K31H` Engine** (`Zero llama.cpp`, `Zero vLLM`, `Zero PyTorch`) across **any device or cloud** — serving pre-converted Clover HG models (`~4×` smaller memory) or **porting any Hugging Face `safetensors` model to HG format**:

| Hardware / Platform | Native Clover Backend | Status |
| --- | --- | --- |
| **Phone / Apple Silicon / Edge ARM64** | C11 `ARM64 NEON` (`vqtbl1q_s8` 1-cycle register `LUT16`) | Built-in (`universal_hg4_engine.c` & `lfm3_hg4_engine.c`) |
| **Intel / AMD Laptop & Server CPU** | C11 `AVX-512 VNNI+VBMI` -> `AVX2+FMA` -> `Scalar` | Built-in (`--gpus none`) |
| **NVIDIA GPUs** (`RTX 3090/4090/5090`, `A100`, `H100/H200`) | Native CUDA (`nvcc` `sm_80/86/89/90` `__shfl_sync + __dp4a`) | Built-in (`hg_cuda_accel.cu`) |
| **AMD GPUs** (`Instinct MI250/MI300X`, `Radeon RX 7900`) | Native ROCm / HIP (`hipcc` `-x hip` `hg_cuda_accel.cu`) | Built-in (`__HIP_PLATFORM_AMD__`) |
| **Hugging Face** (Endpoints, Spaces & Leaderboard) | `/repository` Custom Container + Free CPU Space ([`hf-space/`](./hf-space/README.md)) + [`eval_lm_harness.sh`](./eval_lm_harness.sh) | Built-in |
| **RunPod / Vast.ai / Any Docker Cloud** | `MODEL_NAME=<any HF repo or preset>` + `:8000` Web Console | Built-in ([`runpod/`](./runpod/pod-template.json), [`vastai/`](./vastai/template.json)) |

## Container Images
- **GitHub Container Registry (GHCR):** `ghcr.io/santhoshsathish94/clover-hg-engine:latest`
- **Docker Hub Mirror:** `santhoshsathish94/clover-hg-engine:latest` *(published automatically when `DOCKERHUB_USERNAME` + `DOCKERHUB_TOKEN` secrets are enabled in GitHub Actions)*

## 1. RunPod (GPU Pods & RunPod Hub)
- **Container Image:** `ghcr.io/santhoshsathish94/clover-hg-engine:latest`
- **Exposed Ports:** `8000/http` (OpenAI `/v1` API + Built-in HG Model Porter Web Console), `10200/tcp` (`tsock://` `4 B/token` binary socket)
- **Volume Mount:** `/workspace` (`50 GB+` recommended so converted HG models persist across restarts)
- **Environment Variables (vLLM-style):**
  - `MODEL_NAME=qwen3.6-35b-a3b` *(or `lfm3-omni-2b`, `nemotron-3.5-super-vl`, `console`, or **any Hugging Face repo ID** such as `Qwen/Qwen3-8B` or `meta-llama/Llama-3.2-3B-Instruct`)*
  - `HG_BITS=4` *(4 for `HG4-16R` `4.125 bpw`, or 2 for `HG2-16R` `2.125 bpw`)*
  - `OPENAI_API_KEY=` *(optional — leave blank for standard RunPod HTTPS proxy access, or set a key to enforce `Bearer` auth)*
- **RunPod Hub Specification:** [`.runpod/hub.json`](../.runpod/hub.json) & [`cloud/runpod/pod-template.json`](./runpod/pod-template.json)

## 2. Vast.ai (Public Template & `PROVISIONING_SCRIPT`)
- **Option A — Direct Container Image Template ([`cloud/vastai/template.json`](./vastai/template.json)):**
  - Image: `ghcr.io/santhoshsathish94/clover-hg-engine:latest`
  - Docker Options: `-p 8000:8000 -p 10200:10200 -e MODEL_NAME=qwen3.6-35b-a3b -e HG_BITS=4`
  - On-start: `python3 /app/clover-ai-system/src/tools/clover_docker_entry.py`
- **Option B — Drop-in `PROVISIONING_SCRIPT` on `vastai/base-image` ([`cloud/vastai/provisioning.sh`](./vastai/provisioning.sh)):**
  ```text
  PROVISIONING_SCRIPT=https://raw.githubusercontent.com/santhoshsathish94/clover-framework/main/cloud/vastai/provisioning.sh
  PORTAL_CONFIG=localhost:1111:11111:/:Instance Portal|localhost:8000:18000:/:Clover HG Engine
  MODEL_NAME=qwen3.6-35b-a3b
  ```

## 3. Modal.com (`$30/mo` Free Starter Credit — Scales to `$0` When Idle)
Anyone with a free Modal Starter account can launch Clover's `:8000` HG Web Console + OpenAI `/v1` API in one command (`min_containers=0`, per-second billing):
```bash
pip install modal && python -m modal setup
CLOVER_DEFAULT_MODEL=qwen3.6-35b-a3b CLOVER_MODAL_GPU=L40S modal serve cloud/modal_serve_hg.py
```

## 4. Zero-Credential / BYO-Account Guarantee
- Porting any Hugging Face model stores weights **only on your own Pod's `/workspace/hg-cache`**.
- Optional Hugging Face export in the `:8000` Web Console requires **your own `HF_TOKEN`** and **`<your-hf-username>/<repo>`**, and hard-blocks `Santhoshsathish94/*`.
