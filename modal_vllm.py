"""Aegis detector VLM on Modal — mirrors the hp-15 (DGX Spark) serving stack so the
work migrates back to the Spark with zero drift.

PARITY with hp-15 (only the endpoint URL + GPU differ):
  - same model:        nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-FP8
  - same engine:       vLLM 0.22.1 (nightly cu130), same install order (torch cu130 -> vllm)
  - same base:         CUDA 13.0 + Ubuntu 24.04 + Python 3.12
  - same API surface:  OpenAI-compatible, served model name 'nemotron-nano-vl', same serve flags
  - GPU:               H100 (Hopper = native FP8, like the Spark's Blackwell — NOT A100/Ampere)

Deploy:   modal deploy modal_vllm.py
Endpoint: https://<workspace>--aegis-vllm-serve.modal.run/v1
Point Aegis at it (backend runs anywhere — Mac/cloud):
  AEGIS_VL_BACKEND=openai AEGIS_VL_MODEL=nemotron-nano-vl \
  AEGIS_VL_OPENAI_URL=https://<workspace>--aegis-vllm-serve.modal.run/v1 \
  bash serverctl.sh restart
Migrate back to the Spark = point AEGIS_VL_OPENAI_URL at http://localhost:8090/v1 and run
bash vllm_serve.sh there (already installed + CUDA-fixed). Same model, same flags, same outputs.
"""
import os
import subprocess

import modal

MODEL = os.environ.get("AEGIS_VLLM_MODEL", "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-FP8")
SERVED_NAME = os.environ.get("AEGIS_VLLM_SERVED", "nemotron-nano-vl")   # default identical to hp-15
PORT = 8000

# Mirror the hp-15 install: CUDA 13 / Ubuntu 24.04 / py3.12, torch cu130, then vLLM nightly cu130.
if os.environ.get("AEGIS_VLLM_IMAGE") == "qwen4":
    # Official vLLM image for Qwen4 (needs vLLM >= 0.36, unreleased as of 2026-12-10).
    # Modal looks for `python` on PATH; the vLLM image only ships python3.
    image = (
        modal.Image.from_registry("vllm/vllm-openai:qwen4")
        .dockerfile_commands(["RUN ln -sf $(command -v python3) /usr/local/bin/python"])
        .entrypoint([])
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
    )
elif os.environ.get("AEGIS_VLLM_IMAGE") == "nightly":
    # For checkpoints newer than the latest vLLM/Transformers releases (e.g. qwen4_moe, Dec 2026).
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .pip_install("vllm", pre=True, extra_index_url="https://wheels.vllm.ai/nightly")
        .pip_install("git+https://github.com/huggingface/transformers.git", "huggingface_hub[hf_transfer]")
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    )
elif os.environ.get("AEGIS_VLLM_IMAGE") == "pypi":
    # Docker-Hub-free build (Modal's own base + PyPI vLLM, CUDA bundled in the wheels).
    # Used when Docker Hub rate-limits the nvidia/cuda pull. Not the Spark-parity stack.
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("vllm", "huggingface_hub[hf_transfer]")
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    )
else:
    image = (
        modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
        .pip_install("torch", extra_index_url="https://download.pytorch.org/whl/cu130")
        .pip_install("vllm==0.22.1", extra_index_url="https://wheels.vllm.ai/nightly/cu130")
        .pip_install("huggingface_hub[hf_transfer]")
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    )

# The container re-imports this file without the deploy shell's env vars, so bake the choice into the
# image; otherwise the server silently falls back to the default model.
EXTRA_FLAGS = os.environ.get("AEGIS_VLLM_EXTRA", "")   # e.g. "--reasoning-parser qwen4"
image = image.env({"AEGIS_VLLM_MODEL": MODEL, "AEGIS_VLLM_SERVED": SERVED_NAME, "AEGIS_VLLM_EXTRA": EXTRA_FLAGS})
app = modal.App("aegis-vllm")
# Persist the ~12GB FP8 weights across cold starts so only the first run downloads them.
hf_cache = modal.Volume.from_name("aegis-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu=os.environ.get("AEGIS_VLLM_GPU", "H100"),   # H100 = native FP8 like the Spark; L4 (Ada) also runs FP8 and is ~6x cheaper
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("aegis-vllm-key")],   # VLLM_API_KEY: the endpoint is public, so require a key
    memory=int(os.environ.get("AEGIS_VLLM_MEMORY", "16384")),   # Qwen4 keeps a ~20 GB N-gram table in host RAM
    timeout=60 * 60,
    scaledown_window=300,            # stay warm 5 min after last request (avoids re-cold-start)
    max_containers=int(os.environ.get("AEGIS_VLLM_MAX_CONTAINERS", "1")),  # cap at 1 H100 during bursts
    # min_containers=1,              # uncomment for an always-on endpoint during the live demo
)
@modal.concurrent(max_inputs=24)     # vLLM continuous-batches concurrent camera frames
@modal.web_server(port=PORT, startup_timeout=15 * 60)  # first start downloads + loads the model
def serve():
    cmd = (
        f"vllm serve {MODEL} --host 0.0.0.0 --port {PORT} "
        f"--served-model-name {SERVED_NAME} --trust-remote-code "
        f"--max-model-len 8192 --limit-mm-per-prompt '{{\"image\":1}}' "
        f"--gpu-memory-utilization 0.90 --max-num-seqs 64 --api-key \"$VLLM_API_KEY\" {EXTRA_FLAGS}"   # L4: Mamba cache fits ~130 seqs; we send <=24
    )
    subprocess.Popen(cmd, shell=True)
