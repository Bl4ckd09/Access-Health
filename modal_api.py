"""Access Health API on a Modal CPU container.

One process owns the camera sweep, the TfL poll, and the road graph. Per-query
BFS stays on networkx (see PERFORMANCE.md — cuGraph is slower at this graph
size). Vision and the operator briefing go to Nebius Token Factory.

Zone 1 only, scale to zero. The camera sweep runs only while the HUD is polling
(AEGIS_ACTIVE_WINDOW_S) and never re-classifies a camera inside AEGIS_CLASSIFY_TTL_S,
so an idle deployment makes no Nebius calls.

    modal secret create aegis-cloud NEBIUS_API_KEY=... TFL_APP_KEY=...
    modal deploy modal_api.py        # -> https://<WORKSPACE>--aegis-api.modal.run
    # First request after deploy builds the road graph + POIs (slow, needs TFL_APP_KEY
    # for stops) and commits them to Volume aegis-api-data; later cold starts reuse them.

HUD: in frontend/vercel.json replace <WORKSPACE> with your Modal workspace name, then
deploy frontend/ on Vercel. It rewrites /api and /thumbs to this app.
Override the vision model at deploy time: AEGIS_VL_MODEL=<model> modal deploy modal_api.py
Do not deploy modal_vllm.py or modal_ripple.py for this cut.
"""
import os
from urllib.parse import urlparse

import modal

# Public catalog, 2026-09-27 (tokenfactory.nebius.com/api/public/models_info).
# Vision: GLM-5.3-Flash — cheap and fast enough for a six-way JamCam label.
# Briefing: same Nemotron Nano family the Spark served from llama.cpp.
VL_MODEL = os.environ.get("AEGIS_VL_MODEL", "qwen4-a3b")   # self-hosted on Modal H100 (modal_vllm.py); was zai-org/GLM-5.3-Flash on Nebius
BRIEFING_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B"
NEBIUS = "https://api.tokenfactory.nebius.com/v1"

VL_URL = os.environ.get("AEGIS_VL_URL", "https://cursorhackathon--aegis-vllm-serve.us-east.modal.run/v1")
_VL_HOST = (urlparse(VL_URL).hostname or "").lower()
IS_NEBIUS_VL = _VL_HOST == "nebius.com" or _VL_HOST.endswith(".nebius.com")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements("requirements.txt")
    .env({
        "AEGIS_DATA_DIR": "/data",
        "AEGIS_BBOX": "51.450,-0.270,51.572,0.005",   # approx. TfL Zones 1-2 (lat_min,lon_min,lat_max,lon_max)
        "AEGIS_RIPPLE_RADIUS": "4500",
        "AEGIS_VL_OPENAI_URL": VL_URL,
        "AEGIS_VL_REASONING_EFFORT": "low",
        "AEGIS_VL_TIMEOUT": "600",   # first call after idle waits for the GPU to boot (~4-8 min)
        "AEGIS_VL_MODEL": VL_MODEL,
        "AEGIS_BRIEFING_URL": NEBIUS,
        "AEGIS_BRIEFING_MODEL": BRIEFING_MODEL,
        "AEGIS_BRIEFING_MAX_TOKENS": "1500",
        # Apply the 12s 60-RPM throttle only for Nebius; self-hosted vLLM bursts at 8 VLM / 1 redact worker.
        "AEGIS_SWEEP_BATCH": "11" if IS_NEBIUS_VL else "16",
        "AEGIS_BATCH_INTERVAL": "12" if IS_NEBIUS_VL else "1",
        "AEGIS_DAILY_CALL_CAP": "6000",  # ~$1-3/day at most (Sun, 2026-12-09)
        "AEGIS_CONCURRENCY": "11" if IS_NEBIUS_VL else "8",
        "AEGIS_FETCH_CONCURRENCY": "8",
        "AEGIS_REDACT_CONCURRENCY": "1",
        "AEGIS_UI_REV": "esri-dark",
    })
    .add_local_dir("backend", remote_path="/root/backend")
    .add_local_dir("frontend", remote_path="/root/frontend")
)

app = modal.App("aegis-api")
vol = modal.Volume.from_name("aegis-api-data", create_if_missing=True)


@app.function(
    image=image,
    cpu=0.5,
    memory=2048,
    timeout=900,
    volumes={"/data": vol},
    secrets=[modal.Secret.from_name("aegis-cloud"), modal.Secret.from_name("aegis-vllm-key")],
    min_containers=0,
    max_containers=1,
    scaledown_window=900,
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label="aegis-api")
def api():
    import sys
    sys.path.insert(0, "/root")
    try:
        from backend import ripple
    except Exception as e:
        print(f"[modal] ripple import failed: {e}")
    else:
        original = ripple.engine.load

        def load_and_commit():
            original()
            try:
                vol.commit()
                print("[modal] ripple cache committed")
            except Exception as e:
                print(f"[modal] volume commit failed: {e}")

        ripple.engine.load = load_and_commit
    from backend import main as backend_main
    backend_main.state.on_persist = vol.commit   # saved labels survive scale-to-zero
    return backend_main.app
