"""Access Health API on a Modal CPU container.

One process owns the camera sweep, the TfL poll, and the road graph. Per-query
BFS stays on networkx (see PERFORMANCE.md — cuGraph is slower at this graph
size). Vision and the operator briefing go to Nebius Token Factory.

Zone 1 only, scale to zero. The camera sweep runs only while the HUD is polling
(AEGIS_ACTIVE_WINDOW_S) and never re-classifies a camera inside AEGIS_CLASSIFY_TTL_S,
so an idle deployment makes no Nebius calls.

    modal secret create aegis-cloud-z1 NEBIUS_API_KEY=... TFL_APP_KEY=...
    modal deploy modal_api.py        # -> https://<WORKSPACE>--aegis-api.modal.run
    # First request after deploy builds the road graph + POIs (slow, needs TFL_APP_KEY
    # for stops) and commits them to Volume aegis-api-data; later cold starts reuse them.

HUD: in frontend/vercel.json replace <WORKSPACE> with your Modal workspace name, then
deploy frontend/ on Vercel. It rewrites /api and /thumbs to this app.
Override the vision model at deploy time: AEGIS_VL_MODEL=<model> modal deploy modal_api.py
Do not deploy modal_vllm.py or modal_ripple.py for this cut.
"""
import os

import modal

# Public catalog, 2026-09-27 (tokenfactory.nebius.com/api/public/models_info).
# Vision: GLM-5.3-Flash — cheap and fast enough for a six-way JamCam label.
# Briefing: same Nemotron Nano family the Spark served from llama.cpp.
VL_MODEL = os.environ.get("AEGIS_VL_MODEL", "zai-org/GLM-5.3-Flash")
BRIEFING_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B"
NEBIUS = "https://api.tokenfactory.nebius.com/v1"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements("requirements.txt")
    .env({
        "AEGIS_DATA_DIR": "/data",
        "AEGIS_BBOX": "51.488,-0.200,51.534,-0.068",   # TfL Zone 1 (lat_min,lon_min,lat_max,lon_max)
        "AEGIS_RIPPLE_RADIUS": "4500",
        "AEGIS_VL_OPENAI_URL": NEBIUS,
        "AEGIS_VL_MODEL": VL_MODEL,
        "AEGIS_BRIEFING_URL": NEBIUS,
        "AEGIS_BRIEFING_MODEL": BRIEFING_MODEL,
        "AEGIS_BRIEFING_MAX_TOKENS": "1500",
        # 8 cameras / 12s = 40 RPM, under Token Factory's published 60 RPM baseline.
        # No camera cap: the map shows every Zone 1 camera. The sweep still
        # classifies 8 at a time, so the rate limit does not grow with the map.
        "AEGIS_SWEEP_BATCH": "8",
        "AEGIS_BATCH_INTERVAL": "12",
        "AEGIS_CONCURRENCY": "4",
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
    secrets=[modal.Secret.from_name("aegis-cloud-z1")],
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
    from backend.main import app as fastapi
    return fastapi
