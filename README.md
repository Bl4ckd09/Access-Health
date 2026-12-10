# Access Health

Live road incidents in central London, spotted by AI on TfL traffic cameras. People and number plates are blurred before the AI sees a frame, and no camera image is stored.

**Live:** https://access-health-seven.vercel.app

![Access Health: map of central London with an incident panel showing a blurred live camera frame](docs/images/access-health-live.jpg)

Winner, Hack for Impact London Hackathon 2026 (NVIDIA × UK Gov DSIT), and the UK Government Open-Source AI Builder Pack & NVIDIA DGX Spark. Built by Sun Hwang · [GitHub](https://github.com/Bl4ckd09) · [LinkedIn](https://www.linkedin.com/in/sunjhwang)

## What it does

- Watches about 450 TfL JamCam cameras across Zones 1 and 2.
- Labels each frame as one of: collision, lane blocked, emergency on scene, flooding or hazard, standstill traffic, roadworks, camera unclear, or clear. Busy traffic that is still moving counts as clear.
- Compares each incident with TfL's official disruption feed and flags the ones TfL has not logged yet.
- Shows how long an incident has been going and when the camera was last checked. Labels older than 30 minutes are re-checked or hidden.

## How it works

```mermaid
flowchart TB
    tfl["TfL JamCam API<br/>352×288 JPEG per camera"]
    subgraph server["Modal CPU app: aegis-api (FastAPI, scale to zero)"]
        sweep["On-demand sweep<br/>only while someone is viewing<br/>11 cameras per 12 s, overlapped"]
        blur["Privacy pass<br/>NanoDet-Plus ONNX on OpenCV<br/>blurs people + plate band of vehicles<br/>fails closed: undecodable frame is dropped"]
        drop(["raw frame discarded<br/>(memory only)"])
        store["Labels only<br/>first_seen · last_checked · category<br/>saved to Modal Volume every 60 s"]
        cap["Daily call cap<br/>6,000 model calls per UTC day"]
    end
    subgraph gpu["Modal GPU app: aegis-vllm (H100, scale to zero)"]
        vlm["Qwen4-35B-A3B FP8 on vLLM<br/>JSON-schema output · reasoning_effort low<br/>API key required"]
    end
    feed["TfL Road Disruption feed"]
    hud["HUD on Vercel<br/>Leaflet + OpenStreetMap<br/>/api/* rewritten to Modal"]

    tfl --> sweep --> blur
    blur --> drop
    blur -- "blurred frame only" --> vlm
    vlm -- "one label" --> store
    cap -. "guards" .-> vlm
    feed -- "compare: seen before TfL?" --> store
    store --> hud
    hud -- "click a camera: fetch, blur, return<br/>Cache-Control: no-store" --> blur
```

## Privacy

| Rule | How it is enforced |
|---|---|
| The AI never sees an unblurred frame | `backend/privacy.py` runs before every model call and every frame sent to the browser |
| No camera image is stored | Frames stay in memory. Only labels are saved. The old `/thumbs` folder was removed |
| Fail closed | If a frame cannot be decoded or the detector errors, the frame is dropped |
| Honest limit | NanoDet misses some very small or night-time pedestrians, so the claim is "detected people are blurred" |

The detector is NanoDet-Plus from the OpenCV Model Zoo (Apache 2.0). See `backend/weights/NOTICE.md`.

## Model choice

All models used the same prompt and the same 96 hand-labelled frames (72 clear, 12 roadworks, 12 camera unclear), three runs each. The harness is `eval/modal_eval.py`. Labels are in `eval/labels_big.json`. Frames stay local.

| Model | Accuracy | Roadworks found | False alarms (72 clear) | Speed per frame |
|---|---|---|---|---|
| Qwen4-35B-A3B (self-hosted, H100), in use | 95%, 95%, 95% | 11/12 each run | 2 each run | 1.0 s |
| GLM-5.3-Flash (Nebius API) | 93–96% | 10–11/12 | 0–3 | 3.9 s |
| Qwen3.8-27B (Nebius API) | 85–88% | 9–10/12 | 7–9 | 1.8 s |
| Inkling-2-Mini (self-hosted, H100) | 71–73% | 2/12 | 0–1 | 0.6 s |

One bug the eval caught: reasoning models returned no label for 20–40% of frames because the output limit (400 tokens) was used up by their reasoning. The limit is now 1,500 (`AEGIS_VL_MAX_TOKENS`).

## Cost controls

- The sweep only runs while someone has the page open, and stops 10 minutes after the last visit.
- Both Modal apps scale to zero. The GPU shuts down about 15 minutes after the last visitor.
- A daily cap on model calls is saved to the volume, so a restart cannot reset it.
- Modal workspace budget is a hard monthly limit.

## Run and deploy

Secrets (Modal): `aegis-cloud` with `TFL_APP_KEY` (and `NEBIUS_API_KEY` if you use the Nebius route), and `aegis-vllm-key` with `VLLM_API_KEY`.

```bash
# 1. Vision model on a GPU (Qwen4 needs vLLM's dedicated image)
AEGIS_VLLM_GPU=H100 AEGIS_VLLM_IMAGE=qwen4 AEGIS_VLLM_MODEL=Qwen/Qwen4-35B-A3B-FP8 \
AEGIS_VLLM_SERVED=qwen4-a3b AEGIS_VLLM_MEMORY=32768 AEGIS_VLLM_EXTRA="--reasoning-parser qwen4" \
  modal deploy modal_vllm.py

# 2. API (CPU)
modal deploy modal_api.py

# 3. HUD
cd frontend && npx vercel deploy --prod

# Tests
.venv/bin/python -m pytest -q tests
```

To use the Nebius API instead of the GPU, set `AEGIS_VL_MODEL=zai-org/GLM-5.3-Flash` and `AEGIS_VL_URL=https://api.tokenfactory.nebius.com/v1`, then redeploy `modal_api.py`.

## Repository layout

```
backend/            FastAPI app: camera sweep, privacy pass, labels, TfL feed matching
backend/privacy.py  NanoDet person and vehicle detection + blur (fails closed)
backend/weights/    NanoDet ONNX model, licence and notice
frontend/           HUD (Leaflet), Vercel config with /api rewrite
modal_api.py        Modal CPU app serving the API
modal_vllm.py       Modal GPU app serving the vision model with vLLM
eval/               model comparison harness and labels
tests/              privacy, on-demand sweep, staleness and cost-cap tests
docs/hackathon-version.md   the original hackathon README (DGX Spark, road-graph engine)
```

## History

The hackathon version ran on a single NVIDIA DGX Spark and also scored how road disruptions affect access to local shops with a road-graph engine. That version is described in [docs/hackathon-version.md](docs/hackathon-version.md). This branch (`zone2-live`) focuses on live incident detection with privacy built in.
