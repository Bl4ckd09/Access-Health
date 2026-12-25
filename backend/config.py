"""Central configuration for Aegis. All values overridable via environment."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

# --- Perception VLM (the detector) ---
# OpenAI-compatible serving only (vLLM / llama.cpp / any /v1 server). The VL model is
# served by vLLM at :8090 as "nemotron-nano-vl".
VL_MODEL = os.environ.get("AEGIS_VL_MODEL", "nemotron-nano-vl")    # served model name
VL_OPENAI_URL = os.environ.get("AEGIS_VL_OPENAI_URL", "http://localhost:8090/v1")
# Bearer token for a hosted OpenAI-compatible API (Nebius Token Factory).
# Unset on the Spark, where vLLM listens with no auth.
LLM_API_KEY = os.environ.get("NEBIUS_API_KEY") or os.environ.get("AEGIS_LLM_API_KEY", "")
# Key for the vision endpoint. Self-hosted vLLM uses its own key (VLLM_API_KEY); otherwise the Nebius key.
VL_API_KEY = os.environ.get("VLLM_API_KEY", "")   # empty -> fall back to LLM_API_KEY
# Sent as reasoning_effort to reasoning models when set (e.g. "low" for Qwen4: one label needs little thinking).
VL_REASONING_EFFORT = os.environ.get("AEGIS_VL_REASONING_EFFORT", "")

# --- Operator-briefing text model (NVIDIA Nemotron on llama.cpp) ---
# Nemotron-3-Nano-30B is served by llama.cpp at :30000 (OpenAI-compatible). It is a reasoning
# model, so give it enough tokens for the think trace + answer; we read message.content.
BRIEFING_URL = os.environ.get("AEGIS_BRIEFING_URL", "http://localhost:30000/v1")
BRIEFING_MODEL = os.environ.get("AEGIS_BRIEFING_MODEL", "nemotron-3-nano-30b")
BRIEFING_MAX_TOKENS = int(os.environ.get("AEGIS_BRIEFING_MAX_TOKENS", "900"))

# --- TfL open data endpoints (Open Government Licence) ---
TFL_APP_KEY = os.environ.get("TFL_APP_KEY", "")  # optional; raises rate limits
JAMCAM_LIST_URL = "https://api.tfl.gov.uk/Place/Type/JamCam"
DISRUPTION_URL = "https://api.tfl.gov.uk/Road/all/Disruption"

# --- Ripple cascade engine ---
# If set, the backend proxies /api/cascade to a remote GPU engine (e.g. the Modal
# cuGraph service). Unset on the DGX Spark → the local engine runs (cuGraph on-box).
RIPPLE_URL = os.environ.get("AEGIS_RIPPLE_URL", "")

# Per-query BFS backend: "auto" | "cpu" | "gpu". Benchmarks (PERFORMANCE.md) show that
# at our graph size a single cuGraph BFS (~27 ms kernel launch + device→host copy) is
# ~275× slower than networkx with an early cutoff (~0.1 ms), and concurrent cuGraph BFS
# oversubscribe the shared GPU. So per-query BFS defaults to CPU; the GPU is reserved for
# the one-time betweenness build. "auto" uses GPU only above GPU_BFS_MIN_NODES, where
# cuGraph's parallelism finally wins. Betweenness centrality always uses the GPU if present.
RIPPLE_BFS_BACKEND = os.environ.get("AEGIS_RIPPLE_BFS", "auto").lower()   # auto|cpu|gpu
RIPPLE_GPU_BFS_MIN_NODES = int(os.environ.get("AEGIS_RIPPLE_GPU_BFS_MIN_NODES", "200000"))

# --- Detection loop ---
# CAMERA_LIMIT caps the camera *universe* shown on the map (None = all ~795 available).
# The detector classifies a ROLLING WINDOW over that universe: SWEEP_BATCH cameras every
# BATCH_INTERVAL seconds, cycling through all of them — so the whole London network is on
# the map while GPU cost stays flat (bounded per-batch) instead of scaling to N per sweep.
CAMERA_LIMIT = int(os.environ["AEGIS_CAMERA_LIMIT"]) if os.environ.get("AEGIS_CAMERA_LIMIT") else None
DETECT_CONCURRENCY = int(os.environ.get("AEGIS_CONCURRENCY", "8"))   # parallel VL calls in flight
FETCH_CONCURRENCY = int(os.environ.get("AEGIS_FETCH_CONCURRENCY", "8"))    # bounded TfL fetches
REDACT_CONCURRENCY = int(os.environ.get("AEGIS_REDACT_CONCURRENCY", "1"))  # 1 blur worker on 0.5 CPU
SWEEP_BATCH = int(os.environ.get("AEGIS_SWEEP_BATCH", "40"))         # cameras classified per rolling batch
BATCH_INTERVAL_SECONDS = float(os.environ.get("AEGIS_BATCH_INTERVAL", "12"))  # gap between batches (Nebius default)
POLL_INTERVAL_SECONDS = int(os.environ.get("AEGIS_POLL_INTERVAL", "180"))  # disruptions feed refresh
VL_TIMEOUT_SECONDS = float(os.environ.get("AEGIS_VL_TIMEOUT", "120"))


def is_nebius_vl() -> bool:
    """True when vision calls target Nebius Token Factory (60 RPM baseline)."""
    host = (urlparse(VL_OPENAI_URL).hostname or "").lower()
    return host == "nebius.com" or host.endswith(".nebius.com")


def effective_batch_interval() -> float:
    """Honor explicit AEGIS_BATCH_INTERVAL; otherwise pace at 12s for Nebius and 1s for self-hosted vLLM."""
    if os.environ.get("AEGIS_BATCH_INTERVAL"):
        return BATCH_INTERVAL_SECONDS
    return BATCH_INTERVAL_SECONDS if is_nebius_vl() else min(BATCH_INTERVAL_SECONDS, 1.0)

# --- Zone 1 filter + on-demand sweep (cost control) ---
def parse_bbox(raw: str | None) -> tuple[float, float, float, float] | None:
    """\"lat_min,lon_min,lat_max,lon_max\" -> tuple, or None when unset/blank."""
    if not raw or not raw.strip():
        return None
    lat_min, lon_min, lat_max, lon_max = (float(x) for x in raw.split(","))
    if lat_min > lat_max or lon_min > lon_max:
        raise ValueError(f"AEGIS_BBOX min exceeds max: {raw!r}")
    return lat_min, lon_min, lat_max, lon_max


def in_bbox(lat: float, lon: float, bbox: tuple[float, float, float, float] | None = None) -> bool:
    """True if inside bbox (defaults to config.BBOX); always True when no bbox is set."""
    bbox = BBOX if bbox is None else bbox
    if bbox is None:
        return True
    return bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]


BBOX = parse_bbox(os.environ.get("AEGIS_BBOX"))
# The sweep only runs while an /api/* GET arrived within this many seconds.
ACTIVE_WINDOW_SECONDS = float(os.environ.get("AEGIS_ACTIVE_WINDOW_S", "600"))
# A camera whose last result is younger than this is never re-classified.
# An incident whose last successful check is older than this is treated as unknown (see store.incidents).
STALE_AFTER_SECONDS = float(os.environ.get("AEGIS_STALE_AFTER_S", "1800"))
CLASSIFY_TTL_SECONDS = float(os.environ.get("AEGIS_CLASSIFY_TTL_S", "600"))

# --- Disruption cross-reference (lead-time insight) ---
MATCH_RADIUS_M = float(os.environ.get("AEGIS_MATCH_RADIUS_M", "300"))
# Only credit a "lead time" if our detection is within this many seconds before the
# official update (avoids matching stale, unrelated disruptions).
MATCH_TIME_WINDOW_S = float(os.environ.get("AEGIS_MATCH_WINDOW_S", str(6 * 3600)))

# --- Briefing ---
# The HUD no longer shows the briefing; off by default so it spends no model calls.
BRIEFING_ENABLED = os.environ.get("AEGIS_BRIEFING_ENABLED", "0") == "1"
BRIEFING_INTERVAL_SECONDS = int(os.environ.get("AEGIS_BRIEFING_INTERVAL", "120"))

# --- Categories (fixed enum the VL model must choose from) ---
CATEGORIES = ["clear", "collision", "lane_blocked", "emergency", "hazard", "standstill", "roadworks", "obscured"]
# Anything not "clear" / "obscured" is an actionable incident. Ordinary busy traffic is "clear" on purpose.
# Output budget per vision call. GLM-5.3-Flash and Nemotron reason before answering; at 400 tokens
# the reasoning used the whole budget and ~20-40% of calls returned no label (eval, 2026-12-09).
VL_MAX_TOKENS = int(os.environ.get("AEGIS_VL_MAX_TOKENS", "1500"))

# Hard spending cap: paid model calls per UTC day (vision + briefing). At ~1k tokens/image on
# GLM-5.3-Flash this is roughly $0.50-1.50 a day at most. Calls past the cap are not made.
DAILY_CALL_CAP = int(os.environ.get("AEGIS_DAILY_CALL_CAP", "3000"))

INCIDENT_CATEGORIES = {"collision", "lane_blocked", "emergency", "hazard", "standstill", "roadworks"}

# --- Storage ---
DATA_DIR = Path(os.environ.get("AEGIS_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
INCIDENTS_JSONL = DATA_DIR / "incidents.jsonl"
SNAPSHOT_DIR = DATA_DIR / "snapshots"        # offline-demo fallback frames

# --- Replay / offline mode (demo fallback if venue network dies) ---
REPLAY_MODE = os.environ.get("AEGIS_REPLAY", "0") == "1"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
