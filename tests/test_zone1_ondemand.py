"""Zone 1 bbox filter and the on-demand sweep gate. No network."""
import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from backend import config, tfl, vl
from backend.detector import Detector
from backend.disruptions import DisruptionPoller
from backend.models import Camera
from backend.store import IncidentStore

Z1 = "51.488,-0.200,51.534,-0.068"


def cam(i, lat=51.51, lon=-0.12):
    return Camera(id=f"C{i}", name=f"cam{i}", lat=lat, lon=lon, view=None,
                  available=True, image_url="http://x/img.jpg")


def test_parse_bbox():
    assert config.parse_bbox(None) is None
    assert config.parse_bbox("") is None
    assert config.parse_bbox(Z1) == (51.488, -0.200, 51.534, -0.068)
    with pytest.raises(ValueError):
        config.parse_bbox("52,0,51,1")


def test_in_bbox(monkeypatch):
    b = config.parse_bbox(Z1)
    assert config.in_bbox(51.51, -0.12, b)
    assert not config.in_bbox(51.60, -0.12, b)     # north of zone 1
    assert not config.in_bbox(51.51, -0.30, b)     # west of zone 1
    monkeypatch.setattr(config, "BBOX", None)
    assert config.in_bbox(0, 0)                    # unset -> everything


import cv2 as _cv2
import numpy as _np
_JPEG = _cv2.imencode(".jpg", _np.full((288, 352, 3), 90, _np.uint8))[1].tobytes()
_JPEG_ALT = _cv2.imencode(".jpg", _np.full((288, 352, 3), 140, _np.uint8))[1].tobytes()


def test_invalid_frame_is_dropped(monkeypatch):
    from backend import privacy
    assert privacy.redact(b"jpg") is None


def _fetch(monkeypatch, bbox):
    monkeypatch.setattr(config, "BBOX", config.parse_bbox(bbox))
    data = [
        {"id": "in", "commonName": "in", "lat": 51.51, "lon": -0.12,
         "additionalProperties": [{"key": "imageUrl", "value": "http://x/a.jpg"}]},
        {"id": "out", "commonName": "out", "lat": 51.70, "lon": -0.12,
         "additionalProperties": [{"key": "imageUrl", "value": "http://x/b.jpg"}]},
    ]
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=data)))
    return asyncio.run(tfl.fetch_cameras(client))


def test_fetch_cameras_filters_by_bbox(monkeypatch):
    assert [c.id for c in _fetch(monkeypatch, Z1)] == ["in"]


def test_fetch_cameras_unset_keeps_all(monkeypatch):
    assert sorted(c.id for c in _fetch(monkeypatch, None)) == ["in", "out"]


class FakeState:
    def __init__(self, cams, active):
        self.client = object()
        self.available = cams
        self.active = active

    def is_active(self):
        return self.active


@pytest.fixture
def rig(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "INCIDENTS_JSONL", tmp_path / "i.jsonl")
    monkeypatch.setattr(config, "SWEEP_BATCH", 10)
    monkeypatch.setattr(config, "CLASSIFY_TTL_SECONDS", 600)
    nebius = AsyncMock(return_value={"category": "clear", "confidence": 0.9, "description": "ok"})
    monkeypatch.setattr(vl, "classify_frame", nebius)          # mocked Nebius client
    monkeypatch.setattr(tfl, "get_frame", AsyncMock(return_value=_JPEG))  # real JPEG: privacy.redact drops non-images

    def make(active, n=3):
        st = FakeState([cam(i) for i in range(n)], active)
        return st, Detector(st, IncidentStore())

    return make, nebius


def test_idle_makes_no_calls(rig):
    make, nebius = rig
    _, det = make(active=False)
    assert asyncio.run(det.tick()) == 0
    nebius.assert_not_called()


def test_active_classifies(rig):
    make, nebius = rig
    _, det = make(active=True)
    assert asyncio.run(det.tick()) == 3
    assert nebius.call_count == 3


def test_ttl_respected(rig, monkeypatch):
    make, nebius = rig
    _, det = make(active=True)
    asyncio.run(det.tick())
    assert nebius.call_count == 3
    asyncio.run(det.tick())                       # all fresh -> no new calls
    assert nebius.call_count == 3
    # age the results past the TTL with a new frame -> re-classified
    for k in det.store._classified_mono:
        det.store._classified_mono[k] -= 601
    monkeypatch.setattr(tfl, "get_frame", AsyncMock(return_value=_JPEG_ALT))
    asyncio.run(det.tick())
    assert nebius.call_count == 6


def test_dedup_skips_blur_and_vlm_on_identical_bytes_past_ttl(rig, monkeypatch):
    from backend import privacy
    make, nebius = rig
    _, det = make(active=True, n=1)
    asyncio.run(det.tick())
    assert nebius.call_count == 1
    assert det.store.dedup_hits == 0

    # Rig mock classifies as "clear"; use an incident category so staleness is observable.
    det.store.states["C0"]["category"] = "roadworks"
    before = dict(det.store.states["C0"])
    # Age past both TTL (600s) and STALE_AFTER_SECONDS (1800s)
    det.store._classified_mono["C0"] -= 1900
    det.store.states["C0"] = _aged(before, 40)
    aged_snapshot = dict(det.store.states["C0"])
    assert det.store.incidents() == []
    assert det.store.category_map() == {}

    redact_spy = AsyncMock()
    def _fail_if_called(_img):
        redact_spy()
        return (_JPEG, 0)
    monkeypatch.setattr(privacy, "redact", _fail_if_called)

    asyncio.run(det.tick())
    assert nebius.call_count == 1                 # VLM skipped
    assert redact_spy.call_count == 0             # blur skipped
    assert det.store.dedup_hits == 1
    assert det.store.states["C0"]["first_seen"] == aged_snapshot["first_seen"]
    assert det.store.states["C0"]["last_classified"] == aged_snapshot["last_classified"]
    assert det.store.states["C0"]["last_checked"] > aged_snapshot["last_checked"]
    assert [s["camera_id"] for s in det.store.incidents()] == ["C0"]
    assert det.store.category_map() == {"C0": "roadworks"}
    # Poll deadline advanced: immediate next tick does not re-fetch
    assert asyncio.run(det.tick()) == 0
    # Dedup hits keep the incident visible past STALE_AFTER_SECONDS
    assert [s["camera_id"] for s in det.store.incidents()] == ["C0"]
    assert det.store.category_map() == {"C0": "roadworks"}


def test_dedup_misses_on_changed_bytes_or_classifier_config(rig, monkeypatch):
    make, nebius = rig
    _, det = make(active=True, n=1)
    asyncio.run(det.tick())
    assert nebius.call_count == 1

    # Same bytes, different classifier config -> must classify
    det.store._classified_mono["C0"] -= 601
    monkeypatch.setattr(config, "VL_REASONING_EFFORT", "high")
    asyncio.run(det.tick())
    assert nebius.call_count == 2

    # Different bytes, same config -> must classify
    det.store._classified_mono["C0"] -= 601
    monkeypatch.setattr(tfl, "get_frame", AsyncMock(return_value=_JPEG_ALT))
    asyncio.run(det.tick())
    assert nebius.call_count == 3


def test_failed_inference_does_not_commit_dedup_key(rig, monkeypatch):
    make, _ = rig
    flaky = AsyncMock(side_effect=[None, {"category": "clear", "confidence": 0.9, "description": "ok"}])
    monkeypatch.setattr(vl, "classify_frame", flaky)
    _, det = make(active=True, n=1)
    asyncio.run(det.tick())
    assert flaky.call_count == 1
    assert det.store.dedup_hits == 0
    # Same frame must retry on next tick because previous inference failed
    asyncio.run(det.tick())
    assert flaky.call_count == 2
    assert det.store.classifications == 1


def test_window_goes_idle(rig):
    make, nebius = rig
    st, det = make(active=True)
    asyncio.run(det.tick())
    n = nebius.call_count
    st.active = False                             # window expired
    for k in det.store._classified_mono:
        det.store._classified_mono[k] -= 601
    assert asyncio.run(det.tick()) == 0
    assert nebius.call_count == n


def test_appstate_active_window(monkeypatch):
    from backend.main import AppState
    s = AppState()
    assert not s.is_active()                      # never requested
    s.touch()
    assert s.is_active()
    monkeypatch.setattr(config, "ACTIVE_WINDOW_SECONDS", -1)
    assert not s.is_active()


def test_api_get_marks_active_but_not_other_paths():
    from fastapi.testclient import TestClient
    from backend.main import app, state
    state.last_api_request = None
    # bare client (no lifespan) so no network/startup work runs
    c = TestClient(app)
    c.get("/not-api")
    assert state.last_api_request is None
    r1 = c.get("/api/health")
    assert r1.status_code == 200
    assert "dedup_hits" in r1.json() and "classifications" in r1.json() and "sweep_timing" in r1.json()
    assert state.last_api_request is None
    c.get("/api/health/")
    assert state.last_api_request is None
    c.get("/api/states")
    assert state.is_active()


def test_daily_cap_blocks_calls(monkeypatch):
    """At the cap, _post_chat returns 503 without calling the model."""
    from backend import vl
    monkeypatch.setattr(config, "DAILY_CALL_CAP", 2)
    vl._budget.update(day=None, calls=0)
    client = AsyncMock()
    client.post = AsyncMock(return_value=vl.httpx.Response(200, json={}))
    codes = [asyncio.run(vl._post_chat(client, "http://x", {})).status_code for _ in range(3)]
    assert codes == [200, 200, 503]
    assert client.post.call_count == 2
    assert vl.budget() == {"calls_today": 2, "daily_cap": 2}


def test_labels_survive_restart(tmp_path, monkeypatch):
    """Saved labels (no images) are restored by a fresh store, and invalid rows are ignored."""
    from backend.store import IncidentStore
    from backend.models import Camera
    s1 = IncidentStore()
    cam = Camera(id="c1", name="Bank", lat=51.51, lon=-0.09, image_url="x", available=True)
    s1.record(cam, {"category": "collision", "confidence": 0.9, "description": "two cars"})
    assert s1.dirty
    saved = s1.dump()
    assert not s1.dirty and all("jpg" not in str(v) for v in saved[0].values() if v)
    s2 = IncidentStore()
    s2.restore(saved + [{"camera_id": "bad", "category": "not-a-category"}])
    assert [x["camera_id"] for x in s2.incidents()] == ["c1"]
    assert s2.fresh_count(600) == 0  # restored labels are not fresh: they get re-checked


def _cam(i="c1"):
    from backend.models import Camera
    return Camera(id=i, name="Bank", lat=51.51, lon=-0.09, image_url="x", available=True)


def _aged(state, minutes):
    from datetime import datetime, timedelta, timezone
    t = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
    return {**state, "last_checked": t, "detected_at": t, "first_seen": state.get("first_seen", t)}


def test_ongoing_incident_keeps_first_seen_after_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INCIDENTS_JSONL", tmp_path / "i.jsonl")
    result = {"category": "roadworks", "confidence": 0.8, "description": "cones"}
    s = IncidentStore()
    a = _aged(s.record(_cam(), result), 120)
    a["first_seen"] = a["last_checked"]
    restarted = IncidentStore()
    restarted.restore([a])
    b = restarted.record(_cam(), result)
    assert a["first_seen"] == b["first_seen"] != b["last_checked"]


def test_resolved_incident_disappears():
    from backend.store import IncidentStore
    s = IncidentStore()
    s.record(_cam(), {"category": "collision", "confidence": 0.9, "description": "x"})
    s.record(_cam(), {"category": "clear", "confidence": 0.9, "description": "x"})
    assert s.incidents() == []


def test_stale_restored_incident_hidden_before_retry(monkeypatch):
    monkeypatch.setattr(config, "REPLAY_MODE", False)
    monkeypatch.setattr(config, "STALE_AFTER_SECONDS", 1800)
    s = IncidentStore()
    s.restore([_aged({"camera_id": "c1", "category": "roadworks"}, 120)])
    assert s.incidents() == []
    assert s.category_map() == {}
    assert s.stale_hidden_count() == 1
    assert DisruptionPoller(None, s).summary()["not_in_feed"] == 0

    s.mark_attempt("c1")
    s.record_failure("c1", "model")
    assert s.incidents() == []
    assert s.category_map() == {}
    assert s.stale_hidden_count() == 1


@pytest.mark.parametrize(("replay", "age_minutes"), [(False, 5), (True, 120)])
def test_visible_label_within_limit_or_in_replay(monkeypatch, replay, age_minutes):
    monkeypatch.setattr(config, "REPLAY_MODE", replay)
    monkeypatch.setattr(config, "STALE_AFTER_SECONDS", 1800)
    label = _aged({"camera_id": "c1", "category": "roadworks"}, age_minutes)
    s = IncidentStore()
    if replay:
        s.seed([label])
    else:
        s.restore([label])
    assert s.incidents() == [label]
    assert s.category_map() == {"c1": "roadworks"}
    assert s.stale_hidden_count() == 0


def test_effective_batch_interval_nebius_vs_vllm(monkeypatch):
    monkeypatch.delenv("AEGIS_BATCH_INTERVAL", raising=False)
    monkeypatch.setattr(config, "BATCH_INTERVAL_SECONDS", 12.0)
    monkeypatch.setattr(config, "VL_OPENAI_URL", "https://api.tokenfactory.nebius.com/v1")
    assert config.is_nebius_vl()
    assert config.effective_batch_interval() == 12.0
    monkeypatch.setattr(config, "VL_OPENAI_URL", "https://cursorhackathon--aegis-vllm-serve.us-east.modal.run/v1")
    assert not config.is_nebius_vl()
    assert config.effective_batch_interval() == 1.0
    monkeypatch.setenv("AEGIS_BATCH_INTERVAL", "5")
    monkeypatch.setattr(config, "BATCH_INTERVAL_SECONDS", 5.0)
    assert config.effective_batch_interval() == 5.0


def test_stage_timings_and_inflight_dedup(rig, monkeypatch):
    make, _ = rig
    gate = asyncio.Event()
    calls = 0

    async def slow_classify(_client, _img):
        nonlocal calls
        calls += 1
        await gate.wait()
        return {"category": "clear", "confidence": 0.9, "description": "ok"}

    monkeypatch.setattr(vl, "classify_frame", slow_classify)
    _, det = make(active=True, n=1)
    c0 = det.state.available[0]

    async def run_overlap():
        t1 = asyncio.create_task(det._classify_one(c0))
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(det._classify_one(c0))
        gate.set()
        await asyncio.gather(t1, t2)

    asyncio.run(run_overlap())
    assert calls == 1
    ts = det.timing_summary()
    assert ts["fetch_n"] == 1 and ts["redact_n"] == 1 and ts["vl_n"] == 1
    assert ts["vl_avg_ms"] >= 0.0


def test_modal_vllm_caps_max_containers():
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "modal_vllm.py").read_text()
    assert 'max_containers=int(os.environ.get("AEGIS_VLLM_MAX_CONTAINERS", "1"))' in src
    assert 'os.environ.get("AEGIS_VLLM_MODEL", "Qwen/Qwen4-35B-A3B-FP8")' in src
    assert 'os.environ.get("AEGIS_VLLM_SERVED", "qwen4-a3b")' in src
    assert 'os.environ.get("AEGIS_VLLM_IMAGE", "qwen4")' in src
    assert 'os.environ.get("AEGIS_VLLM_MEMORY", "65536")' in src
