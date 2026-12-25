"""In-memory incident store + append-only JSONL persistence.

Tracks the latest classification per camera (drives map colors) and exposes the
current non-clear detections as the incident log. Every incident is also appended
to data/incidents.jsonl so nothing is lost on restart and we have a record to show.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Optional

from . import config
from .models import Camera


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class IncidentStore:
    def __init__(self) -> None:
        # camera_id -> latest state dict (all scanned cameras, including "clear")
        self.states: dict[str, dict] = {}
        self.classifications = 0          # total VL calls that returned a result
        self.dedup_hits = 0               # unchanged frames skipped before blur/VL
        self.sweeps = 0
        self._classified_mono: dict[str, float] = {}   # camera_id -> time.monotonic() of last VL result
        self._checked_mono: dict[str, float] = {}      # camera_id -> time.monotonic() of last dedup check
        self.last_scan_at: Optional[str] = None
        self.dirty = False                 # states changed since the last save to disk
        self._attempt_mono: dict[str, float] = {}      # camera_id -> last check attempt (this process)
        self.failures: dict[str, dict] = {}            # camera_id -> {"streak", "last_reason"}

    def seed(self, states: list[dict]) -> None:
        """Pre-populate from a saved snapshot (replay mode) so the HUD is
        immediately populated even before the first live sweep."""
        for st in states:
            cid = st.get("camera_id")
            if cid:
                self.states[cid] = st
        self.last_scan_at = _now_iso()

    # --- writes (called from the detector; no awaits => asyncio-safe) ---------
    def record(self, cam: Camera, result: dict) -> dict:
        now = _now_iso()
        category = result["category"]
        st = self.states.get(cam.id, {})
        prev_cat = st.get("category")
        # first_seen: start of the current run of this category on this camera, kept across re-checks
        # so an ongoing incident shows how long it has lasted.
        first_seen = st.get("first_seen") or st.get("detected_at") if prev_cat == result["category"] else now
        state = {
            "camera_id": cam.id,
            "common_name": cam.name,
            "lat": cam.lat,
            "lon": cam.lon,
            "category": category,
            "confidence": result["confidence"],
            "description": result["description"],
            "image_thumb_url": f"/api/frame/{cam.id}",  # live, blurred, never stored
            "detected_at": now,          # kept for compatibility: same as last_checked
            "first_seen": first_seen or now,
            "last_classified": now,
            "last_checked": now,
            # preserve any cross-reference annotations the matcher added
            "matched_disruption_id": st.get("matched_disruption_id"),
            "official_logged_at": st.get("official_logged_at"),
            "lead_time_seconds": st.get("lead_time_seconds"),
        }
        # if the category changed, the old cross-ref is stale
        if st.get("category") != category:
            state["matched_disruption_id"] = None
            state["official_logged_at"] = None
            state["lead_time_seconds"] = None
        self.states[cam.id] = state
        self.failures.pop(cam.id, None)
        self.dirty = True
        self.classifications += 1
        self._classified_mono[cam.id] = time.monotonic()
        self._checked_mono.pop(cam.id, None)
        self.last_scan_at = now

        if category in config.INCIDENT_CATEGORIES:
            self._append_jsonl(state)
        return state

    def _append_jsonl(self, state: dict) -> None:
        try:
            with config.INCIDENTS_JSONL.open("a") as f:
                f.write(json.dumps(state) + "\n")
        except Exception as e:
            print(f"[store] jsonl append failed: {e}")

    def record_dedup_hit(self, camera_id: str) -> None:
        """Record a successful check of an unchanged frame.

        Advances last_checked so the camera is not aged out as stale, while
        leaving first_seen and last_classified unchanged. Also advances the
        local poll deadline. A missing state is left alone."""
        self.dedup_hits += 1
        self.failures.pop(camera_id, None)
        self._checked_mono[camera_id] = time.monotonic()
        st = self.states.get(camera_id)
        if st is not None:
            st["last_checked"] = _now_iso()
            self.dirty = True

    def is_fresh(self, camera_id: str, ttl: float) -> bool:
        """True if this camera was classified or dedup-checked less than ttl seconds ago."""
        t_cls = self._classified_mono.get(camera_id)
        t_chk = self._checked_mono.get(camera_id)
        t = max((v for v in (t_cls, t_chk) if v is not None), default=None)
        return t is not None and (time.monotonic() - t) < ttl

    def mark_sweep(self) -> None:
        self.sweeps += 1

    # --- reads ---------------------------------------------------------------
    def mark_attempt(self, camera_id: str) -> None:
        self._attempt_mono[camera_id] = time.monotonic()

    def record_failure(self, camera_id: str, reason: str) -> None:
        f = self.failures.setdefault(camera_id, {"streak": 0, "last_reason": None})
        f["streak"] += 1
        f["last_reason"] = reason

    def _age_s(self, st: dict) -> float:
        try:
            t = datetime.fromisoformat(st.get("last_checked") or st["detected_at"])
            return (datetime.now(timezone.utc) - t).total_seconds()
        except (KeyError, ValueError):
            return float("inf")

    def _is_stale(self, st: dict) -> bool:
        return not config.REPLAY_MODE and self._age_s(st) > config.STALE_AFTER_SECONDS

    def incidents(self) -> list[dict]:
        """Current incidents, most recently checked first."""
        out = [s for s in self.states.values()
               if s["category"] in config.INCIDENT_CATEGORIES and not self._is_stale(s)]
        return sorted(out, key=lambda s: s.get("last_checked") or s["detected_at"], reverse=True)

    def stale_hidden_count(self) -> int:
        return sum(1 for s in self.states.values()
                   if s["category"] in config.INCIDENT_CATEGORIES
                   and self._is_stale(s))

    def failing_cameras(self, min_streak: int = 3) -> int:
        return sum(1 for f in self.failures.values() if f["streak"] >= min_streak)

    def category_map(self) -> dict[str, str]:
        """camera_id -> current category, for map recolouring."""
        return {cid: s["category"] for cid, s in self.states.items() if not self._is_stale(s)}

    def scanned_count(self) -> int:
        return len(self.states)

    def fresh_count(self, ttl: float) -> int:
        """Cameras classified or dedup-checked by this process within the last ttl seconds."""
        cids = set(self._classified_mono) | set(self._checked_mono)
        return sum(1 for cid in cids if self.is_fresh(cid, ttl))

    # --- persistence: labels only, never images ---------------------------------
    def dump(self) -> list[dict]:
        self.dirty = False
        return list(self.states.values())

    def restore(self, states: list[dict]) -> None:
        """Load saved labels so a new check can preserve first_seen."""
        for st in states:
            if st.get("camera_id") and st.get("category") in config.CATEGORIES:
                self.states[st["camera_id"]] = st
        times = [s.get("detected_at") for s in self.states.values() if s.get("detected_at")]
        self.last_scan_at = max(times) if times else None
