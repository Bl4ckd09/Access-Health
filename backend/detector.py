"""Async detector loop.

Sweeps the monitored cameras, fetching each frame and classifying it with the
local VL model under a bounded concurrency limit, so wall-time for a sweep is
~ceil(N / concurrency) inferences rather than N sequential calls. After each
sweep it sleeps to pace roughly to the JamCams refresh interval, then repeats.
"""
from __future__ import annotations

import asyncio
import hashlib
import time

from . import config, privacy, tfl, vl
from .models import Camera
from .store import IncidentStore


MAX_BATCHES_IN_FLIGHT = 3


class Detector:
    def __init__(self, state, store: IncidentStore) -> None:
        self.state = state          # AppState (httpx client + cameras)
        self.store = store
        self._sem_loop: asyncio.AbstractEventLoop | None = None
        self.fetch_sem = asyncio.Semaphore(max(1, config.FETCH_CONCURRENCY))
        self.redact_sem = asyncio.Semaphore(max(1, config.REDACT_CONCURRENCY))
        self.vl_sem = asyncio.Semaphore(max(1, config.DETECT_CONCURRENCY))
        self.sem = self.vl_sem      # alias kept for compatibility
        self.task: asyncio.Task | None = None
        self._stop = False
        self._cursor = 0            # rolling position into the camera universe
        self._last_frame_key: dict[str, tuple[str, tuple]] = {}  # camera_id -> (jpeg_sha256, classifier_key)
        self._in_flight_cams: set[str] = set()
        self.stage_stats: dict[str, float | int] = {
            "fetch_s": 0.0, "fetch_n": 0,
            "redact_s": 0.0, "redact_n": 0,
            "vl_s": 0.0, "vl_n": 0,
        }

    def _ensure_sems(self) -> None:
        loop = asyncio.get_running_loop()
        if self._sem_loop is not loop:
            self._sem_loop = loop
            self.fetch_sem = asyncio.Semaphore(max(1, config.FETCH_CONCURRENCY))
            self.redact_sem = asyncio.Semaphore(max(1, config.REDACT_CONCURRENCY))
            self.vl_sem = asyncio.Semaphore(max(1, config.DETECT_CONCURRENCY))
            self.sem = self.vl_sem

    def timing_summary(self) -> dict:
        s = self.stage_stats
        return {
            "fetch_avg_ms": round(1000.0 * s["fetch_s"] / s["fetch_n"], 1) if s["fetch_n"] else 0.0,
            "redact_avg_ms": round(1000.0 * s["redact_s"] / s["redact_n"], 1) if s["redact_n"] else 0.0,
            "vl_avg_ms": round(1000.0 * s["vl_s"] / s["vl_n"], 1) if s["vl_n"] else 0.0,
            "fetch_n": int(s["fetch_n"]),
            "redact_n": int(s["redact_n"]),
            "vl_n": int(s["vl_n"]),
        }

    async def _classify_one(self, cam: Camera) -> None:
        self._ensure_sems()
        if self._stop or cam.id in self._in_flight_cams:
            return
        if self.store.is_fresh(cam.id, config.CLASSIFY_TTL_SECONDS):
            return
        self._in_flight_cams.add(cam.id)
        try:
            self.store.mark_attempt(cam.id)
            async with self.fetch_sem:
                if self._stop:
                    return
                t0 = time.monotonic()
                img = await tfl.get_frame(self.state.client, cam)
                self.stage_stats["fetch_s"] += time.monotonic() - t0
                self.stage_stats["fetch_n"] += 1
            if not img:
                self.store.record_failure(cam.id, "frame")
                return
            frame_key = (hashlib.sha256(img).hexdigest(), vl.classifier_key())
            if cam.id in self.store.states and self._last_frame_key.get(cam.id) == frame_key:
                self.store.record_dedup_hit(cam.id)
                return
            # Privacy: the vision model only ever sees the blurred frame, and no frame is written to disk.
            async with self.redact_sem:
                if self._stop:
                    return
                t0 = time.monotonic()
                red = await asyncio.to_thread(privacy.redact, img)
                self.stage_stats["redact_s"] += time.monotonic() - t0
                self.stage_stats["redact_n"] += 1
            if red is None:
                self.store.record_failure(cam.id, "blur")
                return  # fail closed: drop the frame
            async with self.vl_sem:
                if self._stop:
                    return
                t0 = time.monotonic()
                result = await vl.classify_frame(self.state.client, red[0])
                self.stage_stats["vl_s"] += time.monotonic() - t0
                self.stage_stats["vl_n"] += 1
            if not result:
                self.store.record_failure(cam.id, "model")
                return
            self.store.record(cam, result)
            self._last_frame_key[cam.id] = frame_key
        finally:
            self._in_flight_cams.discard(cam.id)

    def _next_batch(self, cams: list[Camera]) -> list[Camera]:
        """The next rolling window of SWEEP_BATCH cameras, wrapping around the universe."""
        n = len(cams)
        b = min(config.SWEEP_BATCH, n)
        end = self._cursor + b
        batch = cams[self._cursor:end] + (cams[: end - n] if end > n else [])
        self._cursor = end % n
        return batch

    async def _scan_batch(self, cams: list[Camera]) -> None:
        await asyncio.gather(*(self._classify_one(c) for c in cams), return_exceptions=True)
        self.store.mark_sweep()

    async def tick(self) -> int:
        """One scheduling step. Returns the number of cameras sent for classification.
        Idle (no recent /api/* GET) -> 0 and no model calls. Cameras whose last
        result is younger than CLASSIFY_TTL_SECONDS are skipped."""
        if not self.state.is_active():
            return 0
        cams = self.state.available
        if not cams:
            return 0
        batch = [c for c in self._next_batch(cams)
                 if not self.store.is_fresh(c.id, config.CLASSIFY_TTL_SECONDS)]
        if not batch:
            return 0
        await self._scan_batch(batch)
        return len(batch)

    async def run(self) -> None:
        interval = config.effective_batch_interval()
        print(f"[detector] start: {len(self.state.available)} cameras on map, rolling "
              f"{config.SWEEP_BATCH}/batch every {interval}s, "
              f"fetch={config.FETCH_CONCURRENCY} redact={config.REDACT_CONCURRENCY} "
              f"vl={config.DETECT_CONCURRENCY}, active window "
              f"{config.ACTIVE_WINDOW_SECONDS:.0f}s, ttl {config.CLASSIFY_TTL_SECONDS:.0f}s")
        in_flight: set[asyncio.Task] = set()
        while not self._stop:
            if not self.state.is_active() or not self.state.available:
                await asyncio.sleep(5)       # idle: no model calls
                continue
            in_flight = {t for t in in_flight if not t.done()}
            if len(in_flight) < MAX_BATCHES_IN_FLIGHT:
                in_flight.add(asyncio.create_task(self._timed_tick()))
            await asyncio.sleep(config.effective_batch_interval())
        for t in in_flight:
            t.cancel()

    async def _timed_tick(self) -> None:
        t0 = time.monotonic()
        try:
            n = await self.tick()
        except Exception as e:
            print(f"[detector] batch error: {e}")
            return
        if n:
            ts = self.timing_summary()
            print(f"[detector] batch ({n} cams) in {time.monotonic() - t0:.1f}s | "
                  f"fetch={ts['fetch_avg_ms']}ms redact={ts['redact_avg_ms']}ms vl={ts['vl_avg_ms']}ms | "
                  f"dedup={self.store.dedup_hits} cursor={self._cursor}/{len(self.state.available)} "
                  f"scanned={self.store.scanned_count()} incidents={len(self.store.incidents())}")

    def start(self) -> None:
        self.task = asyncio.create_task(self.run())

    async def stop(self) -> None:
        self._stop = True
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass
