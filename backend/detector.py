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
        self.sem = asyncio.Semaphore(config.DETECT_CONCURRENCY)
        self.task: asyncio.Task | None = None
        self._stop = False
        self._cursor = 0            # rolling position into the camera universe
        self._last_frame_key: dict[str, tuple[str, tuple]] = {}  # camera_id -> (jpeg_sha256, classifier_key)

    async def _classify_one(self, cam: Camera) -> None:
        async with self.sem:
            if self._stop:
                return
            if self.store.is_fresh(cam.id, config.CLASSIFY_TTL_SECONDS):
                return
            self.store.mark_attempt(cam.id)
            img = await tfl.get_frame(self.state.client, cam)
            if not img:
                self.store.record_failure(cam.id, "frame")
                return
            frame_key = (hashlib.sha256(img).hexdigest(), vl.classifier_key())
            if cam.id in self.store.states and self._last_frame_key.get(cam.id) == frame_key:
                self.store.record_dedup_hit(cam.id)
                return
            # Privacy: the vision model only ever sees the blurred frame, and no frame is written to disk.
            red = await asyncio.to_thread(privacy.redact, img)
            if red is None:
                self.store.record_failure(cam.id, "blur")
                return  # fail closed: drop the frame
            result = await vl.classify_frame(self.state.client, red[0])
            if not result:
                self.store.record_failure(cam.id, "model")
                return
            self.store.record(cam, result)
            self._last_frame_key[cam.id] = frame_key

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
        print(f"[detector] start: {len(self.state.available)} cameras on map, rolling "
              f"{config.SWEEP_BATCH}/batch every {config.BATCH_INTERVAL_SECONDS}s, "
              f"concurrency={config.DETECT_CONCURRENCY}, active window "
              f"{config.ACTIVE_WINDOW_SECONDS:.0f}s, ttl {config.CLASSIFY_TTL_SECONDS:.0f}s")
        in_flight: set[asyncio.Task] = set()
        while not self._stop:
            if not self.state.is_active() or not self.state.available:
                await asyncio.sleep(5)       # idle: no Nebius calls
                continue
            # Overlap batches: start a new one every BATCH_INTERVAL even while earlier ones
            # still wait on the model. The semaphore caps calls in flight, and MAX_BATCHES_IN_FLIGHT
            # stops a slow model from building a backlog. Start rate stays SWEEP_BATCH per interval.
            in_flight = {t for t in in_flight if not t.done()}
            if len(in_flight) < MAX_BATCHES_IN_FLIGHT:
                in_flight.add(asyncio.create_task(self._timed_tick()))
            await asyncio.sleep(config.BATCH_INTERVAL_SECONDS)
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
            print(f"[detector] batch ({n} cams) in {time.monotonic() - t0:.0f}s | "
                  f"cursor={self._cursor}/{len(self.state.available)} "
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
