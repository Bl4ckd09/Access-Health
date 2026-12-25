# Access Health Worklog

Running engineering log for agents and contributors picking up work on `zone2-live`.

## 2026-12-25: Modal CI/CD and zero-quality-loss optimization

### Live deployment state (Modal workspace `cursorhackathon`, env `main`)
- `aegis-api` (`ap-cMaNmuUrGcZvWPGDiLtBG1`): deployed on `zone2-live` via GitHub Actions `CD (Modal API)`. CPU container (`0.5` CPU, `2 GB` RAM, `scaledown_window=900s`, `max_containers=1`).
- `aegis-vllm` (`ap-95AoDYjjDL0t1lovqL9Zof`): deployed `v2` (`80dd932`). `H100`, `Qwen/Qwen4-35B-A3B-FP8` (`qwen4-a3b`), `64 GiB` RAM, `scaledown_window=300s`, `max_containers=1`.
- `csi-har` (`ap-WskGYAAEshjHEWbI7vt8ST`): stopped (unused July `wifi-har` app).

### Merged PRs on `zone2-live`
- **PR #4** (`fix(ledger)`): aligned `test_hackney_cafe_full_sbrr` with the 3-year conservative SBRR backdate (`13179.0`) in `ledger/engines/rules_relief.py`.
- **PR #3** (`ci: add GitHub Actions workflow`): enabled `.github/workflows/ci.yml` (`compileall`, `node --check frontend/app.js`, `pytest ledger/tests`).
- **PR #5** (`feat(detector)`): excluded `/api/health` (and `/api/health/`) from `state.touch()`, added SHA-256 exact-frame dedup before `privacy.redact()` and `vl.classify_frame()`, exposed `classifications` and `dedup_hits` on `/api/health`.
- **PR #6 / #7** (`ci: add Modal CD workflow`): enabled `.github/workflows/cd.yml` to deploy `modal_api.py --env main` after `CI` passes on `zone2-live` (path-scoped to API/frontend files).
- **PR #8** (`feat(detector)`): split `fetch_sem` (`8`), `redact_sem` (`1`), and `vl_sem` (`8`), added `_in_flight_cams` dedup, exposed `sweep_timing` on `/api/health`, applied the 12s throttle only to `nebius.com` hostnames (`1s` / batch `16` / VLM `8` for self-hosted vLLM), and added `max_containers=1` to `modal_vllm.py`.
- **PR #9** (`chore(vllm)`): set `modal_vllm.py` defaults to `Qwen/Qwen4-35B-A3B-FP8` (`qwen4`, `qwen4-a3b`, `65536` MB RAM) and added manual-only `.github/workflows/cd-vllm.yml` (`workflow_dispatch`).

### Measured baselines and ruled-out ideas
- **Full Zone 1-2 sweep (492 cameras on 1 H100)**: completed in ~4.5-5 min including cold boot (`fetch_avg_ms=128-176ms`, `redact_avg_ms=31-51ms`, `vl_avg_ms=4035-6567ms`, `0` failing cameras), then scaled cleanly back to `0` tasks after `300s`.
- **GPU memory snapshots (`aegis-vllm-snap` pilot, stopped)**: ruled out for production. Probe 1 took `241.3s` (`boot_s=190.23s`, `pre_snapshot_rss_mib=45132`, `sampled_peak_rss_mib=81818`, `40.78 GiB` VRAM free on H100). Probe 2 from `Tasks: 0` took `237.9s` (no meaningful cold-start speedup).
- **L4 (24 GB) and L40S (48 GB)**: `Qwen4-35B-A3B-FP8` uses ~39 GiB VRAM plus ~44 GiB steady / ~80 GiB peak host RAM. `L4` OOMs; `L40S` leaves ~1.5 GiB headroom at `0.90` util and is deferred.
- **SHA-256 dedup persistence**: Sweep 2 past the `600s` TTL recorded `0 / 292` hits (`0%`) because live TfL JamCams refresh faster than 10 minutes. Keep the free in-memory check for frozen cameras; skip Volume persistence.

### Open follow-ups (only after collecting a few days of real traffic)
- Re-evaluate `scaledown_window` (`300s` -> `120s`) only if real traffic gaps are mostly >5 min (isolated visits save ~3 min idle tail each, while 2-5 min clustered gaps trigger extra 4-min cold boots).
