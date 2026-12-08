"""Bake-off of vision models on Nebius Token Factory over demo/thumbs/*.jpg.

Uses the production CLASSIFY_PROMPT + CLASSIFY_SCHEMA. Key from env NEBIUS_API_KEY.

    NEBIUS_API_KEY=... .venv/bin/python scripts/vl_bakeoff.py \
        --models zai-org/GLM-5.3-Flash,nvidia/Nemotron-3.5-Super-VL
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import vl  # noqa: E402

NEBIUS = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_MODELS = "zai-org/GLM-5.3-Flash,nvidia/Nemotron-3.5-Super-VL"
PRICES = {  # USD per 1M tokens (in, out)
    "zai-org/GLM-5.3-Flash": (0.15, 0.50),
    "nvidia/Nemotron-3.5-Super-VL": (0.30, 0.90),
}
SWEEP_CAMERAS = 154


def _payload(model: str, b64: str, schema: bool = True) -> dict:
    rf = ({"type": "json_schema", "json_schema": {"name": "incident", "schema": vl.CLASSIFY_SCHEMA}}
          if schema else {"type": "json_object"})
    return {
        "model": model, "temperature": 0, "max_tokens": 400, "stream": False,
        "response_format": rf,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": vl.CLASSIFY_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}],
    }


async def call(client, key, model, path, sem):
    b64 = base64.b64encode(path.read_bytes()).decode()
    headers = {"Authorization": f"Bearer {key}"}
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.post(f"{NEBIUS}/chat/completions", json=_payload(model, b64), headers=headers)
            if r.status_code in (400, 422):  # json_schema unsupported -> json_object
                r = await client.post(f"{NEBIUS}/chat/completions",
                                      json=_payload(model, b64, schema=False), headers=headers)
            lat = time.perf_counter() - t0
            r.raise_for_status()
            body = r.json()
            text = vl._message_text(body["choices"][0]["message"])
            parsed = vl._normalize(vl._extract_json(text) or {}) if vl._extract_json(text) else None
            usage = body.get("usage") or {}
            return {"ok": parsed is not None, "label": parsed["category"] if parsed else None,
                    "lat": lat, "in": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0)}
        except Exception as e:
            return {"ok": False, "label": None, "lat": time.perf_counter() - t0, "in": 0, "out": 0,
                    "err": str(e)[:100]}


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=DEFAULT_MODELS, help="comma-separated model ids")
    ap.add_argument("--thumbs", default=str(ROOT / "demo" / "thumbs"))
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    key = os.environ.get("NEBIUS_API_KEY", "")
    if not key:
        print("NEBIUS_API_KEY is not set. Export it in your shell and re-run.", file=sys.stderr)
        return 2
    images = sorted(Path(args.thumbs).glob("*.jpg"))
    if not images:
        print(f"No images in {args.thumbs}", file=sys.stderr)
        return 2
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    results: dict[str, list[dict]] = {}
    async with httpx.AsyncClient(timeout=120) as client:
        for m in models:
            sem = asyncio.Semaphore(args.concurrency)
            print(f"[{m}] {len(images)} images...", file=sys.stderr)
            results[m] = await asyncio.gather(*(call(client, key, m, p, sem) for p in images))

    n = len(images)
    for m, rs in results.items():
        ok = [r for r in rs if r["ok"]]
        lats = [r["lat"] for r in rs]
        mi = statistics.mean(r["in"] for r in rs)
        mo = statistics.mean(r["out"] for r in rs)
        pin, pout = PRICES.get(m, (float("nan"), float("nan")))
        cost = SWEEP_CAMERAS * (mi * pin + mo * pout) / 1e6
        print(f"\n== {m}")
        print(f"valid JSON: {len(ok)}/{n} ({100 * len(ok) / n:.1f}%)")
        print("labels:", dict(Counter(r["label"] for r in ok).most_common()))
        print(f"latency p50={pct(lats, .5):.2f}s p95={pct(lats, .95):.2f}s")
        print(f"mean tokens in={mi:.0f} out={mo:.0f}")
        print(f"cost per {SWEEP_CAMERAS}-camera sweep: ${cost:.4f} (prices ${pin}/${pout} per 1M in/out)")
        errs = Counter(r["err"] for r in rs if "err" in r)
        if errs:
            print("errors:", dict(errs.most_common(3)))

    names = list(results)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = results[names[i]], results[names[j]]
            both = [(x["label"], y["label"]) for x, y in zip(a, b) if x["ok"] and y["ok"]]
            agree = sum(1 for x, y in both if x == y)
            pctg = 100 * agree / len(both) if both else float("nan")
            print(f"\nagreement {names[i]} vs {names[j]}: {agree}/{len(both)} ({pctg:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
