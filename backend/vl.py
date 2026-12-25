"""Vision-language + text inference clients.

OpenAI-compatible serving only — /v1/chat/completions (image_url data URI + json_schema),
backed by vLLM / llama.cpp / NIM.

Roles:
  - classify_frame():    detector VLM (vLLM nemotron-nano-vl at config.VL_OPENAI_URL)
  - generate_briefing(): operator briefing (NVIDIA Nemotron on llama.cpp, config.BRIEFING_URL)

Privacy is enforced in the prompt: describe road/traffic conditions in aggregate only —
never people, never number plates, never re-identify a vehicle.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from typing import Optional

import httpx

from . import config

# Shared across the sweep so a 429 pauses every in-flight call, not just the one
# that tripped the limit. Nebius scales the cap up only if traffic stays under it.
_not_before = 0.0

# --- Anonymized, conservative classification prompt ---------------------------
CLASSIFY_PROMPT = """You are a cautious traffic-camera incident classifier for a road control room. \
Classify the OVERALL road condition in this low-resolution CCTV frame into exactly ONE category.

STRICT PRIVACY RULES (mandatory):
- Describe ONLY road and traffic conditions and vehicles in aggregate.
- Do NOT describe, identify, or count people or pedestrians.
- Do NOT read number plates or identify or track any specific vehicle.

Categories:
- clear: traffic moving normally. Busy but moving traffic is still clear.
- collision: vehicles have UNMISTAKABLY collided, crashed or overturned
- lane_blocked: a stopped or broken-down vehicle, obstruction or debris blocks a live lane
- emergency: police, ambulance or fire vehicles stopped on scene, or a cordon or closure in place
- hazard: flooding or standing water, a fallen tree, smoke or fire on the carriageway
- standstill: traffic in the lanes is fully stopped in a long queue, not just slow
- roadworks: barriers, cones, fencing, works vehicles or temporary traffic lights placed in or at
  the edge of the carriageway, even when traffic is still flowing past them
- obscured: image is black, frozen, or so corrupted that the road is unreadable

DECISION RULES:
- Heavy or slow traffic that is still moving is "clear". Use "standstill" only for stopped queues.
- Check the road edges and junctions for red-and-white or orange barriers and cones. If any are in
  the carriageway, the answer is "roadworks", even if traffic flows normally.
- Use collision, lane_blocked, emergency or hazard ONLY when the evidence is obvious and
  unambiguous. If unsure, choose "clear" (or "standstill" / "roadworks" if those are obvious).
- A large vehicle (bus, lorry, coach) driving, turning, or passing close to the camera is
  NORMAL. It is NOT a collision or a blocked lane.
- Rain, glare, wet road, or darkness alone is NOT a hazard and NOT "obscured". Use
  "obscured" only when the image itself is genuinely unusable.
- Blurred patches in the frame are privacy redactions. Ignore them.

Set confidence to honestly reflect certainty: ~0.9+ only when obvious, ~0.5-0.7 when ambiguous.
Respond with JSON only: category, confidence (0-1), and a one-sentence description of road conditions only."""

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": config.CATEGORIES},
        "confidence": {"type": "number"},
        "description": {"type": "string"},
    },
    "required": ["category", "confidence", "description"],
}

_STATIC_CLASSIFIER_DIGEST = hashlib.sha256(
    json.dumps({"prompt": CLASSIFY_PROMPT, "schema": CLASSIFY_SCHEMA}, sort_keys=True).encode("utf-8")
).hexdigest()[:16]


def classifier_key() -> tuple:
    """Effective classifier configuration key for exact-frame deduplication."""
    return (
        config.VL_OPENAI_URL,
        config.VL_MODEL,
        config.VL_REASONING_EFFORT,
        config.VL_MAX_TOKENS,
        _STATIC_CLASSIFIER_DIGEST,
    )


def _extract_json(text: str) -> Optional[dict]:
    """Parse JSON, tolerating models that wrap it in prose / code fences."""
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _normalize(result: dict) -> Optional[dict]:
    cat = result.get("category")
    if cat not in config.CATEGORIES:
        return None
    try:
        conf = float(result.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    return {
        "category": cat,
        "confidence": max(0.0, min(1.0, conf)),
        "description": str(result.get("description", "")).strip(),
    }


def _auth_headers(key: str | None = None) -> dict:
    key = config.LLM_API_KEY if key is None else key
    if not key:
        return {}
    return {"Authorization": f"Bearer {key}"}


def _honor_429(response: httpx.Response) -> None:
    """Push the shared cooldown out to Retry-After (clamped to 1–60s)."""
    global _not_before
    try:
        wait = float(response.headers.get("Retry-After", "12"))
    except (TypeError, ValueError):
        wait = 12.0
    wait = min(max(wait, 1.0), 60.0)
    _not_before = max(_not_before, time.monotonic() + wait)


async def _wait_out_rate_limit() -> None:
    delay = _not_before - time.monotonic()
    if delay > 0:
        print(f"[vl] rate limited, waiting {delay:.0f}s")
        await asyncio.sleep(delay)


# --- spending cap: every paid model call goes through _post_chat ---------------
_budget = {"day": None, "calls": 0}


def budget() -> dict:
    """Calls made today (UTC) against config.DAILY_CALL_CAP."""
    today = time.strftime("%Y-%m-%d", time.gmtime())
    if _budget["day"] != today:
        _budget.update(day=today, calls=0)
    return {"calls_today": _budget["calls"], "daily_cap": config.DAILY_CALL_CAP}


def _spend() -> bool:
    """Count one paid call. False once today's cap is reached (the call must not be made)."""
    if budget()["calls_today"] >= config.DAILY_CALL_CAP:
        return False
    _budget["calls"] += 1
    return True


_OVER_BUDGET = httpx.Response(503, json={"error": "daily model budget reached"})


async def _post_chat(client: httpx.AsyncClient, url: str, payload: dict, key: str | None = None) -> httpx.Response:
    """POST /chat/completions. One retry after Retry-After on HTTP 429. Stops at the daily cap."""
    await _wait_out_rate_limit()
    headers = _auth_headers(key)
    if not _spend():
        return _OVER_BUDGET
    r = await client.post(url, json=payload, headers=headers, timeout=config.VL_TIMEOUT_SECONDS)
    if r.status_code == 429:
        _honor_429(r)
        await _wait_out_rate_limit()
        if not _spend():
            return _OVER_BUDGET
        r = await client.post(url, json=payload, headers=headers, timeout=config.VL_TIMEOUT_SECONDS)
    return r


def _message_text(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    text = str(content).strip()
    if not text:
        text = str(message.get("reasoning_content") or "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    return text


# --- detector: classify one frame --------------------------------------------
async def _classify_openai(client: httpx.AsyncClient, b64: str) -> Optional[dict]:
    payload = {
        "model": config.VL_MODEL, "temperature": 0, "max_tokens": config.VL_MAX_TOKENS, "stream": False,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "incident", "schema": CLASSIFY_SCHEMA}},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": CLASSIFY_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}],
    }
    if config.VL_REASONING_EFFORT:
        payload["reasoning_effort"] = config.VL_REASONING_EFFORT
    url = f"{config.VL_OPENAI_URL}/chat/completions"
    r = await _post_chat(client, url, payload, key=config.VL_API_KEY or None)
    # Some hosted models accept JSON mode but reject json_schema. The prompt
    # already demands the same object, and _extract_json tolerates prose.
    if r.status_code in (400, 422):
        payload = {**payload, "response_format": {"type": "json_object"}}
        r = await _post_chat(client, url, payload, key=config.VL_API_KEY or None)
    r.raise_for_status()
    return _extract_json(_message_text(r.json()["choices"][0]["message"]))


async def classify_frame(client: httpx.AsyncClient, image_bytes: bytes) -> Optional[dict]:
    """Classify one frame. Returns {category, confidence, description} or None on failure."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    try:
        result = await _classify_openai(client, b64)
    except Exception:
        return None
    return _normalize(result) if result else None


# --- briefing: text summary ---------------------------------------------------
def _briefing_prompt(summary_text: str) -> str:
    return (
        "You are the duty officer at a road-traffic control room. Write ONE sentence of at most "
        "25 words that tells a reader what matters on the roads right now, based ONLY on the "
        "incident data below. Be factual and specific about categories and locations. "
        "Do not mention any people or vehicles individually. If there are no active "
        "incidents, say the roads in view look clear.\n\n"
        f"INCIDENT DATA:\n{summary_text}"
    )


async def _briefing_openai(client: httpx.AsyncClient, prompt: str) -> Optional[str]:
    payload = {
        "model": config.BRIEFING_MODEL, "temperature": 0.3,
        "max_tokens": config.BRIEFING_MAX_TOKENS, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    }
    r = await _post_chat(client, f"{config.BRIEFING_URL}/chat/completions", payload)
    r.raise_for_status()
    text = _message_text(r.json()["choices"][0]["message"])
    return text or None


async def generate_briefing(client: httpx.AsyncClient, summary_text: str) -> Optional[str]:
    """Generate a control-room briefing via the Nemotron text model on llama.cpp."""
    prompt = _briefing_prompt(summary_text)
    try:
        return await _briefing_openai(client, prompt)
    except Exception:
        return None
