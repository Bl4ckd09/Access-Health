"""Nebius client: bearer auth, one 429 retry, json_schema fallback."""
import asyncio
import json

import httpx
import pytest

from backend import config, vl


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _reset_cooldown():
    vl._not_before = 0.0
    yield
    vl._not_before = 0.0


def test_auth_header_only_when_key_set(monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    assert vl._auth_headers() == {}
    monkeypatch.setattr(config, "LLM_API_KEY", "sek")
    assert vl._auth_headers()["Authorization"] == "Bearer sek"


def test_honor_429_clamps_retry_after():
    import time
    vl._honor_429(httpx.Response(429, headers={"Retry-After": "0"}))
    assert 0.9 <= vl._not_before - time.monotonic() <= 1.05
    soon = vl._not_before
    vl._honor_429(httpx.Response(429, headers={"Retry-After": "999"}))
    assert 59 <= vl._not_before - soon <= 60.05


def test_classify_retries_429_then_parses(monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "sek")
    monkeypatch.setattr(config, "VL_OPENAI_URL", "https://example.test/v1")
    monkeypatch.setattr(config, "VL_MODEL", "vision")
    waits = {"n": 0}

    async def no_wait():
        waits["n"] += 1

    monkeypatch.setattr(vl, "_wait_out_rate_limit", no_wait)
    calls = {"n": 0}

    def handler(request: httpx.Request):
        calls["n"] += 1
        assert request.headers["Authorization"] == "Bearer sek"
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json={"choices": [{"message": {"content":
            '{"category":"standstill","confidence":0.8,"description":"queuing"}'}}]})

    async def run():
        async with _client(handler) as client:
            return await vl.classify_frame(client, b"jpeg")

    result = asyncio.run(run())
    assert result["category"] == "standstill"
    assert calls["n"] == 2
    assert waits["n"] >= 2


def test_classify_falls_back_to_json_object(monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    monkeypatch.setattr(config, "VL_OPENAI_URL", "https://example.test/v1")
    formats = []

    async def no_wait():
        return None

    monkeypatch.setattr(vl, "_wait_out_rate_limit", no_wait)

    def handler(request: httpx.Request):
        formats.append(json.loads(request.content)["response_format"]["type"])
        if formats[-1] == "json_schema":
            return httpx.Response(400, json={"error": "unsupported"})
        return httpx.Response(200, json={"choices": [{"message": {"content":
            'sure {"category":"clear","confidence":0.91,"description":"flowing"}'}}]})

    async def run():
        async with _client(handler) as client:
            return await vl.classify_frame(client, b"jpeg")

    result = asyncio.run(run())
    assert formats == ["json_schema", "json_object"]
    assert result["category"] == "clear"
    assert result["confidence"] == 0.91


def test_briefing_uses_content_after_think(monkeypatch):
    monkeypatch.setattr(config, "BRIEFING_URL", "https://example.test/v1")
    monkeypatch.setattr(config, "BRIEFING_MODEL", "text")

    async def no_wait():
        return None

    monkeypatch.setattr(vl, "_wait_out_rate_limit", no_wait)

    def handler(request: httpx.Request):
        return httpx.Response(200, json={"choices": [{"message": {"content":
            "<think>scratch</think>\nConditions are nominal."}}]})

    async def run():
        async with _client(handler) as client:
            return await vl.generate_briefing(client, "No active incidents.")

    assert asyncio.run(run()) == "Conditions are nominal."
