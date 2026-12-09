"""Vision bake-off on the labelled test set, run on Modal so the Nebius key stays in the secret.

    modal run eval/modal_eval.py          (from the repo root)

Frames in eval/frames/ are already blurred. Labels are in eval/frames/manifest.json.
Arms: current prompt vs revised roadworks prompt on GLM-5.3-Flash, and the revised prompt
on Nemotron-3.5-Super-VL. Prints accuracy, roadworks recall, false alarms and latency.
"""
import json
from pathlib import Path

import modal

NEBIUS = "https://api.tokenfactory.nebius.com/v1"
SELF_HOSTED_URL = "https://cursorhackathon--aegis-vllm-serve.us-east.modal.run/v1"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements("requirements.txt")
    .env({"AEGIS_VL_OPENAI_URL": NEBIUS, "AEGIS_DATA_DIR": "/tmp/data", "AEGIS_DAILY_CALL_CAP": "400", "AEGIS_VL_MAX_TOKENS": "3000"})
    .add_local_dir("backend", remote_path="/root/backend")
)
app = modal.App("aegis-vl-eval", image=image)

REVISED_RULES = {
    "- roadworks: cones, barriers, works vehicles or temporary traffic lights in the road":
        "- roadworks: barriers, cones, fencing, works vehicles or temporary traffic lights placed in or at\n"
        "  the edge of the carriageway, even when traffic is still flowing past them",
    "- Heavy or slow traffic that is still moving is \"clear\". Use \"standstill\" only for stopped queues.":
        "- Heavy or slow traffic that is still moving is \"clear\". Use \"standstill\" only for stopped queues.\n"
        "- Check the road edges and junctions for red-and-white or orange barriers and cones. If any are in\n"
        "  the carriageway, the answer is \"roadworks\", even if traffic flows normally.",
}


@app.function(secrets=[modal.Secret.from_name("aegis-cloud"), modal.Secret.from_name("modal-model-api")], timeout=1200, max_containers=1)
def run_arm(frames: list[tuple[str, bytes]], model: str, revised: bool, upscale: int = 1, url: str = "") -> list[dict]:
    import asyncio
    import time

    import httpx

    from backend import config, vl

    config.VL_MODEL = model
    if url.startswith("env:"):   # Modal Model API: URL + proxy token come from the modal-model-api secret
        import os
        config.VL_OPENAI_URL = os.environ[url[4:]].rstrip("/") + ("" if os.environ[url[4:]].rstrip("/").endswith("/v1") else "/v1")
        config.LLM_API_KEY = os.environ["MODAL_PROXY_TOKEN"]
    elif url:   # self-hosted vLLM on Modal: don't send the Nebius key there
        config.VL_OPENAI_URL = url
        config.LLM_API_KEY = ""
    if not hasattr(vl, "_ORIGINAL_PROMPT"):      # containers are reused between arms
        vl._ORIGINAL_PROMPT = vl.CLASSIFY_PROMPT
    vl.CLASSIFY_PROMPT = vl._ORIGINAL_PROMPT
    if revised:
        p = vl.CLASSIFY_PROMPT
        for old, new in REVISED_RULES.items():
            p = p.replace(old, new)   # no-op once the rules are shipped in vl.py
        vl.CLASSIFY_PROMPT = p

    usage = []
    real_post = vl._post_chat

    async def counting_post(client, url, payload):
        r = await real_post(client, url, payload)
        try:
            usage.append(r.json().get("usage") or {})
        except Exception:
            pass
        return r
    vl._post_chat = counting_post

    async def go():
        out = []
        async with httpx.AsyncClient() as client:
            for name, img in frames:
                if upscale > 1:   # bigger image = more image tokens = more detail for small barriers
                    import cv2, numpy as np
                    im = cv2.imdecode(np.frombuffer(img, np.uint8), 1)
                    img = cv2.imencode(".jpg", cv2.resize(im, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC),
                                       [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                t0 = time.monotonic()
                r = await vl.classify_frame(client, img)
                u = usage[-1] if usage else {}
                row = {"file": name, "pred": (r or {}).get("category"), "conf": (r or {}).get("confidence"),
                       "secs": round(time.monotonic() - t0, 1),
                       "in_tok": u.get("prompt_tokens", 0), "out_tok": u.get("completion_tokens", 0)}
                if r is None:   # record why: HTTP status, finish reason, how much text came back
                    import base64
                    payload_r = await vl._post_chat(client, f"{config.VL_OPENAI_URL}/chat/completions", {
                        "model": model, "temperature": 0, "max_tokens": config.VL_MAX_TOKENS,
                        "messages": [{"role": "user", "content": [
                            {"type": "text", "text": vl.CLASSIFY_PROMPT},
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(img).decode()}}]}]})
                    try:
                        j = payload_r.json(); ch = j["choices"][0]; msg = ch["message"]
                        row["why"] = {"status": payload_r.status_code, "finish": ch.get("finish_reason"),
                                      "content_len": len(msg.get("content") or ""),
                                      "reasoning_len": len(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                                      "usage": j.get("usage")}
                    except Exception as e:
                        row["why"] = {"status": payload_r.status_code, "body": payload_r.text[:200], "err": str(e)}
                out.append(row)
        return out

    return asyncio.run(go())


@app.local_entrypoint()
def main(manifest: str = "eval/frames/manifest.json", arms_only: str = "", limit: int = 0):
    rows = [r for r in json.loads(Path(manifest).read_text()) if r["label"]]
    if limit:   # e.g. --limit 1 for a one-frame credit probe
        rows = rows[:limit]
    frames = [(r["file"], Path("eval/frames", r["file"]).read_bytes()) for r in rows]
    gold = {r["file"]: r["label"] for r in rows}
    arms = [("GLM-5.3-Flash, current prompt", "zai-org/GLM-5.3-Flash", False),
            ("GLM-5.3-Flash, revised prompt", "zai-org/GLM-5.3-Flash", True),
            ("Nemotron-3.5-Super-VL, revised prompt", "nvidia/Nemotron-3.5-Super-VL", True),
            ("GLM-5.3-Flash, current prompt, 2x image", "zai-org/GLM-5.3-Flash", False, 2),
            ("Qwen3.8-27B, current prompt", "Qwen/Qwen3.8-27B", False),
            ("DeepSeek-V4.1-Flash, current prompt", "deepseek-ai/DeepSeek-V4.1-Flash-1017", False),
            ("Nemotron-Nano-VL on Modal L4, revised prompt", "nemotron-nano-vl", True, 1, SELF_HOSTED_URL),
            # Modal Model APIs (model ids: fill MODAL_MODEL_IDS below from the dashboard if they differ)
            ("Modal API: Qwen3.8-Max VL", "qwen3.8-max-vl", True, 1, "env:QWEN_VL_URL"),
            ("Modal API: Kimi K3.1 Pro", "kimi-k3.1-pro", True, 1, "env:KIMI_URL"),
            ("Modal API: Inkling", "inkling", True, 1, "env:INKLING_URL"),
            ("Modal API: Muse Spark Open", "muse-spark-open", True, 1, "env:MUSE_URL"),
            ("Modal API: GLM 5.3 Flash", "glm-5.3-flash", True, 1, "env:GLM_URL")]
    PRICE = {"nemotron-nano-vl": (0.0, 0.0), "qwen3.8-max-vl": (2.00, 6.00), "kimi-k3.1-pro": (2.00, 10.00),
             "inkling": (1.20, 5.00), "muse-spark-open": (1.25, 4.25), "glm-5.3-flash": (0.45, 1.50),"zai-org/GLM-5.3-Flash": (0.15, 0.50), "nvidia/Nemotron-3.5-Super-VL": (0.30, 0.90),
             "Qwen/Qwen3.8-27B": (0.45, 3.00), "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20)}
    if arms_only:
        arms = [a for a in arms if arms_only in a[0]]
    calls = [run_arm.spawn(frames, *a[1:]) for a in arms]
    report = {}
    for (name, model, *_), call in zip(arms, calls):
        res = call.get()
        pos = [x for x in res if gold[x["file"]] == "roadworks"]
        neg = [x for x in res if gold[x["file"]] == "clear"] or [None]
        pos = pos or [{"pred": None}]
        acc = sum(x["pred"] == gold[x["file"]] for x in res) / len(res)
        recall = sum(x["pred"] == "roadworks" for x in pos) / len(pos)
        false_alarms = sum(x["pred"] not in ("clear", None) for x in neg if x)
        failed = sum(x["pred"] is None for x in res)
        secs = sorted(x["secs"] for x in res)
        report[name] = res
        pin, pout = PRICE[model]
        per_sweep = sum(x["in_tok"] * pin + x["out_tok"] * pout for x in res) / len(res) / 1e6 * 452
        print(f"{name}: accuracy {acc:.0%} | roadworks found {recall:.0%} ({sum(x['pred']=='roadworks' for x in pos)}/{len(pos)})"
              f" | false alarms {false_alarms}/{len([n for n in neg if n])} | no answer {failed} | median {secs[len(secs)//2]}s"
              f" | ${per_sweep:.2f} per 452-camera sweep")
    if manifest.endswith("manifest.json"):
        Path("eval/results.json").write_text(json.dumps(report, indent=1))
    for name, res in report.items():
        print(name, [(x["file"][:30], x["pred"], x["conf"]) for x in res])
    for name, res in report.items():
        whys = [x["why"] for x in res if x.get("why")]
        if whys:
            print(name, "failure sample:", json.dumps(whys[0])[:300])
