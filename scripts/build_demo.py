"""Capture a static, no-backend demo of the Access Health HUD into demo/.

Usage (backend already running on :8000):
    .venv/bin/python -m scripts.build_demo [--base http://localhost:8000]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
DATA = DEMO / "data"

# Approximate bounding box of TfL Zone 1 (central London); not the exact zone polygon.
ZONE1 = {"lat_min": 51.488, "lat_max": 51.534, "lon_min": -0.200, "lon_max": -0.068}

PRESETS = [
    {"id": "oxford", "name": "Oxford Street", "lat": 51.5152, "lon": -0.1418},
    {"id": "coventgarden", "name": "Covent Garden", "lat": 51.5117, "lon": -0.1240},
    {"id": "soho", "name": "Soho, Old Compton St", "lat": 51.5133, "lon": -0.1310},
    {"id": "marylebone", "name": "Marylebone High St", "lat": 51.5203, "lon": -0.1515},
    {"id": "borough", "name": "Borough High St", "lat": 51.5034, "lon": -0.0907},
    {"id": "exmouth", "name": "Exmouth Market", "lat": 51.5258, "lon": -0.1090},
    {"id": "bishopsgate", "name": "Bishopsgate", "lat": 51.5185, "lon": -0.0810},
    {"id": "victoria", "name": "Victoria Street", "lat": 51.4966, "lon": -0.1404},
]

# endpoint -> valid empty shape the frontend accepts
ENDPOINTS = {
    "health": {"status": "ok", "model": "demo", "cameras_monitored": 0, "scanned": 0,
               "detector_backend": "static", "briefing_model": "-", "spatial_backend": "static snapshot",
               "replay_mode": True},
    "cameras": [],
    "insight": {"best_lead": None, "not_in_feed": 0, "matched": 0, "official_count": 0},
    "states": {},
    "incidents": [],
    "briefing": {"text": "", "generated_at": None},
    "highstreets": {"totals": {}, "ranked": [], "areas": [], "lifelines": []},
}
EMPTY_EXPOSURE = {"health": 100, "reasons": [], "catchment": {}, "weather": {}, "ripple_points": []}


def haversine(a, b, c, d):
    p = math.pi / 180
    x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 12742000 * math.asin(math.sqrt(x))


def in_zone1(lat, lon) -> bool:
    try:
        return (ZONE1["lat_min"] <= float(lat) <= ZONE1["lat_max"]
                and ZONE1["lon_min"] <= float(lon) <= ZONE1["lon_max"])
    except (TypeError, ValueError):
        return False


CAM_KEYS = ("camera_id", "cam_id", "camera")


def _item_ok(item, kept_ids):
    """True/False if the item can be judged, None if it has no lat/lon or camera id."""
    if not isinstance(item, dict):
        return None
    if item.get("lat") is not None and item.get("lon") is not None:
        return in_zone1(item["lat"], item["lon"])
    for k in CAM_KEYS:
        if item.get(k) is not None:
            return str(item[k]) in kept_ids
    return None


def filter_list(items, kept_ids):
    return [i for i in items if _item_ok(i, kept_ids) is not False]


def filter_nested(obj, kept_ids, label):
    """Filter lists of dicts (top level and one level down) inside a dict."""
    if not isinstance(obj, dict):
        return obj
    for k, v in list(obj.items()):
        if isinstance(v, list) and any(_item_ok(i, kept_ids) is not None for i in v):
            obj[k] = filter_list(v, kept_ids)
            print(f"  {label}.{k}: kept {len(obj[k])}/{len(v)}")
        elif isinstance(v, dict):
            for k2, v2 in list(v.items()):
                if isinstance(v2, list) and any(_item_ok(i, kept_ids) is not None for i in v2):
                    v[k2] = filter_list(v2, kept_ids)
                    print(f"  {label}.{k}.{k2}: kept {len(v[k2])}/{len(v2)}")
    return obj


def size(v):
    if isinstance(v, list):
        return f"{len(v)} rows" if v else "empty"
    if isinstance(v, dict):
        return f"{len(v)} keys" if v else "empty"
    return "empty"


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--frames-per-preset", type=int, default=6)
    args = ap.parse_args()
    DEMO.mkdir(exist_ok=True)
    report = {}
    captured = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    with httpx.Client(base_url=args.base, timeout=300) as c:
        # 1. GET endpoints
        kept_cam_ids: set = set()
        for name, empty in ENDPOINTS.items():
            try:
                r = c.get(f"/api/{name}")
                r.raise_for_status()
                data = r.json()
            except Exception as e:
                print(f"WARNING: /api/{name} failed ({e}); saving empty shape", file=sys.stderr)
                data = empty
            if name == "cameras" and isinstance(data, list):
                total = len(data)
                data = [x for x in data if in_zone1(x.get("lat"), x.get("lon"))]
                kept_cam_ids = {str(x["id"]) for x in data}
                print(f"cameras: kept {len(data)}/{total}")
            elif name == "states" and isinstance(data, dict):
                total = len(data)
                data = {k: v for k, v in data.items() if str(k) in kept_cam_ids
                        or _item_ok(v, kept_cam_ids) is True}
                print(f"states: kept {len(data)}/{total}")
            elif name == "incidents" and isinstance(data, list):
                total = len(data)
                data = filter_list(data, kept_cam_ids)
                print(f"incidents: kept {len(data)}/{total}")
            elif name in ("insight", "highstreets"):
                data = filter_nested(data, kept_cam_ids, name)
            write(DATA / f"{name}.json", data)
            report[name] = size(data)

        # frames: pick the cameras nearest each preset, save as thumbs/<id>.jpg
        cams = json.loads((DATA / "cameras.json").read_text())
        thumbs = DEMO / "thumbs"
        keep = set()
        for p in PRESETS:
            near = sorted(cams, key=lambda x: haversine(p["lat"], p["lon"], x["lat"], x["lon"]))
            keep.update(x["id"] for x in near[: args.frames_per_preset])
        got = 0
        for cam in cams:
            if cam["id"] in keep:
                try:
                    r = c.get(f"/api/frame/{cam['id']}", timeout=20)
                    r.raise_for_status()
                    thumbs.mkdir(exist_ok=True)
                    (thumbs / f"{cam['id']}.jpg").write_bytes(r.content)
                    cam["frame_url"] = f"thumbs/{cam['id']}.jpg"
                    got += 1
                    continue
                except Exception as e:
                    print(f"WARNING: frame {cam['id']} failed ({e})", file=sys.stderr)
            cam["frame_url"] = "thumbs/none.svg"
        write(DATA / "cameras.json", cams)
        if cams:
            thumbs.mkdir(exist_ok=True)
            (thumbs / "none.svg").write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="135">'
                '<rect width="100%" height="100%" fill="#1b2430"/><text x="50%" y="50%" fill="#8aa" '
                'font-family="sans-serif" font-size="13" text-anchor="middle">live frame only in the live version</text></svg>')
        report["camera frames saved"] = got

        # incident thumbnails
        incs = json.loads((DATA / "incidents.json").read_text())
        n_inc = 0
        for inc in incs if isinstance(incs, list) else []:
            for k in ("image_thumb_url",):
                u = inc.get(k)
                if u and u.startswith("/thumbs/"):
                    try:
                        r = c.get(u)
                        r.raise_for_status()
                        (thumbs / Path(u).name).parent.mkdir(exist_ok=True)
                        (thumbs / Path(u).name).write_bytes(r.content)
                        inc[k] = "thumbs/" + Path(u).name
                        n_inc += 1
                    except Exception as e:
                        print(f"WARNING: thumb {u} failed ({e})", file=sys.stderr)
        write(DATA / "incidents.json", incs)
        report["incident thumbs"] = n_inc

        # 2. exposure presets; wait for the road graph to finish building
        waited = 0
        while True:
            try:
                code = c.get("/api/highstreets", timeout=60).status_code
            except Exception as e:
                code = f"error {e}"
            if code != 503:
                print(f"highstreets ready after {waited}s (status {code})")
                break
            if waited >= 15 * 60:
                print("WARNING: road graph not ready after 15 minutes; continuing", file=sys.stderr)
                break
            print(f"waiting for road graph (503), {waited}s elapsed...")
            time.sleep(15)
            waited += 15
        ok = 0
        for p in PRESETS:
            try:
                r = c.post("/api/smb/exposure", json={"lat": p["lat"], "lon": p["lon"]})
                r.raise_for_status()
                data = r.json()
                ok += 1
            except Exception as e:
                print(f"WARNING: exposure {p['id']} failed ({e}); saving empty shape", file=sys.stderr)
                data = EMPTY_EXPOSURE
            write(DATA / "exposure" / f"{p['id']}.json", data)
        write(DATA / "presets.json", PRESETS)
        report["exposure"] = f"{ok}/{len(PRESETS)} ok"

    write(DATA / "meta.json", {"captured": captured, "incidents_empty": not incs})

    # 3. frontend from git HEAD (relative asset paths, shim loaded first)
    for f in ("index.html", "app.js", "style.css"):
        src = subprocess.run(["git", "show", f"HEAD:frontend/{f}"], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout
        if f == "index.html":
            src = src.replace('href="/style.css"', 'href="style.css"')
            src = src.replace('<script src="/app.js"></script>',
                              '<script src="demo-shim.js"></script>\n  <script src="app.js"></script>')
        (DEMO / f).write_text(src)

    print("\nCaptured", captured)
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
