"""Privacy pass: blur the people and vehicle number-plate areas the detector finds, before a frame goes anywhere.

Limit: NanoDet misses some very small or night-time pedestrians. The product claim is
"detected people are blurred", not "every person".

Every camera frame goes through redact() before it is sent to the vision model or to a
browser. Nothing in this module writes to disk.

Detector: NanoDet-Plus (OpenCV Model Zoo, Apache 2.0), backend/weights/object_detection_nanodet_2022nov.onnx.
Post-processing follows OpenCV Zoo's reference nanodet.py.

Fail closed: if the frame can't be decoded or the detector fails, redact() returns None and
the caller must drop the frame.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).parent / "weights" / "object_detection_nanodet_2022nov.onnx"

PERSON = 0
VEHICLES = {1, 2, 3, 5, 7}  # COCO: bicycle, car, motorcycle, bus, truck
PERSON_THRESHOLD = 0.20     # low on purpose: a missed person is worse than an extra blur
VEHICLE_THRESHOLD = 0.30
PLATE_BAND = 0.40           # bottom share of a vehicle box that gets blurred (front/rear plate area)
PAD = 0.15                  # grow person boxes so heads and limbs at the edge are covered
MAX_PERSON_H = 0.35         # a real pedestrian on a JamCam is never this tall: bigger "person" boxes are
MAX_PERSON_AREA = 0.06      # false hits on poles and buildings, and blanking them hides the road

_SIZE = 416
_STRIDES = (8, 16, 32, 64)
_REG_MAX = 7
_MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([57.375, 57.12, 58.395], dtype=np.float32).reshape(1, 1, 3)

_net = None
_lock = threading.Lock()  # cv2.dnn nets are not safe to call from several threads at once
_anchors = []
for _s in _STRIDES:
    _n = _SIZE // _s
    _xv, _yv = np.meshgrid(np.arange(_n) * _s, np.arange(_n) * _s)
    _anchors.append(np.column_stack((_xv.flatten() + 0.5 * (_s - 1), _yv.flatten() + 0.5 * (_s - 1))))


def _model():
    global _net
    if _net is None:
        _net = cv2.dnn.readNet(str(MODEL_PATH))
    return _net


def detect(bgr: np.ndarray) -> list[tuple[int, float, tuple[int, int, int, int]]]:
    """Returns (class_id, score, (x1, y1, x2, y2)) in source-image pixels."""
    h, w = bgr.shape[:2]
    img = cv2.resize(bgr, (_SIZE, _SIZE)).astype(np.float32)
    blob = cv2.dnn.blobFromImage((img - _MEAN) / _STD)
    with _lock:
        net = _model()
        net.setInput(blob)
        outs = net.forward(net.getUnconnectedOutLayersNames())
    boxes, scores = [], []
    # Output order differs between OpenCV versions, so pair heads by shape:
    # class heads end in 80 (COCO), box heads in 4*(REG_MAX+1); largest grid = stride 8.
    by_size = lambda o: -o.shape[-2]
    cls_heads = sorted((o for o in outs if o.shape[-1] == 80), key=by_size)
    reg_heads = sorted((o for o in outs if o.shape[-1] == 4 * (_REG_MAX + 1)), key=by_size)
    for cls, reg, anchors, stride in zip(cls_heads, reg_heads, _anchors, _STRIDES):
        cls = cls.reshape(-1, cls.shape[-1])
        e = np.exp(reg.reshape(-1, _REG_MAX + 1))
        dist = (e / e.sum(axis=1, keepdims=True)) @ np.arange(_REG_MAX + 1)
        dist = dist.reshape(-1, 4) * stride
        x1 = anchors[:, 0] - dist[:, 0]
        y1 = anchors[:, 1] - dist[:, 1]
        x2 = anchors[:, 0] + dist[:, 2]
        y2 = anchors[:, 1] + dist[:, 3]
        boxes.append(np.clip(np.column_stack([x1, y1, x2, y2]), 0, _SIZE))
        scores.append(cls)
    boxes = np.concatenate(boxes)
    scores = np.concatenate(scores)
    cls_ids = scores.argmax(axis=1)
    conf = scores.max(axis=1)
    keep_mask = ((cls_ids == PERSON) & (conf >= PERSON_THRESHOLD)) | (
        np.isin(cls_ids, list(VEHICLES)) & (conf >= VEHICLE_THRESHOLD))
    if not keep_mask.any():
        return []
    b, c, k = boxes[keep_mask], conf[keep_mask], cls_ids[keep_mask]
    wh = b.copy()
    wh[:, 2:] -= wh[:, :2]
    idx = cv2.dnn.NMSBoxes(wh.tolist(), c.tolist(), PERSON_THRESHOLD, 0.6)
    sx, sy = w / _SIZE, h / _SIZE
    out = []
    for i in np.array(idx).flatten():
        x1, y1, x2, y2 = b[i]
        out.append((int(k[i]), float(c[i]), (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))))
    return out


def regions(dets, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Areas to blur: padded person boxes, and the bottom band of each vehicle box."""
    out = []
    for cls, _score, (x1, y1, x2, y2) in dets:
        if cls == PERSON:
            if (y2 - y1) > MAX_PERSON_H * h or (x2 - x1) * (y2 - y1) > MAX_PERSON_AREA * w * h:
                continue
            px, py = int((x2 - x1) * PAD), int((y2 - y1) * PAD)
            out.append((max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)))
        elif cls in VEHICLES:
            # plates sit low and central: a band at most PLATE_BAND of the box and 10% of the frame
            # tall, across the middle 70% of the box width. Big near vehicles no longer blank the road.
            bh = min(int((y2 - y1) * PLATE_BAND), int(h * 0.10))
            inset = int((x2 - x1) * 0.15)
            out.append((x1 + inset, y2 - bh, x2 - inset, y2))
    return [r for r in out if r[2] > r[0] and r[3] > r[1]]


def _blur(bgr: np.ndarray, r: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = r
    roi = bgr[y1:y2, x1:x2]
    # pixelate to a few blocks, then smooth: unrecoverable at JamCam resolution
    small = cv2.resize(roi, (max(1, (x2 - x1) // 8), max(1, (y2 - y1) // 8)), interpolation=cv2.INTER_AREA)
    bgr[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST), (0, 0), 3)


def redact(jpeg: bytes) -> tuple[bytes, int] | None:
    """Blur people and plate areas. Returns (jpeg, regions_blurred), or None to drop the frame."""
    try:
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        rs = regions(detect(bgr), w, h)
        for r in rs:
            _blur(bgr, r)
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return (enc.tobytes(), len(rs)) if ok else None
    except Exception:
        return None  # fail closed


if __name__ == "__main__":  # self-check: python -m backend.privacy [frames...]
    import sys
    # regions(): person padded, vehicle reduced to its bottom band
    assert regions([(PERSON, 0.9, (10, 10, 20, 30))], 100, 100) == [(9, 7, 21, 33)]
    assert regions([(2, 0.9, (0, 0, 100, 50))], 100, 100) == [(15, 40, 85, 50)]
    assert regions([(PERSON, 0.9, (10, 0, 40, 60))], 100, 100) == [], "oversized person box is a false hit"
    assert redact(b"not a jpeg") is None, "must fail closed"
    for p in sys.argv[1:]:
        res = redact(Path(p).read_bytes())
        print(p, "dropped" if res is None else f"{res[1]} regions blurred")
    print("privacy self-check ok")
