"""Offline privacy regression checks with synthetic detections and frames."""
import cv2
import numpy as np
import pytest

from backend import privacy


@pytest.mark.parametrize(("box", "padded"), [
    ((10, 10, 20, 30), (9, 7, 21, 33)),
    ((10, 0, 40, 60), (6, 0, 44, 69)),
    ((10, 0, 15, 60), (10, 0, 15, 69)),  # tall but narrow
    ((10, 10, 90, 20), (0, 9, 100, 21)),  # wide but short
    ((0, 0, 100, 100), (0, 0, 100, 100)),
])
def test_every_person_box_is_covered(box, padded):
    assert privacy.regions([(privacy.PERSON, .99, box)], 100, 100) == [padded]


def test_redact_blurs_large_person_pixels(monkeypatch):
    pattern = (np.indices((100, 100)).sum(axis=0) % 2 * 255).astype(np.uint8)
    ok, frame = cv2.imencode(".png", pattern)
    assert ok
    monkeypatch.setattr(privacy, "detect", lambda _: [(privacy.PERSON, .99, (10, 0, 40, 60))])
    jpeg, count = privacy.redact(frame.tobytes())
    result = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert count == 1
    assert result[:60, 10:40].std() < 10
    assert result[80:, 80:].std() > 100


def test_detector_error_drops_frame(monkeypatch):
    def fail(_):
        raise RuntimeError("no detector")
    monkeypatch.setattr(privacy, "detect", fail)
    ok, frame = cv2.imencode(".png", np.zeros((100, 100), np.uint8))
    assert ok
    assert privacy.redact(frame.tobytes()) is None
