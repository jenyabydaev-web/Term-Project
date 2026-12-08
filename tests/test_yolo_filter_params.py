import pytest

import numpy as np
from PIL import Image

from backend.services import vision


class _FakeResult:
    boxes = []
    names = {}

    def plot(self):
        return np.zeros((4, 4, 3), dtype=np.uint8)


class _FakeModel:
    def __init__(self):
        self.options = None

    def predict(self, **options):
        self.options = options
        return [_FakeResult()]


def test_yolo_passes_confidence_and_overlap_settings(monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(vision, "load_yolov8n", lambda: model)

    vision.detect_yolov8n(
        Image.new("RGB", (8, 8)),
        confidence_threshold=0.40,
        iou_threshold=0.45,
        class_agnostic_nms=True,
    )

    assert model.options["conf"] == 0.40
    assert model.options["iou"] == 0.45
    assert model.options["agnostic_nms"] is True


def test_yolo_defaults_use_cross_class_overlap_suppression(monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(vision, "load_yolov8n", lambda: model)

    vision.detect_yolov8n(Image.new("RGB", (8, 8)))

    assert model.options["conf"] == 0.30
    assert model.options["iou"] == 0.55
    assert model.options["agnostic_nms"] is True
