import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo_assets"


def test_vision_demo_image_is_readable_and_large_enough():
    image_path = DEMO / "vision" / "demo_dog_living_room.png"
    with Image.open(image_path) as image:
        assert image.format == "PNG"
        assert image.width >= 640
        assert image.height >= 480


def test_sample_webhook_payload_has_required_fields():
    payload_path = DEMO / "webhook" / "comment_example.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))

    assert {"comment_id", "post_id", "author", "content"} <= payload.keys()
    assert payload["comment_id"].startswith("demo-")
    assert payload["author"] == "demo_user"
    assert payload["content"]


def test_rag_demo_document_has_project_facts():
    document_path = DEMO / "rag" / "project_faq_demo.txt"
    content = document_path.read_text(encoding="utf-8")

    assert len(content) > 300
    assert "ResNet-18" in content
    assert "YOLOv8 Nano" in content
    assert "confidence" in content
