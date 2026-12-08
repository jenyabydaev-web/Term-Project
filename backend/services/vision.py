from functools import lru_cache

import pandas as pd
from PIL import Image


@lru_cache(maxsize=1)
def load_resnet18():
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    return model, weights


def classify_resnet18(image: Image.Image, top_k: int = 5) -> pd.DataFrame:
    import torch

    model, weights = load_resnet18()
    tensor = weights.transforms()(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor)[0], dim=0)
        confidence, class_ids = torch.topk(probabilities, k=top_k)

    labels = weights.meta["categories"]
    return pd.DataFrame({
        "Class": [labels[index] for index in class_ids.tolist()],
        "Confidence": [round(float(value) * 100, 2) for value in confidence.tolist()],
    })


@lru_cache(maxsize=1)
def load_yolov8n():
    from ultralytics import YOLO

    return YOLO("yolov8n.pt")


def detect_yolov8n(
    image: Image.Image,
    confidence_threshold: float = 0.30,
    iou_threshold: float = 0.55,
    class_agnostic_nms: bool = True,
) -> tuple[Image.Image, pd.DataFrame]:
    """Run YOLO with adjustable confidence filtering and overlap suppression."""
    model = load_yolov8n()
    result = model.predict(
        source=image.convert("RGB"),
        conf=confidence_threshold,
        iou=iou_threshold,
        agnostic_nms=class_agnostic_nms,
        verbose=False,
    )[0]
    annotated_bgr = result.plot()
    annotated_rgb = Image.fromarray(annotated_bgr[..., ::-1])

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append({
                "Object": result.names[class_id],
                "Confidence (%)": round(float(box.conf.item()) * 100, 2),
                "Box (x1, y1, x2, y2)": [round(float(value), 1) for value in box.xyxy[0].tolist()],
            })
    return annotated_rgb, pd.DataFrame(detections, columns=["Object", "Confidence (%)", "Box (x1, y1, x2, y2)"])

