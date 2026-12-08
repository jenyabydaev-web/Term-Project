from PIL import Image
import re
import streamlit as st

from backend.services.vision import classify_resnet18, detect_yolov8n


_DOG_BREEDS = (
    "retriever", "terrier", "spaniel", "shepherd", "poodle", "collie", "bulldog",
    "mastiff", "hound", "beagle", "boxer", "chihuahua", "dachshund", "doberman",
    "pinscher", "schnauzer", "pug", "rottweiler", "wolfhound", "malamute", "husky",
    "corgi", "dalmatian", "samoyed", "chow", "whippet", "greyhound", "basenji",
    "briard", "kelpie", "vizsla", "weimaraner", "papillon", "pekinese", "pomeranian",
    "affenpinscher", "borzoi", "saluki", "lhasa", "shih-tzu", "eskimo dog",
)
_CAT_TERMS = ("cat", "kitten", "tabby", "siamese", "persian cat", "lynx", "cougar", "leopard", "tiger", "lion", "jaguar")


def _animal_group(label: str) -> str | None:
    normalized = label.casefold()
    if re.search(r"\bdog\b", normalized) or any(term in normalized for term in _DOG_BREEDS):
        return "DOG"
    if any(term in normalized for term in _CAT_TERMS):
        return "CAT"
    return None


def _upload_image(key: str):
    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
        max_upload_size=10,
        key=key,
    )
    if uploaded is None:
        return None
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", width="stretch")
        return image
    except Exception as exc:
        st.error(f"Could not open this image: {exc}")
        return None


def render_cnn() -> None:
    st.title("CNN image classification · ResNet-18")
    st.caption("Pretrained ImageNet ResNet-18 inference; no model training is performed.")
    image = _upload_image("resnet_image")
    if image is not None and st.button("Classify image", type="primary"):
        with st.spinner("Loading ResNet-18 and classifying..."):
            try:
                predictions = classify_resnet18(image)
                best = predictions.iloc[0]
                st.success(f"Top prediction: {best['Class']} ({best['Confidence']:.2f}%)")
                animal_predictions = [
                    (row["Class"], _animal_group(str(row["Class"])), float(row["Confidence"]))
                    for _, row in predictions.iterrows()
                ]
                animal_predictions = [item for item in animal_predictions if item[1]]
                if animal_predictions:
                    label, group, confidence = animal_predictions[0]
                    st.info(f"Dog/cat classification: {group} — {label} ({confidence:.2f}%).")
                else:
                    st.info("Top ResNet-18 predictions do not clearly match a dog or cat category.")
                st.dataframe(predictions, width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"ResNet-18 inference failed: {exc}")
                st.caption("The first run downloads pretrained model weights and can take longer.")


def render_yolo() -> None:
    st.title("YOLO object detection · YOLOv8 Nano")
    st.caption("Upload an image to detect objects from the pretrained COCO classes.")
    image = _upload_image("yolo_image")
    st.caption(
        "Confidence filters weak predictions. NMS removes overlapping boxes; class-agnostic NMS can "
        "prevent one object from receiving several different labels."
    )
    confidence_threshold = st.slider(
        "Minimum detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.30,
        step=0.05,
        help="Higher values hide low-confidence detections; lower values show more candidate objects.",
    )
    iou_threshold = st.slider(
        "Overlap threshold (IoU) for duplicate boxes",
        min_value=0.30,
        max_value=0.90,
        value=0.55,
        step=0.05,
        help="A lower value suppresses overlapping boxes more aggressively.",
    )
    class_agnostic_nms = st.checkbox(
        "Suppress overlapping boxes even when their class labels differ",
        value=True,
        help="Turn this off when two different objects genuinely overlap in the image.",
    )
    if image is not None and st.button("Detect objects", type="primary"):
        with st.spinner("Loading YOLOv8 Nano and detecting objects..."):
            try:
                annotated, detections = detect_yolov8n(
                    image,
                    confidence_threshold=confidence_threshold,
                    iou_threshold=iou_threshold,
                    class_agnostic_nms=class_agnostic_nms,
                )
                st.image(annotated, caption="YOLOv8 detections after overlap filtering", width="stretch")
                if detections.empty:
                    st.info("No objects were detected above the selected confidence threshold.")
                else:
                    summary_cols = st.columns(3)
                    summary_cols[0].metric("Detected objects", len(detections))
                    summary_cols[1].metric("Classes found", int(detections["Object"].nunique()))
                    summary_cols[2].metric("Mean confidence", f"{detections['Confidence (%)'].mean():.1f}%")
                    st.dataframe(detections, width="stretch", hide_index=True)
                    st.download_button(
                        "Download detection results as CSV",
                        data=detections.to_csv(index=False).encode("utf-8-sig"),
                        file_name="yolov8-detections.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"YOLOv8 inference failed: {exc}")
                st.caption("The first run downloads the pretrained yolov8n.pt weights and can take longer.")
