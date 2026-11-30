from PIL import Image
import streamlit as st

from backend.services.vision import classify_resnet18, detect_yolov8n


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
        st.image(image, caption="Uploaded image", use_container_width=True)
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
                st.dataframe(predictions, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"ResNet-18 inference failed: {exc}")
                st.caption("The first run downloads pretrained model weights and can take longer.")


def render_yolo() -> None:
    st.title("YOLO object detection · YOLOv8 Nano")
    st.caption("Upload an image to detect objects from the pretrained COCO classes.")
    image = _upload_image("yolo_image")
    if image is not None and st.button("Detect objects", type="primary"):
        with st.spinner("Loading YOLOv8 Nano and detecting objects..."):
            try:
                annotated, detections = detect_yolov8n(image)
                st.image(annotated, caption="YOLOv8 detections", use_container_width=True)
                if detections.empty:
                    st.info("No objects were detected above the model's confidence threshold.")
                else:
                    st.dataframe(detections, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"YOLOv8 inference failed: {exc}")
                st.caption("The first run downloads the pretrained yolov8n.pt weights and can take longer.")

