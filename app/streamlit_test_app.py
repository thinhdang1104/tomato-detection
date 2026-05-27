from pathlib import Path
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "runs" / "tomato_detect" / "weights" / "best.pt"


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def parse_detections(result: Any) -> pd.DataFrame:
    rows = []
    names = result.names

    for box in result.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        rows.append(
            {
                "label": names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id],
                "confidence": round(conf, 4),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
            }
        )

    if not rows:
        return pd.DataFrame(columns=["label", "confidence", "x1", "y1", "x2", "y2"])

    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="Tomato Model Tester", layout="wide")

    st.markdown(
        """
        <div style='position: fixed; top: 10px; right: 20px; background: #0f172a; color: #e2e8f0; padding: 8px 12px; border-radius: 8px; font-size: 12px; z-index: 9999;'>
            MODEL HEALTH: READY
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.title("Tomato Detection Test App")
    st.write("Upload an image to test tomato detection and ripeness model.")

    with st.sidebar:
        st.header("Settings")
        model_path = st.text_input("Model path", str(DEFAULT_MODEL_PATH))
        conf = st.slider("Confidence", 0.05, 0.95, 0.25, 0.01)
        imgsz = st.selectbox("Image size", [320, 416, 512, 640, 800], index=3)

    model_file = Path(model_path)
    if not model_file.exists():
        st.error(f"Model file not found: {model_file}")
        st.stop()

    try:
        model = load_model(str(model_file))
    except Exception as exc:
        st.error(f"Cannot load model: {exc}")
        st.stop()

    uploaded = st.file_uploader("Choose image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Please upload an image to run prediction.")
        return

    file_bytes = uploaded.getvalue()
    try:
        image = Image.open(BytesIO(file_bytes)).convert("RGB")
    except Exception:
        st.error("Cannot decode image. Please try another file.")
        st.stop()

    with st.spinner("Running model..."):
        results = model.predict(source=image, conf=conf, imgsz=imgsz, verbose=False)

    result = results[0]
    rendered_rgb = result.plot(pil=True)
    detections = parse_detections(result)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.image(
            rendered_rgb,
            caption="Prediction",
            use_container_width=True,
        )

    with col2:
        st.subheader("Summary")
        st.metric("Total detections", int(len(detections)))
        if len(detections) > 0:
            counts = detections["label"].value_counts()
            for label, count in counts.items():
                st.write(f"- {label}: {count}")

    st.subheader("Detection table")
    st.dataframe(detections, use_container_width=True)


if __name__ == "__main__":
    main()
