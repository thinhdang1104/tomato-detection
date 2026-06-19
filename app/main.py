from io import BytesIO
import math
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
TASK_CONFIGS: dict[str, dict[str, Any]] = {
    "ripeness": {
        "title": "Nhận diện độ chín cà chua",
        "description": "Mô hình nhận diện độ chín trực tiếp: xanh / nửa đỏ / đỏ.",
        "run_prefix": "tomato_ripeness_detect",
        "env_var": "TOMATO_RIPENESS_MODEL_PATH",
        "fallback": ROOT / "runs" / "tomato_ripeness_detect" / "weights" / "best.pt",
        "default_conf": 0.25,
        "label_map": {
            "green": "Cà chua xanh",
            "halfred": "Cà chua đỏ một nửa",
            "red": "Cà chua chín đỏ",
        },
    },
    "disease": {
        "title": "Nhận diện bệnh trên trái cà chua",
        "description": "Mô hình nhận diện các loại bệnh trên trái cà chua.",
        "run_prefix": "tomato_disease_detect",
        "env_var": "TOMATO_DISEASE_MODEL_PATH",
        "fallback": ROOT / "runs" / "tomato_disease_detect" / "weights" / "best.pt",
        "default_conf": 0.25,
        "label_map": {
            "Anthracnose": "Thán thư",
            "Bacterial_Spot": "Đốm vi khuẩn",
            "Blossom end rot": "Thối đít quả",
            "Healthy Tomato": "Cà chua khỏe",
            "Spotted wilt Virus": "Virus héo đốm",
        },
    },
    "both": {
        "title": "Nhận diện đồng thời độ chín và sâu bệnh",
        "description": "Chạy đồng thời mô hình độ chín và mô hình sâu bệnh trên cùng một ảnh.",
    },
}

DISEASE_CLASS_RAW = {
    "Anthracnose",
    "Bacterial_Spot",
    "Blossom end rot",
    "Spotted wilt Virus",
}

RIPENESS_LABEL_MAP_NORMALIZED = {
    "green": "Cà chua xanh",
    "halfred": "Cà chua đỏ một nửa",
    "halfredtomato": "Cà chua đỏ một nửa",
    "halfredripe": "Cà chua đỏ một nửa",
    "red": "Cà chua chín đỏ",
}

DISEASE_LABEL_MAP_NORMALIZED = {
    "anthracnose": "Thán thư",
    "bacterialspot": "Đốm vi khuẩn",
    "blossomendrot": "Thối đít quả",
    "healthytomato": "Cà chua khỏe",
    "spottedwiltvirus": "Virus héo đốm",
}

DISEASE_CLASS_NORMALIZED = {
    "anthracnose",
    "bacterialspot",
    "blossomendrot",
    "spottedwiltvirus",
}


def normalize_label_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", label.lower())


def map_model_label(label_raw: str, label_map: dict[str, str]) -> str:
    if label_raw in label_map:
        return label_map[label_raw]

    normalized = normalize_label_key(label_raw)
    if label_map is TASK_CONFIGS["ripeness"]["label_map"]:
        return RIPENESS_LABEL_MAP_NORMALIZED.get(normalized, label_raw)
    if label_map is TASK_CONFIGS["disease"]["label_map"]:
        return DISEASE_LABEL_MAP_NORMALIZED.get(normalized, label_raw)
    return label_raw


def pick_default_model_path(root: Path, run_prefix: str, env_var: str, fallback_path: Path) -> Path:
    common_env_model = os.getenv("TOMATO_MODEL_PATH")
    if common_env_model:
        common_env_path = Path(common_env_model)
        if common_env_path.exists():
            return common_env_path

    task_env_model = os.getenv(env_var)
    if task_env_model:
        task_env_path = Path(task_env_model)
        if task_env_path.exists():
            return task_env_path

    candidates = sorted(
        root.glob(f"runs/{run_prefix}*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    return fallback_path


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def parse_detections(result: Any, label_map: dict[str, str]) -> pd.DataFrame:
    rows = []
    names = result.names

    for box in result.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        label_raw = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
        rows.append(
            {
                "label_raw": label_raw,
                "label": map_model_label(label_raw, label_map),
                "confidence": round(conf, 4),
                "x1": round(float(x1), 1),
                "y1": round(float(y1), 1),
                "x2": round(float(x2), 1),
                "y2": round(float(y2), 1),
            }
        )

    if not rows:
        return pd.DataFrame(columns=["label_raw", "label", "confidence", "x1", "y1", "x2", "y2"])

    return pd.DataFrame(rows)


def clamp_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[int, int, int, int]:
    xi1 = max(0, min(int(math.floor(x1)), width - 1))
    yi1 = max(0, min(int(math.floor(y1)), height - 1))
    xi2 = max(1, min(int(math.ceil(x2)), width))
    yi2 = max(1, min(int(math.ceil(y2)), height))

    if xi2 <= xi1:
        xi2 = min(width, xi1 + 1)
    if yi2 <= yi1:
        yi2 = min(height, yi1 + 1)
    return xi1, yi1, xi2, yi2


def draw_boxes(image: Image.Image, detections: pd.DataFrame) -> Image.Image:
    return draw_boxes_with_style(image, detections, color=(255, 120, 0), prefix="")


def draw_boxes_with_style(
    image: Image.Image,
    detections: pd.DataFrame,
    color: tuple[int, int, int],
    prefix: str,
) -> Image.Image:
    rendered = image.copy()
    draw = ImageDraw.Draw(rendered)
    width, height = image.size
    line_width = max(1, int(round(min(width, height) / 700)))

    for _, det in detections.iterrows():
        x1, y1, x2, y2 = clamp_box(
            float(det["x1"]),
            float(det["y1"]),
            float(det["x2"]),
            float(det["y2"]),
            width,
            height,
        )
        draw_x2 = max(x1, x2 - 1)
        draw_y2 = max(y1, y2 - 1)
        draw.rectangle((x1, y1, draw_x2, draw_y2), outline=color, width=line_width)
        label = str(det["label"])
        text = f"{prefix}{label} ({float(det['confidence']):.2f})"
        text_y = y1 - 18 if y1 >= 20 else y1 + 4
        draw.text((x1 + 2, text_y), text, fill=color)

    return rendered


def run_inference(
    model: YOLO,
    image: Image.Image,
    conf: float,
    imgsz: int,
    label_map: dict[str, str],
) -> tuple[Image.Image, pd.DataFrame]:
    result = model.predict(source=image, conf=conf, imgsz=imgsz, verbose=False)[0]
    detections = parse_detections(result, label_map)
    rendered = draw_boxes(image, detections)
    return rendered, detections


def run_combined_inference(
    ripeness_model: YOLO,
    disease_model: YOLO,
    image: Image.Image,
    conf: float,
    imgsz: int,
    ripeness_label_map: dict[str, str],
    disease_label_map: dict[str, str],
) -> tuple[Image.Image, pd.DataFrame]:
    ripeness_result = ripeness_model.predict(source=image, conf=conf, imgsz=imgsz, verbose=False)[0]
    ripeness_detections = parse_detections(ripeness_result, ripeness_label_map)
    if ripeness_detections.empty:
        return image.copy(), pd.DataFrame(
            columns=[
                "tomato_id",
                "ripeness_label",
                "ripeness_confidence",
                "disease_label",
                "disease_confidence",
                "has_disease",
                "x1",
                "y1",
                "x2",
                "y2",
            ]
        )

    rendered = image.copy()
    draw = ImageDraw.Draw(rendered)
    width, height = image.size
    line_width = max(1, int(round(min(width, height) / 700)))
    rows: list[dict[str, Any]] = []

    for idx, det in ripeness_detections.iterrows():
        x1, y1, x2, y2 = clamp_box(
            float(det["x1"]),
            float(det["y1"]),
            float(det["x2"]),
            float(det["y2"]),
            width,
            height,
        )
        crop = image.crop((x1, y1, x2, y2))

        disease_result = disease_model.predict(source=crop, conf=conf, imgsz=imgsz, verbose=False)[0]
        crop_detections = parse_detections(disease_result, disease_label_map)

        if crop_detections.empty:
            disease_label_raw = "Healthy Tomato"
            disease_label = disease_label_map.get(disease_label_raw, disease_label_raw)
            disease_conf = 0.0
            has_disease = False
        else:
            disease_only = crop_detections[
                crop_detections["label_raw"].apply(lambda x: normalize_label_key(str(x)) in DISEASE_CLASS_NORMALIZED)
            ]
            if not disease_only.empty:
                best = disease_only.sort_values("confidence", ascending=False).iloc[0]
                disease_label_raw = str(best["label_raw"])
                disease_label = str(best["label"])
                disease_conf = float(best["confidence"])
                has_disease = True
            else:
                best = crop_detections.sort_values("confidence", ascending=False).iloc[0]
                disease_label_raw = str(best["label_raw"])
                disease_label = str(best["label"])
                disease_conf = float(best["confidence"])
                has_disease = False

        color = (239, 68, 68) if has_disease else (34, 197, 94)
        draw_x2 = max(x1, x2 - 1)
        draw_y2 = max(y1, y2 - 1)
        draw.rectangle((x1, y1, draw_x2, draw_y2), outline=color, width=line_width)
        label_text = (
            f"R: {det['label']} ({float(det['confidence']):.2f}) | "
            f"D: {disease_label} ({disease_conf:.2f})"
        )
        text_y = y1 - 18 if y1 >= 20 else y1 + 4
        draw.text((x1 + 2, text_y), label_text, fill=color)

        rows.append(
            {
                "tomato_id": int(idx) + 1,
                "ripeness_label": str(det["label"]),
                "ripeness_confidence": round(float(det["confidence"]), 4),
                "disease_label_raw": disease_label_raw,
                "disease_label": disease_label,
                "disease_confidence": round(disease_conf, 4),
                "has_disease": has_disease,
                "x1": x1,
                "y1": y1,
                "x2": draw_x2,
                "y2": draw_y2,
            }
        )

    return rendered, pd.DataFrame(rows)


def disease_health_status(disease_detections: pd.DataFrame) -> str:
    if disease_detections.empty:
        return "Cà chua khỏe"

    if "has_disease" in disease_detections.columns:
        has_disease = bool(disease_detections["has_disease"].any())
    else:
        has_disease = disease_detections["label_raw"].apply(
            lambda x: normalize_label_key(str(x)) in DISEASE_CLASS_NORMALIZED
        ).any()
    return "Phát hiện bệnh" if has_disease else "Cà chua khỏe"


def main() -> None:
    st.set_page_config(page_title="Tomato AI Detector", layout="wide")

    st.markdown(
        """
        <div style='position: fixed; top: 10px; right: 20px; background: #0f172a; color: #e2e8f0; padding: 8px 12px; border-radius: 8px; font-size: 12px; z-index: 9999;'>
            MODEL HEALTH: READY
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Cài đặt")
        task_label_to_key = {
            "Độ chín cà chua": "ripeness",
            "Sâu bệnh trên trái cà chua": "disease",
            "Độ chín + Sâu bệnh (đồng thời)": "both",
        }
        selected_label = st.selectbox("Chế độ nhận diện", list(task_label_to_key.keys()))
        task_key = task_label_to_key[selected_label]
        task_cfg = TASK_CONFIGS[task_key]

        if task_key == "both":
            ripeness_cfg = TASK_CONFIGS["ripeness"]
            disease_cfg = TASK_CONFIGS["disease"]
            ripeness_default_model_path = pick_default_model_path(
                ROOT,
                run_prefix=ripeness_cfg["run_prefix"],
                env_var=ripeness_cfg["env_var"],
                fallback_path=ripeness_cfg["fallback"],
            )
            disease_default_model_path = pick_default_model_path(
                ROOT,
                run_prefix=disease_cfg["run_prefix"],
                env_var=disease_cfg["env_var"],
                fallback_path=disease_cfg["fallback"],
            )
            ripeness_model_path = st.text_input(
                "Ripeness model path",
                str(ripeness_default_model_path),
                key="model_path_both_ripeness",
            )
            disease_model_path = st.text_input(
                "Disease model path",
                str(disease_default_model_path),
                key="model_path_both_disease",
            )
            conf = st.slider("Confidence", 0.05, 0.95, 0.25, 0.01, key="conf_both")
            imgsz = st.selectbox("Image size", [320, 416, 512, 640, 800], index=3, key="imgsz_both")
        else:
            default_model_path = pick_default_model_path(
                ROOT,
                run_prefix=task_cfg["run_prefix"],
                env_var=task_cfg["env_var"],
                fallback_path=task_cfg["fallback"],
            )
            model_path = st.text_input("Model path", str(default_model_path), key=f"model_path_{task_key}")
            conf = st.slider("Confidence", 0.05, 0.95, float(task_cfg["default_conf"]), 0.01, key=f"conf_{task_key}")
            imgsz = st.selectbox("Image size", [320, 416, 512, 640, 800], index=3, key=f"imgsz_{task_key}")

    st.title(task_cfg["title"])
    st.write(task_cfg["description"])

    if task_key == "both":
        ripeness_model_file = Path(ripeness_model_path)
        disease_model_file = Path(disease_model_path)
        if not ripeness_model_file.exists():
            st.error(f"Không tìm thấy mô hình độ chín: {ripeness_model_file}")
            st.stop()
        if not disease_model_file.exists():
            st.error(f"Không tìm thấy mô hình sâu bệnh: {disease_model_file}")
            st.stop()
        try:
            ripeness_model = load_model(str(ripeness_model_file))
            disease_model = load_model(str(disease_model_file))
        except Exception as exc:
            st.error(f"Không thể tải mô hình: {exc}")
            st.stop()
    else:
        model_file = Path(model_path)
        if not model_file.exists():
            st.error(f"Không tìm thấy mô hình: {model_file}")
            st.stop()

        try:
            model = load_model(str(model_file))
        except Exception as exc:
            st.error(f"Không thể tải mô hình: {exc}")
            st.stop()

    st.caption("Gợi ý: Ở chế độ đồng thời, mỗi trái cà chua chỉ vẽ một khung và hiển thị cả độ chín + tình trạng bệnh trên cùng nhãn.")

    uploaded = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Hãy tải ảnh lên để dự đoán.")
        return

    try:
        image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
    except Exception:
        st.error("Không đọc được ảnh. Vui lòng thử tệp khác.")
        st.stop()

    if task_key == "both":
        with st.spinner("Đang dự đoán đồng thời..."):
            rendered, combined_detections = run_combined_inference(
                ripeness_model,
                disease_model,
                image,
                conf=conf,
                imgsz=imgsz,
                ripeness_label_map=TASK_CONFIGS["ripeness"]["label_map"],
                disease_label_map=TASK_CONFIGS["disease"]["label_map"],
            )
        disease_status = disease_health_status(combined_detections)
    else:
        with st.spinner("Đang dự đoán..."):
            rendered, detections = run_inference(
                model,
                image,
                conf=conf,
                imgsz=imgsz,
                label_map=task_cfg["label_map"],
            )
        disease_status = ""
        if task_key == "disease":
            disease_status = disease_health_status(detections)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.image(rendered, caption="Kết quả dự đoán", width="stretch")

    with col2:
        st.subheader("Tổng hợp")
        if task_key == "both":
            st.metric("Tổng độ chín", int(len(combined_detections)))
            disease_count = int(combined_detections["has_disease"].sum()) if not combined_detections.empty else 0
            st.metric("Tổng sâu bệnh", disease_count)
            st.metric("Tình trạng bệnh", disease_status)
            st.write("Độ chín:")
            if len(combined_detections) > 0:
                ripeness_counts = combined_detections["ripeness_label"].value_counts()
                for label, count in ripeness_counts.items():
                    st.write(f"- {label}: {count}")
            else:
                st.write("- Không có kết quả")

            st.write("Sâu bệnh:")
            if len(combined_detections) > 0:
                disease_counts = combined_detections["disease_label"].value_counts()
                for label, count in disease_counts.items():
                    st.write(f"- {label}: {count}")
            else:
                st.write("- Cà chua khỏe")
        else:
            st.metric("Tổng đối tượng phát hiện", int(len(detections)))
            if task_key == "disease":
                st.metric("Tình trạng bệnh", disease_status)
            if len(detections) > 0:
                counts = detections["label"].value_counts()
                for label, count in counts.items():
                    st.write(f"- {label}: {count}")
            else:
                if task_key == "disease":
                    st.write("- Cà chua khỏe")
                else:
                    st.write("- Không có kết quả")

    if task_key == "both":
        with st.expander("Bảng kết quả tổng hợp", expanded=True):
            st.dataframe(combined_detections, width="stretch")
    else:
        with st.expander("Bảng kết quả", expanded=True):
            st.dataframe(detections, width="stretch")


if __name__ == "__main__":
    main()
