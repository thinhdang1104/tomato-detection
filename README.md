# Tomato AI Detection Project

This repository contains a complete, reproducible **Tomato AI Computer Vision Pipeline** for:

- **Tomato ripeness detection** (`green`, `halfred`, `red`)
- **Tomato disease detection** (`Anthracnose`, `Bacterial_Spot`, `Blossom end rot`, `Healthy Tomato`, `Spotted wilt Virus`)
- **Combined inference mode** (merging ripeness + disease predictions onto a unified bounding box per tomato)

The codebase is structured for reproducible training, evaluation, hard-case error analysis, real-time Streamlit inference, and automated smoke testing.

---

## 1. Datasets & Training Specifications

Models are trained on **8,718** total annotated images (`640x640`, YOLOv8 format) exported via Roboflow:
- **Ripeness Dataset (`dataset/data.yaml`):** **6,816** images across **3 classes** (`green`, `halfred`, `red`) with 3x data augmentation (horizontal/vertical flip, rotation $\pm 15^\circ$, brightness $\pm 25\%$).
- **Disease Dataset (`data/data.yaml`):** **1,902** images across **5 classes** (`Anthracnose`, `Bacterial_Spot`, `Blossom end rot`, `Healthy Tomato`, `Spotted wilt Virus`).

---

## 2. Repository Structure

- `app/`: Interactive Streamlit dashboard (`app/main.py`) supporting 3 inference modes
- `training/`: Modular training, evaluation, prediction, and hard-case analysis scripts (`common/`, `detect/`, `disease/`, `fruit_detect/`, `configs/`)
- `tests/`: Automated `pytest` smoke tests for pipeline verification
- `data/`: Disease dataset metadata (`data.yaml`, Roboflow README files)
- `dataset/`: Ripeness dataset metadata (`data.yaml`, Roboflow README files)
- `runs/`: Local training outputs (ignored by Git due to large weight artifacts)

---

## 3. Main Features

- **3-Mode Streamlit Dashboard:** Switch seamlessly between Ripeness-only, Disease-only, and Combined inference modes with Vietnamese UI labels
- **Combined IoU Box Merging:** Matches ripeness and disease bounding boxes spatially into a single unified label per fruit with automatic healthy-state fallback
- **Hard-Case Error Analysis (`training/disease/analyze_hard_cases.py`):** Evaluates per-class True Positives, False Positives, and False Negatives at $\text{IoU} \ge 0.50$
- **Auto Model Discovery:** Automatically resolves the latest `best.pt` weights from `runs/` or environment variable overrides
- **Reproducible Training:** Deterministic seed (`seed: 42`) and declarative YAML configuration (`training/configs/ripeness_train.yaml`)

---

## 4. Setup & Run Application

### Install dependencies
```bash
python -m pip install -r requirements.txt
```

### Launch Streamlit web app
```bash
python -m streamlit run app/main.py --server.port 8501 --server.address 0.0.0.0
```
Open in browser: **http://localhost:8501**

---

## 5. Training, Evaluation & Prediction

### 5.1 Ripeness Model
```bash
# Train
python training/detect/train.py --run-name tomato_ripeness_detect --epochs 80 --imgsz 640 --batch 8 --device 0

# Evaluate & Predict
python training/detect/evaluate.py --run-name tomato_ripeness_detect --split test
python training/detect/predict.py --run-name tomato_ripeness_detect --source dataset/test/images
```

### 5.2 Disease Model
```bash
# Train
python training/disease/train.py --run-name tomato_disease_detect --epochs 80 --imgsz 640 --batch 8 --device 0

# Evaluate & Predict
python training/disease/evaluate.py --run-name tomato_disease_detect --split test
python training/disease/predict.py --run-name tomato_disease_detect --source data/test/images
```

---

## 6. Automated Smoke Tests

```bash
python -m pytest tests/smoke/test_smoke_pipeline.py -k app_model_predict -q
```
