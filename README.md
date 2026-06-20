# Tomato AI Detection Project

This repository contains a complete Tomato AI pipeline for:

- Tomato ripeness detection
- Tomato disease detection
- Combined inference mode (ripeness + disease on the same tomato box)

The codebase is organized for reproducible training, evaluation, inference, and report preparation.

## 1. Repository structure

- `app/`: Streamlit application for inference demo
- `training/`: training/evaluate/predict scripts by task
- `tests/`: smoke tests for quick validation
- `data/`: disease dataset metadata (`data.yaml`, source README files)
- `dataset/`: ripeness dataset metadata (`data.yaml`, source README files)
- `runs/`: local training outputs (ignored by Git because of large artifacts)

## 2. Main features

- Vietnamese UI labels for ripeness and disease results
- Combined mode with one tomato box and merged label
- Healthy fallback when disease is not found
- Auto model discovery from newest run (`best.pt`)
- Reproducible train options (seed, deterministic controls)

## 3. Setup

From folder `Tomato`:

```powershell
c:/Study/TTTN/.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## 4. Run application

```powershell
c:/Study/TTTN/.venv/Scripts/python.exe -m streamlit run c:/Study/TTTN/Tomato/app/main.py --server.port 8501 --server.address 0.0.0.0
```

Open:

- Local: http://localhost:8501
- LAN: `http://<your-ip>:8501`

## 5. Training commands

### 5.1 Ripeness model

```powershell
c:/Study/TTTN/.venv/Scripts/python.exe training/detect/train.py --run-name tomato_ripeness_detect --epochs 80 --imgsz 640 --batch 8 --device 0
```

### 5.2 Disease model

```powershell
c:/Study/TTTN/.venv/Scripts/python.exe training/disease/train.py --run-name tomato_disease_detect --epochs 80 --imgsz 640 --batch 8 --device 0
```

## 6. Evaluation and prediction

### Ripeness

```powershell
c:/Study/TTTN/.venv/Scripts/python.exe training/detect/evaluate.py --run-name tomato_ripeness_detect --split test
c:/Study/TTTN/.venv/Scripts/python.exe training/detect/predict.py --run-name tomato_ripeness_detect --source dataset/test/images
```

### Disease

```powershell
c:/Study/TTTN/.venv/Scripts/python.exe training/disease/evaluate.py --run-name tomato_disease_detect --split test
c:/Study/TTTN/.venv/Scripts/python.exe training/disease/predict.py --run-name tomato_disease_detect --source data/test/images
```

## 7. Report-ready artifacts

Use these files for report figures and experiment logs:

- `runs/<run_name>/results.csv`
- `runs/<run_name>/results.png`
- `runs/<run_name>/BoxPR_curve.png`
- `runs/<run_name>/BoxF1_curve.png`
- `runs/<run_name>/confusion_matrix.png`
- `runs/<run_name>/args.yaml`

Recommended completed runs in this project:

- `runs/tomato_ripeness_detect_20260612_gpu`
- `runs/tomato_disease_detect_20260619_gpu`

## 8. Dataset references

Dataset source links are preserved in:

- `data/README.dataset.txt`
- `dataset/README.dataset.txt`

Roboflow export metadata is preserved in:

- `data/README.roboflow.txt`
- `dataset/README.roboflow.txt`

## 9. Smoke test

```powershell
c:/Study/TTTN/.venv/Scripts/python.exe -m pytest tests/smoke/test_smoke_pipeline.py -k app_model_predict -q
```

## 10. Notes for GitHub push

- Large data and training artifacts are ignored by `.gitignore`
- Dataset metadata files are tracked for reproducibility
- Keep model weights (`*.pt`) out of GitHub unless using release assets or LFS
