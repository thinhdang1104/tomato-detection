# YOLO Training Layout

This folder is organized by task so you can add new models without mixing scripts:

- `training/common/`: shared YOLO pipeline helpers.
- `training/fruit_detect/`: fruit-only detector scripts (stage 1 in two-model pipeline).
- `training/detect/`: tomato detection + ripeness scripts.
- `training/disease/`: tomato disease detection scripts.
- `training/train_yolo.py`, `training/evaluate_yolo.py`, `training/predict_yolo.py`: backward-compatible wrappers for detect task.

## 1) Install dependencies

From the `Tomato` folder:

```powershell
pip install -r requirements.txt
```

## 1.1) Reproducible train config (recommended)

Use default config file at `training/configs/ripeness_train.yaml` and override only what you need:

```powershell
python training/detect/train.py --config training/configs/ripeness_train.yaml --epochs 30 --device 0
```

## 2) Tomato Ripeness Detect

Ripeness dataset source for detect pipeline:
- `dataset/data.yaml`

Train:

```powershell
python training/detect/train.py --run-name tomato_ripeness_detect --epochs 80
```

Evaluate:

```powershell
python training/detect/evaluate.py --run-name tomato_ripeness_detect --split test
```

Predict:

```powershell
python training/detect/predict.py --run-name tomato_ripeness_detect --source dataset/test/images
```

Output model:
- `runs/tomato_ripeness_detect/weights/best.pt`

## 3) Tomato Fruit Detect (Stage 1 model)

This model detects only tomato fruits (single class) and is used as stage 1 before ripeness analysis.

Train:

```powershell
python training/fruit_detect/train.py --run-name tomato_fruit_detect --epochs 60
```

Evaluate:

```powershell
python training/fruit_detect/evaluate.py --run-name tomato_fruit_detect --split test
```

Predict:

```powershell
python training/fruit_detect/predict.py --run-name tomato_fruit_detect --source dataset/test/images
```

Output model:
- `runs/tomato_fruit_detect/weights/best.pt`

## 4) Tomato Disease Detect

Disease dataset source:
- `data/data.yaml`

Then run:

Train:

```powershell
python training/disease/train.py --run-name tomato_disease_detect --epochs 80
```

Evaluate:

```powershell
python training/disease/evaluate.py --run-name tomato_disease_detect --split test
```

Predict:

```powershell
python training/disease/predict.py --run-name tomato_disease_detect --source data/test/images
```

Output model:
- `runs/tomato_disease_detect/weights/best.pt`

## Notes

- Current ripeness dataset classes in `dataset/data.yaml` are `green`, `halfred`, and `red`.
- Keep run names by function, for example `tomato_fruit_detect`, `tomato_ripeness_detect`, `tomato_disease_detect`, `tomato_segment`.

## Smoke tests

Run quick app/model smoke test:

```powershell
pytest tests/smoke/test_smoke_pipeline.py -k app_model_predict -q
```

Run full smoke suite (includes slow train/predict checks):

```powershell
pytest tests/smoke/test_smoke_pipeline.py -m "slow or not slow" -q
```

## Streamlit app model selection

- App file: `app/main.py`
- Supports 3 modes in UI: ripeness, disease, and combined (ripeness + disease).
- Automatically picks newest `best.pt` by task prefix (`tomato_ripeness_detect*` or `tomato_disease_detect*`).
- Optional environment overrides:
	- `TOMATO_RIPENESS_MODEL_PATH`
	- `TOMATO_DISEASE_MODEL_PATH`
	- `TOMATO_MODEL_PATH` (global override for both modes)

## Report assets from completed training runs

For each run, training logs and charts are saved under `runs/<run_name>/`:

- `results.csv`: per-epoch metrics
- `results.png`, `BoxPR_curve.png`, `BoxF1_curve.png`: summary plots
- `confusion_matrix.png`: confusion matrix
- `args.yaml`: training hyper-parameters used for the run

Suggested run folders used in this project:

- `runs/tomato_ripeness_detect_20260612_gpu`
- `runs/tomato_disease_detect_20260619_gpu`
