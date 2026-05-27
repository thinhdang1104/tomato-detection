# YOLO Training Layout

This folder is organized by task so you can add new models without mixing scripts:

- `training/common/`: shared YOLO pipeline helpers.
- `training/detect/`: tomato detection + ripeness scripts.
- `training/disease/`: tomato disease detection scripts.
- `training/train_yolo.py`, `training/evaluate_yolo.py`, `training/predict_yolo.py`: backward-compatible wrappers for detect task.

## 1) Install dependencies

From the `Tomato` folder:

```powershell
pip install -r requirements.txt
```

## 2) Tomato Detect + Ripeness

Train:

```powershell
python training/detect/train.py --run-name tomato_detect --epochs 80
```

Evaluate:

```powershell
python training/detect/evaluate.py --run-name tomato_detect --split test
```

Predict:

```powershell
python training/detect/predict.py --run-name tomato_detect --source test/images
```

Output model:
- `runs/tomato_detect/weights/best.pt`

## 3) Tomato Disease Detect

Put disease dataset under `data/detect_disease/` with its own `data.yaml`, then run:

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
python training/disease/predict.py --run-name tomato_disease_detect --source data/detect_disease/test/images
```

## Notes

- Current ripeness dataset classes in `data.yaml` are `immature tomato` and `tomato`.
- Keep run names by function, for example `tomato_detect`, `tomato_disease_detect`, `tomato_segment`.
