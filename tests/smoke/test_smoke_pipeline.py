from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PYTHON_EXE = Path(sys.executable)


def _first_test_image() -> Path | None:
    test_images = ROOT / "dataset" / "test" / "images"
    if not test_images.exists():
        return None

    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        files = sorted(test_images.glob(pattern))
        if files:
            return files[0]
    return None


def _find_ripeness_run_name() -> str | None:
    for best in sorted((ROOT / "runs").glob("tomato_ripeness_detect*/weights/best.pt"), reverse=True):
        return best.parents[1].name
    return None


def test_app_model_predict_smoke() -> None:
    best = next((ROOT / "runs").glob("tomato_ripeness_detect*/weights/best.pt"), None)
    image_path = _first_test_image()
    if best is None or image_path is None:
        pytest.skip("Missing trained ripeness model or dataset test image for smoke test.")

    from app.main import load_model

    model = load_model(str(best))
    image = Image.open(image_path).convert("RGB")
    result = model.predict(source=image, conf=0.25, imgsz=640, verbose=False)[0]
    assert result is not None


@pytest.mark.slow
def test_detect_train_dry_run_smoke() -> None:
    image_path = _first_test_image()
    if image_path is None:
        pytest.skip("Missing dataset test images.")

    cmd = [
        str(PYTHON_EXE),
        str(ROOT / "training" / "detect" / "train.py"),
        "--config",
        str(ROOT / "training" / "configs" / "ripeness_train.yaml"),
        "--run-name",
        "smoke_detect_train",
        "--epochs",
        "1",
        "--imgsz",
        "320",
        "--batch",
        "4",
        "--device",
        "cpu",
        "--workers",
        "0",
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.slow
def test_detect_predict_script_smoke() -> None:
    image_path = _first_test_image()
    run_name = _find_ripeness_run_name()
    if image_path is None or run_name is None:
        pytest.skip("Missing dataset test image or trained ripeness run.")

    cmd = [
        str(PYTHON_EXE),
        str(ROOT / "training" / "detect" / "predict.py"),
        "--run-name",
        run_name,
        "--source",
        str(image_path),
        "--conf",
        "0.25",
        "--imgsz",
        "640",
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
