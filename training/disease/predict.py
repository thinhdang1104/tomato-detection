import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = str(ROOT / "data" / "test" / "images")
sys.path.insert(0, str(ROOT / "training" / "common"))

from yolo_pipeline import build_predict_parser, predict


def main() -> None:
    parser = build_predict_parser(
        default_run_name="tomato_disease_detect",
        default_source=DEFAULT_SOURCE,
        description="Run inference with YOLO tomato disease detection model.",
    )
    args = parser.parse_args()
    predict(ROOT, args, output_subdir="tomato_disease_detect_preview")


if __name__ == "__main__":
    main()
