import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = str(ROOT / "dataset" / "test" / "images")
sys.path.insert(0, str(ROOT / "training" / "common"))

from yolo_pipeline import build_predict_parser, predict


def main() -> None:
    parser = build_predict_parser(
        default_run_name="tomato_fruit_detect",
        default_source=DEFAULT_SOURCE,
        description="Run inference with fruit-only tomato detector.",
    )
    args = parser.parse_args()
    predict(ROOT, args, output_subdir="tomato_fruit_detect_preview")


if __name__ == "__main__":
    main()
