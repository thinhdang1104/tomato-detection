import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "common"))

from yolo_pipeline import build_eval_parser, evaluate


def main() -> None:
    parser = build_eval_parser(
        default_data="dataset/data.yaml",
        default_run_name="tomato_ripeness_detect",
        description="Evaluate YOLO tomato ripeness detection model.",
    )
    args = parser.parse_args()
    evaluate(ROOT, args)


if __name__ == "__main__":
    main()
