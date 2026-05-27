import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "common"))

from yolo_pipeline import build_train_parser, train


def main() -> None:
    parser = build_train_parser(
        default_data="data.yaml",
        default_run_name="tomato_detect",
        description="Train YOLO for tomato detection and ripeness detection.",
    )
    args = parser.parse_args()
    train(ROOT, args)


if __name__ == "__main__":
    main()
