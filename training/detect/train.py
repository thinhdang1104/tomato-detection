import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "common"))

from yolo_pipeline import build_train_parser, parse_train_args, train


def main() -> None:
    parser = build_train_parser(
        default_data="dataset/data.yaml",
        default_run_name="tomato_ripeness_detect",
        description="Train YOLO for tomato ripeness detection.",
    )
    args = parse_train_args(parser)
    train(ROOT, args)


if __name__ == "__main__":
    main()
