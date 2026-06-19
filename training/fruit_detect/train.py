import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "common"))

from yolo_pipeline import build_train_parser, parse_train_args, train


def main() -> None:
    parser = build_train_parser(
        default_data="dataset/data.yaml",
        default_run_name="tomato_fruit_detect",
        description="Train YOLO fruit-only detector for tomato localization.",
    )
    args = parse_train_args(parser)
    args.single_cls = True
    train(ROOT, args)


if __name__ == "__main__":
    main()
