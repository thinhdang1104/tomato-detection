import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def build_train_parser(default_data: str, default_run_name: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None, help="Optional YAML config file for training defaults.")
    parser.add_argument("--data", default=default_data, help="Path to dataset YAML file.")
    parser.add_argument("--run-name", default=default_run_name, help="Run folder under Tomato/runs.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO base model checkpoint.")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="0", help="Training device (for example: 0, cpu).")
    parser.add_argument("--workers", type=int, default=4, help="Number of dataloader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training.")
    parser.add_argument(
        "--single-cls",
        action="store_true",
        help="Train all classes as one class (useful for fruit-only detector).",
    )
    return parser


def parse_train_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    pre_args, _ = parser.parse_known_args()
    if not pre_args.config:
        return parser.parse_args()

    config_path = Path(pre_args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Cannot find training config file: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if not isinstance(cfg, dict):
        raise ValueError("Training config must be a key-value YAML mapping.")

    valid_keys = {action.dest for action in parser._actions}
    invalid_keys = sorted(set(cfg.keys()) - valid_keys)
    if invalid_keys:
        raise ValueError(f"Unknown keys in training config: {', '.join(invalid_keys)}")

    parser.set_defaults(**cfg)
    return parser.parse_args()


def build_eval_parser(default_data: str, default_run_name: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", default=default_data, help="Path to dataset YAML file.")
    parser.add_argument("--run-name", default=default_run_name, help="Run folder under Tomato/runs.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split to evaluate.")
    return parser


def build_predict_parser(default_run_name: str, default_source: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run-name", default=default_run_name, help="Run folder under Tomato/runs.")
    parser.add_argument("--source", default=default_source, help="Image or folder path for inference.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    return parser


def train(root: Path, args: argparse.Namespace) -> None:
    data_path = (root / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Cannot find dataset YAML at: {data_path}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(root / "runs"),
        name=args.run_name,
        device=args.device,
        single_cls=args.single_cls,
        pretrained=True,
        patience=20,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        verbose=True,
    )


def evaluate(root: Path, args: argparse.Namespace) -> None:
    data_path = (root / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Cannot find dataset YAML at: {data_path}")

    best_weights = root / "runs" / args.run_name / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Cannot find trained model at: {best_weights}. Run training first.")

    model = YOLO(str(best_weights))
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        project=str(root / "runs"),
        name=f"{args.run_name}_eval_{args.split}",
        exist_ok=True,
    )

    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)


def predict(root: Path, args: argparse.Namespace, output_subdir: str) -> None:
    best_weights = root / "runs" / args.run_name / "weights" / "best.pt"
    source_path = Path(args.source)
    source_path = (root / source_path).resolve() if not source_path.is_absolute() else source_path

    if not best_weights.exists():
        raise FileNotFoundError(f"Cannot find trained model at: {best_weights}. Run training first.")

    if not source_path.exists():
        raise FileNotFoundError(f"Cannot find inference source: {source_path}")

    model = YOLO(str(best_weights))
    model.predict(
        source=str(source_path),
        imgsz=args.imgsz,
        conf=args.conf,
        save=True,
        project=str(root / "runs" / "inference"),
        name=output_subdir,
    )
