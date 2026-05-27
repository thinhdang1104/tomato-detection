import argparse
from pathlib import Path

from ultralytics import YOLO


def build_train_parser(default_data: str, default_run_name: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", default=default_data, help="Path to dataset YAML file.")
    parser.add_argument("--run-name", default=default_run_name, help="Run folder under Tomato/runs.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO base model checkpoint.")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="0", help="Training device (for example: 0, cpu).")
    return parser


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
        pretrained=True,
        patience=20,
        workers=4,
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
    metrics = model.val(data=str(data_path), split=args.split)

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
