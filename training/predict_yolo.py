import runpy
from pathlib import Path


def main() -> None:
    # Backward-compatible entrypoint. Prefer training/detect/predict.py.
    script_path = Path(__file__).resolve().parent / "detect" / "predict.py"
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
