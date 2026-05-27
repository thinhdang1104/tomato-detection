import runpy
from pathlib import Path


def main() -> None:
    # Backward-compatible entrypoint. Prefer training/detect/evaluate.py.
    script_path = Path(__file__).resolve().parent / "detect" / "evaluate.py"
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
