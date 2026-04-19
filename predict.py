"""Root-level wrapper for src/predict.py.

Usage:
    python predict.py <image_path>
"""

import subprocess
import sys
from pathlib import Path


def _forward_to_compatible_python() -> int:
    """Forward execution to a known compatible Python interpreter if available."""
    project_root = Path(__file__).resolve().parent
    src_predict = project_root / "src" / "predict.py"

    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python311" / "python.exe",
        Path.home() / ".conda" / "envs" / "cnn_env" / "python.exe",
    ]

    current_exe = Path(sys.executable).resolve()

    for exe in candidates:
        if exe.exists() and exe.resolve() != current_exe:
            cmd = [str(exe), str(src_predict), *sys.argv[1:]]
            return subprocess.call(cmd)

    return 1


if __name__ == "__main__":
    try:
        from src.predict import main

        main()
    except ModuleNotFoundError:
        exit_code = _forward_to_compatible_python()
        if exit_code != 0:
            print(
                "No compatible Python environment found. "
                "Use Python 3.11 or install requirements in your current environment."
            )
        raise SystemExit(exit_code)
