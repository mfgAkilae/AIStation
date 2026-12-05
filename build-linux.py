#!/usr/bin/env python3
"""Build Linux x86_64 AppImage / standalone bundle for AI Station."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    subprocess.check_call([sys.executable, str(ROOT / "make_icon.py")])
    subprocess.check_call([
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir",
        "--name", "ai-station",
        "--add-data", "ai_station/dashboard.html:ai_station",
        "--add-data", "ai_station/templates/gemma4-canonical-2026-07-09.jinja:ai_station/templates",
        "--add-data", "ai_station/engines/basalt_runner.py:ai_station/engines",
        "--add-data", "ai_station/engines/q27_runner.py:ai_station/engines",
        str(ROOT / "run-station.py"),
    ], cwd=ROOT)
    print("Built dist/ai-station/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
