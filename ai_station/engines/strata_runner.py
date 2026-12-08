"""Start the installed Strata control server (`serve.server`) with its bundled dependencies."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

if sys.platform == "win32":
    # Match Strata's own workaround for CPython 3.12's _wmi worker-thread AV on Windows.
    sys.modules["_wmi"] = None


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: strata_runner.py <control_root> <config_json> [server args...]")
    control_root = Path(sys.argv.pop(1)).resolve()
    config_path = Path(sys.argv.pop(1)).resolve()

    extra_paths = [str(control_root), str(control_root / "tools")]
    for entry in reversed(extra_paths):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    os.chdir(control_root)

    rest = list(sys.argv[1:])
    server_script = control_root / "serve" / "server.py"
    sys.argv = [
        str(server_script),
        "--engine", "strata",
        "--config", str(config_path),
        *rest,
    ]
    key = os.environ.pop("AI_STATION_STRATA_API_KEY", "").strip()
    if key:
        sys.argv.extend(["--api-key", key])
    runpy.run_module("serve.server", run_name="__main__")


if __name__ == "__main__":
    main()
