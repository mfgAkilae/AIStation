"""Test environment isolation helpers — ensures unit tests never touch real user configs."""

from __future__ import annotations

import os
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from ai_station import github_account
from ai_station.engines import qwen4


def isolate(case) -> None:
    """Keep one test away from the settings and benchmark database of a real installation."""
    env = isolated_env()
    env.__enter__()
    case.addCleanup(env.__exit__, None, None, None)


@contextmanager
def isolated_env():
    """Redirect HOME / USERPROFILE / LOCALAPPDATA / APPDATA / XDG_* to a fresh temporary directory."""
    keys = (
        "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
        "XDG_CONFIG_HOME", "XDG_DATA_HOME", "PI_CODING_AGENT_DIR", "DSH_HOME",
    )
    old = {k: os.environ.get(k) for k in keys}
    with tempfile.TemporaryDirectory(prefix="ai_station_test_", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        os.environ["HOME"] = str(root)
        os.environ["USERPROFILE"] = str(root)
        os.environ["LOCALAPPDATA"] = str(root / "LocalAppData")
        os.environ["APPDATA"] = str(root / "AppData")
        os.environ["XDG_CONFIG_HOME"] = str(root / "xdg_config")
        os.environ["XDG_DATA_HOME"] = str(root / "xdg_data")
        os.environ.pop("PI_CODING_AGENT_DIR", None)
        os.environ.pop("DSH_HOME", None)
        # The OS credential store ignores these variables, so tests get their own credential name.
        target = f"AIStation-test/{uuid.uuid4()}"
        try:
            with mock.patch.object(github_account, "CREDENTIAL_TARGET", target), \
                 mock.patch.object(qwen4, "_system_cublas", return_value=True):
                yield root
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
