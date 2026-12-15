"""Atomic selection of side-by-side engine installs. Original runtimes stay untouched."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..config import _atomic_write_json


def directory(prefix: Path, key: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]+", key):
        raise ValueError("Invalid runtime key")
    return prefix / "engine" / "updates" / key


def read(prefix: Path, key: str) -> dict:
    try:
        state = json.loads((directory(prefix, key) / "selection.json").read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def save(prefix: Path, key: str, state: dict) -> None:
    _atomic_write_json(directory(prefix, key) / "selection.json", state)


def selected(prefix: Path, key: str) -> Path | None:
    name = read(prefix, key).get("active")
    semver = r"[0-9]+\.[0-9]+\.[0-9]+"
    pattern = semver
    if key.startswith("strata-"):
        pattern = semver + "-" + semver
    elif key.startswith("llama-"):
        pattern = r"b[0-9]+"
    elif key == "basalt-loop":
        pattern += r"-loop[0-9]+"
    if isinstance(name, str) and re.fullmatch(pattern + r"-[0-9a-f]{12}", name):
        path = directory(prefix, key) / name
        if path.is_dir():
            return path
    return None


def managed(root: Path) -> bool:
    return root.parent.parent.name == "updates" and root.parent.parent.parent.name == "engine"


def version(root: Path) -> str:
    """Managed directory names end in a unique installation ID."""
    return root.name.rsplit("-", 1)[0]


def llama_server(prefix: Path, backend: str) -> Path | None:
    if backend not in ("vulkan", "cuda", "nvfp4"):
        return None
    root = selected(prefix, f"llama-{backend}")
    if root:
        exe = root / ("llama-server.exe" if os.name == "nt" else "llama-server")
        if exe.is_file():
            return exe
    return None
