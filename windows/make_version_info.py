#!/usr/bin/env python3
"""Generate a Windows PE VSVersionInfo resource file for PyInstaller (--version-file)."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-[A-Za-z0-9]+\.(\d+))?$")


def parse_version_quad(version: str) -> tuple[int, int, int, int]:
    """Parse a semantic version (e.g. '1.1.1' or '1.1.1-rc.2') into a 4-tuple for Windows PE metadata."""
    match = _VERSION_RE.match((version or "").strip())
    if not match:
        raise ValueError(f"Unsupported version format: {version!r}")
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    build = int(match.group(4)) if match.group(4) is not None else 0
    return (major, minor, patch, build)


def render_version_info(version: str) -> str:
    """Render a PyInstaller-compatible VSVersionInfo text file."""
    quad = parse_version_quad(version)
    clean_version = version.strip().lstrip("v")
    quad_str = ".".join(str(part) for part in quad)
    return (
        "# UTF-8\n"
        "VSVersionInfo(\n"
        "  ffi=FixedFileInfo(\n"
        f"    filevers={quad!r},\n"
        f"    prodvers={quad!r},\n"
        "    mask=0x3f,\n"
        "    flags=0x0,\n"
        "    OS=0x40004,\n"
        "    fileType=0x1,\n"
        "    subtype=0x0,\n"
        "    date=(0, 0)\n"
        "  ),\n"
        "  kids=[\n"
        "    StringFileInfo(\n"
        "      [\n"
        "        StringTable(\n"
        "          '040904B0',\n"
        "          [\n"
        "            StringStruct('CompanyName', 'mfgAkilae'),\n"
        "            StringStruct('FileDescription', 'AI Station - Unified Local AI Launcher & Telemetry Dashboard'),\n"
        f"            StringStruct('FileVersion', {quad_str!r}),\n"
        "            StringStruct('InternalName', 'AI-Station'),\n"
        "            StringStruct('LegalCopyright', 'Copyright (c) mfgAkilae. MIT License.'),\n"
        "            StringStruct('OriginalFilename', 'AI-Station.exe'),\n"
        "            StringStruct('ProductName', 'AI Station'),\n"
        f"            StringStruct('ProductVersion', {clean_version!r}),\n"
        "          ]\n"
        "        )\n"
        "      ]\n"
        "    ),\n"
        "    VarFileInfo([VarStruct('Translation', [1033, 1200])])\n"
        "  ]\n"
        ")\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a PyInstaller Windows version-info file.")
    parser.add_argument("output", type=Path, help="Output path for the generated version-info file")
    parser.add_argument("--version", help="Override version string (defaults to ai_station.__version__)")
    args = parser.parse_args(argv)

    version = args.version
    if not version:
        import ai_station
        version = ai_station.__version__

    text = render_version_info(version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
