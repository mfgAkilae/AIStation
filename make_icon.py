"""Pure-Python stdlib icon generator for AI Station (.ico and .png, zero external dependencies)."""

from __future__ import annotations

import sys
from pathlib import Path

from ai_station.icon import build_icons, render, render_ico, render_icon, render_svg

__all__ = ["build_icons", "render", "render_ico", "render_icon", "render_svg"]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        dest = Path(sys.argv[1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix.lower() == ".png":
            dest.write_bytes(render(256))
        else:
            dest.write_bytes(render_ico())
        print(f"Generated {dest}")
    else:
        ico, png = build_icons(Path(__file__).resolve().parent / "packaging")
        print(f"Generated {ico} and {png}")
