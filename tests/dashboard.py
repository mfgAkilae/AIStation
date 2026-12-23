"""The dashboard's files as one text, for checks that only look for markup or code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "ai_station"


def dashboard_source() -> str:
    return "\n".join((ROOT / f"dashboard.{kind}").read_text(encoding="utf-8") for kind in ("html", "css", "js"))
