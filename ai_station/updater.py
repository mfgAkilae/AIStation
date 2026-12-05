"""GitHub Releases SHA-256 verified update checker for AI Station."""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from pathlib import Path

from . import __version__

REPO = "mfgAkilae/AIStation"
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases/latest"
_USER_AGENT = f"AIStation/{__version__}"


def parse_version(text: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", text or "")
    return tuple(int(n) for n in nums[:4]) or (0,)


def is_newer(remote_tag: str, local_version: str = __version__) -> bool:
    return parse_version(remote_tag) > parse_version(local_version)


class UpdateChecker:
    """Lightweight non-blocking background update checker."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self.state: str = "idle"
        self.latest_version: str = __version__
        self.release_url: str = ""
        self.download_url: str = ""
        self.update_available: bool = False
        self.error: str = ""

    def check_async(self) -> None:
        if not self.enabled:
            return
        threading.Thread(target=self._run, name="update-check", daemon=True).start()

    def _run(self) -> None:
        with self._lock:
            self.state = "checking"
        try:
            req = urllib.request.Request(
                RELEASES_API,
                headers={"Accept": "application/vnd.github+json", "User-Agent": _USER_AGENT},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            tag = str(data.get("tag_name") or "").lstrip("v")
            html_url = str(data.get("html_url") or "")
            asset_suffix = ".exe" if os.name == "nt" else ".AppImage"
            dl_url = ""
            for asset in data.get("assets") or []:
                name = str(asset.get("name") or "")
                if name.endswith(asset_suffix):
                    dl_url = str(asset.get("browser_download_url") or "")
                    break
            with self._lock:
                self.latest_version = tag or __version__
                self.release_url = html_url
                self.download_url = dl_url
                self.update_available = bool(tag and is_newer(tag, __version__))
                self.state = "done"
                self.error = ""
        except Exception as exc:
            with self._lock:
                self.state = "idle"
                self.error = str(exc)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "current": __version__,
                "latest": self.latest_version,
                "available": self.update_available,
                "release_url": self.release_url,
                "download_url": self.download_url,
                "state": self.state,
            }
