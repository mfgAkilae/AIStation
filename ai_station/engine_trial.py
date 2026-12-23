"""A new engine install is on trial until it has answered a model of the family.

If it fails first, the supervisor starts the last working install in the same go.
"""

from __future__ import annotations

import json
import logging
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

from .engines import runtime_store as store

LOG = logging.getLogger("ai-station")
PROBE_TIMEOUT = 120.0
# Reasons that would hit the old install too, or that depend on what else runs right now.
_NOT_THE_ENGINE = re.compile(
    r"out of (?:device )?memory|cudaMalloc failed|failed to allocate|lower --max-context|bad_alloc|MemoryError|"
    r"needs \d+ MiB,\s*\d+ MiB available|cannot allocate memory|paging file|no space left|"
    r"address already in use|only one usage of each socket address|WinError 10048",
    re.I,
)
_WEIGHTS = ("target_path", "drafter_path", "mmproj_path", "lora_path", "ple_path", "mtp_path", "loop_path",
            "dflash2_path", "vision_path")


class Trial(NamedTuple):
    prefix: Path
    key: str
    name: str
    family: str

    def _record(self, mark) -> None:
        try:
            mark(self.prefix, self.key, self.name, self.family)
        except OSError:
            LOG.exception("Could not save the trial result of %s", self.name)  # The engine runs. Try again next start.

    def passed(self) -> None:
        self._record(store.mark_good)

    def failed(self) -> None:
        self._record(store.mark_bad)


def install(launch: dict) -> Trial | None:
    """The managed install this launch uses. Pinned engines and custom paths have none."""
    found = store.install_of((launch.get("assets") or {}).get("engine_path") or "")
    return Trial(*found, launch["family"]) if found and launch.get("family") else None


def pending(launch: dict) -> Trial | None:
    """The install to watch, or None once it has answered this family."""
    trial = install(launch)
    if trial is None or launch.get("trial") is False:
        return None
    good = store.read(trial.prefix, trial.key).get("good")
    return None if isinstance(good, dict) and good.get(trial.family) == trial.name else trial


def spare(launch: dict, trial: Trial, plan_again, log: str) -> dict | None:
    """The same model on another installed engine, or None if the engine is not the likely cause."""
    if _NOT_THE_ENGINE.search(log):
        return None
    assets = launch.get("assets") or {}
    if any(assets.get(key) and not Path(assets[key]).exists() for key in _WEIGHTS):
        return None
    try:
        with store.for_family(trial.family), store.without(trial.key, trial.name):
            other = plan_again()
    except (RuntimeError, ValueError, OSError, KeyError):
        return None
    if not other.get("ok") or other["engine"] != launch["engine"]:
        return None
    used = install(other)
    same = (used and used[:3] == trial[:3]) or other["assets"].get("engine_path") == assets.get("engine_path")
    return None if same else other


def port_free(host: str, port: int, timeout: float = 0.0) -> bool:
    """Nothing answers on this port, so the next answer can only come from the engine started next."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                pass
        except OSError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def probe(config, model: str, process) -> tuple[str, str]:
    """Ask for one short answer: ("answered" | "failed" | "unclear", detail)."""
    request = urllib.request.Request(
        f"http://{config.local_host}:{config.api_port}/v1/chat/completions",
        data=json.dumps({"model": model, "max_tokens": 48, "stream": False, "messages": [
            {"role": "user", "content": "Reply with the single word: ready"}]}).encode(),
        headers={"Content-Type": "application/json"})
    if config.api_key:
        request.add_header("Authorization", f"Bearer {config.api_key}")
    try:
        with urllib.request.urlopen(request, timeout=PROBE_TIMEOUT) as response:
            message = json.load(response)["choices"][0]["message"]
        if process.poll() is not None:
            return "failed", "The engine ended during the test request."
        if any(str(message.get(k) or "").strip() for k in ("content", "reasoning_content", "reasoning")):
            return "answered", ""
        return "unclear", "The test answer was empty."
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(400).decode("utf-8", "replace").strip()
        broken = exc.code >= 500 and exc.code not in (501, 503)  # Not a chat model, or still busy.
        return "failed" if broken else "unclear", f"The test request returned HTTP {exc.code}: {detail}"
    except TimeoutError:
        return "failed", f"The engine gave no answer within {PROBE_TIMEOUT:.0f} seconds."
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        deadline = time.monotonic() + 3
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        detail = f"The test request got no usable answer: {exc}"
        return "unclear" if process.poll() is None else "failed", detail
