"""Check a downloaded engine against the launch commands of the installed models, before it is selected.

The check compares with the engine used now. A program, argument or hook that the current engine has and the new
one lacks would break a start. What neither engine reveals is not a finding, the trial at the first start covers it.
No model is loaded.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from . import catalog, hardware, supervisor
from .engines import basalt, llamacpp, q27
from .engines import runtime_store as store

# Added after the command is built: by the pool for llama.cpp, by our runner scripts for the others.
_LATE_ARGUMENTS = {
    "basalt": ("--ple-io", "--resident-experts", "--ram-reserve-mib", "--api-key"),
    "strata": ("--engine", "--config", "--api-key"),
    "q27": (),
    "llama": ("--fit", "--fit-target", "--load-mode", "--tensor-split"),
}
# Names inside the engine that our runner scripts replace.
_HOOKS = {
    "basalt": ("grammar_spec",),
    "strata": ("data_dir_of", "reasoning_repeat_coverage"),
    "q27": ("snapshot", "DRAFTS", "can_prefill", "suspend", "sampling_of"),
}


def _kind(engine: str) -> str:
    return "llama" if engine.startswith("llama") else engine


def _backend(key: str) -> str:
    """The backend whose models use this channel."""
    if key.startswith("strata-"):
        return key.split("-")[1]
    backend = key.removeprefix("llama-")
    return backend if key.startswith("llama-") and backend != "nvfp4" else "cuda"


def _sources(root: Path, *, programs: bool = False) -> bytes:
    """Python sources of an engine without its bundled Python, plus its programs on request."""
    parts = []
    for path in sorted(root.rglob("*.py")):
        if not {"python", "vendor", "site-packages", "third_party"}.intersection(path.relative_to(root).parts):
            parts.append(path.read_bytes())
    if programs:
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix in (".exe", "") and path.stat().st_size < 512 * 2**20:
                parts.append(path.read_bytes())
    return b"\n".join(parts)


class _Contract:
    """What one engine install understands."""

    def __init__(self, launch: dict) -> None:
        assets = launch["assets"]
        root = Path(assets["engine_path"])
        self.kind = _kind(launch["engine"])
        self.flags = frozenset()
        if self.kind == "llama":
            self.text = llamacpp.server_help(root, launch.get("backend") or "cuda").encode()
        elif self.kind == "strata":
            self.text = _sources(Path(assets["control_path"])) + _sources(root, programs=True)
        else:
            self.text = _sources(root if self.kind == "basalt" else q27.q27_app_root(root))
            if self.kind == "basalt":
                self.flags = basalt.runtime_flags(root)

    def knows(self, word: str) -> bool:
        if word.startswith("--") and self.flags:
            return word[2:] in self.flags
        return re.search(rb"(?<![\w-])" + re.escape(word.encode()) + rb"(?![\w-])", self.text) is not None


def _words(launch: dict) -> list[str]:
    """Arguments and settings of a launch, including those added later."""
    kind = _kind(launch["engine"])
    config = launch.get("run_config") or {}
    arguments = [str(a).split("=")[0] for a in [*launch["cmd"], *(config.get("args") or [])] if str(a).startswith("--")]
    return list(dict.fromkeys([*arguments, *_LATE_ARGUMENTS[kind], *config, *_HOOKS.get(kind, ())]))


def _uses(launch: dict, key: str) -> str:
    """Name of the install in this channel that the launch uses, else ""."""
    found = store.install_of(launch["assets"].get("engine_path") or "")
    return found[2] if found and found[1] == key else ""


def check(config, card: dict | None, library, key: str, name: str, cancelled=lambda: False) -> str:
    """Return why this install cannot replace the current one, or "" when nothing speaks against it."""
    if card is None:
        return ""
    backend = _backend(key)
    card = dict(card, mem_free=card.get("mem_total") or card.get("mem_free"))
    ram = hardware.host_memory_gib()[0]
    contracts: dict[str, _Contract] = {}

    def contract(launch: dict) -> _Contract:
        path = launch["assets"]["engine_path"]
        if path not in contracts:
            contracts[path] = _Contract(launch)
        return contracts[path]

    wanted = {"basalt": "basalt", "strata": "strata", "q27": "q27"}.get(key.split("-")[0], "llama")
    models = [m for m in (*catalog.MODELS, *(row["id"] for row in (library.models if library else ())))
              if _kind((catalog.get_model(m, library) or {}).get("engine", "")) == wanted]
    with tempfile.TemporaryDirectory(prefix="ai-station-check-") as folder:
        def plan(model: str) -> dict:
            cfg = config.for_model(model)
            cfg.backend = backend
            cfg._pool_run_config_path = Path(folder) / "run.json"  # A real start may be reading the shared one.
            try:
                launch = supervisor.build_launch_spec(cfg, model, backend, card, host_ram_gib=ram, avail_ram_gib=ram,
                                                      library=library)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                launch = {"ok": False, "error": str(exc)}
            return dict(launch, backend=backend)

        for model in models:
            if cancelled():
                raise InterruptedError("Update cancelled")
            now = plan(model)
            if not now["ok"]:
                continue  # Not installed or too large, so there is nothing to compare with.
            with store.trying(key, name):
                new = plan(model)
            title = (catalog.get_model(model, library) or {}).get("short") or model
            if not new["ok"]:
                return f"{title} cannot run on it: {new.get('error') or 'a required part is missing.'}"
            if _uses(new, key) != name:
                if _uses(now, key):
                    return f"{title} cannot run on it: {new.get('error') or 'a required part is missing.'}"
                continue
            if contract(now).text:
                if not contract(new).text:
                    raise RuntimeError("The new version did not report its arguments. Try again later.")
                lost = [w for w in _words(now) if contract(now).knows(w) and not contract(new).knows(w)]
                if lost:
                    return f"{title} needs {', '.join(lost)}, which it no longer has."
    return ""
