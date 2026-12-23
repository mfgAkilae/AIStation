"""Background engine checks, verified staging and next-launch activation."""

from __future__ import annotations

import os
import platform
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

from . import engine_releases as feeds
from .config import Config
from .engines import basalt, llamacpp, q27, qwen4, strata
from .engines import runtime_store as store
from .engines.runtime_download import download_verified, extract_archive


def _unpack(archive: Path, dest: Path, complete) -> None:
    extract_archive(archive, dest)
    if not complete(dest):
        children = [p for p in dest.iterdir() if p.is_dir() and complete(p)]
        if len(children) != 1:
            raise ValueError(f"Incomplete runtime in {archive.name}")
        inner = children[0]
        temp = dest.with_name(dest.name + "-outer")
        dest.rename(temp)
        (temp / inner.name).rename(dest)


def install(prefix: Path, key: str, release: feeds.Release, progress, cancelled) -> str:
    """Return a new immutable directory name. Publication is a separate atomic step."""
    folder = store.directory(prefix, key)
    folder.mkdir(parents=True, exist_ok=True)
    name = release.version + "-" + uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        stage = work / "runtime"
        stage.mkdir()
        for index, asset in enumerate(release.assets):
            path = work / asset.name
            progress(asset.name, 0, asset.size)
            download_verified(asset.url, path, asset.sha256,
                              lambda n, total, asset=asset: progress(asset.name, n, total or asset.size), cancelled)
            if path.stat().st_size != asset.size:
                raise ValueError(f"Incorrect size for {asset.name}")
            if key.startswith("llama-"):
                qwen4._unpack(path, stage)
            elif key.startswith("strata-"):
                if index == 0:
                    _unpack(path, stage / "control", strata._control_complete)
                else:
                    _unpack(path, stage / "shape", strata._engine_complete)
            elif key == "q27":
                _unpack(path, stage, lambda p: q27.q27_library_path(p).is_file()
                        and q27.q27_server_path(p).is_file() and (p / "python/python.exe").is_file())
                (stage / ".engine_version").write_text(f"q27-{release.version}\n", encoding="utf-8")
            else:
                _unpack(path, stage, basalt._has_core)
                if basalt.find_py_env(prefix, stage) is None:
                    basalt._install_py_env_runtime(prefix, None, cancelled, lambda msg: progress(msg, 0, 0))
        if key.startswith("llama-"):
            exe = stage / ("llama-server.exe" if feeds.WIN else "llama-server")
            if (
                not exe.is_file()
                or (key in ("llama-cuda", "llama-nvfp4") and not llamacpp._cuda_runtime_present(exe))
                or (key == "llama-rocm" and not llamacpp._rocm_runtime_present(exe))
            ):
                raise ValueError("Incomplete llama.cpp runtime")
            if not feeds.WIN:
                exe.chmod(0o755)
            version = llamacpp.llama_server_version(exe)
            match = re.search(r"\bbuild (\d+)\b", version) or re.match(r"b?(\d+)(?: |$)", version)
            if key == "llama-nvfp4":
                # Locally compiled NVFP4 builds report build 1 instead of the upstream tag.
                if not version or not llamacpp.server_supports_kv_type(exe, "nvfp4"):
                    raise ValueError("This Qwen4 build lacks NVFP4 KV support")
            elif not match or match[1] != release.version[1:]:
                raise ValueError(f"llama-server --version failed or does not match {release.version}")
        if cancelled():
            raise InterruptedError("Update cancelled")
        stage.rename(folder / name)
    return name


def _installed(config: Config, key: str, pkg: dict | None) -> str:
    prefix = config.resolved_work_dir()
    if key.startswith("basalt"):
        root = basalt.find_runtime(prefix, need_loop=key == "basalt-loop")
        if not root:
            return ""
        if store.managed(root):
            return store.version(root)
        return root.name.removeprefix("basalt-")
    if key.startswith("strata-"):
        control, engine, comp, selected = strata.resolve_runtime(prefix, pkg)
        if not control or not engine:
            return ""
        if comp and comp.parent == store.directory(prefix, key):
            return store.version(comp)
        return f"{strata.control_version(selected)}-{selected['version']}"
    if key == "q27":
        root = q27.find_runtime(prefix)
        if not root:
            return ""
        try:
            return (root / ".engine_version").read_text(encoding="utf-8").strip().removeprefix("q27-")
        except OSError:
            return q27.Q27_VERSION
    backend = key.removeprefix("llama-")
    server = store.llama_server(prefix, backend)
    if server:
        return store.version(server.parent)
    if backend == "nvfp4":
        return _build(qwen4.find_executable(prefix), prefix)
    installed = _build(qwen4.find_executable(prefix, key="qwen4-ista-iq3xxs", backend=backend), prefix)
    if not installed and not config.llama_server_bin:
        installed = _build(llamacpp.find_llama_server(config, backend), config.resolved_bin_dir())
    return installed


def _build(server: Path | None, root: Path) -> str:
    """Read the build tag from one of our own `b<number>-...` folders."""
    if not server or not server.is_relative_to(root):
        return ""
    return next((m[1] for part in server.relative_to(root).parts
                 if (m := re.fullmatch(r"(?:llama-)?(b\d+)-.+", part))), "")


def _newer(key: str, latest: str, current: str) -> bool:
    if key.startswith("strata-") and current:
        old = [feeds.numbers(v) for v in current.split("-")]
        new = [feeds.numbers(v) for v in latest.split("-")]
        return len(old) == 2 and new != old and all(a >= b for a, b in zip(new, old))
    return feeds.numbers(latest) > feeds.numbers(current)


class EngineUpdates:
    INTERVAL = 24 * 3600

    def __init__(self, config: Config, card, changed, *, account=None):
        self.account = account
        self.config = config
        self.card = card
        self.changed = changed
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.busy = False
        self.message = ""
        self.next_check = 0.0
        self.releases: dict[str, feeds.Release] = {}
        self.rows: dict[str, dict] = {}
        self.pkg = None

    def snapshot(self):
        with self.lock:
            return {"busy": self.busy, "message": self.message,
                    "engines": [dict(row) for row in self.rows.values()]}

    def periodic(self):
        if self.config.mock or not self.config.check_updates or time.monotonic() < self.next_check:
            return
        self.start("check", automatic=True)

    def start(self, action, key="", *, automatic=False, enabled=None):
        with self.lock:
            if self.busy:
                return False
            if self.config.mock:
                raise ValueError("Runtime updates are unavailable in mock mode")
            if action not in ("check", "install", "rollback", "auto"):
                raise ValueError("Unknown update action")
            if action != "check" and (not isinstance(key, str) or key not in self.rows):
                raise ValueError("Check engines first")
            if action == "auto" and not isinstance(enabled, bool):
                raise ValueError("Expected a boolean auto-update preference")
            if action == "install" and not self.rows[key].get("available"):
                raise ValueError("No compatible update available")
            self.cancel.clear()
            self.busy = True
            self.message = "Checking releases…" if action == "check" else "Updating…"
            if action == "check" and automatic:
                self.next_check = time.monotonic() + self.INTERVAL
            threading.Thread(target=self._run, args=(action, key, automatic, enabled),
                             name="engine-updates", daemon=True).start()
            return True

    def _run(self, action, key, automatic, enabled):
        try:
            if action == "check":
                self._check(automatic)
            elif action == "install":
                self._activate(key)
            else:
                prefix = self.config.resolved_work_dir()
                state = store.read(prefix, key)
                if action == "auto":
                    state["auto"] = enabled
                else:
                    if "previous" not in state:
                        raise ValueError("No rollback available")
                    state["active"] = state.pop("previous")
                    state["auto"] = False
                store.save(prefix, key, state)
                self._refresh(key)
                self.changed()
            if self.cancel.is_set():
                self.message = "Cancelled"
            elif action == "check":
                errors = sum("error" in row for row in self.rows.values())
                self.message = f"Check complete with {errors} errors" if errors else "Check complete"
            else:
                self.message = "Preference saved" if action == "auto" else "Ready for the next model start"
        except InterruptedError:
            self.message = "Cancelled"
        except Exception as exc:
            self.message = f"Engine update failed: {exc}"
        finally:
            with self.lock:
                self.busy = False

    def _refresh(self, key):
        current = _installed(self.config, key, self.pkg)
        state = store.read(self.config.resolved_work_dir(), key)
        release = self.releases.get(key)
        latest = release.version if release else ""
        with self.lock:
            self.rows[key].update(current=current, latest=latest, auto=bool(state.get("auto")),
                                  rollback="previous" in state, available=bool(latest and _newer(key, latest, current)),
                                  size=sum(a.size for a in release.assets) if release else 0)

    def _check(self, automatic):
        if platform.machine().lower() not in ("x86_64", "amd64"):
            raise ValueError("Engine updates currently require x64")
        self.pkg = strata.select_engine_package(self.card())
        sources = {"basalt": ("Basalt", lambda: feeds.basalt_release(self.account)),
                   "basalt-loop": ("Basalt Loop", lambda: feeds.loop_release(self.account))}
        if self.pkg:
            sources[strata.update_key(self.pkg)] = (f"Strata · {self.pkg['variant']}", lambda: feeds.strata_release(self.pkg, self.account))
        builds = None

        def llama(backend):
            nonlocal builds
            if builds is None:
                builds = feeds._json("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", account=self.account)
            return feeds.llama_release(backend, builds)

        sources["llama-cuda"] = ("llama.cpp · CUDA", lambda: llama("cuda"))
        sources["llama-vulkan"] = ("llama.cpp · Vulkan", lambda: llama("vulkan"))
        if (
            (self.pkg and self.pkg.get("backend") == "hip")
            or self.config.backend == "rocm"
            or store.llama_server(self.config.resolved_work_dir(), "rocm") is not None
        ):
            sources["llama-rocm"] = ("llama.cpp · ROCm 10.0", lambda: llama("rocm"))
        sources["llama-nvfp4"] = ("llama.cpp · Qwen4 NVFP4 KV", lambda: feeds.nvfp4_release(self.account))
        if feeds.WIN and not (os.getenv("AI_STATION_Q27_DIR") or os.getenv("QWEN_STATION_Q27_DIR")):
            sources["q27"] = ("q27", lambda: feeds.q27_release(self.account))
        with self.lock:
            self.rows = {key: {"id": key, "label": label} for key, (label, _) in sources.items()}
            self.releases.clear()
        for key, (_, source) in sources.items():
            if self.cancel.is_set():
                with self.lock:
                    self.rows = {k: v for k, v in self.rows.items() if "current" in v}
                return
            try:
                self.releases[key] = source()
            except Exception as exc:
                with self.lock:
                    self.rows[key]["error"] = str(exc)
            self._refresh(key)
        if automatic:
            for key, row in self.rows.items():
                if self.cancel.is_set() or not self.config.check_updates:
                    break
                if row["auto"] and row["current"] and row["available"]:
                    try:
                        self._activate(key)
                    except Exception as exc:
                        with self.lock:
                            row["error"] = str(exc)

    def _activate(self, key):
        prefix = self.config.resolved_work_dir()
        self._refresh(key)
        if not self.rows[key]["available"]:
            raise ValueError("Engine is already up to date")

        def progress(name, done, total):
            self.message = f"{name} · {done / total:.0%}" if total else name

        name = install(prefix, key, self.releases[key], progress, self.cancel.is_set)
        if self.cancel.is_set():
            raise InterruptedError("Update cancelled")
        state = store.read(prefix, key)
        state.update(previous=state.get("active"), active=name)
        store.save(prefix, key, state)
        self._refresh(key)
        self.changed()
