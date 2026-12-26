"""Setup & on-demand engine/model provisioning state machine for AI Station."""

from __future__ import annotations

import shutil
import threading
import time
from collections import deque
from pathlib import Path

from . import catalog, installer, provision
from .config import Config, save_settings, suggest_storage_dir
from .engines.runtime_download import DownloadCancelled


class SetupManager:
    """Thread-safe state machine for initial setup and on-demand model/engine downloads."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self.state: str = "idle"  # idle | checking | needed | running | done | failed
        self.model_id: str = ""
        self.backend: str = "auto"
        self.step: str = ""
        self.detail: str = ""
        self.done_bytes: int = 0
        self.total_bytes: int = 0
        self.progress: float = 0.0
        self.error: str = ""
        self.started_at: float = 0.0
        self.missing_gb: float = 0.0
        self.upgrade: str = ""  # What the model lacks although its weights are here.
        self.conversion = False
        self.disk_free_gb: float = 0.0
        self.reused_from: list[str] = []
        self.log: deque[str] = deque(maxlen=250)

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.log.append(f"[{ts}] {msg}")

    def _disk_free_gb(self, folder: Path) -> float:
        probe = folder
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            return round(shutil.disk_usage(probe).free / 1e9, 1)
        except OSError:
            return 0.0

    def check(
        self,
        model_id: str,
        backend: str,
        library=None,
        plan: dict | None = None,
        *,
        card: dict | None = None,
        host_ram_gib: float = 0.0,
    ) -> dict:
        mid = catalog.resolve_model_id(model_id)
        if self.config.mock:
            with self._lock:
                self.state = "done"
                self.model_id = mid
                self.backend = backend
                self.missing_gb = 0.0
                self.upgrade = ""
                self.error = ""
            return self.snapshot()

        status = provision.check_installation(
            self.config, mid, backend, library=library, plan=plan, card=card, host_ram_gib=host_ram_gib,
        )
        free_gb = self._disk_free_gb(self.config.resolved_models_dir())
        with self._lock:
            if self.state != "running":
                self.conversion = False
                self.model_id = mid
                self.backend = backend
                self.missing_gb = float(status.get("missing_gb") or 0.0)
                self.upgrade = provision.setup_needed(status)
                self.disk_free_gb = free_gb
                self.reused_from = list(status.get("reused_from") or [])
                self.state = "done" if status.get("ready") else "needed"
                self.error = ""
        return self.snapshot()

    def start(
        self,
        model_id: str,
        backend: str,
        *,
        storage_dir: str = "",
        models_dir: str = "",
        library=None,
        plan: dict | None = None,
        card: dict | None = None,
        host_ram_gib: float = 0.0,
        on_done=None,
        conversion_gb: float | None = None,
    ) -> tuple[bool, str]:
        mid = catalog.resolve_model_id(model_id)
        with self._lock:
            if self.state == "running":
                return False, "Download already in progress"
            self._cancel = threading.Event()
            cancel_ev = self._cancel
            self.state = "running"
            self.conversion = conversion_gb is not None
            self.model_id = mid
            self.backend = backend
            self.step = "prepare"
            self.detail = f"Preparing {mid}"
            self.done_bytes = 0
            self.total_bytes = 0
            self.progress = 0.0
            self.error = ""
            self.started_at = time.time()
            self.log.clear()

        if storage_dir:
            self.config.storage_dir = storage_dir
        elif not self.config.storage_dir and installer.is_packaged():
            self.config.storage_dir = suggest_storage_dir()
        if models_dir:
            self.config.models_dir = models_dir

        # A long conversion must keep its original storage paths even if settings change.
        config = self.config.for_model(mid) if conversion_gb is not None else self.config

        def worker() -> None:
            try:
                status = provision.check_installation(
                    config, mid, backend, library=library, plan=plan, card=card, host_ram_gib=host_ram_gib,
                )
                needed_gb = max(float(status.get("missing_gb") or 0.0), conversion_gb or 0.0)
                free_gb = self._disk_free_gb(config.resolved_models_dir())
                if needed_gb > 0 and free_gb > 0 and free_gb < needed_gb + 1.0:
                    raise RuntimeError(
                        f"Not enough disk space in {config.resolved_models_dir()}: "
                        f"need ~{needed_gb:.1f} GB, only {free_gb:.1f} GB free."
                    )

                if installer.install_needed():
                    self._log("Installing AI Station application shortcut ...")
                    installer.install_app()

                def on_progress(step: str, done: int, total: int, detail: str) -> None:
                    with self._lock:
                        self.step = step
                        self.done_bytes = int(done)
                        self.total_bytes = int(total)
                        self.detail = detail
                        if total > 0:
                            self.progress = round(min(100.0, max(0.0, done * 100.0 / total)), 1)

                result = provision.provision_model(
                    config, mid, backend,
                    library=library,
                    plan=plan,
                    card=card,
                    host_ram_gib=host_ram_gib,
                    progress_cb=on_progress,
                    cancel_event=cancel_ev,
                    log_cb=self._log,
                )
                if cancel_ev.is_set() and not (conversion_gb is not None and result.get("ready")):
                    raise DownloadCancelled("Cancelled")

                if conversion_gb is not None:
                    if result.get("ready") and on_done:
                        on_done(mid)
                else:
                    save_patch: dict = {"model": mid}
                    if config.storage_dir:
                        save_patch["storage_dir"] = config.storage_dir
                    if config.models_dir:
                        save_patch["models_dir"] = config.models_dir
                    try:
                        save_settings(save_patch, path=config.save_path())
                    except OSError:
                        pass

                with self._lock:
                    self.state = "done" if result.get("ready") else "failed"
                    self.progress = 100.0 if result.get("ready") else self.progress
                    self.missing_gb = float(result.get("missing_gb") or 0.0)
                    self.reused_from = list(result.get("reused_from") or [])
                    if not result.get("ready"):
                        self.error = "Some required files are still missing after provisioning."
                if conversion_gb is None and result.get("ready") and on_done:
                    on_done(mid)
            except (DownloadCancelled, InterruptedError):
                message = "Conversion cancelled" if conversion_gb is not None else "Download cancelled"
                self._log(message + " by user.")
                with self._lock:
                    self.state = "needed"
                    self.error = message
            except Exception as exc:
                self._log(f"Error: {exc}")
                with self._lock:
                    self.state = "failed"
                    self.error = str(exc)

        self._thread = threading.Thread(target=worker, name="setup-worker", daemon=True)
        self._thread.start()
        return True, "Started"

    def cancel(self) -> None:
        with self._lock:
            self._cancel.set()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "state": self.state,
                "conversion": self.conversion,
                "model_id": self.model_id,
                "backend": self.backend,
                "step": self.step,
                "detail": self.detail,
                "done_bytes": self.done_bytes,
                "total_bytes": self.total_bytes,
                "progress": self.progress,
                "error": self.error,
                "missing_gb": self.missing_gb,
                "upgrade": self.upgrade,
                "disk_free_gb": self.disk_free_gb,
                "reused_from": list(self.reused_from),
                "storage_dir": self.config.storage_dir or suggest_storage_dir(),
                "models_dir": str(self.config.resolved_models_dir()),
                "log": list(self.log),
            }
