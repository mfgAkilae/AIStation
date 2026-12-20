"""Lifetime and profile of the local model pool owned by the desktop station."""

from __future__ import annotations

import copy
import json
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path

from . import model_pool
from .config import Config, _atomic_write_json


def _validate_devices(routes, cards):
    available = {c["index"]: c for c in cards if c.get("vendor") in model_pool.GPU_VENDORS}
    for name, route in routes.items():
        if not set(route.gpus) <= available.keys():
            raise ValueError(f"{name}: choose an available NVIDIA, AMD or Intel GPU")
        if len(route.gpus) > 1 and any(available[i]["vendor"] != "nvidia" for i in route.gpus):
            raise ValueError(f"{name}: splits require two NVIDIA GPUs")
    return available


class DesktopPool:
    def __init__(self, config: Config):
        self.config = config
        self.path = config.save_path().with_suffix(".pool.json")
        self.pool: model_pool.Pool | None = None
        self.bound_host: str | None = None
        self.bound_shared: bool = False
        self.resources = ExitStack()
        self.error = ""
        self.settings = {"port": config.api_port, "autostart": False, "profile": {
            "automatic": True, "models": {}, "ram_gib": 0, "reserve_mib": 512,
        }}
        try:
            if not config.mock and self.path.is_file():
                data = json.loads(self.path.read_text(encoding="utf-8-sig"))
                self._validate_settings(data)
                self.settings = dict(data, port=config.api_port)
            elif not config.mock and config.storage_dir:
                # Seed the editor once from an existing CLI profile. Never rewrite that file.
                source = config.resolved_work_dir() / "model-pool.json"
                if source.is_file():
                    profile = json.loads(source.read_text(encoding="utf-8-sig"))
                    self._validate_settings({**self.settings, "profile": profile})
                    self.settings["profile"] = profile
        except (ValueError, OSError) as exc:
            self.error = f"Could not read the pool profile: {exc}"

    def _validate_settings(self, data: dict) -> None:
        if not isinstance(data, dict) or set(data) != {"port", "autostart", "profile"}:
            raise ValueError("Invalid pool settings")
        if type(data["port"]) is not int or not 1 <= data["port"] <= 65535:
            raise ValueError("Choose a port between 1 and 65535")
        if type(data["autostart"]) is not bool:
            raise ValueError("Invalid pool startup preference")
        profile = data["profile"]
        if isinstance(profile, dict) and profile.get("automatic") is True:
            profile.setdefault("models", {})
        if (not isinstance(profile, dict) or not isinstance(profile.get("models"), dict)
                or not all(isinstance(row, dict) for row in profile["models"].values())):
            raise ValueError("Invalid model list")

    @property
    def port(self) -> int:
        # Keep reporting the actual listener until the running pool stops.
        return self.settings["port"] if self.pool else self.config.api_port

    def snapshot(self, selected: str | None = None) -> dict:
        pool = self.pool
        if not pool:
            return {
                "settings": dict(self.settings, port=self.port), "running": False, "shared": False,
                "bind_host": None, "error": self.error, "status": None,
            }
        with pool.changed:
            data = {
                "settings": self.settings, "running": True, "shared": self.bound_shared,
                "bind_host": self.bound_host, "error": self.error, "status": pool.status(),
            }
            if selected is not None:
                data["telemetry"] = pool.telemetry(selected)
            return data

    def tune(self, name: str, row: dict, cards: list[dict]) -> None:
        """Only release the affected idle worker. Concurrent projects keep their leases."""
        pool = self.pool
        if not pool or not isinstance(name, str) or name not in pool.routes or not isinstance(row, dict):
            raise ValueError("Choose a slot in the running pool")
        if pool.automatic:
            raise ValueError("Automatic models use their saved tuning profiles")
        data = copy.deepcopy(self.settings)
        data["profile"]["models"][name] = row
        routes, _, _ = model_pool.parse_profile(data["profile"], pool.library)
        new = routes[name]
        _validate_devices({name: new}, cards)
        with pool.changed:
            old = pool.routes[name]
            if pool.starting or pool.waiting[name] or (name in pool.live and pool.live[name].active):
                raise RuntimeError("Wait for active requests and loads before changing this slot")
            if new == old:
                return
            cold = (not pool.dynamic and not new.ram) or old.model != new.model
            if name in pool.live or cold:
                pool.unload(name, cold=cold)
            if not self.config.mock:
                _atomic_write_json(self.path, data)
            if old.model != new.model:
                pool.reset_stats(name)
                pool.load_times.pop(name, None)
            pool.warnings.pop(name, None)
            pool.routes[name] = new
            self.settings = data
            pool._event(name, "Slot settings saved")

    def configure(self, data: dict, library, cards: list[dict], *, start: bool, persist: bool = True) -> None:
        if self.pool:
            raise RuntimeError("Stop the pool before editing it")
        self._validate_settings(data)
        # Older dashboards and saved profiles can still supply a separate pool port.
        data = dict(data, port=self.config.api_port)
        if data["port"] == self.config.station_port:
            raise ValueError("Choose a different port from the station dashboard")
        routes, _, _ = model_pool.parse_profile(data["profile"], library)
        available = _validate_devices(routes, cards)
        if data["profile"].get("automatic") and not available and not start:
            raise ValueError("Automatic placement requires a supported GPU")
        with ExitStack() as stack:
            if start:
                bind_host = self.config.bind_host
                bind_shared = bool(self.config.shared)
                if self.config.mock:
                    raise ValueError("Pool inference is unavailable in mock mode")
                root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ai-station-pool-"))
                pool = model_pool.Pool(self.config, data["profile"], Path(root))
                stack.callback(pool.close)
                try:
                    server = stack.enter_context(model_pool.PoolHTTPServer(
                        (bind_host, data["port"]), model_pool.handler_for(pool)
                    ))
                except OSError as exc:
                    raise RuntimeError(f"Cannot use port {data['port']}. Stop the other listener or change the API port in Settings.") from exc
            if persist and not self.config.mock:
                _atomic_write_json(self.path, data)
            self.settings = data
            self.error = ""
            if start:
                thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True, name="model-pool")
                thread.start()
                stack.callback(server.shutdown)
                self.resources = stack.pop_all()
                self.bound_host = bind_host
                self.bound_shared = bind_shared
                self.pool = pool

    def stop(self, *, shutdown: bool = False) -> None:
        pool = self.pool
        if not pool:
            return
        with pool.changed:
            if not shutdown and (pool.starting or any(slot.active for slot in pool.live.values())):
                raise RuntimeError("Wait for active requests and model loads to finish")
            pool.closing.set()
        self.resources.close()
        self.pool = None
        self.bound_host = None
        self.bound_shared = False

    def model_action(self, action: str, name: str) -> None:
        pool = self.pool
        if not pool or not isinstance(name, str) or name not in pool.routes:
            raise ValueError("Choose a model in the running pool")
        if action == "load":
            with pool.lease(name, timeout=0):
                pass
        elif action in ("unload", "release"):
            pool.unload(name, cold=action == "release")
        else:
            raise ValueError("Unknown pool action")
