"""Lifetime and profile of the transparent background model pool owned by the desktop station."""

from __future__ import annotations

import copy
import json
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path

from . import model_pool
from .config import _CONFIG_LOCK, Config, _atomic_write_json


def _validate_devices(routes, cards):
    available = {c["index"]: c for c in cards if c.get("vendor") in model_pool.GPU_VENDORS}
    for name, route in routes.items():
        if not set(route.gpus) <= available.keys():
            raise ValueError(f"{name}: choose an available NVIDIA, AMD or Intel GPU")
        if len(route.gpus) > 1 and any(available[i]["vendor"] != "nvidia" for i in route.gpus):
            raise ValueError(f"{name}: splits require two NVIDIA GPUs")
    return available


def _existing_config_keys(config: Config) -> set[str]:
    path = config.save_path()
    if not path.is_file():
        return set()
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return set(raw) if isinstance(raw, dict) else set()
    except (OSError, ValueError):
        return set()


class DesktopPool:
    def __init__(self, config: Config):
        self.config = config
        self.path = config.save_path().with_suffix(".pool.json")
        self.pool: model_pool.Pool | None = None
        self.transparent: bool = False
        self.bound_host: str | None = None
        self.bound_port: int | None = None
        self.bound_shared: bool = False
        self.resources = ExitStack()
        self._server_resources = ExitStack()
        self.error = ""
        self.settings = {"port": config.api_port, "autostart": False, "profile": {
            "automatic": True, "models": {}, "ram_gib": config.pool_ram_gib,
            "reserve_mib": config.pool_reserve_mib, "idle_minutes": config.idle_unload_minutes,
        }}
        try:
            if not config.mock and self.path.is_file():
                data = json.loads(self.path.read_text(encoding="utf-8-sig"))
                self._validate_settings(data)
                self.settings = dict(data, port=config.api_port)
                self._inherit_legacy_limits(data["profile"])
            elif not config.mock and config.storage_dir:
                # Seed once from an existing CLI profile. Never rewrite that file.
                source = config.resolved_work_dir() / "model-pool.json"
                if source.is_file():
                    profile = json.loads(source.read_text(encoding="utf-8-sig"))
                    self._validate_settings({**self.settings, "profile": profile})
                    self.settings["profile"] = profile
        except (ValueError, OSError) as exc:
            self.error = f"Could not read the pool profile: {exc}"

    def _inherit_legacy_limits(self, profile: dict) -> None:
        """Carry over RAM/reserve/idle settings from a pre-v1.4 pool file until saved in ai-station.json."""
        existing = _existing_config_keys(self.config)
        with _CONFIG_LOCK:
            if "pool_ram_gib" not in existing and isinstance(profile.get("ram_gib"), int) and not isinstance(profile.get("ram_gib"), bool):
                val = profile["ram_gib"]
                if 0 <= val <= 2048:
                    self.config.pool_ram_gib = val
            if "pool_reserve_mib" not in existing and isinstance(profile.get("reserve_mib"), int) and not isinstance(profile.get("reserve_mib"), bool):
                val = profile["reserve_mib"]
                if 256 <= val <= 8192:
                    self.config.pool_reserve_mib = val
            if "idle_unload_minutes" not in existing and isinstance(profile.get("idle_minutes"), int) and not isinstance(profile.get("idle_minutes"), bool):
                val = profile["idle_minutes"]
                if 0 <= val <= 1440:
                    self.config.idle_unload_minutes = val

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
        # Keep reporting the actual listener until the running pool stops or rebinds.
        if self.pool and self.bound_port is not None:
            return self.bound_port
        return self.settings["port"] if self.pool else self.config.api_port

    def _bind_listener(self, pool: model_pool.Pool, bind_host: str, port: int) -> ExitStack:
        stack = ExitStack()
        try:
            server = stack.enter_context(model_pool.PoolHTTPServer(
                (bind_host, port), model_pool.handler_for(pool)
            ))
        except OSError as exc:
            stack.close()
            raise RuntimeError(
                f"Cannot use port {port}. Stop the other listener or change the API port in Settings."
            ) from exc
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True, name="model-pool")
        try:
            thread.start()
        except RuntimeError:
            stack.close()
            raise
        stack.callback(server.shutdown)
        return stack

    def rebind(self) -> None:
        """Move the HTTP listener to updated bind_host / api_port without unloading live workers."""
        with self.prepare_rebind(self.config):
            pass

    @contextmanager
    def prepare_rebind(self, candidate: Config):
        """Reserve the new listener and roll it back if the settings write fails."""
        pool = self.pool
        if not pool:
            yield
            return
        new_host = candidate.bind_host
        new_port = candidate.api_port
        if new_host == self.bound_host and new_port == self.bound_port:
            yield
            return
        if new_port == candidate.station_port:
            raise ValueError("Choose a different port from the station dashboard")
        old_server = self._server_resources
        old_host, old_port = self.bound_host, self.bound_port
        # A same-port change (e.g. loopback to LAN) needs the old socket released first.
        released = old_port == new_port and old_host is not None
        if released:
            old_server.close()
        try:
            with self._bind_listener(pool, new_host, new_port) as pending:
                yield
                self._server_resources = pending.pop_all()
        except BaseException:
            if released:
                try:
                    self._server_resources = self._bind_listener(pool, old_host, old_port)
                except RuntimeError as exc:
                    self.bound_host = self.bound_port = None
                    self.bound_shared = False
                    self.error = f"Could not restore the previous API listener. {exc}"
                    raise RuntimeError(self.error) from exc
            raise
        if not released:
            old_server.close()
        self.bound_host = new_host
        self.bound_port = new_port
        self.bound_shared = bool(candidate.shared)
        self.settings["port"] = new_port

    def update_limits(
        self,
        *,
        ram_gib: int | None = None,
        idle_minutes: int | None = None,
        reserve_mib: int | None = None,
    ) -> None:
        profile = self.settings["profile"]
        if ram_gib is not None:
            profile["ram_gib"] = int(ram_gib)
        if idle_minutes is not None:
            profile["idle_minutes"] = int(idle_minutes)
        if reserve_mib is not None:
            profile["reserve_mib"] = int(reserve_mib)
        if self.pool is not None:
            self.pool.update_limits(ram_gib=ram_gib, idle_minutes=idle_minutes, reserve_mib=reserve_mib)

    def start_transparent(self, library, cards: list[dict]) -> None:
        """Start the automatic background VRAM/RAM manager transparently on config.api_port."""
        if self.pool is not None:
            return
        if self.config.mock:
            return
        if self.config.api_port == self.config.station_port:
            raise ValueError("Choose a different port from the station dashboard")
        profile = {
            "automatic": True,
            "models": dict(self.settings["profile"].get("models") or {}),
            "ram_gib": int(self.config.pool_ram_gib),
            "reserve_mib": int(self.config.pool_reserve_mib),
            "idle_minutes": int(self.config.idle_unload_minutes),
        }
        bind_host = self.config.bind_host
        bind_port = self.config.api_port
        bind_shared = bool(self.config.shared)
        with ExitStack() as stack:
            root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ai-station-pool-"))
            pool = model_pool.Pool(self.config, profile, Path(root), allow_empty=True, preserve_extras=True)
            stack.callback(pool.close)
            server_stack = self._bind_listener(pool, bind_host, bind_port)
            self.resources = stack.pop_all()
            self._server_resources = server_stack
            self.bound_host = bind_host
            self.bound_port = bind_port
            self.bound_shared = bind_shared
            self.settings = {"port": bind_port, "autostart": self.settings.get("autostart", False), "profile": profile}
            self.transparent = True
            self.error = ""
            self.pool = pool

    def snapshot(self, selected: str | None = None, *, include_logs: bool = True) -> dict:
        pool = self.pool
        if not pool:
            return {
                "settings": dict(self.settings, port=self.port), "running": False, "shared": False,
                "transparent": False, "bind_host": None, "error": self.error, "status": None,
            }
        with pool.changed:
            data = {
                "settings": dict(self.settings, port=self.port), "running": True, "shared": self.bound_shared,
                "transparent": self.transparent, "bind_host": self.bound_host, "error": self.error,
                "status": pool.status(),
            }
            if selected is not None:
                telem = dict(pool.telemetry(selected))
                if not include_logs and isinstance(telem.get("server"), dict):
                    telem["server"] = {**telem["server"], "log": []}
                data["telemetry"] = telem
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
        stopped_slot = None
        with pool.changed:
            if pool.closing.is_set():
                raise RuntimeError("Pool is stopping")
            old = pool.routes[name]
            if (pool.starting or name in pool._stopping or pool.waiting[name]
                    or (name in pool.live and pool.live[name].active)):
                raise RuntimeError("Wait for active requests and loads before changing this slot")
            if new == old:
                return
            cold = (not pool.dynamic and not new.ram) or old.model != new.model
            pool.starting = name
            try:
                if cold or name in pool.live:
                    if pool._parking_name == name:
                        pool._cancel_park(name, wait=True)
                    pool._cancel_park(name)
                if name in pool.live:
                    stopped_slot = pool._stop(name)
                if pool.closing.is_set():
                    raise RuntimeError("Pool is stopping")
                if not self.config.mock:
                    _atomic_write_json(self.path, data)
                if old.model != new.model:
                    pool.reset_stats(name)
                    pool.load_times.pop(name, None)
                pool.warnings.pop(name, None)
                if cold:
                    if name in pool.cache.entries:
                        pool._event(name, "Released from RAM")
                    pool.cache.drop(name)
                    pool.park_notes.pop(name, None)
                pool.routes[name] = new
                self.settings = data
                pool._event(name, "Slot settings saved")
            finally:
                if pool.starting == name:
                    pool.starting = None
                pool.changed.notify_all()
            if stopped_slot is not None and not cold and not pool.closing.is_set() and not pool.waiting[name]:
                pool._park(name, stopped_slot)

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
        with ExitStack() as stack, ExitStack() as servers:
            if start:
                bind_host = self.config.bind_host
                bind_shared = bool(self.config.shared)
                if self.config.mock:
                    raise ValueError("Pool inference is unavailable in mock mode")
                root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ai-station-pool-"))
                pool = model_pool.Pool(self.config, data["profile"], Path(root))
                stack.callback(pool.close)
                servers.enter_context(self._bind_listener(pool, bind_host, data["port"]))
            if persist and not self.config.mock:
                _atomic_write_json(self.path, data)
            self.settings = data
            self.error = ""
            if start:
                self.resources = stack.pop_all()
                self._server_resources = servers.pop_all()
                self.bound_host = bind_host
                self.bound_port = data["port"]
                self.bound_shared = bind_shared
                self.transparent = False
                self.pool = pool

    def stop(self, *, shutdown: bool = False) -> None:
        pool = self.pool
        if not pool:
            return
        with pool.changed:
            if not shutdown and (pool.starting or any(slot.active for slot in pool.live.values())):
                raise RuntimeError("Wait for active requests and model loads to finish")
            pool.closing.set()
        self._server_resources.close()
        self._server_resources = ExitStack()
        self.resources.close()
        self.resources = ExitStack()
        self.pool = None
        self.transparent = False
        self.bound_host = None
        self.bound_port = None
        self.bound_shared = False

    def model_action(self, action: str, name: str | None = None) -> None:
        pool = self.pool
        if not pool:
            raise ValueError("No background model manager is running")
        if action == "release_all":
            pool.release_all_ram()
            return
        if action == "park_all":
            pool.unload_many(cold=False)
            return
        if not isinstance(name, str) or name not in pool.routes:
            raise ValueError("Choose a model in the running pool")
        if action == "load":
            with pool.lease(name, timeout=0):
                pass
        elif action in ("unload", "release"):
            pool.unload(name, cold=action == "release")
        else:
            raise ValueError("Unknown pool action")
