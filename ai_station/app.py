"""AI Station controller, HTTP API server, live telemetry poller, zero-GPU window launcher, and CLI."""

from __future__ import annotations

import argparse
import contextlib
import hmac
import http.client
import ipaddress
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import (
    __version__,
    autotune as autotune_mod,
    catalog,
    clients,
    conversion,
    gguf_meta,
    github_account,
    hardware,
    icon as icon_mod,
    installer,
    metrics,
    migrate,
    model_pool,
    routing,
    pool_control,
    mock as mock_mod,
    engine_updates,
    benchmark,
    provision,
    settings as settings_mod,
    setup as setup_mod,
    supervisor as sup_mod,
    updater,
    vram,
    vram_guard,
    wddm,
)
from .config import (
    ANY_HOST,
    APP_TITLE,
    BASALT_DRAFTER_MODES,
    BASALT_KV_MODES,
    GLIMMER_KV_MODES,
    LOCAL_HOST,
    MAX_SLOTS,
    MIN_FIT_CONTEXT,
    NATIVE_MAX_CONTEXT,
    PER_MODEL_KEYS,
    _CONFIG_LOCK,
    Config,
    data_dir,
    is_rx9070_16gb,
    load_config,
    per_model_defaults,
    resolve_backend,
    resource_path,
    save_settings,
)

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LIFECYCLE_PROTOCOL_VERSION = 1
_WORKER_POLL_BUDGET_S = 0.5  # Healthy engines answer in milliseconds. Slower ones finish in the background.
LOG = logging.getLogger("ai-station")

_ICON_ROUTES = {
    "/favicon.ico": ("image/x-icon", icon_mod.render_ico),
    "/favicon.svg": ("image/svg+xml; charset=utf-8", icon_mod.render_svg),
    "/favicon.png": ("image/png", lambda: icon_mod.render(256)),
    "/favicon-32.png": ("image/png", lambda: icon_mod.render(32)),
    "/favicon-48.png": ("image/png", lambda: icon_mod.render(48)),
    "/favicon-64.png": ("image/png", lambda: icon_mod.render(64)),
    "/favicon-256.png": ("image/png", lambda: icon_mod.render(256)),
    "/manifest.webmanifest": ("application/manifest+json; charset=utf-8", icon_mod.web_manifest),
}
# Suffixes without public DNS records, plus ts.net, where only Tailscale assigns addresses.
_LOCAL_SUFFIXES = (".localhost", ".local", ".lan", ".internal", ".home.arpa", ".ts.net")
_DASHBOARD_FILES = {
    "/": ("dashboard.html", "text/html; charset=utf-8"),
    "/index.html": ("dashboard.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}
_PUBLIC_GET_PATHS = frozenset({"/api/ping", *_DASHBOARD_FILES, *_ICON_ROUTES})
_REMOTE_UNAUTH_GET_PATHS = frozenset({"/api/ping", "/api/state", "/api/pool", "/api/catalog", "/api/presets", "/api/lifecycle/status"})
_REMOTE_UNAUTH_POST_PATHS = frozenset({
    "/api/plan",
    "/api/lifecycle/unload",
    "/api/lifecycle/load",
    "/api/start",
    "/api/stop",
    "/api/restart",
    "/api/switch",
})
_PLAN_PREVIEW_ALLOWED_KEYS = frozenset({
    "model", "backend", "gpu_match", "autotune_mode",
    "context_size", "fit_context", "kv_cache", "slots", "main_first", "subagent_context",
    "vision", "spec_enabled", "ram_cache_gib", "ctx_checkpoints", "checkpoint_min_step", "second_gpu",
    "qwen4_profile", "basalt_memory", "basalt_loop", "basalt_kv", "basalt_drafter",
    "basalt_conversation_cache_gib", "basalt_route_tail_skip", "basalt_route_prior",
    "glimmer_kv", "strata_kv", "strata_ple", "strata_ple_io", "strata_loop",
    "strata_drafting", "strata_vram_reserve_mib",
    "q27_spec", "q27_kv",
    "tuning_profile", "reasoning_mode", "reasoning_budget", "chat_template_mode",
    "temp", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "dry_multiplier",
    "gemma_spec_mode", "reasoning_effort", "draft_tokens", "draft_sampling",
    "pool_reserve_mib", "vulkan_flat_vram",
})
_LOOPBACK_ONLY_SETTINGS = frozenset({
    "llama_server_bin", "extra_args", "extra_env",
    "storage_dir", "models_dir", "scan_dirs", "custom_models",
    "agents", "enabled_agents", "register_clients", "drafter_override",
    "api_key", "api_host", "api_port", "station_port", "lan",
})
_CSP_HEADER = (
    "default-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "frame-ancestors 'none'; "
    "base-uri 'none'"
)
_BLOCKED_EMBED_DESTS = frozenset({"iframe", "frame", "object", "embed"})


def _is_vram_guard_watched(snap: dict | None) -> bool:
    if not isinstance(snap, dict):
        return False
    plan = snap.get("plan") or {}
    return (
        snap.get("state") == "running"
        and snap.get("engine") == "llama_qwen4"
        and plan.get("runtime_backend") == "vulkan"
        and not snap.get("external")
    )


def _sync_pool_vram_reserve(pool, model_id: str, extra_mib: int) -> None:
    if pool is None:
        return
    extra = max(0, int(extra_mib or 0))
    if hasattr(pool, "set_extra_vram_reserve"):
        pool.set_extra_vram_reserve(model_id, extra)
    else:
        setattr(pool, "extra_vram_reserve_mib", extra)


def _is_loopback_ip(host: str | None) -> bool:
    if not host:
        return False
    raw = str(host).strip()
    if raw.lower() == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def _bearer_token(header: str | None) -> str | None:
    if not header:
        return None
    parts = header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip()


def _opt_bool(body: dict, key: str, default: bool) -> bool:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if not isinstance(val, bool):
        raise ValueError(f"'{key}' must be a boolean")
    return val


class _LocalHttpPool:
    """Thread-safe keep-alive HTTPConnection pool for localhost engine telemetry polling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conns: dict[tuple[str, int], http.client.HTTPConnection] = {}
        # One lock per engine: a hung engine must not hold up requests to the others. Locks are never dropped,
        # because a waiting thread may still hold a reference.
        self._busy: dict[tuple[str, int], threading.Lock] = {}

    def _store(self, key: tuple[str, int], conn: http.client.HTTPConnection) -> None:
        with self._lock:
            # Pool workers get a fresh local port on every cold or parked start.
            if len(self._conns) >= 16:
                for old in list(self._conns):
                    busy = self._busy.get(old)
                    if busy is None or busy.acquire(blocking=False):
                        self._conns.pop(old).close()
                        if busy is not None:
                            busy.release()
                        break
            self._conns[key] = conn

    def _discard(self, key: tuple[str, int], conn: http.client.HTTPConnection) -> None:
        try:
            conn.close()
        except OSError:
            pass
        with self._lock:
            self._conns.pop(key, None)

    def get_text(self, url: str, headers: dict[str, str], timeout: float) -> str | None:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "http" or not parsed.hostname:
            return None
        host = parsed.hostname
        port = parsed.port or 80
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"
        key = (host, port)
        req_headers = {"Connection": "keep-alive", **headers}

        with self._lock:
            busy = self._busy.setdefault(key, threading.Lock())
        with busy:
            for attempt in range(2):
                with self._lock:
                    conn = self._conns.get(key)
                reused = conn is not None
                if conn is None:
                    conn = http.client.HTTPConnection(host, port, timeout=timeout)
                    self._store(key, conn)
                else:
                    conn.timeout = timeout
                    if conn.sock is not None:
                        conn.sock.settimeout(timeout)
                try:
                    conn.request("GET", target, headers=req_headers)
                    resp = conn.getresponse()
                    body = resp.read()
                    status = resp.status
                    if resp.will_close:
                        self._discard(key, conn)
                    if status == 200:
                        return body.decode("utf-8", errors="replace")
                    return None
                except (http.client.HTTPException, OSError) as exc:
                    self._discard(key, conn)
                    if attempt == 1 or not reused or isinstance(exc, TimeoutError):
                        return None
        return None


_LOCAL_HTTP_POOL = _LocalHttpPool()


def _trusted_host(value: str, *, loopback: bool = False) -> bool:
    """Accept addresses and local names. A rebound public name must not inherit loopback trust."""
    if not value or not value.strip():
        return False
    try:
        name = (urllib.parse.urlsplit("//" + value.strip()).hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    if not name:
        return False
    extra = {h.strip().lower() for h in os.environ.get("AI_STATION_TRUSTED_HOSTS", "").split(",") if h.strip()}
    if name in extra:
        return True
    try:
        addr = ipaddress.ip_address(name)
        if loopback:
            if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
                return addr.ipv4_mapped.is_loopback
            return addr.is_loopback
        return True
    except ValueError:
        pass
    if loopback:
        return name == "localhost" or name.endswith(".localhost")
    return "." not in name or name.endswith(_LOCAL_SUFFIXES)


def _http_get_text(url: str, api_key: str = "", timeout: float = 1.5, accept: str = "*/*") -> str | None:
    headers = {"Accept": accept}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme == "http" and _is_loopback_ip(parsed.hostname or ""):
            return _LOCAL_HTTP_POOL.get_text(url, headers=headers, timeout=timeout)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read().decode("utf-8", errors="replace")
    except Exception:
        pass
    return None


def _http_get_json(url: str, api_key: str = "", timeout: float = 1.5):
    text = _http_get_text(url, api_key=api_key, timeout=timeout, accept="application/json")
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _find_chromium_binary() -> str | None:
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "BraveSoftware/Brave-Browser/Application/brave.exe",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)
        for name in ("msedge.exe", "chrome.exe", "brave.exe"):
            found = shutil.which(name)
            if found:
                return found
    else:
        for name in ("chromium", "chromium-browser", "google-chrome", "microsoft-edge", "brave-browser"):
            found = shutil.which(name)
            if found:
                return found
    return None


def launch_dashboard_window(url: str) -> subprocess.Popen | None:
    """Open the dashboard in a zero-GPU Chromium/Edge --app window (never consumes GPU VRAM)."""
    browser = _find_chromium_binary()
    if not browser:
        webbrowser.open(url)
        return None
    profile_dir = data_dir() / "browser-profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        browser,
        f"--app={url}",
        f"--user-data-dir={profile_dir}",
        "--window-size=1360,900",
        "--disable-gpu",
        "--disable-gpu-compositing",
        "--disable-extensions",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    try:
        return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    except OSError:
        webbrowser.open(url)
        return None


OVERVIEW_PRESETS = {
    "gpu_auto": "Auto",
    "gpu_fast": "Fastest",
    "gpu_multi": "Multi Agent",
    "gpu_cyber": "Cybersecurity",
    "gpu_writing": "Creative Writing",
}


@dataclass(frozen=True)
class _PoolStart:
    target: str
    status: str
    done: threading.Event
    errors: list[BaseException]

    def lifecycle_response(self, *, wait: bool, timeout: float) -> tuple[int, dict]:
        model = {"mode": "pool", "model_id": self.target, "api_model_id": self.target}
        if self.status == "already_loaded":
            return 200, {**model, "ok": True, "status": "already_loaded", "state": "running"}
        if not wait:
            return 202, {**model, "ok": True, "status": "loading", "state": "starting"}
        if not self.done.wait(timeout=timeout):
            return 504, {
                "ok": False,
                "error": "load_timeout",
                "message": "Timed out waiting for AI Station pool model to become ready",
                "state": "starting",
                "mode": "pool",
            }
        if self.errors:
            exc = self.errors[0]
            if isinstance(exc, model_pool.PoolConflictError):
                return 409, {"ok": False, "error": exc.code, "message": str(exc)}
            return 500, {
                "ok": False,
                "error": "load_failed",
                "message": str(exc),
                "state": "error",
                "mode": "pool",
            }
        return 200, {**model, "ok": True, "status": "loaded", "state": "running"}


class Station:
    """Coordinates hardware discovery, local library, setup, inference supervisor, and telemetry."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.tracker = metrics.Tracker()
        self.vram_guard = vram_guard.VramGuard()
        self.library = config.scan_library()
        self.desktop_pool = pool_control.DesktopPool(config)
        self.optimizer = benchmark.Optimizer(self)
        self.setup = setup_mod.SetupManager(config)
        self.github = github_account.GitHubAccount(persist=not config.mock)
        self.engine_updates = engine_updates.EngineUpdates(
            config, self.current_card, self._on_engine_update, account=self.github, library=self.get_library,
        )
        self.updates = updater.UpdateChecker(
            enabled=config.check_updates and not config.mock, config=config, account=self.github,
        )

        if config.mock:
            self.gpu_monitor = mock_mod.MockGpuMonitor(
                match=config.gpu_match, requested_backend=config.backend, library_provider=self.get_library,
            )
            self.supervisor = mock_mod.MockSupervisor(config, self.tracker, self.gpu_monitor)
        else:
            self.gpu_monitor = hardware.GpuMonitor(
                match=config.gpu_match, requested_backend=config.backend, library_provider=self.get_library,
            )
            self.supervisor = sup_mod.Supervisor(config, on_log_line=self.tracker.ingest_log_line)

        self._catalog_cache: tuple[float, list[dict]] | None = None
        self._lifecycle_lock = threading.RLock()
        self._single_launch = object()
        self._switch_lock = threading.Lock()
        self._switching_to: str = ""
        self._launch_gpu: str | None = None
        self._stopped_at = 0.0
        self._switch_gen: int = 0
        self.window_opened_at: float = 0.0
        self.last_poll: float = 0.0
        self.bye_at: float = 0.0
        self._wake_grace_until: float = 0.0
        self._awaiting_resume = False
        self.browser: subprocess.Popen | None = None
        self.browser_tracked: bool | None = None
        self.active_model_id: str = ""
        self.gpu_monitor.discover_now()

        # Resolve initial active model: explicit saved/CLI model, else hardware-ideal default!
        if config.model:
            resolved = catalog.resolve_model_id(config.model)
            if catalog.get_model(resolved, self.library) is not None:
                self.active_model_id = resolved
            else:
                self.active_model_id = self.recommendation()["model_id"]
            self.config.sync_active_model(self.active_model_id)
        else:
            rec = self.recommendation()
            self.active_model_id = rec["model_id"]
            self.config.model = self.active_model_id
            # On a fresh install (no saved ai-station.json), apply the hardware-ideal Qwen4 default profile
            # strictly to the active model in-memory for fields still at Config defaults (never clobbers explicit CLI flags).
            preset_id = rec.get("recommended_preset")
            if preset_id and self.active_model_id.startswith("qwen4-") and not config.save_path().is_file():
                card, rows = self.planning_cards()
                prof = autotune_mod.get_qwen4_profile(
                    preset_id, self.config, card,
                    active_model_id=self.active_model_id,
                    host=self.gpu_monitor.host, all_gpus=rows, library=self.library,
                )
                if prof and prof.get("ok") and prof["model_id"] == self.active_model_id:
                    defaults = Config(scan_dirs=[])
                    fresh_patch = {
                        k: v for k, v in prof["patch"].items()
                        if hasattr(self.config, k) and getattr(self.config, k) == getattr(defaults, k)
                    }
                    if fresh_patch:
                        self.config.set_model_overrides(self.active_model_id, fresh_patch)
                        self.config.sync_active_model(self.active_model_id)
                    self.config.validate()

    def get_library(self) -> gguf_meta.LocalLibrary:
        return self.library

    def rescan_library(self) -> gguf_meta.LocalLibrary:
        lib = self.config.scan_library()
        with self._lock:
            self.library = lib
            self._catalog_cache = None
        pool = self.desktop_pool.pool
        if pool and pool.automatic:
            pool.refresh_library(lib)
        return lib

    def current_card(self) -> dict | None:
        card = self.gpu_monitor.latest
        if card is None:
            return None
        # Attach engine NVFP4 KV capability hint for accurate Gemma/Inkling planning
        out = dict(card)
        backend = self.effective_backend(out)
        if backend != "cuda" or os.name != "nt":
            out["nvfp4"] = False
        return out

    def effective_backend(self, card: dict | None = None, model_id: str | None = None) -> str:
        c = card if card is not None else self.gpu_monitor.latest
        mid = catalog.resolve_model_id(model_id or self.active_model_id) if (model_id or self.active_model_id) else ""
        cfg = self.config.for_model(mid) if mid else self.config
        return resolve_backend(cfg.backend, c)

    def recommendation(self, card: dict | None = None) -> dict:
        if card is None:
            card = self.current_card()
        host = self.gpu_monitor.host
        return hardware.recommend_for_hardware(
            card,
            host_ram_gib=float(host.get("ram_total_gib") or 0.0),
            avail_ram_gib=float(host.get("ram_avail_gib") or 0.0),
            library=self.library,
        )

    def planning_cards(self) -> tuple[dict | None, list[dict]]:
        """GPU readings adjusted for free VRAM before our model(s) loaded (so plans reflect restart capacity)."""
        sup_state = self.supervisor.state
        free_before = (
            dict(self.supervisor.free_before)
            if sup_state in ("starting", "running", "sleeping", "stopping")
            else {}
        )
        pool = getattr(getattr(self, "desktop_pool", None), "pool", None)
        if pool is not None:
            for gkey, mem_free in pool.gpu_free_before().items():
                if gkey not in free_before or mem_free > free_before[gkey]:
                    free_before[gkey] = mem_free
        rows = hardware.free_without_model(self.gpu_monitor.all_gpus, free_before)
        # Backend and server capability depend on the target, not the current model.
        cur = self.gpu_monitor.latest
        if cur is None:
            return None, rows
        adjusted = next((r for r in rows if hardware.gpu_key(r) == hardware.gpu_key(cur)), cur)
        return dict(adjusted), rows

    def get_catalog(self, force: bool = False) -> list[dict]:
        now = time.monotonic()
        with self._lock:
            if not force and self._catalog_cache and (now - self._catalog_cache[0]) < 8.0:
                return self._catalog_cache[1]
        card, _ = self.planning_cards()
        host = self.gpu_monitor.host
        rec = self.recommendation()
        items = provision.build_catalog(
            self.config, card,
            host_ram_gib=float(host.get("ram_total_gib") or 0.0),
            avail_ram_gib=float(host.get("ram_avail_gib") or 0.0),
            backend=self.effective_backend(card),
            library=self.library,
            recommendation=rec,
        )
        for item in items:
            item["pool_supported"] = item.get("engine") in model_pool.SUPPORTED_ENGINES
        with self._lock:
            self._catalog_cache = (now, items)
        return items

    def invalidate_catalog(self) -> None:
        with self._lock:
            self._catalog_cache = None

    def _on_engine_update(self) -> None:
        self.invalidate_catalog()
        pool = self.desktop_pool.pool
        if pool and pool.automatic:
            try:
                pool.refresh_library(self.library)
                self.optimizer.after_update()
            except Exception:
                LOG.exception("Failed to refresh model routes after engine update")

    def _restore_transparent_pool_if_idle(self) -> None:
        if (
            self.config.mock
            or self.supervisor.external
            or self.desktop_pool.pool is not None
            or not self.desktop_pool.settings["profile"].get("automatic", True)
            or not self._has_pool_gpu()
        ):
            return
        try:
            self._ensure_transparent_pool()
        except (OSError, RuntimeError, ValueError) as exc:
            self.desktop_pool.error = str(exc)

    def preview_plan(self, overrides: dict | None = None, *, cards: tuple[dict | None, list[dict]] | None = None) -> dict:
        mid = self.active_model_id
        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError("Plan payload must be a JSON object")
        if overrides and overrides.get("model"):
            if not isinstance(overrides["model"], str):
                raise ValueError("'model' must be a string")
            mid = catalog.resolve_model_id(overrides["model"])
        cand = self.config.for_model(mid)
        if overrides:
            # The planner resolves for_model again. Keep the resolved values and
            # avoid reapplying saved overrides on top of the preview patch.
            cand.model_settings.pop(mid, None)
            safe_overrides = {k: v for k, v in overrides.items() if k in _PLAN_PREVIEW_ALLOWED_KEYS}
            vulkan_flat = safe_overrides.pop("vulkan_flat_vram", None)
            patch = settings_mod.coerce_patch(safe_overrides)
            for k, v in patch.items():
                setattr(cand, k, v)
            if vulkan_flat is not None:
                if not isinstance(vulkan_flat, bool):
                    raise ValueError("'vulkan_flat_vram' must be a boolean")
                cand.vulkan_flat_vram = vulkan_flat
            cand.model = mid
            cand.validate()
        card, rows = cards or self.planning_cards()
        sec_min = vram.minimum_second_gpu_free_mib(mid)
        sec = hardware.second_card(rows, card, min_free_mib=sec_min) if cand.second_gpu else None
        host = self.gpu_monitor.host
        backend = resolve_backend(cand.backend, card)
        plan = vram.plan_fit(
            cand, mid, card, backend=backend,
            host_ram_gib=float(host.get("ram_total_gib") or 0.0),
            avail_ram_gib=float(host.get("ram_avail_gib") or 0.0),
            second_card=sec,
            library=self.library,
            extra_vram_reserve_mib=int(self.vram_guard.extra_reserve_mib or 0),
        )
        inst = provision.check_installation(
            cand, mid, backend, library=self.library, plan=plan,
            card=card, host_ram_gib=float(host.get("ram_total_gib") or 0.0),
        )
        return {
            "ok": bool(plan.get("ok")),
            "model_id": mid,
            "backend": backend,
            "plan": plan,
            "summary": vram.describe_plan(plan),
            "install": {
                "ready": inst["ready"],
                "engine_ready": inst["engine_ready"],
                "weights_ready": inst["weights_ready"],
                "missing_gb": inst.get("missing_gb", 0.0),
                "reused_from": inst.get("reused_from", []),
            },
        }

    def preview_autotune(
        self, model_id: str | None = None, mode: str | None = None,
        *, cards: tuple[dict | None, list[dict]] | None = None,
    ) -> dict:
        mid = catalog.resolve_model_id(model_id or self.active_model_id)
        card, rows = cards or self.planning_cards()
        return autotune_mod.compute_autotune(
            self.config, mid, card,
            host=self.gpu_monitor.host,
            all_gpus=rows,
            mode=mode,
            library=self.library,
        )

    def qwen4_profiles(self, *, include_catalog: bool = True) -> list[dict]:
        card, rows = self.planning_cards()
        cat_items = self.get_catalog(force=False) if include_catalog else None
        return autotune_mod.build_qwen4_profiles(
            self.config, card,
            active_model_id=self.active_model_id,
            host=self.gpu_monitor.host,
            all_gpus=rows,
            catalog_items=cat_items,
            library=self.library,
        )

    def mistral5_profiles(self, *, include_catalog: bool = True) -> list[dict]:
        card, rows = self.planning_cards()
        cat_items = self.get_catalog(force=False) if include_catalog else None
        return autotune_mod.build_mistral5_profiles(
            self.config, card,
            active_model_id=self.active_model_id,
            host=self.gpu_monitor.host,
            all_gpus=rows,
            catalog_items=cat_items,
            library=self.library,
        )

    def muse_profiles(self, *, include_catalog: bool = True) -> list[dict]:
        card, rows = self.planning_cards()
        cat_items = self.get_catalog(force=False) if include_catalog else None
        return autotune_mod.build_muse_profiles(
            self.config, card,
            active_model_id=self.active_model_id,
            host=self.gpu_monitor.host,
            all_gpus=rows,
            catalog_items=cat_items,
            library=self.library,
        )

    def inkling_profiles(self, *, include_catalog: bool = True) -> list[dict]:
        card, rows = self.planning_cards()
        cat_items = self.get_catalog(force=False) if include_catalog else None
        return autotune_mod.build_inkling_profiles(
            self.config, card,
            active_model_id=self.active_model_id,
            host=self.gpu_monitor.host,
            all_gpus=rows,
            catalog_items=cat_items,
            library=self.library,
        )

    def glm5_profiles(self, *, include_catalog: bool = True) -> list[dict]:
        card, rows = self.planning_cards()
        cat_items = self.get_catalog(force=False) if include_catalog else None
        return autotune_mod.build_glm5_profiles(
            self.config, card,
            active_model_id=self.active_model_id,
            host=self.gpu_monitor.host,
            all_gpus=rows,
            catalog_items=cat_items,
            library=self.library,
        )

    def save_preset_tuning(self, preset_id: str, gpu: str, tuning: dict) -> dict:
        if preset_id not in OVERVIEW_PRESETS or not isinstance(tuning, dict):
            raise ValueError("Invalid preset or tuning")
        preview = self.gpu_preset(preset_id, tuning=tuning)
        if not gpu or preview.get("gpu") != gpu:
            raise ValueError("GPU changed. Reopen the preset editor.")
        if tuning and not preview.get("ok"):
            raise ValueError(preview["error"])
        key = f"{gpu}|{preset_id}"
        with self._lock:
            with _CONFIG_LOCK:
                updated = dict(self.config.preset_tuning)
                if tuning:
                    updated[key] = dict(tuning)
                else:
                    updated.pop(key, None)
            save_settings({"preset_tuning": updated}, path=self.config.save_path())
            with _CONFIG_LOCK:
                self.config.preset_tuning = updated
        return preview

    def gpu_preset(self, preset_id: str = "gpu_auto", *, tuning: dict | None = None) -> dict:
        card, rows = self.planning_cards()
        gpu = hardware.gpu_key(card) if card else ""
        if tuning is None:
            tuning = self.config.preset_tuning.get(f"{gpu}|{preset_id}", {})
        result = self._plan_preset(preset_id, card, rows, tuning)
        return {**result, "gpu": gpu, "tuning": tuning}

    def _plan_preset(self, preset_id: str, card: dict | None, rows: list[dict], tuning: dict) -> dict:
        if not card or not card.get("mem_total"):
            return {"ok": False, "error": "No GPU memory detected. Check the driver or choose a model manually."}
        if card.get("t") and card["t"] < self._stopped_at:
            return {"ok": False, "pending": True, "error": "Refreshing available GPU memory…"}
        if set(tuning) - {"model", "slots", "context_size", "measured"} or (
            "measured" in tuning and (tuning["measured"] is not True or "model" not in tuning)
        ):
            return {"ok": False, "error": "Unsupported preset setting"}
        if "model" in tuning and (not isinstance(tuning["model"], str) or not catalog.get_model(tuning["model"], self.library)):
            return {"ok": False, "error": "Model unavailable. Choose another model or reset this preset."}
        minimum = 2 if preset_id == "gpu_multi" else 1
        slots = tuning.get("slots", minimum)
        if type(slots) is not int or not minimum <= slots <= MAX_SLOTS:
            return {"ok": False, "error": f"Choose between {minimum} and {MAX_SLOTS} slots."}
        ctx = tuning.get("context_size", 0)
        if type(ctx) is not int or (ctx and not MIN_FIT_CONTEXT <= ctx <= NATIVE_MAX_CONTEXT):
            return {"ok": False, "error": f"Context must be between {MIN_FIT_CONTEXT} and {NATIVE_MAX_CONTEXT} tokens."}
        rec = self.recommendation(card)
        picks = rec["family_picks"]
        candidates = [rec["model_id"], picks.get("qwen4"), picks.get("gemma4"), "gemma4-e4b-q8-12g"]
        profile = None
        rx9070 = is_rx9070_16gb(card)
        if preset_id == "gpu_multi" and rx9070:
            profile = {
                "id": "gpu_multi",
                "name": OVERVIEW_PRESETS["gpu_multi"],
                "model_id": "qwen4-strata-compact",
                "patch": autotune_mod.rx9070_multi_agent_patch(),
            }
            candidates = ["qwen4-strata-compact", "q2xl-dflash2-12g", "gemma4-12b-q4xl-12g", "gemma4-e4b-q8-12g"]
        elif preset_id in ("gpu_fast", "gpu_multi"):
            target = "qwen4_fast" if preset_id == "gpu_fast" else "qwen4_balanced"
            profiles = autotune_mod.build_qwen4_profiles(
                self.config, card, active_model_id=self.active_model_id,
                host=self.gpu_monitor.host, all_gpus=rows, library=self.library,
            )
            profile = next(p for p in profiles if p["id"] == target)
            candidates.insert(0, profile["model_id"])
        elif preset_id == "gpu_cyber":
            candidates = []
            if hardware.is_blackwell(card) and card["mem_total"] >= 28000:
                candidates.append("qwen4-basalt-cyber-rezraf")
            if card["mem_total"] >= 22000:
                candidates.append("qwen4-ista-cyber-sergiogmn")
            if card["mem_total"] >= 14500:
                candidates.append("cyber-iq3-16g")
            candidates.append("cyber-q2xl-12g")
        elif preset_id == "gpu_writing":
            candidates = []
            if card["mem_total"] >= 28000:
                candidates.append("artemis-v1.2-q5ks-32g")
            if card["mem_total"] >= 22000:
                candidates.append("artemis-v1.2-q4km-24g")
            candidates.append(picks.get("gemma4"))
            if rx9070:
                candidates.extend(["gemma4-26b-a4b-iq3-16g", "gemma4-12b-q4xl-12g"])
            candidates.append("gemma4-e4b-q8-12g")
        elif preset_id != "gpu_auto":
            return {"ok": False, "error": "Unknown GPU preset"}
        if "model" in tuning:
            candidates = [tuning["model"]]
        first_error = ""
        for mid in dict.fromkeys(filter(None, candidates)):
            if tuning.get("measured"):
                tuned = {"patch": {}, "mode_label": "Measured · saved model settings"}
            elif profile and mid == profile["model_id"]:
                tuned = {"patch": dict(profile["patch"]), "mode_label": profile["name"]}
            else:
                fast = preset_id == "gpu_fast" or (
                    preset_id == "gpu_auto" and mid == rec["model_id"] and rec["recommended_preset"] == "qwen4_fast"
                )
                tuned = self.preview_autotune(mid, "max_speed" if fast else "balanced", cards=(card, rows))
                if not tuned.get("ok"):
                    first_error = first_error or tuned.get("error")
                    continue
            if preset_id == "gpu_multi" or "slots" in tuning:
                tuned["patch"]["slots"] = slots
            if "context_size" in tuning:
                tuned["patch"]["context_size"] = ctx
            preview = self.preview_plan({**tuned["patch"], "model": mid}, cards=(card, rows))
            plan = preview["plan"]
            if not preview["ok"]:
                first_error = first_error or plan.get("error")
                continue
            if (preset_id == "gpu_multi" or "slots" in tuning) and (plan.get("slots") or 1) != slots:
                first_error = first_error or f"This plan cannot provide {slots} slots."
                continue
            if ctx and plan.get("context") != ctx:
                first_error = first_error or f"This plan provides {plan.get('context')} tokens. Try a different context."
                continue
            spec = catalog.get_model(mid, self.library)
            install = preview["install"]
            cfg = self.config.for_model(mid)
            pool = getattr(getattr(self, "desktop_pool", None), "pool", None)
            live_on_card = False
            if pool is not None and card.get("index") is not None:
                with pool.changed:
                    slot = pool.live.get(mid)
                    live_on_card = bool(
                        slot and slot.worker.state == "running" and card["index"] in slot.gpus
                    )
            return {
                "id": preset_id, "ok": True, "name": OVERVIEW_PRESETS[preset_id],
                "model_id": mid, "model_short": spec["short"],
                "model_title": spec["title"], "mode": tuned["mode_label"],
                "fallback": mid != candidates[0], "reason": first_error,
                "patch": tuned["patch"], "plan": plan, "summary": preview["summary"],
                "ready": self.config.mock or install["ready"],
                "missing_gb": 0.0 if self.config.mock else install["missing_gb"],
                "configured": (
                    (live_on_card or (mid == self.active_model_id and self._launch_gpu == hardware.gpu_key(card)))
                    and all(getattr(cfg, k) == v for k, v in tuned["patch"].items())
                ),
            }
        return {"ok": False, "error": first_error or "No preset fits. Free GPU memory and try again."}

    def apply_preset(
        self,
        preset_id: str,
        *,
        persist: bool = True,
        load: bool = True,
        auto_download: bool = True,
        expected: dict | None = None,
    ) -> dict:
        card, rows = self.planning_cards()
        prof = self.gpu_preset(preset_id) if preset_id in OVERVIEW_PRESETS else autotune_mod.get_profile(
            preset_id, self.config, card,
            active_model_id=self.active_model_id,
            host=self.gpu_monitor.host,
            all_gpus=rows,
            catalog_items=self.get_catalog(force=False),
            library=self.library,
        )
        if prof is None:
            return {"ok": False, "error": f"Unknown preset: {preset_id}"}
        if not prof.get("ok"):
            return {"ok": False, "error": prof.get("error") or prof.get("summary") or "Preset does not fit this GPU", "profile": prof}
        if preset_id in OVERVIEW_PRESETS:
            if (
                not isinstance(expected, dict)
                or expected.get("id", "gpu_auto") != preset_id
                or expected.get("tuning", {}) != prof["tuning"]
                or any(expected.get(k) != prof[k] for k in ("gpu", "model_id", "missing_gb", "ready"))
            ):
                return {"ok": False, "error": "GPU, tuning or download changed. Review the refreshed preset and try again."}
            if load and self.setup.snapshot()["state"] == "running":
                return {"ok": False, "error": "Download already in progress"}
        patch = {**prof["patch"], "model": prof["model_id"]}
        res = settings_mod.apply_settings(
            self.config, patch,
            model_id=prof["model_id"],
            active_model_id=prof["model_id"],
            persist=persist,
        )
        with _CONFIG_LOCK:
            prev_mid = self.active_model_id
            self.active_model_id = prof["model_id"]
            self.config.model = prof["model_id"]
            self.config.model_explicit = True
            self.config.sync_active_model(prof["model_id"])
        self.vram_guard.clear_event()
        if prev_mid and prev_mid != prof["model_id"]:
            _sync_pool_vram_reserve(self.desktop_pool.pool, prev_mid, 0)
        _sync_pool_vram_reserve(self.desktop_pool.pool, prof["model_id"], 0)
        self.invalidate_catalog()
        loaded = False
        msg = f"Applied {prof['name']} ({prof['model_short']})"
        if load:
            ok, load_msg = self.switch_model(
                prof["model_id"],
                auto_download=auto_download,
                persist=persist,
                async_start=not self.config.mock,
                force_reload=bool(res["changed"]),
            )
            loaded = ok
            if load_msg:
                msg = f"{prof['name']}: {load_msg}"
        return {
            "ok": True,
            "preset": prof["id"],
            "name": prof["name"],
            "model_id": prof["model_id"],
            "model_short": prof["model_short"],
            "summary": prof["summary"],
            "changed": res["changed"],
            "loaded": loaded,
            "message": msg,
            "profile": prof,
        }

    def apply_autotune(
        self,
        *,
        model_id: str | None = None,
        mode: str | None = None,
        persist: bool = True,
        restart: bool = False,
    ) -> dict:
        tuned = self.preview_autotune(model_id=model_id, mode=mode)
        if not tuned.get("ok"):
            return tuned
        res = settings_mod.apply_settings(
            self.config, tuned["patch"],
            model_id=tuned["model_id"],
            active_model_id=self.active_model_id,
            persist=persist,
        )
        self.invalidate_catalog()
        if res["needs_restart"]:
            self.vram_guard.clear_event()
            _sync_pool_vram_reserve(self.desktop_pool.pool, tuned["model_id"], 0)
        restarted = False
        restart_msg = ""
        if restart and (res["needs_restart"] or self.supervisor.state in ("stopped", "error")):
            with self._lifecycle_lock:
                ok, restart_msg = self.start_model(tuned["model_id"], auto_download=True)
            restarted = ok
        return {
            **tuned,
            "applied": True,
            "changed": res["changed"],
            "needs_restart": res["needs_restart"],
            "restarted": restarted,
            "message": restart_msg,
        }

    def _has_pool_gpu(self) -> bool:
        return any(c.get("vendor") in model_pool.GPU_VENDORS for c in self.gpu_monitor.all_gpus)

    def _preferred_gpus_for(self, model_id: str) -> tuple[int, ...] | None:
        del model_id
        card = self.gpu_monitor.latest
        if card and card.get("index") is not None and card.get("vendor") in model_pool.GPU_VENDORS:
            return (int(card["index"]),)
        return None

    def _ensure_transparent_pool(self) -> model_pool.Pool | None:
        with self._lifecycle_lock:
            if self._stop.is_set():
                return None
            if self.config.mock or self.supervisor.external:
                return None
            pool = self.desktop_pool.pool
            if pool is not None:
                return pool if pool.automatic else None
            if not self._has_pool_gpu():
                return None
            self.desktop_pool.start_transparent(self.library, self.gpu_monitor.all_gpus)
            if self.config.register_clients and set(self.config.agents) & {"opencode", "pi", "t3code"}:
                self.sync_enabled_agents()
            return self.desktop_pool.pool

    def start_model(
        self,
        model_id: str | None = None,
        *,
        auto_download: bool = False,
        force_reload: bool = False,
        wait: bool = False,
        select_active: bool = True,
    ) -> tuple[bool, str]:
        with self._lifecycle_lock:
            result = self._begin_model_start(
                model_id,
                auto_download=auto_download,
                force_reload=force_reload,
                select_active=select_active,
            )
        return self._start_result(result, wait)

    @staticmethod
    def _start_result(result: tuple[bool, str] | _PoolStart, wait: bool) -> tuple[bool, str]:
        if not isinstance(result, _PoolStart):
            return result
        if result.status == "already_loaded":
            return True, "Already running"
        if not wait:
            return True, "Starting"
        result.done.wait()
        if result.errors:
            return False, str(result.errors[0])
        return True, "Started"

    def _begin_model_start(
        self,
        model_id: str | None,
        *,
        auto_download: bool,
        force_reload: bool = False,
        select_active: bool = True,
    ) -> tuple[bool, str] | _PoolStart:
        """Initiate under the lifecycle lock. Leave any worker wait to the caller."""
        if self._stop.is_set():
            return False, "Station is shutting down"
        pool = self.desktop_pool.pool
        if pool is not None and not pool.automatic:
            return False, "Stop the model pool before starting a single model"
        if not self.config.mock and not self.supervisor.external and self._has_pool_gpu():
            return self._start_in_pool(
                model_id,
                auto_download=auto_download,
                force_reload=force_reload,
                select_active=select_active,
            )
        return self._start_single(model_id, auto_download=auto_download, select_active=select_active)

    def _start_in_pool(
        self,
        model_id: str | None,
        *,
        auto_download: bool,
        force_reload: bool = False,
        select_active: bool = True,
    ) -> tuple[bool, str] | _PoolStart:
        mid = catalog.resolve_model_id(model_id or self.active_model_id)
        spec = catalog.get_model(mid, self.library)
        if spec is None:
            return False, f"Unknown model: {mid}"
        if spec.get("engine") not in model_pool.SUPPORTED_ENGINES:
            if self.desktop_pool.pool is not None:
                return False, f"Engine {spec.get('engine')} is unsupported in background mode"
            return self._start_single(mid, auto_download=auto_download, select_active=select_active)

        def select() -> None:
            if not select_active:
                return
            prev_mid = self.active_model_id
            if prev_mid and prev_mid != mid:
                self.vram_guard.clear_event()
                _sync_pool_vram_reserve(self.desktop_pool.pool, prev_mid, 0)
            self.active_model_id = mid
            self.config.sync_active_model(mid)

        model_cfg = self.config.for_model(mid)
        card, rows = self.planning_cards()
        backend = self.effective_backend(card, model_id=mid)
        host = self.gpu_monitor.host
        sec_min = vram.minimum_second_gpu_free_mib(mid)
        sec = hardware.second_card(rows, card, min_free_mib=sec_min) if model_cfg.second_gpu else None
        host_ram = float(host.get("ram_total_gib") or 0.0)
        switching_active = bool(select_active and self.active_model_id and self.active_model_id != mid)
        extra_reserve = 0 if switching_active else int(getattr(self.vram_guard, "extra_reserve_mib", 0) or 0)
        plan = vram.plan_fit(
            model_cfg, mid, card, backend=backend,
            host_ram_gib=host_ram,
            avail_ram_gib=float(host.get("ram_avail_gib") or 0.0),
            second_card=sec, library=self.library,
            extra_vram_reserve_mib=extra_reserve,
        )
        setup_snap = self.setup.check(mid, backend, library=self.library, plan=plan, card=card, host_ram_gib=host_ram)
        if setup_snap["state"] == "running":
            return False, "Download already in progress"
        if setup_snap["state"] == "needed":
            if not auto_download:
                return False, f"Model/engine requires {setup_snap['missing_gb']:.1f} GB download"
            result = self.setup.start(
                mid, backend, library=self.library, plan=plan, card=card, host_ram_gib=host_ram,
                on_done=lambda ready_mid: self._after_setup_done(ready_mid),
            )
            if result[0]:
                select()
            return result
        if self.supervisor.state in ("running", "sleeping", "starting"):
            stopped_ok, stop_err = self.supervisor.stop()
            if not stopped_ok:
                return False, stop_err
        try:
            pool = self._ensure_transparent_pool()
        except (OSError, RuntimeError, ValueError) as exc:
            self.desktop_pool.error = str(exc)
            return False, str(exc)
        if pool is None:
            return self._start_single(mid, auto_download=auto_download, select_active=select_active)
        if mid not in pool.routes:
            pool.refresh_library(self.library)
        if mid not in pool.routes:
            return False, pool.explain_missing(mid)[1]
        _sync_pool_vram_reserve(pool, mid, extra_reserve)
        preferred = self._preferred_gpus_for(mid)
        try:
            status, done, errors = pool.start_async(mid, preferred_gpus=preferred, force_reload=force_reload)
        except (model_pool.PoolConflictError, ValueError, RuntimeError, OSError) as exc:
            return False, str(exc)
        if select_active:
            select()
            self._launch_gpu = hardware.gpu_key(card) if card else None
            self.sync_enabled_agents(mid)
        return _PoolStart(mid, status, done, errors)

    def _start_single(
        self,
        model_id: str | None,
        *,
        auto_download: bool,
        select_active: bool = True,
    ) -> tuple[bool, str]:
        mid = catalog.resolve_model_id(model_id or self.active_model_id)
        if catalog.get_model(mid, self.library) is None:
            return False, f"Unknown model: {mid}"
        if select_active:
            prev_mid = self.active_model_id
            self.active_model_id = mid
            if prev_mid and prev_mid != mid:
                self.vram_guard.clear_event()
                _sync_pool_vram_reserve(self.desktop_pool.pool, prev_mid, 0)
            self.config.sync_active_model(mid)
        model_cfg = self.config.for_model(mid)
        card, rows = self.planning_cards()
        backend = self.effective_backend(card, model_id=mid)
        host = self.gpu_monitor.host
        sec_min = vram.minimum_second_gpu_free_mib(mid)
        sec = hardware.second_card(rows, card, min_free_mib=sec_min) if model_cfg.second_gpu else None
        host_ram = float(host.get("ram_total_gib") or 0.0)
        extra_reserve = int(getattr(self.vram_guard, "extra_reserve_mib", 0) or 0)
        plan = vram.plan_fit(
            model_cfg, mid, card, backend=backend,
            host_ram_gib=host_ram,
            avail_ram_gib=float(host.get("ram_avail_gib") or 0.0),
            second_card=sec, library=self.library,
            extra_vram_reserve_mib=extra_reserve,
        )
        setup_snap = self.setup.check(mid, backend, library=self.library, plan=plan, card=card, host_ram_gib=host_ram)
        if setup_snap["state"] == "running":
            return False, "Download already in progress"
        if setup_snap["state"] == "needed":
            if not auto_download:
                return False, f"Model/engine requires {setup_snap['missing_gb']:.1f} GB download"
            stopped_ok, stop_err = self.supervisor.stop()
            if not stopped_ok:
                return False, stop_err
            return self.setup.start(
                mid, backend, library=self.library, plan=plan, card=card, host_ram_gib=host_ram,
                on_done=lambda ready_mid: self._after_setup_done(ready_mid),
            )
        if self.supervisor.state in ("running", "sleeping", "starting"):
            prev_free = dict(getattr(self.supervisor, "free_before", None) or {})
            stopped_ok, stop_err = self.supervisor.stop()
            if not stopped_ok:
                return False, stop_err
            if not self.config.mock:
                self._refresh_gpu_after_stop(prev_free, card)
            host = self.gpu_monitor.host
            card, rows = self.planning_cards()
            backend = self.effective_backend(card, model_id=mid)
        self.tracker.reset()
        self._launch_gpu = hardware.gpu_key(card) if card else None
        self._single_launch = object()
        return self.supervisor.start(
            mid, backend, card,
            all_gpus=rows,
            host_ram_gib=float(host.get("ram_total_gib") or 0.0),
            avail_ram_gib=float(host.get("ram_avail_gib") or 0.0),
            library=self.library,
            extra_vram_reserve_mib=extra_reserve,
        )

    def _refresh_gpu_after_stop(self, prev_free: dict[str, float], target_card: dict | None) -> None:
        """Wait briefly for WDDM / GPU drivers to reclaim VRAM after stopping an engine before re-planning."""
        key = hardware.gpu_key(target_card) if target_card else ""
        target_free = prev_free.get(key) if key else None
        last_free: float | None = None
        stable = 0
        deadline = time.monotonic() + 2.5
        for attempt in range(10):
            self.gpu_monitor.discover_now(timeout=3.0)
            cur = self.current_card()
            cur_free = float(cur["mem_free"]) if (cur and cur.get("mem_free") is not None) else None
            if cur_free is None:
                return
            if target_free is None or cur_free >= target_free - 256.0:
                return
            if last_free is not None and abs(cur_free - last_free) <= 128.0:
                stable += 1
                if stable >= 2:
                    return
            else:
                stable = 0
            last_free = cur_free
            remaining = deadline - time.monotonic()
            if remaining <= 0 or attempt == 9:
                return
            time.sleep(min(0.25, remaining))

    def _after_setup_done(self, model_id: str) -> None:
        if self._stop.is_set():
            return
        self.rescan_library()
        self.invalidate_catalog()
        with self._lifecycle_lock:
            if self._stop.is_set():
                return
            snap = self.setup.snapshot()
            cancel_ev = getattr(self.setup, "_cancel", None)
            if (
                snap["state"] != "done"
                or snap["model_id"] != model_id
                or (cancel_ev is not None and cancel_ev.is_set())
                or self.active_model_id != model_id
            ):
                return
            self.start_model(model_id, auto_download=False)

    def stop_model(self, *, cold: bool = False) -> tuple[bool, str, bool]:
        """Cancel pending switches/downloads and park/stop active inference engine(s)."""
        with self._lifecycle_lock:
            with self._switch_lock:
                self._switch_gen += 1
                self._switching_to = ""
            self.setup.cancel()
            if self.vram_guard.restart_pending:
                self.vram_guard.stop_preserving_cushion()
            else:
                self.vram_guard.clear_event()
                _sync_pool_vram_reserve(self.desktop_pool.pool, "", 0)
            pool = self.desktop_pool.pool
            if pool is not None and pool.automatic:
                try:
                    unloaded, parked, released = pool.unload_many(cold=cold)
                except model_pool.PoolConflictError as exc:
                    return False, str(exc), False
                except (RuntimeError, ValueError) as exc:
                    return False, str(exc), False
                self._stopped_at = round(time.time(), 3)
                if parked:
                    return True, f"Parked {', '.join(parked)} in RAM", False
                if released:
                    return True, "Released parked models from RAM", False
                if unloaded:
                    return True, "Stopped loaded model(s)", False
                return True, "Already idle", False
            was_active = self.supervisor.state in ("running", "sleeping", "starting")
            ok, msg = self.supervisor.stop()
            if ok:
                self._stopped_at = round(time.time(), 3)
                if self.config.mock:
                    self.gpu_monitor.discover_now()
                elif was_active:
                    self._restore_transparent_pool_if_idle()
            is_ext = bool(self.supervisor.snapshot().get("external"))
            return ok, msg, is_ext

    def open_window(self, url: str) -> None:
        self.window_opened_at = time.time()
        self.browser = launch_dashboard_window(url)
        self.browser_tracked = None if self.browser is not None else False
        if self.browser is not None:
            threading.Thread(target=self._classify_browser, name="browser-watch", daemon=True).start()

    def _classify_browser(self) -> None:
        proc = self.browser
        if proc is None:
            return
        try:
            proc.wait(timeout=8.0)
            # Edge/Chrome often delegates to an existing browser process and exits its launcher PID
            # immediately while the dashboard window stays open — track by /api/state heartbeat instead.
            self.browser_tracked = False
        except subprocess.TimeoutExpired:
            self.browser_tracked = True

    def note_poll(self) -> None:
        self.last_poll = time.time()
        self._awaiting_resume = False

    def note_bye(self) -> None:
        self.bye_at = time.time()

    def note_wake(self, grace_seconds: float = 45.0) -> None:
        """Grant a grace window after OS sleep/hibernate so an open dashboard can resume polling."""
        self._awaiting_resume = True
        self._wake_grace_until = max(self._wake_grace_until, time.time() + grace_seconds)

    def window_gone(self) -> bool:
        if not self.window_opened_at:
            return False
        now = time.time()
        if self._wake_grace_until and now < self._wake_grace_until:
            return False
        browser_alive = self.browser is not None and self.browser.poll() is None
        if not self.last_poll:
            return (now - self.window_opened_at) > 120.0 and not browser_alive
        idle = now - self.last_poll
        if idle <= 6.0:
            return False
        if self.bye_at >= self.last_poll:
            return True
        if self.browser_tracked:
            return not browser_alive
        if self.browser_tracked is None:
            return False
        # A delegated browser can remain frozen until unlock or RDP reconnect.
        # Wait for a fresh heartbeat or an explicit close before trusting idle time.
        return not self._awaiting_resume and idle > 150.0

    def _select_switch_model(self, mid: str, *, persist: bool) -> None:
        prev_mid = self.active_model_id
        self.active_model_id = mid
        if prev_mid and prev_mid != mid:
            self.vram_guard.clear_event()
            _sync_pool_vram_reserve(self.desktop_pool.pool, prev_mid, 0)
        with _CONFIG_LOCK:
            self.config.sync_active_model(mid)
            self.config.model_explicit = True
        if persist:
            try:
                save_settings({"model": mid}, path=self.config.save_path())
            except OSError:
                pass
        self.invalidate_catalog()

    def switch_model(
        self,
        model_id: str,
        *,
        auto_download: bool = True,
        persist: bool = True,
        async_start: bool = False,
        force_reload: bool = False,
    ) -> tuple[bool, str]:
        pool = self.desktop_pool.pool
        if pool is not None and not pool.automatic:
            return False, "Stop the model pool before switching to a single model"
        mid = catalog.resolve_model_id(model_id)
        if catalog.get_model(mid, self.library) is None:
            return False, f"Unknown model: {model_id}"
        if pool is not None or (not self.config.mock and not self.supervisor.external and self._has_pool_gpu()):
            # start_async reserves the worker synchronously. An overlapping request
            # must fail before changing the selected model or returning success.
            with self._lifecycle_lock:
                result = self._begin_model_start(mid, auto_download=auto_download, force_reload=force_reload)
                if isinstance(result, _PoolStart) or result[0]:
                    self._select_switch_model(mid, persist=persist)
            return self._start_result(result, wait=not async_start)
        self._select_switch_model(mid, persist=persist)
        if not async_start:
            return self.start_model(mid, auto_download=auto_download, force_reload=force_reload, wait=True)

        with self._switch_lock:
            self._switch_gen += 1
            gen = self._switch_gen
            self._switching_to = mid

        def _worker() -> None:
            try:
                with self._lifecycle_lock:
                    with self._switch_lock:
                        if self._switch_gen != gen:
                            return
                    ok, message = self.start_model(mid, auto_download=auto_download, force_reload=force_reload)
                    if not ok:
                        LOG.warning("Background model switch to %s failed: %s", mid, message)
            except Exception as exc:
                LOG.exception("Background model switch to %s failed: %s", mid, exc)
            finally:
                with self._switch_lock:
                    if self._switch_gen == gen:
                        self._switching_to = ""

        threading.Thread(target=_worker, name="model-switch", daemon=True).start()
        return True, f"Switching to {mid}..."

    def switch_gpu(self, match: str) -> dict:
        with _CONFIG_LOCK:
            prev_match = self.config.gpu_match
            self.config.gpu_match = match
        sel = self.gpu_monitor.set_match(match)
        if prev_match != match:
            self.vram_guard.clear_event()
            _sync_pool_vram_reserve(self.desktop_pool.pool, "", 0)
        try:
            save_settings({"gpu_match": match}, path=self.config.save_path())
        except OSError:
            pass
        with _CONFIG_LOCK:
            if not self.config.model_explicit:
                self.active_model_id = sel["recommended_model"]
                self.config.sync_active_model(self.active_model_id)
        self.invalidate_catalog()
        return sel

    def start_background(self, *, auto_start_model: bool = True) -> None:
        self.gpu_monitor.start()
        threading.Thread(target=self.github.load, name="github-account", daemon=True).start()
        self.updates.check_async()
        threading.Thread(target=self._poll_metrics_loop, name="metrics-poller", daemon=True).start()

        if not self.config.mock:
            manual_autostart = (
                auto_start_model
                and self.desktop_pool.settings.get("autostart")
                and not self.desktop_pool.settings["profile"].get("automatic")
            )
            if manual_autostart:
                try:
                    self.configure_pool(self.desktop_pool.settings, start=True, persist=False)
                except (OSError, RuntimeError, ValueError) as exc:
                    self.desktop_pool.error = str(exc)
                return
            if self.supervisor.adopt_external():
                return
            if self._has_pool_gpu():
                try:
                    self._ensure_transparent_pool()
                except (OSError, RuntimeError, ValueError) as exc:
                    self.desktop_pool.error = str(exc)
        if auto_start_model and self.config.autostart:
            card = self.current_card()
            backend = self.effective_backend(card)
            host_ram = float(self.gpu_monitor.host.get("ram_total_gib") or 0.0)
            check = self.setup.check(self.active_model_id, backend, library=self.library, card=card, host_ram_gib=host_ram)
            if check["state"] == "done":
                self.start_model(self.active_model_id, auto_download=False)

    def _poll_metrics_loop(self) -> None:
        """Poll engine + GPU telemetry (1s when dashboard is active, 4s when headless/idle)."""
        failures = 0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                if not self.config.mock:
                    self._poll_metrics_once()
                self.updates.maybe_check_periodic()
                eng_upd = getattr(self, "engine_updates", None)
                if eng_upd is not None:
                    eng_upd.periodic()
                failures = 0
            except Exception:
                failures += 1
                if failures <= 3 or failures % 60 == 0:
                    LOG.exception("metrics poll failed (%d in a row)", failures)
            interval = 1.0
            last = float(getattr(self, "last_poll", 0.0) or 0.0)
            if not (last > 0.0 and (time.time() - last) <= 15.0):
                tracker = getattr(self, "tracker", None)
                act = getattr(tracker, "activity", "idle") if tracker is not None else "idle"
                if act in ("idle", "stopped", ""):
                    interval = 4.0
            elapsed = max(0.0, time.monotonic() - started)
            self._stop.wait(max(0.05, interval - elapsed))

    def _poll_metrics_once(self) -> None:
        gpu = self.gpu_monitor.latest
        host = self.gpu_monitor.host
        seq = self.tracker.history_seq
        try:
            self.supervisor.poll_adopted()
            snap = self.supervisor.snapshot()
            pool = getattr(getattr(self, "desktop_pool", None), "pool", None)
            if pool is None:
                self._vram_guard_tick(snap)
            else:
                self._vram_guard_tick(snap, allow_end_run=False)
            if snap["state"] == "running":
                self._poll_engine(snap, gpu, host)
            if pool:
                cards = {c["index"]: c for c in self.gpu_monitor.all_gpus if c.get("vendor") in model_pool.GPU_VENDORS}
                if pool.automatic:
                    pool.router.update_devices(cards, telemetry=True)
                self.optimizer.check_idle(pool)

                def sample(index: int, slot: model_pool.Resident, wsnap: dict, slot_gpu: dict | None) -> None:
                    try:
                        self._poll_engine(wsnap, slot_gpu, host, config=slot.worker.config, tracker=slot.tracker)
                    except Exception:
                        LOG.exception("Cannot sample pool worker on GPU %s", index)

                # Workers are sampled side by side. One that hangs keeps its thread and is skipped until it answers.
                sampled = []
                for index, slot in pool.poll_targets():
                    slot_gpu, slot_seq, wsnap = cards.get(index), slot.tracker.history_seq, None
                    try:
                        wsnap = slot.worker.snapshot()
                        if slot.poll is None or not slot.poll.is_alive():
                            slot.poll = threading.Thread(
                                target=sample, args=(index, slot, wsnap, slot_gpu), name="pool-telemetry", daemon=True)
                            slot.poll.start()
                    except Exception:
                        LOG.exception("Cannot sample pool worker on GPU %s", index)
                    sampled.append((index, slot, slot_gpu, slot_seq, wsnap))
                deadline = time.monotonic() + _WORKER_POLL_BUDGET_S
                watched_pool = False
                other_engine_pool = False
                for index, slot, slot_gpu, slot_seq, wsnap in sampled:
                    if slot.poll is not None:
                        slot.poll.join(max(0.0, deadline - time.monotonic()))
                    try:
                        if wsnap is not None:
                            if _is_vram_guard_watched(wsnap):
                                watched_pool = True
                            elif wsnap.get("engine") and wsnap.get("engine") != "llama_qwen4":
                                other_engine_pool = True
                            self._vram_guard_tick(
                                wsnap,
                                gpu=slot_gpu,
                                activity=slot.tracker.activity,
                                model_id=wsnap.get("model_id"),
                                pool=pool,
                                allow_end_run=False,
                            )
                    except Exception:
                        LOG.exception("Cannot check pool worker memory on GPU %s", index)
                    if (slot_gpu or host) and slot.tracker.history_seq == slot_seq:
                        slot.tracker.record_hardware_tick(gpu=slot_gpu, host=host)
                if not watched_pool and not _is_vram_guard_watched(snap):
                    guard = getattr(self, "vram_guard", None)
                    if guard is not None:
                        guard.end_run()
                        if other_engine_pool:
                            guard.event = None
        finally:
            # GPU/host charts must keep moving while the engine loads, answers slowly or returns bad data,
            # and when only the host sample is available (GPU query still warming up or failing).
            if (gpu or host) and self.tracker.history_seq == seq:
                self.tracker.record_hardware_tick(gpu=gpu, host=host)

    def _vram_guard_tick(
        self,
        snap: dict,
        gpu: dict | None = None,
        *,
        activity: str | None = None,
        model_id: str | None = None,
        pool: model_pool.Pool | None = None,
        allow_end_run: bool = True,
    ) -> None:
        """Watch the Vulkan engine for genuine WDDM VRAM overflow (excluding --n-cpu-moe host buffers)."""
        guard = self.vram_guard
        plan = snap.get("plan") or {}
        watched = _is_vram_guard_watched(snap)
        if not watched:
            if allow_end_run:
                guard.end_run()
                if snap.get("engine") and snap.get("engine") != "llama_qwen4":
                    guard.event = None
            return
        target_mid = str(model_id or snap.get("model_id") or self.active_model_id or "")
        eff_activity = activity if activity is not None else getattr(self.tracker, "activity", "idle")
        eff_pool = pool if pool is not None else getattr(getattr(self, "desktop_pool", None), "pool", None)
        usage = wddm.process_memory(snap.get("pid"))
        card = gpu if isinstance(gpu, dict) else (getattr(self, "gpu_monitor", None).latest if hasattr(self, "gpu_monitor") else None)
        spill_val = vram_guard.real_spill_mib(
            usage.get("shared") if usage else None,
            offload_mib=float(plan.get("offload_mib") or 0.0),
            dedicated_used_mib=card.get("mem_used") if isinstance(card, dict) else None,
            dedicated_total_mib=card.get("mem_total") if isinstance(card, dict) else None,
            proc_dedicated_mib=usage.get("dedicated") if usage else None,
            budget_mib=card.get("mem_budget") if isinstance(card, dict) else None,
        )
        if guard.observe(spill_val):
            spill = int(guard.event["spill_mib"])
            with _CONFIG_LOCK:
                flat_already = bool(self.config.vulkan_flat_vram)
                if not flat_already:
                    self.config.vulkan_flat_vram = True
                    self.config.vram_guard_version = 2
            if flat_already:
                new_reserve = guard.bump_cushion(spill)
                if new_reserve is not None:
                    _sync_pool_vram_reserve(eff_pool, target_mid, guard.extra_reserve_mib)
                    guard.restart_pending = True
                    guard.describe(
                        f"Flat VRAM mode is already on; restarting with +{new_reserve / 1024:.1f} GiB VRAM reserve "
                        "once idle to move a few more MoE layers off VRAM."
                    )
                    LOG.warning(
                        "VRAM guard: %s MiB overflow in flat VRAM mode; scheduling idle restart with +%s MiB reserve",
                        spill, new_reserve,
                    )
                else:
                    guard.describe("Flat VRAM mode is already on: lower the context size or close other apps that use the GPU.")
                    LOG.warning("VRAM guard: engine still overflows into shared memory (%s MiB excess) at max VRAM cushion", spill)
            else:
                _sync_pool_vram_reserve(eff_pool, target_mid, guard.extra_reserve_mib)
                try:
                    save_settings({"vulkan_flat_vram": True, "vram_guard_version": 2}, path=self.config.save_path())
                except OSError:
                    LOG.exception("VRAM guard: could not save vulkan_flat_vram")
                guard.restart_pending = True
                guard.describe("The engine restarts in flat VRAM mode once it has been idle for a moment.")
                LOG.warning("VRAM guard: %s MiB of the engine in shared memory; switching to flat VRAM mode", spill)
        else:
            upgraded = guard.note_higher_spill(spill_val)
            if upgraded is not None:
                _sync_pool_vram_reserve(eff_pool, target_mid, guard.extra_reserve_mib)
                guard.describe(
                    f"Flat VRAM mode is already on; restarting with +{upgraded / 1024:.1f} GiB VRAM reserve "
                    "once idle to move a few more MoE layers off VRAM."
                )
                LOG.warning(
                    "VRAM guard: spill grew to %s MiB while waiting for idle; widening pending reserve to +%s MiB",
                    int((guard.event or {}).get("spill_mib") or 0), upgraded,
                )
        if guard.restart_due(eff_activity == "idle"):
            guard.restart_pending = False
            expected_event = guard.event
            if guard.extra_reserve_mib > 0:
                guard.describe(f"Restarting the engine with +{guard.extra_reserve_mib / 1024:.1f} GiB VRAM reserve...")
            else:
                guard.describe("Restarting the engine in flat VRAM mode...")
            threading.Thread(
                target=lambda mid=target_mid, ev=expected_event: self._vram_guard_restart(mid, ev),
                name="vram-guard-restart",
                daemon=True,
            ).start()

    def _vram_guard_restart(self, target_mid: str | None = None, expected_event: dict | None = None) -> None:
        lock = getattr(self, "_lifecycle_lock", None)
        cm = lock if lock is not None else contextlib.nullcontext()
        try:
            with cm:
                stop_ev = getattr(self, "_stop", None)
                if stop_ev is not None and stop_ev.is_set():
                    return
                if expected_event is not None and self.vram_guard.event is not expected_event:
                    return
                mid = str(target_mid or self.active_model_id or "")
                pool = getattr(getattr(self, "desktop_pool", None), "pool", None)
                if pool is not None:
                    with pool.changed:
                        slot = pool.live.get(mid)
                        if slot is None:
                            slot = next(
                                (s for n, s in pool.live.items()
                                 if n in pool.routes and pool.routes[n].model == mid),
                                None,
                            )
                        still_running = bool(slot is not None and slot.worker.state == "running")
                    if not still_running:
                        return
                else:
                    sup = getattr(self, "supervisor", None)
                    if sup is not None:
                        sup_mid = getattr(sup, "model_id", "")
                        if sup.state != "running" or (sup_mid and mid and sup_mid != mid):
                            return
                ok, msg = self.start_model(mid, force_reload=True, select_active=False)
            extra_mib = int(getattr(self.vram_guard, "extra_reserve_mib", 0) or 0)
            mode_lbl = f"flat VRAM mode (+{extra_mib / 1024:.1f} GiB reserve)" if extra_mib > 0 else "flat VRAM mode"
            if expected_event is None or self.vram_guard.event is expected_event:
                if ok:
                    self.vram_guard.describe(f"The engine was restarted in {mode_lbl}.")
                else:
                    self.vram_guard.describe(f"Restart in {mode_lbl} failed: {msg}")
                    LOG.warning("VRAM guard: restart failed: %s", msg)
        except Exception:
            LOG.exception("VRAM guard: restart failed")

    def _poll_engine(self, snap: dict, gpu: dict | None, host: dict | None,
                     *, config: Config | None = None, tracker: metrics.Tracker | None = None) -> None:
        config = config or self.config
        tracker = tracker or self.tracker
        base = f"http://{config.local_host}:{config.api_port}"
        key = config.api_key
        eng = snap["engine"]
        if eng == "basalt":
            jmetrics = _http_get_json(f"{base}/metrics", api_key=key)
            prom = _http_get_text(f"{base}/metrics?format=prometheus", api_key=key, accept="text/plain") or ""
            live_dict = jmetrics.get("live") if isinstance(jmetrics, dict) and isinstance(jmetrics.get("live"), dict) else {}
            live_slots = live_dict.get("slots") if isinstance(live_dict.get("slots"), dict) else {}
            basalt_active = (
                live_dict.get("state") in ("reading", "generating", "loading")
                or metrics.to_int(live_slots.get("active")) > 0
                or metrics.to_int(live_dict.get("queued")) > 0
            )
            slots = None
            last_poll = float(getattr(self, "last_poll", 0.0) or 0.0)
            ui_active = last_poll > 0.0 and (time.time() - last_poll) <= 15.0
            if ui_active or basalt_active or not isinstance(jmetrics, dict):
                slots = _http_get_json(f"{base}/slots", api_key=key)
            if prom or isinstance(jmetrics, dict) or isinstance(slots, list):
                tracker.ingest_basalt(
                    prom, slots, json_metrics=jmetrics if isinstance(jmetrics, dict) else None,
                    gpu=gpu, host=host,
                )
        elif eng == "strata":
            jmetrics = _http_get_json(f"{base}/metrics", api_key=key)
            prom = _http_get_text(f"{base}/metrics?format=prometheus", api_key=key, accept="text/plain") or ""
            live_dict = jmetrics.get("live") if isinstance(jmetrics, dict) and isinstance(jmetrics.get("live"), dict) else {}
            strata_active = (
                metrics.strata_live_state(live_dict) in ("reading", "generating")
                or metrics.to_int(live_dict.get("running")) > 0
            )
            slots = None
            if config.idle_unload_minutes == 0 or strata_active:
                slots = _http_get_json(f"{base}/slots", api_key=key)
            if prom or isinstance(jmetrics, dict) or isinstance(slots, list):
                tracker.ingest_strata(
                    prom, slots, json_metrics=jmetrics if isinstance(jmetrics, dict) else None,
                    gpu=gpu, host=host,
                )
        elif eng == "q27":
            prom = _http_get_text(f"{base}/metrics", api_key=key, accept="text/plain") or ""
            ui_state = _http_get_json(f"{base}/ui/state", api_key=key)
            if prom or isinstance(ui_state, dict):
                tracker.ingest_q27(prom, ui_state, gpu=gpu, host=host)
        else:
            prom = _http_get_text(f"{base}/metrics", api_key=key, accept="text/plain") or ""
            # Auto-detect adopted Basalt / Strata / q27 if engine was unknown
            if not eng and prom and "basalt_generation_tokens_total" in prom:
                jmetrics = _http_get_json(f"{base}/metrics", api_key=key)
                slots = _http_get_json(f"{base}/slots", api_key=key)
                tracker.ingest_basalt(
                    prom, slots, json_metrics=jmetrics if isinstance(jmetrics, dict) else None,
                    gpu=gpu, host=host,
                )
            elif not eng and prom and ("strata:" in prom or "vllm:generation_tokens_total" in prom):
                jmetrics = _http_get_json(f"{base}/metrics", api_key=key)
                slots = _http_get_json(f"{base}/slots", api_key=key)
                tracker.ingest_strata(
                    prom, slots, json_metrics=jmetrics if isinstance(jmetrics, dict) else None,
                    gpu=gpu, host=host,
                )
            elif not eng and prom and "q27:" in prom:
                ui_state = _http_get_json(f"{base}/ui/state", api_key=key)
                tracker.ingest_q27(prom, ui_state, gpu=gpu, host=host)
            elif prom:
                # Respect idle unload: NEVER hit /slots when idle_unload_minutes > 0 unless actively processing!
                parsed = metrics.parse_prometheus(prom)
                active_reqs = int(parsed.get("llamacpp:requests_processing", 0))
                slots = None
                if config.idle_unload_minutes == 0 or active_reqs > 0:
                    slots = _http_get_json(f"{base}/slots", api_key=key)
                ctx_cap = int((snap.get("plan") or {}).get("context") or 0)
                tracker.ingest_llamacpp(prom, slots, context_cap=ctx_cap, gpu=gpu, host=host)

    def configure_pool(self, data: dict, *, start: bool, persist: bool = True) -> None:
        with self._lifecycle_lock:
            if start and self._stop.is_set():
                raise RuntimeError("Station is shutting down")
            if start and (self.supervisor.state not in ("stopped", "error") or self._switching_to
                          or self.setup.snapshot()["state"] == "running"):
                raise RuntimeError("Stop the single model and finish any downloads first")
            self.desktop_pool.configure(data, self.library, self.gpu_monitor.all_gpus,
                                        start=start, persist=persist)

    def shutdown(self, keep_model: bool = False) -> None:
        self._stop.set()
        self.optimizer.cancel.set()
        with self._lifecycle_lock:
            with self._switch_lock:
                self._switch_gen += 1
                self._switching_to = ""
            self.desktop_pool.stop(shutdown=True)
            self.setup.cancel()
            if keep_model:
                self.supervisor.prepare_keep_on_exit()
            else:
                self.supervisor.stop()
        self.gpu_monitor.stop()

    def active_requests_count(self) -> int:
        """Return currently active/queued inference requests on the running engine."""
        sup = self.supervisor.snapshot()
        if sup["state"] != "running":
            return 0
        if self.config.mock:
            return max(0, int(getattr(self, "_mock_active_requests", 0) or 0))
        base = f"http://{self.config.local_host}:{self.config.api_port}"
        key = self.config.api_key
        eng = sup["engine"]
        if eng == "basalt":
            jmetrics = _http_get_json(f"{base}/metrics", api_key=key, timeout=1.5)
            if isinstance(jmetrics, dict) and isinstance(jmetrics.get("live"), dict):
                slots_info = jmetrics["live"].get("slots") or {}
                active = int(slots_info.get("active") or 0)
                queued = int(jmetrics["live"].get("queued") or slots_info.get("queue_depth") or 0)
                return max(0, active + queued)
            prom = _http_get_text(f"{base}/metrics?format=prometheus", api_key=key, timeout=1.5, accept="text/plain") or ""
            if prom:
                parsed = metrics.parse_prometheus(prom)
                return max(
                    0,
                    int(parsed.get("basalt_requests_running", parsed.get("basalt_running_requests", 0)))
                    + int(parsed.get("basalt_requests_waiting", parsed.get("basalt_waiting_requests", 0))),
                )
        elif eng == "strata":
            jmetrics = _http_get_json(f"{base}/metrics", api_key=key, timeout=1.5)
            if isinstance(jmetrics, dict) and isinstance(jmetrics.get("live"), dict):
                live = jmetrics["live"]
                r_raw = live.get("running")
                running = (
                    int(r_raw)
                    if isinstance(r_raw, int) and not isinstance(r_raw, bool)
                    else (1 if live.get("state") in ("reading", "generating") else 0)
                )
                waiting = int(live.get("queued") or 0) + int(live.get("waiting") or 0)
                return max(0, running + waiting)
            prom = _http_get_text(f"{base}/metrics?format=prometheus", api_key=key, timeout=1.5, accept="text/plain") or ""
            if prom:
                parsed = metrics.parse_prometheus(prom)
                return max(
                    0,
                    int(parsed.get("vllm:num_requests_running", 0))
                    + int(parsed.get("vllm:num_requests_waiting", 0)),
                )
        elif eng == "q27":
            ui_state = _http_get_json(f"{base}/ui/state", api_key=key, timeout=1.5)
            if isinstance(ui_state, dict):
                tick = ui_state.get("tick") if isinstance(ui_state.get("tick"), dict) else {}
                if isinstance(tick.get("seqs"), list):
                    return len(tick["seqs"])
                running = ui_state.get("running", ui_state.get("active_requests"))
                waiting = ui_state.get("waiting", 0)
                if isinstance(running, int) and not isinstance(running, bool) and running >= 0:
                    w = waiting if isinstance(waiting, int) and not isinstance(waiting, bool) and waiting >= 0 else 0
                    return running + w
            prom = _http_get_text(f"{base}/metrics", api_key=key, timeout=1.5, accept="text/plain") or ""
            if prom:
                parsed = metrics.parse_prometheus(prom)
                return max(
                    0,
                    int(parsed.get("q27:num_requests_running", parsed.get("q27_running_requests", 0)))
                    + int(parsed.get("q27:num_requests_waiting", parsed.get("q27_waiting_requests", 0))),
                )
        else:
            # Query /metrics (never /slots) so idle-unload timers stay undisturbed.
            prom = _http_get_text(f"{base}/metrics", api_key=key, timeout=1.5) or ""
            if prom:
                parsed = metrics.parse_prometheus(prom)
                return max(
                    0,
                    int(parsed.get("llamacpp:requests_processing", 0))
                    + int(parsed.get("llamacpp:requests_deferred", 0)),
                )
        live = (self.tracker.snapshot() or {}).get("live") or {}
        return max(0, int(live.get("running") or 0) + int(live.get("waiting") or 0))

    def resolve_lifecycle_model_id(self, requested: str | None) -> str:
        """Resolve a catalog model ID, alias, or served OpenAI api_model_id."""
        raw = str(requested or "").strip()
        if not raw:
            return self.active_model_id
        resolved = catalog.resolve_model_id(raw)
        if catalog.get_model(resolved, self.library) is not None:
            return resolved
        sup = self.supervisor.snapshot()
        for candidate in (sup.get("model_id"), self.active_model_id):
            if not candidate:
                continue
            if raw in (
                catalog.model_api_id(candidate, self.library),
                catalog.subagent_api_id(candidate, self.library),
            ):
                return candidate
        matches = [
            item["id"]
            for item in self.get_catalog()
            if item.get("ready") and raw in (
                catalog.model_api_id(item["id"], self.library),
                catalog.subagent_api_id(item["id"], self.library),
            )
        ]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"Unknown model: {raw}")

    def lifecycle_status(self) -> dict:
        """Authoritative residency and model-lifecycle snapshot for external coordinators."""
        catalog_items = self.get_catalog()
        catalog_by_id = {item["id"]: item for item in catalog_items if isinstance(item.get("id"), str)}
        ready_models = []
        for item in catalog_items:
            if not item.get("ready") and item.get("id") != self.active_model_id:
                continue
            mid = item["id"]
            fit_ctx = item.get("context_fit_gpu") or item.get("context")
            ready_models.append({
                "id": mid,
                "api_model_id": catalog.model_api_id(mid, self.library),
                "title": item.get("title") or mid,
                "family": item.get("family") or "",
                "context": int(fit_ctx) if isinstance(fit_ctx, int) and fit_ctx > 0 else None,
                "ready": bool(item.get("ready")),
                "is_default": bool(item.get("is_default")),
            })
            if len(ready_models) >= 64:
                break
        pool = self.desktop_pool.pool
        pool_port = self.desktop_pool.port
        pool_error = self.desktop_pool.error or None
        if pool is not None:
            with pool.changed:
                raw_pool = pool.status()
                routes = dict(pool.routes)
            profile = self.desktop_pool.settings.get("profile") or {}
            pool_models: dict[str, dict] = {}
            for name, row in raw_pool["models"].items():
                route = routes.get(name)
                mid = str(row.get("model") or "")
                item = catalog_by_id.get(mid) or {}
                spec = catalog.get_model(mid, self.library) or {}
                model_cfg = self.config.for_model(mid) if mid else self.config
                pool_models[name] = {
                    "model": mid,
                    "title": str(item.get("title") or spec.get("title") or mid or name),
                    "family": str(item.get("family") or spec.get("family") or ""),
                    "engine": str(item.get("engine") or spec.get("engine") or ""),
                    "api_model_id": name,
                    "underlying_api_model_id": catalog.model_api_id(mid, self.library) if mid else name,
                    "backend": row.get("backend"),
                    "vision": bool(model_cfg.vision),
                    "gpus": [int(i) for i in (row.get("gpus") or ())],
                    "ram": bool(row.get("ram")),
                    "state": str(row.get("state") or "cold"),
                    "active": int(row.get("active") or 0),
                    "waiting": int(row.get("waiting") or 0),
                    "requests": int(row.get("requests") or 0),
                    "load_seconds": row.get("load_seconds"),
                    "context": row.get("context"),
                    "slots": row.get("slots"),
                    "planned_gib": row.get("planned_gib"),
                    "locked_bytes": int(row.get("locked_bytes") or 0),
                    "warning": row.get("warning"),
                    "configured_context": route.context_size if route else None,
                    "configured_slots": route.slots if route else None,
                }
            pool_gpus = [
                {
                    "index": int(card["index"]),
                    "vendor": card.get("vendor"),
                    "name": str(card.get("name") or f"GPU {card['index']}"),
                    "short_name": str(card.get("short_name") or card.get("name") or f"GPU {card['index']}"),
                    "mem_used": card.get("mem_used"),
                    "mem_total": card.get("mem_total"),
                    "mem_free": card.get("mem_free"),
                }
                for card in self.gpu_monitor.all_gpus
                if card.get("vendor") in model_pool.GPU_VENDORS and card.get("index") is not None
            ]
            loaded = [n for n, m in pool_models.items() if m["state"] in ("running", "sleeping")]
            loading = [n for n, m in pool_models.items() if m["state"] == "starting"]
            stopping = [n for n, m in pool_models.items() if m["state"] == "stopping"]
            if loaded:
                state = "running"
            elif loading:
                state = "starting"
            elif stopping:
                state = "stopping"
            elif any(m["state"] == "error" for m in pool_models.values()):
                state = "error"
            else:
                state = "stopped"
            primary_name = loaded[0] if loaded else (loading[0] if loading else None)
            primary = pool_models.get(primary_name) if primary_name else None
            first_name = next(iter(pool_models), None)
            active_reqs = sum(m["active"] + m["waiting"] for m in pool_models.values())
            return {
                "ok": True,
                "app": "ai-station",
                "protocol_version": LIFECYCLE_PROTOCOL_VERSION,
                "version": __version__,
                "mode": "pool",
                "pool_running": True,
                "pool_port": pool_port,
                "pool_error": pool_error,
                "state": state,
                "loaded": loaded,
                "loading": loading,
                "model_id": primary_name,
                "api_model_id": primary_name,
                "subagent_model_id": None,
                "configured_model_id": first_name,
                "configured_api_model_id": first_name,
                "family": str(primary["family"]) if primary else "",
                "engine": str(primary["engine"]) if primary else "",
                "context": primary["context"] if primary else None,
                "slots": primary["slots"] if primary else None,
                "vision": any(pool_models[n]["vision"] for n in loaded),
                "busy": active_reqs > 0,
                "active_requests": active_reqs,
                "external": False,
                "api_port": self.config.api_port,
                "station_port": self.config.station_port,
                "ready_models": ready_models,
                "pool": {
                    "port": pool_port,
                    "dynamic": raw_pool["dynamic"],
                    "automatic": raw_pool.get("automatic", False),
                    "ram_bytes": int(raw_pool.get("ram_bytes") or 0),
                    "ram_limit": int(raw_pool.get("ram_limit") or 0),
                    "ram_gib": int(profile.get("ram_gib") or 0),
                    "reserve_mib": int(profile.get("reserve_mib") or 512),
                    "models": pool_models,
                    "gpus": pool_gpus,
                },
            }
        sup = self.supervisor.snapshot()
        with self._switch_lock:
            switching_to = self._switching_to
        state = str(sup.get("state") or "stopped")
        if switching_to and state == "stopped":
            state = "starting"
        is_resident = state in ("running", "sleeping")
        is_loading = state == "starting"
        model_id = (sup.get("model_id") or switching_to or None) if (is_resident or is_loading) else None
        api_model_id = (
            sup.get("api_model_id")
            or (catalog.model_api_id(switching_to, self.library) if switching_to else None)
        ) if (is_resident or is_loading) else None
        plan = sup.get("plan") if isinstance(sup.get("plan"), dict) else {}
        ctx_raw = plan.get("context")
        context = int(ctx_raw) if isinstance(ctx_raw, int) and not isinstance(ctx_raw, bool) and ctx_raw > 0 else None
        slots_raw = plan.get("slots")
        slots = int(slots_raw) if isinstance(slots_raw, int) and not isinstance(slots_raw, bool) and slots_raw > 0 else None
        active_cfg = self.config.for_model(model_id or self.active_model_id)
        subagent_model_id = (
            f"{api_model_id}-subagent"
            if (is_resident and api_model_id and active_cfg.main_first and (slots or 1) > 1)
            else None
        )
        loaded = []
        if is_resident:
            if model_id:
                loaded.append(model_id)
            elif api_model_id:
                loaded.append(api_model_id)
        loading = [model_id or api_model_id] if is_loading and (model_id or api_model_id) else []
        spec = catalog.get_model(model_id or self.active_model_id, self.library) or {}
        family = (sup.get("family") or "") if (is_resident or is_loading) else str(spec.get("family") or "")
        engine = (sup.get("engine") or "") if (is_resident or is_loading) else str(spec.get("engine") or "")
        active_reqs = self.active_requests_count()
        return {
            "ok": True,
            "app": "ai-station",
            "protocol_version": LIFECYCLE_PROTOCOL_VERSION,
            "version": __version__,
            "mode": "single",
            "pool_running": False,
            "pool_port": pool_port,
            "pool_error": pool_error,
            "state": state,
            "loaded": loaded,
            "loading": loading,
            "model_id": model_id,
            "api_model_id": api_model_id,
            "subagent_model_id": subagent_model_id,
            "configured_model_id": self.active_model_id,
            "configured_api_model_id": catalog.model_api_id(self.active_model_id, self.library),
            "family": family,
            "engine": engine,
            "context": context,
            "slots": slots,
            "vision": bool(active_cfg.vision),
            "busy": active_reqs > 0,
            "active_requests": active_reqs,
            "external": bool(sup.get("external")),
            "api_port": self.config.api_port,
            "station_port": self.config.station_port,
            "ready_models": ready_models,
            "pool": None,
        }

    def lifecycle_unload(
        self,
        *,
        model: str | None = None,
        cold: bool = False,
        gpus: list[int] | None = None,
        force: bool = False,
        timeout: float = 60.0,
    ) -> tuple[int, dict]:
        """Stop the active inference server (or targeted pool slots) and confirm VRAM release."""
        wait_limit = max(1.0, min(float(timeout), 300.0))
        with self._lifecycle_lock:
            pool = self.desktop_pool.pool
            if pool is not None:
                if force:
                    return 400, {
                        "ok": False,
                        "error": "force_unsupported",
                        "message": "Force unload is not supported while model pool is running",
                    }
                if model is not None and gpus is not None:
                    return 400, {
                        "ok": False,
                        "error": "invalid_request",
                        "message": "Specify either model or gpus, not both",
                    }
                target_names = [model] if model is not None else None
                gpu_filter = set(gpus) if gpus is not None else None
                try:
                    unloaded, parked, released = pool.unload_many(
                        names=target_names, gpus=gpu_filter, cold=cold,
                    )
                except model_pool.PoolConflictError as exc:
                    return 409, {"ok": False, "error": exc.code, "message": str(exc)}
                except ValueError as exc:
                    return 400, {"ok": False, "error": "unknown_model", "message": str(exc)}
                except RuntimeError as exc:
                    return 500, {"ok": False, "error": "unload_failed", "message": str(exc)}
                still_loaded = [
                    name for name, row in pool.status()["models"].items()
                    if row.get("state") in ("running", "sleeping")
                ]
                final_state = "running" if still_loaded else "stopped"
                if not unloaded and not released:
                    return 200, {
                        "ok": True,
                        "status": "already_unloaded",
                        "unloaded_model_id": None,
                        "unloaded_api_model_id": None,
                        "unloaded_models": [],
                        "parked_models": [],
                        "released_models": [],
                        "state": final_state,
                        "mode": "pool",
                    }
                first = unloaded[0] if unloaded else released[0]
                return 200, {
                    "ok": True,
                    "status": "unloaded",
                    "unloaded_model_id": first,
                    "unloaded_api_model_id": first,
                    "unloaded_models": unloaded,
                    "parked_models": parked,
                    "released_models": released,
                    "state": final_state,
                    "mode": "pool",
                }
            sup = self.supervisor.snapshot()
            with self._switch_lock:
                switching_to = self._switching_to
            setup_running = self.setup.snapshot()["state"] == "running"
            state = str(sup.get("state") or "stopped")
            if (state == "starting" or switching_to or setup_running) and not force:
                return 409, {
                    "ok": False,
                    "error": "model_loading",
                    "model_id": sup.get("model_id") or switching_to or None,
                    "message": "AI Station is currently loading a model",
                }
            if state in ("running", "sleeping") and sup.get("external"):
                return 409, {
                    "ok": False,
                    "error": "external_server",
                    "message": "AI Station adopted an external server and cannot unload it",
                }
            if state == "running" and not force:
                active = self.active_requests_count()
                if active > 0:
                    return 409, {
                        "ok": False,
                        "error": "active_generations",
                        "active_requests": active,
                        "message": f"AI Station has {active} active generation(s); wait or pass force=true",
                    }
            with self._switch_lock:
                self._switch_gen += 1
                self._switching_to = ""
            if setup_running:
                self.setup.cancel()
            if state == "stopped" and not switching_to and not setup_running:
                return 200, {
                    "ok": True,
                    "status": "already_unloaded",
                    "unloaded_model_id": None,
                    "unloaded_api_model_id": None,
                    "state": "stopped",
                }
            prev_model_id = sup.get("model_id") or switching_to or None
            prev_api_model_id = sup.get("api_model_id") or None
            stopped_ok, stop_msg = self.supervisor.stop()
            if not stopped_ok:
                cur_sup = self.supervisor.snapshot()
                code = 409 if cur_sup.get("external") else 500
                err_key = "external_server" if cur_sup.get("external") else "unload_failed"
                return code, {
                    "ok": False,
                    "error": err_key,
                    "message": stop_msg,
                    "state": cur_sup["state"],
                }
            deadline = time.monotonic() + wait_limit
            while time.monotonic() < deadline:
                cur_state = self.supervisor.snapshot()["state"]
                port_down = self.config.mock or sup_mod.probe_api(self.config, timeout=1.0) is None
                if cur_state == "stopped" and port_down:
                    self._restore_transparent_pool_if_idle()
                    return 200, {
                        "ok": True,
                        "status": "unloaded",
                        "unloaded_model_id": prev_model_id,
                        "unloaded_api_model_id": prev_api_model_id,
                        "state": "stopped",
                    }
                time.sleep(0.25)
            return 504, {
                "ok": False,
                "error": "unload_timeout",
                "message": "Timed out waiting for AI Station inference engine to stop",
                "state": self.supervisor.snapshot()["state"],
            }

    def lifecycle_load(
        self,
        *,
        model: str | None = None,
        wait: bool = True,
        timeout: float = 600.0,
        persist: bool = False,
        force: bool = False,
    ) -> tuple[int, dict]:
        """Load or restore a ready model (or pool slot) and optionally block until ready."""
        wait_limit = max(1.0, min(float(timeout), 900.0))
        with self._lifecycle_lock:
            pool = self.desktop_pool.pool
            if pool is not None:
                if isinstance(model, str) and model.strip():
                    try:
                        known = pool.request_name(model.strip()) in pool.routes
                    except ValueError:
                        known = True  # Ambiguous. The checks below answer it.
                    if not known:
                        return 400, {
                            "ok": False, "error": "unknown_model", "message": pool.explain_missing(model.strip())[1],
                        }
                with pool.changed:
                    if model is None:
                        routes = list(pool.routes)
                        if len(routes) != 1:
                            return 400, {
                                "ok": False,
                                "error": "unknown_model",
                                "message": "Specify a pool slot alias to load",
                            }
                        target = routes[0]
                    else:
                        if not isinstance(model, str) or not model.strip():
                            return 400, {
                                "ok": False,
                                "error": "invalid_request",
                                "message": "model must be a non-empty string",
                            }
                        target = model.strip()
                        if target not in pool.routes and pool.automatic:
                            try:
                                target = pool.request_name(target)
                            except ValueError:
                                pass
                        if target not in pool.routes:
                            return 400, {
                                "ok": False,
                                "error": "unknown_model",
                                "message": f"Unknown pool model: {target}",
                            }
                    try:
                        start_status, done_event, errors = pool.start_async(target)
                    except model_pool.PoolConflictError as exc:
                        return 409, {"ok": False, "error": exc.code, "message": str(exc)}
                    except ValueError as exc:
                        return 400, {"ok": False, "error": "unknown_model", "message": str(exc)}
                    except (RuntimeError, OSError) as exc:
                        return 500, {
                            "ok": False,
                            "error": "load_failed",
                            "message": str(exc),
                            "state": "error",
                            "mode": "pool",
                        }
                result = _PoolStart(target, start_status, done_event, errors)
            else:
                try:
                    target = self.resolve_lifecycle_model_id(model)
                except ValueError as exc:
                    return 400, {"ok": False, "error": "unknown_model", "message": str(exc)}
                sup = self.supervisor.snapshot()
                with self._switch_lock:
                    switching_to = self._switching_to
                state = str(sup.get("state") or "stopped")
                if state == "starting" or switching_to:
                    return 409, {
                        "ok": False,
                        "error": "model_loading",
                        "model_id": sup.get("model_id") or switching_to or None,
                        "message": "AI Station is already loading a model",
                    }
                if state == "running" and sup.get("model_id") == target:
                    return 200, {
                        "ok": True,
                        "status": "already_loaded",
                        "model_id": target,
                        "api_model_id": sup.get("api_model_id") or catalog.model_api_id(target, self.library),
                        "state": "running",
                    }
                if state in ("running", "sleeping") and sup.get("external"):
                    return 409, {
                        "ok": False,
                        "error": "external_server",
                        "message": "AI Station adopted an external server and cannot switch models",
                    }
                if state in ("running", "sleeping") and not force:
                    active = self.active_requests_count()
                    if active > 0:
                        return 409, {
                            "ok": False,
                            "error": "active_generations",
                            "active_requests": active,
                            "message": f"AI Station has {active} active generation(s); wait or pass force=true",
                        }
                prev_active = self.active_model_id
                prev_cfg_model = self.config.model
                if persist:
                    self._select_switch_model(target, persist=True)
                result = self._begin_model_start(target, auto_download=False)
                if not isinstance(result, _PoolStart):
                    ok, msg = result
                    if not ok:
                        if not persist:
                            with _CONFIG_LOCK:
                                self.active_model_id = prev_active
                                self.config.model = prev_cfg_model
                        return 400, {"ok": False, "error": "load_refused", "message": msg}
                    if not wait:
                        return 202, {
                            "ok": True,
                            "status": "loading",
                            "model_id": target,
                            "api_model_id": catalog.model_api_id(target, self.library),
                            "state": self.supervisor.snapshot()["state"],
                        }
            launch = self._single_launch

        if isinstance(result, _PoolStart):
            return result.lifecycle_response(wait=wait, timeout=wait_limit)

        deadline = time.monotonic() + wait_limit
        while time.monotonic() < deadline:
            with self._lifecycle_lock:
                cur = self.supervisor.snapshot()
                cur_state = cur["state"]
                if self._single_launch is not launch:
                    return 500, {
                        "ok": False,
                        "error": "load_aborted",
                        "message": "Another launch superseded this model startup",
                        "state": cur_state,
                    }
                if cur_state == "running" and cur["model_id"] == target:
                    return 200, {
                        "ok": True,
                        "status": "loaded",
                        "model_id": target,
                        "api_model_id": cur["api_model_id"],
                        "state": "running",
                    }
                if cur_state == "error":
                    return 500, {
                        "ok": False,
                        "error": "load_failed",
                        "message": cur["error"] or "Model failed to start",
                        "hint": cur["hint"],
                        "state": "error",
                    }
                if cur_state == "stopped":
                    return 500, {
                        "ok": False,
                        "error": "load_aborted",
                        "message": "Model startup stopped before becoming ready",
                        "state": "stopped",
                    }
            time.sleep(0.25)
        return 504, {
            "ok": False,
            "error": "load_timeout",
            "message": "Timed out waiting for AI Station model to become ready",
            "state": self.supervisor.snapshot()["state"],
        }

    def routing_state(self):
        pool = self.desktop_pool.pool
        if not pool or not pool.automatic:
            return dict(automatic=False, profiles=routing.profiles(self.config), models=[], decisions=[], queue=[])
        devices = pool.router.devices()
        snapshot = routing.capabilities(pool)
        return dict(automatic=True, profiles=routing.profiles(self.config), models=snapshot["models"],
                    gpus=snapshot["gpus"], placements={v["id"]: v["placement"] for v in snapshot["virtual"]},
                    auto_placements={alias: routing.assignment(alias, {}, devices)
                                     for alias in routing.ALIASES},
                    **pool.routing_status())

    def save_routing_profile(self, alias, data):
        if not isinstance(alias, str) or not isinstance(data, dict):
            raise ValueError("Choose a routing profile")
        policy = routing.profile(alias, data)
        with self._lifecycle_lock:
            pool = self.desktop_pool.pool
            if not pool or not pool.automatic:
                raise ValueError("Start the automatic model pool first")
            if "gpu" in policy:
                devices = model_pool.pool_cards()
                if routing.assignment(alias, policy, devices)["target"] is None:
                    raise ValueError("Selected GPU is unavailable. Choose Auto or an available GPU.")
                pool.router.update_devices(devices)
            with pool.changed:
                if any(m not in pool.routes for m in policy["models"]):
                    raise ValueError("Select installed models only")
                with _CONFIG_LOCK:
                    updated = dict(self.config.routing_profiles)
                    if policy == routing.profile(alias):
                        updated.pop(alias, None)
                    else:
                        updated[alias] = policy
                save_settings({"routing_profiles": updated}, path=self.config.save_path())
                with _CONFIG_LOCK:
                    self.config.routing_profiles = updated
                pool.router.sticky.clear()
        self.sync_enabled_agents()

    def sync_enabled_agents(self, model_id: str | None = None) -> list[dict]:
        """Write/update config files for all opted-in coding agents right now (even if model is stopped)."""
        if not self.config.register_clients or not self.config.agents:
            self.supervisor.agent_results = []
            return []
        mid = str(model_id or self.active_model_id or self.config.model or "").strip()
        if not mid:
            return []
        plan = self.supervisor.plan if (self.supervisor.state == "running" and isinstance(self.supervisor.plan, dict)) else None
        if not plan or not plan.get("context"):
            try:
                plan = self.preview_plan({"model": mid}).get("plan") or {}
            except Exception:
                plan = {}
        ctx = int((plan or {}).get("context") or 131_072)
        sub_ctx = int((plan or {}).get("subagent_context") or 0)
        pool = self.desktop_pool.pool
        aliases = routing.capabilities(pool)["virtual"] if pool and pool.automatic else []
        results = clients.sync_agents(
            self.config, mid, ctx, library=self.library, subagent_ctx=sub_ctx, aliases=aliases,
        )
        self.supervisor.agent_results = results
        return results

    def _pool_state_overlay(self, inspect_model: str | None = None) -> tuple[dict, dict, dict, dict | None, str]:
        """Compute unified residency summary plus focused worker server/metrics snapshot for the UI."""
        pool = self.desktop_pool.pool
        all_gpus = self.gpu_monitor.all_gpus
        gpu_by_idx = {
            int(g["index"]): g
            for g in all_gpus
            if g.get("index") is not None
        }
        if pool is None:
            sup = self.supervisor.snapshot()
            loaded: list[dict] = []
            if sup.get("state") in ("running", "starting", "sleeping"):
                mid = sup.get("model_id") or self.active_model_id
                spec = catalog.get_model(mid, self.library) or {}
                card = self.current_card()
                plan = sup.get("plan") if isinstance(sup.get("plan"), dict) else {}
                loaded.append({
                    "id": mid,
                    "model": mid,
                    "title": spec.get("title") or mid,
                    "short": spec.get("short") or mid,
                    "state": sup.get("state"),
                    "gpus": [int(card["index"])] if card and card.get("index") is not None else [],
                    "gpu_names": [card.get("short_name") or card.get("name")] if card else [],
                    "backend": self.effective_backend(card, model_id=mid),
                    "active": 0,
                    "waiting": 0,
                    "requests": 0,
                    "context": plan.get("context"),
                    "slots": plan.get("slots"),
                    "planned_gib": plan.get("needed_gib"),
                    "load_seconds": None,
                    "warning": sup.get("error") or None,
                })
            residency = {
                "enabled": False,
                "transparent": False,
                "error": self.desktop_pool.error or None,
                "ram_used_bytes": 0,
                "ram_limit_bytes": 0,
                "idle_park_minutes": int(self.config.idle_unload_minutes),
                "reserve_mib": int(self.config.pool_reserve_mib),
                "available_count": 0,
                "loaded": loaded,
                "parked": [],
                "focused_model": self.active_model_id,
            }
            return residency, sup, self.tracker.snapshot(), self.current_card(), self.active_model_id

        with pool.changed:
            raw_status = pool.status()
            models_map = raw_status["models"]
            loaded_rows: list[dict] = []
            parked_rows: list[dict] = []
            for name, row in models_map.items():
                mid = str(row.get("model") or name)
                spec = catalog.get_model(mid, self.library) or {}
                title = str(spec.get("title") or mid)
                short = str(spec.get("short") or title)
                gpus = [int(i) for i in (row.get("gpus") or ())]
                gpu_names = [
                    str(gpu_by_idx[i].get("short_name") or gpu_by_idx[i].get("name") or f"GPU {i}")
                    if i in gpu_by_idx else f"GPU {i}"
                    for i in gpus
                ]
                st = str(row.get("state") or "cold")
                if st in ("running", "starting", "sleeping"):
                    loaded_rows.append({
                        "id": name,
                        "model": mid,
                        "title": title,
                        "short": short,
                        "state": st,
                        "gpus": gpus,
                        "gpu_names": gpu_names,
                        "backend": row.get("backend"),
                        "active": int(row.get("active") or 0),
                        "waiting": int(row.get("waiting") or 0),
                        "requests": int(row.get("requests") or 0),
                        "context": row.get("context"),
                        "slots": row.get("slots"),
                        "planned_gib": row.get("planned_gib"),
                        "load_seconds": row.get("load_seconds"),
                        "warning": row.get("warning"),
                    })
                elif st in ("ram", "parking") or int(row.get("locked_bytes") or 0) > 0:
                    parked_rows.append({
                        "id": name,
                        "model": mid,
                        "title": title,
                        "short": short,
                        "state": st,
                        "locked_bytes": int(row.get("locked_bytes") or 0),
                        "requests": int(row.get("requests") or 0),
                        "load_seconds": row.get("load_seconds"),
                        "warning": row.get("warning"),
                    })

            # Pick the most relevant model for live telemetry inspection:
            # explicit inspect > actively generating > currently starting > active_model_id if live > most recently used live.
            focus = ""
            if inspect_model and inspect_model in pool.live:
                focus = inspect_model
            elif inspect_model and inspect_model == pool.starting:
                focus = inspect_model
            else:
                active_live = [n for n, s in pool.live.items() if s.active > 0]
                if active_live:
                    focus = active_live[0]
                elif pool.starting:
                    focus = pool.starting
                elif self.active_model_id in pool.live:
                    focus = self.active_model_id
                elif pool.live:
                    focus = max(pool.live, key=lambda n: pool.live[n].last_used)

            residency = {
                "enabled": True,
                "transparent": bool(self.desktop_pool.transparent),
                "ram_used_bytes": int(raw_status.get("ram_bytes") or 0),
                "ram_limit_bytes": int(raw_status.get("ram_limit") or 0),
                "idle_park_minutes": int(pool.idle_seconds // 60),
                "reserve_mib": int(pool.reserve),
                "available_count": len(models_map),
                "loaded": loaded_rows,
                "parked": parked_rows,
                "focused_model": focus or self.active_model_id,
            }

            if focus and focus in pool.live:
                slot = pool.live[focus]
                session = pool._session(slot)
                row = models_map.get(focus) or {}
                sup_snap = dict(session.get("server") or self.supervisor.snapshot())
                sup_snap["state"] = "starting" if focus == pool.starting else slot.worker.state
                sup_snap["model_id"] = pool.routes[focus].model if focus in pool.routes else sup_snap.get("model_id")
                sup_snap["api_model_id"] = focus
                sup_snap["backend"] = row.get("backend") or getattr(slot.worker.config, "backend", None)
                sup_snap["gpus"] = list(slot.gpus)
                if row.get("warning") and not sup_snap.get("error"):
                    sup_snap["error"] = row["warning"]
                worker_gpu = gpu_by_idx.get(slot.gpus[0]) if slot.gpus else self.current_card()
                metrics_snap = session.get("metrics") or self.tracker.snapshot()
                return residency, sup_snap, metrics_snap, worker_gpu, focus

            if focus and focus == pool.starting:
                route = pool.routes.get(focus)
                mid = route.model if route else focus
                spec = catalog.get_model(mid, self.library) or {}
                sup_snap = self.supervisor.snapshot()
                sup_snap["state"] = "starting"
                sup_snap["model_id"] = mid
                sup_snap["api_model_id"] = focus
                sup_snap["family"] = spec.get("family", "")
                sup_snap["engine"] = spec.get("engine", "")
                return residency, sup_snap, self.tracker.snapshot(), self.current_card(), focus

            # Standby (no model loaded in VRAM right now): keep live hardware telemetry flowing.
            sup_snap = self.supervisor.snapshot()
            metrics_snap = self.tracker.snapshot()
            last_target = inspect_model if (inspect_model and inspect_model in pool.previous) else (
                self.active_model_id if self.active_model_id in pool.previous else next(iter(pool.previous), "")
            )
            if last_target and last_target in pool.previous:
                prev_srv = pool.previous[last_target].get("server") or {}
                if prev_srv.get("log"):
                    sup_snap["log"] = prev_srv["log"]
                prev_metrics = pool.previous[last_target].get("metrics") or {}
                if prev_metrics.get("requests"):
                    metrics_snap["requests"] = prev_metrics["requests"]
                if prev_metrics.get("totals"):
                    metrics_snap["totals"] = prev_metrics["totals"]
            warn = pool.warnings.get(self.active_model_id)
            if warn and not sup_snap.get("error"):
                sup_snap["error"] = warn
            sup_snap["park_note"] = pool.park_notes.get(self.active_model_id)
            return residency, sup_snap, metrics_snap, self.current_card(), (self.active_model_id or last_target)

    def state_payload(self, *, inspect_model: str | None = None) -> dict:
        card = self.current_card()
        rec = self.recommendation()
        active_spec = catalog.get_model(self.active_model_id, self.library) or {}
        residency, sup, metrics_snap, telem_gpu, telem_model = self._pool_state_overlay(inspect_model)
        sup_plan = sup.get("plan") if isinstance(sup.get("plan"), dict) else {}
        guard_applies = (
            (sup.get("engine") == "llama_qwen4" and sup_plan.get("runtime_backend") == "vulkan")
            or (not sup.get("engine") and active_spec.get("engine") == "llama_qwen4")
        )
        vram_guard_snap = (
            self.vram_guard.snapshot()
            if guard_applies
            else {"tripped": False, "restart_pending": False, "spill_mib": 0, "at": 0.0, "message": ""}
        )
        pool_active = self.desktop_pool.pool is not None
        return {
            "version": __version__,
            "app_title": APP_TITLE,
            "api_url": self.config.api_base_url,
            "pool_running": pool_active,
            "pool_transparent": bool(self.desktop_pool.transparent) if pool_active else False,
            "pool_automatic": bool(self.desktop_pool.settings["profile"].get("automatic")),
            "pool_port": self.desktop_pool.port,
            "pool_shared": self.desktop_pool.bound_shared if pool_active else False,
            "pool_error": bool(self.desktop_pool.error),
            "residency": residency,
            "telemetry_gpu": telem_gpu,
            "telemetry_model_id": telem_model,
            "network_url": settings_mod.network_url(self.config),
            "lan_script": str(resource_path("setup-lan.ps1")) if os.name == "nt" else "",
            "api_host": self.config.bind_host,
            "api_port": self.config.api_port,
            "station_port": self.config.station_port,
            "shared": self.config.shared,
            "mock": self.config.mock,
            "api_key_set": bool(self.config.api_key),
            "host": self.gpu_monitor.host,
            "gpu": card,
            "all_gpus": self.gpu_monitor.all_gpus,
            "vram_guard": vram_guard_snap,
            "gpu_selection": {
                "auto": (self.gpu_monitor.selection or {}).get("auto", True),
                "backend": sup.get("backend") or self.effective_backend(card),
                "reason": (self.gpu_monitor.selection or {}).get("reason", ""),
                "alternate_free_gpu": (self.gpu_monitor.selection or {}).get("alternate_free_gpu"),
            },
            "recommendation": rec,
            "qwen4_profiles": self.qwen4_profiles(include_catalog=True),
            "mistral5_profiles": self.mistral5_profiles(include_catalog=True),
            "muse_profiles": self.muse_profiles(include_catalog=True),
            "glm5_profiles": self.glm5_profiles(include_catalog=True),
            "inkling_profiles": self.inkling_profiles(include_catalog=True),
            "active_model_id": self.active_model_id,
            "active_model": active_spec,
            "families": catalog.FAMILIES,
            "family_order": list(catalog.FAMILY_ORDER),
            "server": sup,
            "setup": self.setup.snapshot(),
            "metrics": metrics_snap,
            "agents": clients.agent_status(self.config, results=getattr(self.supervisor, "agent_results", None)),
            "update": self.updates.snapshot(),
            "engine_updates": self.engine_updates.snapshot(),
            "github": self.github.snapshot(),
            "migration": None if self.config.mock else migrate.read_migration_notice(),
            "settings": settings_mod.export_settings(self.config, active_model_id=self.active_model_id),
            "library": {
                "models_count": len(self.library.models),
                "drafters_count": len(self.library.drafters),
                "mmprojs_count": len(self.library.mmprojs),
                "scan_dirs": [str(p) for p in self.config.all_scan_dirs()],
                "custom_models": list(self.config.custom_models),
                "models_dir": str(self.config.resolved_models_dir()),
            },
        }


# =============================================================================
# HTTP SERVER
# =============================================================================

def make_http_server(station: Station, on_quit=None) -> ThreadingHTTPServer:
    # Only expose bundled files. Never resolve a request path on disk.
    gpu_images = {
        f"/gpu-images/{image.name}": (image, "image/webp")
        for image in resource_path("gpu_images").glob("*.webp")
        if image.is_file() and not image.is_symlink()
    }
    static_files = gpu_images | {path: (resource_path(name), kind) for path, (name, kind) in _DASHBOARD_FILES.items()}

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, format: str, *args) -> None:
            del format, args

        def _send_security_headers(self) -> None:
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", _CSP_HEADER)

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            if length > 2_000_000:
                raise ValueError("Request body too large")
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw) if raw.strip() else {}
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _is_unauth_remote(self) -> bool:
            client_ip = self.client_address[0] if self.client_address else ""
            return not _is_loopback_ip(client_ip) and not (station.config.api_key or "")

        def _same_site(self, method: str) -> bool:
            """Loopback trust is for local apps and this dashboard, not for pages from other sites."""
            host = (self.headers.get("Host") or "").strip()
            origin = self.headers.get("Origin")
            client_ip = self.client_address[0] if self.client_address else ""
            loopback = _is_loopback_ip(client_ip)
            key = station.config.api_key or ""
            token = _bearer_token(self.headers.get("Authorization") or "")
            keyed = bool(key and token and hmac.compare_digest(token, key))
            allowed = keyed if not host else (keyed or _trusted_host(host, loopback=loopback))
            if allowed and method != "GET" and origin is not None:
                try:
                    site = urllib.parse.urlsplit(origin).netloc.lower()
                except ValueError:
                    site = ""
                allowed = bool(site) and bool(host) and site == host.lower()
            if not allowed:
                self._send_json(403, {
                    "ok": False, "error": "Request blocked. Open the dashboard directly by IP address or local host name.",
                    "message": "Cross-site request or unknown host name. Set AI_STATION_TRUSTED_HOSTS to allow a name.",
                })
            return allowed

        def _drain(self) -> None:
            """Consume a rejected body to avoid a connection reset on Windows."""
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if 0 < length <= 65_536:
                    self.rfile.read(length)
            except (OSError, ValueError):
                pass

        def _authorize(self, method: str, path: str) -> bool:
            if method == "GET" and (path in _PUBLIC_GET_PATHS or path in gpu_images):
                return True
            client_ip = self.client_address[0] if self.client_address else ""
            loopback = _is_loopback_ip(client_ip)
            auth_header = self.headers.get("Authorization")
            configured_key = station.config.api_key or ""
            if configured_key:
                if auth_header is not None:
                    token = _bearer_token(auth_header)
                    if token is None or not hmac.compare_digest(token, configured_key):
                        self._send_json(401, {"ok": False, "error": "unauthorized", "message": "Invalid Bearer API key"})
                        return False
                    return True
                if loopback:
                    return True
                self._send_json(401, {"ok": False, "error": "unauthorized", "message": "Bearer API key required"})
                return False
            if loopback:
                return True
            allowed = (
                (method == "GET" and path in _REMOTE_UNAUTH_GET_PATHS)
                or (method == "POST" and path in _REMOTE_UNAUTH_POST_PATHS)
            )
            if not allowed:
                self._send_json(
                    403,
                    {"ok": False, "error": "forbidden", "message": "Remote host administration requires an API key"},
                )
                return False
            return True

        def do_GET(self) -> None:
            try:
                self._handle_get()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                self.close_connection = True
            except Exception as exc:
                LOG.exception("Unhandled GET error on %s", self.path)
                try:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                except OSError:
                    pass

        def _handle_get(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._same_site("GET") or not self._authorize("GET", path):
                return
            if path in ("/", "/index.html"):
                fetch_dest = (self.headers.get("Sec-Fetch-Dest") or "").strip().lower()
                if fetch_dest in _BLOCKED_EMBED_DESTS:
                    self._send_json(403, {
                        "ok": False,
                        "error": "forbidden",
                        "message": "Embedding the AI Station dashboard in a frame is not allowed",
                    })
                    return
            if path in _ICON_ROUTES:
                content_type, producer = _ICON_ROUTES[path]
                body = producer()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("X-Content-Type-Options", "nosniff")
                self._send_security_headers()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path in static_files:
                file, content_type = static_files[path]
                is_image = path in gpu_images
                try:
                    body = file.read_bytes()
                except OSError:
                    self._send_json(404 if is_image else 500, {"error": "Resource unavailable"})
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                # The dashboard changes with every update, so a browser must never mix files of two versions.
                self.send_header("Cache-Control", "public, max-age=86400" if is_image else "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self._send_security_headers()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/ping":
                pool_active = station.desktop_pool.pool is not None
                self._send_json(200, {
                    "ok": True,
                    "app": "ai-station",
                    "version": __version__,
                    "lifecycle_version": LIFECYCLE_PROTOCOL_VERSION,
                    "api_port": station.config.api_port,
                    "station_port": station.config.station_port,
                    "pool_running": pool_active,
                    "pool_port": station.desktop_pool.port,
                    "auth_required": bool(station.config.api_key),
                })
                return
            if path == "/api/lifecycle/status":
                self._send_json(200, station.lifecycle_status())
                return
            if path == "/api/state":
                client_ip = self.client_address[0] if self.client_address else ""
                loopback = _is_loopback_ip(client_ip)
                if loopback:
                    station.note_poll()
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                inspect_model = query.get("inspect", [None])[0]
                payload = station.state_payload(inspect_model=inspect_model)
                if not loopback:
                    payload["lan_script"] = ""
                    payload["github"] = None
                    settings_obj = payload.get("settings")
                    if isinstance(settings_obj, dict):
                        values = settings_obj.get("values")
                        if isinstance(values, dict):
                            for secret_key in (
                                "api_key", "extra_env", "extra_args", "llama_server_bin",
                                "drafter_override", "storage_dir", "models_dir",
                            ):
                                if secret_key in values:
                                    values[secret_key] = ""
                            for list_key in ("scan_dirs", "custom_models"):
                                if list_key in values:
                                    values[list_key] = []
                        model_settings = settings_obj.get("model_settings")
                        if isinstance(model_settings, dict):
                            redacted_ms: dict = {}
                            for mid_k, entry in model_settings.items():
                                if isinstance(entry, dict):
                                    cleaned = {
                                        k: v for k, v in entry.items()
                                        if k not in ("extra_env", "extra_args", "drafter_override")
                                    }
                                    if cleaned:
                                        redacted_ms[mid_k] = cleaned
                            settings_obj["model_settings"] = redacted_ms
                    srv = payload.get("server")
                    if isinstance(srv, dict):
                        payload["server"] = {**srv, "log": []}
                    setup_obj = payload.get("setup")
                    if isinstance(setup_obj, dict):
                        payload["setup"] = {**setup_obj, "log": [], "storage_dir": "", "models_dir": ""}
                    lib_obj = payload.get("library")
                    if isinstance(lib_obj, dict):
                        redacted_lib = {
                            **lib_obj,
                            "scan_dirs": [],
                            "custom_models": [],
                            "models_dir": "",
                        }
                        if "storage_dir" in redacted_lib:
                            redacted_lib["storage_dir"] = ""
                        payload["library"] = redacted_lib
                    agents_list = payload.get("agents")
                    if isinstance(agents_list, list):
                        payload["agents"] = [
                            {**a, "path": ""} if isinstance(a, dict) else a
                            for a in agents_list
                        ]
                self._send_json(200, payload)
                return
            if path == "/api/routing":
                self._send_json(200, station.routing_state())
                return
            if path == "/api/benchmark":
                self._send_json(200, station.optimizer.snapshot())
                return
            if path == "/api/pool":
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query, keep_blank_values=True)
                client_ip = self.client_address[0] if self.client_address else ""
                loopback = _is_loopback_ip(client_ip)
                has_telemetry = "telemetry" in query
                if has_telemetry and self._is_unauth_remote():
                    self._send_json(403, {
                        "ok": False,
                        "error": "forbidden",
                        "message": "Pool telemetry requires authentication or local loopback access",
                    })
                    return
                selected = query.get("telemetry", [None])[0] if has_telemetry else None
                payload = station.desktop_pool.snapshot(selected, include_logs=loopback)
                if query.get("options") == ["1"]:
                    payload["options"] = [
                        {"id": m["id"], "title": m["title"], "ready": m["ready"],
                         "max_slots": model_pool.slot_limit(m["id"], m["engine"]),
                         "split": model_pool.supports_split(m["id"], m["engine"])}
                        for m in station.get_catalog() if m["engine"] in model_pool.SUPPORTED_ENGINES
                    ]
                self._send_json(200, payload)
                return
            if path == "/api/catalog":
                force = "refresh=1" in self.path
                self._send_json(200, {
                    "items": station.get_catalog(force=force),
                    "recommendation": station.recommendation(),
                    "families": catalog.FAMILIES,
                })
                return
            if path == "/api/autotune":
                self._send_json(200, station.preview_autotune())
                return
            if path == "/api/presets":
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                if "preset" in query:
                    self._send_json(200, {"ok": True, "gpu_preset": station.gpu_preset(query["preset"][0])})
                    return
                self._send_json(200, {
                    "ok": True,
                    "qwen4_profiles": station.qwen4_profiles(include_catalog=True),
                    "mistral5_profiles": station.mistral5_profiles(include_catalog=True),
                    "muse_profiles": station.muse_profiles(include_catalog=True),
                    "glm5_profiles": station.glm5_profiles(include_catalog=True),
                    "inkling_profiles": station.inkling_profiles(include_catalog=True),
                    "gpu_preset": station.gpu_preset(),
                    "recommendation": station.recommendation(),
                })
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            try:
                self._handle_post()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                self.close_connection = True
            except Exception as exc:
                LOG.exception("Unhandled POST error on %s", self.path)
                try:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                except OSError:
                    pass

        def _handle_post(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._same_site("POST"):
                self._drain()
                return
            if path == "/api/bye":
                # Consume the beacon before closing the socket to avoid a reset on Windows.
                try:
                    self._read_json_body()
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                client_ip = self.client_address[0] if self.client_address else ""
                if _is_loopback_ip(client_ip):
                    station.note_bye()
                self._send_json(200, {"ok": True})
                return
            if not self._authorize("POST", path):
                self._drain()
                return
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return

            client_ip = self.client_address[0] if self.client_address else ""
            loopback = _is_loopback_ip(client_ip)
            unauth_remote = self._is_unauth_remote()

            if path == "/api/routing":
                try:
                    station.save_routing_profile(body.get("alias"), body.get("profile"))
                except (ValueError, OSError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, station.routing_state())
                return
            if path == "/api/benchmark":
                try:
                    station.optimizer.action(body)
                except (ValueError, OSError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"ok": True})
                return

            if path == "/api/pool":
                action = body.get("action")
                if action == "park":
                    action = "unload"
                try:
                    if action in ("save", "start"):
                        station.configure_pool(body.get("settings"), start=action == "start")
                    elif action == "stop":
                        with station._lifecycle_lock:
                            station.desktop_pool.stop()
                    elif action == "tune":
                        with station._lifecycle_lock:
                            station.desktop_pool.tune(body.get("name"), body.get("route"),
                                                      station.gpu_monitor.all_gpus)
                    else:
                        station.desktop_pool.model_action(action, body.get("name"))
                except (ValueError, RuntimeError, OSError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, station.desktop_pool.snapshot())
                return

            if path == "/api/lifecycle/unload":
                timeout_raw = body.get("timeout", 60.0)
                if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)):
                    self._send_json(400, {"ok": False, "error": "timeout must be a number"})
                    return
                try:
                    force_flag = _opt_bool(body, "force", False)
                    cold_flag = _opt_bool(body, "cold", False)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                model_raw = body.get("model")
                model_arg: str | None = None
                if model_raw is not None:
                    if not isinstance(model_raw, str) or not model_raw.strip():
                        self._send_json(400, {"ok": False, "error": "model must be a non-empty string"})
                        return
                    model_arg = model_raw.strip()
                gpus_raw = body.get("gpus")
                gpus_arg: list[int] | None = None
                if gpus_raw is not None:
                    if (not isinstance(gpus_raw, list) or not gpus_raw
                            or any(type(i) is not int or i < 0 for i in gpus_raw)):
                        self._send_json(400, {"ok": False, "error": "gpus must be a non-empty list of GPU indices"})
                        return
                    gpus_arg = list(gpus_raw)
                if model_arg is not None and gpus_arg is not None:
                    self._send_json(400, {"ok": False, "error": "Specify either model or gpus, not both"})
                    return
                code, payload = station.lifecycle_unload(
                    model=model_arg,
                    cold=cold_flag,
                    gpus=gpus_arg,
                    force=force_flag,
                    timeout=float(timeout_raw),
                )
                self._send_json(code, payload)
                return
            if path == "/api/lifecycle/load":
                timeout_raw = body.get("timeout", 600.0)
                if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)):
                    self._send_json(400, {"ok": False, "error": "timeout must be a number"})
                    return
                try:
                    wait_flag = _opt_bool(body, "wait", True)
                    persist_flag = _opt_bool(body, "persist", False)
                    force_flag = _opt_bool(body, "force", False)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if unauth_remote and persist_flag:
                    self._send_json(403, {"ok": False, "error": "forbidden", "message": "Persisting settings remotely requires an API key"})
                    return
                model_raw = body.get("model")
                model_arg = None
                if model_raw is not None:
                    if not isinstance(model_raw, str) or not model_raw.strip():
                        self._send_json(400, {"ok": False, "error": "model must be a non-empty string"})
                        return
                    model_arg = model_raw.strip()
                code, payload = station.lifecycle_load(
                    model=model_arg,
                    wait=wait_flag,
                    timeout=float(timeout_raw),
                    persist=persist_flag,
                    force=force_flag,
                )
                self._send_json(code, payload)
                return

            if path == "/api/plan":
                if not loopback and body.get("llama_server_bin") not in (None, ""):
                    self._send_json(403, {
                        "ok": False,
                        "error": "forbidden",
                        "message": "Overriding llama_server_bin remotely is not allowed",
                    })
                    return
                try:
                    self._send_json(200, station.preview_plan(body))
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if path == "/api/preset/tuning":
                if unauth_remote:
                    self._send_json(403, {"ok": False, "error": "Remote tuning requires an API key"})
                    return
                try:
                    preview = station.save_preset_tuning(
                        str(body.get("preset") or ""), str(body.get("gpu") or ""), body.get("tuning"),
                    )
                except (ValueError, OSError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, "gpu_preset": preview})
                return
            if path == "/api/preset":
                preset_id = str(body.get("preset") or "").strip()
                if not preset_id:
                    self._send_json(400, {"ok": False, "error": "Missing 'preset'"})
                    return
                try:
                    load_flag = _opt_bool(body, "load", True)
                    auto_dl = _opt_bool(body, "auto_download", not unauth_remote)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if unauth_remote:
                    self._send_json(403, {"ok": False, "error": "forbidden", "message": "Applying presets remotely requires an API key"})
                    return
                res = station.apply_preset(
                    preset_id,
                    persist=True,
                    load=load_flag,
                    auto_download=auto_dl,
                    expected=body.get("expected"),
                )
                self._send_json(200 if res.get("ok") else 400, res)
                return
            if path == "/api/autotune":
                try:
                    apply_flag = _opt_bool(body, "apply", False)
                    restart_flag = _opt_bool(body, "restart", False)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if unauth_remote and apply_flag:
                    self._send_json(403, {"ok": False, "error": "forbidden", "message": "Applying autotune remotely requires an API key"})
                    return
                try:
                    if apply_flag:
                        res = station.apply_autotune(
                            model_id=body.get("model") or None,
                            mode=body.get("mode") or None,
                            persist=True,
                            restart=restart_flag,
                        )
                    else:
                        res = station.preview_autotune(
                            model_id=body.get("model") or None,
                            mode=body.get("mode") or None,
                        )
                    self._send_json(200 if res.get("ok") else 400, res)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if path == "/api/start":
                try:
                    auto_dl = _opt_bool(body, "auto_download", False)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if unauth_remote and auto_dl:
                    self._send_json(403, {"ok": False, "error": "forbidden", "message": "Remote downloads require an API key"})
                    return
                with station._lifecycle_lock:
                    ok, msg = station.start_model(
                        body.get("model") or None,
                        auto_download=auto_dl,
                    )
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return
            if path == "/api/stop":
                try:
                    cold_flag = _opt_bool(body, "cold", False)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                ok, msg, is_ext = station.stop_model(cold=cold_flag)
                if ok:
                    self._send_json(200, {"ok": True, "message": msg})
                else:
                    code = 409 if (is_ext or "active" in msg.lower() or "loading" in msg.lower()) else 500
                    err_key = "external_server" if is_ext else "stop_failed"
                    self._send_json(code, {"ok": False, "error": err_key, "message": msg})
                return
            if path == "/api/metrics/reset":
                pool = station.desktop_pool.pool
                station.tracker.reset()
                if pool:
                    target_name = body.get("name")
                    if target_name:
                        try:
                            pool.reset_stats(target_name)
                        except ValueError as exc:
                            self._send_json(400, {"ok": False, "error": str(exc)})
                            return
                    else:
                        with pool.changed:
                            for live_name in list(pool.live):
                                pool.live[live_name].tracker.reset()
                            pool.previous.clear()
                            pool.requests.clear()
                self._send_json(200, {"ok": True})
                return
            if path == "/api/restart":
                with station._lifecycle_lock:
                    was_guard_pending = bool(station.vram_guard.restart_pending)
                    if was_guard_pending:
                        station.vram_guard.restart_pending = False
                    if station.desktop_pool.pool is not None and station.desktop_pool.pool.automatic:
                        ok, msg = station.start_model(station.active_model_id, auto_download=False, force_reload=True)
                    else:
                        ok, msg = station.start_model(station.active_model_id, auto_download=False)
                    if was_guard_pending:
                        extra_mib = int(getattr(station.vram_guard, "extra_reserve_mib", 0) or 0)
                        mode_lbl = f"flat VRAM mode (+{extra_mib / 1024:.1f} GiB reserve)" if extra_mib > 0 else "flat VRAM mode"
                        if ok:
                            station.vram_guard.describe(f"The engine was restarted in {mode_lbl}.")
                        else:
                            station.vram_guard.describe(f"Restart in {mode_lbl} failed: {msg}")
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return
            if path == "/api/switch":
                mid = str(body.get("model") or "").strip()
                if not mid:
                    self._send_json(400, {"ok": False, "error": "Missing 'model'"})
                    return
                try:
                    auto_dl = _opt_bool(body, "auto_download", not unauth_remote)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if unauth_remote and auto_dl:
                    self._send_json(403, {"ok": False, "error": "forbidden", "message": "Remote downloads require an API key"})
                    return
                ok, msg = station.switch_model(
                    mid,
                    auto_download=auto_dl,
                    persist=not unauth_remote,
                    async_start=not station.config.mock,
                )
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg, "model_id": station.active_model_id})
                return
            if path == "/api/gpu":
                match = str(body.get("match") or "")
                sel = station.switch_gpu(match)
                self._send_json(200, {"ok": True, "selection": sel, "active_model_id": station.active_model_id})
                return
            if path == "/api/settings":
                target_mid = str(body.get("target_model") or "").strip() or None
                if target_mid:
                    target_mid = catalog.resolve_model_id(target_mid)
                try:
                    reset_flag = _opt_bool(body, "reset_model", False)
                    restart_flag = _opt_bool(body, "restart", False)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if not loopback:
                    raw_restricted = [k for k in body if k in _LOOPBACK_ONLY_SETTINGS]
                    if raw_restricted:
                        try:
                            coerced_check = settings_mod.coerce_patch(
                                {k: v for k, v in body.items() if k != "enabled_agents"}
                            )
                        except ValueError:
                            restricted_only = {k: body[k] for k in raw_restricted if k != "enabled_agents"}
                            try:
                                settings_mod.coerce_patch(restricted_only)
                            except ValueError:
                                self._send_json(403, {
                                    "ok": False,
                                    "error": "loopback_required",
                                    "message": "Changing executable paths, environment overrides, storage paths, or network settings requires local loopback access",
                                })
                                return
                            coerced_check = None
                        if coerced_check is not None:
                            eff_active = (
                                catalog.resolve_model_id(station.active_model_id or station.config.model)
                                if (station.active_model_id or station.config.model)
                                else ""
                            )
                            eff_target = (
                                catalog.resolve_model_id(target_mid)
                                if target_mid
                                else (
                                    catalog.resolve_model_id(str(coerced_check["model"]))
                                    if coerced_check.get("model")
                                    else eff_active
                                )
                            )
                            cur_cfg = station.config.for_model(eff_target) if eff_target else station.config
                            pm_defs = per_model_defaults() if reset_flag else None
                            modifying_restricted = False
                            for rk in raw_restricted:
                                if rk == "enabled_agents":
                                    if body.get(rk) != cur_cfg.agents:
                                        modifying_restricted = True
                                        break
                                elif rk in coerced_check:
                                    baseline_val = (
                                        pm_defs[rk]
                                        if (pm_defs is not None and rk in PER_MODEL_KEYS)
                                        else getattr(cur_cfg, rk, None)
                                    )
                                    if coerced_check[rk] != baseline_val:
                                        modifying_restricted = True
                                        break
                            if modifying_restricted:
                                self._send_json(403, {
                                    "ok": False,
                                    "error": "loopback_required",
                                    "message": "Changing executable paths, environment overrides, storage paths, or network settings requires local loopback access",
                                })
                                return
                try:
                    with station._lifecycle_lock:
                        res = settings_mod.apply_settings(
                            station.config,
                            body,
                            model_id=target_mid,
                            active_model_id=station.active_model_id,
                            persist=True,
                            reset_model=reset_flag,
                            prepare_rebind=station.desktop_pool.prepare_rebind,
                        )
                except (OSError, RuntimeError, ValueError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if res["needs_rescan"]:
                    station.rescan_library()
                if any(k in res["changed"] for k in ("pool_ram_gib", "pool_reserve_mib", "idle_unload_minutes")):
                    station.desktop_pool.update_limits(
                        ram_gib=station.config.pool_ram_gib,
                        idle_minutes=station.config.idle_unload_minutes,
                        reserve_mib=station.config.pool_reserve_mib,
                    )
                if "model" in res["changed"] and station.config.model:
                    prev_mid = station.active_model_id
                    station.active_model_id = station.config.model
                    station.config.sync_active_model(station.active_model_id)
                    if prev_mid and prev_mid != station.active_model_id:
                        station.vram_guard.clear_event()
                        _sync_pool_vram_reserve(station.desktop_pool.pool, prev_mid, 0)
                if "gpu_match" in res["changed"]:
                    station.gpu_monitor.set_match(station.config.gpu_match)
                    station.vram_guard.clear_event()
                    _sync_pool_vram_reserve(station.desktop_pool.pool, "", 0)
                    with _CONFIG_LOCK:
                        had_cushion = bool(station.config.vulkan_vram_cushion_mib)
                        if had_cushion:
                            station.config.vulkan_vram_cushion_mib = 0
                    if had_cushion:
                        save_settings({"vulkan_vram_cushion_mib": 0}, path=station.config.save_path())
                if res["needs_restart"]:
                    station.vram_guard.clear_event()
                    _sync_pool_vram_reserve(
                        station.desktop_pool.pool,
                        res.get("target_model") or station.active_model_id,
                        0,
                    )
                if "check_updates" in res["changed"]:
                    station.updates.enabled = bool(station.config.check_updates and not station.config.mock)
                    if station.updates.enabled:
                        station.updates.check_async()
                if "update_channel" in res["changed"]:
                    station.updates.channel_changed()
                station.invalidate_catalog()
                restarted = False
                restart_msg = ""
                restart_target = res.get("target_model") or station.active_model_id
                switching_target = bool(restart_target and restart_target != station.active_model_id)
                auto_pool = station.desktop_pool.pool is not None and station.desktop_pool.pool.automatic
                target_loaded = bool(auto_pool and restart_target in station.desktop_pool.pool.live)
                if restart_flag and (
                    switching_target
                    or res["needs_restart"]
                    or (not auto_pool and station.supervisor.state in ("stopped", "error"))
                    or (auto_pool and not target_loaded)
                ):
                    if switching_target:
                        ok, restart_msg = station.switch_model(
                            restart_target, auto_download=True, persist=True, async_start=False,
                            force_reload=auto_pool and bool(res["needs_restart"]),
                        )
                    elif auto_pool:
                        ok, restart_msg = station.start_model(
                            station.active_model_id, auto_download=True, force_reload=True,
                        )
                    else:
                        ok, restart_msg = station.start_model(station.active_model_id, auto_download=True)
                    restarted = ok
                elif res["needs_restart"] and station.setup.state != "running":
                    card = station.current_card()
                    host_ram = float(station.gpu_monitor.host.get("ram_total_gib") or 0.0)
                    station.setup.check(
                        station.active_model_id, station.effective_backend(card),
                        library=station.library, card=card, host_ram_gib=host_ram,
                    )

                # Always write opted-in agent configs immediately on Save whenever agents/API settings changed
                # (or if agents are enabled and haven't been synced yet), even if the model is stopped or
                # another setting also marked needs_restart.
                agent_keys = {"agents", "register_clients", "api_port", "api_key", "api_host", "lan"}
                if not restarted:
                    if not station.config.agents or not station.config.register_clients:
                        if "agents" in res["changed"] or "register_clients" in res["changed"]:
                            station.supervisor.agent_results = []
                    elif (
                        any(k in res["changed"] for k in agent_keys)
                        or not station.supervisor.agent_results
                    ):
                        station.sync_enabled_agents()
                res["agent_results"] = list(getattr(station.supervisor, "agent_results", []) or [])
                res["restarted"] = restarted
                if restart_msg:
                    res["message"] = restart_msg
                self._send_json(200, res)
                return
            if path == "/api/agents/sync":
                if not loopback:
                    self._send_json(403, {
                        "ok": False,
                        "error": "loopback_required",
                        "message": "Syncing local agent configs requires local loopback access",
                    })
                    return
                results = station.sync_enabled_agents()
                self._send_json(200, {"ok": True, "agents": results})
                return
            if path == "/api/convert":
                if unauth_remote:
                    self._send_json(403, {"ok": False, "error": "Remote conversion requires an API key"})
                    return
                if self.headers.get_content_type() != "application/json":
                    self._send_json(415, {"ok": False, "error": "Expected JSON"})
                    return
                card = station.current_card()
                try:
                    options = conversion.choices(station.config, str(body.get("model") or ""), station.library, card)
                except (ValueError, OSError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                if "target" not in body:
                    self._send_json(200, {"ok": True, "choices": [o.preview for o in options]})
                    return
                choice = next((o for o in options if o.target == body["target"]), None)
                if not choice or choice.preview["present"] or not choice.preview["enough_space"] or any(
                    choice.preview[k] != body.get(k) for k in ("download_gb", "disk_gb")
                ):
                    self._send_json(409, {"ok": False, "error": "Conversion plan changed. Reopen the converter."})
                    return
                ok, msg = station.setup.start(
                    choice.target, station.effective_backend(card, model_id=choice.target),
                    library=choice.library, card=card, conversion_gb=choice.preview["disk_gb"],
                    host_ram_gib=float(station.gpu_monitor.host.get("ram_total_gib") or 0.0),
                    on_done=lambda _: station.rescan_library(),
                )
                self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
                return
            if path == "/api/setup/start":
                if not loopback:
                    self._send_json(403, {
                        "ok": False,
                        "error": "loopback_required",
                        "message": "Starting host setup or changing storage folders requires local loopback access",
                    })
                    return
                mid = str(body.get("model") or station.active_model_id)
                card = station.current_card()
                backend = station.effective_backend(card)
                host_ram = float(station.gpu_monitor.host.get("ram_total_gib") or 0.0)
                ok, msg = station.setup.start(
                    mid, backend,
                    storage_dir=str(body.get("storage_dir") or ""),
                    models_dir=str(body.get("models_dir") or ""),
                    library=station.library,
                    card=card,
                    host_ram_gib=host_ram,
                    on_done=lambda ready_mid: station._after_setup_done(ready_mid),
                )
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return
            if path == "/api/setup/cancel":
                station.setup.cancel()
                self._send_json(200, {"ok": True})
                return
            if path == "/api/setup/check":
                mid = str(body.get("model") or station.active_model_id)
                card = station.current_card()
                backend = station.effective_backend(card, model_id=mid)
                host_ram = float(station.gpu_monitor.host.get("ram_total_gib") or 0.0)
                snap = station.setup.check(
                    mid, backend, library=station.library, card=card, host_ram_gib=host_ram,
                )
                self._send_json(200, {"ok": True, "setup": snap})
                return
            if path == "/api/migration/dismiss":
                migrate.dismiss_migration_notice()
                self._send_json(200, {"ok": True})
                return
            if path == "/api/library/scan":
                lib = station.rescan_library()
                self._send_json(200, {"ok": True, "models_count": len(lib.models), "drafters_count": len(lib.drafters)})
                return
            if path == "/api/library/add":
                if not loopback:
                    self._send_json(403, {
                        "ok": False,
                        "error": "loopback_required",
                        "message": "Adding local library paths requires local loopback access",
                    })
                    return
                raw_path = str(body.get("path") or "").strip().strip('"')
                if not raw_path:
                    self._send_json(400, {"ok": False, "error": "Provide a file or folder path"})
                    return
                p = Path(raw_path).expanduser()
                if p.is_file() and p.suffix.lower() == ".gguf":
                    s = str(p.resolve())
                    with _CONFIG_LOCK:
                        added = s not in station.config.custom_models
                        if added:
                            station.config.custom_models.append(s)
                        updated_custom = list(station.config.custom_models)
                    if added:
                        save_settings({"custom_models": updated_custom}, path=station.config.save_path())
                    lib = station.rescan_library()
                    self._send_json(200, {"ok": True, "kind": "file", "path": s, "models_count": len(lib.models)})
                    return
                if p.is_dir():
                    s = str(p.resolve())
                    with _CONFIG_LOCK:
                        added = s not in station.config.scan_dirs
                        if added:
                            station.config.scan_dirs.append(s)
                        updated_scan = list(station.config.scan_dirs)
                    if added:
                        save_settings({"scan_dirs": updated_scan}, path=station.config.save_path())
                    lib = station.rescan_library()
                    self._send_json(200, {"ok": True, "kind": "dir", "path": s, "models_count": len(lib.models)})
                    return
                self._send_json(400, {"ok": False, "error": f"Path not found or not a .gguf / folder: {raw_path}"})
                return
            if path == "/api/engines/update":
                if self.headers.get_content_type() != "application/json":
                    self._send_json(415, {"ok": False, "error": "Expected JSON"})
                    return
                try:
                    if body.get("action") == "cancel":
                        station.engine_updates.cancel.set()
                    elif not station.engine_updates.start(
                        body.get("action"), body.get("engine", ""), enabled=body.get("enabled"),
                        confirmed=body.get("confirmed"),
                    ):
                        self._send_json(409, {"ok": False, "error": "An engine update is in progress"})
                        return
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                self._send_json(202, {"ok": True})
                return
            if path == "/api/update/check":
                station.updates.check_async(manual=True)
                self._send_json(200, {"ok": True, "update": station.updates.snapshot()})
                return
            if path in ("/api/github/connect", "/api/github/disconnect"):
                # This HTTP API is unencrypted, so a token must never cross the network, not even with an API key.
                if not _is_loopback_ip(self.client_address[0] if self.client_address else ""):
                    self._send_json(403, {"ok": False, "error": "The GitHub account can only be changed on this PC."})
                    return
                try:
                    if path == "/api/github/disconnect":
                        snap = station.github.disconnect()
                    else:
                        use_gh = _opt_bool(body, "use_gh", False)
                        token = github_account.gh_cli_token() if use_gh else str(body.get("token") or "")
                        snap = station.github.connect(token)
                        station.updates.check_async(manual=True)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, "github": snap})
                return
            if path == "/api/update/dismiss":
                station.updates.dismiss()
                self._send_json(200, {"ok": True, "update": station.updates.snapshot()})
                return
            if path == "/api/update/cancel":
                station.updates.cancel()
                self._send_json(200, {"ok": True, "update": station.updates.snapshot()})
                return
            if path == "/api/update/install":
                if not loopback:
                    self._send_json(403, {
                        "ok": False,
                        "error": "loopback_required",
                        "message": "Installing updates requires local loopback access",
                    })
                    return
                def _on_ready(staged: Path) -> None:
                    is_win_frozen = os.name == "nt" and bool(getattr(sys, "frozen", False))
                    portable = Path(sys.executable).resolve() if (is_win_frozen and installer.is_portable()) else None
                    if is_win_frozen and not installer.is_portable():
                        install_target = (
                            Path(sys.executable).resolve()
                            if installer.is_onedir()
                            else installer.installed_exe()
                        )
                    else:
                        install_target = None
                    parent_pid = updater.parent_bootloader_pid()
                    LOG.info(
                        "Handing off update to %s (pid=%s, parent_pid=%s, install_target=%s, portable=%s)",
                        staged, os.getpid(), parent_pid, install_target, portable,
                    )
                    updater.spawn_handoff(
                        staged,
                        os.getpid(),
                        sys.argv[1:],
                        portable_target=portable,
                        install_target=install_target,
                        old_parent_pid=parent_pid,
                        station_port=station.config.station_port,
                        old_version=__version__,
                        handoff_log=data_dir() / "update-handoff.log",
                    )
                    # Let the dashboard poller observe status="restarting" before tearing down HTTP.
                    time.sleep(0.05 if station.config.mock else 1.6)
                    if on_quit:
                        on_quit(False)

                res = station.updates.start_install(_on_ready)
                self._send_json(200 if res.get("ok") else 400, res)
                return
            if path == "/api/quit":
                if not loopback:
                    self._send_json(403, {
                        "ok": False,
                        "error": "loopback_required",
                        "message": "Stopping AI Station requires local loopback access",
                    })
                    return
                try:
                    keep = _opt_bool(body, "keep_model", False)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True})
                if on_quit:
                    threading.Thread(target=lambda: on_quit(keep), daemon=True).start()
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    class ReuseServer(ThreadingHTTPServer):
        allow_reuse_address = os.name != "nt"
        daemon_threads = True

        def server_bind(self) -> None:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

    return ReuseServer((station.config.bind_host, station.config.station_port), Handler)


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-station",
        description="AI Station — Unified local AI hub (Qwen4, Qwen3.8, Gemma 4, Inkling 2 Mini & local GGUFs) with hardware-ideal defaults.",
    )
    p.add_argument("--config", help="Path to ai-station.json")
    p.add_argument("--model-pool", type=Path, help="Serve installed GPU models on demand (auto) or use a pool JSON profile")
    p.add_argument("--model", "--preset", "--weights", dest="model", help="Model ID or alias (e.g. qwen4-basalt, qwen38-gittensor, gemma4-31b-q4xl-32g, iq3-dflash2)")
    p.add_argument("--model-file", help="Run a specific local .gguf file directly")
    p.add_argument("--gpu", dest="gpu_match", help="Select a specific GPU by name substring or index (e.g. '5090', '3080 Ti', '6800')")
    p.add_argument("--backend", choices=("auto", "cuda", "vulkan", "rocm"), help="Inference backend for llama.cpp models")
    p.add_argument("--autotune", dest="autotune_mode", choices=("balanced", "max_context", "max_speed", "custom"),
                   help="Hardware auto-tuning goal (balanced, max_context, max_speed, custom)")
    p.add_argument("--apply-autotune", action="store_true",
                   help="Compute & save hardware-tuned settings for this machine and active model, then exit")
    p.add_argument("--context", type=int, dest="context_size", help="Context window tokens (0 = auto fit)")
    p.add_argument("--kv-cache", dest="kv_cache", help="KV cache format (e.g. auto, q8_0/nvfp4, f16/f16, nvfp4/nvfp4, or nvfp4/fp8 for q27)")
    p.add_argument("--slots", type=int, help="Parallel slots (1-8)")
    p.add_argument("--main-first", action="store_true", default=None, help="Prioritize main session & expose subagent alias")
    p.add_argument("--subagent-context", type=int, dest="subagent_context", help="Subagent context token limit (0 = auto, or 32768-262144)")
    p.add_argument("--vision", action="store_true", default=None, help="Enable multimodal vision projector")
    p.add_argument("--no-spec", action="store_true", help="Disable speculative decoding")
    p.add_argument("--spec", choices=("dspine", "dflash2", "none"), dest="q27_spec", help="Qwen3.8 (q27) speculative drafter")
    p.add_argument("--effort", choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"), dest="reasoning_effort",
                   help="Inkling 2 Mini reasoning effort level")
    p.add_argument("--draft-tokens", type=int, dest="draft_tokens", help="Speculative draft tokens (0 = preset default, 1-16)")
    p.add_argument("--draft-sampling", choices=("probabilistic", "greedy"), dest="draft_sampling", help="Speculative draft sampling mode")
    p.add_argument("--ram-cache-gib", type=int, dest="ram_cache_gib", help="Host-RAM prompt prefix cache in GiB (0-128)")
    p.add_argument("--no-fit-context", action="store_true", help="Do not shrink context automatically when VRAM is tight")
    p.add_argument("--second-gpu", action="store_true", default=None, help="Allow 2nd GPU peer offload (Basalt) or layer split (Gemma 4)")
    p.add_argument("--idle-unload", type=int, dest="idle_unload_minutes", help="Unload llama.cpp weights after N idle minutes")
    p.add_argument("--qwen4-profile", choices=("coding", "coding-ram", "coding-agents", "throughput"))
    p.add_argument("--basalt-memory", choices=("auto", "ram", "ssd"))
    p.add_argument("--basalt-loop", choices=("off", "t2", "t3", "t3_cd"))
    p.add_argument("--basalt-kv", choices=BASALT_KV_MODES)
    p.add_argument("--basalt-drafter", choices=BASALT_DRAFTER_MODES,
                   help="Basalt speculative drafter (auto = DFlash-2, or mtp for Dec-7 MTP)")
    p.add_argument("--basalt-conversation-cache", type=int, dest="basalt_conversation_cache_gib", metavar="GIB",
                   help="RAM for parked Basalt conversations in GiB (-1 auto, 0 off)")
    p.add_argument("--basalt-route-tail-skip", type=int, choices=(0, 7, 6), dest="basalt_route_tail_skip",
                   help="Opt-in GLM-5 MoE routing boost (0 = exact default, 7 = fast, 6 = turbo)")
    p.add_argument("--basalt-route-prior", type=float, dest="basalt_route_prior", metavar="LAMBDA",
                   help="Opt-in GLM-5 router logit bias toward GPU-held experts (0 = exact default, e.g. 0.05)")
    p.add_argument("--glimmer-kv", choices=GLIMMER_KV_MODES, help="Strata Muse Glimmer global KV cache format")
    p.add_argument("--strata-kv", choices=("auto", "int8", "k8v4", "q4_0", "fp16", "fp8"),
                   help="Strata Qwen4 KV cache dtype (auto steps int8 -> k8v4 -> q4_0; fp8 CUDA-only)")
    p.add_argument("--strata-ple", choices=("auto", "q4", "q8"),
                   help="Strata Qwen4 per-layer embedding table (auto reuses on-disk table or picks from RAM)")
    p.add_argument("--strata-ple-io", choices=("auto", "mmap", "ram", "direct"),
                   help="Strata Qwen4 PLE I/O mode (auto uses mmap on RDNA 4 with ample RAM to avoid SSD fallback)")
    p.add_argument("--strata-loop", choices=("off", "t2"),
                   help="Strata Looped-Qwen4 depth (t2 adds 2nd recurrent pass, disables MTP & caps 1 slot)")
    p.add_argument("--strata-drafting", choices=("auto", "mtp", "dflash2", "off"),
                   help="Strata drafter (Qwen4 supports MTP, Glimmer selects DFlash-2 when it fits)")
    p.add_argument("--strata-vram-reserve-mib", type=int, dest="strata_vram_reserve_mib", metavar="MIB",
                   help="VRAM headroom left free for desktop/OS in MiB (-1 auto, 0-8192)")
    p.add_argument("--storage-dir", "--location", dest="storage_dir", help="Root folder for AI Station engines & models")
    p.add_argument("--models-dir", "--model-base", dest="models_dir", help="Folder for downloaded model weights")
    p.add_argument("--llama-bin", dest="llama_server_bin", help="Explicit path to llama-server executable")
    p.add_argument("--extra-args", dest="extra_args", help="Additional engine CLI arguments")
    p.add_argument("--extra-env", dest="extra_env", help="Additional engine environment variables (KEY=VAL ...)")
    p.add_argument("--agents", help="Comma-separated coding agents to sync (t3code,opencode,pi,deepseek,copilot)")
    p.add_argument("--no-register-clients", action="store_true", help="Do not modify any coding agent config files")
    p.add_argument("--no-autostart", action="store_true", help="Do not auto-start the model on launch")
    p.add_argument("--lan", action="store_true", default=None, help="Listen on 0.0.0.0 for LAN access")
    p.add_argument("--api-host", help="Bind address for API server (default 127.0.0.1)")
    p.add_argument("--api-port", type=int, help="API server port (default 8003)")
    p.add_argument("--station-port", type=int, help="Dashboard port (default 8013)")
    p.add_argument("--api-key", help="Require Bearer API key")
    p.add_argument("--no-window", "--no-browser", dest="no_window", action="store_true", help="Do not launch desktop browser window")
    p.add_argument("--console", action="store_true", help="Stream live engine logs to stdout while running")
    p.add_argument("--keep", action="store_true", help="Keep inference server running when window closes")
    p.add_argument("--migrate-from", choices=("auto", "qwen-station", "inkling-station", "none"), default="",
                   help="Migrate settings & agents from Qwen Station / Inkling Station on startup")
    p.add_argument("--migrate-config", default="", help="Explicit path to legacy qwen-station.json or inkling-station.json")
    p.add_argument("--mock", action="store_true", help="Run with simulated multi-GPU hardware & instant model switching")
    p.add_argument("--check", action="store_true", help="Inspect hardware, ideal default, sibling reuse, and exit")
    p.add_argument("--dry-run", action="store_true", help="Print the exact resolved plan & launch command and exit")
    p.add_argument("--scan", action="store_true", help="Scan all local GGUF folders and print discovered models")
    p.add_argument("--list-models", "--list-presets", dest="list_models", action="store_true", help="List all models ranked for this machine")
    p.add_argument("--setup", action="store_true", help="Download missing engine & weights for the selected model and exit")
    p.add_argument("--uninstall", action="store_true", help="Remove installed AI Station app shortcuts")
    p.add_argument("--version", action="version", version=f"AI Station {__version__}")
    return p


def _print_check(station: Station) -> int:
    host = station.gpu_monitor.host
    rec = station.recommendation()
    items = station.get_catalog(force=True)
    installed = [i for i in items if i["installed"]]
    reused = [i for i in installed if i["reused_from"]]

    print(f"=== AI Station {__version__} · Hardware & Asset Check ===")
    print(f"Host RAM:   {host['ram_total_gib']:.1f} GiB total ({host['ram_avail_gib']:.1f} GiB free) · {host['cpu_cores']} CPU threads")
    print("GPUs:")
    for g in station.gpu_monitor.all_gpus:
        mark = "*" if g.get("selected") else " "
        tot = (g.get("mem_total") or 0) / 1024.0
        free = (g.get("mem_free") or 0) / 1024.0
        bw = " [Blackwell]" if g.get("blackwell") else ""
        print(f"  {mark} [{g['index']}] {g['name']}{bw} — {tot:.1f} GiB total, {free:.1f} GiB free ({g['backend']}) -> ideal: {g['recommended_model']}")
    print(f"\nIdeal Default for this machine: {rec['model_id']} ({rec['model_title']})")
    print(f"  Reason: {rec['reason']}")
    print("  Best per family:")
    for fam, mid in rec["family_picks"].items():
        print(f"    - {fam:8s}: {mid or 'not suited for this GPU'}")

    mid = station.active_model_id
    preview = station.preview_plan({"model": mid})
    print(f"\nActive Model: {mid}")
    print(f"  Plan:       {preview['summary']}")
    tuned = station.preview_autotune(model_id=mid)
    if tuned.get("ok"):
        print(f"  Auto-Tune:  {tuned['mode_label']} -> {tuned['summary']}")
        for r in tuned.get("reasons") or []:
            print(f"    * {r}")
    inst = preview["install"]
    reuse_txt = f" (reused from {', '.join(inst['reused_from'])})" if inst["reused_from"] else ""
    inst_status = "READY" if inst["ready"] else f"needs {inst['missing_gb']:.1f} GB download"
    print(f"  Installed:  {inst_status}{reuse_txt}")
    print(f"\nCatalog: {len(items)} models ({len(catalog.MODELS)} curated + {len(station.library.models)} local)")
    print(f"Ready on disk right now: {len(installed)} models ({len(reused)} reused in-place from sibling stations / local library)")
    for i in installed[:12]:
        src = f" [{', '.join(i['reused_from'])}]" if i["reused_from"] else ""
        print(f"  + {i['id']:28s} ({i['family_label']:9s}) {i['title']}{src}")
    if len(installed) > 12:
        print(f"  ... and {len(installed) - 12} more")
    return 0


def _print_list_models(station: Station) -> int:
    rec = station.recommendation()
    items = station.get_catalog(force=True)
    print(f"AI Station Catalog for {rec['gpu_summary']} ({rec['ram_summary']})")
    print(f"Ideal Default: {rec['model_id']}\n")
    for fam in catalog.FAMILY_ORDER:
        fam_items = [i for i in items if i["source_family"] == fam or (fam != "local" and i["family"] == fam and not i["is_local"])]
        if not fam_items:
            continue
        print(f"--- {catalog.FAMILIES[fam]['label']} ({len(fam_items)}) ---")
        for i in fam_items:
            tags = []
            if i["is_default"]:
                tags.append("IDEAL DEFAULT")
            elif i["is_family_pick"]:
                tags.append("FAMILY PICK")
            if i["ready"]:
                tags.append("READY")
            elif i["installed"]:
                tags.append("WEIGHTS ON DISK")
            if not i["fits_gpu"]:
                tags.append("TOO LARGE")
            tag_s = f" [{', '.join(tags)}]" if tags else ""
            ctx_k = f"{i['context_fit_gpu'] // 1024}K" if i["context_fit_gpu"] < 1_000_000 else "1M"
            print(f"  {i['id']:28s} {i['title']:36s} {i['vram_gib']:4.1f}G  {ctx_k:>5s}{tag_s}")
        print()
    return 0


def _print_dry_run(station: Station) -> int:
    mid = station.active_model_id
    model_cfg = station.config.for_model(mid)
    card, rows = station.planning_cards()
    sec_min = vram.minimum_second_gpu_free_mib(mid)
    sec = hardware.second_card(rows, card, min_free_mib=sec_min) if model_cfg.second_gpu else None
    backend = station.effective_backend(card, model_id=mid)
    host = station.gpu_monitor.host
    launch = sup_mod.build_launch_spec(
        model_cfg, mid, backend, card,
        second_card=sec,
        host_ram_gib=float(host.get("ram_total_gib") or 0.0),
        avail_ram_gib=float(host.get("ram_avail_gib") or 0.0),
        library=station.library,
    )
    print(f"=== Dry-Run: {mid} ===")
    if launch.get("plan"):
        print("Plan:", vram.describe_plan(launch["plan"]))
        for n in launch["plan"].get("notes") or []:
            print("  Note:", n)
        for w in launch["plan"].get("warnings") or []:
            print("  Warning:", w)
    if not launch.get("ok"):
        print("Status: NOT READY —", launch.get("error"))
        return 1
    print("Engine:", launch["engine_label"])
    print("API Model ID:", launch["api_model_id"])
    print("Command:")
    print(" ", " ".join(f'"{a}"' if " " in a else a for a in launch["cmd"]))
    if launch.get("run_config"):
        rc = launch["run_config"]
        print("Strata Engine Args:", " ".join(rc.get("args") or []))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Self-install Linux AppImage into ~/.local/share/ai-station/app on first run (unless --version/--help/--uninstall)
    if os.name != "nt" and not any(a in raw_argv for a in ("--version", "-h", "--help", "--uninstall")):
        error = installer.linux_handover(raw_argv)
        if error:
            print(f"AI Station installation failed: {error}. Retry by running the AppImage again.", file=sys.stderr)
            return 1

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.uninstall:
        installer.uninstall_app()
        print("Removed AI Station installation entries (engines and models kept).")
        return 0

    overrides: dict = {}
    for k in (
        "model", "gpu_match", "backend", "autotune_mode", "context_size", "kv_cache", "slots",
        "main_first", "subagent_context", "vision", "second_gpu", "idle_unload_minutes",
        "q27_spec", "reasoning_effort", "draft_tokens", "draft_sampling", "ram_cache_gib",
        "qwen4_profile", "basalt_memory", "basalt_loop", "basalt_kv", "basalt_drafter", "basalt_conversation_cache_gib",
        "basalt_route_tail_skip", "basalt_route_prior",
        "glimmer_kv", "strata_kv", "strata_ple", "strata_ple_io", "strata_loop", "strata_drafting", "strata_vram_reserve_mib",
        "storage_dir", "models_dir", "llama_server_bin", "extra_args", "extra_env",
        "lan", "api_host",
        "api_port", "station_port", "api_key",
    ):
        val = getattr(args, k, None)
        if val is not None:
            overrides[k] = val
    # Map QwenStation-style --kv-cache nvfp4|fp8 to q27_kv so CLI invocations keep working cleanly.
    if overrides.get("kv_cache") in ("nvfp4", "fp8"):
        overrides["q27_kv"] = overrides.pop("kv_cache")
    if overrides.get("q27_spec") == "none":
        overrides["spec_enabled"] = False
    if args.no_spec:
        overrides["spec_enabled"] = False
    if args.no_fit_context:
        overrides["fit_context"] = False
    if args.no_autostart:
        overrides["autostart"] = False
    if args.no_register_clients:
        overrides["register_clients"] = False
    if args.agents is not None:
        raw_ag = [a.strip() for a in str(args.agents).replace(",", " ").split() if a.strip()]
        overrides["agents"] = raw_ag
    if args.no_window:
        overrides["open_window"] = False
    if args.keep:
        overrides["close_action"] = "keep"
    if args.mock:
        overrides["mock"] = True
    if args.api_host is not None and not args.lan:
        host = str(args.api_host).strip() or LOCAL_HOST
        overrides["api_host"] = host
        overrides["lan"] = host != LOCAL_HOST
    elif args.lan and not args.api_host:
        overrides["api_host"] = ANY_HOST

    cli_only = bool(args.scan or args.check or args.list_models or args.dry_run or args.setup or args.apply_autotune)
    if not cli_only:
        logging.basicConfig(
            filename=str(data_dir() / "station.log"),
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
        )

    # Automatic one-time migration from Qwen Station / Inkling Station (before loading ai-station.json).
    env_mig_from = os.environ.pop("AIS_MIGRATE_FROM", "").strip()
    env_mig_cfg = os.environ.pop("AIS_MIGRATE_CONFIG", "").strip()
    mig_from = args.migrate_from or env_mig_from
    mig_cfg = args.migrate_config or env_mig_cfg
    if not args.mock and not args.config and mig_from != "none":
        try:
            mig_res = migrate.run_migration(
                explicit_source=(mig_from if mig_from not in ("", "auto") else None),
                explicit_config=(mig_cfg or None),
            )
            if mig_res.get("migrated"):
                print(
                    f"Migrated settings & assets from {', '.join(mig_res.get('source_labels') or [])} "
                    f"-> AI Station (active model: {mig_res.get('active_model')})",
                    flush=True,
                )
        except Exception as exc:
            LOG.warning("Legacy station migration skipped due to error: %s", exc)

    model_path = None
    if args.model_file:
        model_path = Path(args.model_file).expanduser().resolve()
        if not model_path.is_file():
            print(f"Error: model file not found: {model_path}", file=sys.stderr)
            return 2
        meta = gguf_meta.inspect_gguf(model_path)
        if not meta:
            print(f"Error: cannot read model metadata: {model_path}", file=sys.stderr)
            return 2
        overrides["model"] = meta["id"]

    config = load_config(args.config, overrides=overrides)
    if model_path and str(model_path) not in config.custom_models:
        config.custom_models.append(str(model_path))

    if args.model_pool:
        from .model_pool import serve

        if cli_only or config.mock:
            parser.error("--model-pool cannot be combined with diagnostic, setup or mock modes")
        try:
            return serve(config, args.model_pool)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))

    station = Station(config)

    if args.scan:
        lib = station.rescan_library()
        print(f"Scanned {len(config.all_scan_dirs())} directories:")
        for d in config.all_scan_dirs():
            print(f"  - {d}")
        print(f"\nFound {len(lib.models)} models, {len(lib.drafters)} drafters, {len(lib.mmprojs)} mmprojs:")
        for m in lib.models:
            print(f"  {m['id']:32s} {m['gb']:5.1f} GB  [{m['architecture']}]  {m['path']}")
        return 0

    if args.apply_autotune:
        res = station.apply_autotune(model_id=station.active_model_id, mode=config.autotune_mode, persist=True, restart=False)
        if not res.get("ok"):
            print("Auto-Tune failed:", res.get("error"), file=sys.stderr)
            return 1
        print(f"=== Hardware Auto-Tune Applied ({res['mode_label']}) ===")
        print(f"Target PC:  {res['machine']['gpu']} ({res['machine']['vram_free_gib']:.1f}/{res['machine']['vram_total_gib']:.1f} GiB free VRAM, {res['machine']['ram_total_gib']:.0f} GiB RAM)")
        print(f"Model:      {res['model_id']}")
        print(f"Plan:       {res['summary']}")
        for r in res.get("reasons") or []:
            print(f"  - {r}")
        return 0

    if args.check:
        return _print_check(station)

    if args.list_models:
        return _print_list_models(station)

    if args.dry_run:
        return _print_dry_run(station)

    if args.setup:
        mid = station.active_model_id
        card = station.current_card()
        backend = station.effective_backend(card)
        host_ram = float(station.gpu_monitor.host.get("ram_total_gib") or 0.0)
        print(f"Provisioning {mid} (backend: {backend}) ...")
        res = provision.provision_model(
            config, mid, backend, library=station.library,
            card=card, host_ram_gib=host_ram,
            log_cb=lambda line: print(" ", line),
        )
        print("Done:" if res["ready"] else "Incomplete:", res)
        return 0 if res["ready"] else 1

    # Interactive server mode
    url = f"http://{LOCAL_HOST}:{config.station_port}"
    updated_from = os.environ.pop("AIS_UPDATED_FROM", "").strip()
    # Single-instance check: if AI Station is already running on station_port, just open its dashboard.
    existing_ping = _http_get_json(f"{url}/api/ping", timeout=1.0)
    if updated_from and isinstance(existing_ping, dict) and existing_ping.get("app") == "ai-station":
        if str(existing_ping.get("version") or "") == updated_from and updated_from != __version__:
            LOG.info("Waiting for previous AI Station v%s on port %s to finish exiting...", updated_from, config.station_port)
            wait_end = time.monotonic() + 20.0
            while time.monotonic() < wait_end:
                time.sleep(0.3)
                existing_ping = _http_get_json(f"{url}/api/ping", timeout=0.8)
                if not (isinstance(existing_ping, dict) and existing_ping.get("app") == "ai-station"):
                    break
    if isinstance(existing_ping, dict) and existing_ping.get("app") == "ai-station":
        if config.open_window:
            launch_dashboard_window(url)
        return 0

    # Clean up old staged installers and any legacy migration artifacts only after confirming we are the primary instance.
    updater.cleanup_old_updates()
    installer.cleanup_migration_artifacts()

    if not config.mock:
        if installer.install_needed():
            try:
                installed = installer.install_app()
                LOG.info("Installed AI Station to %s", installed)
            except Exception as exc:
                LOG.warning("Self-install skipped: %s", exc)
        elif installer.registration_needed():
            try:
                registered = installer.register_app(installer.installed_exe())
                LOG.info("Updated AI Station registration (%s) for %s", __version__, registered)
            except Exception as exc:
                LOG.warning("Registration refresh skipped: %s", exc)

    shutdown_ev = threading.Event()
    keep_on_exit = {"value": config.close_action == "keep"}

    def request_quit(keep: bool = False) -> None:
        keep_on_exit["value"] = keep
        shutdown_ev.set()

    httpd = None
    bind_deadline = time.monotonic() + (10.0 if updated_from else 0.0)
    while True:
        try:
            httpd = make_http_server(station, on_quit=request_quit)
            break
        except OSError:
            if time.monotonic() >= bind_deadline:
                raise
            time.sleep(0.25)

    def _sig_handler(_signum, _frame) -> None:
        shutdown_ev.set()

    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig_handler)

    station.start_background(auto_start_model=not args.no_autostart)
    server_thread = threading.Thread(target=httpd.serve_forever, name="http-server", daemon=True)
    server_thread.start()
    lan_note = f"  (LAN bind: {config.bind_host})" if config.shared else ""
    print(f"AI Station {__version__} dashboard: {url}  (API: {config.api_base_url}){lan_note}", flush=True)

    if args.console:
        def _console_stream() -> None:
            seen = 0
            while not shutdown_ev.wait(0.8):
                lines = list(station.supervisor.log)
                if len(lines) < seen:
                    seen = 0
                for line in lines[seen:]:
                    print(line, flush=True)
                seen = len(lines)
        threading.Thread(target=_console_stream, name="console-log", daemon=True).start()

    if config.open_window:
        reconnected = False
        if updated_from:
            # Give an already-open dashboard window a moment to reconnect and reload in-place
            # so auto-update does not pop up a duplicate browser window.
            reconnect_end = time.monotonic() + 3.0
            while time.monotonic() < reconnect_end:
                if station.last_poll > 0.0:
                    reconnected = True
                    break
                time.sleep(0.15)
        if reconnected:
            station.window_opened_at = time.time()
            station.browser_tracked = False
            LOG.info("Existing dashboard window reconnected after update (%s -> %s).", updated_from, __version__)
        else:
            station.open_window(url)

    try:
        last_tick = time.time()
        while not shutdown_ev.is_set():
            now = time.time()
            if now - last_tick > 15.0:
                station.note_wake(45.0)
            last_tick = now
            if (
                config.open_window
                and config.close_action == "stop"
                and not station.updates.is_busy()
                and not station.engine_updates.busy
                and station.window_gone()
            ):
                LOG.info("Dashboard window closed; stopping AI Station.")
                break
            shutdown_ev.wait(0.5)
    finally:
        httpd.shutdown()
        httpd.server_close()
        station.shutdown(keep_model=keep_on_exit["value"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
