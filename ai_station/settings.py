"""Settings validation, key classification (instant vs model-restart), and local IPv4 discovery."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

from . import catalog
from .config import (
    AGENT_IDS,
    ANY_HOST,
    AUTOTUNE_MODES,
    BASALT_DRAFTER_MODES,
    BASALT_KV_MODES,
    BASALT_LOOP_MODES,
    BASALT_MEMORY_MODES,
    BASALT_TAIL_SKIP_MODES,
    GEMMA_SPEC_MODES,
    GLIMMER_KV_MODES,
    KV_CACHE_CHOICES,
    LOCAL_HOST,
    PER_MODEL_KEYS,
    Q27_KV_TYPES,
    Q27_SPEC_MODES,
    QWEN4_PROFILES,
    REASONING_MODES,
    STRATA_DRAFTING_MODES,
    STRATA_KV_MODES,
    STRATA_LOOP_MODES,
    STRATA_PLE_IO_MODES,
    STRATA_PLE_MODES,
    TEMPLATE_MODES,
    VALID_BACKENDS,
    VALID_REASONING_EFFORTS,
    VALID_TUNING_PROFILES,
    _CONFIG_LOCK,
    Config,
    per_model_defaults,
    save_settings,
)

MODEL_KEYS: frozenset[str] = frozenset({
    "model", "backend", "gpu_match", "api_host", "api_key", "api_port", "lan",
    "autotune_mode", "context_size", "kv_cache", "slots", "main_first", "subagent_context",
    "vision", "fit_context", "spec_enabled", "ram_cache_gib", "ctx_checkpoints",
    "checkpoint_min_step", "idle_unload_minutes", "second_gpu",
    "qwen4_profile", "basalt_memory", "basalt_loop", "basalt_kv", "basalt_drafter", "basalt_conversation_cache_gib",
    "basalt_route_tail_skip", "basalt_route_prior",
    "glimmer_kv", "strata_kv", "strata_ple", "strata_ple_io", "strata_loop", "strata_drafting", "strata_vram_reserve_mib",
    "q27_spec", "q27_kv",
    "tuning_profile", "reasoning_mode", "reasoning_budget", "chat_template_mode",
    "temp", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "dry_multiplier",
    "gemma_spec_mode", "drafter_override",
    "reasoning_effort", "draft_tokens", "draft_sampling",
    "extra_args", "extra_env",
})

STORAGE_KEYS: frozenset[str] = frozenset({
    "storage_dir", "models_dir", "llama_server_bin", "scan_dirs", "custom_models",
})

APP_KEYS: frozenset[str] = frozenset({
    "autostart", "close_action", "open_window", "check_updates", "update_channel",
    "register_clients", "agents", "station_port",
    "pool_ram_gib", "pool_reserve_mib",
})

ALL_EDITABLE_KEYS: frozenset[str] = MODEL_KEYS | STORAGE_KEYS | APP_KEYS

_INT_FIELDS = frozenset({
    "api_port", "station_port", "context_size", "slots", "subagent_context",
    "ram_cache_gib", "pool_ram_gib", "pool_reserve_mib", "ctx_checkpoints", "checkpoint_min_step", "idle_unload_minutes",
    "reasoning_budget", "top_k", "draft_tokens", "basalt_conversation_cache_gib", "basalt_route_tail_skip",
    "strata_vram_reserve_mib",
})
_FLOAT_FIELDS = frozenset({
    "temp", "top_p", "min_p", "repeat_penalty", "presence_penalty", "dry_multiplier",
    "basalt_route_prior",
})
_BOOL_FIELDS = frozenset({
    "lan", "autostart", "open_window", "check_updates", "register_clients",
    "main_first", "vision", "fit_context", "spec_enabled", "second_gpu",
})
_LIST_FIELDS = frozenset({"agents", "scan_dirs", "custom_models"})


NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_addr_lock = threading.Lock()
_addr_cache: tuple[float, list[dict]] = (0.0, [])
_addr_refreshing = False


def primary_address() -> str:
    """Outbound IPv4 address without sending any network packet."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            ip = s.getsockname()[0]
            if ip and not ip.startswith(("127.", "0.")):
                return ip
    except OSError:
        pass
    return ""


def _usable_ipv4(ip: str) -> bool:
    return bool(ip) and not ip.startswith(("127.", "169.254.", "0."))


def _quick_addresses() -> list[dict]:
    found: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if _usable_ipv4(ip):
                found.add(ip)
    except OSError:
        pass
    return [{"address": ip, "name": ""} for ip in sorted(found)]


def _windows_addresses() -> list[dict]:
    script = (
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
        "Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.AddressState -eq 'Preferred' } | "
        "ForEach-Object { [pscustomobject]@{ address = $_.IPAddress; name = $_.InterfaceAlias } } | "
        "ConvertTo-Json -Compress"
    )
    res = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15, creationflags=NO_WINDOW,
    )
    loaded = json.loads(res.stdout) if res.stdout.strip() else []
    return loaded if isinstance(loaded, list) else [loaded]


def _linux_addresses() -> list[dict]:
    tool = shutil.which("ip")
    if not tool:
        return []
    res = subprocess.run(
        [tool, "-4", "-o", "addr", "show"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
    )
    return [{"address": addr, "name": name} for name, addr in re.findall(r"^\d+:\s+(\S+)\s+inet\s+([\d.]+)/", res.stdout, re.M)]


def _ordered_addresses(found: list[dict]) -> list[dict]:
    primary = primary_address()
    seen: set[str] = set()
    rows: list[dict] = []
    for row in found:
        if not isinstance(row, dict):
            continue
        ip = str(row.get("address") or "").strip()
        if not _usable_ipv4(ip) or ip in seen:
            continue
        seen.add(ip)
        rows.append({"address": ip, "name": str(row.get("name") or "").strip()})
    if primary and primary not in seen:
        rows.append({"address": primary, "name": ""})
    rows.sort(key=lambda r: r["address"] != primary)
    return rows


def refresh_addresses() -> list[dict]:
    global _addr_cache
    try:
        found = _windows_addresses() if os.name == "nt" else _linux_addresses()
    except (OSError, subprocess.TimeoutExpired, ValueError):
        found = []
    rows = _ordered_addresses(found or _quick_addresses())
    with _addr_lock:
        _addr_cache = (time.time(), rows)
    return list(rows)


def local_addresses(max_age: float = 45.0) -> list[dict]:
    """Return local IPv4 addresses with interface names, refreshing asynchronously on Windows."""
    global _addr_refreshing
    with _addr_lock:
        age, rows = time.time() - _addr_cache[0], list(_addr_cache[1])
        stale = (not rows or age > max_age) and not _addr_refreshing
        if stale and os.name == "nt":
            _addr_refreshing = True
    if stale and os.name != "nt":
        return refresh_addresses()
    if stale:
        def _work() -> None:
            global _addr_refreshing
            try:
                refresh_addresses()
            finally:
                _addr_refreshing = False
        threading.Thread(target=_work, name="net-addrs", daemon=True).start()
    return rows or _ordered_addresses(_quick_addresses())


def network_url(config: Config) -> str:
    """Reachable LAN URL when listening beyond loopback, else ''."""
    if not config.shared:
        return ""
    host = primary_address() if config.bind_host == ANY_HOST else config.bind_host
    if not host:
        host = next(iter(local_ipv4_addresses()), "")
    return f"http://{host}:{config.api_port}/v1" if host else ""


def local_ipv4_addresses() -> list[str]:
    return [row["address"] for row in local_addresses()]


def coerce_patch(raw: dict) -> dict:
    """Coerce and filter an incoming JSON settings dict into typed config values."""
    if not isinstance(raw, dict):
        raise ValueError("Settings payload must be a JSON object")
    patch: dict = {}
    for key, val in raw.items():
        if key not in ALL_EDITABLE_KEYS:
            continue
        if key in _BOOL_FIELDS:
            if not isinstance(val, bool):
                raise ValueError(f"'{key}' must be a boolean")
            patch[key] = val
        elif key in _INT_FIELDS:
            # Reject bools and fractional or non-finite numbers instead of truncating them silently.
            if isinstance(val, bool) or (isinstance(val, float) and not val.is_integer()):
                raise ValueError(f"'{key}' must be an integer")
            try:
                patch[key] = int(val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"'{key}' must be an integer") from exc
        elif key in _FLOAT_FIELDS:
            if isinstance(val, bool):
                raise ValueError(f"'{key}' must be a number")
            try:
                patch[key] = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"'{key}' must be a number") from exc
        elif key in _LIST_FIELDS:
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise ValueError(f"'{key}' must be a list of strings")
            patch[key] = [x.strip() for x in val if x.strip()]
        else:
            if not isinstance(val, str):
                raise ValueError(f"'{key}' must be a string")
            v = val.strip()
            if key == "model" and v:
                v = catalog.resolve_model_id(v)
            patch[key] = v
    if "lan" in patch and "api_host" not in patch:
        patch["api_host"] = ANY_HOST if patch["lan"] else LOCAL_HOST
    elif "api_host" in patch and "lan" not in patch:
        if not patch["api_host"]:
            patch["api_host"] = LOCAL_HOST
        patch["lan"] = patch["api_host"] != LOCAL_HOST
    elif "api_host" in patch and "lan" in patch:
        if not patch["api_host"]:
            patch["api_host"] = ANY_HOST if patch["lan"] else LOCAL_HOST
        else:
            patch["lan"] = patch["api_host"] != LOCAL_HOST
    return patch


def _set_global(config: Config, key: str, value) -> None:
    if key == "model" and value:
        # Resolve against the previous identity before replacing the active mirror.
        config.sync_active_model(value)
    else:
        setattr(config, key, value)


def apply_settings(
    config: Config,
    raw: dict,
    *,
    model_id: str | None = None,
    active_model_id: str | None = None,
    persist: bool = True,
    reset_model: bool = False,
    prepare_rebind: Callable[[Config], AbstractContextManager] | None = None,
) -> dict:
    """Validate and apply global + per-model settings atomically.

    Per-model tuning keys (`PER_MODEL_KEYS`) are stored under `config.model_settings[target_model]`
    so tuning one model never leaks into other models. Truly global keys (API, storage, app, agents)
    remain top-level.
    """
    patch = coerce_patch(raw)
    global_patch = {k: v for k, v in patch.items() if k not in PER_MODEL_KEYS}
    model_patch = {k: v for k, v in patch.items() if k in PER_MODEL_KEYS}

    eff_active = catalog.resolve_model_id(active_model_id or config.model) if (active_model_id or config.model) else ""
    explicit_target = str(model_id or "").strip()
    if explicit_target:
        target_mid = catalog.resolve_model_id(explicit_target)
    elif global_patch.get("model"):
        target_mid = catalog.resolve_model_id(str(global_patch["model"]))
    else:
        target_mid = eff_active

    # 1. Validate global patch atomically before any mutation
    with _CONFIG_LOCK:
        candidate_global = copy.deepcopy(config)
    for k, v in global_patch.items():
        _set_global(candidate_global, k, v)
    candidate_global.validate()

    # 2. Validate per-model patch atomically against target model's effective config
    if target_mid:
        if reset_model:
            defaults = per_model_defaults()
            candidate_model = candidate_global.for_model(target_mid)
            for k, dv in defaults.items():
                setattr(candidate_model, k, dv)
        else:
            candidate_model = candidate_global.for_model(target_mid)
        for k, v in model_patch.items():
            setattr(candidate_model, k, v)
        candidate_model.validate()
    elif model_patch:
        for k, v in model_patch.items():
            setattr(candidate_global, k, v)
        candidate_global.validate()

    # Stage all edits on the validated copy. Keep the shared Config object intact
    # until both the listener and the settings file have accepted the changes.
    live = config
    config = candidate_global
    changed_global = [k for k in global_patch if getattr(live, k) != getattr(config, k)]
    if "model" in changed_global and config.model:
        config.model_explicit = True
        eff_active = catalog.resolve_model_id(config.model)

    # 4. Apply per-model keys strictly to target_mid (or top-level for legacy modelless Config)
    changed_model: list[str] = []
    affects_active = True
    if target_mid:
        affects_active = (not eff_active) or (target_mid == eff_active)
        if reset_model:
            changed_model = config.reset_model_settings(target_mid)
            if model_patch:
                more = config.set_model_overrides(target_mid, model_patch)
                for k in more:
                    if k not in changed_model:
                        changed_model.append(k)
        elif model_patch:
            changed_model = config.set_model_overrides(target_mid, model_patch)
        if affects_active:
            config.sync_active_model(target_mid)
    elif model_patch:
        for k, v in model_patch.items():
            if getattr(live, k) != v:
                changed_model.append(k)

    changed = [*changed_global, *(k for k in changed_model if k not in changed_global)]

    rebind = {"lan", "api_host", "api_port"}.intersection(changed_global)
    with prepare_rebind(config) if prepare_rebind and rebind else nullcontext():
        if persist and (changed or (reset_model and target_mid)):
            to_save: dict = {k: getattr(config, k) for k in changed_global}
            if changed_model or reset_model:
                to_save.update(model_patch)
            save_settings(to_save, path=config.save_path(), model_id=target_mid, reset_model=reset_model)
        with _CONFIG_LOCK:
            for k in changed_global:
                _set_global(live, k, getattr(config, k))
            if "model" in changed_global and config.model:
                live.model_explicit = True
            if target_mid:
                if reset_model or changed_model:
                    if target_mid in config.model_settings:
                        live.model_settings[target_mid] = dict(config.model_settings[target_mid])
                    else:
                        live.reset_model_settings(target_mid)
                if affects_active and ("model" in changed_global or reset_model or changed_model):
                    live.sync_active_model(target_mid)
                elif "model" in changed_global and live.model:
                    live.sync_active_model(live.model)
                elif live.model and target_mid == live.model and (reset_model or changed_model):
                    live.sync_active_model(live.model)
            elif changed_model:
                for k in changed_model:
                    setattr(live, k, getattr(config, k))

    global_model_keys = MODEL_KEYS - PER_MODEL_KEYS
    needs_restart = any(k in global_model_keys for k in changed_global) or (
        bool(changed_model) and affects_active
    )
    needs_rescan = any(k in STORAGE_KEYS for k in changed_global)
    return {
        "ok": True,
        "target_model": target_mid,
        "changed": changed,
        "changed_model": changed_model,
        "needs_restart": needs_restart,
        "needs_rescan": needs_rescan,
    }


def export_settings(
    config: Config,
    *,
    active_model_id: str | None = None,
    model_id: str | None = None,
) -> dict:
    """Return UI-safe settings payload (active effective values + per-model map + valid choices)."""
    with _CONFIG_LOCK:
        focus_raw = str(model_id or active_model_id or config.model or "").strip()
        focus = catalog.resolve_model_id(focus_raw) if focus_raw else ""
        resolved = config.for_model(focus) if focus else copy.copy(config)
        values = {k: getattr(resolved, k) for k in sorted(ALL_EDITABLE_KEYS)}
        model_settings = {mid: dict(entry) for mid, entry in config.model_settings.items() if entry}
        net_url = network_url(resolved)
    return {
        "values": values,
        "defaults": per_model_defaults(),
        "per_model_keys": sorted(PER_MODEL_KEYS),
        "model_settings": model_settings,
        "choices": {
            "backends": list(VALID_BACKENDS),
            "autotune_modes": list(AUTOTUNE_MODES),
            "kv_cache": list(KV_CACHE_CHOICES),
            "qwen4_profiles": list(QWEN4_PROFILES),
            "basalt_memory": list(BASALT_MEMORY_MODES),
            "basalt_loop": list(BASALT_LOOP_MODES),
            "basalt_kv": list(BASALT_KV_MODES),
            "basalt_drafter": list(BASALT_DRAFTER_MODES),
            "basalt_route_tail_skip": list(BASALT_TAIL_SKIP_MODES),
            "strata_kv": list(STRATA_KV_MODES),
            "glimmer_kv": list(GLIMMER_KV_MODES),
            "strata_ple": list(STRATA_PLE_MODES),
            "strata_ple_io": list(STRATA_PLE_IO_MODES),
            "strata_loop": list(STRATA_LOOP_MODES),
            "strata_drafting": list(STRATA_DRAFTING_MODES),
            "q27_spec": list(Q27_SPEC_MODES),
            "q27_kv": list(Q27_KV_TYPES),
            "tuning_profiles": list(VALID_TUNING_PROFILES),
            "reasoning_modes": list(REASONING_MODES),
            "template_modes": list(TEMPLATE_MODES),
            "gemma_spec_modes": list(GEMMA_SPEC_MODES),
            "reasoning_efforts": list(VALID_REASONING_EFFORTS),
            "agents": list(AGENT_IDS),
            "local_ips": local_ipv4_addresses(),
            "local_addresses": local_addresses(),
        },
        "network_url": net_url,
    }
