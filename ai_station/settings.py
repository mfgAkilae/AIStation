"""Settings validation, key classification (instant vs model-restart), and local IPv4 discovery."""

from __future__ import annotations

import copy
import socket

from . import catalog
from .config import (
    AGENT_IDS,
    ANY_HOST,
    AUTOTUNE_MODES,
    BASALT_KV_MODES,
    BASALT_LOOP_MODES,
    BASALT_MEMORY_MODES,
    GEMMA_SPEC_MODES,
    KV_CACHE_CHOICES,
    LOCAL_HOST,
    Q27_KV_TYPES,
    Q27_SPEC_MODES,
    QWEN4_PROFILES,
    REASONING_MODES,
    STRATA_KV_MODES,
    STRATA_LOOP_MODES,
    STRATA_PLE_MODES,
    TEMPLATE_MODES,
    VALID_BACKENDS,
    VALID_REASONING_EFFORTS,
    VALID_TUNING_PROFILES,
    Config,
    save_settings,
)

MODEL_KEYS: frozenset[str] = frozenset({
    "model", "backend", "gpu_match", "api_host", "api_key", "api_port", "lan",
    "autotune_mode", "context_size", "kv_cache", "slots", "main_first", "subagent_context",
    "vision", "fit_context", "spec_enabled", "ram_cache_gib", "ctx_checkpoints",
    "checkpoint_min_step", "idle_unload_minutes", "second_gpu",
    "qwen4_profile", "basalt_memory", "basalt_loop", "basalt_kv", "basalt_conversation_cache_gib",
    "strata_kv", "strata_ple", "strata_loop", "strata_vram_reserve_mib",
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
    "autostart", "close_action", "open_window", "check_updates",
    "register_clients", "agents", "station_port",
})

ALL_EDITABLE_KEYS: frozenset[str] = MODEL_KEYS | STORAGE_KEYS | APP_KEYS

_INT_FIELDS = frozenset({
    "api_port", "station_port", "context_size", "slots", "subagent_context",
    "ram_cache_gib", "ctx_checkpoints", "checkpoint_min_step", "idle_unload_minutes",
    "reasoning_budget", "top_k", "draft_tokens", "basalt_conversation_cache_gib", "strata_vram_reserve_mib",
})
_FLOAT_FIELDS = frozenset({
    "temp", "top_p", "min_p", "repeat_penalty", "presence_penalty", "dry_multiplier",
})
_BOOL_FIELDS = frozenset({
    "lan", "autostart", "open_window", "check_updates", "register_clients",
    "main_first", "vision", "fit_context", "spec_enabled", "second_gpu",
})
_LIST_FIELDS = frozenset({"agents", "scan_dirs", "custom_models"})


def local_ipv4_addresses() -> list[str]:
    ips: list[str] = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("1.1.1.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.insert(0, ip)
    except OSError:
        pass
    return ips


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
    return patch


def apply_settings(config: Config, raw: dict, *, persist: bool = True) -> dict:
    """Validate and apply settings atomically; returns changed keys and whether model restart is needed."""
    patch = coerce_patch(raw)
    candidate = copy.deepcopy(config)
    for k, v in patch.items():
        setattr(candidate, k, v)
    candidate.validate()

    changed: list[str] = []
    for k, v in patch.items():
        if getattr(config, k) != v:
            setattr(config, k, v)
            changed.append(k)
    if "model" in changed and config.model:
        config.model_explicit = True

    if persist and changed:
        to_save = {k: getattr(config, k) for k in changed}
        save_settings(to_save, path=config.save_path())

    needs_restart = any(k in MODEL_KEYS for k in changed)
    needs_rescan = any(k in STORAGE_KEYS for k in changed)
    return {
        "ok": True,
        "changed": changed,
        "needs_restart": needs_restart,
        "needs_rescan": needs_rescan,
    }


def export_settings(config: Config) -> dict:
    """Return UI-safe settings payload plus valid option lists."""
    return {
        "values": {k: getattr(config, k) for k in sorted(ALL_EDITABLE_KEYS)},
        "choices": {
            "backends": list(VALID_BACKENDS),
            "autotune_modes": list(AUTOTUNE_MODES),
            "kv_cache": list(KV_CACHE_CHOICES),
            "qwen4_profiles": list(QWEN4_PROFILES),
            "basalt_memory": list(BASALT_MEMORY_MODES),
            "basalt_loop": list(BASALT_LOOP_MODES),
            "basalt_kv": list(BASALT_KV_MODES),
            "strata_kv": list(STRATA_KV_MODES),
            "strata_ple": list(STRATA_PLE_MODES),
            "strata_loop": list(STRATA_LOOP_MODES),
            "q27_spec": list(Q27_SPEC_MODES),
            "q27_kv": list(Q27_KV_TYPES),
            "tuning_profiles": list(VALID_TUNING_PROFILES),
            "reasoning_modes": list(REASONING_MODES),
            "template_modes": list(TEMPLATE_MODES),
            "gemma_spec_modes": list(GEMMA_SPEC_MODES),
            "reasoning_efforts": list(VALID_REASONING_EFFORTS),
            "agents": list(AGENT_IDS),
            "local_ips": local_ipv4_addresses(),
        },
    }
