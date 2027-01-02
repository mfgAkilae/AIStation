"""One-time, non-destructive migration from Qwen Station and Inkling Station into AI Station.

Imports active model, per-model tuning, API/LAN/key settings, coding agent opt-ins, and custom
storage folders into `ai-station.json`, migrates legacy coding agent provider entries cleanly
(with dated backups), and removes stale legacy app shortcuts/install entries while leaving all
downloaded models, engines, and legacy JSON configs 100% intact for zero-copy reuse.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from . import catalog, clients, installer
from .config import (
    AGENT_IDS,
    ANY_HOST,
    API_KEY_PATTERN,
    BASALT_LOOP_MODES,
    BASALT_MEMORY_MODES,
    CONFIG_NAME,
    DRAFT_SAMPLING_MODES,
    KV_CACHE_CHOICES,
    LOCAL_HOST,
    MAX_DRAFT_TOKENS,
    MAX_RAM_CACHE_GIB,
    MAX_SLOTS,
    MAX_SUBAGENT_CONTEXT,
    MIN_FIT_CONTEXT,
    MIN_SUBAGENT_CONTEXT,
    NATIVE_MAX_CONTEXT,
    Q27_KV_TYPES,
    Q27_SPEC_MODES,
    QWEN4_PROFILES,
    VALID_BACKENDS,
    VALID_REASONING_EFFORTS,
    Config,
    app_dir,
    data_dir,
    save_settings,
    settings_path,
)

LOG = logging.getLogger("ai-station")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
IS_WINDOWS = os.name == "nt"

SOURCE_QWEN = "qwen-station"
SOURCE_INKLING = "inkling-station"
VALID_SOURCES = (SOURCE_QWEN, SOURCE_INKLING)

SOURCE_LABELS: dict[str, str] = {
    SOURCE_QWEN: "Qwen Station",
    SOURCE_INKLING: "Inkling Station",
}

_QWEN_PRESET_CONTEXT: dict[str, int] = {
    "262k": 0,       # Full 262K / Auto
    "196k": 196_608,
    "131k": 131_072,
}

_MIGRATION_NOTICE_FILE = "migration-notice.json"


def normalize_source(raw: str | None) -> str:
    val = str(raw or "").strip().lower().replace("_", "-")
    if val in ("qwen", "qwenstation", "qwen-station", "qwen-station-q27", "qwenstation-q27"):
        return SOURCE_QWEN
    if val in ("inkling", "inklingstation", "inkling-station"):
        return SOURCE_INKLING
    return ""


def _read_json(path: Path) -> dict | None:
    try:
        if not path.is_file():
            return None
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        return None


def _legacy_config_candidates(source: str) -> list[Path]:
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        if source == SOURCE_QWEN:
            return [
                local_app / "QwenStation-q27" / "qwen-station.json",
                local_app / "QwenStation" / "qwen-station.json",
            ]
        return [local_app / "InklingStation" / "inkling-station.json"]
    home = Path.home()
    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME") or str(home / ".config"))
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or str(home / ".local" / "share"))
    if source == SOURCE_QWEN:
        return [
            xdg_cfg / "qwen-station-q27" / "qwen-station.json",
            xdg_cfg / "qwen-station" / "qwen-station.json",
        ]
    return [xdg_data / "inkling-station" / "inkling-station.json"]


def _legacy_data_roots(source: str) -> list[Path]:
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        if source == SOURCE_QWEN:
            return [local_app / "QwenStation-q27", local_app / "QwenStation"]
        return [local_app / "InklingStation"]
    home = Path.home()
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or str(home / ".local" / "share"))
    if source == SOURCE_QWEN:
        return [xdg_data / "qwen-station-q27", xdg_data / "qwen-station"]
    return [xdg_data / "inkling-station"]


def _has_legacy_install(source: str) -> bool:
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        if source == SOURCE_QWEN:
            if (local_app / "Programs" / "Qwen Station q27" / "Qwen-Station-q27.exe").is_file():
                return True
            if (local_app / "Programs" / "Qwen Station" / "Qwen-Station.exe").is_file():
                return True
        else:
            if (local_app / "Programs" / "Inkling Station" / "Inkling-Station.exe").is_file():
                return True
        return any(p.is_dir() for p in _legacy_data_roots(source))
    home = Path.home()
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or str(home / ".local" / "share"))
    if source == SOURCE_QWEN:
        return (
            (xdg_data / "qwen-station-q27" / "app").is_dir()
            or (home / ".local" / "bin" / "qwen-station-q27").is_file()
            or any(p.is_dir() for p in _legacy_data_roots(source))
        )
    return (
        (xdg_data / "inkling-station" / "app").is_dir()
        or (home / ".local" / "bin" / "inkling-station").is_file()
        or any(p.is_dir() for p in _legacy_data_roots(source))
    )


def discover_legacy_sources(
    *,
    explicit_source: str | None = None,
    explicit_config: str | Path | None = None,
) -> list[dict]:
    """Return discovered legacy station descriptors, ordered primary-first."""
    primary = normalize_source(explicit_source)
    exp_cfg_path = Path(explicit_config).expanduser() if explicit_config else None

    found: list[dict] = []
    for source in VALID_SOURCES:
        candidates: list[Path] = []
        if exp_cfg_path is not None and (primary == source or not primary):
            if exp_cfg_path.is_file():
                candidates.append(exp_cfg_path)
        candidates.extend(_legacy_config_candidates(source))

        chosen_path: Path | None = None
        raw_cfg: dict | None = None
        for cand in candidates:
            data = _read_json(cand)
            if data is not None:
                chosen_path = cand
                raw_cfg = data
                break

        if chosen_path is None:
            if primary == source and _has_legacy_install(source):
                found.append({
                    "source": source,
                    "label": SOURCE_LABELS[source],
                    "config_path": None,
                    "raw": {},
                    "mtime": time.time(),
                    "explicit": True,
                })
            continue

        try:
            mtime = chosen_path.stat().st_mtime
        except OSError:
            mtime = 0.0
        found.append({
            "source": source,
            "label": SOURCE_LABELS[source],
            "config_path": chosen_path,
            "raw": raw_cfg or {},
            "mtime": mtime,
            "explicit": source == primary,
        })

    # Order: explicit primary source first, otherwise most recently modified config first.
    found.sort(key=lambda item: (not item["explicit"], -float(item["mtime"])))
    return found


def _safe_int(value, lo: int, hi: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if lo <= value <= hi else None


def _safe_str(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _normalize_api_host(value) -> str | None:
    """Normalize 'localhost' to 127.0.0.1 and validate IPv4 addresses before deriving LAN exposure."""
    host = _safe_str(value)
    if not host:
        return None
    if host.lower() == "localhost":
        return LOCAL_HOST
    try:
        return str(ipaddress.IPv4Address(host))
    except ValueError:
        return None


def _add_existing_dir(bucket: list[str], candidate: Path | str | None) -> None:
    if not candidate:
        return
    p = Path(candidate).expanduser()
    try:
        if not p.is_dir():
            return
        resolved = str(p.resolve())
    except OSError:
        return
    if resolved.lower() not in {x.lower() for x in bucket}:
        bucket.append(resolved)


def translate_qwen_config(raw: dict, config_path: Path | None = None) -> dict:
    """Translate a Qwen Station JSON dict into AI Station model, per-model overrides, global prefs, and paths."""
    raw_weights = _safe_str(raw.get("weights"))
    if raw_weights:
        model_id = catalog.resolve_model_id(raw_weights)
        if catalog.get_model(model_id) is None:
            model_id = "qwen4-basalt"
    else:
        # QwenStation 2.x configs without `weights` ran Qwen3.8 27B; 3.0.0 defaults to qwen4-basalt.
        if config_path is not None and config_path.parent.name.lower() in ("qwenstation", "qwen-station"):
            model_id = "qwen38-gittensor"
        else:
            model_id = "qwen4-basalt"

    model_patch: dict = {}
    is_qwen38 = model_id.startswith("qwen38-")

    preset = _safe_str(raw.get("preset")).lower()
    if is_qwen38 and preset in _QWEN_PRESET_CONTEXT:
        ctx = _QWEN_PRESET_CONTEXT[preset]
        if ctx > 0:
            model_patch["context_size"] = ctx

    spec = _safe_str(raw.get("spec")).lower()
    if spec in Q27_SPEC_MODES:
        model_patch["q27_spec"] = spec
        model_patch["spec_enabled"] = spec != "none"

    q_kv = _safe_str(raw.get("kv_cache")).lower()
    if q_kv in Q27_KV_TYPES:
        model_patch["q27_kv"] = q_kv

    q4_prof = _safe_str(raw.get("qwen4_profile")).lower()
    if q4_prof in QWEN4_PROFILES:
        model_patch["qwen4_profile"] = q4_prof

    b_mem = _safe_str(raw.get("basalt_memory")).lower()
    if b_mem in BASALT_MEMORY_MODES:
        model_patch["basalt_memory"] = b_mem

    b_loop = _safe_str(raw.get("basalt_loop")).lower()
    if b_loop in BASALT_LOOP_MODES:
        model_patch["basalt_loop"] = b_loop

    slots = _safe_int(raw.get("slots"), 1, MAX_SLOTS)
    if slots is not None:
        model_patch["slots"] = slots

    if isinstance(raw.get("main_first"), bool):
        model_patch["main_first"] = raw["main_first"]

    sub_ctx = raw.get("subagent_context")
    if isinstance(sub_ctx, int) and not isinstance(sub_ctx, bool):
        if sub_ctx == 0 or MIN_SUBAGENT_CONTEXT <= sub_ctx <= MAX_SUBAGENT_CONTEXT:
            model_patch["subagent_context"] = sub_ctx

    if isinstance(raw.get("vision"), bool):
        model_patch["vision"] = raw["vision"]

    if isinstance(raw.get("fit_context"), bool):
        model_patch["fit_context"] = raw["fit_context"]

    for text_key in ("extra_args", "extra_env"):
        val = _safe_str(raw.get(text_key))
        if val:
            model_patch[text_key] = val

    # Global preferences
    global_patch: dict = {}
    if isinstance(raw.get("lan"), bool):
        global_patch["lan"] = raw["lan"]
    api_host = _normalize_api_host(raw.get("api_host"))
    if api_host is not None:
        global_patch["api_host"] = api_host
        global_patch["lan"] = api_host != LOCAL_HOST
    elif global_patch.get("lan"):
        global_patch["api_host"] = ANY_HOST

    api_key = _safe_str(raw.get("api_key"))
    if api_key and API_KEY_PATTERN.fullmatch(api_key):
        global_patch["api_key"] = api_key

    # Preserve non-default user-configured ports; default QwenStation 8000/8010 map to AI Station 8003/8013
    api_port = _safe_int(raw.get("api_port"), 1024, 65535)
    if api_port is not None and api_port != 8000:
        global_patch["api_port"] = api_port
    station_port = _safe_int(raw.get("station_port"), 1024, 65535)
    if station_port is not None and station_port != 8010:
        global_patch["station_port"] = station_port

    if isinstance(raw.get("autostart"), bool):
        global_patch["autostart"] = raw["autostart"]
    if isinstance(raw.get("check_updates"), bool):
        global_patch["check_updates"] = raw["check_updates"]
    close_action = _safe_str(raw.get("close_action")).lower()
    if close_action in ("stop", "keep"):
        global_patch["close_action"] = close_action
    if isinstance(raw.get("open_window"), bool):
        global_patch["open_window"] = raw["open_window"]

    gpu_match = _safe_str(raw.get("gpu_match"))
    if gpu_match and gpu_match != "5090":
        global_patch["gpu_match"] = gpu_match

    # Coding agents
    agents: list[str] = []
    if isinstance(raw.get("agents"), list):
        agents = [a for a in raw["agents"] if isinstance(a, str) and a in AGENT_IDS]
    elif raw.get("register_clients") is False:
        agents = []
    if agents:
        global_patch["agents"] = agents
    if isinstance(raw.get("register_clients"), bool) and "agents" in raw:
        global_patch["register_clients"] = raw["register_clients"]

    # Zero-copy storage & prefix discovery
    scan_dirs: list[str] = []
    qwen_prefixes: list[str] = []
    for key in ("prefix", "engine_location"):
        p_raw = _safe_str(raw.get(key))
        if p_raw:
            _add_existing_dir(qwen_prefixes, p_raw)
            _add_existing_dir(scan_dirs, Path(p_raw) / "models")
    model_base = _safe_str(raw.get("model_base"))
    if model_base:
        _add_existing_dir(scan_dirs, model_base)
    if config_path is not None:
        _add_existing_dir(qwen_prefixes, config_path.parent)
        _add_existing_dir(scan_dirs, config_path.parent / "models")
    for root in _legacy_data_roots(SOURCE_QWEN):
        _add_existing_dir(qwen_prefixes, root)
        _add_existing_dir(scan_dirs, root / "models")

    return {
        "source": SOURCE_QWEN,
        "model": model_id,
        "model_explicit": bool(raw_weights),
        "model_patch": model_patch,
        "global_patch": global_patch,
        "agents": agents,
        "scan_dirs": scan_dirs,
        "qwen_prefixes": qwen_prefixes,
        "llama_bin_roots": [],
    }


def translate_inkling_config(raw: dict, config_path: Path | None = None) -> dict:
    """Translate an Inkling Station JSON dict into AI Station model, per-model overrides, global prefs, and paths."""
    raw_preset = _safe_str(raw.get("preset"))
    if raw_preset:
        model_id = catalog.resolve_model_id(raw_preset)
        if catalog.get_model(model_id) is None:
            model_id = "iq3-dflash2"
    else:
        model_id = "iq3-dflash2"

    model_patch: dict = {}

    backend = _safe_str(raw.get("backend")).lower()
    if backend in VALID_BACKENDS:
        model_patch["backend"] = backend

    ctx = raw.get("context_size")
    if isinstance(ctx, int) and not isinstance(ctx, bool):
        if ctx == 0 or MIN_FIT_CONTEXT <= ctx <= NATIVE_MAX_CONTEXT:
            model_patch["context_size"] = ctx

    kv_cache = _safe_str(raw.get("kv_cache"))
    if kv_cache in KV_CACHE_CHOICES:
        model_patch["kv_cache"] = kv_cache

    slots = _safe_int(raw.get("slots"), 1, 4)
    if slots is not None:
        model_patch["slots"] = slots

    if isinstance(raw.get("main_first"), bool):
        model_patch["main_first"] = raw["main_first"]

    effort = _safe_str(raw.get("reasoning_effort")).lower()
    if effort in VALID_REASONING_EFFORTS:
        model_patch["reasoning_effort"] = effort

    draft_tokens = _safe_int(raw.get("draft_tokens"), 0, MAX_DRAFT_TOKENS)
    if draft_tokens is not None:
        model_patch["draft_tokens"] = draft_tokens

    draft_sampling = _safe_str(raw.get("draft_sampling")).lower()
    if draft_sampling in DRAFT_SAMPLING_MODES:
        model_patch["draft_sampling"] = draft_sampling

    if isinstance(raw.get("vision"), bool):
        model_patch["vision"] = raw["vision"]
    if isinstance(raw.get("spec_enabled"), bool):
        model_patch["spec_enabled"] = raw["spec_enabled"]
    if isinstance(raw.get("fit_context"), bool):
        model_patch["fit_context"] = raw["fit_context"]

    ram_gib = _safe_int(raw.get("ram_cache_gib"), 0, MAX_RAM_CACHE_GIB)
    if ram_gib is None and isinstance(raw.get("cache_ram_mib"), int) and not isinstance(raw.get("cache_ram_mib"), bool):
        ram_gib = max(0, min(MAX_RAM_CACHE_GIB, int(raw["cache_ram_mib"]) // 1024))
    if ram_gib is not None:
        model_patch["ram_cache_gib"] = ram_gib

    ctx_cp = _safe_int(raw.get("ctx_checkpoints"), 0, 256)
    if ctx_cp is not None:
        model_patch["ctx_checkpoints"] = ctx_cp
    cp_step = _safe_int(raw.get("checkpoint_min_step"), 0, NATIVE_MAX_CONTEXT)
    if cp_step is not None:
        model_patch["checkpoint_min_step"] = cp_step

    for text_key in ("extra_args", "extra_env"):
        val = _safe_str(raw.get(text_key))
        if val:
            model_patch[text_key] = val

    # Global preferences
    global_patch: dict = {}
    if isinstance(raw.get("lan"), bool):
        global_patch["lan"] = raw["lan"]
    api_host = _normalize_api_host(raw.get("api_host"))
    if api_host is not None:
        global_patch["api_host"] = api_host
        global_patch["lan"] = api_host != LOCAL_HOST
    elif global_patch.get("lan"):
        global_patch["api_host"] = ANY_HOST

    api_key = _safe_str(raw.get("api_key"))
    if api_key and API_KEY_PATTERN.fullmatch(api_key):
        global_patch["api_key"] = api_key

    # Preserve custom ports; default InklingStation 8001/8011 map to AI Station 8003/8013
    api_port = _safe_int(raw.get("api_port"), 1024, 65535)
    if api_port is not None and api_port != 8001:
        global_patch["api_port"] = api_port
    station_port = _safe_int(raw.get("station_port"), 1024, 65535)
    if station_port is not None and station_port != 8011:
        global_patch["station_port"] = station_port

    if isinstance(raw.get("autostart"), bool):
        global_patch["autostart"] = raw["autostart"]
    if isinstance(raw.get("check_updates"), bool):
        global_patch["check_updates"] = raw["check_updates"]
    close_action = _safe_str(raw.get("close_action")).lower()
    if close_action in ("stop", "keep"):
        global_patch["close_action"] = close_action
    if isinstance(raw.get("open_window"), bool):
        global_patch["open_window"] = raw["open_window"]

    gpu_match = _safe_str(raw.get("gpu_match"))
    if gpu_match:
        global_patch["gpu_match"] = gpu_match

    llama_bin = _safe_str(raw.get("llama_server_bin"))
    if llama_bin and Path(llama_bin).expanduser().is_file():
        global_patch["llama_server_bin"] = str(Path(llama_bin).expanduser().resolve())

    # Coding agents
    agents: list[str] = []
    if isinstance(raw.get("agents"), list):
        agents = [a for a in raw["agents"] if isinstance(a, str) and a in AGENT_IDS]
    elif raw.get("register_clients") is False:
        agents = []
    if agents:
        global_patch["agents"] = agents
    if isinstance(raw.get("register_clients"), bool) and "agents" in raw:
        global_patch["register_clients"] = raw["register_clients"]

    # Zero-copy model & binary reuse
    scan_dirs: list[str] = []
    llama_bin_roots: list[str] = []
    models_dir = _safe_str(raw.get("models_dir"))
    if models_dir:
        _add_existing_dir(scan_dirs, models_dir)
        _add_existing_dir(llama_bin_roots, Path(models_dir).parent / "bin")
    if config_path is not None:
        _add_existing_dir(scan_dirs, config_path.parent / "models")
        _add_existing_dir(llama_bin_roots, config_path.parent / "bin")
    for root in _legacy_data_roots(SOURCE_INKLING):
        _add_existing_dir(scan_dirs, root / "models")
        _add_existing_dir(llama_bin_roots, root / "bin")

    return {
        "source": SOURCE_INKLING,
        "model": model_id,
        "model_explicit": bool(raw_preset),
        "model_patch": model_patch,
        "global_patch": global_patch,
        "agents": agents,
        "scan_dirs": scan_dirs,
        "qwen_prefixes": [],
        "llama_bin_roots": llama_bin_roots,
    }


def _notice_path() -> Path:
    return data_dir() / _MIGRATION_NOTICE_FILE


def read_migration_notice() -> dict | None:
    data = _read_json(_notice_path())
    if not data or data.get("dismissed"):
        return None
    return data


def dismiss_migration_notice() -> None:
    path = _notice_path()
    data = _read_json(path)
    if not data:
        return
    data["dismissed"] = True
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def _write_migration_notice(payload: dict) -> None:
    path = _notice_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


_WIN_CLEANUP_PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$names = @()
if ($env:AIS_CLEAN_SHORTCUTS) {
  $names = $env:AIS_CLEAN_SHORTCUTS -split '\|' | Where-Object { $_ }
}
$startDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
$deskDir = [Environment]::GetFolderPath('Desktop')
foreach ($n in $names) {
  Remove-Item -LiteralPath (Join-Path $startDir ($n + '.lnk')) -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $deskDir ($n + '.lnk')) -Force -ErrorAction SilentlyContinue
}
exit 0
"""


def cleanup_legacy_installations(sources: list[str], *, force: bool = False) -> list[str]:
    """Remove stale legacy app binaries/shortcuts/uninstall entries while keeping models & data untouched.

    By default only runs when AI Station itself is a packaged/installed app (`installer.is_packaged()`),
    so source-tree dev runs never remove installed legacy apps unexpectedly.
    """
    if not sources or (not force and not installer.is_packaged()):
        return []

    cleaned: list[str] = []
    if IS_WINDOWS:
        import winreg

        shortcut_names: list[str] = []
        reg_keys: list[str] = []
        app_dirs: list[Path] = []
        local_app = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))

        if SOURCE_QWEN in sources:
            shortcut_names.extend(["Qwen Station q27", "Qwen Station"])
            reg_keys.extend([
                r"Software\Microsoft\Windows\CurrentVersion\Uninstall\QwenStationQ27",
                r"Software\Microsoft\Windows\CurrentVersion\Uninstall\QwenStation",
            ])
            app_dirs.extend([
                local_app / "Programs" / "Qwen Station q27",
                local_app / "Programs" / "Qwen Station",
            ])
        if SOURCE_INKLING in sources:
            shortcut_names.append("Inkling Station")
            reg_keys.append(r"Software\Microsoft\Windows\CurrentVersion\Uninstall\InklingStation")
            app_dirs.append(local_app / "Programs" / "Inkling Station")

        if shortcut_names:
            try:
                subprocess.run(
                    [
                        installer._powershell_exe(),
                        "-NoProfile", "-NonInteractive", "-Command", _WIN_CLEANUP_PS,
                    ],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=30, creationflags=NO_WINDOW,
                    env={**os.environ, "AIS_CLEAN_SHORTCUTS": "|".join(shortcut_names)},
                )
            except Exception:
                pass
        for key_path in reg_keys:
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key_path)
                cleaned.append(f"reg:{key_path.rsplit(chr(92), 1)[-1]}")
            except OSError:
                pass
        for folder in app_dirs:
            if folder.is_dir():
                try:
                    shutil.rmtree(folder)
                    cleaned.append(f"dir:{folder.name}")
                except OSError:
                    pass
        return cleaned

    # Linux: remove old app/, .desktop, icon, and replace legacy CLI launcher with a shim to ai-station.
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share"))
    ai_launcher = installer.linux_paths()["launcher"]
    linux_targets: list[tuple[str, str]] = []
    if SOURCE_QWEN in sources:
        linux_targets.extend([("qwen-station-q27", "qwen-station-q27"), ("qwen-station", "qwen-station")])
    if SOURCE_INKLING in sources:
        linux_targets.append(("inkling-station", "inkling-station"))

    for slug, bin_name in linux_targets:
        app_folder = xdg_data / slug / "app"
        if app_folder.is_dir():
            shutil.rmtree(app_folder, ignore_errors=True)
            cleaned.append(f"app:{slug}")
        desktop = xdg_data / "applications" / f"{slug}.desktop"
        if desktop.exists() or desktop.is_symlink():
            desktop.unlink(missing_ok=True)
            cleaned.append(f"desktop:{slug}")
        icon = xdg_data / "icons" / "hicolor" / "256x256" / "apps" / f"{slug}.png"
        if icon.exists() or icon.is_symlink():
            icon.unlink(missing_ok=True)
        launcher = Path.home() / ".local" / "bin" / bin_name
        if launcher.exists() or launcher.is_symlink():
            if ai_launcher.is_file():
                quoted = "'" + str(ai_launcher).replace("'", "'\\''") + "'"
                shim_body = f'#!/bin/sh\nexec {quoted} "$@"\n'
                fd, tmp_name = tempfile.mkstemp(
                    dir=launcher.parent,
                    prefix=f".{bin_name}.",
                    suffix=".tmp",
                )
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                        handle.write(shim_body)
                    tmp_path.chmod(0o755)
                    os.replace(tmp_path, launcher)
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    raise
                cleaned.append(f"shim:{bin_name}")
            else:
                launcher.unlink(missing_ok=True)
                cleaned.append(f"launcher:{bin_name}")
    return cleaned


def run_migration(
    *,
    target_path: Path | None = None,
    explicit_source: str | None = None,
    explicit_config: str | Path | None = None,
    cleanup_installs: bool | None = None,
    migrate_agents: bool = True,
    opencode_file: Path | None = None,
    pi_file: Path | None = None,
    deepseek_dir: Path | None = None,
    copilot_folders: list[Path] | None = None,
) -> dict:
    """Detect and migrate Qwen Station and/or Inkling Station settings into AI Station.

    Idempotent: tracks already-migrated sources in `ai-station.json` (`migrated_from`), so
    automatic first-run migration runs at most once per legacy source and never clobbers
    user-edited AI Station configs.
    """
    portable_path = app_dir() / CONFIG_NAME
    if target_path is not None:
        cfg_path = target_path
        is_portable_cfg = False
    elif portable_path.is_file():
        cfg_path = portable_path
        is_portable_cfg = True
    else:
        cfg_path = settings_path()
        is_portable_cfg = False

    existing_json = _read_json(cfg_path) or {}
    already_migrated = {
        normalize_source(s) for s in (existing_json.get("migrated_from") or []) if normalize_source(s)
    }
    primary_source = normalize_source(explicit_source)
    has_existing_ai_config = cfg_path.is_file() and bool(existing_json)

    # Automatic discovery only runs on first launch (before ai-station.json exists), unless an
    # explicit handoff source (`AIS_MIGRATE_FROM` / `--migrate-from`) was provided.
    if (has_existing_ai_config or is_portable_cfg) and not primary_source:
        return {"migrated": False, "reason": "already_configured", "sources": []}

    discovered = discover_legacy_sources(
        explicit_source=primary_source or None,
        explicit_config=explicit_config,
    )
    if primary_source:
        # When explicitly migrating from a source, filter out sources already migrated previously
        # (except re-allow explicit source only if never migrated before).
        pending = [d for d in discovered if d["source"] not in already_migrated]
    else:
        pending = [d for d in discovered if d["source"] not in already_migrated]

    if not pending:
        return {"migrated": False, "reason": "no_legacy_sources", "sources": []}

    translated = [
        translate_qwen_config(item["raw"], item["config_path"])
        if item["source"] == SOURCE_QWEN
        else translate_inkling_config(item["raw"], item["config_path"])
        for item in pending
    ]

    # Build/merge into a validated Config
    base_cfg = Config()
    if has_existing_ai_config:
        # Load existing AI Station settings so we merge cleanly without clobbering existing tuning.
        from .config import load_config
        base_cfg = load_config(str(cfg_path))

    primary = translated[0]
    merged_global: dict = {}
    merged_scan_dirs: list[str] = list(base_cfg.scan_dirs)
    merged_qwen_prefixes: list[str] = list(existing_json.get("migrated_qwen_prefixes") or [])
    merged_llama_bins: list[str] = list(existing_json.get("migrated_llama_bin_roots") or [])
    merged_agents: list[str] = list(base_cfg.agents)
    migrated_models: list[str] = []

    # Merge secondary sources first, then primary so primary wins on global prefs & active model.
    for entry in reversed(translated):
        mid = entry["model"]
        if mid not in migrated_models:
            migrated_models.append(mid)
        if entry["model_patch"]:
            # Only populate per-model overrides if not already customized in AI Station
            if mid not in base_cfg.model_settings:
                try:
                    base_cfg.set_model_overrides(mid, entry["model_patch"])
                except ValueError as exc:
                    LOG.warning("Skipping invalid migrated per-model setting for %s: %s", mid, exc)
                    # Retry key by key so one bad value never discards the rest
                    for k, v in entry["model_patch"].items():
                        try:
                            base_cfg.set_model_overrides(mid, {k: v})
                        except ValueError:
                            continue
        for sd in entry["scan_dirs"]:
            if sd.lower() not in {x.lower() for x in merged_scan_dirs}:
                merged_scan_dirs.append(sd)
        for qp in entry["qwen_prefixes"]:
            if qp.lower() not in {x.lower() for x in merged_qwen_prefixes}:
                merged_qwen_prefixes.append(qp)
        for lb in entry["llama_bin_roots"]:
            if lb.lower() not in {x.lower() for x in merged_llama_bins}:
                merged_llama_bins.append(lb)
        for aid in entry["agents"]:
            if aid in AGENT_IDS and aid not in merged_agents:
                merged_agents.append(aid)

        # Apply global prefs from legacy config only when AI Station didn't already have a saved config
        # (or for explicit migration, fill missing keys without clobbering user's existing AI Station globals).
        for k, v in entry["global_patch"].items():
            if k == "agents":
                continue
            if has_existing_ai_config and k in existing_json:
                continue
            merged_global[k] = v

    # Active model selection: primary legacy station's model on fresh install or explicit upgrade handoff
    chosen_model = primary["model"]
    if not has_existing_ai_config or primary_source:
        base_cfg.model = chosen_model
        base_cfg.model_explicit = True
        merged_global["model"] = chosen_model

    for k, v in list(merged_global.items()):
        if not hasattr(base_cfg, k):
            continue
        prev = getattr(base_cfg, k)
        try:
            setattr(base_cfg, k, v)
            base_cfg.validate()
        except ValueError as exc:
            LOG.warning("Skipping invalid migrated global setting %s=%r: %s", k, v, exc)
            setattr(base_cfg, k, prev)
            merged_global.pop(k, None)

    base_cfg.agents = [aid for aid in AGENT_IDS if aid in merged_agents]
    base_cfg.scan_dirs = merged_scan_dirs
    base_cfg.sync_active_model(base_cfg.model or chosen_model)
    base_cfg.validate()

    sources_done = sorted(already_migrated | {e["source"] for e in translated})
    sources_new = [e["source"] for e in translated]

    to_save: dict = {
        **merged_global,
        "model": base_cfg.model,
        "agents": list(base_cfg.agents),
        "scan_dirs": list(base_cfg.scan_dirs),
        "model_settings": {
            mid: dict(ov) for mid, ov in base_cfg.model_settings.items() if isinstance(ov, dict) and ov
        },
        "migrated_from": sources_done,
        "migration_version": 1,
    }
    if merged_qwen_prefixes:
        to_save["migrated_qwen_prefixes"] = merged_qwen_prefixes
    if merged_llama_bins:
        to_save["migrated_llama_bin_roots"] = merged_llama_bins

    save_settings(to_save, path=cfg_path)

    # Migrate legacy coding agent entries (remove unmistakably-managed old localhost providers,
    # remap OpenCode default model slug, and write the clean `ai-station` provider).
    agent_migration: list[dict] = []
    if migrate_agents and base_cfg.register_clients:
        try:
            agent_migration = clients.migrate_legacy_agent_configs(
                base_cfg,
                sources=sources_new,
                model_id=base_cfg.model or chosen_model,
                opencode_file=opencode_file,
                pi_file=pi_file,
                deepseek_dir=deepseek_dir,
                copilot_folders=copilot_folders,
            )
        except Exception as exc:
            LOG.warning("Legacy agent config migration encountered an issue: %s", exc)

    do_cleanup = installer.is_packaged() if cleanup_installs is None else bool(cleanup_installs)
    cleaned_items = cleanup_legacy_installations(sources_new, force=do_cleanup) if do_cleanup else []

    notice = {
        "sources": sources_new,
        "source_labels": [SOURCE_LABELS.get(s, s) for s in sources_new],
        "primary_source": primary["source"],
        "active_model": base_cfg.model,
        "migrated_models": migrated_models,
        "migrated_agents": list(base_cfg.agents),
        "agent_results": agent_migration,
        "scan_dirs_added": [
            d for e in translated for d in e["scan_dirs"]
        ],
        "cleaned_installs": cleaned_items,
        "dismissed": False,
        "at": round(time.time(), 1),
    }
    _write_migration_notice(notice)
    LOG.info(
        "Migrated %s -> AI Station (model=%s, agents=%s, cleaned=%s)",
        ", ".join(notice["source_labels"]),
        base_cfg.model,
        base_cfg.agents,
        cleaned_items,
    )
    return {
        "migrated": True,
        **notice,
    }
