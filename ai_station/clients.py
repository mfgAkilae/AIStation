"""Opt-in coding agent registration (T3 Code, OpenCode, Pi, DeepSeek Harness, VS Code Copilot).

Strictly opt-in: no agent config file is created or modified unless its ID is in `config.agents`.
Adapts compatibility flags and reasoning levels to the active model family:
- Qwen 4 (Basalt & llama.cpp GGUFs): off ("none"), low, high, xhigh (default high; no medium/minimal/max),
  developer role supported, OpenCode 6-hour headerTimeout at 1M context.
- Qwen 3.8 (q27): off ("none"), low, medium, xhigh (default medium; no high/minimal/max), no developer role.
- Inkling 2 Mini: all 7 levels (none, minimal, low, medium, high, xhigh, max), no developer role.
- Gemma 4: boolean thinking only (supportsReasoningEffort=False, no variants/thinkingLevelMap),
  developer role supported.
- Local GGUFs: inherits family when detected (qwen4/inkling/gemma4), otherwise inspects GGUF metadata
  conservatively (never sends unsupported reasoning_effort strings).

Every writer uses atomic replacement with readback verification and keeps a one-time backup before
the first real change. T3 Code drives OpenCode and Pi, so choosing T3 Code keeps their entries in sync.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from . import catalog
from .config import AGENT_IDS, OUTPUT_LIMIT, VALID_REASONING_EFFORTS, Config
from .engines import qwen4 as qwen4_engine

PROVIDER_ID = "ai-station"
PROVIDER_NAME = "AI Station"
ENV_KEY = "AI_STATION_API_KEY"
DSH_PLUGIN_ID = "llm-pi-ai"
DSH_PLUGIN_NAME = "@deepseek-ai/dsh-llm-pi-ai"

PLACEHOLDERS = {"EMPTY", "dummy", "not-needed", "lm-studio", "ollama", "local", "local-ai-station"}
_CREDENTIAL_KEY = re.compile(
    r"(?:x[-_])?api[_-]?key|password|secret|token|(?:auth|access|refresh|id)[_-]?token|"
    r"client[_-]?secret|private[_-]?key|authorization|cookies?|set[-_]cookies?",
    re.I,
)
_ALL_BUILTIN_LEVELS = frozenset({"off", "none", "minimal", "low", "medium", "high", "xhigh", "max", "budget"})

QWEN4_REASONING_MAP: tuple[tuple[str, str], ...] = (
    ("off", "none"),
    ("low", "low"),
    ("high", "high"),
    ("xhigh", "xhigh"),
)
MUSE_REASONING_MAP: tuple[tuple[str, str], ...] = (
    ("off", "none"),
    ("low", "low"),
    ("medium", "medium"),
    ("high", "high"),
    ("xhigh", "xhigh"),
)
MISTRAL5_REASONING_MAP: tuple[tuple[str, str], ...] = (
    ("low", "low"),
    ("high", "high"),
    ("max", "max"),
)
QWEN38_REASONING_MAP: tuple[tuple[str, str], ...] = (
    ("off", "none"),
    ("low", "low"),
    ("medium", "medium"),
    ("xhigh", "xhigh"),
)
INKLING_REASONING_MAP: tuple[tuple[str, str], ...] = tuple(
    (level, level) for level in VALID_REASONING_EFFORTS
)

AGENT_META: dict[str, dict] = {
    "t3code": {"id": "t3code", "label": "T3 Code", "note": "via OpenCode & Pi (~/.t3)"},
    "opencode": {"id": "opencode", "label": "OpenCode", "note": "~/.config/opencode/opencode.json"},
    "pi": {"id": "pi", "label": "Pi", "note": "~/.pi/agent/models.json"},
    "deepseek": {"id": "deepseek", "label": "DeepSeek Harness", "note": "~/.dsh/profiles/desktop/cordis.patch.yml"},
    "copilot": {"id": "copilot", "label": "GitHub Copilot (VS Code)", "note": "VS Code chatLanguageModels.json"},
}


# ---- Paths & atomic I/O ------------------------------------------------------


def _home() -> Path:
    raw = os.environ.get("USERPROFILE") or os.environ.get("HOME")
    return Path(raw).expanduser() if raw else Path.home()


def opencode_path() -> Path:
    raw = os.environ.get("XDG_CONFIG_HOME")
    base = Path(raw).expanduser() if raw else (_home() / ".config")
    return base / "opencode" / "opencode.json"


def pi_path() -> Path:
    agent_dir = os.environ.get("PI_CODING_AGENT_DIR")
    if agent_dir:
        return Path(agent_dir).expanduser() / "models.json"
    return _home() / ".pi" / "agent" / "models.json"


def t3_home() -> Path:
    return _home() / ".t3"


def deepseek_home() -> Path:
    return Path(os.environ["DSH_HOME"]).expanduser() if os.environ.get("DSH_HOME") else _home() / ".dsh"


def deepseek_path(home: Path | None = None) -> Path:
    return (home or deepseek_home()) / "profiles" / "desktop" / "cordis.patch.yml"


def copilot_dirs() -> list[Path]:
    if sys.platform == "win32":
        raw = os.environ.get("APPDATA")
        base = Path(raw).expanduser() if raw else (_home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = _home() / "Library" / "Application Support"
    else:
        raw = os.environ.get("XDG_CONFIG_HOME")
        base = Path(raw).expanduser() if raw else (_home() / ".config")
    return [base / name / "User" for name in ("Code", "Code - Insiders") if (base / name / "User").is_dir()]


def has_plaintext_credential(value) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                _CREDENTIAL_KEY.fullmatch(key)
                and isinstance(item, str)
                and item
                and not item.startswith(("{env:", "{file:"))
                and item not in PLACEHOLDERS
            ):
                return True
            if has_plaintext_credential(item):
                return True
    if isinstance(value, list):
        return any(has_plaintext_credential(item) for item in value)
    return False


def _load_json(path: Path, root: type = dict):
    if not path.exists():
        return root(), ""
    text = path.read_text(encoding="utf-8-sig")
    value = json.loads(text) if text.strip() else root()
    if not isinstance(value, root):
        raise ValueError(f"{path.name}: root must be a JSON {'object' if root is dict else 'array'}")
    return value, text


def _child(parent: dict, key: str) -> dict:
    value = parent.get(key)
    if value is None:
        value = {}
        parent[key] = value
    if not isinstance(value, dict):
        raise ValueError(f"'{key}' must be a JSON object")
    return value


def _write_text(path: Path, original_text: str, rendered: str) -> str | None:
    backup = None
    if original_text:
        backup_path = path.with_name(f"{path.name}.bak-aistation-{datetime.now():%Y%m%d}")
        if not backup_path.exists():
            backup_path.write_text(original_text, encoding="utf-8", newline="")
            backup = str(backup_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    if path.read_text(encoding="utf-8") != rendered:
        raise RuntimeError(f"{path.name}: readback does not match written file")
    return backup


def _write_json(path: Path, original_text: str, updated, trailing_newline: bool) -> str | None:
    rendered = json.dumps(updated, ensure_ascii=False, indent=2) + ("\n" if trailing_newline else "")
    backup = _write_text(path, original_text, rendered)
    if json.loads(path.read_text(encoding="utf-8")) != updated:
        raise RuntimeError(f"{path.name}: readback does not match written JSON")
    return backup


def _key_reference(key_file: Path | None) -> str:
    return f"{{file:{key_file.as_posix()}}}" if key_file else ""


def _write_key_file(key_file: Path, api_key: str) -> None:
    if not api_key:
        key_file.unlink(missing_ok=True)
        return
    if key_file.is_file() and key_file.read_text(encoding="ascii", errors="replace").strip() == api_key:
        return
    key_file.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    handle = os.open(key_file, flags, 0o600)
    with os.fdopen(handle, "w", encoding="ascii", newline="") as stream:
        stream.write(api_key + "\n")


# ---- Per-family reasoning & compatibility matrix -----------------------------


def family_compat(
    family: str,
    *,
    local_meta: dict | None = None,
    reasoning_effort: str = "medium",
) -> dict:
    """Return exact agent compatibility flags and reasoning levels for a model family."""
    eff_family = family
    if eff_family == "local" and isinstance(local_meta, dict):
        detected = str(local_meta.get("model_family") or "")
        if detected in ("qwen4", "mistral5", "muse", "qwen38", "inkling", "gemma4"):
            eff_family = detected

    if eff_family == "mistral5":
        return {
            "family": "mistral5",
            "reasoning": True,
            "supportsDeveloperRole": True,
            "supportsReasoningEffort": True,
            "supportsStore": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "openai",
            "default_effort": "high",
            "reasoning_map": MISTRAL5_REASONING_MAP,
            "reasoning_levels": [wire for _, wire in MISTRAL5_REASONING_MAP],
            "pi_thinking_level_map": {
                "off": "low",
                "minimal": "low",
                "low": "low",
                "medium": "high",
                "high": "high",
                "xhigh": "max",
                "max": "max",
            },
        }
    if eff_family == "muse":
        return {
            "family": "muse",
            "reasoning": True,
            "supportsDeveloperRole": True,
            "supportsReasoningEffort": True,
            "supportsStore": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "openai",
            "default_effort": "high",
            "reasoning_map": MUSE_REASONING_MAP,
            "reasoning_levels": [wire for _, wire in MUSE_REASONING_MAP],
            "pi_thinking_level_map": {
                "off": "none",
                "minimal": "low",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "xhigh",
                "max": "xhigh",
            },
        }
    if eff_family == "glm5":
        return {
            "family": "glm5",
            "reasoning": True,
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": True,
            "supportsStore": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "openai",
            "default_effort": "high",
            "reasoning_map": (("off", "none"), ("high", "high")),
            "reasoning_levels": ["none", "high"],
            "pi_thinking_level_map": {
                "off": "none",
                "minimal": None,
                "low": None,
                "medium": "high",
                "high": "high",
                "xhigh": None,
                "max": None,
            },
        }
    if eff_family == "qwen4":
        return {
            "family": "qwen4",
            "reasoning": True,
            "supportsDeveloperRole": True,
            "supportsReasoningEffort": True,
            "supportsStore": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "openai",
            "default_effort": "high",
            "reasoning_map": QWEN4_REASONING_MAP,
            "reasoning_levels": [wire for _, wire in QWEN4_REASONING_MAP],
            "pi_thinking_level_map": {
                "off": "none",
                "minimal": None,
                "low": "low",
                "medium": None,
                "high": "high",
                "xhigh": "xhigh",
                "max": None,
            },
        }
    if eff_family == "qwen38":
        return {
            "family": "qwen38",
            "reasoning": True,
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": True,
            "supportsStore": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "openai",
            "default_effort": "medium",
            "reasoning_map": QWEN38_REASONING_MAP,
            "reasoning_levels": [wire for _, wire in QWEN38_REASONING_MAP],
            "pi_thinking_level_map": {
                "off": "none",
                "minimal": None,
                "low": "low",
                "medium": "medium",
                "high": None,
                "xhigh": "xhigh",
                "max": None,
            },
        }
    if eff_family == "inkling":
        default_eff = reasoning_effort if reasoning_effort in VALID_REASONING_EFFORTS else "medium"
        return {
            "family": "inkling",
            "reasoning": True,
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": True,
            "supportsStore": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "openai",
            "default_effort": default_eff,
            "reasoning_map": INKLING_REASONING_MAP,
            "reasoning_levels": list(VALID_REASONING_EFFORTS),
            "pi_thinking_level_map": {
                "off": "none",
                "minimal": "minimal",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "xhigh",
                "max": "max",
            },
        }
    if eff_family == "gemma4":
        return {
            "family": "gemma4",
            "reasoning": True,
            "supportsDeveloperRole": True,
            "supportsReasoningEffort": False,
            "supportsStore": False,
            "maxTokensField": "max_tokens",
            "thinkingFormat": None,
            "default_effort": None,
            "reasoning_map": (),
            "reasoning_levels": [],
            "pi_thinking_level_map": None,
        }

    # Generic local GGUF: inspect template flags conservatively; never guess reasoning_effort strings.
    has_thinking = bool(
        isinstance(local_meta, dict)
        and (local_meta.get("has_enable_thinking") or local_meta.get("has_reasoning_effort"))
    )
    has_dev = bool(isinstance(local_meta, dict) and local_meta.get("has_developer_role"))
    return {
        "family": "local",
        "reasoning": has_thinking,
        "supportsDeveloperRole": has_dev,
        "supportsReasoningEffort": False,
        "supportsStore": False,
        "maxTokensField": "max_tokens",
        "thinkingFormat": None,
        "default_effort": None,
        "reasoning_map": (),
        "reasoning_levels": [],
        "pi_thinking_level_map": None,
    }


# Backwards-compatible alias
_family_compat = family_compat


def _compat_dict(compat: dict) -> dict:
    out: dict = {
        "supportsReasoningEffort": compat["supportsReasoningEffort"],
        "supportsDeveloperRole": compat["supportsDeveloperRole"],
        "maxTokensField": compat["maxTokensField"],
        "supportsStore": compat["supportsStore"],
    }
    if compat.get("thinkingFormat"):
        out["thinkingFormat"] = compat["thinkingFormat"]
    return out


def _model_entries(
    model_id: str,
    context: int,
    *,
    family: str,
    title: str,
    vision: bool,
    library=None,
    subagent_ctx: int = 0,
) -> list[dict]:
    api_id = catalog.model_api_id(model_id, library)
    sub_id = catalog.subagent_api_id(model_id, library)
    out = [{
        "id": api_id,
        "name": f"{title} (AI Station)",
        "context": max(8192, int(context or 131_072)),
        "output": OUTPUT_LIMIT,
        "vision": bool(vision),
        "family": family,
    }]
    if subagent_ctx > 0:
        out.append({
            "id": sub_id,
            "name": f"{title} Subagent (AI Station)",
            "context": max(8192, int(subagent_ctx)),
            "output": OUTPUT_LIMIT,
            "vision": bool(vision),
            "family": family,
        })
    return out


def _listed(models: list, model_id: str) -> dict | None:
    return next((item for item in models if isinstance(item, dict) and item.get("id") == model_id), None)


def _entry(models: list, model_id: str) -> dict:
    found = _listed(models, model_id)
    if found is None:
        found = {"id": model_id}
        models.append(found)
    return found


# ---- OpenCode ----------------------------------------------------------------


def _opencode_model(entry: dict, m: dict, compat: dict) -> None:
    entry["name"] = m["name"]
    entry["reasoning"] = bool(compat["reasoning"])
    if m["vision"]:
        entry["attachment"] = True
    else:
        entry.pop("attachment", None)
    entry["modalities"] = {
        "input": ["text", "image"] if m["vision"] else ["text"],
        "output": ["text"],
    }

    if compat["supportsReasoningEffort"] and compat["reasoning_map"]:
        valid_wire = {wire for _, wire in compat["reasoning_map"]}
        m_opts = _child(entry, "options")
        if m_opts.get("reasoningEffort") not in valid_wire:
            m_opts["reasoningEffort"] = compat["default_effort"]
        if compat["family"] == "qwen4":
            # Official Qwen4 thinking-mode sampling defaults: sending them explicitly in OpenCode's
            # request body prevents clients/engines from falling back to greedy 0.0 (which causes endless loops).
            m_opts.setdefault("temperature", 1.0)
            m_opts.setdefault("top_p", 0.95)
            m_opts.setdefault("top_k", 20)
            m_opts.setdefault("min_p", 0.0)

        existing_variants = entry.get("variants") if isinstance(entry.get("variants"), dict) else {}
        ordered: dict = {}
        is_strata = m.get("engine") == "strata"
        for label, wire in compat["reasoning_map"]:
            prev = existing_variants.get(label) if isinstance(existing_variants.get(label), dict) else {}
            variant = dict(prev)
            variant["reasoningEffort"] = wire
            variant.pop("disabled", None)
            if not is_strata:
                variant.pop("reasoning_budget_tokens", None)
            ordered[label] = variant
        if is_strata:
            # OpenCode passes extra variant fields through to the OpenAI-compatible body.
            if "low" in ordered:
                ordered["low"].setdefault("reasoning_budget_tokens", 2048)
            budget = existing_variants.get("budget")
            ordered["budget"] = dict(budget) if isinstance(budget, dict) else {}
            ordered["budget"].setdefault("reasoning_budget_tokens", 4096)
        # Preserve genuinely custom user variants while dropping stale built-in levels unsupported by this family.
        for key, value in existing_variants.items():
            if key in ordered or key in _ALL_BUILTIN_LEVELS:
                continue
            ordered[key] = value
        entry["variants"] = ordered
    else:
        if isinstance(entry.get("options"), dict):
            entry["options"].pop("reasoningEffort", None)
            if not entry["options"]:
                entry.pop("options", None)
        entry.pop("variants", None)

    limit = _child(entry, "limit")
    previous = limit.get("context")
    managed = {4096, OUTPUT_LIMIT}
    if isinstance(previous, int) and not isinstance(previous, bool):
        managed.add(previous // 8)
    if m.get("engine") == "strata":
        # Match Strata's OpenCode harness for each slot, including re-syncs after resizing.
        limit["input"] = max(1024, m["context"] - 4096)
        if not isinstance(limit.get("output"), int) or limit["output"] in managed:
            limit["output"] = max(4096, m["context"] // 8)
    else:
        had_input = "input" in limit
        limit.pop("input", None)
        if had_input and (not isinstance(limit.get("output"), int) or limit["output"] in managed):
            limit["output"] = m["output"]
    limit["context"] = m["context"]
    if not isinstance(limit.get("output"), int):
        limit["output"] = m["output"]


def apply_opencode(
    data: dict,
    config: Config,
    entries: list[dict],
    compat: dict,
) -> dict:
    updated = copy.deepcopy(data)
    providers = _child(updated, "provider")
    existing = providers.get(PROVIDER_ID)
    if isinstance(existing, dict):
        old_url = (existing.get("options") or {}).get("baseURL", "")
        if (
            old_url
            and "127.0.0.1" not in old_url
            and "localhost" not in old_url
            and f":{config.api_port}" not in old_url
        ):
            raise ValueError("Existing 'ai-station' provider points to a remote host; left untouched.")

    provider = _child(providers, PROVIDER_ID)
    provider["npm"] = "@ai-sdk/openai-compatible"
    provider["name"] = PROVIDER_NAME
    options = _child(provider, "options")
    options["baseURL"] = config.api_base_url

    # Migrate legacy typo from v1.0.0/v1.0.1 ("headersTimeout" -> "headerTimeout").
    q4_timeout_ms = qwen4_engine.CODING_TIMEOUT_SECONDS * 1000
    if options.get("headersTimeout") == q4_timeout_ms:
        options.pop("headersTimeout", None)
    if compat["family"] == "qwen4" and any(m["context"] >= qwen4_engine.NATIVE_CONTEXT for m in entries):
        options.setdefault("headerTimeout", q4_timeout_ms)

    if config.api_key:
        options["apiKey"] = _key_reference(config.key_file_path)
    else:
        cur_key = options.get("apiKey")
        if isinstance(cur_key, str) and (cur_key.startswith("{file:") or cur_key == "local-ai-station"):
            options.pop("apiKey", None)

    models = _child(provider, "models")
    for m in entries:
        _opencode_model(_child(models, m["id"]), m, m.get("compat", compat))
    return updated


def _register_opencode(config: Config, entries: list[dict], compat: dict, path: Path | None = None) -> dict:
    target = path or opencode_path()
    try:
        if config.api_key:
            _write_key_file(config.key_file_path, config.api_key)
        original, raw = _load_json(target, dict)
        updated = apply_opencode(original, config, entries, compat)
        if updated == original and target.exists():
            return {"id": "opencode", "ok": True, "status": "ok", "path": str(target), "detail": "registered"}
        if has_plaintext_credential(original):
            return {
                "id": "opencode",
                "ok": False,
                "status": "error",
                "path": str(target),
                "error": "Config holds a plaintext credential; left untouched.",
            }
        backup = _write_json(target, raw, updated, trailing_newline=(raw.endswith("\n") if raw else True))
        detail = "updated" + (f", backup: {Path(backup).name}" if backup else "")
        return {"id": "opencode", "ok": True, "status": "ok", "path": str(target), "detail": detail, "changed": True}
    except Exception as exc:
        return {"id": "opencode", "ok": False, "status": "error", "path": str(target), "error": str(exc)}


# ---- Pi ----------------------------------------------------------------------


def _pi_model(entry: dict, m: dict, compat: dict) -> None:
    entry["name"] = m["name"]
    entry["reasoning"] = bool(compat["reasoning"])
    if compat["pi_thinking_level_map"] is not None:
        entry["thinkingLevelMap"] = dict(compat["pi_thinking_level_map"])
    else:
        entry.pop("thinkingLevelMap", None)
    entry["input"] = ["text", "image"] if m["vision"] else ["text"]
    entry["cost"] = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
    entry["contextWindow"] = m["context"]
    entry["maxTokens"] = m["output"]
    entry["compat"] = _compat_dict(compat)


def apply_pi(
    data: dict,
    config: Config,
    entries: list[dict],
    compat: dict,
) -> dict:
    updated = copy.deepcopy(data)
    updated.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
    provider = _child(_child(updated, "providers"), PROVIDER_ID)
    provider["name"] = PROVIDER_NAME
    provider["baseUrl"] = config.api_base_url
    provider["api"] = "openai-completions"
    if config.api_key:
        provider["apiKey"] = config.api_key
    else:
        cur_key = provider.get("apiKey")
        if not cur_key or cur_key in ("local-ai-station", f"!{ENV_KEY}"):
            provider["apiKey"] = "local"

    p_compat = _child(provider, "compat")
    p_compat["supportsReasoningEffort"] = compat["supportsReasoningEffort"]
    p_compat["supportsDeveloperRole"] = compat["supportsDeveloperRole"]
    p_compat["maxTokensField"] = compat["maxTokensField"]
    p_compat["supportsStore"] = compat["supportsStore"]
    if compat.get("thinkingFormat"):
        p_compat["thinkingFormat"] = compat["thinkingFormat"]
    else:
        p_compat.pop("thinkingFormat", None)

    models = provider.get("models")
    if models is None:
        models = []
        provider["models"] = models
    if not isinstance(models, list):
        raise ValueError("'models' must be a list")

    for m in entries:
        _pi_model(_entry(models, m["id"]), m, m.get("compat", compat))
    return updated


def _register_pi(
    config: Config,
    entries: list[dict],
    compat: dict,
    *,
    path: Path | None = None,
    must_exist: bool = False,
) -> dict:
    target = path or pi_path()
    try:
        if must_exist and not target.parent.is_dir():
            return {
                "id": "pi",
                "ok": False,
                "status": "missing",
                "path": str(target),
                "error": "Pi is not set up here",
            }
        original, raw = _load_json(target, dict)
        updated = apply_pi(original, config, entries, compat)
        if updated == original and target.exists():
            return {"id": "pi", "ok": True, "status": "ok", "path": str(target), "detail": "registered"}
        backup = _write_json(target, raw, updated, trailing_newline=(raw.endswith("\n") if raw else True))
        detail = "updated" + (f", backup: {Path(backup).name}" if backup else "")
        return {"id": "pi", "ok": True, "status": "ok", "path": str(target), "detail": detail, "changed": True}
    except Exception as exc:
        return {"id": "pi", "ok": False, "status": "error", "path": str(target), "error": str(exc)}


# ---- Copilot in VS Code (chatLanguageModels.json) ----------------------------


def _copilot_model(entry: dict, m: dict, compat: dict, base_url: str) -> None:
    entry["name"] = m["name"]
    entry["url"] = f"{base_url}/chat/completions"
    entry["toolCalling"] = True
    entry["vision"] = m["vision"]
    entry["contextWindow"] = m["context"]
    entry["maxOutputTokens"] = m["output"]
    entry["thinking"] = bool(compat["reasoning"])
    if compat["supportsReasoningEffort"] and compat["reasoning_levels"]:
        entry["supportsReasoningEffort"] = list(compat["reasoning_levels"])
        entry["reasoningEffortFormat"] = "chat-completions"
    else:
        entry.pop("supportsReasoningEffort", None)
        entry.pop("reasoningEffortFormat", None)


def apply_copilot(
    groups: list,
    config: Config,
    entries: list[dict],
    compat: dict,
) -> list:
    updated = copy.deepcopy(groups)
    group = next(
        (
            item
            for item in updated
            if isinstance(item, dict)
            and item.get("name") == PROVIDER_NAME
            and item.get("vendor") == "customendpoint"
        ),
        None,
    )
    if group is None:
        group = {"name": PROVIDER_NAME, "vendor": "customendpoint"}
        updated.append(group)
    group["apiType"] = "chat-completions"
    models = group.get("models")
    if not isinstance(models, list):
        models = []
        group["models"] = models
    for m in entries:
        _copilot_model(_entry(models, m["id"]), m, compat, config.api_base_url)
    return updated


def _register_copilot(
    config: Config,
    entries: list[dict],
    compat: dict,
    *,
    folders: list[Path] | None = None,
) -> dict:
    targets = copilot_dirs() if folders is None else folders
    if not targets:
        return {
            "id": "copilot",
            "ok": False,
            "status": "missing",
            "path": "chatLanguageModels.json",
            "error": "VS Code is not set up here",
        }
    results = []
    for folder in targets:
        target = folder / "chatLanguageModels.json"
        try:
            original, raw = _load_json(target, list)
            updated = apply_copilot(original, config, entries, compat)
            if updated == original and target.exists():
                results.append({"ok": True, "status": "ok", "path": str(target), "detail": "registered"})
            else:
                backup = _write_json(target, raw, updated, trailing_newline=(raw.endswith("\n") if raw else True))
                detail = "updated" + (f", backup: {Path(backup).name}" if backup else "")
                results.append({"ok": True, "status": "ok", "path": str(target), "detail": detail, "changed": True})
        except Exception as exc:
            results.append({"ok": False, "status": "error", "path": str(target), "error": str(exc)})
    worst = next((r for state in ("error", "missing") for r in results if r["status"] == state), results[0])
    combined = {"id": "copilot", **worst, "path": "; ".join(r["path"] for r in results)}
    if any(r.get("changed") for r in results):
        combined["changed"] = True
    return combined


# ---- DeepSeek Harness (cordis.patch.yml + .env, pure stdlib) -----------------


def deepseek_provider(config: Config, entries: list[dict], compat: dict) -> dict:
    provider: dict = {
        "displayName": PROVIDER_NAME,
        "api": "openai-completions",
        "baseURL": config.api_base_url,
        "apiKeyEnv": ENV_KEY,
    }
    if compat["supportsReasoningEffort"] and compat.get("default_effort"):
        provider["reasoning"] = compat["default_effort"]
    provider["compat"] = _compat_dict(compat)

    efforts = dict(compat["reasoning_map"]) if compat["supportsReasoningEffort"] else {}
    models = []
    for m in entries:
        row: dict = {
            "id": m["id"],
            "name": m["name"],
            "contextWindow": m["context"],
            "maxTokens": m["output"],
            "input": ["text", "image"] if m["vision"] else ["text"],
        }
        if efforts:
            row["reasoningEfforts"] = dict(efforts)
        models.append(row)
    provider["models"] = models
    return provider


def _yaml_scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict) and not value:
        return "{}"
    if isinstance(value, list) and not value:
        return "[]"
    text = str(value)
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", text) and text.lower() not in (
        "true", "false", "null", "yes", "no", "on", "off", "y", "n", "~",
    ):
        return text
    return json.dumps(text, ensure_ascii=False)


def _yaml_lines(value, indent: int) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = _yaml_scalar(key)
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}{key_text}:")
                lines += _yaml_lines(item, indent + 2)
            else:
                lines.append(f"{pad}{key_text}: {_yaml_scalar(item)}")
    else:
        for item in value:
            if isinstance(item, dict) and item:
                nested = _yaml_lines(item, indent + 2)
                nested[0] = f"{pad}- {nested[0].lstrip()}"
                lines += nested
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    return lines


_YAML_KEY = re.compile(r"^(?P<lead>\s*(?:-\s+)?)(?P<key>[^\s:#'\"][^:#]*?|\"[^\"]*\"|'[^']*')\s*:(?:\s+(?P<rest>.*))?$")


def _meaningful(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _strip_yaml_comment(text: str) -> str:
    in_single = False
    in_double = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            if ch == "'" and i + 1 < n and text[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#" and (i == 0 or text[i - 1] in (" ", "\t")):
                return text[:i].rstrip()
        i += 1
    return text.rstrip()


def _key_at(line: str) -> tuple[int, str, str] | None:
    match = _YAML_KEY.match(line)
    if not match:
        return None
    rest = _strip_yaml_comment((match.group("rest") or "").strip())
    return len(match.group("lead")), match.group("key").strip("'\""), rest


def _block_end(lines: list[str], start: int, indent: int, stop: int) -> int:
    end = start + 1
    for index in range(start + 1, stop):
        if not _meaningful(lines[index]):
            continue
        if _indent(lines[index]) <= indent:
            break
        end = index + 1
    return end


def _find_key(lines: list[str], start: int, stop: int, indent: int, key: str) -> int | None:
    for index in range(start, stop):
        if _meaningful(lines[index]):
            found = _key_at(lines[index])
            if found and found[0] == indent and found[1] == key:
                return index
    return None


def _child_indent(lines: list[str], line: int, end: int, parent_indent: int) -> int:
    for index in range(line + 1, end):
        if _meaningful(lines[index]):
            return _indent(lines[index])
    return parent_indent + 2


def _open_block(lines: list[str], index: int, indent: int, key: str) -> None:
    found = _key_at(lines[index])
    rest = found[2] if found else ""
    if rest in ("{}", "", "null", "~"):
        match = _YAML_KEY.match(lines[index])
        lead = match.group("lead") if match and len(match.group("lead")) == indent else " " * indent
        lines[index] = f"{lead}{key}:"
        return
    raise ValueError(f"'{key}' is written inline; AI Station only edits block style.")


def apply_deepseek(text: str, provider: dict) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    if [line.strip() for line in lines if _meaningful(line)] == ["[]"]:
        lines = [line for line in lines if line.strip() != "[]"]
    items = [index for index, line in enumerate(lines) if re.match(r"-(\s|$)", line)]
    if any(_meaningful(line) and _indent(line) == 0 and not line.startswith("-") for line in lines):
        raise ValueError("The patch file is not a list of plugin entries; it is left as it is")
    entry = None
    for position, start in enumerate(items):
        stop = items[position + 1] if position + 1 < len(items) else len(lines)
        names = {}
        for index in range(start, stop):
            found = _key_at(lines[index]) if _meaningful(lines[index]) else None
            if found and found[0] == 2 and found[1] in ("id", "name"):
                names[found[1]] = found[2].strip("'\"")
        if names.get("id") == DSH_PLUGIN_ID or ("id" not in names and names.get("name") == DSH_PLUGIN_NAME):
            entry = (start, stop)

    block = _yaml_lines({PROVIDER_ID: provider}, 0)

    def placed(indent: int) -> list[str]:
        return [" " * indent + line for line in block]

    if entry is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [
            f"- id: {DSH_PLUGIN_ID}",
            f"  name: {_yaml_scalar(DSH_PLUGIN_NAME)}",
            "  config:",
            "    providers:",
            *placed(6),
        ]
        return newline.join(lines) + newline
    start, stop = entry
    config_idx = _find_key(lines, start, stop, 2, "config")
    if config_idx is None:
        end = _block_end(lines, start, 0, stop)
        lines[end:end] = ["  config:", "    providers:", *placed(6)]
        return newline.join(lines) + newline
    _open_block(lines, config_idx, 2, "config")
    config_end = _block_end(lines, config_idx, 2, stop)
    inner = _child_indent(lines, config_idx, config_end, 2)
    providers = _find_key(lines, config_idx + 1, config_end, inner, "providers")
    if providers is None:
        lines[config_end:config_end] = [" " * inner + "providers:", *placed(inner + 2)]
        return newline.join(lines) + newline
    _open_block(lines, providers, inner, "providers")
    providers_end = _block_end(lines, providers, inner, stop)
    child = _child_indent(lines, providers, providers_end, inner)
    own = _find_key(lines, providers + 1, providers_end, child, PROVIDER_ID)
    if own is None:
        lines[providers_end:providers_end] = placed(child)
    else:
        lines[own:_block_end(lines, own, child, stop)] = placed(child)
    return newline.join(lines) + newline


def apply_dotenv(text: str, name: str, value: str) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = [line for line in text.splitlines() if not re.match(rf"\s*(export\s+)?{re.escape(name)}\s*=", line)]
    if value:
        lines.append(f"{name}={value}")
    return newline.join(lines) + newline if lines else ""


def _register_deepseek(
    config: Config,
    entries: list[dict],
    compat: dict,
    *,
    home: Path | None = None,
) -> dict:
    dsh_home = home or deepseek_home()
    target = deepseek_path(dsh_home)
    try:
        if not target.parent.is_dir():
            return {
                "id": "deepseek",
                "ok": False,
                "status": "missing",
                "path": str(target),
                "error": "DeepSeek Harness is not set up here",
            }
        text = target.read_text(encoding="utf-8-sig") if target.exists() else ""
        updated = apply_deepseek(text, deepseek_provider(config, entries, compat))
        env_path = dsh_home / ".env"
        env_text = env_path.read_text(encoding="utf-8-sig") if env_path.exists() else ""
        env_updated = apply_dotenv(env_text, ENV_KEY, config.api_key or "local")
        if updated == text and env_updated == env_text:
            return {"id": "deepseek", "ok": True, "status": "ok", "path": str(target), "detail": "registered"}
        backup = _write_text(target, text, updated) if updated != text else None
        if env_updated != env_text:
            env_path.write_text(env_updated, encoding="utf-8", newline="")
            if os.name != "nt":
                os.chmod(env_path, 0o600)
        detail = "updated" + (f", backup: {Path(backup).name}" if backup else "")
        return {"id": "deepseek", "ok": True, "status": "ok", "path": str(target), "detail": detail, "changed": True}
    except Exception as exc:
        return {"id": "deepseek", "ok": False, "status": "error", "path": str(target), "error": str(exc)}


# ---- Orchestration & status --------------------------------------------------


def _virtual_entries(aliases):
    from .routing import ALIASES
    for alias in aliases:
        # A virtual ID can switch families. Avoid sending family-specific controls.
        compat = family_compat("local")
        compat["reasoning"] = alias["id"] == "station/reasoning" and alias["reasoning"]
        context = min(131072, alias["context"] or 32768)
        yield dict(id=alias["id"], name=f"{ALIASES[alias['id']]} (AI Station)",
                   context=context, output=min(OUTPUT_LIMIT, context // 4),
                   vision=alias["vision"] and alias["id"] in ("station/auto", "station/vision"),
                   family="virtual", compat=compat)


def sync_agents(
    config: Config,
    model_id: str,
    context: int,
    *,
    library=None,
    subagent_ctx: int = 0,
    aliases: list[dict] | None = None,
    opencode_file: Path | None = None,
    pi_file: Path | None = None,
    t3_dir: Path | None = None,
    deepseek_dir: Path | None = None,
    copilot_folders: list[Path] | None = None,
) -> list[dict]:
    """Register the active model and optional routes in user-selected coding agents (never touches unselected agents).

    T3 Code drives OpenCode and Pi, so selecting `t3code` keeps OpenCode (and Pi when installed) synced.
    """
    if not config.register_clients or not config.agents:
        return []

    config = config.for_model(catalog.resolve_model_id(model_id))
    chosen = set(config.agents)
    spec = catalog.get_model(model_id, library) or {}
    family = str(spec.get("family") or "gemma4")
    title = str(spec.get("title") or model_id)
    local_meta = spec.get("local_meta") if isinstance(spec.get("local_meta"), dict) else None
    compat = family_compat(family, local_meta=local_meta, reasoning_effort=config.reasoning_effort)
    entries = _model_entries(
        model_id,
        context,
        family=compat["family"],
        title=title,
        vision=config.vision,
        library=library,
        subagent_ctx=subagent_ctx,
    )

    for entry in entries:
        entry["engine"] = spec.get("engine")

    use_opencode = bool(chosen & {"opencode", "t3code"})
    use_pi = bool(chosen & {"pi", "t3code"})

    routed_entries = entries + list(_virtual_entries(aliases or []))
    oc_res = _register_opencode(config, routed_entries, compat, path=opencode_file) if use_opencode else None
    pi_res = (
        _register_pi(config, routed_entries, compat, path=pi_file, must_exist=("pi" not in chosen))
        if use_pi
        else None
    )

    by_id: dict[str, dict] = {}
    if "t3code" in chosen:
        t3 = t3_dir or t3_home()
        if not t3.is_dir():
            by_id["t3code"] = {
                "id": "t3code",
                "ok": False,
                "status": "missing",
                "path": str(t3),
                "error": "T3 Code is not set up here",
            }
        else:
            usable = [
                label
                for label, res in (("OpenCode", oc_res), ("Pi", pi_res))
                if res is not None and res.get("ok")
            ]
            by_id["t3code"] = {
                "id": "t3code",
                "ok": bool(usable),
                "status": "ok" if usable else "error",
                "path": str(t3),
                "detail": f"through {' and '.join(usable)}" if usable else "needs OpenCode or Pi",
            }
    if "opencode" in chosen and oc_res is not None:
        by_id["opencode"] = oc_res
    if "pi" in chosen and pi_res is not None:
        by_id["pi"] = pi_res
    if "deepseek" in chosen:
        by_id["deepseek"] = _register_deepseek(config, entries, compat, home=deepseek_dir)
    if "copilot" in chosen:
        by_id["copilot"] = _register_copilot(config, entries, compat, folders=copilot_folders)

    return [by_id[aid] for aid in AGENT_IDS if aid in by_id]


def _is_loopback_url(url: str) -> bool:
    low = str(url or "").strip().lower()
    return (
        low.startswith("http://127.0.0.1:")
        or low.startswith("http://localhost:")
        or low.startswith("https://127.0.0.1:")
        or low.startswith("https://localhost:")
    )


def _is_legacy_managed_provider(pid: str, provider: dict, sources: set[str], *, url_key: str) -> bool:
    if not isinstance(provider, dict):
        return False
    name = str(provider.get("name") or "").strip()
    if url_key == "options.baseURL":
        opts = provider.get("options")
        url = str(opts.get("baseURL") or "") if isinstance(opts, dict) else ""
    else:
        url = str(provider.get(url_key) or "")
    if not _is_loopback_url(url):
        return False
    if "qwen-station" in sources and pid == "vllm" and name.lower().startswith("qwen station"):
        return True
    if "inkling-station" in sources and pid == "inkling" and name.lower() == "inkling station":
        return True
    return False


def remove_deepseek_providers(text: str, provider_ids: set[str]) -> str:
    """Remove legacy station-owned provider blocks (e.g. qwen-station, inkling-station) from cordis.patch.yml."""
    if not text or not provider_ids:
        return text
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    items = [index for index, line in enumerate(lines) if re.match(r"-(\s|$)", line)]
    entry = None
    for position, start in enumerate(items):
        stop = items[position + 1] if position + 1 < len(items) else len(lines)
        names = {}
        for index in range(start, stop):
            found = _key_at(lines[index]) if _meaningful(lines[index]) else None
            if found and found[0] == 2 and found[1] in ("id", "name"):
                names[found[1]] = found[2].strip("'\"")
        if names.get("id") == DSH_PLUGIN_ID or ("id" not in names and names.get("name") == DSH_PLUGIN_NAME):
            entry = (start, stop)
    if entry is None:
        return text
    start, stop = entry
    config_idx = _find_key(lines, start, stop, 2, "config")
    if config_idx is None:
        return text
    config_end = _block_end(lines, config_idx, 2, stop)
    inner = _child_indent(lines, config_idx, config_end, 2)
    providers = _find_key(lines, config_idx + 1, config_end, inner, "providers")
    if providers is None:
        return text
    providers_end = _block_end(lines, providers, inner, stop)
    child = _child_indent(lines, providers, providers_end, inner)
    changed = False
    for pid in sorted(provider_ids):
        providers_end = _block_end(lines, providers, inner, len(lines))
        found_idx = _find_key(lines, providers + 1, providers_end, child, pid)
        if found_idx is not None:
            end_idx = _block_end(lines, found_idx, child, providers_end)
            del lines[found_idx:end_idx]
            changed = True
    if not changed:
        return text
    return newline.join(lines) + newline


def migrate_legacy_agent_configs(
    config: Config,
    *,
    sources: list[str],
    model_id: str,
    context: int = 0,
    library=None,
    opencode_file: Path | None = None,
    pi_file: Path | None = None,
    t3_dir: Path | None = None,
    deepseek_dir: Path | None = None,
    copilot_folders: list[Path] | None = None,
) -> list[dict]:
    """Cleanly migrate legacy Qwen Station / Inkling Station agent entries to AI Station.

    Only touches opted-in agents in `config.agents`, saves dated backups before editing,
    preserves user-owned or remote providers untouched, and registers the new `ai-station`
    provider immediately.
    """
    if not config.register_clients or not config.agents:
        return []
    src_set = {str(s).strip().lower() for s in sources if s}
    if not src_set:
        return []

    resolved_mid = catalog.resolve_model_id(model_id or config.model)
    model_cfg = config.for_model(resolved_mid)
    spec = catalog.get_model(resolved_mid, library) or {}
    eff_ctx = int(context or model_cfg.context_size or spec.get("context") or 131_072)
    eff_sub_ctx = 0
    if model_cfg.main_first and model_cfg.slots > 1:
        eff_sub_ctx = (
            int(model_cfg.subagent_context)
            if model_cfg.subagent_context
            else min(eff_ctx, max(65536, ((eff_ctx // 2) // 8192) * 8192))
        )
    api_id = catalog.model_api_id(resolved_mid, library)
    sub_id = catalog.subagent_api_id(resolved_mid, library)
    chosen = set(model_cfg.agents)

    # 1. Clean legacy managed entries from OpenCode (and remap top-level default model slug)
    if chosen & {"opencode", "t3code"}:
        oc_path = opencode_file or opencode_path()
        if oc_path.is_file():
            try:
                original, raw = _load_json(oc_path, dict)
                if not has_plaintext_credential(original):
                    updated = copy.deepcopy(original)
                    provs = updated.get("provider")
                    removed_pids: set[str] = set()
                    if isinstance(provs, dict):
                        for pid in list(provs.keys()):
                            if _is_legacy_managed_provider(pid, provs[pid], src_set, url_key="options.baseURL"):
                                del provs[pid]
                                removed_pids.add(pid)
                    if removed_pids:
                        for top_key in ("model", "small_model"):
                            cur_val = updated.get(top_key)
                            if isinstance(cur_val, str) and "/" in cur_val:
                                prefix, suffix = cur_val.split("/", 1)
                                if prefix in removed_pids and suffix:
                                    mapped_id = sub_id if (suffix.endswith("-subagent") and eff_sub_ctx > 0) else api_id
                                    updated[top_key] = f"{PROVIDER_ID}/{mapped_id}"
                        _write_json(oc_path, raw, updated, trailing_newline=(raw.endswith("\n") if raw else True))
            except Exception:
                pass

    # 2. Clean legacy managed entries from Pi
    if chosen & {"pi", "t3code"}:
        p_path = pi_file or pi_path()
        if p_path.is_file():
            try:
                original, raw = _load_json(p_path, dict)
                updated = copy.deepcopy(original)
                provs = updated.get("providers")
                removed = False
                if isinstance(provs, dict):
                    for pid in list(provs.keys()):
                        if _is_legacy_managed_provider(pid, provs[pid], src_set, url_key="baseUrl"):
                            del provs[pid]
                            removed = True
                if removed:
                    _write_json(p_path, raw, updated, trailing_newline=(raw.endswith("\n") if raw else True))
            except Exception:
                pass

    # 3. Clean legacy managed entries from DeepSeek Harness
    if "deepseek" in chosen:
        dsh_home = deepseek_dir or deepseek_home()
        dsh_path = deepseek_path(dsh_home)
        if dsh_path.is_file():
            try:
                legacy_dsh = set()
                if "qwen-station" in src_set:
                    legacy_dsh.add("qwen-station")
                if "inkling-station" in src_set:
                    legacy_dsh.add("inkling-station")
                raw_text = dsh_path.read_text(encoding="utf-8-sig")
                cleaned = remove_deepseek_providers(raw_text, legacy_dsh)
                if cleaned != raw_text:
                    _write_text(dsh_path, raw_text, cleaned)
            except Exception:
                pass

    # 4. Clean legacy managed customendpoint groups from VS Code Copilot
    if "copilot" in chosen:
        legacy_names = set()
        if "qwen-station" in src_set:
            legacy_names.add("Qwen Station")
        if "inkling-station" in src_set:
            legacy_names.add("Inkling Station")
        for folder in (copilot_dirs() if copilot_folders is None else copilot_folders):
            target = folder / "chatLanguageModels.json"
            if not target.is_file():
                continue
            try:
                original, raw = _load_json(target, list)
                filtered = [
                    item for item in original
                    if not (
                        isinstance(item, dict)
                        and item.get("vendor") == "customendpoint"
                        and item.get("name") in legacy_names
                    )
                ]
                if filtered != original:
                    _write_json(target, raw, filtered, trailing_newline=(raw.endswith("\n") if raw else True))
            except Exception:
                pass

    # 5. Register the clean `ai-station` provider immediately across all opted-in agents
    return sync_agents(
        model_cfg,
        resolved_mid,
        eff_ctx,
        library=library,
        subagent_ctx=eff_sub_ctx,
        opencode_file=opencode_file,
        pi_file=pi_file,
        t3_dir=t3_dir,
        deepseek_dir=deepseek_dir,
        copilot_folders=copilot_folders,
    )


def agent_status(config: Config, results: list[dict] | None = None) -> list[dict]:
    """Read-only status summary of supported coding agents, enriched with the latest sync result."""
    cp_dirs = copilot_dirs()
    paths = {
        "t3code": (t3_home(), t3_home().is_dir()),
        "opencode": (opencode_path(), opencode_path().is_file() or opencode_path().parent.is_dir()),
        "pi": (pi_path(), pi_path().is_file() or pi_path().parent.is_dir()),
        "deepseek": (deepseek_path(), deepseek_path().parent.is_dir()),
        "copilot": (
            cp_dirs[0] / "chatLanguageModels.json" if cp_dirs else Path("chatLanguageModels.json"),
            bool(cp_dirs),
        ),
    }
    by_id = {str(r.get("id")): r for r in (results or []) if isinstance(r, dict) and r.get("id")}
    out = []
    for aid in AGENT_IDS:
        meta = AGENT_META[aid]
        p, exists = paths[aid]
        res = by_id.get(aid) or {}
        out.append({
            "id": aid,
            "label": meta["label"],
            "note": meta["note"],
            "enabled": aid in config.agents,
            "config_exists": exists,
            "path": str(res.get("path") or p),
            "sync_status": str(res.get("status") or ""),
            "sync_detail": str(res.get("detail") or ""),
            "sync_error": str(res.get("error") or ""),
        })
    return out
