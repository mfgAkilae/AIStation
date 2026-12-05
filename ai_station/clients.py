"""Opt-in coding agent registration (T3 Code, OpenCode, Pi, DeepSeek Harness, VS Code Copilot).

Strictly opt-in: no agent config file is created or modified unless its ID is in `config.agents`.
Adapts compat flags automatically to the active model family (e.g. Gemma 4 disables reasoning_effort;
Qwen4 sets OpenCode 6-hour header timeout).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from . import catalog
from .config import AGENT_IDS, OUTPUT_LIMIT, Config
from .engines import qwen4 as qwen4_engine

PROVIDER_ID = "ai-station"
PROVIDER_NAME = "AI Station"
ENV_KEY = "AI_STATION_API_KEY"

AGENT_META: dict[str, dict] = {
    "t3code": {"id": "t3code", "label": "T3 Code", "note": "Local OpenAI-compatible provider in T3 Code"},
    "opencode": {"id": "opencode", "label": "OpenCode", "note": "~/.config/opencode/opencode.json"},
    "pi": {"id": "pi", "label": "Pi", "note": "~/.pi/agent/models.json"},
    "deepseek": {"id": "deepseek", "label": "DeepSeek Harness", "note": "~/.dsh/config.yaml"},
    "copilot": {"id": "copilot", "label": "GitHub Copilot (VS Code)", "note": "VS Code user settings.json"},
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} is not a JSON object")
    return raw


def _write_json_verified(path: Path, data: dict) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(path, payload)
    # Readback verification
    json.loads(path.read_text(encoding="utf-8"))


def _t3code_path() -> Path:
    if os.name == "nt":
        return Path.home() / ".t3" / "userdata" / "providers.json"
    return Path.home() / ".t3" / "userdata" / "providers.json"


def _opencode_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "opencode" / "opencode.json"


def _pi_path() -> Path:
    return Path.home() / ".pi" / "agent" / "models.json"


def _deepseek_path() -> Path:
    return Path.home() / ".dsh" / "config.yaml"


def _copilot_path() -> Path:
    if os.name == "nt":
        appdata = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return appdata / "Code" / "User" / "settings.json"
    cfg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return cfg / "Code" / "User" / "settings.json"


def _family_compat(family: str) -> dict:
    if family == "gemma4":
        return {
            "supportsDeveloperRole": True,
            "supportsReasoningEffort": False,
            "supportsStore": False,
            "reasoning_levels": [],
        }
    if family == "inkling":
        return {
            "supportsDeveloperRole": True,
            "supportsReasoningEffort": True,
            "supportsStore": False,
            "reasoning_levels": ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
        }
    return {
        "supportsDeveloperRole": True,
        "supportsReasoningEffort": True,
        "supportsStore": False,
        "reasoning_levels": ["low", "medium", "high", "xhigh"],
    }


def _model_entries(
    model_id: str,
    context: int,
    *,
    family: str,
    title: str,
    vision: bool,
    subagent_ctx: int = 0,
) -> list[dict]:
    api_id = catalog.model_api_id(model_id)
    sub_id = catalog.subagent_api_id(model_id)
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


def _register_opencode(config: Config, entries: list[dict], family: str) -> dict:
    path = _opencode_path()
    data = _read_json(path)
    providers = data.setdefault("provider", {})
    if not isinstance(providers, dict):
        return {"id": "opencode", "ok": False, "path": str(path), "error": "Invalid 'provider' block in opencode.json"}

    existing = providers.get(PROVIDER_ID)
    if isinstance(existing, dict):
        old_url = (existing.get("options") or {}).get("baseURL", "")
        if old_url and "127.0.0.1" not in old_url and "localhost" not in old_url and str(config.api_port) not in old_url:
            return {"id": "opencode", "ok": False, "path": str(path), "error": "Existing 'ai-station' provider points to a remote host; left untouched."}

    models_map: dict[str, dict] = {}
    for m in entries:
        modalities = ["text", "image"] if m["vision"] else ["text"]
        models_map[m["id"]] = {
            "name": m["name"],
            "limit": {"context": m["context"], "output": m["output"]},
            "modalities": {"input": modalities, "output": ["text"]},
        }

    options: dict = {
        "baseURL": config.api_base_url,
        "apiKey": f"{{file:{config.key_file_path}}}" if config.api_key else "local-ai-station",
    }
    if family == "qwen4":
        old_opts = existing.get("options") if isinstance(existing, dict) else {}
        if not isinstance(old_opts, dict) or "headersTimeout" not in old_opts:
            options["headersTimeout"] = qwen4_engine.CODING_TIMEOUT_SECONDS * 1000

    providers[PROVIDER_ID] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": PROVIDER_NAME,
        "options": options,
        "models": models_map,
    }
    _write_json_verified(path, data)
    return {"id": "opencode", "ok": True, "path": str(path)}


def _register_pi(config: Config, entries: list[dict], family: str) -> dict:
    path = _pi_path()
    data = _read_json(path)
    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        return {"id": "pi", "ok": False, "path": str(path), "error": "Invalid 'providers' block in models.json"}

    compat = _family_compat(family)
    models_list = []
    for m in entries:
        models_list.append({
            "id": m["id"],
            "name": m["name"],
            "reasoning": True,
            "input": ["text", "image"] if m["vision"] else ["text"],
            "contextWindow": m["context"],
            "maxTokens": m["output"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "compat": {
                "supportsDeveloperRole": compat["supportsDeveloperRole"],
                "supportsReasoningEffort": compat["supportsReasoningEffort"],
                "supportsStore": compat["supportsStore"],
            },
        })

    providers[PROVIDER_ID] = {
        "baseUrl": config.api_base_url,
        "api": "openai-completions",
        "apiKey": f"!{ENV_KEY}" if config.api_key else "local-ai-station",
        "models": models_list,
    }
    _write_json_verified(path, data)
    return {"id": "pi", "ok": True, "path": str(path)}


def _register_t3code(config: Config, entries: list[dict], family: str) -> dict:
    path = _t3code_path()
    data = _read_json(path)
    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        return {"id": "t3code", "ok": False, "path": str(path), "error": "Invalid T3 Code providers.json"}
    compat = _family_compat(family)
    providers[PROVIDER_ID] = {
        "name": PROVIDER_NAME,
        "kind": "openai-compatible",
        "baseUrl": config.api_base_url,
        "apiKeyEnv": ENV_KEY if config.api_key else "",
        "supportsReasoningEffort": compat["supportsReasoningEffort"],
        "models": [
            {"id": m["id"], "name": m["name"], "contextWindow": m["context"], "maxTokens": m["output"]}
            for m in entries
        ],
    }
    _write_json_verified(path, data)
    return {"id": "t3code", "ok": True, "path": str(path)}


def _register_copilot(config: Config, entries: list[dict], family: str) -> dict:
    del family
    path = _copilot_path()
    data = _read_json(path)
    custom = data.setdefault("github.copilot.chat.customOAIModels", {})
    if not isinstance(custom, dict):
        return {"id": "copilot", "ok": False, "path": str(path), "error": "Unexpected customOAIModels type"}
    for m in entries:
        custom[m["id"]] = {
            "name": m["name"],
            "url": f"{config.api_base_url}/chat/completions",
            "toolCalling": True,
            "vision": m["vision"],
            "thinking": True,
            "maxInputTokens": max(8192, m["context"] - m["output"]),
            "maxOutputTokens": m["output"],
            "requiresAPIKey": bool(config.api_key),
        }
    _write_json_verified(path, data)
    return {"id": "copilot", "ok": True, "path": str(path)}


def _register_deepseek(config: Config, entries: list[dict], family: str) -> dict:
    del family
    path = _deepseek_path()
    primary = entries[0]
    block = (
        f"# BEGIN AI-STATION\n"
        f"provider: {PROVIDER_ID}\n"
        f"base_url: {config.api_base_url}\n"
        f"model: {primary['id']}\n"
        f"context_window: {primary['context']}\n"
        f"# END AI-STATION\n"
    )
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    pattern = re.compile(r"# BEGIN AI-STATION\n.*?# END AI-STATION\n?", re.S)
    if pattern.search(existing):
        updated = pattern.sub(block, existing)
    else:
        sep = "\n" if existing and not existing.endswith("\n") else ""
        updated = existing + sep + block
    _atomic_write_text(path, updated)
    return {"id": "deepseek", "ok": True, "path": str(path)}


_HANDLERS = {
    "t3code": _register_t3code,
    "opencode": _register_opencode,
    "pi": _register_pi,
    "deepseek": _register_deepseek,
    "copilot": _register_copilot,
}


def sync_agents(
    config: Config,
    model_id: str,
    context: int,
    *,
    library=None,
    subagent_ctx: int = 0,
) -> list[dict]:
    """Register the active model only in user-selected coding agents (never touches unselected agents)."""
    if not config.register_clients or not config.agents:
        return []
    spec = catalog.get_model(model_id, library) or {}
    family = str(spec.get("family") or "gemma4")
    title = str(spec.get("title") or model_id)
    entries = _model_entries(
        model_id, context,
        family=family, title=title, vision=config.vision, subagent_ctx=subagent_ctx,
    )
    results: list[dict] = []
    for agent_id in config.agents:
        if agent_id not in _HANDLERS:
            continue
        try:
            results.append(_HANDLERS[agent_id](config, entries, family))
        except Exception as exc:
            results.append({"id": agent_id, "ok": False, "error": str(exc)})
    return results


def agent_status(config: Config) -> list[dict]:
    """Read-only status summary of supported coding agents."""
    paths = {
        "t3code": _t3code_path(),
        "opencode": _opencode_path(),
        "pi": _pi_path(),
        "deepseek": _deepseek_path(),
        "copilot": _copilot_path(),
    }
    out = []
    for aid in AGENT_IDS:
        meta = AGENT_META[aid]
        p = paths[aid]
        out.append({
            "id": aid,
            "label": meta["label"],
            "note": meta["note"],
            "enabled": aid in config.agents,
            "config_exists": p.is_file(),
            "path": str(p),
        })
    return out
