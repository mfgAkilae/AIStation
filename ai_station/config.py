"""Unified configuration, paths, sibling-station discovery, and tuning defaults for AI Station."""

from __future__ import annotations

import copy
import ipaddress
import json
import logging
import os
import re
import shutil
import string
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from . import converted, installer
from .gguf_meta import LocalLibrary, scan_local_library

LOG = logging.getLogger("ai-station")
_SETTINGS_LOCK = threading.Lock()
_CONFIG_LOCK = threading.RLock()

APP_TITLE = "AI Station"
CONFIG_NAME = "ai-station.json"
DEFAULT_API_PORT = 8003
DEFAULT_STATION_PORT = 8013
OUTPUT_LIMIT = 32768
GEMMA_AUTO_REASONING_BUDGET = 4096
MAX_SLOTS = 8
MAX_LLAMA_SLOTS = 4
MAX_DRAFT_TOKENS = 16
MAX_RAM_CACHE_GIB = 128
MAX_POOL_RAM_GIB = 2048
MIN_POOL_RESERVE_MIB = 256
MAX_POOL_RESERVE_MIB = 8192
MAX_IDLE_UNLOAD_MINUTES = 1440
MAX_BASALT_CONVERSATION_CACHE_GIB = 256
MAX_STRATA_VRAM_RESERVE_MIB = 8192
MIN_FIT_CONTEXT = 8192
NATIVE_MAX_CONTEXT = 1_048_576
MIN_SUBAGENT_CONTEXT = 32768
MAX_SUBAGENT_CONTEXT = 262_144

AGENT_IDS: tuple[str, ...] = ("t3code", "opencode", "pi", "deepseek", "copilot")
LOCAL_HOST = "127.0.0.1"
ANY_HOST = "0.0.0.0"
KEY_FILE = "api-key"
API_KEY_PATTERN = re.compile(r"[A-Za-z0-9._~+/=-]{8,128}")

VALID_BACKENDS: tuple[str, ...] = ("auto", "cuda", "vulkan", "rocm")
VALID_REASONING_EFFORTS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
QWEN4_PROFILES: tuple[str, ...] = ("coding", "coding-ram", "coding-agents", "throughput")
BASALT_MEMORY_MODES: tuple[str, ...] = ("auto", "ram", "ssd")
BASALT_LOOP_MODES: tuple[str, ...] = ("off", "t2", "t3", "t3_cd")
BASALT_KV_MODES: tuple[str, ...] = ("auto", "int8", "nvfp4", "fp8", "fp16")
BASALT_DRAFTER_MODES: tuple[str, ...] = ("auto", "dmtp", "dflash2", "mtp")
BASALT_TAIL_SKIP_MODES: tuple[int, ...] = (0, 7, 6)
MAX_BASALT_ROUTE_PRIOR: float = 16.0
STRATA_KV_MODES: tuple[str, ...] = ("auto", "int8", "k8v4", "q4_0", "fp16", "fp8")
GLIMMER_KV_MODES: tuple[str, ...] = ("auto", "q4_1", "q4_0", "q5_0", "q8_0", "fp16")
STRATA_PLE_MODES: tuple[str, ...] = ("auto", "q4", "q8")
STRATA_PLE_IO_MODES: tuple[str, ...] = ("auto", "mmap", "ram", "direct")
STRATA_LOOP_MODES: tuple[str, ...] = ("off", "t2")
STRATA_DRAFTING_MODES: tuple[str, ...] = ("auto", "mtp", "dflash2", "off")
AUTOTUNE_MODES: tuple[str, ...] = ("balanced", "max_context", "max_speed", "custom")
Q27_SPEC_MODES: tuple[str, ...] = ("dspine", "dflash2", "none")
Q27_KV_TYPES: tuple[str, ...] = ("nvfp4", "fp8")
DRAFT_SAMPLING_MODES: tuple[str, ...] = ("probabilistic", "greedy")
REASONING_MODES: tuple[str, ...] = ("auto", "on", "off")
TEMPLATE_MODES: tuple[str, ...] = ("embedded", "canonical")
GEMMA_SPEC_MODES: tuple[str, ...] = ("auto", "draft-mtp", "ngram-mod,draft-mtp", "draft-dflash", "ngram-mod", "none")

KV_CACHE_CHOICES: tuple[str, ...] = (
    "auto",
    "nvfp4/nvfp4",
    "f8_e4m3/nvfp4",
    "q8_0/nvfp4",
    "f8_e4m3/f8_e4m3",
    "q8_0/q4_0",
    "q4_0/q4_0",
    "iq4_nl/iq4_nl",
    "q8_0/q8_0",
    "f16/f16",
)

KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "f8_e4m3": 1.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
    "nvfp4": 36.0 / 64.0,
}

GEMMA_TUNING_PROFILES: dict[str, dict] = {
    "auto": {
        "label": "Auto (per model)",
        "short": "Auto",
        "description": "Applies each Gemma 4 model's optimal profile (Creative for prose fine-tunes, Coding for official instruct).",
    },
    "gemma4-balanced": {
        "label": "Google defaults",
        "short": "Official",
        "description": "Google's recommended sampling with T=1.0, top_p=0.95, top_k=64 and bounded thinking.",
        "temp": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0,
        "repeat_penalty": 1.0, "presence_penalty": 0.0, "dry_multiplier": 0.0,
        "reasoning": "on", "reasoning_budget": -1, "chat_template_mode": "embedded",
    },
    "gemma4-coding": {
        "label": "Coding & agents",
        "short": "Coding",
        "description": "Tuned for coding agents: T=1.0, top_p=0.95, top_k=64, min_p=0.01, thinking on, canonical 2026-07-09 tool fix.",
        "temp": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.01,
        "repeat_penalty": 1.0, "presence_penalty": 0.0, "dry_multiplier": 0.0,
        "reasoning": "on", "reasoning_budget": -1, "chat_template_mode": "canonical",
    },
    "gemma4-creative": {
        "label": "Creative & prose",
        "short": "Creative",
        "description": "Sweet spot for Artemis v1.2, Sprinkle Vanilla & prose fine-tunes: T=1.0, top_p=0.95, top_k=64, min_p=0.05.",
        "temp": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.05,
        "repeat_penalty": 1.0, "presence_penalty": 0.0, "dry_multiplier": 0.0,
        "reasoning": "on", "reasoning_budget": -1, "chat_template_mode": "embedded",
    },
    "gemma4-fast": {
        "label": "Direct answers (thinking off)",
        "short": "Direct",
        "description": "Lowest latency direct answers without thinking channel (T=0.8, top_p=0.95, top_k=64, min_p=0.05).",
        "temp": 0.8, "top_p": 0.95, "top_k": 64, "min_p": 0.05,
        "repeat_penalty": 1.0, "presence_penalty": 0.0, "dry_multiplier": 0.0,
        "reasoning": "off", "reasoning_budget": 0, "chat_template_mode": "embedded",
    },
    "custom": {
        "label": "Custom",
        "short": "Custom",
        "description": "Uses the manual sampling sliders and thinking budget configured below.",
    },
}
VALID_TUNING_PROFILES: tuple[str, ...] = tuple(GEMMA_TUNING_PROFILES.keys())

PER_MODEL_KEYS: frozenset[str] = frozenset({
    "backend", "autotune_mode", "context_size", "kv_cache", "slots",
    "main_first", "subagent_context", "vision", "fit_context", "spec_enabled",
    "ram_cache_gib", "ctx_checkpoints", "checkpoint_min_step", "second_gpu",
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

_BLACKWELL_RE = re.compile(r"rtx\s*50\d\d|rtx\s*pro\s*[456]000\s*blackwell|blackwell|\bb[12]00\b|\bgb200\b", re.I)
_RX9070_16G_RE = re.compile(r"\brx\s*9070(?:\s*xt)?(?!\s*gre\b)\b", re.I)


def is_blackwell(card: dict | None) -> bool:
    if not card or not card.get("name"):
        return False
    return bool(_BLACKWELL_RE.search(card["name"]))


def is_rx9070_16gb(card: dict | None) -> bool:
    """True for 16 GB AMD Radeon RX 9070 / RX 9070 XT (gfx1201, RDNA 4); excludes 12 GB GRE and 32 GB R9700."""
    if not card or not card.get("name"):
        return False
    if not _RX9070_16G_RE.search(str(card["name"])):
        return False
    total_mib = float(card.get("mem_total") or 0.0)
    return total_mib <= 0.0 or (14_500.0 <= total_mib < 20_000.0)


def is_local_drive(root: str) -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes
        return ctypes.windll.kernel32.GetDriveTypeW(root) == 3
    except Exception:
        return True


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    override = os.environ.get("AI_STATION_DATA_DIR", "").strip()
    if override:
        path = Path(override).expanduser()
    elif os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        path = Path(base) / "AIStation"
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        path = Path(base) / "ai-station"
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_dir() -> Path:
    if os.name == "nt":
        return data_dir()
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    path = Path(base) / "ai-station"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resource_path(name: str) -> Path:
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle) / "ai_station" / name
    return Path(__file__).resolve().parent / name


def canonical_template_path() -> Path:
    return resource_path("templates/gemma4-canonical-2026-07-09.jinja")


def _is_writable_dir(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    if os.name != "nt" and str(resolved).startswith("/nix/store/"):
        return False
    return os.access(resolved, os.W_OK)


def linux_ld_library_path(existing: str | None, *extra_dirs: Path | str | None, driver_dirs: tuple[str, ...] = ("/run/opengl-driver/lib", "/run/opengl-driver-32/lib")) -> str:
    """Build a deduplicated Linux LD_LIBRARY_PATH with engine libs first and NixOS/host driver dirs appended."""
    parts: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        item = entry.strip()
        if item and item not in seen:
            seen.add(item)
            parts.append(item)

    for raw in extra_dirs:
        if raw is None:
            continue
        _add(str(raw))
    if existing:
        for entry in existing.split(":"):
            _add(entry)
    for d in driver_dirs:
        if Path(d).is_dir():
            _add(d)
    nix_ld = os.environ.get("NIX_LD_LIBRARY_PATH", "")
    if nix_ld:
        for entry in nix_ld.split(":"):
            _add(entry)
    return ":".join(parts)


def suggest_storage_dir() -> str:
    """Default root folder for downloaded engines & models: largest local Windows drive or XDG data dir."""
    if os.environ.get("AI_STATION_DATA_DIR", "").strip():
        return str(data_dir())
    if not installer.is_packaged() and _is_writable_dir(app_dir()):
        return str(app_dir())
    if os.name != "nt":
        return str(data_dir())
    best, free = "C", -1
    for letter in string.ascii_uppercase[2:]:
        root = f"{letter}:\\"
        if not is_local_drive(root):
            continue
        try:
            usage = shutil.disk_usage(root)
        except OSError:
            continue
        if usage.free > free:
            best, free = letter, usage.free
    return f"{best}:\\AIStation"


def _read_json_quiet(path: Path) -> dict:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        pass
    return {}


_sibling_snapshot: ContextVar[dict[str, list[Path]] | None] = ContextVar("sibling_snapshot", default=None)


@contextmanager
def catalog_scan():
    """Share one directory discovery across engine probes for this catalog build only."""
    token = _sibling_snapshot.set(discover_sibling_assets())
    try:
        yield
    finally:
        _sibling_snapshot.reset(token)


def discover_sibling_assets() -> dict[str, list[Path]]:
    snapshot = _sibling_snapshot.get()
    return snapshot if snapshot is not None else _scan_sibling_assets()


def _scan_sibling_assets() -> dict[str, list[Path]]:
    """Read-only discovery of sibling QwenStation / GemmaStation / InklingStation folders for zero-copy reuse."""
    qwen_prefixes: list[Path] = []
    llama_bin_roots: list[Path] = []
    model_dirs: list[Path] = []

    def add(bucket: list[Path], candidate: Path | str | None) -> None:
        if not candidate:
            return
        p = Path(candidate)
        try:
            if not p.is_dir():
                return
            rp = p.resolve()
        except OSError:
            return
        if str(rp).lower() not in {str(x).lower() for x in bucket}:
            bucket.append(rp)

    # Include any custom/portable prefixes recorded during legacy station migration.
    ai_cfg = _read_json_quiet(active_config_path())
    for qp in ai_cfg.get("migrated_qwen_prefixes") or []:
        add(qwen_prefixes, qp)
        if qp:
            add(model_dirs, Path(qp) / "models")
    for lb in ai_cfg.get("migrated_llama_bin_roots") or []:
        add(llama_bin_roots, lb)

    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        q_cfg = _read_json_quiet(local_app / "QwenStation-q27" / "qwen-station.json")
        q2_cfg = _read_json_quiet(local_app / "QwenStation" / "qwen-station.json")
        g_cfg = _read_json_quiet(local_app / "GemmaStation" / "gemma-station.json")
        i_cfg = _read_json_quiet(local_app / "InklingStation" / "inkling-station.json")

        for cfg_obj in (q_cfg, q2_cfg):
            for key in ("prefix", "engine_location"):
                add(qwen_prefixes, cfg_obj.get(key))
                if cfg_obj.get(key):
                    add(model_dirs, Path(cfg_obj[key]) / "models")
            add(model_dirs, cfg_obj.get("model_base"))
        add(qwen_prefixes, local_app / "QwenStation-q27")
        add(qwen_prefixes, local_app / "QwenStation")
        add(model_dirs, local_app / "QwenStation-q27" / "models")
        add(model_dirs, local_app / "QwenStation" / "models")

        add(model_dirs, g_cfg.get("models_dir"))
        for sd in g_cfg.get("scan_dirs") or []:
            add(model_dirs, sd)
        add(model_dirs, i_cfg.get("models_dir"))
        add(model_dirs, local_app / "InklingStation" / "models")
        if i_cfg.get("models_dir"):
            add(llama_bin_roots, Path(i_cfg["models_dir"]).parent / "bin")

        add(llama_bin_roots, local_app / "GemmaStation" / "bin")
        add(llama_bin_roots, local_app / "InklingStation" / "bin")

        for letter in string.ascii_uppercase[2:]:
            root = f"{letter}:\\"
            if not is_local_drive(root):
                continue
            for sub in ("AI\\QwenStation", "QwenStation-q27", "QwenStation"):
                add(qwen_prefixes, Path(root + sub))
                add(model_dirs, Path(root + sub) / "models")
            for sub in ("GemmaStation\\models", "InklingStation\\models", "AI\\llm", "AI\\models", "LLM", "models"):
                add(model_dirs, Path(root + sub))
            for sub in ("dev\\GemmaStation\\bin", "dev\\InklingStation\\bin"):
                add(llama_bin_roots, Path(root + sub))
            add(model_dirs, Path(root + "AI\\llm\\Qwen3.8-vLLM"))

        home = Path(os.environ.get("USERPROFILE") or str(Path.home()))
        add(model_dirs, local_app / "llama.cpp")
        add(model_dirs, local_app / "Strata" / "models")
    else:
        home = Path.home()
        xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME") or str(home / ".config"))
        xdg_data = Path(os.environ.get("XDG_DATA_HOME") or str(home / ".local" / "share"))
        q_cfg = _read_json_quiet(xdg_cfg / "qwen-station-q27" / "qwen-station.json")
        q2_cfg = _read_json_quiet(xdg_cfg / "qwen-station" / "qwen-station.json")
        g_cfg = _read_json_quiet(xdg_data / "gemma-station" / "gemma-station.json")
        i_cfg = _read_json_quiet(xdg_data / "inkling-station" / "inkling-station.json")

        for cfg_obj in (q_cfg, q2_cfg):
            for key in ("prefix", "engine_location"):
                add(qwen_prefixes, cfg_obj.get(key))
                if cfg_obj.get(key):
                    add(model_dirs, Path(cfg_obj[key]) / "models")
            add(model_dirs, cfg_obj.get("model_base"))
        add(qwen_prefixes, xdg_data / "qwen-station-q27")
        add(qwen_prefixes, xdg_data / "qwen-station")
        add(qwen_prefixes, Path("/opt/qwen-station"))
        add(model_dirs, xdg_data / "qwen-station-q27" / "models")
        add(model_dirs, xdg_data / "qwen-station" / "models")
        add(model_dirs, g_cfg.get("models_dir"))
        for sd in g_cfg.get("scan_dirs") or []:
            add(model_dirs, sd)
        add(model_dirs, i_cfg.get("models_dir"))
        add(model_dirs, xdg_data / "inkling-station" / "models")
        if i_cfg.get("models_dir"):
            add(llama_bin_roots, Path(i_cfg["models_dir"]).parent / "bin")
        add(llama_bin_roots, xdg_data / "gemma-station" / "bin")
        add(llama_bin_roots, xdg_data / "inkling-station" / "bin")
        for p in (home / "models", home / "AI" / "llm", home / ".cache" / "llama.cpp", xdg_data / "strata" / "models"):
            add(model_dirs, p)

    for p in (home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models", home / ".cache" / "huggingface" / "hub"):
        add(model_dirs, p)

    return {
        "qwen_prefixes": qwen_prefixes,
        "llama_bin_roots": llama_bin_roots,
        "model_dirs": model_dirs,
    }


def default_scan_dirs() -> list[str]:
    return [str(p) for p in discover_sibling_assets()["model_dirs"]]


def resolve_backend(requested: str, card: dict | None) -> str:
    if requested != "auto":
        return requested
    if card:
        name = (card.get("name") or "").lower()
        source = (card.get("source") or "").lower()
        if "nvidia" in name or "geforce" in name or "rtx" in name or "quadro" in name or source == "nvidia-smi":
            return "cuda"
    return "vulkan"


@dataclass
class Config:
    # Active model selection (empty = auto-select hardware-ideal default at startup)
    model: str = ""
    model_explicit: bool = False
    backend: str = "auto"
    gpu_match: str = ""

    # API & network
    api_host: str = LOCAL_HOST
    api_key: str = ""
    api_port: int = DEFAULT_API_PORT
    station_port: int = DEFAULT_STATION_PORT
    lan: bool = False

    # App behavior & coding agents (opt-in!)
    autostart: bool = True
    close_action: str = "stop"
    open_window: bool = True
    check_updates: bool = True
    update_channel: str = ""  # "stable" or "beta". Empty follows the installed version.
    register_clients: bool = True
    agents: list[str] = field(default_factory=list)

    # Shared inference controls
    autotune_mode: str = "balanced"
    context_size: int = 0
    kv_cache: str = "auto"
    slots: int = 1
    main_first: bool = False
    subagent_context: int = 0
    vision: bool = False
    fit_context: bool = True
    spec_enabled: bool = True
    ram_cache_gib: int = 8
    pool_ram_gib: int = 0  # 0 = auto (half of system RAM with 8 GiB headroom)
    pool_reserve_mib: int = 512  # Extra VRAM headroom per GPU for transparent background parking
    ctx_checkpoints: int = 16
    checkpoint_min_step: int = 8192
    idle_unload_minutes: int = 0
    second_gpu: bool = False
    # Set by the VRAM guard after it saw the Vulkan engine overflow into shared memory (see app.VramGuard).
    vulkan_flat_vram: bool = False
    vulkan_vram_cushion_mib: int = 0
    vram_guard_version: int = 2

    # Qwen4 / Basalt / Strata options
    qwen4_profile: str = "coding"
    basalt_memory: str = "auto"
    basalt_loop: str = "off"
    basalt_kv: str = "auto"
    basalt_drafter: str = "auto"
    basalt_conversation_cache_gib: int = -1  # -1 = auto (sized from total RAM), 0 = off
    basalt_route_tail_skip: int = 0  # 0 = exact routing (default), 7 = fast (drop 1 tail miss), 6 = turbo (drop 2)
    basalt_route_prior: float = 0.0  # 0.0 = off (exact), (0, 16] biases router toward GPU-held experts (GLM default 0.05)
    strata_kv: str = "auto"
    glimmer_kv: str = "auto"
    strata_ple: str = "auto"
    strata_ple_io: str = "auto"
    strata_loop: str = "off"
    strata_drafting: str = "auto"
    strata_vram_reserve_mib: int = -1  # -1 = auto desktop/WDDM reserve

    # Qwen3.8 (q27) options
    q27_spec: str = "dspine"
    q27_kv: str = "nvfp4"

    # Gemma 4 tuning options
    tuning_profile: str = "auto"
    reasoning_mode: str = "auto"
    reasoning_budget: int = -1
    chat_template_mode: str = "embedded"
    temp: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    min_p: float = 0.05
    repeat_penalty: float = 1.0
    presence_penalty: float = 0.0
    dry_multiplier: float = 0.0
    gemma_spec_mode: str = "auto"
    drafter_override: str = ""

    # Inkling 2 Mini options
    reasoning_effort: str = "medium"
    draft_tokens: int = 0
    draft_sampling: str = "probabilistic"

    # Storage, local GGUFs & overrides
    storage_dir: str = ""
    models_dir: str = ""
    llama_server_bin: str = ""
    scan_dirs: list[str] = field(default_factory=default_scan_dirs)
    custom_models: list[str] = field(default_factory=list)
    extra_args: str = ""
    extra_env: str = ""
    preset_tuning: dict[str, dict] = field(default_factory=dict)
    routing_profiles: dict[str, dict] = field(default_factory=dict)
    model_settings: dict[str, dict] = field(default_factory=dict)
    mock: bool = False
    config_path: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def bind_host(self) -> str:
        if self.api_host and self.api_host != LOCAL_HOST:
            return self.api_host
        return ANY_HOST if self.lan else LOCAL_HOST

    @property
    def shared(self) -> bool:
        return self.bind_host != LOCAL_HOST

    @property
    def local_host(self) -> str:
        host = self.bind_host
        return host if not self.mock and host != ANY_HOST else LOCAL_HOST

    @property
    def api_base_url(self) -> str:
        if self.shared and not self.mock:
            from .settings import network_url

            url = network_url(self)
            if url:
                return url
        return f"http://{self.local_host}:{self.api_port}/v1"

    @property
    def effective_cache_ram_mib(self) -> int:
        return max(0, int(self.ram_cache_gib)) * 1024

    @property
    def key_file_path(self) -> Path:
        return data_dir() / KEY_FILE

    def resolved_work_dir(self) -> Path:
        if self.storage_dir:
            return Path(self.storage_dir)
        if installer.is_packaged():
            return data_dir()
        return app_dir()

    def resolved_models_dir(self) -> Path:
        if self.models_dir:
            return Path(self.models_dir)
        return self.resolved_work_dir() / "models"

    def resolved_bin_dir(self) -> Path:
        return self.resolved_work_dir() / "bin"

    def resolved_engine_dir(self) -> Path:
        return self.resolved_work_dir() / "engine"

    def save_path(self) -> Path:
        return Path(self.config_path) if self.config_path else settings_path()

    def all_scan_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        seen: set[str] = set()
        for raw in [str(self.resolved_models_dir()), *self.scan_dirs]:
            if not raw:
                continue
            p = Path(raw)
            key = str(p).lower()
            if key not in seen:
                seen.add(key)
                dirs.append(p)
        return dirs

    def scan_library(self) -> LocalLibrary:
        library = scan_local_library(self.all_scan_dirs(), extra_files=self.custom_models)
        converted.scan(self.resolved_models_dir(), library)
        return library

    def for_model(self, model_id: str | None = None) -> Config:
        """Return an isolated Config resolved for `model_id` (never leaks another model's tuning)."""
        defaults = per_model_defaults()
        with _CONFIG_LOCK:
            mid = str(model_id or self.model or "").strip()
            out = copy.copy(self)
            out.agents = list(self.agents)
            out.scan_dirs = list(self.scan_dirs)
            out.custom_models = list(self.custom_models)
            out.preset_tuning = {k: dict(v) for k, v in self.preset_tuning.items() if isinstance(v, dict)}
            out.routing_profiles = copy.deepcopy(self.routing_profiles)
            out.model_settings = {k: dict(v) for k, v in self.model_settings.items() if isinstance(v, dict)}
            out.extra = dict(self.extra)

            overrides = self.model_settings.get(mid) if mid else None
            if isinstance(overrides, dict):
                for k, dv in defaults.items():
                    setattr(out, k, dv)
                for k, val in overrides.items():
                    if k in PER_MODEL_KEYS:
                        setattr(out, k, val)
                out.model = mid
                return out

            if mid and self.model and mid != self.model:
                for k, dv in defaults.items():
                    setattr(out, k, dv)
                out.model = mid
                return out

            if mid:
                out.model = mid
            return out

    def effective_model_values(self, model_id: str | None = None) -> dict:
        resolved = self.for_model(model_id)
        return {k: getattr(resolved, k) for k in PER_MODEL_KEYS}

    def sync_active_model(self, model_id: str | None = None) -> None:
        """Mirror `model_id`'s resolved per-model settings onto top-level attributes."""
        with _CONFIG_LOCK:
            mid = str(model_id or self.model or "").strip()
            resolved = self.for_model(mid)
            if mid:
                self.model = mid
            for k in PER_MODEL_KEYS:
                setattr(self, k, getattr(resolved, k))

    def set_model_overrides(self, model_id: str, patch: dict) -> list[str]:
        """Merge `patch` (per-model keys only) into `model_settings[model_id]` and return changed keys."""
        mid = str(model_id or "").strip()
        if not mid:
            return []
        with _CONFIG_LOCK:
            defaults = per_model_defaults()
            before = self.for_model(mid)
            candidate = copy.deepcopy(before)
            filtered = {k: v for k, v in patch.items() if k in PER_MODEL_KEYS}
            for k, v in filtered.items():
                setattr(candidate, k, v)
            candidate.validate()

            changed = [k for k in filtered if getattr(before, k) != getattr(candidate, k)]
            entry = {
                k: getattr(candidate, k)
                for k in PER_MODEL_KEYS
                if getattr(candidate, k) != defaults[k]
            }
            if entry:
                self.model_settings[mid] = entry
            else:
                # With no entry, for_model would fall back to the old active mirror.
                self.reset_model_settings(mid)
            return changed

    def reset_model_settings(self, model_id: str) -> list[str]:
        """Clear saved per-model overrides for `model_id` back to clean defaults."""
        mid = str(model_id or "").strip()
        if not mid:
            return []
        with _CONFIG_LOCK:
            defaults = per_model_defaults()
            before = self.for_model(mid)
            self.model_settings.pop(mid, None)
            changed = [k for k in PER_MODEL_KEYS if getattr(before, k) != defaults[k]]
            if mid == self.model:
                for k, dv in defaults.items():
                    setattr(self, k, dv)
            return changed

    def resolve_gemma_tuning(self, default_profile: str = "gemma4-balanced", local_meta: dict | None = None) -> dict:
        prof_id = self.tuning_profile
        if prof_id == "auto":
            if local_meta:
                low = (local_meta.get("filename", "") + " " + local_meta.get("name", "")).lower()
                if any(k in low for k in ("artemis", "sprinkle", "spectre", "garnet", "scotoma", "unslop", "heretic")):
                    prof_id = "gemma4-creative"
                else:
                    prof_id = default_profile or "gemma4-balanced"
            else:
                prof_id = default_profile or "gemma4-balanced"
        if prof_id == "custom" or prof_id not in GEMMA_TUNING_PROFILES or "temp" not in GEMMA_TUNING_PROFILES[prof_id]:
            return {
                "profile": "custom",
                "profile_label": GEMMA_TUNING_PROFILES["custom"]["label"],
                "temp": float(self.temp),
                "top_p": float(self.top_p),
                "top_k": int(self.top_k),
                "min_p": float(self.min_p),
                "repeat_penalty": float(self.repeat_penalty),
                "presence_penalty": float(self.presence_penalty),
                "dry_multiplier": float(self.dry_multiplier),
                "reasoning": "on" if self.reasoning_mode == "auto" else self.reasoning_mode,
                "reasoning_budget": int(self.reasoning_budget),
                "chat_template_mode": self.chat_template_mode,
            }
        p = GEMMA_TUNING_PROFILES[prof_id]
        reasoning = p["reasoning"] if self.reasoning_mode == "auto" else self.reasoning_mode
        budget = int(self.reasoning_budget) if self.reasoning_budget != -1 else int(p["reasoning_budget"])
        # Generic local GGUFs also use this builder. Only Gemma has a known thinking channel here.
        auto_budget = (
            reasoning == "on" and budget < 0
            and (local_meta is None or local_meta.get("architecture") == "gemma4")
            and not re.search(r"(?:^|\s)--reasoning-budget(?:=|\s)", self.extra_args)
        )
        return {
            "profile": prof_id,
            "profile_label": p["label"],
            "temp": float(p["temp"]),
            "top_p": float(p["top_p"]),
            "top_k": int(p["top_k"]),
            "min_p": float(p["min_p"]),
            "repeat_penalty": float(p["repeat_penalty"]),
            "presence_penalty": float(p["presence_penalty"]),
            "dry_multiplier": float(p["dry_multiplier"]),
            "reasoning": reasoning,
            "reasoning_budget": GEMMA_AUTO_REASONING_BUDGET if auto_budget else budget,
            "auto_reasoning_budget": auto_budget,
            "chat_template_mode": (
                self.chat_template_mode
                if self.chat_template_mode == "canonical"
                else p.get("chat_template_mode", "embedded")
            ),
        }

    def validate(self) -> None:
        if self.backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_BACKENDS}")
        if self.close_action not in ("stop", "keep"):
            raise ValueError("close_action must be 'stop' or 'keep'")
        if self.update_channel not in ("", "stable", "beta"):
            raise ValueError("update_channel must be 'stable' or 'beta'")
        if self.kv_cache not in KV_CACHE_CHOICES:
            raise ValueError(f"kv_cache must be one of {KV_CACHE_CHOICES}")
        if self.qwen4_profile not in QWEN4_PROFILES:
            raise ValueError(f"qwen4_profile must be one of {QWEN4_PROFILES}")
        if self.basalt_memory not in BASALT_MEMORY_MODES:
            raise ValueError(f"basalt_memory must be one of {BASALT_MEMORY_MODES}")
        if self.basalt_loop not in BASALT_LOOP_MODES:
            raise ValueError(f"basalt_loop must be one of {BASALT_LOOP_MODES}")
        if self.basalt_kv not in BASALT_KV_MODES:
            raise ValueError(f"basalt_kv must be one of {BASALT_KV_MODES}")
        if self.basalt_drafter not in BASALT_DRAFTER_MODES:
            raise ValueError(f"basalt_drafter must be one of {BASALT_DRAFTER_MODES}")
        conv_gib = self.basalt_conversation_cache_gib
        if (isinstance(conv_gib, bool) or not isinstance(conv_gib, int)
                or not -1 <= conv_gib <= MAX_BASALT_CONVERSATION_CACHE_GIB):
            raise ValueError(
                "basalt_conversation_cache_gib must be an integer: -1 (auto), 0 (off) "
                f"or up to {MAX_BASALT_CONVERSATION_CACHE_GIB}"
            )
        ts = self.basalt_route_tail_skip
        if isinstance(ts, bool) or not isinstance(ts, int) or ts not in BASALT_TAIL_SKIP_MODES:
            raise ValueError(f"basalt_route_tail_skip must be one of {BASALT_TAIL_SKIP_MODES}")
        rp = self.basalt_route_prior
        if isinstance(rp, bool) or not isinstance(rp, (int, float)) or not 0.0 <= float(rp) <= MAX_BASALT_ROUTE_PRIOR:
            raise ValueError(f"basalt_route_prior must be between 0.0 and {MAX_BASALT_ROUTE_PRIOR}")
        if self.glimmer_kv not in GLIMMER_KV_MODES:
            raise ValueError(f"glimmer_kv must be one of {GLIMMER_KV_MODES}")
        if self.strata_kv not in STRATA_KV_MODES:
            raise ValueError(f"strata_kv must be one of {STRATA_KV_MODES}")
        if self.strata_ple not in STRATA_PLE_MODES:
            raise ValueError(f"strata_ple must be one of {STRATA_PLE_MODES}")
        if self.strata_ple_io not in STRATA_PLE_IO_MODES:
            raise ValueError(f"strata_ple_io must be one of {STRATA_PLE_IO_MODES}")
        if self.strata_loop not in STRATA_LOOP_MODES:
            raise ValueError(f"strata_loop must be one of {STRATA_LOOP_MODES}")
        if self.strata_drafting not in STRATA_DRAFTING_MODES:
            raise ValueError(f"strata_drafting must be one of {STRATA_DRAFTING_MODES}")
        if self.autotune_mode not in AUTOTUNE_MODES:
            raise ValueError(f"autotune_mode must be one of {AUTOTUNE_MODES}")
        svram = self.strata_vram_reserve_mib
        if isinstance(svram, bool) or not isinstance(svram, int) or not -1 <= svram <= MAX_STRATA_VRAM_RESERVE_MIB:
            raise ValueError(
                "strata_vram_reserve_mib must be an integer: -1 (auto), 0, "
                f"or up to {MAX_STRATA_VRAM_RESERVE_MIB}"
            )
        if self.q27_spec not in Q27_SPEC_MODES:
            raise ValueError(f"q27_spec must be one of {Q27_SPEC_MODES}")
        if self.q27_kv not in Q27_KV_TYPES:
            raise ValueError(f"q27_kv must be one of {Q27_KV_TYPES}")
        if self.tuning_profile not in VALID_TUNING_PROFILES:
            raise ValueError(f"tuning_profile must be one of {VALID_TUNING_PROFILES}")
        if self.reasoning_mode not in REASONING_MODES:
            raise ValueError(f"reasoning_mode must be one of {REASONING_MODES}")
        if self.chat_template_mode not in TEMPLATE_MODES:
            raise ValueError(f"chat_template_mode must be one of {TEMPLATE_MODES}")
        if self.gemma_spec_mode not in GEMMA_SPEC_MODES:
            raise ValueError(f"gemma_spec_mode must be one of {GEMMA_SPEC_MODES}")
        if self.reasoning_effort not in VALID_REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {VALID_REASONING_EFFORTS}")
        if self.draft_sampling not in DRAFT_SAMPLING_MODES:
            raise ValueError(f"draft_sampling must be one of {DRAFT_SAMPLING_MODES}")
        if self.context_size != 0 and not (MIN_FIT_CONTEXT <= self.context_size <= NATIVE_MAX_CONTEXT):
            raise ValueError(f"context_size must be 0 or between {MIN_FIT_CONTEXT} and {NATIVE_MAX_CONTEXT}")
        if not 1 <= self.slots <= MAX_SLOTS:
            raise ValueError(f"slots must be between 1 and {MAX_SLOTS}")
        if self.subagent_context != 0 and not (MIN_SUBAGENT_CONTEXT <= self.subagent_context <= MAX_SUBAGENT_CONTEXT):
            raise ValueError(f"subagent_context must be 0 or between {MIN_SUBAGENT_CONTEXT} and {MAX_SUBAGENT_CONTEXT}")
        if not 0 <= self.draft_tokens <= MAX_DRAFT_TOKENS:
            raise ValueError(f"draft_tokens must be between 0 and {MAX_DRAFT_TOKENS}")
        if not 0 <= self.ram_cache_gib <= MAX_RAM_CACHE_GIB:
            raise ValueError(f"ram_cache_gib must be between 0 and {MAX_RAM_CACHE_GIB}")
        if (isinstance(self.pool_ram_gib, bool) or not isinstance(self.pool_ram_gib, int)
                or not 0 <= self.pool_ram_gib <= MAX_POOL_RAM_GIB):
            raise ValueError(f"pool_ram_gib must be between 0 and {MAX_POOL_RAM_GIB}")
        if (isinstance(self.pool_reserve_mib, bool) or not isinstance(self.pool_reserve_mib, int)
                or not MIN_POOL_RESERVE_MIB <= self.pool_reserve_mib <= MAX_POOL_RESERVE_MIB):
            raise ValueError(f"pool_reserve_mib must be between {MIN_POOL_RESERVE_MIB} and {MAX_POOL_RESERVE_MIB}")
        if not 0 <= self.idle_unload_minutes <= MAX_IDLE_UNLOAD_MINUTES:
            raise ValueError(f"idle_unload_minutes must be between 0 and {MAX_IDLE_UNLOAD_MINUTES}")
        if not -1 <= self.reasoning_budget <= 131_072:
            raise ValueError("reasoning_budget must be -1, 0, or up to 131,072")
        if not 0.0 <= float(self.temp) <= 2.5:
            raise ValueError("temp must be between 0.0 and 2.5")
        if not 0.05 <= float(self.top_p) <= 1.0:
            raise ValueError("top_p must be between 0.05 and 1.0")
        if not 0 <= int(self.top_k) <= 500:
            raise ValueError("top_k must be between 0 and 500")
        if not 0.0 <= float(self.min_p) <= 0.5:
            raise ValueError("min_p must be between 0.0 and 0.5")
        if not 0.8 <= float(self.repeat_penalty) <= 2.0:
            raise ValueError("repeat_penalty must be between 0.8 and 2.0")
        if not -2.0 <= float(self.presence_penalty) <= 2.0:
            raise ValueError("presence_penalty must be between -2.0 and 2.0")
        if not 0.0 <= float(self.dry_multiplier) <= 3.0:
            raise ValueError("dry_multiplier must be between 0.0 and 3.0")
        try:
            ipaddress.IPv4Address(self.api_host or LOCAL_HOST)
        except ValueError as exc:
            raise ValueError(f"Invalid api_host: {self.api_host}") from exc
        if self.api_key and not API_KEY_PATTERN.fullmatch(self.api_key):
            raise ValueError("Invalid api_key format")
        if any(a not in AGENT_IDS for a in self.agents):
            raise ValueError(f"agents must be a subset of {AGENT_IDS}")
        if not isinstance(self.api_port, int) or isinstance(self.api_port, bool) or not 1 <= self.api_port <= 65535:
            raise ValueError("api_port must be between 1 and 65535")
        if not isinstance(self.station_port, int) or isinstance(self.station_port, bool) or not 0 <= self.station_port <= 65535:
            raise ValueError("station_port must be between 0 and 65535")


_FILE_KEYS: dict[str, type | tuple[type, ...]] = {
    "model": str,
    "backend": str,
    "gpu_match": str,
    "api_host": str,
    "api_key": str,
    "api_port": int,
    "station_port": int,
    "lan": bool,
    "autostart": bool,
    "close_action": str,
    "open_window": bool,
    "check_updates": bool,
    "update_channel": str,
    "register_clients": bool,
    "agents": list,
    "autotune_mode": str,
    "context_size": int,
    "kv_cache": str,
    "slots": int,
    "main_first": bool,
    "subagent_context": int,
    "vision": bool,
    "fit_context": bool,
    "spec_enabled": bool,
    "ram_cache_gib": int,
    "pool_ram_gib": int,
    "pool_reserve_mib": int,
    "ctx_checkpoints": int,
    "checkpoint_min_step": int,
    "idle_unload_minutes": int,
    "second_gpu": bool,
    "vulkan_flat_vram": bool,
    "vulkan_vram_cushion_mib": int,
    "vram_guard_version": int,
    "qwen4_profile": str,
    "basalt_memory": str,
    "basalt_loop": str,
    "basalt_kv": str,
    "basalt_drafter": str,
    "basalt_conversation_cache_gib": int,
    "basalt_route_tail_skip": int,
    "basalt_route_prior": (int, float),
    "strata_kv": str,
    "glimmer_kv": str,
    "strata_ple": str,
    "strata_ple_io": str,
    "strata_loop": str,
    "strata_drafting": str,
    "strata_vram_reserve_mib": int,
    "q27_spec": str,
    "q27_kv": str,
    "tuning_profile": str,
    "reasoning_mode": str,
    "reasoning_budget": int,
    "chat_template_mode": str,
    "temp": (int, float),
    "top_p": (int, float),
    "top_k": int,
    "min_p": (int, float),
    "repeat_penalty": (int, float),
    "presence_penalty": (int, float),
    "dry_multiplier": (int, float),
    "gemma_spec_mode": str,
    "drafter_override": str,
    "reasoning_effort": str,
    "draft_tokens": int,
    "draft_sampling": str,
    "storage_dir": str,
    "models_dir": str,
    "llama_server_bin": str,
    "scan_dirs": list,
    "custom_models": list,
    "extra_args": str,
    "extra_env": str,
}

_PER_MODEL_DEFAULTS_CACHE: dict | None = None


def per_model_defaults() -> dict:
    """Return clean default values for all per-model tuning keys."""
    global _PER_MODEL_DEFAULTS_CACHE
    if _PER_MODEL_DEFAULTS_CACHE is None:
        base = Config(scan_dirs=[])
        _PER_MODEL_DEFAULTS_CACHE = {k: getattr(base, k) for k in PER_MODEL_KEYS}
    return dict(_PER_MODEL_DEFAULTS_CACHE)


def _coerce_loaded_field(path: Path, key: str, value) -> object:
    kind = _FILE_KEYS[key]
    is_float_field = isinstance(kind, tuple)
    if isinstance(value, bool) and (kind is int or is_float_field):
        raise ValueError(f"{path}: '{key}' has the wrong type")
    if not isinstance(value, kind):
        raise ValueError(f"{path}: '{key}' has the wrong type")
    return float(value) if is_float_field else value


def settings_path() -> Path:
    return config_dir() / CONFIG_NAME


def active_config_path() -> Path:
    portable = app_dir() / CONFIG_NAME
    return portable if portable.is_file() else settings_path()


def _backup_corrupt_config(path: Path) -> Path | None:
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = path.with_name(f"{path.name}.corrupt-{stamp}")
        idx = 1
        while backup.exists():
            backup = path.with_name(f"{path.name}.corrupt-{stamp}-{idx}")
            idx += 1
        os.replace(path, backup)
        return backup
    except OSError:
        return None


def _atomic_write_json(path: Path, payload: dict) -> None:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _scope_legacy_tuning(values: dict, path: Path, first_target: str = "", *, strict: bool = True) -> None:
    """Move pre-v1.1.5 tuning to the file's original model before changing its selection."""
    from .catalog import resolve_model_id

    raw_model = values.get("model")
    model_val = raw_model.strip() if isinstance(raw_model, str) else ""
    fallback = first_target.strip() if isinstance(first_target, str) else ""
    mid = resolve_model_id(model_val or fallback)
    if not mid:
        return
    legacy = {key: values.pop(key) for key in PER_MODEL_KEYS if key in values}
    if not strict and "model_settings" in values and not isinstance(values["model_settings"], dict):
        LOG.warning("Ignoring invalid 'model_settings' in %s (expected JSON object)", path)
        values.pop("model_settings", None)
    if not legacy or "model_settings" in values:
        # A scoped map (including an empty one after reset) supersedes stale mirrors.
        return
    defaults = per_model_defaults()
    entry: dict = {}
    for key, value in legacy.items():
        try:
            coerced = _coerce_loaded_field(path, key, value)
        except ValueError as exc:
            if strict:
                raise
            LOG.warning("Ignoring invalid legacy config field '%s' in %s (%s); using default", key, path, exc)
            continue
        if coerced != defaults[key]:
            entry[key] = coerced
    if entry:
        values["model_settings"] = {mid: entry}


def _sanitize_loaded_config(config: Config, path: Path) -> None:
    """Reset only individual invalid fields/overrides on non-explicit config loads (e.g. Beta -> Stable downgrade)."""
    default_cfg = Config(scan_dirs=[])
    try:
        config.validate()
    except ValueError:
        for key in _FILE_KEYS:
            val = getattr(config, key)
            default_val = getattr(default_cfg, key)
            if val == default_val:
                continue
            if key == "agents" and isinstance(val, list):
                valid_agents = [a for a in val if isinstance(a, str) and a in AGENT_IDS]
                if valid_agents != val:
                    LOG.warning("Dropping unrecognized agents from %s; keeping %r", path, valid_agents)
                    config.agents = valid_agents
                continue
            probe = Config(scan_dirs=[])
            setattr(probe, key, val)
            try:
                probe.validate()
            except ValueError as exc:
                LOG.warning("Resetting invalid config field '%s'=%r in %s (%s); using default", key, val, path, exc)
                setattr(config, key, copy.deepcopy(default_val))

    for mid in list(config.model_settings):
        try:
            config.for_model(mid).validate()
            continue
        except ValueError:
            entry = config.model_settings.get(mid)
            if not isinstance(entry, dict):
                config.model_settings.pop(mid, None)
                continue
            for key in list(entry):
                val = entry[key]
                probe = Config(scan_dirs=[])
                setattr(probe, key, val)
                try:
                    probe.validate()
                except ValueError as exc:
                    LOG.warning(
                        "Dropping invalid model override '%s'=%r for '%s' in %s (%s)",
                        key, val, mid, path, exc,
                    )
                    entry.pop(key, None)
            if not entry:
                config.model_settings.pop(mid, None)


def save_settings(
    values: dict,
    path: Path | None = None,
    *,
    model_id: str = "",
    reset_model: bool = False,
) -> Path:
    """Merge explicit changes into the file, scoping tuning to its target model when known."""
    from .catalog import resolve_model_id

    path = path or settings_path()
    with _SETTINGS_LOCK:
        current: dict = {}
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8-sig") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    current = loaded
                else:
                    backup = _backup_corrupt_config(path)
                    LOG.warning("Config %s was not a JSON object; backed up to %s", path, backup)
            except ValueError as exc:
                backup = _backup_corrupt_config(path)
                LOG.warning("Config %s was corrupted (%s); backed up to %s", path, exc, backup)
        _scope_legacy_tuning(current, path, model_id or values.get("model") or "", strict=False)
        current.update(values)
        target = resolve_model_id(model_id or str(current.get("model") or ""))
        tuning_keys = PER_MODEL_KEYS.intersection(values)
        if target and (reset_model or tuning_keys):
            # Merge only explicit edits. The runtime map also contains CLI overrides.
            scoped = current.get("model_settings")
            if not isinstance(scoped, dict):
                scoped = {}
                current["model_settings"] = scoped
            entry = {}
            # Merge aliases using the same precedence as load_config. Reset must
            # also remove the old alias or it will return on the next launch.
            for key in list(scoped):
                if resolve_model_id(key) == target:
                    old = scoped.pop(key)
                    if not reset_model and isinstance(old, dict):
                        entry.update(old)
            defaults = per_model_defaults()
            for key in tuning_keys:
                value = _coerce_loaded_field(path, key, current.pop(key))
                if value == defaults[key]:
                    entry.pop(key, None)
                else:
                    entry[key] = value
            if entry:
                scoped[target] = entry
            else:
                scoped.pop(target, None)
        _atomic_write_json(path, current)
    return path


def load_config(explicit_path: str | None = None, overrides: dict | None = None) -> Config:
    from .catalog import resolve_model_id

    strict = bool(explicit_path)
    config = Config()
    path = Path(explicit_path) if explicit_path else active_config_path()
    file_values: dict = {}
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8-sig") as handle:
                loaded = json.load(handle)
            if not isinstance(loaded, dict):
                raise ValueError(f"{path}: configuration must be a JSON object")
            file_values = loaded
            config.config_path = str(path)
        except ValueError as exc:
            if strict:
                raise
            backup = _backup_corrupt_config(path)
            LOG.warning("Ignoring corrupted config %s (%s); backed up to %s", path, exc, backup)
            config.config_path = str(path)
    elif explicit_path:
        raise FileNotFoundError(explicit_path)
    _scope_legacy_tuning(file_values, path, strict=strict)
    for key in _FILE_KEYS:
        if key not in file_values:
            continue
        try:
            coerced = _coerce_loaded_field(path, key, file_values[key])
        except ValueError as exc:
            if strict:
                raise
            LOG.warning("Ignoring invalid config field '%s' in %s (%s); using default", key, path, exc)
            continue
        setattr(config, key, coerced)
    # v1.1.6-v1.1.8 counted intentional --n-cpu-moe host buffers as WDDM shared-memory spillover,
    # falsely setting vulkan_flat_vram=True (with --no-op-offload) and spiraling vulkan_vram_cushion_mib.
    # Auto-clear those stale guard flags once on upgrade so affected cards recover automatically.
    raw_vgv = file_values.get("vram_guard_version")
    vgv = raw_vgv if isinstance(raw_vgv, int) and not isinstance(raw_vgv, bool) else 0
    if file_values and (vgv < 2 or int(config.vulkan_vram_cushion_mib or 0) > 0):
        had_stale = bool(config.vulkan_flat_vram or config.vulkan_vram_cushion_mib)
        config.vulkan_flat_vram = False
        config.vulkan_vram_cushion_mib = 0
        config.vram_guard_version = 2
        if had_stale and path.is_file():
            try:
                save_settings(
                    {"vulkan_flat_vram": False, "vulkan_vram_cushion_mib": 0, "vram_guard_version": 2},
                    path=path,
                )
            except OSError:
                pass
    if "routing_profiles" in file_values:
        from .routing import profile
        raw_profiles = file_values["routing_profiles"]
        if not isinstance(raw_profiles, dict):
            if strict:
                raise ValueError("Invalid routing profiles")
            LOG.warning("Ignoring invalid 'routing_profiles' in %s (expected JSON object)", path)
        else:
            loaded_profiles = {}
            for key, value in raw_profiles.items():
                try:
                    loaded_profiles[key] = profile(key, value)
                except (ValueError, TypeError) as exc:
                    if strict:
                        raise
                    LOG.warning("Ignoring invalid routing profile '%s' in %s (%s)", key, path, exc)
            config.routing_profiles = loaded_profiles
    tuning = file_values.get("preset_tuning", {})
    if isinstance(tuning, dict):
        config.preset_tuning = {key: value for key, value in tuning.items() if isinstance(value, dict)}
    if "model_settings" in file_values:
        raw_ms = file_values["model_settings"]
        if not isinstance(raw_ms, dict):
            if strict:
                raise ValueError(f"{path}: 'model_settings' must be a JSON object")
            LOG.warning("Ignoring invalid 'model_settings' in %s (expected JSON object)", path)
        else:
            defaults = per_model_defaults()
            loaded_ms: dict[str, dict] = {}
            for mid_raw, entry_raw in raw_ms.items():
                mid = resolve_model_id(str(mid_raw or ""))
                if not mid or not isinstance(entry_raw, dict):
                    continue
                cleaned: dict = {}
                for k, v in entry_raw.items():
                    if k in PER_MODEL_KEYS and k in _FILE_KEYS:
                        try:
                            coerced = _coerce_loaded_field(path, k, v)
                        except ValueError as exc:
                            if strict:
                                raise
                            LOG.warning("Dropping invalid override '%s' for '%s' in %s (%s)", k, mid, path, exc)
                            continue
                        if coerced != defaults[k]:
                            cleaned[k] = coerced
                if cleaned:
                    loaded_ms.setdefault(mid, {}).update(cleaned)
            config.model_settings = loaded_ms
    if not strict:
        _sanitize_loaded_config(config, path)
    if "api_host" not in file_values and config.lan:
        config.api_host = ANY_HOST
    elif "api_host" in file_values:
        host = str(config.api_host or "").strip()
        if not host:
            config.api_host = ANY_HOST if config.lan else LOCAL_HOST
        else:
            config.api_host = host
            config.lan = host != LOCAL_HOST
    if config.model.strip():
        config.model = resolve_model_id(config.model)
        config.model_explicit = True
        config.sync_active_model(config.model)
    else:
        config.model = ""
    ovr = overrides or {}
    if ovr.get("model"):
        new_mid = resolve_model_id(str(ovr["model"]))
        config.model_explicit = True
        if new_mid != config.model:
            config.sync_active_model(new_mid)
        else:
            config.model = new_mid
    for key, value in ovr.items():
        if value is not None and key != "model":
            setattr(config, key, value)
    if ovr.get("api_host") is not None and ovr.get("lan") is None:
        host = str(config.api_host or "").strip()
        config.api_host = host or LOCAL_HOST
        config.lan = config.api_host != LOCAL_HOST
    elif ovr.get("lan") is not None and ovr.get("api_host") is None:
        config.api_host = ANY_HOST if config.lan else LOCAL_HOST
    elif ovr.get("api_host") is not None and ovr.get("lan") is not None:
        host = str(config.api_host or "").strip()
        if not host:
            config.api_host = ANY_HOST if config.lan else LOCAL_HOST
        else:
            config.api_host = host
            config.lan = host != LOCAL_HOST
    if ovr and config.model:
        cli_pm = {k: v for k, v in ovr.items() if v is not None and k in PER_MODEL_KEYS}
        if cli_pm:
            config.set_model_overrides(config.model, cli_pm)
            config.sync_active_model(config.model)
    config.validate()
    for mid in list(config.model_settings):
        config.for_model(mid).validate()
    return config
