"""Headless OpenAI endpoint with fixed or dynamic GPU placements and on-demand engine lifetimes."""

from __future__ import annotations

import hmac
import http.client
import json
import logging
import os
import re
import secrets
import select
import shlex
import signal
import socket
import tempfile
import threading
import time
import urllib.parse
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import adaptive, catalog, hardware, measured, metrics, peers, provision, routing, supervisor
from .config import Config, LOCAL_HOST, MAX_IDLE_UNLOAD_MINUTES, MAX_SLOTS, MIN_FIT_CONTEXT, NATIVE_MAX_CONTEXT, catalog_scan
from .engines import basalt, qwen4, strata
from .weight_cache import PinCancelled, WeightCache

LOG = logging.getLogger(__name__)
GPU_VENDORS = hardware.POOL_VENDORS
GIB_ROUNDING_MIB = 0.05 * 1024
SUPPORTED_ENGINES = ("llama_local", "llama_gemma", "llama_inkling", "llama_muse", "llama_mistral5", "llama_qwen4", "basalt", "strata", "q27")
_ISOLATED_CLI_FLAGS = frozenset({
    "--host", "--port", "--api-key", "--device", "-dev",
    "--tensor-split", "--gpu", "--gpu-mode", "--cuda-device", "--main-gpu",
})
_ISOLATED_ENV_KEYS = frozenset({
    "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    "GGML_VK_VISIBLE_DEVICES", "AI_STATION_API_KEY", "QWEN_STATION_API_KEY",
})


def _sanitize_extra_args(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        tokens = shlex.split(text, posix=os.name != "nt")
    except ValueError:
        return ""
    kept: list[str] = []
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        low = tok.lower()
        flag = low.split("=", 1)[0]
        if flag in _ISOLATED_CLI_FLAGS:
            if "=" not in tok:
                skip_next = True
            continue
        kept.append(f'"{tok}"' if (" " in tok and not (tok.startswith('"') and tok.endswith('"'))) else tok)
    return " ".join(kept)


def _sanitize_extra_env(raw: str) -> str:
    kept: list[str] = []
    for pair in str(raw or "").strip().split():
        if "=" not in pair:
            continue
        key = pair.split("=", 1)[0].strip().upper()
        if not key or key in _ISOLATED_ENV_KEYS or key.endswith("VISIBLE_DEVICES"):
            continue
        kept.append(pair)
    return " ".join(kept)


class _GpuAllocationError(RuntimeError):
    def __init__(self, message: str, gpus: tuple[int, ...]):
        super().__init__(message)
        self.gpus = gpus


class PoolConflictError(RuntimeError):
    """Raised when a pool mutation cannot run because a load or request is active."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class _ClientDisconnected(Exception):
    """The inference client closed its connection before forwarding finished."""


class PoolHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def supports_split(model: str, engine: str) -> bool:
    return engine in ("llama_gemma", "llama_muse", "llama_mistral5", "llama_local") or (
        engine == "basalt" and (
            basalt.is_mxfp8(model) or basalt.is_glm5(model) or basalt.is_museglimmer(model) or basalt.is_mistral5(model)
        )
    )


@dataclass(frozen=True)
class Route:
    model: str
    gpus: tuple[int, ...]
    ram: bool = False
    context_size: int | None = None
    slots: int | None = None
    vision_ready: bool | None = None
    build: str = ""


def slot_limit(model: str, engine: str) -> int:
    if engine == "basalt":
        return 1 if basalt.is_glm5(model) else min(MAX_SLOTS, basalt.MAX_SLOTS)
    if engine == "q27":
        return min(MAX_SLOTS, 8)
    return 4


def parse_profile(data: dict, library) -> tuple[dict[str, Route], int, int]:
    if not isinstance(data, dict) or data.keys() - {"models", "ram_gib", "reserve_mib", "dynamic", "idle_minutes", "automatic"}:
        raise ValueError("Unknown field in pool profile")
    automatic = data.get("automatic", False)
    if type(automatic) is not bool or type(data.get("dynamic", False)) is not bool:
        raise ValueError("Use boolean automatic and dynamic")
    dynamic = automatic or data.get("dynamic", False)
    idle = data.get("idle_minutes", 0)
    if type(idle) is not int or not 0 <= idle <= MAX_IDLE_UNLOAD_MINUTES:
        raise ValueError(f"Use boolean dynamic and integer idle_minutes from 0 to {MAX_IDLE_UNLOAD_MINUTES}")
    if idle and not dynamic:
        raise ValueError("idle_minutes requires dynamic mode")
    budget = data.get("ram_gib", 0)
    reserve = data.get("reserve_mib", 512)
    if type(budget) is not int or budget < 0 or type(reserve) is not int or reserve < 256:
        raise ValueError("Use integer ram_gib >= 0 and reserve_mib >= 256")
    if dynamic and not budget:
        budget = int(hardware.host_memory_gib()[0] // 2)
    if automatic:
        if not isinstance(data.get("models", {}), dict):
            raise ValueError("Invalid manual model list")
        # Keep manual routes dormant so switching modes never rewrites the user's assignments.
        return {}, budget, reserve
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("Pool requires a non-empty models object")
    routes = {}
    for name, row in models.items():
        if not name.strip() or not isinstance(row, dict) or row.keys() - {"model", "gpus", "ram", "tuning"}:
            raise ValueError(f"Invalid route: {name}")
        gpus = row.get("gpus")
        if (not isinstance(gpus, list) or not 1 <= len(gpus) <= 2
                or any(type(i) is not int or i < 0 for i in gpus) or len(set(gpus)) != len(gpus)):
            raise ValueError(f"{name}: specify one or two distinct GPU indices")
        ram = row.get("ram", False)
        if type(ram) is not bool or (ram and not budget and not dynamic):
            raise ValueError(f"{name}: ram must be boolean and requires a positive ram_gib budget")
        model = row.get("model", name)
        if not isinstance(model, str) or not (spec := catalog.get_model(model, library)):
            raise ValueError(f"{name}: unknown model {model}")
        engine = spec["engine"]
        if engine not in SUPPORTED_ENGINES:
            raise ValueError(f"{name}: unsupported pool engine {engine}")
        if len(gpus) == 2 and not supports_split(model, engine):
            raise ValueError(f"{name}: split unsupported for {engine}")
        tuning = row.get("tuning", {})
        if not isinstance(tuning, dict) or tuning.keys() - {"context_size", "slots"}:
            raise ValueError(f"{name}: invalid slot tuning")
        ctx, slots = tuning.get("context_size"), tuning.get("slots")
        if "context_size" in tuning and (type(ctx) is not int or (ctx and not MIN_FIT_CONTEXT <= ctx <= NATIVE_MAX_CONTEXT)):
            raise ValueError(f"{name}: choose Auto or {MIN_FIT_CONTEXT}–{NATIVE_MAX_CONTEXT} tokens")
        limit = slot_limit(model, engine)
        if "slots" in tuning and (type(slots) is not int or not 1 <= slots <= limit):
            raise ValueError(f"{name}: choose 1–{limit} parallel slots")
        routes[name] = Route(catalog.resolve_model_id(model), tuple(gpus), ram, ctx, slots)
    return routes, budget, reserve


def backends(model: str, engine: str, card: dict, preferred: str) -> tuple[str, ...]:
    vendor = card.get("vendor")
    if engine == "strata":
        pkg = strata.select_engine_package(card)
        return (pkg["backend"],) if pkg else ()
    if engine == "q27":
        return ("cuda",) if vendor == "nvidia" else ()
    if vendor == "nvidia":
        return ("cuda",)
    if engine == "basalt" or (engine == "llama_qwen4" and not qwen4.is_ista_profile(model)):
        return ()
    if vendor == "amd":
        return ("rocm", "vulkan") if preferred == "rocm" else ("vulkan", "rocm")
    return ("vulkan",) if vendor == "intel" else ()


def pool_cards() -> dict[int, dict]:
    rows = hardware.pool_gpus()
    hip = sum(r.get("vendor") == "amd" and strata.select_engine_package(r) is not None for r in rows)
    return {r["index"]: dict(r, strata_hip_cards=hip, pool_device=True) for r in rows}


def _installation(config: Config, library, cards: dict[int, dict], mid: str, ram_gib: float) -> dict | None:
    """The first ready installation on any card. Otherwise the first incomplete one, or None without a usable engine."""
    spec, incomplete = catalog.get_model(mid, library), None
    for card in cards.values():
        cfg = config.for_model(mid)
        for backend in backends(mid, spec["engine"], card, cfg.backend):
            cfg.backend = backend
            try:
                check = provision.check_installation(cfg, mid, backend, library, card=card, host_ram_gib=ram_gib)
            except (OSError, ValueError, RuntimeError) as exc:
                LOG.warning("Skipping unavailable %s runtime for %s: %s", backend, mid, exc)
                continue
            if not check["ready"]:
                incomplete = incomplete or check
            elif check["assets"].get("runtime_backend", backend) == backend:
                return check
    return incomplete


@catalog_scan()
def installed_routes(config: Config, library, cards: dict[int, dict]) -> dict[str, Route]:
    """Expose installed models with a compatible local runtime, regardless of current free VRAM."""
    routes = {}
    total, _ = hardware.host_memory_gib()
    for mid in [*catalog.MODELS, *(m["id"] for m in library.models)]:
        spec = catalog.get_model(mid, library)
        if not spec or spec["engine"] not in SUPPORTED_ENGINES:
            continue
        check = _installation(config, library, cards, mid, total)
        if not check or not check["ready"]:
            continue
        assets = check["assets"]
        vision_ready = None
        if config.for_model(mid).vision:
            vision_ready = bool(assets.get("mmproj_path") or assets.get("vision_path")
                                or spec["engine"] in ("q27", "llama_qwen4")
                                or spec["engine"] == "basalt" and spec.get("family") != "glm5")
        routes[mid] = Route(mid, (), vision_ready=vision_ready, build=assets.get("engine_label", ""))
    return routes


@catalog_scan()
def explain_missing(config: Config, library, cards: dict[int, dict], name: str) -> tuple[str, str]:
    """Error code and reason for a model name the pool does not serve.

    Clients keep the names we registered. After an update a model can need a newer engine first, and a plain "unknown
    model" then looks like a renamed API.
    """
    known = [
        mid for mid in [*catalog.MODELS, *(m["id"] for m in library.models)]
        if name in (mid, catalog.model_api_id(mid, library), catalog.subagent_api_id(mid, library))
    ]
    renamed = catalog.resolve_model_id(name.removesuffix("-subagent"))
    if not known and renamed in catalog.MODELS:
        known = [renamed]
    if not known:
        return "model_not_found", f"Unknown model '{name[:80]}'. /v1/models lists the available ones."
    known.sort(key=lambda mid: mid != config.model)
    title = {mid: catalog.get_model(mid, library).get("title") or mid for mid in known}
    code, first = "model_not_ready", title[known[0]]
    if not cards:
        return code, f"{first} cannot run because AI Station finds no supported GPU."
    total, _ = hardware.host_memory_gib()
    checks = {mid: _installation(config, library, cards, mid, total) for mid in known
              if catalog.get_model(mid, library)["engine"] in SUPPORTED_ENGINES}
    for mid, check in checks.items():
        needs = provision.setup_needed(check) if check else ""
        if needs:
            return code, f"{title[mid]} needs {needs} before it can run. Load it once in AI Station to set it up."
    for mid, check in checks.items():
        if check and check["ready"]:
            return code, f"{title[mid]} is installed but not part of the running model pool. Load it in AI Station."
    if not any(checks.values()):
        found = ", ".join(str(card.get("name") or "unknown GPU") for card in cards.values())
        return code, f"{first} has no engine for the GPUs in this PC ({found})."
    return code, f"{first} is not installed. Download it in AI Station."


class WorkerConfig(Config):
    # Do not let an independent pool overwrite the desktop station's key file.
    @property
    def key_file_path(self) -> Path:
        return self._pool_key_path


def worker_config(
    config: Config,
    route: Route,
    root: Path,
    *,
    dynamic: bool = False,
    preserve_extras: bool = False,
) -> WorkerConfig:
    cfg = WorkerConfig(**vars(config.for_model(route.model)))
    cfg.model_settings = {}
    if route.context_size is not None:
        cfg.context_size = route.context_size
    if route.slots is not None:
        cfg.slots = route.slots
    cfg._preferred_backend = cfg.backend
    cfg._prefer_second_gpu = bool(cfg.second_gpu)
    cfg.lan = False
    cfg.api_host = LOCAL_HOST
    cfg.register_clients = False
    cfg.agents = []
    cfg.api_key = secrets.token_hex(24)
    with socket.socket() as sock:
        sock.bind((LOCAL_HOST, 0))
        cfg.api_port = sock.getsockname()[1]
    cfg._pool_key_path = root / f"{cfg.api_port}.key"
    cfg._pool_run_config_path = root / f"strata-{cfg.api_port}.json"
    cfg.second_gpu = len(route.gpus) == 2
    cfg.idle_unload_minutes = 0
    cfg.fit_context = True
    if preserve_extras:
        cfg.extra_args = _sanitize_extra_args(cfg.extra_args)
        cfg.extra_env = _sanitize_extra_env(cfg.extra_env)
    else:
        cfg.extra_args = cfg.extra_env = ""
    if dynamic or route.ram:
        cfg.basalt_memory = "ram"
    return cfg


def placement(route: Route, reserve: int, rows: dict | None = None) -> list[dict]:
    if rows is None:
        rows = pool_cards()
    cards = []
    for index in route.gpus:
        row = rows.get(index)
        if (not row or not row.get("mem_total") or row.get("memory_estimated")
                or (row.get("vendor") == "nvidia" and not str(row.get("uuid", "")).startswith("GPU-"))):
            raise RuntimeError(f"Missing telemetry for GPU {index}")
        free = (row.get("mem_free") or 0) - reserve - row.get("desktop_reserve_mib", 0)
        if free <= 0:
            raise RuntimeError(f"GPU {index} has insufficient free VRAM after reserve")
        cards.append(dict(row, mem_free=free))
    return cards


def _has_flag(cmd: list[str], *flags: str) -> bool:
    return any(tok == f or tok.startswith(f + "=") for tok in cmd for f in flags)


def prepare(
    cfg: Config,
    route: Route,
    library,
    cards: list[dict],
    reserve: int,
    *,
    extra_vram_reserve_mib: int = 0,
) -> dict:
    if len(cards) > 1 and any(c.get("vendor") != "nvidia" for c in cards):
        raise RuntimeError("Split placement requires two NVIDIA GPUs")
    engine = catalog.engine_of(route.model, library)
    errors = []
    for backend in backends(route.model, engine, cards[0], getattr(cfg, "_preferred_backend", cfg.backend)):
        cfg.backend = backend
        try:
            return _prepare_backend(
                cfg, route, library, cards, reserve,
                extra_vram_reserve_mib=extra_vram_reserve_mib,
            )
        except RuntimeError as exc:
            errors.append(f"{backend}: {exc}")
    raise RuntimeError(" / ".join(errors) or f"{engine} does not support this GPU placement")


def _call_prepare(
    cfg: Config,
    route: Route,
    library,
    cards: list[dict],
    reserve: int,
    extra_vram_reserve_mib: int = 0,
) -> dict:
    if extra_vram_reserve_mib:
        return prepare(cfg, route, library, cards, reserve, extra_vram_reserve_mib=extra_vram_reserve_mib)
    return prepare(cfg, route, library, cards, reserve)


def _prepare_backend(
    cfg: Config,
    route: Route,
    library,
    cards: list[dict],
    reserve: int,
    *,
    extra_vram_reserve_mib: int = 0,
) -> dict:
    total, avail = hardware.host_memory_gib()
    split = len(cards) == 2
    extra_reserve = max(0, int(extra_vram_reserve_mib or getattr(cfg, "_extra_vram_reserve_mib", 0) or 0))
    launch = supervisor.build_launch_spec(
        cfg, route.model, cfg.backend, cards[0], second_card=cards[1] if split else None,
        host_ram_gib=total, avail_ram_gib=avail, library=library,
        extra_vram_reserve_mib=extra_reserve, require_split=split,
    )
    if not launch["ok"]:
        raise RuntimeError(launch["error"])
    plan = launch["plan"]
    cmd = launch["cmd"]
    if launch["assets"].get("runtime_backend", cfg.backend) != cfg.backend:
        raise RuntimeError("Runtime backend differs from the planned device")
    if cfg.backend == "cuda":
        if "CUDA_VISIBLE_DEVICES" not in launch["env"]:
            raise RuntimeError("Engine does not support isolated CUDA placement")
        launch["env"]["CUDA_VISIBLE_DEVICES"] = ",".join(c["uuid"] for c in cards)
    elif cfg.backend == "hip":
        if launch["engine"] != "strata" or plan.get("strata_backend") != "hip":
            raise RuntimeError("Expected a Strata HIP worker")
        # With one usable Radeon, Strata finds it itself and skips a Ryzen's integrated graphics, which is often device 0.
        # It only does so when nobody has named a device. With several, name the one we planned for.
        env = launch["env"]
        if cards[0].get("strata_hip_cards", 1) > 1 and not (env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES")):
            env["HIP_VISIBLE_DEVICES"] = str(strata.find_hip_device(
                Path(launch["assets"]["engine_path"]), cards[0]["name"], plan["strata_pkg"]["archs"], env))
    else:
        device = cmd[cmd.index("--device") + 1] if "--device" in cmd else ""
        prefixes = ("vulkan",) if cfg.backend == "vulkan" else ("rocm", "hip")
        if not device.lower().startswith(prefixes):
            raise RuntimeError("Could not uniquely match GPU in llama.cpp device list")
    if launch["engine"] in ("strata", "q27"):
        capacity = cards[0]["mem_free"]
    elif launch["engine"] == "basalt":
        is_muse = basalt.is_museglimmer(route.model)
        if split and not is_muse and "--peer-reserve-mib" not in cmd:
            raise RuntimeError("Installed Basalt runtime lacks peer support")
        if split and is_muse and "--gpu-mode" not in cmd:
            raise RuntimeError("Installed Basalt runtime lacks split support")
        for card, flag in zip(cards, ("--vram-reserve-mib", "--peer-reserve-mib")):
            if flag in cmd:
                i = cmd.index(flag) + 1
                cmd[i] = str(max(int(cmd[i]), reserve + card.get("desktop_reserve_mib", 0)))
        # Basalt plans for adaptive expert residency on the primary alone, except dense Muse split.
        capacity = sum(c["mem_free"] for c in cards) if (split and is_muse) else cards[0]["mem_free"]
    else:
        if split:
            if min(c["mem_free"] for c in cards) < 2048:
                raise RuntimeError("Insufficient per-device VRAM for layer split")
            capacity = sum(c["mem_free"] for c in cards)
            i = cmd.index("--fit-target") + 1
            cmd[i] = str(int(cmd[i]) + reserve + max(c.get("desktop_reserve_mib", 0) for c in cards))
            # Force layer distribution even when the primary alone would suffice.
            cmd += ["--tensor-split", ",".join(str(int(c["mem_free"]) - 768) for c in cards)]
        else:
            capacity = cards[0]["mem_free"]
            # Pool already sized context and GPU layers; skip llama.cpp's redundant dry-run fit pass.
            if not _has_flag(cmd, "--fit", "-fit"):
                cmd += ["--fit", "off"]
        # On Windows, buffered reads avoid millions of 4 KiB mmap soft faults on load
        # and multi-second PTE teardown when terminating a swapped-out llama-server worker.
        if (cfg.backend == "cuda" and os.name == "nt" and launch["engine"] in ("llama_local", "llama_gemma", "llama_inkling", "llama_muse", "llama_mistral5")
                and not _has_flag(cmd, "--load-mode", "-lm")):
            cmd += ["--load-mode", "none"]
    needed = plan.get("needed_mib") or float(plan["needed_gib"]) * 1024
    # Plans that fill the card round their need to 0.1 GiB, which can be slightly more than the card has.
    if not 0 < needed <= capacity + (0 if plan.get("needed_mib") else GIB_ROUNDING_MIB):
        raise RuntimeError(f"Plan needs {needed:.0f} MiB VRAM, only {capacity:.0f} MiB available after reserve")
    # Same model, card and settings. The supervisor uses it when a new engine version does not start.
    launch["plan_again"] = lambda: _prepare_backend(
        cfg, route, library, cards, reserve, extra_vram_reserve_mib=extra_reserve,
    )
    return launch


def weight_paths(assets: dict, plan: dict | None = None) -> tuple[Path, ...]:
    """The files worth keeping in RAM, because the engine reads them again on the next load."""
    paths = [assets.get(k) for k in (
        "target_path", "drafter_path", "mmproj_path", "lora_path",
        "mtp_path", "loop_path", "dflash2_path", "vision_path",
    )]
    if (plan or {}).get("strata_ple_io") != "direct":  # Strata then reads the table past the OS cache.
        paths.append(assets.get("ple_path"))
    paths.extend((assets.get("file_paths") or {}).values())
    # These are the places for converted files. The projector is only converted when Vision is on.
    prep = assets.get("prep_paths") or {}
    paths.append(prep.get("gguf"))
    if assets.get("vision_path"):
        paths.append(prep.get("mmproj"))
    out: list[Path] = []
    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in (".safetensors", ".gguf", ".bin"):
                    out.append(child)
        else:
            out.append(p)
    return tuple(dict.fromkeys(out))


@dataclass
class Resident:
    worker: supervisor.Supervisor
    paths: tuple[Path, ...]
    active: int = 0
    tracker: metrics.Tracker = field(default_factory=metrics.Tracker)
    plan: dict = field(default_factory=dict)
    gpus: tuple[int, ...] = ()
    last_used: float = field(default_factory=time.perf_counter)
    vision: bool = False
    device_ids: tuple[str, ...] = ()
    goal: tuple[str, int] | None = None
    poll: threading.Thread | None = None  # Telemetry sample in flight.

    def capacity(self, helper: bool) -> int:
        cfg = self.worker.config
        slots = self.plan.get("slots") or cfg.slots or 1
        return routing.helper_capacity(self.plan, cfg, slots) if helper else slots


class Pool:
    def __init__(
        self,
        config: Config,
        profile: dict,
        root: Path,
        *,
        allow_empty: bool = False,
        preserve_extras: bool = False,
    ):
        self.config = config
        self.library = config.scan_library()
        self.routes, budget, self.reserve = parse_profile(profile, self.library)
        self.automatic = profile.get("automatic", False)
        self.dynamic = self.automatic or profile.get("dynamic", False)
        self._preserve_extras = preserve_extras
        if self.automatic:
            cards = pool_cards()
            if not cards and not allow_empty:
                raise ValueError("Automatic placement requires a supported GPU")
            self.routes = installed_routes(config, self.library, cards) if cards else {}
            if not self.routes and not allow_empty:
                raise ValueError("Install a supported model and its engine first")
        self.idle_seconds = 60 * profile.get("idle_minutes", 0)
        self.created_at = int(time.time())
        self.root = root
        self.cache = WeightCache(budget)
        self.live: dict[str, Resident] = {}
        self._stopping: dict[str, Resident] = {}
        self.warnings: dict[str, str] = {}
        self.park_notes: dict[str, str] = {}  # Why an unloaded model is not in RAM. Not an error.
        self._gpu_free_before: dict[str, float] = {}
        self._extra_vram_reserve: dict[str, int] = {}
        self.extra_vram_reserve_mib: int = 0
        self.changed = threading.Condition()
        self.closing = threading.Event()
        self.starting: str | None = None
        self.previous: dict[str, dict] = {}
        self.events = deque(maxlen=80)
        self.waiting = Counter()
        self._queue = {}
        self._blocked = set()
        self._blocked_tickets: set[int] = set()
        self._ticket = 0
        self.requests = Counter()
        self.router = routing.Router()
        self.router.challenge = adaptive.localbench(config)
        self.tuner = measured.Store(config)
        if self.automatic:
            self.tuner.check_updates(self.routes)
        self._goals = {}
        self._sizing = {}
        self._idle_cancel = None
        self.peers = peers.load(config, routing.ALIASES) if self.automatic else {}
        if self.automatic:
            self.router.update_devices(cards)
        self.load_times: dict[str, float] = {}
        self._park_seq = 0
        self._park_generation: dict[str, int] = {}
        self._park_queue: OrderedDict[str, tuple[int, tuple[Path, ...]]] = OrderedDict()
        self._parking_name: str | None = None
        self._parking_bytes = 0
        self._parking_cancel: threading.Event | None = None
        self._park_thread: threading.Thread | None = None
        self._sync_parking = 0

        if self.dynamic:
            threading.Thread(target=self._maintain, daemon=True, name="pool-memory").start()

    @contextmanager
    def _unlocked(self):
        """Temporarily release `self.changed` across blocking I/O, GPU probes, or pinning."""
        release_save = getattr(self.changed, "_release_save", None)
        if release_save is not None:
            saved = release_save()
            try:
                yield
            finally:
                self.changed._acquire_restore(saved)
        else:
            self.changed.release()
            try:
                yield
            finally:
                self.changed.acquire()

    def set_extra_vram_reserve(self, model_id: str, mib: int) -> None:
        with self.changed:
            value = max(0, int(mib or 0))
            if model_id:
                key = catalog.resolve_model_id(model_id)
                if value:
                    self._extra_vram_reserve[key] = value
                else:
                    self._extra_vram_reserve.pop(key, None)
            else:
                if value <= 0:
                    self._extra_vram_reserve.clear()
                self.extra_vram_reserve_mib = value
            self.changed.notify_all()

    def _extra_reserve_for(self, route: Route) -> int:
        return max(0, int(self._extra_vram_reserve.get(route.model, 0) or self.extra_vram_reserve_mib or 0))

    def gpu_free_before(self) -> dict[str, float]:
        with self.changed:
            return dict(self._gpu_free_before)

    def update_limits(
        self,
        *,
        ram_gib: int | None = None,
        idle_minutes: int | None = None,
        reserve_mib: int | None = None,
    ) -> None:
        with self.changed:
            if reserve_mib is not None:
                self.reserve = max(256, int(reserve_mib))
            if idle_minutes is not None:
                self.idle_seconds = max(0, int(idle_minutes)) * 60
            if ram_gib is not None:
                budget = int(ram_gib)
                if self.dynamic and budget == 0:
                    budget = int(hardware.host_memory_gib()[0] // 2)
                self.cache.budget = max(0, budget) * (1024 ** 3)
                prefer, protected = self._eviction_sets()
                while self.cache.entries and self.cache.used > self.cache.budget:
                    victim = self.cache._next_victim(prefer, protected)
                    if victim is None:
                        break
                    self.cache.drop(victim)
                    self._event(victim, "Released from RAM after limit update")
            self.changed.notify_all()

    def release_all_ram(self) -> list[str]:
        with self.changed:
            while self._parking_name is not None:
                self._cancel_park(self._parking_name, wait=True)
            for queued in list(self._park_queue):
                self._cancel_park(queued)
            released = list(self.cache.entries)
            for name in released:
                self.cache.drop(name)
                self.warnings.pop(name, None)
                self._event(name, "Released from RAM")
            if released:
                self.changed.notify_all()
            return released

    def refresh_library(self, library) -> None:
        """Publish a new catalog atomically. Keep leased and parked routes addressable."""
        cards = pool_cards()
        routes = installed_routes(self.config, library, cards) if cards else {}
        with self.changed:
            if self.closing.is_set():
                return
            for name, route in self.routes.items():
                if (name in self.live or name in self._stopping or self.waiting[name] or name == self.starting
                        or name in self.cache.entries or name in self._park_queue or name == self._parking_name):
                    routes.setdefault(name, route)
            if routes.keys() - self.routes.keys():
                self.tuner.not_before = time.monotonic() + 180
                self.tuner.pending.update({n: None for n in routes.keys() - self.routes.keys()})
            if any(r.build != self.routes[n].build for n, r in routes.items() if n in self.routes):
                self.tuner.check_updates(routes)
            self.library = library
            self.routes = routes

    def _resolve_request_locked(self, name: str) -> tuple[str, bool]:
        if not self.automatic or name in self.routes:
            return name, False
        # Existing clients may send the engine's API ID or -subagent alias. Never guess a quantization.
        for subagent in (False, True):
            fn = catalog.subagent_api_id if subagent else catalog.model_api_id
            matches = [mid for mid in self.routes if fn(mid, self.library) == name]
            if len(matches) == 1:
                return matches[0], subagent
            if len(matches) > 1:
                live_matches = [mid for mid in matches if mid in self.live]
                if len(live_matches) == 1:
                    return live_matches[0], subagent
                if self.config.model in matches:
                    return self.config.model, subagent
                raise ValueError("Ambiguous model name. Choose an exact ID from /v1/models")
        # Names of models that were renamed or replaced since the client was set up.
        renamed = catalog.resolve_model_id(name.removesuffix("-subagent"))
        if renamed in self.routes:
            return renamed, name.endswith("-subagent")
        return name, False

    def resolve_request(self, name: str) -> tuple[str, bool]:
        with self.changed:
            return self._resolve_request_locked(name)

    def explain_missing(self, name: str) -> tuple[str, str]:
        """Checks cards and files, so never call it with the pool lock held."""
        return explain_missing(self.config, self.library, pool_cards(), name)

    def request_name(self, name: str) -> str:
        return self.resolve_request(name)[0]

    def _model_card_locked(self, name: str) -> dict:
        route = self.routes[name]
        spec = catalog.get_model(route.model, self.library) or {}
        slot = self.live.get(name)
        cached = self.cache.entries.get(name)
        pool_state = (
            "starting" if name == self.starting else
            "stopping" if name in self._stopping else
            slot.worker.state if slot else
            "ram" if cached else
            "parking" if (name == self._parking_name or name in self._park_queue) else
            "cold"
        )
        status_value = (
            "loaded" if pool_state == "running" else
            "loading" if pool_state == "starting" else
            "unloaded"
        )
        cfg = self.config.for_model(route.model)
        ctx = None
        if slot and isinstance(slot.plan, dict):
            plan_ctx = slot.plan.get("context")
            if isinstance(plan_ctx, int) and not isinstance(plan_ctx, bool) and plan_ctx > 0:
                ctx = plan_ctx
        if ctx is None:
            for cand in (route.context_size, cfg.context_size, spec.get("context")):
                if isinstance(cand, int) and not isinstance(cand, bool) and cand > 0:
                    ctx = cand
                    break
        engine = str(spec.get("engine") or "")
        family = str(spec.get("family") or "")
        has_vision = bool(
            cfg.vision and (
                spec.get("mmproj")
                or engine in ("basalt", "q27")
                or family in ("gemma4", "inkling", "muse", "mistral5", "qwen4", "qwen38", "glm5")
            )
        )
        if route.vision_ready is not None:
            has_vision = cfg.vision and route.vision_ready
        if slot and slot.worker.state == "running":
            has_vision = slot.vision
        card: dict = {
            "id": name,
            "object": "model",
            "created": self.created_at,
            "owned_by": "ai-station",
            "name": str(spec.get("title") or name),
            "status": {"value": status_value},
            "architecture": {
                "input_modalities": ["text", "image"] if has_vision else ["text"],
                "output_modalities": ["text"],
            },
            "ai_station": {
                "model": route.model,
                "engine": engine,
                "family": family,
                "state": pool_state,
                "gpus": list(self._gpus(name)),
            },
        }
        if ctx:
            card["context_length"] = ctx
            card["max_model_len"] = ctx
            card["meta"] = {"n_ctx": ctx}
        return card

    def model_cards(self) -> list[dict]:
        """Return OpenAI/llama.cpp-compatible model cards with running models listed first."""
        with self.changed:
            running = [n for n in self.routes if n in self.live and self.live[n].worker.state == "running"]
            running_set = set(running)
            ordered = running + [n for n in self.routes if n not in running_set]
            cards = [self._model_card_locked(n) for n in ordered]
            if self.automatic and ordered:
                cards.extend(routing.card(n, self.created_at) for n in routing.ALIASES if n not in self.routes)
            cards.extend(self.peer_card(p) for p in self.peers.values())
            return cards

    def peer_card(self, peer):
        return dict(id=peer.alias, name=peer.model, object="model", created=self.created_at,
                    owned_by="ai-station", context_length=peer.context, ai_station={"peer": True})

    def model_card(self, raw_name: str) -> dict | None:
        with self.changed:
            if raw_name in self.peers:
                return self.peer_card(self.peers[raw_name])
            if self.automatic and self.routes and raw_name in routing.ALIASES and raw_name not in self.routes:
                return routing.card(raw_name, self.created_at)
            name, _ = self._resolve_request_locked(raw_name)
            if name not in self.routes:
                return None
            return self._model_card_locked(name)

    def default_running_route(self) -> str:
        """Return the sole currently running route when a client omits the model name."""
        with self.changed:
            running = [
                n for n, s in self.live.items()
                if s.worker.state == "running" and self.starting != n
            ]
            if len(running) == 1:
                return running[0]
            if len(running) > 1:
                raise ValueError("Multiple models are loaded; specify a model ID from /v1/models")
            raise ValueError("Expected a model name")

    @contextmanager
    def lease_running(self, model: str | None = None):
        """Lease an already-running worker without triggering loads or VRAM evictions."""
        with self.changed:
            if self.closing.is_set():
                raise RuntimeError("Pool is stopping")
            if isinstance(model, str) and model.strip():
                name, _ = self._resolve_request_locked(model.strip())
                if name not in self.routes:
                    raise KeyError("Unknown pool model")
                slot = self.live.get(name)
                if not slot or slot.worker.state != "running" or self.starting == name:
                    raise LookupError("Model is not currently loaded")
            else:
                running = [
                    (n, s) for n, s in self.live.items()
                    if s.worker.state == "running" and self.starting != n
                ]
                if not running:
                    raise LookupError("No model is currently loaded")
                name, slot = max(running, key=lambda item: item[1].last_used)
            slot.active += 1
        try:
            yield name, slot.worker
        finally:
            with self.changed:
                slot.active -= 1
                slot.last_used = time.perf_counter()
                self._blocked.clear()
                self._blocked_tickets.clear()
                self.changed.notify_all()

    def _maintain(self) -> None:
        while not self.closing.wait(5):
            with self.changed:
                if self.closing.is_set() or self.starting or self._stopping:
                    continue
                try:
                    self._reclaim_idle()
                except (RuntimeError, OSError):
                    LOG.exception("Pool memory maintenance failed")

    def _reclaim_idle(self) -> None:
        if self.idle_seconds:
            cutoff = time.perf_counter() - self.idle_seconds
            for name in list(self.live):
                if self.closing.is_set() or self.starting:
                    break
                slot = self.live.get(name)
                if not slot or slot.active or self.waiting[name] or slot.last_used > cutoff:
                    continue
                self._cancel_park(name)
                stopped = self._stop(name)
                self._schedule_park(name, stopped)
                self.changed.notify_all()
        for name in self.cache.trim(prefer_evict=set(self.live)):
            self._event(name, "Released from RAM under memory pressure")

    def _gpus(self, name: str) -> tuple[int, ...]:
        slot = self.live.get(name) or self._stopping.get(name)
        return slot.gpus if slot and slot.gpus else self.routes[name].gpus

    def _conflicts(self, name: str) -> list[str]:
        if self.dynamic:
            # Other residents may fit alongside this one. Decide with fresh telemetry.
            return [name] if name in self.live else []
        devices = set(self.routes[name].gpus)
        return [n for n in self.live if devices.intersection(self._gpus(n))]

    def _event(self, name: str, message: str) -> None:
        self.events.appendleft({"time": time.time(), "name": name, "message": message})

    def poll_targets(self) -> list:
        # Never hold the admission lock across worker HTTP calls.
        with self.changed:
            return [(self._gpus(n)[0], s) for n, s in self.live.items()
                    if s.worker.state == "running"]

    @staticmethod
    def _session(slot: Resident) -> dict:
        snap = slot.worker.snapshot()
        if not isinstance(snap, dict):
            return {}
        key = slot.worker.config.api_key
        if key:
            snap["log"] = [line.replace(key, "[redacted]") for line in snap.get("log", [])]
        return {"server": snap, "metrics": slot.tracker.snapshot()}

    def telemetry(self, selected: str) -> dict:
        with self.changed:
            if selected not in self.routes:
                selected = next(iter(self.live), next(iter(self.routes), ""))
            slot = self.live.get(selected)
            session = self._session(slot) if slot else self.previous.get(selected, {})
            return {"name": selected, "events": list(self.events), **session}

    def reset_stats(self, name: str) -> None:
        with self.changed:
            if not isinstance(name, str) or name not in self.routes:
                raise ValueError("Select a pool slot")
            self.requests.pop(name, None)
            self.previous.pop(name, None)
            if name in self.live:
                self.live[name].tracker.reset()

    def routing_status(self):
        with self.changed:
            queue = [dict(model=name, priority=priority, seconds=round(time.monotonic()-since, 1))
                     for name, priority, since in self._queue.values()]
            demand = self.router.demand
            return dict(decisions=list(self.router.decisions), queue=queue,
                        peers=[p.snapshot() for p in self.peers.values()],
                        active=[dict(item, seconds=round(time.monotonic()-item["since"], 1))
                                for item in demand.running.values()],
                        devices=[{k: gpu.get(k) for k in ("index", "name", "mem_total", "mem_free", "display_active", "util")}
                                 for gpu in self.router._devices[1].values()],
                        residents=[dict(model=name, gpus=s.gpus, active=s.active, slots=s.plan.get("slots") or 1,
                                        context=s.plan.get("context"), state=s.worker.state, tuning=s.plan.get("measured_profile"),
                                        waiting=self.waiting[name]) for name, s in self.live.items()])

    def status(self) -> dict:
        with self.changed:
            result = {}
            for name, route in self.routes.items():
                slot = self.live.get(name)
                cached = self.cache.entries.get(name)
                result[name] = {
                    "model": route.model, "gpus": self._gpus(name),
                    "backend": getattr(slot.worker.config, "backend", None) if slot else None,
                    "ram": self.dynamic or route.ram,
                    "state": ("starting" if name == self.starting else
                              "stopping" if name in self._stopping else
                              slot.worker.state if slot else "ram" if cached else
                              "parking" if (name == self._parking_name or name in self._park_queue) else "cold"),
                    "active": slot.active if slot else 0,
                    "waiting": self.waiting[name],
                    "requests": self.requests[name],
                    "load_seconds": self.load_times.get(name),
                    "context": slot.plan.get("context") if slot else None,
                    "slots": slot.plan.get("slots") if slot else None,
                    "planned_gib": slot.plan.get("needed_gib") if slot else None,
                    "locked_bytes": cached[0] if cached else 0,
                    "warning": (self.warnings.get(name) or self.park_notes.get(name)
                                or (slot.worker.error if slot and slot.worker.state == "error" else None)),
                }
            return {
                "models": result, "automatic": self.automatic, "dynamic": self.dynamic,
                "ram_bytes": self.cache.used, "ram_limit": self.cache.budget,
            }

    def _stop_many(self, names: list[str]) -> list[tuple[str, Resident]]:
        if not names:
            return []
        detached: list[tuple[str, Resident, dict]] = []
        for name in names:
            slot = self.live[name]
            if slot.active:
                raise PoolConflictError("active_generations", "Model has active requests")
            detached.append((name, slot, self._session(slot)))
        for name, slot, _ in detached:
            del self.live[name]
            self._stopping[name] = slot
        self.changed.notify_all()

        results: list[tuple[str, Resident, dict, bool, str]] = []
        try:
            with self._unlocked():
                for name, slot, last in detached:
                    ok, message = slot.worker.stop()
                    results.append((name, slot, last, ok, message))
        except BaseException:
            stopped_names = {name for name, _, _, ok, _ in results if ok}
            for name, slot, _ in detached:
                self._stopping.pop(name, None)
                if name not in stopped_names:
                    self.live[name] = slot
            self.changed.notify_all()
            raise

        stopped: list[tuple[str, Resident]] = []
        first_error: str | None = None
        for name, slot, last, ok, message in results:
            self._stopping.pop(name, None)
            if not ok:
                self.live[name] = slot
                if first_error is None:
                    first_error = message
                continue
            for idx in slot.gpus:
                if (not any(idx in other.gpus for other in self.live.values())
                        and not any(idx in other.gpus for other in self._stopping.values())):
                    prefix = f"{idx}|"
                    for gkey in [k for k in self._gpu_free_before if k.startswith(prefix)]:
                        self._gpu_free_before.pop(gkey, None)
            self.previous[name] = last
            self._event(name, "Unloaded from GPU")
            slot.worker.config.key_file_path.unlink(missing_ok=True)
            stopped.append((name, slot))
        if stopped:
            self._blocked.clear()
            self._blocked_tickets.clear()
        self.changed.notify_all()
        if first_error is not None:
            raise RuntimeError(first_error)
        return stopped

    def _stop(self, name: str) -> Resident:
        return self._stop_many([name])[0][1]

    def _await_exit(self, name: str, cancel=None) -> bool:
        """Plan only after a stopped engine has returned its RAM and VRAM. Telemetry lags behind."""
        started, had_to_wait = time.monotonic(), False
        while supervisor.exiting() and not self.closing.is_set() and not (cancel and cancel.is_set()):
            had_to_wait = True
            self.changed.wait(0.05)
        waited = time.monotonic() - started
        if waited > 1:
            self._event(name, f"Waited {waited:.0f} s for the previous engine to release its memory")
        return had_to_wait

    def _notify_changed(self) -> None:
        with self.changed:
            self.changed.notify_all()

    def _eviction_sets(self) -> tuple[set[str], set[str]]:
        protected = {self.starting} if self.starting else set()
        return set(self.live) - protected, protected

    def _record_evictions(self, before: set[str], name: str) -> None:
        for evicted in before.difference(self.cache.entries):
            if evicted != name:
                self._event(evicted, "Released from RAM to make space")

    def _make_ram_room(self, name: str, launch: dict) -> None:
        """Basalt sizes its expert tier from free RAM at start and reads the rest from SSD.

        Parked weights are only a cache, so they must not push a running model to disk.
        """
        if launch.get("engine") != "basalt":
            return
        table = basalt.pack_spec(self.routes[name].model).get("placement_ram_gib") or {}
        need = table.get((launch.get("plan") or {}).get("basalt_memory_effective"), 0)
        if not need:
            return
        before = set(self.cache.entries)
        prefer, protected = self._eviction_sets()
        self.cache.trim(int(need * 2**30), prefer_evict=prefer, protected=protected)
        self._record_evictions(before, name)
        free = hardware.host_memory_gib()[1]
        if 0 < free < need:
            self._event(name, f"Only {free:.0f} of {need:.0f} GiB RAM free. Reading experts from SSD is much slower.")

    def _record_park_failure(self, name: str, exc: BaseException) -> None:
        self.park_notes[name] = f"Not kept in RAM, so the next load reads from disk. {exc}"
        LOG.warning("%s: %s", name, self.park_notes[name])
        self._event(name, self.park_notes[name])

    def _park(self, name: str, slot: Resident) -> None:
        if not (self.dynamic or (name in self.routes and self.routes[name].ram)) or self.closing.is_set():
            return
        if getattr(self.cache.park, "__func__", None) is not WeightCache.park:
            # Support callers or tests that replace WeightCache.park directly.
            before = set(self.cache.entries)
            prefer, protected = self._eviction_sets()
            extra = self._parking_bytes
            try:
                with self._unlocked():
                    self.cache.park(
                        name, slot.paths, dynamic=self.dynamic,
                        prefer_evict=prefer, protected=protected, extra_locked=extra,
                    )
                self._event(name, "Parked in RAM")
            except (AttributeError, OSError, ValueError, MemoryError) as exc:
                self._record_park_failure(name, exc)
            finally:
                self._record_evictions(before, name)
            return

        self._sync_parking += 1
        try:
            while self._parking_name is not None and not self.closing.is_set():
                self.changed.wait()
            if self.closing.is_set() or not (self.dynamic or (name in self.routes and self.routes[name].ram)):
                return
            if self.cache.touch_if_cached(name, slot.paths):
                self._park_queue.pop(name, None)
                self._event(name, "Parked in RAM")
                return
            self._park_seq += 1
            gen = self._park_seq
            self._park_generation[name] = gen
            self._park_queue.pop(name, None)
            before = set(self.cache.entries)
            try:
                prefer, protected = self._eviction_sets()
                self.cache.drop(name)
                size, sig = self.cache.measure(slot.paths)
                self.cache.make_room(
                    size, dynamic=self.dynamic, prefer_evict=prefer,
                    protected=protected, extra_locked=self._parking_bytes,
                )
            except (AttributeError, OSError, ValueError, MemoryError) as exc:
                self._record_park_failure(name, exc)
                self.changed.notify_all()
                return
            finally:
                self._record_evictions(before, name)
            cancel = threading.Event()
            self._parking_name = name
            self._parking_bytes = size
            self._parking_cancel = cancel
            self.changed.notify_all()
        finally:
            self._sync_parking -= 1
            self.changed.notify_all()

        mapped = 0
        stack: ExitStack | None = None
        err: BaseException | None = None
        cancelled = False
        to_close: list[ExitStack] = []
        try:
            with self._unlocked():
                try:
                    mapped, stack = self.cache.map_and_pin(slot.paths, size, cancel=cancel)
                except PinCancelled:
                    cancelled = True
                except (AttributeError, OSError, ValueError, MemoryError) as exc:
                    err = exc
            self._parking_name = None
            self._parking_bytes = 0
            self._parking_cancel = None
            stale = (cancelled or cancel.is_set() or self.closing.is_set()
                     or self._park_generation.get(name) != gen)
            if stale:
                if stack is not None:
                    to_close.append(stack)
                    stack = None
            elif err is not None:
                self._record_park_failure(name, err)
            else:
                before = set(self.cache.entries)
                try:
                    prefer, protected = self._eviction_sets()
                    self.cache.drop(name)
                    self.cache.make_room(
                        mapped, dynamic=self.dynamic, prefer_evict=prefer,
                        protected=protected, already_locked=True,
                    )
                    self.cache.entries[name] = (mapped, stack)
                    self.cache.files[name] = sig
                    self._event(name, "Parked in RAM")
                    stack = None
                except (AttributeError, OSError, ValueError, MemoryError) as exc:
                    self._record_park_failure(name, exc)
                    if stack is not None:
                        to_close.append(stack)
                        stack = None
                finally:
                    self._record_evictions(before, name)
        finally:
            if self._parking_name == name and self._parking_cancel is cancel:
                self._parking_name = None
                self._parking_bytes = 0
                self._parking_cancel = None
            if stack is not None:
                to_close.append(stack)
            self.changed.notify_all()
            if to_close:
                with self._unlocked():
                    for item in to_close:
                        item.close()

    def _cancel_park(self, name: str, *, wait: bool = False) -> None:
        self._park_queue.pop(name, None)
        self._park_seq += 1
        self._park_generation[name] = self._park_seq
        if self._parking_name == name and self._parking_cancel is not None:
            self._parking_cancel.set()
        if wait:
            self.changed.wait_for(lambda: self._parking_name != name)

    def _schedule_park(self, name: str, slot: Resident) -> None:
        """Pin displaced weights asynchronously so the incoming request runs immediately."""
        if not (self.dynamic or (name in self.routes and self.routes[name].ram)) or self.closing.is_set():
            return
        if self.cache.touch_if_cached(name, slot.paths):
            self._park_queue.pop(name, None)
            self._event(name, "Parked in RAM")
            return
        self._park_seq += 1
        gen = self._park_seq
        self._park_generation[name] = gen
        self._park_queue.pop(name, None)
        self._park_queue[name] = (gen, slot.paths)
        if self._park_thread is None or not self._park_thread.is_alive():
            thread = threading.Thread(target=self._park_loop, daemon=True, name="pool-park")
            self._park_thread = thread
            thread.start()
        self.changed.notify_all()

    def _park_loop(self) -> None:
        thread = threading.current_thread()
        try:
            while True:
                to_close: list[ExitStack] = []
                with self.changed:
                    while (
                        (self.starting is not None or self._sync_parking > 0 or self._parking_name is not None)
                        and not self.closing.is_set()
                        and self._park_queue
                    ):
                        self.changed.wait()
                    if self.closing.is_set() or not self._park_queue:
                        # Allow the next producer to start a worker before releasing the lock.
                        self._park_thread = None
                        self.changed.notify_all()
                        return
                    name, (gen, paths) = self._park_queue.popitem(last=False)
                    if self._park_generation.get(name) != gen:
                        continue
                    if not (self.dynamic or (name in self.routes and self.routes[name].ram)):
                        continue
                    if self.cache.touch_if_cached(name, paths):
                        self._event(name, "Parked in RAM")
                        self.changed.notify_all()
                        continue
                    before = set(self.cache.entries)
                    try:
                        prefer, protected = self._eviction_sets()
                        self.cache.drop(name)
                        size, sig = self.cache.measure(paths)
                        self.cache.make_room(size, dynamic=self.dynamic, prefer_evict=prefer, protected=protected)
                    except (AttributeError, OSError, ValueError, MemoryError) as exc:
                        self._record_park_failure(name, exc)
                        self.changed.notify_all()
                        continue
                    finally:
                        self._record_evictions(before, name)
                    cancel = threading.Event()
                    self._parking_name = name
                    self._parking_bytes = size
                    self._parking_cancel = cancel
                    self.changed.notify_all()

                mapped = 0
                stack: ExitStack | None = None
                err: BaseException | None = None
                cancelled = False
                try:
                    mapped, stack = self.cache.map_and_pin(paths, size, cancel=cancel)
                except PinCancelled:
                    cancelled = True
                except (AttributeError, OSError, ValueError, MemoryError) as exc:
                    err = exc

                with self.changed:
                    self._parking_name = None
                    self._parking_bytes = 0
                    self._parking_cancel = None
                    stale = (cancelled or cancel.is_set() or self.closing.is_set()
                             or self._park_generation.get(name) != gen)
                    if stale:
                        if stack is not None:
                            to_close.append(stack)
                    elif err is not None:
                        self._record_park_failure(name, err)
                    else:
                        before = set(self.cache.entries)
                        try:
                            prefer, protected = self._eviction_sets()
                            self.cache.drop(name)
                            self.cache.make_room(
                                mapped, dynamic=self.dynamic, prefer_evict=prefer,
                                protected=protected, already_locked=True,
                            )
                            self.cache.entries[name] = (mapped, stack)
                            self.cache.files[name] = sig
                            self._event(name, "Parked in RAM")
                            stack = None
                        except (AttributeError, OSError, ValueError, MemoryError) as exc:
                            self._record_park_failure(name, exc)
                            if stack is not None:
                                to_close.append(stack)
                        finally:
                            self._record_evictions(before, name)
                    self.changed.notify_all()

                for item in to_close:
                    item.close()
        finally:
            with self.changed:
                if self._park_thread is thread:
                    self._parking_name = None
                    self._parking_bytes = 0
                    self._parking_cancel = None
                    self._park_thread = None
                    self.changed.notify_all()

    def unload(self, name: str, cold: bool) -> None:
        with self.changed:
            mutated = False
            try:
                while True:
                    if self.starting:
                        raise PoolConflictError("model_loading", "Pool is changing placement")
                    if name in self._stopping:
                        self.changed.wait()
                        continue
                    if not (cold or name in self.live) or self._parking_name != name:
                        break
                    self._cancel_park(name, wait=True)
                    mutated = True
                if cold or name in self.live:
                    if name in self._park_queue:
                        mutated = True
                    self._cancel_park(name)
                slot = None
                if name in self.live:
                    slot = self._stop(name)
                    mutated = True
                if slot is not None and not cold:
                    self._park(name, slot)
                if cold:
                    if name in self.cache.entries:
                        self._event(name, "Released from RAM")
                        mutated = True
                    self.cache.drop(name)
                    self.warnings.pop(name, None)
                    self.park_notes.pop(name, None)
            finally:
                if mutated:
                    self.changed.notify_all()

    def unload_many(
        self,
        names: list[str] | None = None,
        *,
        gpus: set[int] | None = None,
        cold: bool = False,
    ) -> tuple[list[str], list[str], list[str]]:
        """Atomically validate and unload targeted slots; returns (unloaded, parked, released)."""
        with self.changed:
            unloaded: list[str] = []
            parked: list[str] = []
            released: list[str] = []
            cancelled_park = False
            try:
                while True:
                    if self.starting:
                        raise PoolConflictError("model_loading", "Pool is changing placement")
                    if names is not None and gpus is not None:
                        raise ValueError("Specify either model or gpus, not both")
                    if names is not None:
                        targets = []
                        for name in names:
                            if name not in self.routes:
                                raise ValueError(f"Unknown pool model: {name}")
                            if name not in targets:
                                targets.append(name)
                    else:
                        targets = [
                            name for name in self.routes
                            if gpus is None or gpus.intersection(self._gpus(name))
                        ]
                    if any(name in self._stopping for name in targets):
                        self.changed.wait()
                        continue
                    live_targets = [name for name in targets if name in self.live]
                    busy = [name for name in live_targets if self.live[name].active]
                    if busy:
                        raise PoolConflictError(
                            "active_generations",
                            f"Model pool has active requests on: {', '.join(busy)}",
                        )
                    active_park = next(
                        (name for name in targets if (cold or name in live_targets) and self._parking_name == name),
                        None,
                    )
                    if active_park is None:
                        break
                    self._cancel_park(active_park, wait=True)
                    cancelled_park = True
                for name in targets:
                    if cold or name in live_targets:
                        if name in self._park_queue:
                            cancelled_park = True
                        self._cancel_park(name)
                stopped_slots = self._stop_many(live_targets) if live_targets else []
                unloaded.extend(name for name, _ in stopped_slots)
                if not cold:
                    for name, slot in stopped_slots:
                        if self.closing.is_set():
                            break
                        self._park(name, slot)
                        if name in self.cache.entries:
                            parked.append(name)
                if cold:
                    for name in targets:
                        if name in self.cache.entries:
                            self._event(name, "Released from RAM")
                            released.append(name)
                        self.cache.drop(name)
                        self.warnings.pop(name, None)
                        self.park_notes.pop(name, None)
            finally:
                if unloaded or released or cancelled_park:
                    self.changed.notify_all()
            return unloaded, parked, released

    def _dynamic_plan(
        self,
        name: str,
        cfg: Config,
        stopped: dict[str, Resident],
        *,
        preferred_gpus: tuple[int, ...] | None = None,
        required_gpu: str | None = None,
        check_client: Callable[[], None] | None = None,
    ) -> tuple:
        """Prefer a live fit. Only consider eviction on devices that could run this model."""
        route = self.routes[name]
        candidates = [route]
        if len(route.gpus) == 1:
            devices = sorted({i for r in self.routes.values() for i in r.gpus})
            candidates.extend(replace(route, gpus=(i,)) for i in devices if i not in route.gpus)
        retry_until = 0.0
        while not self.closing.is_set():
            if self._await_exit(name):
                retry_until = time.monotonic() + 3
            if check_client:
                check_client()
            library = self.library
            reserve = self.reserve
            extra_reserve = self._extra_reserve_for(route)
            cfg._extra_vram_reserve_mib = extra_reserve
            with self._unlocked():
                rows = pool_cards()
            if self.closing.is_set():
                raise RuntimeError("Pool is stopping")
            if self.automatic:
                rows = {i: dict(card, desktop_reserve_mib=routing.desktop_reserve(card))
                        for i, card in rows.items()}
            if required_gpu:
                # Resolve against the fresh launch inventory on every retry. A manual
                # pin never widens to another GPU, including a two-device split.
                indices = [i for i, card in rows.items() if routing.gpu_id(card) == required_gpu]
                if len(indices) != 1:
                    raise RuntimeError("Pinned GPU unavailable")
                tiers = [[replace(route, gpus=tuple(indices))]]
            elif self.automatic:
                devices = sorted(rows, key=lambda i: rows[i].get("mem_free") or 0, reverse=True)
                if not devices:
                    raise RuntimeError("Missing GPU telemetry")
                can_split = supports_split(route.model, catalog.engine_of(route.model, library))
                cuda = [i for i in devices if rows[i].get("vendor") == "nvidia"]
                pref = tuple(i for i in (preferred_gpus or ()) if i in rows)
                if pref:
                    pref_cands = [replace(route, gpus=(i,)) for i in pref]
                    if can_split and getattr(cfg, "_prefer_second_gpu", False):
                        pref_cands.extend(replace(route, gpus=(i, j)) for i in pref if i in cuda for j in cuda if i != j)
                    rest_cands = [replace(route, gpus=(i,)) for i in devices if i not in pref]
                    if can_split:
                        rest_cands.extend(
                            replace(route, gpus=(i, j))
                            for i in cuda for j in cuda
                            if i != j and (i, j) not in {c.gpus for c in pref_cands}
                        )
                    tiers = [pref_cands, rest_cands]
                else:
                    all_cands = [replace(route, gpus=(i,)) for i in devices]
                    if can_split:
                        all_cands.extend(replace(route, gpus=(i, j)) for i in cuda for j in cuda if i != j)
                    tiers = [all_cands]
            else:
                tiers = [candidates]
            errors = []
            victims = []
            busy = False
            for tier in tiers:
                tier_victims = []
                tier_busy = False
                for candidate in tier:
                    cfg.second_gpu = len(candidate.gpus) == 2
                    try:
                        with self._unlocked():
                            cards = placement(candidate, reserve, rows)
                            launch = _call_prepare(cfg, candidate, library, cards, reserve, extra_reserve)
                        if self.closing.is_set():
                            raise RuntimeError("Pool is stopping")
                        return cards, launch
                    except RuntimeError as exc:
                        errors.append(f"GPU {candidate.gpus}: {exc}")
                    if self.closing.is_set():
                        raise RuntimeError("Pool is stopping")
                    occupants = [n for n in self.live if set(candidate.gpus).intersection(self._gpus(n))]
                    if not occupants:
                        continue
                    # Probe an upper bound only. Never launch from estimated free memory.
                    possible = dict(rows)
                    for i in candidate.gpus:
                        if i in rows and rows[i].get("mem_free") is not None:
                            possible[i] = dict(rows[i], mem_free=rows[i].get("mem_total"))
                    try:
                        with self._unlocked():
                            probe = placement(candidate, reserve, possible)
                            _call_prepare(cfg, candidate, library, probe, reserve, extra_reserve)
                    except RuntimeError:
                        continue
                    if self.closing.is_set():
                        raise RuntimeError("Pool is stopping")
                    occupants = [n for n in self.live if set(candidate.gpus).intersection(self._gpus(n))]
                    idle = [n for n in occupants if not self.live[n].active]
                    if not idle:
                        if occupants:
                            tier_busy = True
                        continue
                    tier_victims.append(min(idle, key=lambda n: self.live[n].last_used))
                if tier_victims or tier_busy:
                    victims = tier_victims
                    busy = tier_busy
                    break
            # Drivers may report a stale allocation briefly after process exit.
            if time.monotonic() < retry_until:
                self.changed.wait(0.05)
                continue
            if victims:
                if check_client:
                    check_client()
                live_victims = [n for n in victims if n in self.live and not self.live[n].active]
                if not live_victims:
                    raise PoolConflictError("active_generations", "GPU in use by active requests")
                victim = min(live_victims, key=lambda n: self.live[n].last_used + self.router.demand.retention(n)) if self.automatic else live_victims[0]
                self._event(victim, f"Making room for {name}")
                stopped[victim] = self._stop(victim)
                retry_until = time.monotonic() + 3
            elif busy:
                raise PoolConflictError("active_generations", "GPU in use by active requests")
            else:
                raise RuntimeError(" / ".join(errors))
        raise RuntimeError("Pool is stopping")

    def _fixed_plan(self, route: Route, cfg: Config, after_stop: bool) -> tuple:
        # WDDM may report the previous allocation for a short time after process exit.
        deadline = time.monotonic() + (3 if after_stop else 0)
        while True:
            library = self.library
            reserve = self.reserve
            extra_reserve = self._extra_reserve_for(route)
            cfg._extra_vram_reserve_mib = extra_reserve
            try:
                with self._unlocked():
                    cards = placement(route, reserve)
                    launch = _call_prepare(cfg, route, library, cards, reserve, extra_reserve)
                if self.closing.is_set():
                    raise RuntimeError("Pool is stopping")
                return cards, launch
            except RuntimeError as exc:
                if time.monotonic() >= deadline or "vram" not in str(exc).lower() or self.closing.is_set():
                    raise
                self.changed.wait(0.05)

    def _start(self, name: str, stopped: dict[str, Resident], *,
                preferred_gpus: tuple[int, ...] | None = None, required_gpu: str | None = None,
                check_client: Callable[[], None] | None = None) -> Resident:
        while True:
            try:
                return self._launch(name, stopped, preferred_gpus=preferred_gpus, required_gpu=required_gpu,
                                    check_client=check_client)
            except _GpuAllocationError as exc:
                if check_client:
                    check_client()
                # The engine exceeded its estimate. Each retry must free a real worker.
                devices = set(exc.gpus)
                others = [n for n in self.live if devices.intersection(self._gpus(n))]
                idle = [n for n in others if not self.live[n].active]
                if not idle:
                    if others:
                        self.changed.notify_all()
                        raise PoolConflictError("active_generations", "GPU in use by active requests") from exc
                    raise
                victim = min(idle, key=lambda n: self.live[n].last_used)
                self._event(victim, f"Retrying {name} after a GPU allocation failure")
                stopped[victim] = self._stop(victim)

    def _launch(self, name: str, stopped: dict[str, Resident], *,
                preferred_gpus: tuple[int, ...] | None = None, required_gpu: str | None = None,
                check_client: Callable[[], None] | None = None) -> Resident:
        route = self.routes[name]
        # Avoid competing with an unfinished background VirtualLock for the model about to load.
        self._cancel_park(name, wait=True)
        if self.closing.is_set():
            raise RuntimeError("Pool is stopping")
        if check_client:
            check_client()
        cfg = worker_config(self.config, route, self.root, dynamic=self.dynamic, preserve_extras=self._preserve_extras)
        if self.dynamic:
            shape = self._sizing.get(name)
            if shape and shape[0] > 1:
                cfg.slots = shape[0]
                cfg.context_size = shape[1] or cfg.context_size
            try:
                cards, launch = self._dynamic_plan(name, cfg, stopped, preferred_gpus=preferred_gpus,
                                                   required_gpu=required_gpu, check_client=check_client)
            except RuntimeError:
                if not shape or shape[0] == 1:
                    raise
                cfg = worker_config(self.config, route, self.root, dynamic=True, preserve_extras=self._preserve_extras)
                cards, launch = self._dynamic_plan(name, cfg, stopped, preferred_gpus=preferred_gpus,
                                                   required_gpu=required_gpu, check_client=check_client)
        else:
            waited = self._await_exit(name)
            cards, launch = self._fixed_plan(route, cfg, waited or bool(stopped))
        if check_client:
            check_client()
        if self.dynamic and name in self.live:
            # Migration was deferred until the target plan succeeded.
            stopped[name] = self._stop(name)
        self._make_ram_room(name, launch)
        if self.automatic and name in self._goals:
            role, context = self._goals[name]
            try:
                with self._unlocked():
                    recipe = measured.replay(self, name, cfg, cards, launch, role, context, cfg.slots)
            except (ValueError, KeyError, TypeError, RuntimeError, OSError):
                recipe = None
            if self.closing.is_set():
                raise RuntimeError("Pool is stopping")
            if recipe:
                if check_client:
                    check_client()
                try:
                    return self._activate(name, recipe[0], cards, recipe[1])
                except (RuntimeError, OSError):
                    if name in self.live or self.closing.is_set():
                        raise
                    self._event(name, "Measured configuration unavailable, retrying planner settings")
        if check_client:
            check_client()
        return self._activate(name, cfg, cards, launch)

    def _activate(self, name, cfg, cards, launch):
        route = self.routes[name]
        tracker = metrics.Tracker()
        worker = supervisor.Supervisor(cfg, on_log_line=tracker.ingest_log_line)
        gpu_indices = tuple(card["index"] for card in cards)
        for card in cards:
            idx = card["index"]
            gkey = hardware.gpu_key(card)
            if gkey and gkey not in self._gpu_free_before and not any(idx in s.gpus for s in self.live.values()):
                if card.get("mem_free") is not None:
                    self._gpu_free_before[gkey] = (float(card["mem_free"]) + self.reserve
                                                   + card.get("desktop_reserve_mib", 0))
        slot = Resident(worker, weight_paths(launch["assets"], launch.get("plan")), tracker=tracker, plan=launch.get("plan", {}),
                        gpus=gpu_indices, device_ids=tuple(routing.gpu_id(c) for c in cards),
                        vision=routing.can_see(
                            launch.get("engine"), launch["assets"], cfg, launch.get("cmd", [])))
        self.live[name] = slot
        try:
            ok, message = worker.start(
                route.model, cfg.backend, cards[0], all_gpus=cards, library=self.library,
                prepared_launch=launch, skip_port_probe=True, on_state_change=self._notify_changed,
            )
            if not ok:
                raise RuntimeError(message)
            while worker.state == "starting":
                if self.closing.is_set():
                    raise RuntimeError("Pool is stopping")
                self.changed.wait(0.1)
            if worker.state != "running":
                error = worker.error or "Engine failed to start"
                if self.dynamic and worker.hint.startswith("GPU ran out of VRAM"):
                    raise _GpuAllocationError(error, slot.gpus)
                raise RuntimeError(error)
        except BaseException:
            self._stop(name)
            raise
        if isinstance(worker.launch, dict) and worker.launch is not launch:
            # Another engine version took over, so admission has to use its slots, files and abilities.
            launch = worker.launch
            slot.paths, slot.plan = weight_paths(launch["assets"], launch["plan"]), launch["plan"]
            slot.vision = routing.can_see(launch["engine"], launch["assets"], cfg, launch["cmd"])
            self._event(name, worker.notice)
        if self._sizing.get(name, (1, 0))[1] and cfg.slots > 1:
            slot.plan["adaptive_context"] = True
        slot.last_used = time.perf_counter()
        # Keep unchanged pinned mappings across reloads (they share physical pages with the OS cache)
        # so the next eviction avoids re-locking tens of GiB.
        if not (self.dynamic or route.ram) or not self.cache.touch_if_cached(name, slot.paths):
            self.cache.drop(name)
        self.previous.pop(name, None)
        self.warnings.pop(name, None)
        self.park_notes.pop(name, None)
        return slot

    def _run_reserved_start(
        self,
        name: str,
        *,
        queued: bool = False,
        ticket: int | None = None,
        preferred_gpus: tuple[int, ...] | None = None,
        required_gpu: str | None = None,
        check_client: Callable[[], None] | None = None,
    ) -> Resident:
        """Execute a start whose `self.starting == name` reservation is already held."""
        stopped: dict[str, Resident] = {}
        notify = True
        try:
            for n in self._conflicts(name):
                if required_gpu and required_gpu not in self.live[n].device_ids:
                    continue
                if check_client:
                    check_client()
                stopped[n] = self._stop(n)
            started = time.monotonic()
            self._event(name, "Loading parked weights" if name in self.cache.entries else "Starting engine")
            if check_client:
                slot = self._start(name, stopped, preferred_gpus=preferred_gpus, required_gpu=required_gpu,
                                   check_client=check_client)
            elif required_gpu:
                slot = self._start(name, stopped, required_gpu=required_gpu)
            elif preferred_gpus is not None:
                slot = self._start(name, stopped, preferred_gpus=preferred_gpus)
            else:
                slot = self._start(name, stopped)
            slot.goal = self._goals.get(name)
            self.load_times[name] = round(time.monotonic() - started, 2)
            self._event(name, f"Ready in {self.load_times[name]} s")
            return slot
        except PoolConflictError:
            if queued:
                self._blocked.add(name)
                if ticket is not None:
                    self._blocked_tickets.add(ticket)
            # Two blocked leases must not continually wake each other to re-plan.
            notify = not queued or bool(stopped)
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            self.warnings[name] = str(exc)
            self._event(name, f"Load failed: {exc}")
            raise
        finally:
            self.starting = None
            has_runnable_waiter = any(
                t not in self._blocked_tickets and (other not in self._blocked or other in self.live)
                for t, (other, _, _) in self._queue.items()
            )
            if (notify or self._park_queue or self._sync_parking > 0
                    or self.closing.is_set() or has_runnable_waiter):
                self.changed.notify_all()
            # Keep the incoming weights pinned through readiness, even with a one-model cache.
            for n, previous in stopped.items():
                if n != name and not self.closing.is_set():
                    self._schedule_park(n, previous)

    def start_async(
        self,
        name: str,
        *,
        preferred_gpus: tuple[int, ...] | None = None,
        force_reload: bool = False,
    ) -> tuple[str, threading.Event, list[BaseException]]:
        """Atomically reserve `self.starting` and load `name` on a background thread.

        Returns `(status, done_event, error_box)` where `status` is `"already_loaded"`
        or `"loading"`. `self.starting` is visible before returning so an immediate
        status poll observes `"starting"` and concurrent mutations cannot race ahead.
        Reservation errors, including an overlapping load, are raised to the caller
        before any background work starts. Worker failures are reported in `error_box`.
        """
        done = threading.Event()
        errors: list[BaseException] = []
        with self.changed:
            if self.closing.is_set():
                raise RuntimeError("Pool is stopping")
            if name not in self.routes:
                raise ValueError(f"Unknown pool model: {name}")
            if self.starting or self._stopping:
                busy_name = self.starting or next(iter(self._stopping))
                raise PoolConflictError("model_loading", f"Pool is currently loading {busy_name}")
            slot = self.live.get(name)
            if slot and slot.worker.state == "running" and not force_reload:
                done.set()
                return "already_loaded", done, errors
            busy = [n for n in self._conflicts(name) if self.live[n].active]
            if busy:
                raise PoolConflictError(
                    "active_generations",
                    f"GPU in use by active requests on: {', '.join(busy)}",
                )
            self.starting = name

        def _worker() -> None:
            try:
                with self.changed:
                    if self.closing.is_set():
                        self.starting = None
                        self.changed.notify_all()
                        raise RuntimeError("Pool is stopping")
                    self._run_reserved_start(name, preferred_gpus=preferred_gpus)
            except BaseException as exc:
                errors.append(exc)
                LOG.warning("Pool load failed for %s: %s", name, exc)
            finally:
                done.set()

        try:
            threading.Thread(target=_worker, daemon=True, name=f"pool-load-{name}").start()
        except BaseException:
            with self.changed:
                if self.starting == name:
                    self.starting = None
                    self.changed.notify_all()
            raise
        return "loading", done, errors

    @contextmanager
    def tuning_trial(self, name, device, patch, cancel, seen=None, expected=None, *, allow_evict: bool = False):
        """Reserve one isolated trial. Never evict unrelated residents unless allow_evict is True."""
        from .benchmark import Cancelled

        with self.changed:
            if (not self.automatic or self.closing.is_set() or self.starting or self._stopping or self._queue
                    or any(s.active for s in self.live.values()) or cancel.is_set()):
                raise Cancelled
            previous = self.live.get(name)
            if previous and previous.device_ids != (device,):
                raise RuntimeError("Model is running on another device")
            occupants = [
                other for other, other_slot in self.live.items()
                if other != name and device in other_slot.device_ids
            ]
            if occupants and not allow_evict:
                raise PoolConflictError(
                    "device_occupied",
                    f"Selected GPU is occupied by: {', '.join(occupants)}",
                )
            self.starting = name
            self._idle_cancel = cancel
            slot = None
            try:
                to_stop = ([name] if previous else []) + occupants
                for target in to_stop:
                    self._cancel_park(target, wait=True)
                if cancel.is_set() or self.closing.is_set():
                    raise Cancelled
                for other in occupants:
                    self._event(other, f"Clearing GPU for {name} autotune")
                live_stop = [target for target in to_stop if target in self.live]
                if live_stop:
                    self._stop_many(live_stop)
                # Stale VRAM readings would shrink the context of the next trial.
                self._await_exit(name, cancel)
                if cancel.is_set() or self.closing.is_set():
                    raise Cancelled
                with self._unlocked():
                    inventory = pool_cards()
                if cancel.is_set() or self.closing.is_set():
                    raise Cancelled
                indices = [i for i, card in inventory.items() if routing.gpu_id(card) == device]
                if len(indices) != 1:
                    raise RuntimeError("Selected GPU unavailable")
                index_occupants = [
                    other for other, other_slot in self.live.items()
                    if other != name and indices[0] in other_slot.gpus
                ]
                if index_occupants:
                    if not allow_evict:
                        raise PoolConflictError(
                            "device_occupied",
                            f"Selected GPU is occupied by: {', '.join(index_occupants)}",
                        )
                    for other in index_occupants:
                        self._cancel_park(other, wait=True)
                    if cancel.is_set() or self.closing.is_set():
                        raise Cancelled
                    for other in index_occupants:
                        self._event(other, f"Clearing GPU for {name} autotune")
                    self._stop_many([other for other in index_occupants if other in self.live])
                    self._await_exit(name, cancel)
                    if cancel.is_set() or self.closing.is_set():
                        raise Cancelled
                    with self._unlocked():
                        inventory = pool_cards()
                    if cancel.is_set() or self.closing.is_set():
                        raise Cancelled
                    indices = [i for i, card in inventory.items() if routing.gpu_id(card) == device]
                    if len(indices) != 1:
                        raise RuntimeError("Selected GPU unavailable")
                card = inventory[indices[0]]
                route = replace(self.routes[name], gpus=tuple(indices))
                reserve = self.reserve
                library = self.library
                extra_reserve = self._extra_reserve_for(route)
                cards = placement(route, reserve, {indices[0]: dict(card, desktop_reserve_mib=routing.desktop_reserve(card))})
                cfg = worker_config(self.config, route, self.root, dynamic=True, preserve_extras=self._preserve_extras)
                cfg._extra_vram_reserve_mib = extra_reserve
                cfg = measured.configure(cfg, patch)
                if expected:
                    cfg = measured.restore(cfg, expected)
                spec = catalog.get_model(route.model, library) or {}
                with self._unlocked():
                    launch = _call_prepare(cfg, route, library, cards, reserve, extra_reserve)
                    measured.adjust_command(launch, patch, spec)
                    scope = measured.scope(self, name, card, launch, cfg.backend)
                shape = measured.effective(launch)
                if cfg.context_size and shape["context"] != cfg.context_size:
                    raise ValueError("Selected context cannot fit this configuration")
                if shape["slots"] != cfg.slots:
                    raise ValueError("Engine does not support requested slot count")
                if expected and shape != expected:
                    raise ValueError("Measured settings no longer fit")
                signature = measured.digest(shape)
                if cancel.is_set() or self.closing.is_set():
                    raise Cancelled
                if seen is None or signature not in seen:
                    launch["trial"] = False  # Measure exactly this engine.
                    slot = self._activate(name, cfg, cards, launch)
                    slot.active += 1
            except BaseException:
                self.starting = self._idle_cancel = None
                self.changed.notify_all()
                raise
        try:
            yield slot, scope, shape
        finally:
            with self.changed:
                try:
                    if slot:
                        slot.active -= 1
                        self._stop(name)
                finally:
                    self.starting = self._idle_cancel = None
                    self._blocked.clear()
                    self._blocked_tickets.clear()
                    self.changed.notify_all()

    @contextmanager
    def trial_slots(self, name: str, slots: int, preferred_gpus):
        """Reserve a temporary slot configuration without changing the saved route."""
        with self.changed:
            if (not self.automatic or self.closing.is_set() or self.starting or self._stopping
                    or any(s.active for s in self.live.values())):
                raise RuntimeError("Pool is busy")
            route = self.routes[name]
            self.starting = name
            self.routes[name] = replace(route, slots=slots)
            try:
                slot = self._run_reserved_start(name, preferred_gpus=preferred_gpus)
            finally:
                self.routes[name] = route
            # Keep normal leases off the temporary worker until it has stopped.
            self.starting = name
            slot.active += 1
        try:
            yield slot.worker
        finally:
            with self.changed:
                slot.active -= 1
                try:
                    self._stop(name)
                finally:
                    self.starting = None
                    self._blocked.clear()
                    self._blocked_tickets.clear()
                    self.changed.notify_all()

    def _has_turn(self, ticket, cold):
        """FIFO within each class. Promote a waiter one level every 15 seconds."""
        now = time.monotonic()

        def order(t):
            name, priority, since = self._queue[t]
            return -min(2, priority + int((now - since) / 15)), t

        name = self._queue[ticket][0]
        contenders = [
            t for t, (other, _, _) in self._queue.items()
            if t == ticket or (
                t not in self._blocked_tickets
                and (other == name or (cold and other not in self.live and other not in self._blocked))
            )
        ]
        return min(contenders, key=order) == ticket

    @contextmanager
    def lease_resident(self, name, cancel):
        """Automatic checks may only borrow an already idle resident."""
        with self.changed:
            slot = self.live.get(name)
            if (not slot or self.closing.is_set() or self.starting or self._stopping or self._queue
                    or any(s.active for s in self.live.values()) or slot.worker.state != "running"):
                raise PoolConflictError("active_generations", "Pool is busy")
            slot.active += 1
            self._idle_cancel = cancel
        try:
            yield slot.worker
        finally:
            with self.changed:
                self._idle_cancel = None
                slot.active -= 1
                self._blocked.clear()
                self._blocked_tickets.clear()
                self.changed.notify_all()

    def _auto_shape(self, name, context):
        route = self.routes[name]
        if not context or not self.automatic or route.slots:
            return None
        cfg = self.config.for_model(route.model)
        slot = self.live.get(name)
        if cfg.slots != 1 or "slots" in cfg.model_settings.get(route.model, {}) or cfg.main_first:
            if (slot and not slot.active and slot.plan.get("measured_profile") and slot.plan.get("adaptive_context")
                    and context > (slot.plan.get("context") or context)):
                return cfg.slots, 0
            return None
        demand = self.router.demand
        demand.observe(name, (slot.active if slot else 0) + self.waiting[name], context)
        slots, size = demand.shape(name, slot_limit(route.model, catalog.engine_of(route.model, self.library)))
        if cfg.context_size:
            size = 0
        if slot:
            if slot.active or (time.monotonic() - demand.changed.get(name, -1000) < 120
                               and context <= (slot.plan.get("context") or context)):
                return None
            if slot.plan.get("measured_profile") and (slot.plan.get("slots") or 1) >= slots and (slot.plan.get("context") or context) >= context:
                return None
            if (slot.plan.get("slots") or 1) == slots and (slot.plan.get("context") or context) >= context:
                return None
        return slots, size

    @contextmanager
    def lease(self, name: str, timeout: float = 120, *, preferred_gpus: tuple[int, ...] | None = None,
              priority: str = "normal", required_gpu: str | None = None, helper: bool = False,
              demand_context: int = 0, role: str = "", check_client: Callable[[], None] | None = None):
        # Inference and streaming run outside the condition. Never preempt a lease.
        deadline = time.monotonic() + timeout
        level = routing.PRIORITIES[priority]
        with self.changed:
            if name not in self.routes:
                raise ValueError(f"Unknown pool model: {name}")
            if self._idle_cancel is not None:
                from . import benchmark
                benchmark.abort(self._idle_cancel)
            self._ticket += 1
            ticket = self._ticket
            self._queue[ticket] = (name, level, time.monotonic())
            self.waiting[name] += 1
            try:
                while True:
                    if check_client:
                        check_client()
                    if self.closing.is_set():
                        raise RuntimeError("Pool is stopping")
                    slot = self.live.get(name)
                    live = slot and slot.worker.state == "running" and self.starting != name
                    shape = self._auto_shape(name, demand_context) if not self.starting else None
                    # _auto_shape defers resizing until idle. Keep this ticket queued
                    # even if a spare slot exists while the smaller context drains.
                    expand = (live and slot.plan.get("adaptive_context")
                              and demand_context > (slot.plan.get("context") or demand_context))
                    if live and (expand or shape or (required_gpu and slot.device_ids != (required_gpu,))):
                        live = False
                    if live:
                        if not self.automatic or (slot.active < slot.capacity(helper) and self._has_turn(ticket, False)):
                            break
                    elif (ticket not in self._blocked_tickets and not self.starting and not self._stopping
                          and (not self.automatic or self._has_turn(ticket, True))
                          and not any(self.live[n].active for n in self._conflicts(name))):
                        self.starting = name
                        if demand_context:
                            self._goals[name] = ("subagent" if helper else role, demand_context)
                        if shape:
                            self._sizing[name] = shape
                            if slot or shape[0] > 1:
                                self.router.demand.changed[name] = time.monotonic()
                        try:
                            try:
                                slot = self._run_reserved_start(name, queued=True, ticket=ticket,
                                                                preferred_gpus=preferred_gpus,
                                                                required_gpu=required_gpu, check_client=check_client)
                            finally:
                                self._sizing.pop(name, None)
                                self._goals.pop(name, None)
                            break
                        except PoolConflictError:
                            if not self.dynamic:
                                raise
                            self._blocked.add(name)
                            self._blocked_tickets.add(ticket)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if self.starting:
                            raise PoolConflictError("model_loading", f"Pool is currently loading {self.starting}")
                        raise PoolConflictError("active_generations", "GPU in use by active requests")
                    wait = min(remaining, 15)
                    woke = False
                    if check_client:
                        # Poll the socket without increasing the placement retry rate.
                        retry_at = time.monotonic() + wait
                        while wait > 0:
                            if self.changed.wait(min(wait, 0.25)):
                                woke = True
                                break
                            check_client()
                            wait = retry_at - time.monotonic()
                    else:
                        woke = self.changed.wait(wait)
                    if not woke:
                        self._blocked.discard(name)
                        self._blocked_tickets.discard(ticket)
                if check_client:
                    check_client()
                slot.active += 1
            finally:
                self.waiting[name] -= 1
                self._queue.pop(ticket)
                self._blocked.discard(name)
                self._blocked_tickets.discard(ticket)
                self.changed.notify_all()
        try:
            yield slot.worker
        finally:
            with self.changed:
                slot.active -= 1
                slot.last_used = time.perf_counter()
                self._blocked.clear()
                self._blocked_tickets.clear()
                self.changed.notify_all()

    def close(self) -> None:
        self.closing.set()
        with self.changed:
            if self._idle_cancel is not None:
                from . import benchmark
                benchmark.abort(self._idle_cancel)
            self._park_queue.clear()
            if self._parking_cancel is not None:
                self._parking_cancel.set()
            self.changed.notify_all()
            self.changed.wait_for(
                lambda: self.starting is None and self._parking_name is None and not self._stopping
            )
            slots = list(self.live.values())
            self.live.clear()
        for slot in slots:
            slot.worker.stop()
        with self.changed:
            self.cache.close()


_MAX_BODY_BYTES = 64 * 1024 ** 2
_MAX_TRAILER_LINES = 64
_MAX_TRAILER_BYTES = 32 * 1024
_DISCARD_SECONDS = 5.0
_OPENAI_POST_PATHS = {
    "/v1/chat/completions": "/v1/chat/completions",
    "/chat/completions": "/v1/chat/completions",
    "/v1/completions": "/v1/completions",
    "/completions": "/v1/completions",
    "/v1/responses": "/v1/responses",
    "/responses": "/v1/responses",
    "/v1/embeddings": "/v1/embeddings",
    "/embeddings": "/v1/embeddings",
}
_TOKENIZE_POST_PATHS = {
    "/tokenize": "/tokenize",
    "/v1/tokenize": "/tokenize",
    "/detokenize": "/detokenize",
    "/v1/detokenize": "/detokenize",
}
_SLOT_ACTION_RE = re.compile(r"^/slots/(\d+)$")


def _normalize_request_target(raw_path: str) -> tuple[str, dict[str, list[str]]]:
    parsed = urllib.parse.urlsplit(raw_path)
    path = re.sub(r"/+", "/", parsed.path or "/").rstrip("/") or "/"
    query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    return path, query


def _reserve_gemma_answer(plan: dict | None, body: dict) -> None:
    """Reduce only the automatic thinking budget for small chat completion limits."""
    if not plan or plan.get("family") != "gemma4" or "reasoning_budget_tokens" in body:
        return
    tuning = plan.get("tuning") or {}
    if not tuning.get("auto_reasoning_budget"):
        return
    for key in ("max_completion_tokens", "max_tokens", "max_output_tokens", "n_predict"):
        limit = body.get(key)
        if type(limit) is int and limit > 0:
            if limit // 2 < tuning["reasoning_budget"]:
                body["reasoning_budget_tokens"] = limit // 2
            return


class _StreamCompletion:
    """Observe routed SSE events without holding back bytes sent to the client."""

    _LIMIT = 1024 * 1024  # Bound inspection of a single event, even without line breaks.

    def __init__(self, path, expected_choices=1):
        self.responses = path == "/v1/responses"
        self.expected_choices = expected_choices if type(expected_choices) is int and expected_choices > 0 else 1
        self.finished_choices = set()
        self.complete = False
        self.trailing_cr = False
        self.line = bytearray()
        self.event = b""
        self.data = bytearray()

    def feed(self, chunk):
        if self.complete:
            return
        # SSE accepts CR, LF and CRLF, including a CRLF split between reads.
        if self.trailing_cr:
            chunk = chunk.removeprefix(b"\n")
        self.trailing_cr = chunk.endswith(b"\r")
        parts = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
        for i, part in enumerate(parts):
            self.line.extend(part[:self._LIMIT + 1 - len(self.line)])
            if i == len(parts) - 1:
                break
            line, self.line = self.line, bytearray()
            if not line:
                if self.data and self._terminal():
                    self.complete = True
                    return
                self.event = b""
                self.data.clear()
            elif line.startswith(b"event:"):
                self.event = line[6:].strip()
            elif line.startswith(b"data:") and len(self.data) <= self._LIMIT:
                self.data.extend(line[5:].removeprefix(b" ")[:self._LIMIT - len(self.data)])
                self.data.extend(b"\n")

    def _terminal(self):
        if self.responses and self.event == b"response.completed":
            return True
        if len(self.data) > self._LIMIT:
            return False
        if not self.responses and self.data.strip() == b"[DONE]":
            return True
        marker = b"response.completed" if self.responses else b"finish_reason"
        if marker not in self.data:
            return False
        try:
            obj = json.loads(self.data)
        except (ValueError, RecursionError):
            return False
        if not isinstance(obj, dict):
            return False
        if self.responses:
            return obj.get("type") == "response.completed"
        choices = obj.get("choices")
        if not isinstance(choices, list):
            return False
        reasons = ("stop", "length", "tool_calls", "function_call", "content_filter")
        for choice in choices:
            if isinstance(choice, dict) and choice.get("finish_reason") in reasons:
                index = choice.get("index", 0 if self.expected_choices == 1 else None)
                if type(index) is int and 0 <= index < self.expected_choices:
                    self.finished_choices.add(index)
        return len(self.finished_choices) == self.expected_choices


def handler_for(pool: Pool):
    class Handler(BaseHTTPRequestHandler):
        timeout = 900

        def log_message(self, format, *args):
            LOG.debug(format, *args)

        def _check_client(self) -> None:
            connection = getattr(self, "connection", None)
            if connection is None:
                return
            try:
                readable, _, failed = select.select([connection], [], [connection], 0)
                if not failed and (not readable or connection.recv(1, socket.MSG_PEEK)):
                    return
            except ValueError:
                # Some platforms cap the file descriptors select can monitor.
                if connection.fileno() >= 0:
                    return
            except OSError:
                pass
            self.close_connection = True
            raise _ClientDisconnected

        def reply(self, status: int, data: dict, *, head_only: bool = False) -> None:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def reply_missing(self, name: str, *, head_only: bool = False) -> None:
            code, message = pool.explain_missing(name)
            error = {"message": message, "type": "invalid_request_error", "param": "model", "code": code}
            self.reply(404, {"error": error}, head_only=head_only)

        def authorized(self, *, head_only: bool = False) -> bool:
            key = pool.config.api_key
            if not key:
                return True
            auth = self.headers.get("Authorization", "")
            api_key_hdr = self.headers.get("X-API-Key", "")
            ok = (
                hmac.compare_digest(auth.encode(), f"Bearer {key}".encode())
                or hmac.compare_digest(api_key_hdr.encode(), key.encode())
            )
            if not ok:
                self.reply(401, {"error": {"message": "Invalid API key"}}, head_only=head_only)
                return False
            return True

        def _read_body(self, *, allow_empty: bool = False) -> bytes:
            data = self._receive_body(allow_empty=allow_empty)
            self.body_pending = False
            return data

        def _discard_body(self) -> None:
            """Take what the client still sends. Closing earlier resets the connection on Windows and hides the reply."""
            deadline = time.monotonic() + _DISCARD_SECONDS
            left = _MAX_BODY_BYTES
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_WR)
                while left > 0 and (remaining := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(remaining)
                    chunk = self.rfile.read1(65536)
                    if not chunk:
                        return
                    left -= len(chunk)
            except OSError:
                pass

        def _receive_body(self, *, allow_empty: bool = False) -> bytes:
            te = self.headers.get("Transfer-Encoding")
            if te:
                encodings = [part.strip().lower() for part in te.split(",") if part.strip()]
                if encodings != ["chunked"]:
                    raise ValueError("Unsupported Transfer-Encoding")
                chunks = bytearray()
                while True:
                    line = self.rfile.readline(1024)
                    if not line:
                        raise ValueError("Unexpected EOF in chunked request body")
                    size_token = line.split(b";", 1)[0].strip()
                    try:
                        size = int(size_token, 16)
                    except ValueError as exc:
                        raise ValueError("Invalid chunk size") from exc
                    if size < 0 or len(chunks) + size > _MAX_BODY_BYTES:
                        raise ValueError("Request body exceeds 64 MiB limit")
                    if size == 0:
                        trailer_lines = 0
                        trailer_bytes = 0
                        while True:
                            trailer = self.rfile.readline(8192)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                            trailer_lines += 1
                            trailer_bytes += len(trailer)
                            if (trailer_lines > _MAX_TRAILER_LINES
                                    or trailer_bytes > _MAX_TRAILER_BYTES
                                    or (len(trailer) >= 8192 and not trailer.endswith(b"\n"))):
                                raise ValueError("Chunked trailers exceed limit")
                        break
                    data = self.rfile.read(size)
                    if len(data) != size:
                        raise ValueError("Truncated chunk in request body")
                    chunks.extend(data)
                    eol = self.rfile.readline(8)
                    if eol not in (b"\r\n", b"\n"):
                        raise ValueError("Invalid chunk terminator")
                if not chunks and not allow_empty:
                    raise ValueError("Expected a JSON body up to 64 MiB")
                return bytes(chunks)
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                if allow_empty:
                    return b""
                raise ValueError("Expected a JSON body up to 64 MiB with Content-Length")
            length = int(raw_len)
            if length == 0 and allow_empty:
                return b""
            if not 0 < length <= _MAX_BODY_BYTES:
                raise ValueError("Expected a JSON body up to 64 MiB with Content-Length")
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("Truncated request body")
            return data

        def _handle_get(self, *, head_only: bool = False) -> None:
            if not self.authorized(head_only=head_only):
                return
            path, query = _normalize_request_target(self.path)
            if path == "/v1/routing":
                self.reply(200, pool.routing_status(), head_only=head_only)
                return
            if path == "/v1/capabilities":
                pool.router.devices()
                self.reply(200, routing.capabilities(pool), head_only=head_only)
                return
            if path in ("/v1/models", "/models"):
                cards = pool.model_cards()
                self.reply(200, {"object": "list", "data": cards, "models": cards}, head_only=head_only)
                return
            for prefix in ("/v1/models/", "/models/"):
                if path.startswith(prefix) and len(path) > len(prefix):
                    raw_id = urllib.parse.unquote(path[len(prefix):])
                    try:
                        card = pool.model_card(raw_id)
                    except ValueError as exc:
                        self.reply(400, {"error": {"message": str(exc)}}, head_only=head_only)
                        return
                    if card is None:
                        self.reply_missing(raw_id, head_only=head_only)
                        return
                    self.reply(200, card, head_only=head_only)
                    return
            if path in ("/health", "/v1/health"):
                with pool.changed:
                    loaded = [n for n, s in pool.live.items() if s.worker.state == "running"]
                self.reply(200, {"status": "ok", "service": "ai-station", "loaded": loaded}, head_only=head_only)
                return
            if path == "/pool/status":
                self.reply(200, pool.status(), head_only=head_only)
                return
            if path in ("/props", "/slots"):
                model_param = (query.get("model") or [""])[0]
                try:
                    with pool.lease_running(model_param) as (_name, worker):
                        self.forward(worker.config, "GET", path, head_only=head_only)
                except ValueError as exc:
                    self.reply(400, {"error": {"message": str(exc)}}, head_only=head_only)
                except (KeyError, LookupError) as exc:
                    msg = exc.args[0] if exc.args else str(exc)
                    self.reply(404, {"error": {"message": msg}}, head_only=head_only)
                except (RuntimeError, OSError, http.client.HTTPException) as exc:
                    self.reply(503, {"error": {"message": str(exc)}}, head_only=head_only)
                return
            self.reply(404, {"error": {"message": "Unknown endpoint"}}, head_only=head_only)

        def do_GET(self):
            self._handle_get(head_only=False)

        def do_HEAD(self):
            self._handle_get(head_only=True)

        def do_POST(self):
            self.body_pending = bool(self.headers.get("Transfer-Encoding")
                                     or self.headers.get("Content-Length", "0").strip() != "0")
            try:
                self._handle_post()
            finally:
                if self.body_pending:
                    self._discard_body()

        def _handle_post(self):
            if not self.authorized():
                return
            if self.headers.get("Origin"):
                self.reply(403, {"error": {"message": "Use a local API client"}})
                return
            path, query = _normalize_request_target(self.path)
            slot_match = _SLOT_ACTION_RE.match(path)
            is_openai = path in _OPENAI_POST_PATHS
            is_completion = path == "/completion"
            is_tokenize = path in _TOKENIZE_POST_PATHS
            is_pool_ctl = path in ("/pool/load", "/pool/unload")
            if not (is_openai or is_completion or is_tokenize or is_pool_ctl or slot_match):
                self.reply(404, {"error": {"message": "Unknown endpoint"}})
                return
            try:
                if slot_match:
                    raw = self._read_body(allow_empty=True)
                    model_param = (query.get("model") or [""])[0]
                    fwd_params = [(k, v) for k, vals in query.items() if k != "model" for v in vals]
                    fwd_path = path + (f"?{urllib.parse.urlencode(fwd_params)}" if fwd_params else "")
                    with pool.lease_running(model_param) as (_name, worker):
                        self.forward(worker.config, "POST", fwd_path, raw if raw else None)
                    return

                raw = self._read_body(allow_empty=False)
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")

                if is_tokenize:
                    raw_model = body.get("model")
                    if raw_model is not None and not isinstance(raw_model, str):
                        raise ValueError("Expected a model name")
                    with pool.lease_running(raw_model) as (_name, worker):
                        if "model" in body:
                            body["model"] = worker.api_model_id
                        self.forward(worker.config, "POST", _TOKENIZE_POST_PATHS[path], json.dumps(body).encode())
                    return

                raw_model = body.get("model")
                if is_openai and isinstance(raw_model, str) and raw_model in pool.peers:
                    if _OPENAI_POST_PATHS[path] != "/v1/chat/completions":
                        raise ValueError("Peer models support chat completions only")
                    self.route_virtual(body, "/v1/chat/completions")
                    return
                if (is_openai and pool.automatic and isinstance(raw_model, str)
                        and raw_model in routing.ALIASES and raw_model not in pool.routes):
                    target = _OPENAI_POST_PATHS[path]
                    if target == "/v1/embeddings":
                        raise ValueError("Use an explicit embedding model")
                    self.route_virtual(body, target)
                    return
                if is_pool_ctl:
                    if not isinstance(raw_model, str) or not raw_model.strip():
                        raise ValueError("Expected a model name")
                    name, is_subagent = pool.resolve_request(raw_model)
                elif raw_model is None or (isinstance(raw_model, str) and not raw_model.strip()):
                    name, is_subagent = pool.default_running_route(), False
                elif isinstance(raw_model, str):
                    name, is_subagent = pool.resolve_request(raw_model)
                else:
                    raise ValueError("Expected a model name")

                if name not in pool.routes:
                    self.reply_missing(raw_model or name)
                    return
                if path == "/pool/unload":
                    pool.unload(name, body.get("cold") is True)
                    self.reply(200, pool.status())
                    return
                with pool.lease(name, priority="background" if is_subagent else "normal", helper=is_subagent,
                                check_client=None if is_pool_ctl else self._check_client) as worker:
                    if path == "/pool/load":
                        self.reply(200, pool.status())
                        return
                    if is_openai:
                        if is_subagent and getattr(worker.config, "main_first", False):
                            body["model"] = catalog.subagent_api_id(pool.routes[name].model, pool.library)
                        else:
                            body["model"] = worker.api_model_id
                        target_path = _OPENAI_POST_PATHS[path]
                        if target_path in ("/v1/chat/completions", "/v1/responses"):
                            _reserve_gemma_answer(getattr(worker, "plan", None), body)
                    else:
                        if "model" in body:
                            body["model"] = worker.api_model_id
                        target_path = "/completion"
                    with pool.changed:
                        pool.requests[name] += 1
                    self.forward(worker.config, "POST", target_path, json.dumps(body).encode())
            except _ClientDisconnected:
                return
            except ValueError as exc:
                self.reply(400, {"error": {"message": str(exc)}})
            except KeyError as exc:
                msg = exc.args[0] if exc.args else str(exc)
                self.reply(404, {"error": {"message": msg}})
            except (LookupError, RuntimeError, OSError, http.client.HTTPException) as exc:
                msg = exc.args[0] if exc.args else str(exc)
                self.reply(503, {"error": {"message": msg}})

        def route_virtual(self, body, target):
            explicit = body["model"] in pool.peers
            task = routing.workload(dict(body, model="station/auto") if explicit else body,
                                    self.headers.get("X-Station-Session"))
            self.response_started = False
            self.request_id = secrets.token_hex(6)
            self.started = time.monotonic()
            demand = pool.router.demand
            with pool.changed:
                demand.running[self.request_id] = dict(alias=body["model"], role=task.role,
                                                       since=self.started, model=None)
            try:
                if explicit:
                    report = dict(alias=body["model"], workload=task.kind, role=task.role, priority="normal",
                                  context=task.context, candidates=[], request_id=self.request_id)
                    if not self.try_peer(pool.peers[body["model"]], body, task, report):
                        raise RuntimeError("Peer unavailable, busy or incompatible")
                else:
                    self.route_local(body, target, task)
            finally:
                with pool.changed:
                    demand.running.pop(self.request_id, None)

        def try_peer(self, peer, body, task, report):
            if task.kind == "vision" or task.context > peer.context:
                return False
            with pool.changed:
                if peer.snapshot()["state"] != "available":
                    return False
                peer.active += 1
            report = dict(report, peer_model=peer.model)
            try:
                self.forward(None, "POST", "/v1/chat/completions", json.dumps(dict(body, model=peer.model)).encode(),
                             routed=(task, peer.alias, report), peer=peer, expected_choices=body.get("n", 1))
                return True
            except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                if self.response_started:
                    self.close_connection = True
                    return True
                with pool.changed:
                    peer.retry_at = time.monotonic()+30
                    pool.router.record(report, "Peer unavailable", peer.alias)
                return False
            finally:
                with pool.changed:
                    peer.active -= 1

        def route_local(self, body, target, task):
            cards = pool.router.devices()
            rows = routing.evidence(pool.config)
            helper = body["model"] == "station/subagent"
            with pool.changed:
                report = dict(request_id=self.request_id)
                choices = pool.router.rank(pool, task, cards, rows, alias=body["model"], report=report)
                if report["required_gpu"] and report["placement"]["target"] is None:
                    pool.router.record(report, "Pinned GPU unavailable")
                    raise RuntimeError("Pinned GPU unavailable. Choose Auto or change the routing profile GPU.")
                policy = routing.profile(body["model"], pool.config.routing_profiles.get(body["model"]))
                overflow = []
                if target == "/v1/chat/completions" and not report["required_gpu"] and policy["fallback"]:
                    overflow = sorted((p for p in pool.peers.values() if body["model"] in p.aliases),
                                      key=lambda p: p.active/p.capacity)
                busy = bool(choices) and all(
                    name in pool.live and pool.live[name].active + pool.waiting[name] >= pool.live[name].capacity(helper)
                    for name, _ in choices)
            if (busy or not choices) and any(self.try_peer(p, body, task, report) for p in overflow):
                return
            if not choices:
                with pool.changed:
                    pool.router.record(report, "No compatible candidates")
                raise ValueError("No compatible installed model. Check context, vision, tools and benchmark results.")
            self.response_started = False
            for attempt, (name, index) in enumerate(choices, 1):
                report["attempt"] = attempt
                worker = None
                try:
                    order = (index, *(i for i in cards if i != index))
                    timeout = 120 if attempt == len(choices) else 1
                    with pool.lease(name, timeout=timeout, preferred_gpus=order,
                                    priority=report["priority"], required_gpu=report["required_gpu"],
                                    helper=helper, demand_context=task.context, role=task.role,
                                    check_client=self._check_client) as worker:
                        slot = pool.live[name]
                        if task.kind == "vision" and not slot.vision:
                            with pool.changed:
                                pool.router.record(report, "Vision unavailable", name, slot.gpus)
                            continue
                        if slot.plan.get("context") and slot.plan["context"] < task.context:
                            with pool.changed:
                                pool.router.record(report, "Insufficient context", name, slot.gpus)
                            continue
                        payload = dict(body, model=worker.api_model_id)
                        sub_ctx = slot.plan.get("subagent_context")
                        if helper and worker.config.main_first and sub_ctx:
                            if sub_ctx < task.context:
                                continue
                            payload["model"] = catalog.subagent_api_id(pool.routes[name].model, pool.library)
                        if target in ("/v1/chat/completions", "/v1/responses"):
                            _reserve_gemma_answer(slot.plan, payload)
                        with pool.changed:
                            pool.requests[name] += 1
                            pool._event(name, f"Routing {body['model']} ({task.kind}) to GPU {slot.gpus}")
                        self.forward(worker.config, "POST", target, json.dumps(payload).encode(),
                                     routed=(task, name, report), expected_choices=body.get("n", 1))
                        return
                except PoolConflictError:
                    with pool.changed:
                        pool.router.record(report, "Busy", name)
                    continue
                except (KeyError, ValueError, RuntimeError, OSError, http.client.HTTPException):
                    if self.response_started:
                        self.close_connection = True
                        return
                    with pool.changed:
                        if not report["required_gpu"] or worker is not None:
                            pool.router.failed(name)
                            pool.router.demand.outcomes.append((name, task.role, False))
                        pool.router.record(report, "Pinned GPU load failed" if report["required_gpu"] and worker is None
                                           else "Worker failed", name)
                        pool._event(name, "Routing failed before response. Trying a fallback")
                        slot = pool.live.get(name)
                        if (worker is not None and slot and slot.worker is worker and not slot.active
                                and not pool.starting and not pool.closing.is_set()):
                            try:
                                pool._stop(name)
                            except (OSError, RuntimeError):
                                LOG.warning("Could not stop failed worker %s", name)
            if not busy and any(self.try_peer(p, body, task, report) for p in overflow):
                return
            with pool.changed:
                pool.router.record(report, "No available worker")
            if report["required_gpu"]:
                raise RuntimeError("No worker available on the pinned GPU. Check capacity or select Auto.")
            raise RuntimeError("No routed worker was available. Check pool events or specify an exact model ID.")

        def forward(
            self,
            cfg: Config,
            method: str,
            target_path: str,
            body: bytes | None = None,
            *,
            head_only: bool = False,
            routed: tuple[routing.Workload, str, dict] | None = None,
            peer=None,
            expected_choices=1,
        ) -> None:
            inference = method == "POST" and (target_path == "/completion" or target_path in _OPENAI_POST_PATHS)
            if routed:
                task, name, report = routed
                with pool.changed:
                    pool.router.demand.running[self.request_id]["model"] = name
            conn = peer.connect() if peer else http.client.HTTPConnection(LOCAL_HOST, cfg.api_port, timeout=self.timeout)
            try:
                key = (os.getenv(peer.key_env) if peer.key_env else None) if peer else cfg.api_key
                headers = {"Authorization": f"Bearer {key}"} if key else {}
                if body is not None:
                    headers["Content-Type"] = "application/json"
                if inference:
                    self._check_client()
                conn.request(method, target_path, body, headers)
                with conn.getresponse() as result:
                    if inference:
                        self._check_client()
                    if routed:
                        if result.status >= 500 or (peer and result.status in (401, 403, 429)):
                            raise RuntimeError("Upstream engine error")
                        self.response_started = True
                        gpus = () if peer else pool.live[name].gpus
                    self.send_response(result.status)
                    if routed:
                        self.send_header("X-Station-Model", urllib.parse.quote(name, safe=":-._"))
                    content_type = result.getheader("Content-Type", "application/json")
                    self.send_header("Content-Type", content_type)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if head_only:
                        return
                    stream = None
                    if (routed and 200 <= result.status < 300
                            and content_type.partition(";")[0].strip().lower() == "text/event-stream"):
                        stream = _StreamCompletion(target_path, expected_choices)
                    complete = False
                    try:
                        while chunk := result.read1(65536):
                            self.wfile.write(chunk)
                            if stream:
                                stream.feed(chunk)
                        complete = not result.length and (stream is None or stream.complete)
                    except (OSError, http.client.HTTPException):
                        # The response has started. Never inject a second HTTP header into an SSE stream.
                        self.close_connection = True
                    finally:
                        if routed:
                            with pool.changed:
                                report["seconds"] = round(time.monotonic()-self.started, 3)
                                ok = complete and 200 <= result.status < 300
                                outcome = f"HTTP {result.status}" if complete else "Interrupted"
                                pool.router.record(report, outcome, name, gpus)
                                if ok and not peer:
                                    pool.router.success(task, name)
                                if ok or not complete:
                                    pool.router.demand.outcomes.append((name, task.role, ok))
            finally:
                conn.close()

    return Handler


def serve(config: Config, path: Path) -> int:
    if path == Path("auto") and not path.is_file():
        profile = {"automatic": True}
    else:
        profile = json.loads(path.read_text(encoding="utf-8-sig"))
    bind_host = config.bind_host
    with tempfile.TemporaryDirectory(prefix="ai-station-pool-") as root:
        pool = Pool(config, profile, Path(root))
        with PoolHTTPServer((bind_host, config.api_port), handler_for(pool)) as server:
            display_host = LOCAL_HOST if bind_host in (LOCAL_HOST, "0.0.0.0") else bind_host
            lan_note = f" (LAN bind: {bind_host})" if config.shared else ""
            print(f"AI Station model pool on http://{display_host}:{server.server_port}/v1{lan_note}", flush=True)
            previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                signal.signal(signal.SIGTERM, previous)
                pool.close()
    return 0
