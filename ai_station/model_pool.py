"""Headless OpenAI endpoint with fixed or dynamic GPU placements and on-demand engine lifetimes."""

from __future__ import annotations

import hmac
import http.client
import json
import logging
import os
import secrets
import signal
import socket
import tempfile
import threading
import time
from collections import Counter, OrderedDict, deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import catalog, hardware, metrics, provision, supervisor
from .config import Config, LOCAL_HOST, MAX_IDLE_UNLOAD_MINUTES, MAX_SLOTS, MIN_FIT_CONTEXT, NATIVE_MAX_CONTEXT, catalog_scan
from .engines import basalt, qwen4, strata
from .weight_cache import PinCancelled, WeightCache

LOG = logging.getLogger(__name__)
GPU_VENDORS = hardware.POOL_VENDORS
SUPPORTED_ENGINES = ("llama_local", "llama_gemma", "llama_inkling", "llama_muse", "llama_mistral5", "llama_qwen4", "basalt", "strata")


class _GpuAllocationError(RuntimeError):
    def __init__(self, message: str, gpus: tuple[int, ...]):
        super().__init__(message)
        self.gpus = gpus


class PoolConflictError(RuntimeError):
    """Raised when a pool mutation cannot run because a load or request is active."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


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


def slot_limit(model: str, engine: str) -> int:
    if engine == "basalt":
        return 1 if basalt.is_glm5(model) else min(MAX_SLOTS, basalt.MAX_SLOTS)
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
        if not pkg or (pkg["backend"] == "hip" and card.get("amd_count", 1) != 1):
            return ()
        return (pkg["backend"],)
    if vendor == "nvidia":
        return ("cuda",)
    if engine == "basalt" or (engine == "llama_qwen4" and not qwen4.is_ista_profile(model)):
        return ()
    if vendor == "amd":
        return ("rocm", "vulkan") if preferred == "rocm" else ("vulkan", "rocm")
    return ("vulkan",) if vendor == "intel" else ()


def pool_cards() -> dict[int, dict]:
    rows = hardware.pool_gpus()
    amd_count = sum(r.get("vendor") == "amd" for r in rows)
    return {r["index"]: dict(r, amd_count=amd_count, pool_device=True) for r in rows}


@catalog_scan()
def installed_routes(config: Config, library, cards: dict[int, dict]) -> dict[str, Route]:
    """Expose installed models with a compatible local runtime, regardless of current free VRAM."""
    routes = {}
    total, _ = hardware.host_memory_gib()
    for mid in [*catalog.MODELS, *(m["id"] for m in library.models)]:
        spec = catalog.get_model(mid, library)
        if not spec or spec["engine"] not in SUPPORTED_ENGINES:
            continue
        for card in cards.values():
            cfg = config.for_model(mid)
            for backend in backends(mid, spec["engine"], card, cfg.backend):
                cfg.backend = backend
                try:
                    check = provision.check_installation(cfg, mid, backend, library, card=card, host_ram_gib=total)
                except (OSError, ValueError, RuntimeError) as exc:
                    LOG.warning("Skipping unavailable %s runtime for %s: %s", backend, mid, exc)
                    continue
                if check["ready"] and check["assets"].get("runtime_backend", backend) == backend:
                    routes[mid] = Route(mid, ())
                    break
            if mid in routes:
                break
    return routes


class WorkerConfig(Config):
    # Do not let an independent pool overwrite the desktop station's key file.
    @property
    def key_file_path(self) -> Path:
        return self._pool_key_path


def worker_config(config: Config, route: Route, root: Path, *, dynamic: bool = False) -> WorkerConfig:
    cfg = WorkerConfig(**vars(config.for_model(route.model)))
    cfg.model_settings = {}
    if route.context_size is not None:
        cfg.context_size = route.context_size
    if route.slots is not None:
        cfg.slots = route.slots
    cfg._preferred_backend = cfg.backend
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
        free = (row.get("mem_free") or 0) - reserve
        if free <= 0:
            raise RuntimeError(f"GPU {index} has insufficient free VRAM after reserve")
        cards.append(dict(row, mem_free=free))
    return cards


def _has_flag(cmd: list[str], *flags: str) -> bool:
    return any(tok == f or tok.startswith(f + "=") for tok in cmd for f in flags)


def prepare(cfg: Config, route: Route, library, cards: list[dict], reserve: int) -> dict:
    if len(cards) > 1 and any(c.get("vendor") != "nvidia" for c in cards):
        raise RuntimeError("Split placement requires two NVIDIA GPUs")
    engine = catalog.engine_of(route.model, library)
    errors = []
    for backend in backends(route.model, engine, cards[0], getattr(cfg, "_preferred_backend", cfg.backend)):
        cfg.backend = backend
        try:
            return _prepare_backend(cfg, route, library, cards, reserve)
        except RuntimeError as exc:
            errors.append(f"{backend}: {exc}")
    raise RuntimeError(" / ".join(errors) or f"{engine} does not support this GPU placement")


def _prepare_backend(cfg: Config, route: Route, library, cards: list[dict], reserve: int) -> dict:
    total, avail = hardware.host_memory_gib()
    split = len(cards) == 2
    launch = supervisor.build_launch_spec(
        cfg, route.model, cfg.backend, cards[0], second_card=cards[1] if split else None,
        host_ram_gib=total, avail_ram_gib=avail, library=library, require_split=split,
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
        launch["env"]["HIP_VISIBLE_DEVICES"] = "0"
    else:
        device = cmd[cmd.index("--device") + 1] if "--device" in cmd else ""
        prefixes = ("vulkan",) if cfg.backend == "vulkan" else ("rocm", "hip")
        if not device.lower().startswith(prefixes):
            raise RuntimeError("Could not uniquely match GPU in llama.cpp device list")
    if launch["engine"] == "strata":
        capacity = cards[0]["mem_free"]
    elif launch["engine"] == "basalt":
        is_muse = basalt.is_museglimmer(route.model)
        if split and not is_muse and "--peer-reserve-mib" not in cmd:
            raise RuntimeError("Installed Basalt runtime lacks peer support")
        if split and is_muse and "--gpu-mode" not in cmd:
            raise RuntimeError("Installed Basalt runtime lacks split support")
        for flag in ("--vram-reserve-mib", "--peer-reserve-mib"):
            if flag in cmd:
                i = cmd.index(flag) + 1
                cmd[i] = str(max(int(cmd[i]), reserve))
        # Basalt plans for adaptive expert residency on the primary alone, except dense Muse split.
        capacity = sum(c["mem_free"] for c in cards) if (split and is_muse) else cards[0]["mem_free"]
    else:
        if split:
            if min(c["mem_free"] for c in cards) < 2048:
                raise RuntimeError("Insufficient per-device VRAM for layer split")
            capacity = sum(c["mem_free"] for c in cards)
            i = cmd.index("--fit-target") + 1
            cmd[i] = str(int(cmd[i]) + reserve)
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
    needed = float(plan["needed_gib"]) * 1024
    if not 0 < needed <= capacity:
        raise RuntimeError(f"Plan needs {needed:.0f} MiB VRAM, only {capacity:.0f} MiB available after reserve")
    return launch


def weight_paths(assets: dict) -> tuple[Path, ...]:
    paths = [assets.get(k) for k in (
        "target_path", "drafter_path", "mmproj_path", "lora_path", "ple_path",
        "mtp_path", "loop_path", "dflash2_path", "vision_path",
    )]
    paths.extend((assets.get("file_paths") or {}).values())
    prep = assets.get("prep_paths") or {}
    paths.extend(prep.get(k) for k in ("gguf", "mmproj"))
    return tuple(dict.fromkeys(Path(p) for p in paths if p))


@dataclass
class Resident:
    worker: supervisor.Supervisor
    paths: tuple[Path, ...]
    active: int = 0
    tracker: metrics.Tracker = field(default_factory=metrics.Tracker)
    plan: dict = field(default_factory=dict)
    gpus: tuple[int, ...] = ()
    last_used: float = field(default_factory=time.perf_counter)


class Pool:
    def __init__(self, config: Config, profile: dict, root: Path):
        self.config = config
        self.library = config.scan_library()
        self.routes, budget, self.reserve = parse_profile(profile, self.library)
        self.automatic = profile.get("automatic", False)
        self.dynamic = self.automatic or profile.get("dynamic", False)
        if self.automatic:
            cards = pool_cards()
            if not cards:
                raise ValueError("Automatic placement requires a supported GPU")
            self.routes = installed_routes(config, self.library, cards)
            if not self.routes:
                raise ValueError("Install a supported model and its engine first")
        self.idle_seconds = 60 * profile.get("idle_minutes", 0)
        self.root = root
        self.cache = WeightCache(budget)
        self.live: dict[str, Resident] = {}
        self.warnings: dict[str, str] = {}
        self.changed = threading.Condition()
        self.closing = threading.Event()
        self.starting: str | None = None
        self.previous: dict[str, dict] = {}
        self.events = deque(maxlen=80)
        self.waiting = Counter()
        self.requests = Counter()
        self.load_times: dict[str, float] = {}
        self._park_seq = 0
        self._park_generation: dict[str, int] = {}
        self._park_queue: OrderedDict[str, tuple[int, tuple[Path, ...]]] = OrderedDict()
        self._parking_name: str | None = None
        self._parking_bytes = 0
        self._parking_cancel: threading.Event | None = None
        self._park_thread: threading.Thread | None = None

        if self.dynamic:
            threading.Thread(target=self._maintain, daemon=True, name="pool-memory").start()

    def refresh_library(self, library) -> None:
        """Publish a new catalog atomically. Keep leased and parked routes addressable."""
        routes = installed_routes(self.config, library, pool_cards())
        with self.changed:
            if self.closing.is_set():
                return
            for name, route in self.routes.items():
                if (name in self.live or self.waiting[name] or name == self.starting
                        or name in self.cache.entries or name in self._park_queue or name == self._parking_name):
                    routes.setdefault(name, route)
            self.library = library
            self.routes = routes

    def request_name(self, name: str) -> str:
        with self.changed:
            if not self.automatic or name in self.routes:
                return name
            # Existing clients may send the engine's API ID. Never guess a quantization.
            matches = [mid for mid in self.routes if catalog.model_api_id(mid, self.library) == name]
            if len(matches) == 1:
                return matches[0]
            if self.config.model in matches:
                return self.config.model
            if len(matches) > 1:
                raise ValueError("Ambiguous model name. Choose an exact ID from /v1/models")
            return name

    def _maintain(self) -> None:
        while not self.closing.wait(5):
            with self.changed:
                if self.closing.is_set() or self.starting:
                    continue
                try:
                    self._reclaim_idle()
                except (RuntimeError, OSError):
                    LOG.exception("Pool memory maintenance failed")

    def _reclaim_idle(self) -> None:
        if self.idle_seconds:
            cutoff = time.perf_counter() - self.idle_seconds
            for name, slot in list(self.live.items()):
                if not slot.active and not self.waiting[name] and slot.last_used <= cutoff:
                    self.unload(name, cold=False)
        for name in self.cache.trim(prefer_evict=set(self.live)):
            self._event(name, "Released from RAM under memory pressure")

    def _gpus(self, name: str) -> tuple[int, ...]:
        slot = self.live.get(name)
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
                    "warning": self.warnings.get(name) or (slot.worker.error if slot and slot.worker.state == "error" else None),
                }
            return {
                "models": result, "automatic": self.automatic, "dynamic": self.dynamic,
                "ram_bytes": self.cache.used, "ram_limit": self.cache.budget,
            }

    def _stop(self, name: str) -> Resident:
        slot = self.live[name]
        if slot.active:
            raise PoolConflictError("active_generations", "Model has active requests")
        last = self._session(slot)
        ok, message = slot.worker.stop()
        if not ok:
            raise RuntimeError(message)
        del self.live[name]
        self.previous[name] = last
        self._event(name, "Unloaded from GPU")
        slot.worker.config.key_file_path.unlink(missing_ok=True)
        return slot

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

    def _record_park_failure(self, name: str, exc: BaseException) -> None:
        self.warnings[name] = f"RAM offload unavailable, cold reload required: {exc}"
        LOG.warning("%s: %s", name, self.warnings[name])
        self._event(name, self.warnings[name])

    def _park(self, name: str, slot: Resident) -> None:
        if self.dynamic or self.routes[name].ram:
            before = set(self.cache.entries)
            try:
                prefer, protected = self._eviction_sets()
                self.cache.park(
                    name, slot.paths, dynamic=self.dynamic,
                    prefer_evict=prefer, protected=protected, extra_locked=self._parking_bytes,
                )
                self._event(name, "Parked in RAM")
            except (AttributeError, OSError, ValueError, MemoryError) as exc:
                self._record_park_failure(name, exc)
            finally:
                self._record_evictions(before, name)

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
        try:
            while True:
                to_close: list[ExitStack] = []
                with self.changed:
                    while self.starting is not None and not self.closing.is_set() and self._park_queue:
                        self.changed.wait()
                    if self.closing.is_set() or not self._park_queue:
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
                self._parking_name = None
                self._parking_bytes = 0
                self._parking_cancel = None
                if self._park_thread is threading.current_thread():
                    self._park_thread = None
                self.changed.notify_all()

    def unload(self, name: str, cold: bool) -> None:
        with self.changed:
            mutated = False
            try:
                while True:
                    if self.starting:
                        raise PoolConflictError("model_loading", "Pool is changing placement")
                    if not (cold or name in self.live) or self._parking_name != name:
                        break
                    self._cancel_park(name, wait=True)
                    mutated = True
                if cold or name in self.live:
                    if name in self._park_queue:
                        mutated = True
                    self._cancel_park(name)
                if name in self.live:
                    slot = self._stop(name)
                    mutated = True
                    if not cold:
                        self._park(name, slot)
                if cold:
                    if name in self.cache.entries:
                        self._event(name, "Released from RAM")
                        mutated = True
                    self.cache.drop(name)
                    self.warnings.pop(name, None)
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
                for name in live_targets:
                    slot = self._stop(name)
                    unloaded.append(name)
                    if not cold:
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
            finally:
                if unloaded or released or cancelled_park:
                    self.changed.notify_all()
            return unloaded, parked, released

    def _dynamic_plan(self, name: str, cfg: Config, stopped: dict[str, Resident]) -> tuple:
        """Prefer a live fit. Only consider eviction on devices that could run this model."""
        route = self.routes[name]
        candidates = [route]
        if len(route.gpus) == 1:
            devices = sorted({i for r in self.routes.values() for i in r.gpus})
            candidates.extend(replace(route, gpus=(i,)) for i in devices if i not in route.gpus)
        retry_until = 0.0
        while not self.closing.is_set():
            rows = pool_cards()
            if self.automatic:
                devices = sorted(rows, key=lambda i: rows[i].get("mem_free") or 0, reverse=True)
                if not devices:
                    raise RuntimeError("Missing GPU telemetry")
                candidates = [replace(route, gpus=(i,)) for i in devices]
                if supports_split(route.model, catalog.engine_of(route.model, self.library)):
                    cuda = [i for i in devices if rows[i].get("vendor") == "nvidia"]
                    candidates.extend(replace(route, gpus=(i, j)) for i in cuda for j in cuda if i != j)
            errors = []
            victims = []
            busy = False
            for candidate in candidates:
                cfg.second_gpu = len(candidate.gpus) == 2
                try:
                    cards = placement(candidate, self.reserve, rows)
                    return cards, prepare(cfg, candidate, self.library, cards, self.reserve)
                except RuntimeError as exc:
                    errors.append(f"GPU {candidate.gpus}: {exc}")
                occupants = [n for n in self.live if set(candidate.gpus).intersection(self._gpus(n))]
                if not occupants:
                    continue
                # Probe an upper bound only. Never launch from estimated free memory.
                possible = dict(rows)
                for i in candidate.gpus:
                    if i in rows and rows[i].get("mem_free") is not None:
                        possible[i] = dict(rows[i], mem_free=rows[i].get("mem_total"))
                try:
                    probe = placement(candidate, self.reserve, possible)
                    prepare(cfg, candidate, self.library, probe, self.reserve)
                except RuntimeError:
                    continue
                idle = [n for n in occupants if not self.live[n].active]
                if not idle:
                    busy = True
                    continue
                victims.append(min(idle, key=lambda n: self.live[n].last_used))
            # Drivers may report a stale allocation briefly after process exit.
            if time.monotonic() < retry_until:
                self.changed.wait(0.05)
                continue
            if victims:
                victim = min(victims, key=lambda n: self.live[n].last_used) if self.automatic else victims[0]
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
            try:
                cards = placement(route, self.reserve)
                return cards, prepare(cfg, route, self.library, cards, self.reserve)
            except RuntimeError as exc:
                if time.monotonic() >= deadline or "vram" not in str(exc).lower() or self.closing.is_set():
                    raise
                self.changed.wait(0.05)

    def _start(self, name: str, stopped: dict[str, Resident]) -> Resident:
        while True:
            try:
                return self._launch(name, stopped)
            except _GpuAllocationError as exc:
                # The engine exceeded its estimate. Each retry must free a real worker.
                devices = set(exc.gpus)
                others = [n for n in self.live if devices.intersection(self._gpus(n))]
                idle = [n for n in others if not self.live[n].active]
                if not idle:
                    if others:
                        self.changed.notify_all()
                        raise PoolConflictError("active_generations", "GPU in use by active requests")
                    raise
                victim = min(idle, key=lambda n: self.live[n].last_used)
                self._event(victim, f"Retrying {name} after a GPU allocation failure")
                stopped[victim] = self._stop(victim)

    def _launch(self, name: str, stopped: dict[str, Resident]) -> Resident:
        route = self.routes[name]
        # Avoid competing with an unfinished background VirtualLock for the model about to load.
        self._cancel_park(name, wait=True)
        if self.closing.is_set():
            raise RuntimeError("Pool is stopping")
        cfg = worker_config(self.config, route, self.root, dynamic=self.dynamic)
        if self.dynamic:
            cards, launch = self._dynamic_plan(name, cfg, stopped)
        else:
            cards, launch = self._fixed_plan(route, cfg, bool(stopped))
        tracker = metrics.Tracker()
        worker = supervisor.Supervisor(cfg, on_log_line=tracker.ingest_log_line)
        slot = Resident(worker, weight_paths(launch["assets"]), tracker=tracker, plan=launch.get("plan", {}),
                        gpus=tuple(card["index"] for card in cards))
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
        slot.last_used = time.perf_counter()
        # Keep unchanged pinned mappings across reloads (they share physical pages with the OS cache)
        # so the next eviction avoids re-locking tens of GiB.
        if not (self.dynamic or route.ram) or not self.cache.touch_if_cached(name, slot.paths):
            self.cache.drop(name)
        self.previous.pop(name, None)
        self.warnings.pop(name, None)
        return slot

    def _run_reserved_start(self, name: str, *, queued: bool = False) -> Resident:
        """Execute a start whose `self.starting == name` reservation is already held."""
        stopped: dict[str, Resident] = {}
        notify = True
        try:
            for n in self._conflicts(name):
                stopped[n] = self._stop(n)
            started = time.monotonic()
            self._event(name, "Loading parked weights" if name in self.cache.entries else "Starting engine")
            slot = self._start(name, stopped)
            self.load_times[name] = round(time.monotonic() - started, 2)
            self._event(name, f"Ready in {self.load_times[name]} s")
            return slot
        except PoolConflictError:
            # Two blocked leases must not continually wake each other to re-plan.
            notify = not queued or bool(stopped)
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            self.warnings[name] = str(exc)
            self._event(name, f"Load failed: {exc}")
            raise
        finally:
            self.starting = None
            if notify:
                self.changed.notify_all()
            # Keep the incoming weights pinned through readiness, even with a one-model cache.
            for n, previous in stopped.items():
                if n != name and not self.closing.is_set():
                    self._schedule_park(n, previous)

    def start_async(self, name: str) -> tuple[str, threading.Event, list[BaseException]]:
        """Atomically reserve `self.starting` and load `name` on a background thread.

        Returns `(status, done_event, error_box)` where `status` is `"already_loaded"`
        or `"loading"`. `self.starting` is visible before returning so an immediate
        status poll observes `"starting"` and concurrent mutations cannot race ahead.
        """
        done = threading.Event()
        errors: list[BaseException] = []
        with self.changed:
            if self.closing.is_set():
                raise RuntimeError("Pool is stopping")
            if name not in self.routes:
                raise ValueError(f"Unknown pool model: {name}")
            if self.starting:
                raise PoolConflictError("model_loading", f"Pool is currently loading {self.starting}")
            slot = self.live.get(name)
            if slot and slot.worker.state == "running":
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
                    self._run_reserved_start(name)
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
    def lease(self, name: str, timeout: float = 120):
        # Serialize admission through readiness. Inference and streaming run outside the lock.
        deadline = time.monotonic() + timeout
        with self.changed:
            if name not in self.routes:
                raise ValueError(f"Unknown pool model: {name}")
            while True:
                if self.closing.is_set():
                    raise RuntimeError("Pool is stopping")
                slot = self.live.get(name)
                if slot and slot.worker.state == "running" and self.starting != name:
                    break
                if not self.starting and not any(self.live[n].active for n in self._conflicts(name)):
                    self.starting = name
                    try:
                        slot = self._run_reserved_start(name, queued=True)
                        break
                    except PoolConflictError:
                        if not self.dynamic:
                            raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self.starting:
                        raise PoolConflictError(
                            "model_loading",
                            f"Pool is currently loading {self.starting}",
                        )
                    raise PoolConflictError("active_generations", "GPU in use by active requests")
                self.waiting[name] += 1
                try:
                    self.changed.wait(remaining)
                finally:
                    self.waiting[name] -= 1
            slot.active += 1
        try:
            yield slot.worker
        finally:
            with self.changed:
                slot.active -= 1
                slot.last_used = time.perf_counter()
                self.changed.notify_all()

    def close(self) -> None:
        self.closing.set()
        with self.changed:
            self._park_queue.clear()
            if self._parking_cancel is not None:
                self._parking_cancel.set()
            self.changed.notify_all()
            self.changed.wait_for(lambda: self.starting is None and self._parking_name is None)
            for slot in self.live.values():
                slot.worker.stop()
            self.live.clear()
            self.cache.close()


def handler_for(pool: Pool):
    class Handler(BaseHTTPRequestHandler):
        timeout = 900

        def log_message(self, format, *args):
            LOG.debug(format, *args)

        def reply(self, status: int, data: dict) -> None:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self) -> bool:
            key = pool.config.api_key
            if key and not hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                               f"Bearer {key}".encode()):
                self.reply(401, {"error": {"message": "Invalid API key"}})
                return False
            return True

        def do_GET(self):
            if not self.authorized():
                return
            if self.path == "/v1/models":
                self.reply(200, {"object": "list", "data": [
                    {"object": "model", "id": name, "owned_by": "ai-station"} for name in pool.routes
                ]})
            elif self.path == "/pool/status":
                self.reply(200, pool.status())
            else:
                self.reply(404, {"error": {"message": "Unknown endpoint"}})

        def do_POST(self):
            if not self.authorized():
                return
            if self.headers.get("Origin"):
                self.reply(403, {"error": {"message": "Use a local API client"}})
                return
            if self.path not in ("/v1/chat/completions", "/v1/completions", "/v1/responses",
                                 "/v1/embeddings", "/pool/load", "/pool/unload"):
                self.reply(404, {"error": {"message": "Unknown endpoint"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 64 * 1024 ** 2 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Expected a JSON body up to 64 MiB with Content-Length")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict) or not isinstance(body.get("model"), str):
                    raise ValueError("Expected a model name")
                name = pool.request_name(body["model"])
                if name not in pool.routes:
                    self.reply(404, {"error": {"message": "Unknown pool model"}})
                    return
                if self.path == "/pool/unload":
                    pool.unload(name, body.get("cold") is True)
                    self.reply(200, pool.status())
                    return
                with pool.lease(name) as worker:
                    if self.path == "/pool/load":
                        self.reply(200, pool.status())
                        return
                    body["model"] = worker.api_model_id
                    with pool.changed:
                        pool.requests[name] += 1
                    self.forward(worker.config, body)
            except ValueError as exc:
                self.reply(400, {"error": {"message": str(exc)}})
            except (RuntimeError, OSError, http.client.HTTPException) as exc:
                self.reply(503, {"error": {"message": str(exc)}})

        def forward(self, cfg: Config, body: dict) -> None:
            conn = http.client.HTTPConnection(LOCAL_HOST, cfg.api_port, timeout=self.timeout)
            try:
                conn.request("POST", self.path, json.dumps(body).encode(), {
                    "Content-Type": "application/json", "Authorization": f"Bearer {cfg.api_key}",
                })
                with conn.getresponse() as result:
                    self.send_response(result.status)
                    self.send_header("Content-Type", result.getheader("Content-Type", "application/json"))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        while chunk := result.read1(65536):
                            self.wfile.write(chunk)
                    except (OSError, http.client.HTTPException):
                        # The response has started. Never inject a second HTTP header into an SSE stream.
                        self.close_connection = True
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
