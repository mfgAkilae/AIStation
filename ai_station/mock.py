"""Simulated multi-GPU hardware & multi-family inference server for --mock mode and UI testing."""

from __future__ import annotations

import math
import random
import threading
import time
from collections import deque

from . import catalog, hardware, vram
from .config import Config

MOCK_GPUS: list[dict] = [
    {
        "index": 0,
        "name": "NVIDIA GeForce RTX 5090",
        "vendor": "nvidia",
        "util": 8.0,
        "mem_used": 2150.0,
        "mem_total": 32607.0,
        "mem_free": 30457.0,
        "power": 38.0,
        "power_limit": 575.0,
        "temp": 41.0,
        "fan": 30.0,
        "source": "mock",
    },
    {
        "index": 1,
        "name": "AMD Radeon RX 6800 XT",
        "vendor": "amd",
        "util": 4.0,
        "mem_used": 950.0,
        "mem_total": 16368.0,
        "mem_free": 15418.0,
        "power": 24.0,
        "power_limit": 300.0,
        "temp": 39.0,
        "fan": 25.0,
        "source": "mock",
    },
    {
        "index": 2,
        "name": "NVIDIA GeForce RTX 3080 Ti",
        "vendor": "nvidia",
        "util": 2.0,
        "mem_used": 410.0,
        "mem_total": 12288.0,
        "mem_free": 11878.0,
        "power": 19.0,
        "power_limit": 350.0,
        "temp": 36.0,
        "fan": 0.0,
        "source": "mock",
    },
]

_FAMILY_TPS = {
    "qwen38": (495.0, 4200.0, 86.0),
    "qwen4": (148.0, 2900.0, 74.0),
    "gemma4": (122.0, 3400.0, 78.0),
    "inkling": (268.0, 5100.0, 82.0),
    "local": (105.0, 2600.0, 70.0),
}


class MockGpuMonitor:
    """Drop-in replacement for hardware.GpuMonitor with realistic multi-GPU telemetry."""

    def __init__(self, match: str = "", requested_backend: str = "auto", library_provider=None) -> None:
        self.match = match
        self.requested_backend = requested_backend
        self._library_provider = library_provider
        self.host = {"ram_total_gib": 128.0, "ram_avail_gib": 96.4, "cpu_cores": 24, "platform": "mock"}
        self.latest: dict | None = None
        self.all_gpus: list[dict] = []
        self.selection: dict | None = None
        self.error: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._active_load: float = 0.0
        self._active_vram_mib: float = 0.0
        self.discover_now()

    def set_sim_load(self, busy: bool, vram_gib: float) -> None:
        with self._lock:
            self._active_load = 1.0 if busy else 0.0
            self._active_vram_mib = max(0.0, vram_gib * 1024.0)

    def _lib(self):
        return self._library_provider() if self._library_provider else None

    def discover_now(self, timeout: float = 1.0) -> dict:
        del timeout
        rows = [dict(g) for g in MOCK_GPUS]
        sel = hardware.select_relevant_gpu(
            rows, match=self.match, requested_backend=self.requested_backend,
            host_ram_gib=self.host["ram_total_gib"], avail_ram_gib=self.host["ram_avail_gib"],
            library=self._lib(),
        )
        with self._lock:
            self.selection = sel
            self.all_gpus = sel["all_gpus"]
            self.latest = sel["card"]
            if self.latest:
                self.latest["t"] = round(time.time(), 3)
        return sel

    def set_match(self, match: str) -> dict:
        self.match = match
        return self.discover_now()

    def start(self) -> None:
        threading.Thread(target=self._run, name="mock-gpu", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        t0 = time.time()
        while not self._stop.is_set():
            dt = time.time() - t0
            with self._lock:
                load = self._active_load
                extra_vram = self._active_vram_mib
                if self.latest:
                    base_used = 1800.0
                    total = float(self.latest.get("mem_total") or 32607.0)
                    used = min(total - 600.0, base_used + extra_vram)
                    wave = 0.5 + 0.5 * math.sin(dt * 0.7)
                    self.latest["mem_used"] = round(used, 1)
                    self.latest["mem_free"] = round(max(0.0, total - used), 1)
                    self.latest["util"] = round((78.0 + 18.0 * wave) if load else (3.0 + 2.0 * wave), 1)
                    self.latest["power"] = round((340.0 + 95.0 * wave) if load else (36.0 + 4.0 * wave), 1)
                    self.latest["temp"] = round((65.0 + 7.0 * wave) if load else (40.0 + 1.5 * wave), 1)
                    self.latest["t"] = round(time.time(), 3)
            self._stop.wait(1.0)


class MockSupervisor:
    """Instant mock inference engine that simulates Basalt, Qwen4, q27, Gemma 4, and Inkling telemetry."""

    def __init__(self, config: Config, tracker, gpu_monitor: MockGpuMonitor) -> None:
        self.config = config
        self.tracker = tracker
        self.gpu_monitor = gpu_monitor
        self._lock = threading.Lock()
        self.state: str = "stopped"
        self.model_id: str = ""
        self.api_model_id: str = ""
        self.engine: str = ""
        self.engine_label: str = ""
        self.family: str = ""
        self.backend: str = "cuda"
        self.plan: dict | None = None
        self.error: str = ""
        self.hint: str = ""
        self.external: bool = False
        self.ready_at: float = 0.0
        self.free_before: dict[str, float] = {}
        self.log: deque[str] = deque(maxlen=200)
        self._stop_sim = threading.Event()
        self._sim_gen = 0.0
        self._sim_prompt = 0.0
        self._sim_draft = 0.0
        self._sim_acc = 0.0
        threading.Thread(target=self._sim_loop, name="mock-sim", daemon=True).start()

    def adopt_external(self) -> bool:
        return False

    def start(
        self, model_id: str, backend: str, card: dict | None, *,
        all_gpus=None, host_ram_gib: float = 128.0, avail_ram_gib: float = 96.0, library=None,
    ) -> tuple[bool, str]:
        del all_gpus
        mid = catalog.resolve_model_id(model_id)
        spec = catalog.get_model(mid, library) or catalog.get_model("qwen4-basalt")
        assert spec is not None
        plan = vram.plan_fit(
            self.config, mid, card, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library,
        )
        with self._lock:
            self.model_id = mid
            self.api_model_id = catalog.model_api_id(mid, library)
            self.engine = spec["engine"]
            self.engine_label = f"Mock · {catalog.FAMILIES.get(spec['family'], {}).get('engine_label', spec['engine'])}"
            self.family = spec["family"]
            self.backend = backend
            self.plan = plan
            self.state = "running"
            self.error = ""
            self.hint = ""
            self.ready_at = time.time()
            self.log.clear()
            self.log.append(f"[mock] Loaded {spec['title']} ({self.engine_label})")
            self.log.append(f"[mock] Plan: {vram.describe_plan(plan)}")
            self.log.append(f"[mock] Listening on http://{self.config.local_host}:{self.config.api_port}/v1")
        self.tracker.reset()
        self.gpu_monitor.set_sim_load(True, float(plan.get("needed_gib") or 18.0))
        return True, "Started (mock)"

    def stop(self) -> None:
        with self._lock:
            self.state = "stopped"
            self.log.append("[mock] Server stopped")
        self.gpu_monitor.set_sim_load(False, 0.0)

    def _sim_loop(self) -> None:
        rng = random.Random(42)
        while not self._stop_sim.is_set():
            with self._lock:
                running = self.state == "running"
                fam = self.family or "qwen4"
                plan = self.plan or {}
            if running:
                base_tps, base_pp, base_acc = _FAMILY_TPS.get(fam, (120.0, 2500.0, 75.0))
                burst = (int(time.time()) % 9) < 6
                if burst:
                    step_gen = base_tps * rng.uniform(0.88, 1.12)
                    self._sim_gen += step_gen
                    self._sim_prompt += base_pp * 0.08 if rng.random() < 0.25 else 0.0
                    d_add = step_gen * 1.25
                    self._sim_draft += d_add
                    self._sim_acc += d_add * (base_acc / 100.0)
                ctx_cap = int(plan.get("context") or 262_144)
                kv_used = int(ctx_cap * (0.14 + 0.06 * math.sin(time.time() * 0.2)))
                prom = (
                    f"llamacpp:tokens_predicted_total {self._sim_gen:.0f}\n"
                    f"llamacpp:prompt_tokens_total {self._sim_prompt:.0f}\n"
                    f"llamacpp:speculative_draft_total {self._sim_draft:.0f}\n"
                    f"llamacpp:speculative_accept_total {self._sim_acc:.0f}\n"
                    f"llamacpp:requests_processing {1 if burst else 0}\n"
                    f"llamacpp:kv_cache_tokens {kv_used}\n"
                    f"llamacpp:n_tokens_max {ctx_cap}\n"
                )
                self.tracker.ingest_llamacpp(
                    prom,
                    [{"id": 0, "is_processing": burst, "n_ctx": ctx_cap, "n_past": kv_used, "speculative": True}],
                    context_cap=ctx_cap,
                    gpu=self.gpu_monitor.latest,
                )
                self.gpu_monitor.set_sim_load(burst, float(plan.get("needed_gib") or 18.0))
            self._stop_sim.wait(1.0)

    def snapshot(self) -> dict:
        with self._lock:
            uptime = round(time.time() - self.ready_at, 1) if (self.state == "running" and self.ready_at) else 0.0
            return {
                "state": self.state,
                "model_id": self.model_id,
                "api_model_id": self.api_model_id,
                "engine": self.engine,
                "engine_label": self.engine_label,
                "family": self.family,
                "backend": self.backend,
                "plan": self.plan,
                "plan_text": vram.describe_plan(self.plan) if self.plan else "",
                "error": self.error,
                "hint": self.hint,
                "external": False,
                "uptime": uptime,
                "agents": [],
                "log": list(self.log),
            }
