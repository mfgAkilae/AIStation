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
        "sm_clock": 2880,
        "mem_clock": 13801,
        "pcie_gen": 5,
        "pcie_width": 16,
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
        self.agent_results: list[dict] = []
        self.log: deque[str] = deque(maxlen=200)
        self._stop_sim = threading.Event()
        self._sim_gen = 0.0
        self._sim_prompt = 0.0
        self._sim_cached = 0.0
        self._sim_drafts = 0.0
        self._sim_draft = 0.0
        self._sim_acc = 0.0
        self._sim_decode_s = 0.0
        self._sim_prompt_s = 0.0
        self._sim_reqs = 0
        self._sim_req_log: list[dict] = []
        threading.Thread(target=self._sim_loop, name="mock-sim", daemon=True).start()

    def adopt_external(self) -> bool:
        return False

    def poll_adopted(self) -> None:
        return None

    def prepare_keep_on_exit(self) -> None:
        return None

    def start(
        self, model_id: str, backend: str, card: dict | None, *,
        all_gpus=None, host_ram_gib: float = 128.0, avail_ram_gib: float = 96.0, library=None,
        extra_vram_reserve_mib: int = 0,
    ) -> tuple[bool, str]:
        free_before = {hardware.gpu_key(g): float(g["mem_free"]) for g in all_gpus or [] if g.get("mem_free") is not None}
        mid = catalog.resolve_model_id(model_id)
        spec = catalog.get_model(mid, library) or catalog.get_model("qwen4-basalt")
        assert spec is not None
        model_cfg = self.config.for_model(mid)
        plan = vram.plan_fit(
            model_cfg, mid, card, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library,
            extra_vram_reserve_mib=extra_vram_reserve_mib,
        )
        with self._lock:
            self.free_before = free_before
            self.model_id = mid
            self.api_model_id = catalog.model_api_id(mid, library)
            self.engine = spec["engine"]
            if spec["engine"] == "strata":
                pkg_lbl = (plan.get("strata_pkg") or {}).get("label") or "Strata 0.2.29 (q4_lite)"
                self.engine_label = f"Mock · {pkg_lbl}"
            else:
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

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            if self.external and self.state in ("running", "sleeping"):
                return False, "AI Station adopted an external server and cannot stop it"
            self.state = "stopped"
            self.free_before = {}
            self.log.append("[mock] Server stopped")
        self.gpu_monitor.set_sim_load(False, 0.0)
        return True, "Stopped"

    def _sim_loop(self) -> None:
        rng = random.Random(42)
        was_burst = False
        burst_gen = 0
        burst_prompt = 0
        burst_cached = 0
        while not self._stop_sim.is_set():
            with self._lock:
                running = self.state == "running"
                fam = self.family or "qwen4"
                eng = self.engine or "basalt"
                plan = self.plan or {}
            if running:
                base_tps, base_pp, base_acc = _FAMILY_TPS.get(fam, (120.0, 2500.0, 75.0))
                burst = (int(time.time()) % 9) < 6
                ctx_cap = int(plan.get("context") or 262_144)
                live_tps = 0.0
                if burst:
                    if not was_burst:
                        burst_gen = 0
                        burst_prompt = int(rng.uniform(24000, 140000))
                        burst_cached = int(burst_prompt * rng.uniform(0.75, 0.96))
                        self._sim_prompt += burst_prompt
                        self._sim_cached += burst_cached
                        self._sim_prompt_s += max(0.05, (burst_prompt - burst_cached) / base_pp)
                    live_tps = base_tps * rng.uniform(0.88, 1.14)
                    step_gen = int(round(live_tps))
                    burst_gen += step_gen
                    self._sim_gen += step_gen
                    self._sim_decode_s += 1.0
                    d_steps = max(1, int(step_gen / 2.6))
                    self._sim_drafts += d_steps
                    d_add = step_gen * 1.25
                    self._sim_draft += d_add
                    self._sim_acc += d_add * (base_acc / 100.0)
                elif was_burst and burst_gen > 0:
                    self._sim_reqs += 1
                    self._sim_req_log.insert(0, {
                        "id": f"r_{self._sim_reqs:04d}",
                        "slot": 0,
                        "time": time.time(),
                        "duration_s": round(burst_gen / base_tps + 0.35, 2),
                        "finish": "stop",
                        "prompt_tokens": burst_prompt,
                        "reused": burst_cached,
                        "output_tokens": burst_gen,
                        "prompt_ms": round(max(40.0, (burst_prompt - burst_cached) / base_pp * 1000.0), 1),
                        "decode_tok_s": round(base_tps * rng.uniform(0.92, 1.12), 1),
                        "drafts_offered": int(burst_gen * 1.25),
                        "drafts_accepted": int(burst_gen * 1.25 * base_acc / 100.0),
                        "ttft_s": round(rng.uniform(0.18, 0.62), 2),
                        "draft_len": round(rng.uniform(2.3, 3.6), 2),
                    })
                    self._sim_req_log = self._sim_req_log[:20]
                was_burst = burst

                kv_used = int(ctx_cap * (0.14 + 0.04 * math.sin(time.time() * 0.2)))
                if eng == "basalt":
                    prom = (
                        f"basalt_generation_tokens_total {self._sim_gen:.0f}\n"
                        f"basalt_prompt_tokens_total {self._sim_prompt:.0f}\n"
                        f"basalt_prefix_cache_hit_tokens_total {self._sim_cached:.0f}\n"
                        f"basalt_prefix_cache_query_tokens_total {self._sim_prompt:.0f}\n"
                        f"basalt_draft_tokens_total {self._sim_draft:.0f}\n"
                        f"basalt_draft_tokens_accepted_total {self._sim_acc:.0f}\n"
                        f"basalt_requests_running {1 if burst else 0}\n"
                        f"basalt_requests_waiting 0\n"
                        f'basalt_requests_finished_total{{finished_reason="stop"}} {self._sim_reqs}\n'
                        f"basalt_decode_tokens_per_second {live_tps:.1f}\n"
                        f"basalt_prefill_tokens_per_second {base_pp:.1f}\n"
                        f"basalt_prompt_seconds_total {self._sim_prompt_s:.3f}\n"
                        f"basalt_decode_seconds_total {self._sim_decode_s:.3f}\n"
                        f"basalt_time_to_first_token_seconds_sum {self._sim_reqs * 0.34:.3f}\n"
                        f"basalt_time_to_first_token_seconds_count {self._sim_reqs}\n"
                        f"basalt_max_context_tokens {ctx_cap}\n"
                    )
                    jmetrics = {
                        "engine": {
                            "version": "0.6.2", "kv": "nvfp4", "mtp_max": 8, "batch_slots": 1,
                            "max_context": ctx_cap, "elastic_kv_ceiling": ctx_cap,
                            "expert_slots": 10240, "expert_total": 10240,
                            "expert_cache_mib": 17282, "ram_experts_mib": 17969, "pool_workers": 15,
                        },
                        "live": {
                            "state": "generating" if burst else "idle",
                            "phase": "thinking" if burst else "",
                            "tok_s": round(live_tps, 1),
                            "prefill_tok_s_mean": base_pp,
                            "slots": {"total": 1, "active": 1 if burst else 0, "queue_depth": 0},
                        },
                        "requests": list(self._sim_req_log),
                        "best": {"decode": {"tok_s": round(base_tps * 1.18, 1)}, "prefill": {"tok_s": round(base_pp * 1.25, 1)}},
                        "totals": {"requests": self._sim_reqs, "prompt": int(self._sim_prompt), "reused": int(self._sim_cached), "written": int(self._sim_gen)},
                        "hardware": {
                            "gpus": [{
                                "pcie_rx_mb": round(rng.uniform(45.0, 260.0), 1) if burst else 0.0,
                                "pcie_tx_mb": round(rng.uniform(12.0, 55.0), 1) if burst else 0.0,
                                "vram_parts": {
                                    "experts": int(16.9 * 1024 ** 3),
                                    "kv": int(5.4 * 1024 ** 3),
                                    "other": int(4.8 * 1024 ** 3),
                                },
                            }],
                            "cpu": round(rng.uniform(18.0, 38.0) if burst else rng.uniform(3.0, 8.0), 1),
                            "disk_read_mb": 0.0,
                        },
                    }
                    slots = [{
                        "id": 0, "n_ctx": ctx_cap, "is_processing": burst,
                        "state": "decoding" if burst else "idle",
                        "tok_s": round(live_tps, 1), "generated": burst_gen, "max_tokens": 32768,
                        "prompt_tokens": burst_prompt, "prefill_done": burst_prompt, "reused": burst_cached,
                        "ctx_used": kv_used, "ttft_s": 0.32, "draft_len": 2.95,
                        "drafts_offered": int(burst_gen * 1.25), "drafts_accepted": int(burst_gen * 1.25 * base_acc / 100.0),
                        "accept_pos": [0.84, 0.80, 0.77, 0.74, 0.70, 0.66, 0.61],
                        "accept_hist": [2.1, 2.4, 2.8, 3.1, 2.7, 2.9, 3.3, 2.95],
                    }]
                    self.tracker.ingest_basalt(
                        prom, slots, json_metrics=jmetrics, gpu=self.gpu_monitor.latest, host=self.gpu_monitor.host,
                    )
                elif eng == "strata":
                    strata_tps = live_tps * 0.72
                    kv_dtype = str(plan.get("kv_k") or "int8")
                    prom = (
                        f"vllm:generation_tokens_total {self._sim_gen:.0f}\n"
                        f"vllm:prompt_tokens_total {self._sim_prompt:.0f}\n"
                        f"vllm:prefix_cache_hits_total {self._sim_cached:.0f}\n"
                        f"vllm:prefix_cache_queries_total {self._sim_prompt:.0f}\n"
                        f"vllm:spec_decode_num_draft_tokens_total {self._sim_draft:.0f}\n"
                        f"vllm:spec_decode_num_accepted_tokens_total {self._sim_acc:.0f}\n"
                        f"vllm:num_requests_running {1 if burst else 0}\n"
                        f"vllm:num_requests_waiting 0\n"
                        f"vllm:request_success_total {self._sim_reqs}\n"
                        f"strata:live_tok_s {strata_tps:.1f}\n"
                        f"strata:live_prefill_tok_s_mean {base_pp * 0.55:.1f}\n"
                        f"strata:totals_prompt_seconds_total {self._sim_prompt_s:.3f}\n"
                        f"strata:totals_decode_seconds_total {self._sim_decode_s:.3f}\n"
                        f"strata:engine_max_context {ctx_cap}\n"
                        f"strata:last_hit_rate 0.96\n"
                    )
                    jmetrics = {
                        "engine": {
                            "version": "0.2.29",
                            "backend": str(plan.get("strata_backend") or "hip"),
                            "kv": kv_dtype,
                            "mtp_max": 2 if plan.get("spec_type") == "mtp" else 0,
                            "batch_slots": int(plan.get("slots") or 1),
                            "max_context": ctx_cap,
                            "expert_slots": 9600,
                            "expert_total": 10240,
                            "expert_cache_mib": 7680,
                            "ram_experts_mib": 1024,
                        },
                        "live": {
                            "state": "generating" if burst else "idle",
                            "phase": "thinking" if burst else "",
                            "tok_s": round(strata_tps, 1),
                            "prefill_tok_s_mean": round(base_pp * 0.55, 1),
                            "running": 1 if burst else 0,
                            "queued": 0,
                            "waiting": 0,
                            "prompt_tokens": burst_prompt,
                            "generated": burst_gen,
                        },
                        "requests": list(self._sim_req_log),
                        "best": {"decode": {"tok_s": round(base_tps * 0.85, 1)}, "prefill": {"tok_s": round(base_pp * 0.65, 1)}},
                        "totals": {
                            "requests": self._sim_reqs,
                            "prompt_tokens": int(self._sim_prompt),
                            "reused": int(self._sim_cached),
                            "output_tokens": int(self._sim_gen),
                            "drafts_offered": int(self._sim_draft),
                            "drafts_accepted": int(self._sim_acc),
                        },
                    }
                    slots = [{
                        "id": 0, "n_ctx": ctx_cap, "is_processing": burst,
                        "state": "generating" if burst else "idle",
                        "tok_s": round(strata_tps, 1), "generated": burst_gen, "max_tokens": 32768,
                        "prompt_tokens": burst_prompt, "prompt_read": burst_prompt, "reused": burst_cached,
                        "ctx_used": kv_used, "ttft_s": 0.42, "draft_len": 2.45,
                        "drafts_offered": int(burst_gen * 1.25), "drafts_accepted": int(burst_gen * 1.25 * base_acc / 100.0),
                    }]
                    self.tracker.ingest_strata(
                        prom, slots, json_metrics=jmetrics, gpu=self.gpu_monitor.latest, host=self.gpu_monitor.host,
                    )
                else:
                    prom = (
                        f"llamacpp:tokens_predicted_total {self._sim_gen:.0f}\n"
                        f"llamacpp:tokens_predicted_seconds_total {self._sim_decode_s:.3f}\n"
                        f"llamacpp:prompt_tokens_total {max(0.0, self._sim_prompt - self._sim_cached):.0f}\n"
                        f"llamacpp:prompt_tokens_cached_total {self._sim_cached:.0f}\n"
                        f"llamacpp:prompt_seconds_total {self._sim_prompt_s:.3f}\n"
                        f"llamacpp:spec_decode_num_drafts_total {self._sim_drafts:.0f}\n"
                        f"llamacpp:spec_decode_num_draft_tokens_total {self._sim_draft:.0f}\n"
                        f"llamacpp:spec_decode_num_accepted_tokens_total {self._sim_acc:.0f}\n"
                        f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} {self._sim_drafts * 0.88:.0f}\n'
                        f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="1"}} {self._sim_drafts * 0.74:.0f}\n'
                        f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="2"}} {self._sim_drafts * 0.59:.0f}\n'
                        f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="3"}} {self._sim_drafts * 0.44:.0f}\n'
                        f"llamacpp:requests_processing {1 if burst else 0}\n"
                        f"llamacpp:kv_cache_tokens {kv_used}\n"
                        f"llamacpp:n_tokens_max {ctx_cap}\n"
                    )
                    self.tracker.ingest_llamacpp(
                        prom,
                        [{
                            "id": 0, "id_task": self._sim_reqs + 1, "is_processing": burst, "n_ctx": ctx_cap,
                            "n_prompt_tokens": burst_prompt, "n_prompt_tokens_processed": max(0, burst_prompt - burst_cached),
                            "n_prompt_tokens_cache": burst_cached, "next_token": [{"n_decoded": burst_gen}],
                            "params": {"n_predict": 32768}, "speculative": True,
                        }],
                        context_cap=ctx_cap,
                        gpu=self.gpu_monitor.latest,
                        host=self.gpu_monitor.host,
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
                "external": self.external,
                "uptime": uptime,
                "agents": list(self.agent_results),
                "log": list(self.log),
            }
