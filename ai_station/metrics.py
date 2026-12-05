"""Unified live telemetry tracker for Basalt 0.6.2, q27 0.8.1, and llama.cpp (b12910 / b12977)."""

from __future__ import annotations

import re
import threading
import time
from collections import deque

_METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_PROMPT_TIMING = re.compile(
    r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*([\d.]+)\s*tokens per second\)",
    re.I,
)
_EVAL_TIMING = re.compile(
    r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*([\d.]+)\s*tokens per second\)",
    re.I,
)
_DRAFT_TIMING = re.compile(
    r"drafted\s*=\s*(\d+).*?accepted\s*=\s*(\d+)(?:.*?\(([\d.]+)%\))?",
    re.I,
)


def parse_prometheus(text: str) -> dict[str, float]:
    """Parse Prometheus exposition format into {metric_name: float_value} (summing labeled series)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC_LINE.match(line)
        if not m:
            continue
        name, raw_val = m.group(1), m.group(2)
        try:
            val = float(raw_val)
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + val
    return out


class Tracker:
    """Thread-safe telemetry aggregator normalizing q27, Basalt, and llama.cpp metrics."""

    def __init__(self, max_history: int = 1800) -> None:
        self._lock = threading.Lock()
        self._history: deque[dict] = deque(maxlen=max_history)
        self._requests: deque[dict] = deque(maxlen=40)
        self._pending_prompt: tuple[int, float] | None = None
        self._reset_locked()

    def _reset_locked(self) -> None:
        self._prev_ts: float = 0.0
        self._prev_gen: float = 0.0
        self._prev_prompt: float = 0.0
        self._prev_drafted: float = 0.0
        self._prev_accepted: float = 0.0
        self._ema_gen_tps: float = 0.0
        self._ema_prompt_tps: float = 0.0
        self._live: dict = {
            "gen_tps": 0.0,
            "prompt_tps": 0.0,
            "running": 0,
            "waiting": 0,
            "kv_pct": 0.0,
            "kv_tokens": 0,
            "kv_capacity": 0,
            "accept_pct": 0.0,
            "mean_accept": 0.0,
            "t": 0.0,
        }
        self._totals: dict = {
            "gen_tokens": 0,
            "prompt_tokens": 0,
            "requests": 0,
            "drafted": 0,
            "accepted": 0,
            "accept_pct": 0.0,
            "peak_gen_tps": 0.0,
            "last_gen_tps": 0.0,
            "last_prompt_tps": 0.0,
        }
        self._seqs: list[dict] = []
        self._kv_pool: dict = {"used": 0, "total": 0, "pct": 0.0}
        self._per_pos: list[float] = []

    def reset(self) -> None:
        with self._lock:
            self._history.clear()
            self._requests.clear()
            self._pending_prompt = None
            self._reset_locked()

    def _update_rates_locked(
        self,
        now: float,
        gen_total: float,
        prompt_total: float,
        drafted_total: float,
        accepted_total: float,
        running: int,
        waiting: int,
        kv_pct: float,
        kv_tokens: int,
        kv_capacity: int,
        *,
        direct_gen_tps: float | None = None,
        direct_prompt_tps: float | None = None,
        gpu: dict | None = None,
    ) -> None:
        gen_tps = 0.0
        prompt_tps = 0.0
        if self._prev_ts > 0 and now > self._prev_ts:
            dt = now - self._prev_ts
            d_gen = max(0.0, gen_total - self._prev_gen)
            d_prompt = max(0.0, prompt_total - self._prev_prompt)
            if dt >= 0.15:
                gen_tps = d_gen / dt
                prompt_tps = d_prompt / dt

        if direct_gen_tps is not None and direct_gen_tps > 0 and gen_tps <= 0.1:
            gen_tps = direct_gen_tps
        if direct_prompt_tps is not None and direct_prompt_tps > 0 and prompt_tps <= 0.1:
            prompt_tps = direct_prompt_tps

        if gen_tps > 0:
            self._ema_gen_tps = gen_tps if self._ema_gen_tps <= 0.1 else (0.55 * gen_tps + 0.45 * self._ema_gen_tps)
        else:
            self._ema_gen_tps = 0.0 if running == 0 else self._ema_gen_tps * 0.5

        if prompt_tps > 0:
            self._ema_prompt_tps = prompt_tps if self._ema_prompt_tps <= 0.1 else (0.6 * prompt_tps + 0.4 * self._ema_prompt_tps)
        else:
            self._ema_prompt_tps = 0.0

        self._prev_ts = now
        self._prev_gen = gen_total
        self._prev_prompt = prompt_total
        self._prev_drafted = drafted_total
        self._prev_accepted = accepted_total

        accept_pct = round(100.0 * accepted_total / drafted_total, 1) if drafted_total > 0 else 0.0
        smooth_gen = round(self._ema_gen_tps, 1)
        smooth_prompt = round(self._ema_prompt_tps, 1)

        self._live = {
            "gen_tps": smooth_gen,
            "prompt_tps": smooth_prompt,
            "running": int(running),
            "waiting": int(waiting),
            "kv_pct": round(min(100.0, max(0.0, kv_pct)), 1),
            "kv_tokens": int(kv_tokens),
            "kv_capacity": int(kv_capacity),
            "accept_pct": accept_pct,
            "mean_accept": round(accepted_total / max(1.0, drafted_total) * 4.0, 2) if drafted_total > 0 else 0.0,
            "t": round(now, 3),
        }
        self._totals["gen_tokens"] = int(gen_total)
        self._totals["prompt_tokens"] = int(prompt_total)
        self._totals["drafted"] = int(drafted_total)
        self._totals["accepted"] = int(accepted_total)
        self._totals["accept_pct"] = accept_pct
        if smooth_gen > self._totals["peak_gen_tps"]:
            self._totals["peak_gen_tps"] = smooth_gen
        if smooth_gen > 0.5:
            self._totals["last_gen_tps"] = smooth_gen
        if smooth_prompt > 0.5:
            self._totals["last_prompt_tps"] = smooth_prompt
        self._kv_pool = {"used": int(kv_tokens), "total": int(kv_capacity), "pct": self._live["kv_pct"]}

        point = {
            "t": round(now, 1),
            "gen": smooth_gen,
            "prompt": smooth_prompt,
            "kv": self._live["kv_pct"],
            "running": int(running),
        }
        if gpu:
            point["util"] = gpu.get("util")
            point["power"] = gpu.get("power")
            point["temp"] = gpu.get("temp")
            point["mem_used"] = gpu.get("mem_used")
        self._history.append(point)

    def ingest_llamacpp(
        self,
        prom_text: str,
        slots_data: list | None = None,
        *,
        context_cap: int = 0,
        gpu: dict | None = None,
    ) -> None:
        m = parse_prometheus(prom_text)
        now = time.time()
        gen_total = m.get("llamacpp:tokens_predicted_total", 0.0)
        prompt_total = m.get("llamacpp:prompt_tokens_total", 0.0)
        drafted = m.get("llamacpp:speculative_draft_total", m.get("llamacpp:draft_tokens_total", 0.0))
        accepted = m.get("llamacpp:speculative_accept_total", m.get("llamacpp:draft_tokens_accepted_total", 0.0))
        running = int(m.get("llamacpp:requests_processing", 0.0))
        waiting = int(m.get("llamacpp:requests_deferred", 0.0))
        kv_ratio = m.get("llamacpp:kv_cache_usage_ratio", 0.0)
        kv_tokens = int(m.get("llamacpp:kv_cache_tokens", 0.0))
        kv_cap = int(m.get("llamacpp:n_tokens_max", 0.0)) or context_cap

        seqs: list[dict] = []
        if isinstance(slots_data, list):
            used_sum = 0
            cap_sum = 0
            busy = 0
            for s in slots_data:
                if not isinstance(s, dict):
                    continue
                is_proc = bool(s.get("is_processing"))
                if is_proc:
                    busy += 1
                n_ctx = int(s.get("n_ctx") or 0)
                n_past = int(s.get("n_past") or s.get("next_token", [{}])[0].get("n_decoded", 0) if isinstance(s.get("next_token"), list) and s.get("next_token") else 0)
                used_sum += n_past
                cap_sum = max(cap_sum, n_ctx)
                seqs.append({
                    "id": s.get("id", len(seqs)),
                    "state": "running" if is_proc else "idle",
                    "n_ctx": n_ctx,
                    "n_past": n_past,
                    "spec": bool(s.get("speculative")),
                })
            if busy > running:
                running = busy
            if used_sum > kv_tokens:
                kv_tokens = used_sum
            if cap_sum > kv_cap:
                kv_cap = cap_sum

        kv_pct = kv_ratio * 100.0 if kv_ratio > 0 else ((100.0 * kv_tokens / kv_cap) if kv_cap > 0 else 0.0)
        with self._lock:
            self._seqs = seqs
            self._update_rates_locked(
                now, gen_total, prompt_total, drafted, accepted,
                running, waiting, kv_pct, kv_tokens, kv_cap, gpu=gpu,
            )

    def ingest_basalt(
        self,
        prom_text: str,
        slots_data: list | dict | None = None,
        status_data: dict | None = None,
        *,
        gpu: dict | None = None,
    ) -> None:
        m = parse_prometheus(prom_text)
        now = time.time()
        gen_total = m.get("basalt_generation_tokens_total", m.get("llamacpp:tokens_predicted_total", 0.0))
        prompt_total = m.get("basalt_prompt_tokens_total", m.get("llamacpp:prompt_tokens_total", 0.0))
        drafted = m.get("basalt_spec_proposed_total", m.get("basalt_spec_draft_tokens_total", 0.0))
        accepted = m.get("basalt_spec_accepted_total", m.get("basalt_spec_accepted_tokens_total", 0.0))
        running = int(m.get("basalt_requests_running", m.get("basalt_active_slots", 0.0)))
        waiting = int(m.get("basalt_requests_queued", 0.0))
        kv_tokens = int(m.get("basalt_kv_used_tokens", 0.0))
        kv_cap = int(m.get("basalt_kv_capacity_tokens", 0.0)) or 1_048_576
        if isinstance(status_data, dict):
            kv_tokens = int(status_data.get("kv_used_tokens") or kv_tokens)
            kv_cap = int(status_data.get("kv_capacity_tokens") or kv_cap)
            running = max(running, int(status_data.get("running") or 0))
        kv_pct = (100.0 * kv_tokens / kv_cap) if kv_cap > 0 else 0.0
        seqs: list[dict] = []
        if isinstance(slots_data, list):
            for idx, s in enumerate(slots_data):
                if isinstance(s, dict):
                    seqs.append({
                        "id": s.get("id", idx),
                        "state": "running" if s.get("is_processing") or s.get("active") else "idle",
                        "n_ctx": int(s.get("n_ctx") or kv_cap),
                        "n_past": int(s.get("n_past") or s.get("tokens") or 0),
                    })
        with self._lock:
            self._seqs = seqs
            self._update_rates_locked(
                now, gen_total, prompt_total, drafted, accepted,
                running, waiting, kv_pct, kv_tokens, kv_cap, gpu=gpu,
            )

    def ingest_q27(
        self,
        prom_text: str,
        ui_state: dict | None = None,
        *,
        gpu: dict | None = None,
    ) -> None:
        m = parse_prometheus(prom_text)
        now = time.time()
        gen_total = m.get("q27_tokens_generated_total", m.get("vllm:generation_tokens_total", 0.0))
        prompt_total = m.get("q27_prompt_tokens_total", m.get("vllm:prompt_tokens_total", 0.0))
        drafted = m.get("q27_spec_draft_tokens_total", 0.0)
        accepted = m.get("q27_spec_accepted_tokens_total", 0.0)
        running = int(m.get("q27_running_requests", m.get("vllm:num_requests_running", 0.0)))
        waiting = int(m.get("q27_waiting_requests", m.get("vllm:num_requests_waiting", 0.0)))
        kv_used = int(m.get("q27_kv_pages_used", 0.0))
        kv_total = int(m.get("q27_kv_pages_total", 0.0))
        kv_pct = (100.0 * kv_used / kv_total) if kv_total > 0 else (m.get("vllm:kv_cache_usage_perc", 0.0) * 100.0)

        seqs: list[dict] = []
        per_pos: list[float] = []
        direct_gen = None
        if isinstance(ui_state, dict):
            kv_info = ui_state.get("kv_pool") or {}
            if kv_info.get("total_tokens"):
                kv_used = int(kv_info.get("used_tokens") or 0)
                kv_total = int(kv_info.get("total_tokens") or 0)
                kv_pct = (100.0 * kv_used / kv_total) if kv_total > 0 else kv_pct
            for s in ui_state.get("slots") or ui_state.get("seqs") or []:
                if isinstance(s, dict):
                    seqs.append({
                        "id": s.get("id", len(seqs)),
                        "state": s.get("state", "idle"),
                        "n_ctx": int(s.get("max_tokens") or s.get("n_ctx") or 0),
                        "n_past": int(s.get("pos") or s.get("n_past") or 0),
                    })
            if isinstance(ui_state.get("spec_per_pos"), list):
                per_pos = [round(float(x) * 100.0 if float(x) <= 1.0 else float(x), 1) for x in ui_state["spec_per_pos"][:16]]
            if ui_state.get("decode_tps"):
                direct_gen = float(ui_state["decode_tps"])
            reqs = ui_state.get("requests")
            if isinstance(reqs, list) and reqs:
                with self._lock:
                    self._requests.clear()
                    for r in reqs[-40:]:
                        if isinstance(r, dict):
                            self._requests.append(r)

        with self._lock:
            self._seqs = seqs
            if per_pos:
                self._per_pos = per_pos
            self._update_rates_locked(
                now, gen_total, prompt_total, drafted, accepted,
                running, waiting, kv_pct, kv_used, kv_total,
                direct_gen_tps=direct_gen, gpu=gpu,
            )

    def ingest_log_line(self, line: str) -> None:
        """Parse llama.cpp `slot print_timing` stdout lines into Recent Requests."""
        pm = _PROMPT_TIMING.search(line)
        if pm:
            toks, tps = int(pm.group(2)), float(pm.group(3))
            with self._lock:
                self._pending_prompt = (toks, tps)
            return
        em = _EVAL_TIMING.search(line)
        if em:
            ms, toks, tps = float(em.group(1)), int(em.group(2)), float(em.group(3))
            with self._lock:
                p_toks, p_tps = self._pending_prompt or (0, 0.0)
                self._pending_prompt = None
                self._totals["requests"] += 1
                self._totals["last_gen_tps"] = round(tps, 1)
                if tps > self._totals["peak_gen_tps"]:
                    self._totals["peak_gen_tps"] = round(tps, 1)
                if p_tps > 0:
                    self._totals["last_prompt_tps"] = round(p_tps, 1)
                self._requests.append({
                    "t": time.strftime("%H:%M:%S"),
                    "prompt_tokens": p_toks,
                    "prompt_tps": round(p_tps, 1),
                    "gen_tokens": toks,
                    "gen_tps": round(tps, 1),
                    "ms": round(ms, 1),
                })
            return
        dm = _DRAFT_TIMING.search(line)
        if dm:
            drafted, accepted = int(dm.group(1)), int(dm.group(2))
            with self._lock:
                if self._requests:
                    self._requests[-1]["drafted"] = drafted
                    self._requests[-1]["accepted"] = accepted
                    self._requests[-1]["accept_pct"] = round(100.0 * accepted / drafted, 1) if drafted > 0 else 0.0

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "live": dict(self._live),
                "totals": dict(self._totals),
                "history": list(self._history),
                "requests": list(self._requests)[-20:][::-1],
                "seqs": list(self._seqs),
                "kv_pool": dict(self._kv_pool),
                "per_pos": list(self._per_pos),
            }
