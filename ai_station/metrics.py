"""Unified zero-spike live telemetry tracker for Basalt 0.8.0, Strata 0.2.33, q27 0.12.0, and llama.cpp b13435.

Design principles:
- NEVER derive live tok/s from completion-only Prometheus counter deltas (which dump thousands of tokens
  in a single 1s tick and create fake 10,000+ tok/s spikes).
- Basalt 0.6.2 & Strata 0.2.33: ingest rich JSON `/metrics` + Prometheus `/metrics?format=prometheus` + `/slots`
  (live phase, exact tok/s, active/warm KV pool, per-position MTP acceptance, TTFT/E2E P50/P95
  histograms, per-request table, VRAM breakdown, PCIe/clocks, host CPU/RAM/disk).
- llama.cpp: ingests `/metrics` (real `spec_decode_*`, `prompt_tokens_cached_total`, `*_seconds_total`)
  + live `/slots` 3-second sliding windows (`n_decoded`, `n_prompt_tokens_processed`) + `slot print_timing` logs.
- q27 0.12.0: ingests real `q27:*` Prometheus metrics + `/ui/state` (`tick.cache`, `tick.seqs`, `log` done records).
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque

_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')

_PROMPT_TIMING = re.compile(
    r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*(?:[\d.]+ ms per token,\s*)?([\d.]+)\s*tokens per second\)",
    re.I,
)
_PROMPT_PROGRESS_TIMING = re.compile(
    r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*prompt processing,\s*"
    r"n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+),\s*"
    r"t\s*=\s*([\d.]+)\s*s\s*/\s*([\d.]+)\s*tokens per second",
    re.I,
)
_PROMPT_PROGRESS_LEGACY = re.compile(
    r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*prompt processing progress,\s*"
    r"n_past\s*=\s*(\d+),\s*n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+)",
    re.I,
)
_PROMPT_TASK_TOTAL = re.compile(
    r"id\s+(\d+)\s*\|\s*task\s+(\d+)\s*\|\s*new prompt,.*?task\.n_tokens\s*=\s*(\d+)",
    re.I,
)
_SLOT_ID_TAG = re.compile(r"\bid\s+(\d+)\s*\|\s*task\s+(\d+)\b", re.I)
_EVAL_TIMING = re.compile(
    r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*(?:[\d.]+ ms per token,\s*)?([\d.]+)\s*tokens per second\)",
    re.I,
)
_DRAFT_TIMING = re.compile(
    r"drafted\s*=\s*(\d+).*?accepted\s*=\s*(\d+)(?:.*?\(([\d.]+)%\))?",
    re.I,
)

PAGE_TOKENS = 64
MAX_DECODE_TPS = 10_000.0
MAX_PROMPT_TPS = 250_000.0
MIN_DECODE_SECONDS = 0.002  # Filters llama.cpp 1e-6 s clamp on 1-token / aborted requests
MIN_PROMPT_SECONDS = 0.001  # Filters sub-ms cached / zero-work prompt clamps


def _clamp_tps(val: float | None, limit: float) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val) or val <= 0 or val > limit:
        return None
    return float(val)


def _safe_decode_tps(tokens: float, seconds: float) -> float | None:
    """Compute decode tok/s, ignoring sub-ms clamps (e.g. llama.cpp 1e-6 s for 1-token completions)."""
    if tokens <= 0 or seconds < MIN_DECODE_SECONDS:
        return None
    if tokens <= 1 and seconds < 0.005:
        return None
    return _clamp_tps(tokens / seconds, MAX_DECODE_TPS)


def _safe_prompt_tps(tokens: float, seconds: float) -> float | None:
    """Compute prefill tok/s, ignoring sub-ms zero-work clamps."""
    if tokens <= 0 or seconds < MIN_PROMPT_SECONDS:
        return None
    return _clamp_tps(tokens / seconds, MAX_PROMPT_TPS)


def _estimate_prompt_total(
    done_tokens: int,
    progress: float,
    prev_bounds: tuple[float, float] | None = None,
    *,
    precision_half: float = 0.0055,
) -> tuple[int | None, tuple[float, float] | None]:
    """Estimate total prompt tokens from (done_tokens, rounded progress) via interval intersection."""
    if done_tokens <= 0 or progress <= 0.0 or progress > 1.0:
        return None, prev_bounds
    if progress >= 0.9999:
        return done_tokens, (float(done_tokens), float(done_tokens))
    p_lo = max(1e-4, progress - precision_half)
    p_hi = min(1.0, progress + precision_half)
    lo = max(float(done_tokens), done_tokens / p_hi)
    hi = max(lo, done_tokens / p_lo)
    if prev_bounds is not None:
        ilo = max(prev_bounds[0], lo)
        ihi = min(prev_bounds[1], hi)
        if ilo <= ihi:
            lo, hi = ilo, ihi
    est = max(done_tokens, int(round(0.5 * (lo + hi))))
    return est, (lo, hi)


def _estimate_prefill_eta(
    done_tokens: int | None,
    total_tokens: int | None,
    tps: float | None,
    *,
    elapsed_since_update: float = 0.0,
) -> float | None:
    """Estimate remaining prefill seconds from remaining tokens and current prefill rate."""
    if done_tokens is None or total_tokens is None or not tps or tps <= 0.1:
        return None
    remaining = total_tokens - done_tokens
    if remaining <= 0:
        return None
    raw_eta = remaining / float(tps)
    if elapsed_since_update > 0.0:
        raw_eta = max(1.0, raw_eta - min(elapsed_since_update, raw_eta * 0.8))
    return round(raw_eta, 1)


def parse_prometheus_samples(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Parse Prometheus exposition text preserving label dicts per series."""
    samples: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if not match:
            continue
        name, label_text, value_text = match.groups()
        try:
            value = float(value_text)
        except ValueError:
            continue
        if math.isnan(value) or math.isinf(value):
            continue
        labels = {k: v.replace('\\"', '"') for k, v in _LABEL.findall(label_text or "")}
        samples.setdefault(name, []).append((labels, value))
    return samples


def parse_prometheus(text: str) -> dict[str, float]:
    """Parse Prometheus exposition format into {metric_name: float_value} (summing labeled series)."""
    out: dict[str, float] = {}
    for name, rows in parse_prometheus_samples(text).items():
        out[name] = sum(v for _, v in rows)
    return out


def _total(samples: dict[str, list[tuple[dict[str, str], float]]], *names: str) -> float | None:
    for name in names:
        rows = samples.get(name)
        if rows:
            return sum(v for _, v in rows)
    return None


def _num(samples: dict[str, list[tuple[dict[str, str], float]]], *names: str) -> float:
    val = _total(samples, *names)
    return 0.0 if val is None else val


def _by_label(
    samples: dict[str, list[tuple[dict[str, str], float]]],
    label: str,
    *names: str,
) -> dict[str, float]:
    for name in names:
        rows = samples.get(name)
        if rows:
            out: dict[str, float] = {}
            for labels, value in rows:
                key = labels.get(label, "")
                out[key] = out.get(key, 0.0) + value
            return out
    return {}


def histogram_quantile(
    samples: dict[str, list[tuple[dict[str, str], float]]],
    bucket_metric: str,
    quantile: float,
) -> float | None:
    """Compute linear Prometheus histogram quantile (e.g. 0.50, 0.95) from cumulative `_bucket` series."""
    rows = samples.get(bucket_metric)
    if not rows:
        return None
    by_le: dict[float, float] = {}
    for labels, count in rows:
        raw_le = labels.get("le")
        if raw_le is None:
            continue
        try:
            bound = float("inf") if raw_le == "+Inf" else float(raw_le)
        except ValueError:
            continue
        by_le[bound] = by_le.get(bound, 0.0) + count
    if not by_le:
        return None
    ordered = sorted(by_le.items(), key=lambda kv: kv[0])
    total = ordered[-1][1]
    if total <= 0:
        return None
    rank = quantile * total
    prev_bound = 0.0
    prev_count = 0.0
    for bound, count in ordered:
        if count >= rank:
            if math.isinf(bound):
                return prev_bound if prev_bound > 0 else None
            bucket_span = count - prev_count
            if bucket_span <= 0:
                return bound
            frac = max(0.0, min(1.0, (rank - prev_count) / bucket_span))
            return prev_bound + (bound - prev_bound) * frac
        prev_bound = bound
        prev_count = count
    return None


def _fmt_time(ts: float | None) -> str:
    if not ts:
        return time.strftime("%H:%M:%S")
    try:
        return time.strftime("%H:%M:%S", time.localtime(float(ts)))
    except (OSError, ValueError, OverflowError):
        return time.strftime("%H:%M:%S")


def to_float(val, default: float = 0.0) -> float:
    """float() for engine-supplied JSON: text, None, NaN and inf fall back to the default instead of raising."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(num) or math.isinf(num) else num


def to_int(val, default: int = 0) -> int:
    """int() for engine-supplied JSON; see to_float."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(num) or math.isinf(num) else int(num)


def _opt_float(val) -> float | None:
    """A finite number or None; booleans and text are not sensor values."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def _r(val, digits: int = 2) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, digits)


def strata_live_state(live: dict) -> str:
    state = str(live.get("state") or "").lower()
    phase = str(live.get("phase") or "").lower()
    if state in ("prefill", "prefilling") or (
        state in ("", "busy", "running") and phase in ("reading", "prefill", "prefilling")
    ):
        return "reading"
    return state


def merge_strata_slots(slots_data, live_slots) -> list[dict]:
    """Join Strata `/slots` (capacity: id, n_ctx, n_prompt_tokens) with `live.slots` (state, generated, tok_s) by slot id."""
    base = [x for x in slots_data if isinstance(x, dict)] if isinstance(slots_data, list) else []
    live = [x for x in live_slots if isinstance(x, dict)] if isinstance(live_slots, list) else []
    if not base or not live:
        return base or live
    merged: dict[int, dict] = {}
    for idx, row in enumerate(base):
        merged[to_int(row.get("id", row.get("slot", idx)), idx)] = dict(row)
    for idx, row in enumerate(live):
        sid = to_int(row.get("slot", row.get("id", idx)), idx)
        merged.setdefault(sid, {}).update({k: v for k, v in row.items() if v is not None})
        merged[sid].setdefault("id", sid)
    return list(merged.values())


def _trim_per_pos(per_pos: dict[int, float], drafts: float, max_positions: int = 64) -> list[float]:
    if drafts <= 0 or not per_pos:
        return []
    last_nz = max((pos for pos, val in per_pos.items() if val > 0 and pos < max_positions), default=-1)
    if last_nz < 0:
        return []
    pcts = [round(min(100.0, max(0.0, 100.0 * per_pos.get(pos, 0.0) / drafts)), 1) for pos in range(last_nz + 1)]
    # Drop trailing positions below 0.5% (which only display as "<1%" noise from rare one-off n-gram hits).
    while pcts and pcts[-1] < 0.5:
        pcts.pop()
    return pcts


class Tracker:
    """Thread-safe telemetry aggregator normalizing Basalt, q27, and llama.cpp metrics."""

    SPEED_WINDOW_SECONDS = 3.0

    def __init__(self, max_history: int = 1800) -> None:
        self._lock = threading.Lock()
        self._history: deque[dict] = deque(maxlen=max_history)
        self._history_seq = 0
        self._requests: deque[dict] = deque(maxlen=60)
        self._reset_locked()

    @property
    def history_seq(self) -> int:
        """Counts appended history points; lets the poller see whether an ingest produced one."""
        return self._history_seq

    @property
    def activity(self) -> str:
        """"idle", or what the engine is doing right now (cheap; no snapshot is built)."""
        return self._activity

    def _reset_locked(self) -> None:
        self._engine: str = ""
        self._activity: str = "idle"
        self._activity_since: float = time.time()
        self._pending_prompt: dict[int, tuple[int, float]] = {}

        # Sliding windows for live zero-spike rates
        self._last_t: float = 0.0
        self._was_running: bool = False
        self._saw_live_decode: bool = False
        self._slot_task_sig: tuple = ()
        self._slot_decode_window: deque[tuple[float, int]] = deque()
        self._slot_prefill_window: deque[tuple[float, int]] = deque()
        self._slot_decode_start: float | None = None
        self._slot_prefill_start: float | None = None
        self._slot_prefill_attached_midway: bool = False
        self._llama_prefill_log: dict[int, dict] = {}

        # q27 sliding windows & request ledger
        self._q27_gen_win: deque[tuple[float, float]] = deque()
        self._q27_prefill_win: deque[tuple[float, float]] = deque()
        self._q27_seen_n: int = 0
        self._q27_acc: dict = self._empty_q27_acc()

        # llama.cpp mark/previous for per-request delta recording
        self._llama_prev: dict | None = None
        self._llama_mark: dict | None = None
        self._llama_ttft_sum: float = 0.0
        self._llama_ttft_count: int = 0
        self._llama_req_seq: int = 0

        # Basalt request ledger (deduplicated by Basalt request id)
        self._basalt_req_ids: set[str] = set()
        self._strata_finish: dict[str, int] = {}
        self._basalt_prev_reqs: float | None = None
        self._basalt_prev_gen: float | None = None
        self._basalt_mark: dict | None = None

        # Exposed snapshots
        self._live: dict = {
            "gen_tps": 0.0,
            "prompt_tps": 0.0,
            "running": 0,
            "waiting": 0,
            "activity": "idle",
            "activity_seconds": 0.0,
            "phase": "",
            "prefill_progress": None,
            "prefill_done": None,
            "prefill_total": None,
            "prefill_total_approx": False,
            "prefill_eta_s": None,
            "prefill_elapsed_s": None,
            "kv_pct": 0.0,
            "kv_active_pct": 0.0,
            "kv_cache_pct": 0.0,
            "kv_tokens": 0,
            "kv_active_tokens": 0,
            "kv_cache_tokens": 0,
            "kv_capacity": 0,
            "accept_pct": 0.0,
            "mean_accept": 0.0,
            "t": 0.0,
        }
        self._totals: dict = {
            "gen_tokens": 0,
            "prompt_tokens": 0,
            "new_prompt_tokens": 0,
            "cached_tokens": 0,
            "prefix_hit_rate_pct": None,
            "cache_saved_s": None,
            "requests": 0,
            "finish_reasons": {},
            "preemptions": 0,
            "drafts": 0,
            "drafted": 0,
            "accepted": 0,
            "accept_pct": 0.0,
            "mean_accept": None,
            "avg_gen_tps": None,
            "avg_prompt_tps": None,
            "peak_gen_tps": 0.0,
            "peak_prompt_tps": 0.0,
            "last_gen_tps": 0.0,
            "last_prompt_tps": 0.0,
            "avg_prompt_tokens": None,
            "avg_gen_tokens": None,
            "ttft_avg_s": None,
            "ttft_p50_s": None,
            "ttft_p95_s": None,
            "e2e_avg_s": None,
            "e2e_p50_s": None,
            "e2e_p95_s": None,
            "tpot_avg_ms": None,
            "decode_busy_s": None,
            "decode_gap_last_ms": None,
            "decode_gaps_over_bar": 0,
        }
        self._seqs: list[dict] = []
        self._kv_pool: dict = {
            "used": 0,
            "active_tokens": 0,
            "cache_tokens": 0,
            "free_tokens": 0,
            "total": 0,
            "pct": 0.0,
            "active_pct": 0.0,
            "cache_pct": 0.0,
            "checkpoints": None,
            "evicted": None,
            "kv_dtype": "",
        }
        self._per_pos: list[float] = []
        self._accept_hist: list[float] = []
        self._engine_info: dict = {}
        self._hardware_ext: dict = {}

    @staticmethod
    def _empty_q27_acc() -> dict:
        return {
            "requests": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "computed_tokens": 0,
            "output_tokens": 0,
            "ttft_sum": 0.0,
            "ttft_count": 0,
            "prefill_sum": 0.0,
            "decode_sum": 0.0,
            "queue_sum": 0.0,
            "queue_count": 0,
            "e2e_sum": 0.0,
            "e2e_count": 0,
            "steps": 0,
            "drafted": 0,
            "draft_accepted": 0,
        }

    def reset(self) -> None:
        with self._lock:
            self._history.clear()
            self._requests.clear()
            self._reset_locked()

    def _reset_slot_windows_locked(self) -> None:
        self._slot_task_sig = ()
        self._slot_decode_window.clear()
        self._slot_prefill_window.clear()
        self._slot_decode_start = None
        self._slot_prefill_start = None
        self._slot_prefill_attached_midway = False

    def _set_activity_locked(self, activity: str, now: float) -> None:
        if activity != self._activity:
            self._activity = activity
            self._activity_since = now

    def _append_history_locked(
        self,
        now: float,
        *,
        gen_tps: float,
        prompt_tps: float,
        kv_pct: float,
        kv_active_pct: float,
        kv_cache_pct: float,
        running: int,
        waiting: int,
        hardware_only: bool = False,
        draft_len: float | None = None,
        gpu: dict | None = None,
        hw_ext: dict | None = None,
    ) -> None:
        point: dict = {
            "t": round(now, 1),
            "gen": round(max(0.0, gen_tps), 1),
            "prompt": round(max(0.0, prompt_tps), 1),
            "kv": round(min(100.0, max(0.0, kv_pct)), 1),
            "kv_active": round(min(100.0, max(0.0, kv_active_pct)), 1),
            "kv_cache": round(min(100.0, max(0.0, kv_cache_pct)), 1),
            "running": int(running),
            "waiting": int(waiting),
        }
        if hardware_only:
            point["hardware_only"] = True
        if draft_len is not None and draft_len > 0:
            point["draft_len"] = round(draft_len, 2)
        g_src = gpu or {}
        hw_gpu = (hw_ext or {}).get("gpu") if isinstance(hw_ext, dict) else None
        use_engine_gpu = isinstance(hw_gpu, dict) and bool(hw_gpu.get("engine_gpu"))
        same_gpu = not use_engine_gpu or bool(hw_gpu.get("matches_monitor", True))
        if use_engine_gpu:
            util = hw_gpu.get("util") if hw_gpu.get("util") is not None else (g_src.get("util") if same_gpu else None)
            power = hw_gpu.get("power") if hw_gpu.get("power") is not None else (g_src.get("power") if same_gpu else None)
            temp = hw_gpu.get("temp") if hw_gpu.get("temp") is not None else (g_src.get("temp") if same_gpu else None)
            mem_used = hw_gpu.get("mem_used_mib")
            mem_total = hw_gpu.get("mem_total_mib")
            if mem_used is None and same_gpu:
                mem_used = g_src.get("mem_used")
                mem_total = g_src.get("mem_total")
        else:
            util = g_src.get("util") if g_src.get("util") is not None else (hw_gpu.get("util") if isinstance(hw_gpu, dict) else None)
            power = g_src.get("power") if g_src.get("power") is not None else (hw_gpu.get("power") if isinstance(hw_gpu, dict) else None)
            temp = g_src.get("temp") if g_src.get("temp") is not None else (hw_gpu.get("temp") if isinstance(hw_gpu, dict) else None)
            mem_used = g_src.get("mem_used")
            mem_total = g_src.get("mem_total")
            if mem_used is None and isinstance(hw_gpu, dict) and hw_gpu.get("mem_used_mib") is not None:
                mem_used = hw_gpu["mem_used_mib"]
                mem_total = hw_gpu.get("mem_total_mib")
        if util is not None:
            point["util"] = round(float(util), 1)
        if power is not None:
            point["power"] = round(float(power), 1)
        if temp is not None:
            point["temp"] = round(float(temp), 1)
        if same_gpu:
            for field in ("coolant_temp", "flow_lph", "fan", "fan_rpm"):
                if g_src.get(field) is not None:
                    point[field] = round(float(g_src[field]), 1)
        if mem_used is not None:
            point["mem_used"] = round(float(mem_used), 1)
            if mem_total and float(mem_total) > 0:
                point["mem_pct"] = round(min(100.0, 100.0 * float(mem_used) / float(mem_total)), 1)
        hw_host = (hw_ext or {}).get("host") if isinstance(hw_ext, dict) else None
        if isinstance(hw_host, dict):
            if hw_host.get("cpu_pct") is not None:
                point["cpu"] = round(float(hw_host["cpu_pct"]), 1)
            if hw_host.get("ram_pct") is not None:
                point["ram_pct"] = round(float(hw_host["ram_pct"]), 1)
        self._history.append(point)
        self._history_seq += 1

    @staticmethod
    def _short_gpu_name(name: str) -> str:
        return (
            str(name or "")
            .replace("NVIDIA GeForce ", "")
            .replace("AMD Radeon ", "Radeon ")
            .strip()
        )

    def _build_hw_ext(
        self,
        gpu: dict | None,
        host: dict | None,
        basalt_hw: dict | None = None,
        basalt_hw_static: dict | None = None,
    ) -> dict:
        out: dict = {"gpu": {}, "host": {}}
        if isinstance(gpu, dict):
            g = out["gpu"]
            if gpu.get("name"):
                g["name"] = str(gpu["name"])
                g["short_name"] = str(gpu.get("short_name") or self._short_gpu_name(gpu["name"]))
            if gpu.get("index") is not None:
                g["index"] = gpu["index"]
            for k in ("util", "power", "power_limit", "temp", "fan", "fan_rpm", "coolant_temp", "flow_lph",
                      "sm_clock", "mem_clock", "pcie_gen", "pcie_width"):
                if gpu.get(k) is not None:
                    g[k] = gpu[k]
            if gpu.get("mem_used") is not None:
                g["mem_used_mib"] = gpu["mem_used"]
            if gpu.get("mem_total") is not None:
                g["mem_total_mib"] = gpu["mem_total"]
        if isinstance(host, dict):
            h = out["host"]
            tot_gib = host.get("ram_total_gib")
            avail_gib = host.get("ram_avail_gib")
            tot_gib, avail_gib = to_float(tot_gib), _opt_float(avail_gib)
            if tot_gib > 0:
                h["ram_total_gib"] = round(tot_gib, 1)
                if avail_gib is not None:
                    used_gib = max(0.0, tot_gib - avail_gib)
                    h["ram_used_gib"] = round(used_gib, 1)
                    h["ram_pct"] = round(100.0 * used_gib / tot_gib, 1)
            if to_int(host.get("cpu_cores")) > 0:
                h["cpu_cores"] = to_int(host["cpu_cores"])
        if isinstance(basalt_hw, dict):
            bgpus = basalt_hw.get("gpus")
            bg = None
            bg_idx = None
            if isinstance(bgpus, list) and bgpus:
                # Prefer the GPU actually holding engine expert cache / VRAM breakdown (handles dual-GPU rigs).
                for i, item in enumerate(bgpus):
                    if isinstance(item, dict) and (item.get("vram_parts") or item.get("expert_slots")):
                        bg = item
                        bg_idx = item.get("index", i)
                        break
                if bg is None and isinstance(gpu, dict) and gpu.get("index") is not None:
                    for i, item in enumerate(bgpus):
                        if isinstance(item, dict) and item.get("index") == gpu.get("index"):
                            bg = item
                            bg_idx = item.get("index", i)
                            break
                if bg is None and isinstance(bgpus[0], dict):
                    bg = bgpus[0]
                    bg_idx = bg.get("index", 0)
            elif any(basalt_hw.get(k) is not None for k in ("gpu_util", "gpu_mem_used", "gpu_temp", "gpu_power")):
                bg = {
                    "util": basalt_hw.get("gpu_util"),
                    "mem_used": basalt_hw.get("gpu_mem_used"),
                    "mem_total": basalt_hw.get("gpu_mem_total"),
                    "temp": basalt_hw.get("gpu_temp"),
                    "power": basalt_hw.get("gpu_power"),
                    "power_limit": basalt_hw.get("gpu_power_limit"),
                    "pcie_gen": basalt_hw.get("gpu_pcie_gen"),
                    "pcie_width": basalt_hw.get("gpu_pcie_width"),
                    "pcie_rx_mb": basalt_hw.get("gpu_pcie_rx_mb"),
                    "pcie_tx_mb": basalt_hw.get("gpu_pcie_tx_mb"),
                }
            if isinstance(bg, dict):
                bg_name = str(bg.get("name") or "").strip() or None
                if not bg_name and isinstance(basalt_hw_static, dict):
                    sgpus = basalt_hw_static.get("gpus")
                    if isinstance(sgpus, list) and sgpus:
                        match_s = next(
                            (s for s in sgpus if isinstance(s, dict) and bg_idx is not None and s.get("index") == bg_idx),
                            None,
                        )
                        if match_s is None and isinstance(bg_idx, int) and 0 <= bg_idx < len(sgpus) and isinstance(sgpus[bg_idx], dict):
                            match_s = sgpus[bg_idx]
                        if match_s is None and isinstance(sgpus[0], dict):
                            match_s = sgpus[0]
                        if isinstance(match_s, dict) and match_s.get("name"):
                            bg_name = str(match_s["name"]).strip()

                mem_used, mem_total = _opt_float(bg.get("mem_used")), _opt_float(bg.get("mem_total"))
                bg_mem_total_mib = round(mem_total / (1024.0 * 1024.0), 1) if mem_total else None
                gpu_matches_bg = True
                if isinstance(gpu, dict):
                    g_name = str(gpu.get("name") or "").strip().lower()
                    if bg_name and g_name and bg_name.lower() != g_name:
                        gpu_matches_bg = False
                    elif bg_mem_total_mib and gpu.get("mem_total"):
                        g_tot = float(gpu["mem_total"])
                        if g_tot > 0 and abs(bg_mem_total_mib - g_tot) / max(bg_mem_total_mib, g_tot) > 0.12:
                            gpu_matches_bg = False

                # If engine NVML reports a different physical GPU than GpuMonitor, never mix sensors from both cards!
                if not gpu_matches_bg:
                    out["gpu"] = {}

                # Engine-supplied values: a field that is text ("N/A") or NaN is skipped, never raised,
                # so one bad sensor cannot cost the whole engine sample.
                g = out["gpu"]
                if bg_name:
                    g["name"] = bg_name
                    g["short_name"] = self._short_gpu_name(bg_name)
                if bg_idx is not None:
                    g["index"] = bg_idx
                has_engine_sensors = False
                for k in ("util", "temp", "power", "power_limit", "sm_clock", "mem_clock",
                          "pcie_gen", "pcie_gen_max", "pcie_width", "pcie_rx_mb", "pcie_tx_mb"):
                    num = _opt_float(bg.get(k))
                    if num is not None:
                        g[k] = int(num) if num == int(num) else round(num, 2)
                        has_engine_sensors = True
                if bg.get("throttle") is not None:
                    g["throttle"] = bg["throttle"]
                if mem_used is not None and mem_used > 0:
                    g["mem_used_mib"] = round(mem_used / (1024.0 * 1024.0), 1)
                    has_engine_sensors = True
                if bg_mem_total_mib:
                    g["mem_total_mib"] = bg_mem_total_mib
                    has_engine_sensors = True
                vp = bg.get("vram_parts")
                if isinstance(vp, dict):
                    g["vram_parts"] = {
                        "experts_gib": round(to_float(vp.get("experts")) / (1024.0 ** 3), 2),
                        "kv_gib": round(to_float(vp.get("kv")) / (1024.0 ** 3), 2),
                        "other_gib": round(to_float(vp.get("other")) / (1024.0 ** 3), 2),
                    }
                    has_engine_sensors = True
                if has_engine_sensors:
                    g["engine_gpu"] = True
                    g["matches_monitor"] = gpu_matches_bg
            h = out["host"]
            cpu = _opt_float(basalt_hw.get("cpu"))
            if cpu is not None:
                h["cpu_pct"] = round(cpu, 1)
            rt = to_float(basalt_hw.get("ram_total")) / (1024.0 ** 3)
            if rt > 0:
                ru = to_float(basalt_hw.get("ram_used")) / (1024.0 ** 3)
                h["ram_total_gib"] = round(rt, 1)
                h["ram_used_gib"] = round(ru, 1)
                h["ram_pct"] = round(100.0 * ru / rt, 1)
            disk = _opt_float(basalt_hw.get("disk_read_mb"))
            if disk is not None:
                h["disk_read_mb"] = round(disk, 2)
        return out

    # =========================================================================
    # BASALT 0.6.2 INGESTION
    # =========================================================================

    def ingest_basalt(
        self,
        prom_text: str,
        slots_data: list | dict | None = None,
        status_data: dict | None = None,
        *,
        json_metrics: dict | None = None,
        gpu: dict | None = None,
        host: dict | None = None,
        now: float | None = None,
    ) -> None:
        now = time.time() if now is None else now
        samples = parse_prometheus_samples(prom_text)
        jm = json_metrics if isinstance(json_metrics, dict) else {}
        eng_meta = jm.get("engine") if isinstance(jm.get("engine"), dict) else {}
        jlive = jm.get("live") if isinstance(jm.get("live"), dict) else {}
        jtotals = jm.get("totals") if isinstance(jm.get("totals"), dict) else {}
        jbest = jm.get("best") if isinstance(jm.get("best"), dict) else {}
        jgaps = jm.get("gaps") if isinstance(jm.get("gaps"), dict) else {}
        jhw = jm.get("hardware") if isinstance(jm.get("hardware"), dict) else None
        jhw_static = jm.get("hardware_static") if isinstance(jm.get("hardware_static"), dict) else None
        jreqs = jm.get("requests") if isinstance(jm.get("requests"), list) else []

        # Totals from Prometheus + JSON metrics
        gen_total = max(
            _num(samples, "basalt_generation_tokens_total", "llamacpp:tokens_predicted_total"),
            float(jtotals.get("written") or 0),
        )
        prompt_total = max(
            _num(samples, "basalt_prompt_tokens_total", "llamacpp:prompt_tokens_total"),
            float(jtotals.get("prompt") or 0),
        )
        cached_total = max(
            _num(samples, "basalt_prefix_cache_hit_tokens_total"),
            float(jtotals.get("reused") or 0),
        )
        prefix_queries = (
            _num(samples, "basalt_prefix_cache_query_tokens_total", "basalt_prefix_cache_queries_total")
            or prompt_total
        )
        new_prompt_total = max(0.0, prompt_total - cached_total)

        pos_offered_map = _by_label(samples, "position", "basalt_draft_position_offered_total")
        pos_accepted_map = _by_label(samples, "position", "basalt_draft_position_accepted_total")
        pos_drafted = sum(pos_offered_map.values())
        pos_accepted = sum(pos_accepted_map.values())
        drafted = max(
            _num(
                samples,
                "basalt_draft_tokens_total",
                "basalt_spec_proposed_total",
                "basalt_spec_draft_tokens_total",
            ),
            pos_drafted,
        )
        accepted = max(
            _num(
                samples,
                "basalt_draft_tokens_accepted_total",
                "basalt_spec_accepted_total",
                "basalt_spec_accepted_tokens_total",
            ),
            pos_accepted,
        )

        finish_raw = _by_label(samples, "finished_reason", "basalt_requests_finished_total")
        if not finish_raw:
            finish_raw = _by_label(samples, "finish", "basalt_requests_total") or _by_label(
                samples, "finished_reason", "basalt_requests_total"
            )
        finish_map = {k: int(v) for k, v in finish_raw.items() if v > 0}
        reqs_count = max(sum(finish_map.values()), int(jtotals.get("requests") or 0))

        running = int(_num(samples, "basalt_requests_running", "basalt_active_slots"))
        waiting = int(_num(samples, "basalt_requests_waiting", "basalt_requests_queued"))
        if isinstance(jlive.get("slots"), dict):
            running = max(running, int(jlive["slots"].get("active") or 0))
            waiting = max(waiting, int(jlive["slots"].get("queue_depth") or 0))
        if isinstance(status_data, dict):
            running = max(running, int(status_data.get("running") or 0))

        # Parse /slots for exact live per-slot metrics, KV pool, per-position MTP acceptance
        seqs: list[dict] = []
        active_kv = 0
        cache_kv = 0
        slot_cap_sum = 0
        slot_decode_tps = 0.0
        slot_prefill_tps = 0.0
        live_draft_lens: list[float] = []
        live_slot_doff = 0
        live_slot_dacc = 0
        new_per_pos: list[float] = []
        new_accept_hist: list[float] = []
        slot_running = 0
        slot_decoding = False
        slot_prefilling = False
        slot_prefill_prog: float | None = None
        slot_prefill_done_sum = 0
        slot_prefill_total_sum = 0
        prefill_slot_indices: list[tuple[int, int, int, float | None]] = []

        max_ctx = int(
            eng_meta.get("elastic_kv_ceiling")
            or eng_meta.get("max_context")
            or _num(samples, "basalt_max_context_tokens")
            or _num(samples, "basalt_kv_capacity_tokens")
            or (status_data.get("kv_capacity_tokens") if isinstance(status_data, dict) else 0)
            or 1_048_576
        )

        if isinstance(slots_data, list):
            for idx, s in enumerate(slots_data):
                if not isinstance(s, dict):
                    continue
                sid = int(s.get("id", idx))
                raw_st = str(s.get("state") or "").lower()
                is_proc = bool(
                    s.get("is_processing")
                    or s.get("active")
                    or raw_st in ("decode", "decoding", "prefill", "prefilling", "generating")
                )
                st_str = raw_st or ("decoding" if is_proc else "idle")
                n_ctx = int(s.get("n_ctx") or max_ctx)
                ctx_used = int(s.get("ctx_used") or s.get("n_past") or s.get("tokens") or 0)
                pt = int(s.get("prompt_tokens") or 0)
                reused = int(s.get("reused") or 0)
                pf_done = int(s.get("prefill_done") or 0)
                gen = int(s.get("generated") or 0)
                max_new = int(s.get("max_tokens") or 0)
                s_tps = float(s.get("tok_s") or 0.0)
                s_ttft = float(s["ttft_s"]) if s.get("ttft_s") is not None else None
                s_pms = float(s["prompt_ms"]) if s.get("prompt_ms") is not None else None
                s_dlen = float(s["draft_len"]) if s.get("draft_len") is not None else None
                s_doff = int(s.get("drafts_offered") or 0)
                s_dacc = int(s.get("drafts_accepted") or 0)

                slot_cap_sum += n_ctx
                if is_proc:
                    slot_running += 1
                    active_kv += min(n_ctx, max(0, ctx_used))
                    s_pf_rate: float | None = None
                    if s_pms and s_pms > 0 and pt > reused:
                        pf_rate = _safe_prompt_tps(pt - reused, s_pms / 1000.0)
                        if pf_rate is not None:
                            slot_prefill_tps = max(slot_prefill_tps, pf_rate)
                            s_pf_rate = pf_rate
                    if st_str in ("decode", "decoding", "generating") or gen > 0:
                        slot_decoding = True
                        if s_tps > 0:
                            slot_decode_tps += s_tps
                    else:
                        slot_prefilling = True
                        if pt > 0:
                            slot_prefill_done_sum += pf_done
                            slot_prefill_total_sum += pt
                            slot_prefill_prog = min(1.0, slot_prefill_done_sum / slot_prefill_total_sum)
                            prefill_slot_indices.append((len(seqs), pf_done, pt, s_pf_rate))
                    if s_dlen and s_dlen > 0:
                        live_draft_lens.append(s_dlen)
                    if s_doff > 0:
                        live_slot_doff += s_doff
                        live_slot_dacc += s_dacc
                else:
                    cache_kv += min(n_ctx, max(0, ctx_used))

                ap = s.get("accept_pos")
                if isinstance(ap, list) and ap and not new_per_pos:
                    new_per_pos = [
                        round(float(x) * 100.0 if float(x) <= 1.0 else float(x), 1)
                        for x in ap[:16]
                        if isinstance(x, (int, float))
                    ]
                ah = s.get("accept_hist")
                if isinstance(ah, list) and ah and not new_accept_hist:
                    new_accept_hist = [round(float(x), 2) for x in ah[-60:] if isinstance(x, (int, float))]

                seqs.append({
                    "id": sid,
                    "rid": f"Slot {sid + 1}",
                    "role": "agent",
                    "state": "running" if is_proc else ("warm" if ctx_used > 0 else "idle"),
                    "phase": st_str if is_proc else ("cached" if ctx_used > 0 else "idle"),
                    "n_ctx": n_ctx,
                    "n_past": ctx_used,
                    "ctx_used": ctx_used,
                    "prompt": pt,
                    "cached": reused,
                    "fed": pf_done,
                    "out": gen,
                    "max_new": max_new,
                    "tok_s": _r(s_tps, 1) if s_tps > 0 else None,
                    "ttft_s": _r(s_ttft, 2),
                    "draft_len": _r(s_dlen, 2),
                    "accept_pct": _r(100.0 * s_dacc / s_doff, 1) if s_doff > 0 else None,
                })

        running = max(running, slot_running)

        # KV pool capacity & usage
        if slot_cap_sum > 0:
            kv_cap = min(slot_cap_sum, max_ctx) if max_ctx > 0 else slot_cap_sum
            active_kv = min(active_kv, kv_cap)
            cache_kv = min(cache_kv, max(0, kv_cap - active_kv))
            kv_used = active_kv + cache_kv
        else:
            kv_cap = max_ctx
            kv_used = int(
                _num(samples, "basalt_kv_used_tokens")
                or (status_data.get("kv_used_tokens") if isinstance(status_data, dict) else 0)
                or 0
            )
            active_kv = kv_used if running > 0 else 0
            cache_kv = 0 if running > 0 else kv_used

        kv_pct = (100.0 * kv_used / kv_cap) if kv_cap > 0 else 0.0
        kv_active_pct = (100.0 * active_kv / kv_cap) if kv_cap > 0 else 0.0
        kv_cache_pct = (100.0 * cache_kv / kv_cap) if kv_cap > 0 else 0.0

        # Live ZERO-SPIKE decode & prefill speeds (never from counter deltas!)
        prom_decode_gauge = _num(samples, "basalt_decode_tokens_per_second")
        prom_prefill_gauge = _num(samples, "basalt_prefill_tokens_per_second")
        jlive_tps = float(jlive.get("tok_s") or 0.0)
        jlive_pf = float(jlive.get("prefill_tok_s_mean") or 0.0)
        jlive_state = str(jlive.get("state") or "")
        jlive_phase = str(jlive.get("phase") or "")

        if running > 0:
            live_gen = slot_decode_tps or jlive_tps or prom_decode_gauge
            if slot_decoding or jlive_state == "generating" or live_gen > 0:
                activity = "decode"
                live_prompt = 0.0
            else:
                activity = "prefill"
                live_gen = 0.0
                live_prompt = prom_prefill_gauge or slot_prefill_tps or jlive_pf
        else:
            activity = "idle"
            live_gen = 0.0
            live_prompt = 0.0

        if prefill_slot_indices:
            fallback_pf_tps = prom_prefill_gauge or slot_prefill_tps or jlive_pf
            for seq_idx, s_done, s_pt, s_pf_rate in prefill_slot_indices:
                rate_use = s_pf_rate or fallback_pf_tps
                seqs[seq_idx]["prefill_progress"] = _r(min(1.0, s_done / s_pt), 3)
                seqs[seq_idx]["prefill_done"] = int(s_done)
                seqs[seq_idx]["prefill_total"] = int(s_pt)
                seqs[seq_idx]["prefill_total_approx"] = False
                seqs[seq_idx]["prefill_tps"] = _r(rate_use, 1) if rate_use and rate_use > 0 else None
                seqs[seq_idx]["prefill_eta_s"] = _estimate_prefill_eta(s_done, s_pt, rate_use)

        # Session averages & latencies from exact server totals + histograms
        prompt_s = _num(samples, "basalt_prompt_seconds_total") or (float(jtotals.get("prompt_ms") or 0) / 1000.0)
        decode_s = _num(samples, "basalt_decode_seconds_total") or (float(jtotals.get("decode_ms") or 0) / 1000.0)
        avg_gen_tps = _r(_safe_decode_tps(gen_total, decode_s), 1)
        avg_prompt_tps = _r(_safe_prompt_tps(new_prompt_total, prompt_s), 1) or _r(
            _clamp_tps(jlive_pf, MAX_PROMPT_TPS), 1
        )

        ttft_sum = _num(samples, "basalt_time_to_first_token_seconds_sum")
        ttft_cnt = _num(samples, "basalt_time_to_first_token_seconds_count")
        ttft_avg = _r(ttft_sum / ttft_cnt, 2) if ttft_cnt > 0 else None
        ttft_p50 = _r(histogram_quantile(samples, "basalt_time_to_first_token_seconds_bucket", 0.50), 2)
        ttft_p95 = _r(histogram_quantile(samples, "basalt_time_to_first_token_seconds_bucket", 0.95), 2)

        e2e_sum = _num(samples, "basalt_request_duration_seconds_sum")
        e2e_cnt = _num(samples, "basalt_request_duration_seconds_count")
        e2e_avg = _r(e2e_sum / e2e_cnt, 2) if e2e_cnt > 0 else None
        e2e_p50 = _r(histogram_quantile(samples, "basalt_request_duration_seconds_bucket", 0.50), 2)
        e2e_p95 = _r(histogram_quantile(samples, "basalt_request_duration_seconds_bucket", 0.95), 2)

        tpot_sum = _num(samples, "basalt_time_per_output_token_seconds_sum")
        tpot_cnt = _num(samples, "basalt_time_per_output_token_seconds_count")
        tpot_avg_ms = _r((tpot_sum / tpot_cnt) * 1000.0, 2) if tpot_cnt > 0 else (
            _r(1000.0 / avg_gen_tps, 2) if avg_gen_tps and avg_gen_tps > 0 else None
        )

        prefix_hit_pct = _r(100.0 * cached_total / prefix_queries, 1) if prefix_queries > 0 else None
        cache_saved_s = _r(cached_total / avg_prompt_tps, 1) if cached_total > 0 and avg_prompt_tps and avg_prompt_tps > 0 else None

        decode_busy_s = _r(
            _num(samples, "basalt_engine_decode_busy_seconds_total") or float(jgaps.get("decode_busy_s") or 0),
            1,
        )
        gap_last = _total(samples, "basalt_decode_gap_last_ms")
        if gap_last is None and isinstance(jgaps.get("slots"), dict) and jgaps["slots"]:
            vals = [float(v) for v in jgaps["slots"].values() if isinstance(v, (int, float))]
            gap_last = max(vals) if vals else None
        gaps_over_bar = int(_num(samples, "basalt_decode_gaps_over_bar_total"))
        preemptions = int(eng_meta.get("preemptions") or 0)

        best_dec = float((jbest.get("decode") or {}).get("tok_s") or 0.0) if isinstance(jbest.get("decode"), dict) else 0.0
        best_pf = float((jbest.get("prefill") or {}).get("tok_s") or 0.0) if isinstance(jbest.get("prefill"), dict) else 0.0

        if drafted <= 0 and live_slot_doff > 0:
            drafted = float(live_slot_doff)
            accepted = float(live_slot_dacc)
        accept_pct = round(100.0 * accepted / drafted, 1) if drafted > 0 else 0.0
        live_accept_pct = (
            accept_pct
            if drafted > 0
            else (round(sum(new_per_pos) / len(new_per_pos), 1) if new_per_pos else 0.0)
        )
        hw_ext = self._build_hw_ext(gpu, host, jhw, jhw_static)

        with self._lock:
            self._engine = "Basalt"
            if (
                (self._basalt_prev_reqs is not None and reqs_count < self._basalt_prev_reqs)
                or (self._basalt_prev_gen is not None and gen_total < self._basalt_prev_gen)
            ):
                self._basalt_req_ids.clear()
                self._basalt_mark = None
                self._totals["peak_gen_tps"] = 0.0
                self._totals["peak_prompt_tps"] = 0.0
            self._basalt_prev_reqs = float(reqs_count)
            self._basalt_prev_gen = float(gen_total)
            self._set_activity_locked(activity, now)
            self._seqs = seqs
            if new_per_pos:
                self._per_pos = new_per_pos
            if new_accept_hist:
                self._accept_hist = new_accept_hist

            # Merge completed Basalt requests from JSON /metrics (oldest->newest so newest ends up on top)
            if jreqs:
                for raw in reversed(jreqs):
                    if not isinstance(raw, dict):
                        continue
                    rid = str(raw.get("id") or "")
                    if rid and rid in self._basalt_req_ids:
                        continue
                    if rid:
                        self._basalt_req_ids.add(rid)
                    pt = int(raw.get("prompt_tokens") or 0)
                    reused = int(raw.get("reused") or 0)
                    new_pt = max(0, pt - reused)
                    out_tok = int(raw.get("output_tokens") or 0)
                    p_ms = float(raw.get("prompt_ms") or 0.0)
                    pf_tps = _r(_safe_prompt_tps(new_pt, p_ms / 1000.0), 0)
                    dec_tps = (
                        _r(_clamp_tps(float(raw["decode_tok_s"]), MAX_DECODE_TPS), 1)
                        if raw.get("decode_tok_s") is not None else None
                    )
                    d_off = int(raw.get("drafts_offered") or 0)
                    d_acc = int(raw.get("drafts_accepted") or 0)
                    d_len = _r(float(raw["draft_len"]), 2) if raw.get("draft_len") is not None else None
                    self._requests.append({
                        "id": rid,
                        "t": _fmt_time(raw.get("time")),
                        "slot": int(raw.get("slot") or 0),
                        "prompt_tokens": pt,
                        "cached_tokens": reused,
                        "new_prompt_tokens": new_pt,
                        "cache_hit_pct": _r(100.0 * reused / pt, 1) if pt > 0 else None,
                        "prompt_tps": pf_tps,
                        "ttft_s": _r(raw.get("ttft_s"), 2),
                        "gen_tokens": out_tok,
                        "gen_tps": dec_tps,
                        "tpot_ms": _r(1000.0 / dec_tps, 2) if dec_tps and dec_tps > 0 else None,
                        "duration_s": _r(raw.get("duration_s"), 2),
                        "drafted": d_off,
                        "accepted": d_acc,
                        "accept_pct": _r(100.0 * d_acc / d_off, 1) if d_off > 0 else None,
                        "draft_len": d_len,
                        "finish": str(raw.get("finish") or "stop"),
                    })
            elif reqs_count > 0:
                # Fallback if only Prometheus /metrics was supplied
                snap_cur = {
                    "requests": reqs_count,
                    "prompt_tokens": prompt_total,
                    "cached_tokens": cached_total,
                    "gen_tokens": gen_total,
                    "prompt_s": prompt_s,
                    "decode_s": decode_s,
                    "ttft_sum": ttft_sum,
                    "ttft_cnt": ttft_cnt,
                    "e2e_sum": e2e_sum,
                    "e2e_cnt": e2e_cnt,
                    "drafted": drafted,
                    "accepted": accepted,
                }
                if self._basalt_mark is not None and reqs_count > self._basalt_mark["requests"]:
                    m0 = self._basalt_mark
                    cnt = max(1, reqs_count - m0["requests"])
                    d_pt = max(0, int(round(prompt_total - m0["prompt_tokens"])))
                    d_cached = max(0, int(round(cached_total - m0["cached_tokens"])))
                    d_new = max(0, d_pt - d_cached)
                    d_out = max(0, int(round(gen_total - m0["gen_tokens"])))
                    d_ps = max(0.0, prompt_s - m0["prompt_s"])
                    d_ds = max(0.0, decode_s - m0["decode_s"])
                    d_ttft = (ttft_sum - m0["ttft_sum"]) / max(1.0, ttft_cnt - m0["ttft_cnt"]) if ttft_cnt > m0["ttft_cnt"] else None
                    d_e2e = (e2e_sum - m0["e2e_sum"]) / max(1.0, e2e_cnt - m0["e2e_cnt"]) if e2e_cnt > m0["e2e_cnt"] else None
                    d_off = max(0, int(round(drafted - m0["drafted"])))
                    d_acc = max(0, int(round(accepted - m0["accepted"])))
                    dec_tps = _r(_safe_decode_tps(d_out, d_ds), 1)
                    self._requests.append({
                        "id": f"r_{reqs_count:04d}",
                        "t": _fmt_time(now),
                        "slot": 0,
                        "prompt_tokens": d_pt,
                        "cached_tokens": d_cached,
                        "new_prompt_tokens": d_new,
                        "cache_hit_pct": _r(100.0 * d_cached / d_pt, 1) if d_pt > 0 else None,
                        "prompt_tps": _r(_safe_prompt_tps(d_new, d_ps), 0),
                        "ttft_s": _r(d_ttft, 2),
                        "gen_tokens": d_out,
                        "gen_tps": dec_tps,
                        "tpot_ms": _r(1000.0 / dec_tps, 2) if dec_tps and dec_tps > 0 else None,
                        "duration_s": _r(d_e2e, 2),
                        "drafted": d_off,
                        "accepted": d_acc,
                        "accept_pct": _r(100.0 * d_acc / d_off, 1) if d_off > 0 else None,
                        "draft_len": None,
                        "finish": f"{cnt} reqs" if cnt > 1 else "stop",
                    })
                self._basalt_mark = snap_cur

            # Mean tokens/step (real draft_len, or exact 1 + accepted / pos1_offered from live Prometheus counters)
            recent_dlens = [r["draft_len"] for r in self._requests if r.get("draft_len")]
            pos1_off = pos_offered_map.get("1", 0.0)
            pos_mean_accept = round(1.0 + pos_accepted / pos1_off, 2) if pos1_off > 0 else 0.0
            per_pos_mean_accept = (
                round(1.0 + sum(p / 100.0 for p in new_per_pos), 2)
                if new_per_pos
                else 0.0
            )
            live_mean_accept = (
                round(sum(live_draft_lens) / len(live_draft_lens), 2)
                if live_draft_lens
                else (
                    pos_mean_accept
                    if pos_mean_accept > 0
                    else (
                        per_pos_mean_accept
                        if per_pos_mean_accept > 0
                        else (round(sum(recent_dlens[-12:]) / len(recent_dlens[-12:]), 2) if recent_dlens else 0.0)
                    )
                )
            )
            sess_mean_accept = (
                round(sum(recent_dlens) / len(recent_dlens), 2)
                if recent_dlens
                else (live_mean_accept if live_mean_accept > 0 else None)
            )

            # Real peak decode/prefill (never counter-dump spikes)
            req_dec_peaks = [float(r["gen_tps"]) for r in self._requests if r.get("gen_tps")]
            req_pf_peaks = [float(r["prompt_tps"]) for r in self._requests if r.get("prompt_tps")]
            peak_gen = max(
                float(self._totals.get("peak_gen_tps") or 0.0),
                best_dec,
                live_gen,
                max(req_dec_peaks, default=0.0),
            )
            peak_pf = max(
                float(self._totals.get("peak_prompt_tps") or 0.0),
                best_pf,
                live_prompt,
                max(req_pf_peaks, default=0.0),
            )
            last_req = self._requests[-1] if self._requests else None
            last_gen = float(last_req["gen_tps"]) if (last_req and last_req.get("gen_tps")) else (
                live_gen if live_gen > 0 else float(self._totals.get("last_gen_tps") or 0.0)
            )
            last_pf = float(last_req["prompt_tps"]) if (last_req and last_req.get("prompt_tps")) else (
                live_prompt if live_prompt > 0 else float(self._totals.get("last_prompt_tps") or 0.0)
            )

            self._live = {
                "gen_tps": round(live_gen, 1),
                "prompt_tps": round(live_prompt, 1),
                "running": running,
                "waiting": waiting,
                "activity": activity,
                "activity_seconds": round(now - self._activity_since, 1),
                "phase": jlive_phase if running > 0 else "",
                "prefill_progress": _r(slot_prefill_prog, 3) if slot_prefilling else None,
                "prefill_done": int(slot_prefill_done_sum) if (slot_prefilling and slot_prefill_total_sum > 0) else None,
                "prefill_total": int(slot_prefill_total_sum) if (slot_prefilling and slot_prefill_total_sum > 0) else None,
                "prefill_total_approx": False,
                "prefill_eta_s": _estimate_prefill_eta(
                    slot_prefill_done_sum, slot_prefill_total_sum, live_prompt or prom_prefill_gauge or jlive_pf
                ) if (slot_prefilling and slot_prefill_total_sum > 0) else None,
                "prefill_elapsed_s": round(now - self._activity_since, 1) if activity == "prefill" else None,
                "kv_pct": round(kv_pct, 1),
                "kv_active_pct": round(kv_active_pct, 1),
                "kv_cache_pct": round(kv_cache_pct, 1),
                "kv_tokens": int(kv_used),
                "kv_active_tokens": int(active_kv),
                "kv_cache_tokens": int(cache_kv),
                "kv_capacity": int(kv_cap),
                "accept_pct": live_accept_pct,
                "mean_accept": live_mean_accept,
                "t": round(now, 3),
            }
            self._totals = {
                "gen_tokens": int(round(gen_total)),
                "prompt_tokens": int(round(prompt_total)),
                "new_prompt_tokens": int(round(new_prompt_total)),
                "cached_tokens": int(round(cached_total)),
                "prefix_hit_rate_pct": prefix_hit_pct,
                "cache_saved_s": cache_saved_s,
                "requests": int(reqs_count),
                "finish_reasons": finish_map,
                "preemptions": preemptions,
                "drafts": 0,
                "drafted": int(round(drafted)),
                "accepted": int(round(accepted)),
                "accept_pct": accept_pct,
                "mean_accept": sess_mean_accept,
                "avg_gen_tps": avg_gen_tps,
                "avg_prompt_tps": avg_prompt_tps,
                "peak_gen_tps": round(peak_gen, 1),
                "peak_prompt_tps": round(peak_pf, 1),
                "last_gen_tps": round(last_gen, 1),
                "last_prompt_tps": round(last_pf, 1),
                "avg_prompt_tokens": round(prompt_total / reqs_count) if reqs_count > 0 else None,
                "avg_gen_tokens": round(gen_total / reqs_count) if reqs_count > 0 else None,
                "ttft_avg_s": ttft_avg,
                "ttft_p50_s": ttft_p50,
                "ttft_p95_s": ttft_p95,
                "e2e_avg_s": e2e_avg,
                "e2e_p50_s": e2e_p50,
                "e2e_p95_s": e2e_p95,
                "tpot_avg_ms": tpot_avg_ms,
                "decode_busy_s": decode_busy_s if decode_busy_s and decode_busy_s > 0 else None,
                "decode_gap_last_ms": _r(gap_last, 1),
                "decode_gaps_over_bar": gaps_over_bar,
            }
            raw_kv = str(eng_meta.get("kv") or "").strip()
            kv_dtype = raw_kv.upper() if raw_kv else ""
            hw_gpus = jhw.get("gpus") if isinstance(jhw, dict) and isinstance(jhw.get("gpus"), list) else []
            hw_exp_mib = sum(
                int((g.get("vram_parts") or {}).get("experts") or 0)
                for g in hw_gpus
                if isinstance(g, dict) and isinstance(g.get("vram_parts"), dict)
            ) >> 20
            hw_ram_mib = (
                int((jhw.get("ram_parts") or {}).get("experts") or 0) >> 20
                if isinstance(jhw, dict) and isinstance(jhw.get("ram_parts"), dict)
                else 0
            )
            spill_meta = eng_meta.get("spill") if isinstance(eng_meta.get("spill"), dict) else {}
            exp_total = int(
                eng_meta.get("expert_total")
                or eng_meta.get("spill_total")
                or spill_meta.get("total")
                or 0
            )
            self._kv_pool = {
                "used": int(kv_used),
                "active_tokens": int(active_kv),
                "cache_tokens": int(cache_kv),
                "free_tokens": max(0, int(kv_cap) - int(kv_used)),
                "total": int(kv_cap),
                "pct": round(kv_pct, 1),
                "active_pct": round(kv_active_pct, 1),
                "cache_pct": round(kv_cache_pct, 1),
                "checkpoints": None,
                "evicted": None,
                "kv_dtype": kv_dtype,
            }
            if eng_meta or hw_exp_mib or hw_ram_mib:
                self._engine_info = {
                    "engine": "Basalt",
                    "version": str(eng_meta.get("version") or "0.8.0"),
                    "kv_dtype": kv_dtype,
                    "mtp_max": int(eng_meta.get("mtp_max") or eng_meta.get("spec") or 0),
                    "batch_slots": int(eng_meta.get("batch_slots") or 1),
                    "expert_slots": int(eng_meta.get("expert_slots") or 0),
                    "expert_total": exp_total,
                    "expert_cache_mib": int(eng_meta.get("expert_cache_mib") or hw_exp_mib or 0),
                    "ram_experts_mib": int(eng_meta.get("ram_experts_mib") or eng_meta.get("arena_mib") or hw_ram_mib or 0),
                    "pool_workers": int(eng_meta.get("pool_workers") or 0),
                    "vram_free_mib": int(eng_meta.get("vram_free_mib") or 0),
                }
            self._hardware_ext = hw_ext
            self._append_history_locked(
                now,
                gen_tps=live_gen,
                prompt_tps=live_prompt,
                kv_pct=kv_pct,
                kv_active_pct=kv_active_pct,
                kv_cache_pct=kv_cache_pct,
                running=running,
                waiting=waiting,
                draft_len=live_mean_accept if running > 0 and live_mean_accept > 0 else None,
                gpu=gpu,
                hw_ext=hw_ext,
            )

    # =========================================================================
    # STRATA 0.2.33 (AMD HIP / CUDA QWEN4) INGESTION
    # =========================================================================

    def ingest_strata(
        self,
        prom_text: str,
        slots_data: list | dict | None = None,
        *,
        json_metrics: dict | None = None,
        gpu: dict | None = None,
        host: dict | None = None,
        now: float | None = None,
    ) -> None:
        """Ingest Strata `/metrics` (JSON), `/metrics?format=prometheus` (vllm:* + strata:*), and `/slots`."""
        now = time.time() if now is None else now
        samples = parse_prometheus_samples(prom_text)
        jm = json_metrics if isinstance(json_metrics, dict) else {}
        eng_meta = jm.get("engine") if isinstance(jm.get("engine"), dict) else {}
        jlive = jm.get("live") if isinstance(jm.get("live"), dict) else {}
        jtotals = jm.get("totals") if isinstance(jm.get("totals"), dict) else {}
        jbest = jm.get("best") if isinstance(jm.get("best"), dict) else {}
        jhw = jm.get("hardware") if isinstance(jm.get("hardware"), dict) else None
        jhw_static = jm.get("hardware_static") if isinstance(jm.get("hardware_static"), dict) else None
        jreqs = jm.get("requests") if isinstance(jm.get("requests"), list) else []

        gen_total = max(
            _num(samples, "vllm:generation_tokens_total"),
            to_float(jtotals.get("output_tokens") or jtotals.get("written") or 0),
        )
        prompt_total = max(
            _num(samples, "vllm:prompt_tokens_total"),
            to_float(jtotals.get("prompt_tokens") or jtotals.get("prompt") or 0),
        )
        cached_total = max(
            _num(samples, "vllm:prefix_cache_hits_total"),
            to_float(jtotals.get("reused") or 0),
        )
        prefix_queries = _num(samples, "vllm:prefix_cache_queries_total") or prompt_total
        new_prompt_total = max(0.0, prompt_total - cached_total)

        drafted = max(
            _num(samples, "vllm:spec_decode_num_draft_tokens_total"),
            to_float(jtotals.get("drafts_offered") or 0),
        )
        accepted = max(
            _num(samples, "vllm:spec_decode_num_accepted_tokens_total"),
            to_float(jtotals.get("drafts_accepted") or 0),
        )
        reqs_count = max(
            to_int(_num(samples, "vllm:request_success_total")),
            to_int(jtotals.get("requests") or 0),
        )

        jlive_state = strata_live_state(jlive)
        jlive_phase = str(jlive.get("phase") or "")
        running = to_int(_num(samples, "vllm:num_requests_running"))
        waiting = to_int(_num(samples, "vllm:num_requests_waiting"))
        if jlive.get("running") is not None:
            running = max(running, to_int(jlive.get("running") or 0))
        if jlive_state in ("reading", "generating"):
            running = max(running, 1)
        waiting = max(waiting, to_int(jlive.get("queued") or 0) + to_int(jlive.get("waiting") or 0))

        # Strata parallel mode may place per-slot dicts inside live.slots (list) or /slots (list)
        raw_slots = merge_strata_slots(slots_data, jlive.get("slots"))
        if isinstance(jlive.get("slots"), dict):
            running = max(running, to_int(jlive["slots"].get("active") or 0))
            waiting = max(waiting, to_int(jlive["slots"].get("queue_depth") or 0))

        max_ctx = (
            to_int(eng_meta.get("max_context"))
            or to_int(_num(samples, "strata:engine_max_context"))
            or 131_072
        )

        seqs: list[dict] = []
        active_kv = 0
        cache_kv = 0
        slot_cap_sum = 0
        slot_decode_tps = 0.0
        slot_prefill_tps = 0.0
        live_draft_lens: list[float] = []
        live_slot_doff = 0
        live_slot_dacc = 0
        new_per_pos: list[float] = []
        new_accept_hist: list[float] = []
        slot_running = 0
        slot_decoding = False
        slot_prefilling = False
        slot_prefill_prog: float | None = None
        slot_prefill_done_sum = 0
        slot_prefill_total_sum = 0
        prefill_slot_indices: list[tuple[int, int, int, float | None]] = []

        for idx, s in enumerate(raw_slots):
            if not isinstance(s, dict):
                continue
            sid = to_int(s.get("id", s.get("slot", idx)), idx)
            raw_st = str(s.get("state") or "").lower()
            is_proc = bool(
                s.get("is_processing")
                or s.get("active")
                or raw_st in ("busy", "reading", "prefill", "prefilling", "decode", "decoding", "generating")
            )
            st_str = raw_st or ("generating" if is_proc else "idle")
            n_ctx = to_int(s.get("n_ctx")) or max_ctx
            pt = to_int(s.get("prompt_tokens") or s.get("n_prompt_tokens") or 0)
            reused = to_int(s.get("reused") or 0)
            pf_done = to_int(s.get("prompt_read") or s.get("prefill_done") or 0)
            gen = to_int(s.get("generated") or 0)
            # An idle slot still holds its last prompt in KV (held_tokens / n_prompt_tokens): that is the warm cache.
            ctx_used = to_int(
                s.get("ctx_used") or s.get("n_past") or s.get("tokens") or s.get("held_tokens")
                or (pt + gen if is_proc else pt)
            )
            s_tps = to_float(s.get("tok_s") or 0.0)
            s_dlen = to_float(s["draft_len"]) if s.get("draft_len") is not None else None
            s_doff = to_int(s.get("drafts_offered") or 0)
            s_dacc = to_int(s.get("drafts_accepted") or 0)

            slot_cap_sum += n_ctx
            if is_proc:
                slot_running += 1
                active_kv += min(n_ctx, max(0, ctx_used))
                if st_str in ("decode", "decoding", "generating") or gen > 0:
                    slot_decoding = True
                    if s_tps > 0:
                        slot_decode_tps += s_tps
                else:
                    slot_prefilling = True
                    rate = to_float(s.get("prefill_tok_s") or s.get("prefill_tok_s_mean") or s_tps)
                    slot_prefill_tps += max(0.0, rate)
                    has_pf_done = (pf_done > 0) or (s.get("prompt_read") is not None) or (s.get("prefill_done") is not None)
                    if pt > 0 and has_pf_done:
                        slot_prefill_done_sum += pf_done
                        slot_prefill_total_sum += pt
                        slot_prefill_prog = min(1.0, slot_prefill_done_sum / slot_prefill_total_sum)
                        prefill_slot_indices.append((len(seqs), pf_done, pt, rate))
                if s_dlen and s_dlen > 0:
                    live_draft_lens.append(s_dlen)
                if s_doff > 0:
                    live_slot_doff += s_doff
                    live_slot_dacc += s_dacc
            else:
                cache_kv += min(n_ctx, max(0, ctx_used))

            ap = s.get("accept_pos")
            if isinstance(ap, list) and ap and not new_per_pos:
                new_per_pos = [
                    round(to_float(x) * 100.0 if to_float(x) <= 1.0 else to_float(x), 1)
                    for x in ap[:16]
                    if isinstance(x, (int, float))
                ]
            ah = s.get("accept_hist")
            if isinstance(ah, list) and ah and not new_accept_hist:
                new_accept_hist = [round(to_float(x), 2) for x in ah[-60:] if isinstance(x, (int, float))]

            seqs.append({
                "id": sid,
                "rid": f"Slot {sid + 1}",
                "role": "agent",
                "state": "running" if is_proc else ("warm" if ctx_used > 0 else "idle"),
                "phase": st_str if is_proc else ("cached" if ctx_used > 0 else "idle"),
                "n_ctx": n_ctx,
                "n_past": ctx_used,
                "ctx_used": ctx_used,
                "prompt": pt,
                "cached": reused,
                "fed": pf_done,
                "out": gen,
                "max_new": to_int(s.get("max_tokens") or 0),
                "tok_s": _r(s_tps, 1) if s_tps > 0 else None,
                "ttft_s": _r(to_float(s["ttft_s"]), 2) if s.get("ttft_s") is not None else None,
                "draft_len": _r(s_dlen, 2),
                "accept_pct": _r(100.0 * s_dacc / s_doff, 1) if s_doff > 0 else None,
            })

        running = max(running, slot_running)

        if slot_prefill_prog is None and jlive_state == "reading":
            lpt = to_int(jlive.get("prompt_tokens") or _num(samples, "strata:live_prompt_tokens"))
            lpr = to_int(jlive.get("prompt_read") or _num(samples, "strata:live_prompt_read"))
            if lpt > 0 and lpr >= 0:
                slot_prefilling = True
                slot_prefill_done_sum = lpr
                slot_prefill_total_sum = lpt
                slot_prefill_prog = min(1.0, lpr / lpt)

        # KV pool usage
        if slot_cap_sum > 0:
            kv_cap = min(slot_cap_sum, max_ctx) if max_ctx > 0 else slot_cap_sum
            active_kv = min(active_kv, kv_cap)
            cache_kv = min(cache_kv, max(0, kv_cap - active_kv))
            kv_used = active_kv + cache_kv
        else:
            kv_cap = max_ctx
            live_used = to_int(jlive.get("prompt_tokens") or 0) + to_int(jlive.get("generated") or 0) if running > 0 else 0
            prom_kv_ratio = _total(samples, "vllm:kv_cache_usage_perc")
            if live_used > 0:
                kv_used = min(kv_cap, live_used) if kv_cap > 0 else live_used
            elif prom_kv_ratio is not None and kv_cap > 0:
                kv_used = to_int(round(max(0.0, min(1.0, prom_kv_ratio)) * kv_cap))
            else:
                kv_used = 0
            active_kv = kv_used if running > 0 else 0
            cache_kv = 0 if running > 0 else kv_used

        kv_pct = (100.0 * kv_used / kv_cap) if kv_cap > 0 else 0.0
        kv_active_pct = (100.0 * active_kv / kv_cap) if kv_cap > 0 else 0.0
        kv_cache_pct = (100.0 * cache_kv / kv_cap) if kv_cap > 0 else 0.0

        # Live zero-spike decode / prefill speed
        jlive_tps = to_float(jlive.get("tok_s") or 0.0) or _num(samples, "strata:live_tok_s")
        jlive_pf = to_float(jlive.get("prefill_tok_s") or jlive.get("prefill_tok_s_mean") or 0.0) or _num(samples, "strata:live_prefill_tok_s_mean")

        if running > 0:
            live_gen = slot_decode_tps or jlive_tps
            if jlive_state == "generating" or slot_decoding or (not slot_prefilling and jlive_state != "reading" and live_gen > 0):
                activity = "decode"
                live_prompt = 0.0
            else:
                activity = "prefill"
                live_gen = 0.0
                live_prompt = slot_prefill_tps or jlive_pf
        else:
            activity = "idle"
            live_gen = 0.0
            live_prompt = 0.0

        if activity == "prefill" and not live_prompt and slot_prefill_total_sum:
            # Compact can report progress before publishing a mean rate.
            with self._lock:
                prev = self._live
                elapsed = now - (prev.get("t") or 0)
                if (prev.get("activity") == "prefill" and prev.get("prefill_total") == slot_prefill_total_sum
                        and 0.1 <= elapsed <= 10 and prev.get("prefill_done") is not None):
                    live_prompt = max(0, slot_prefill_done_sum - prev["prefill_done"]) / elapsed

        if prefill_slot_indices:
            for seq_idx, s_done, s_pt, rate in prefill_slot_indices:
                strata_pf_rate = rate or live_prompt or jlive_pf
                seqs[seq_idx]["prefill_progress"] = _r(min(1.0, s_done / s_pt), 3)
                seqs[seq_idx]["prefill_done"] = int(s_done)
                seqs[seq_idx]["prefill_total"] = int(s_pt)
                seqs[seq_idx]["prefill_total_approx"] = False
                seqs[seq_idx]["prefill_tps"] = _r(strata_pf_rate, 1) if strata_pf_rate and strata_pf_rate > 0 else None
                seqs[seq_idx]["prefill_eta_s"] = _estimate_prefill_eta(s_done, s_pt, strata_pf_rate)

        prompt_s = _num(samples, "strata:totals_prompt_seconds_total") or (to_float(jtotals.get("prompt_ms") or 0) / 1000.0)
        decode_s = _num(samples, "strata:totals_decode_seconds_total") or (to_float(jtotals.get("decode_ms") or 0) / 1000.0)
        avg_gen_tps = _r(_safe_decode_tps(gen_total, decode_s), 1)
        avg_prompt_tps = _r(_safe_prompt_tps(new_prompt_total, prompt_s), 1) or _r(
            _clamp_tps(jlive_pf, MAX_PROMPT_TPS), 1
        )

        ttft_sum = _num(samples, "vllm:time_to_first_token_seconds_sum")
        ttft_cnt = _num(samples, "vllm:time_to_first_token_seconds_count")
        ttft_avg = _r(ttft_sum / ttft_cnt, 2) if ttft_cnt > 0 else None
        ttft_p50 = _r(histogram_quantile(samples, "vllm:time_to_first_token_seconds_bucket", 0.50), 2)
        ttft_p95 = _r(histogram_quantile(samples, "vllm:time_to_first_token_seconds_bucket", 0.95), 2)

        e2e_sum = _num(samples, "vllm:e2e_request_latency_seconds_sum")
        e2e_cnt = _num(samples, "vllm:e2e_request_latency_seconds_count")
        e2e_avg = _r(e2e_sum / e2e_cnt, 2) if e2e_cnt > 0 else None
        e2e_p50 = _r(histogram_quantile(samples, "vllm:e2e_request_latency_seconds_bucket", 0.50), 2)
        e2e_p95 = _r(histogram_quantile(samples, "vllm:e2e_request_latency_seconds_bucket", 0.95), 2)

        itl_sum = _num(samples, "vllm:inter_token_latency_seconds_sum")
        itl_cnt = _num(samples, "vllm:inter_token_latency_seconds_count")
        tpot_avg_ms = _r((itl_sum / itl_cnt) * 1000.0, 2) if itl_cnt > 0 else (
            _r(1000.0 / avg_gen_tps, 2) if avg_gen_tps and avg_gen_tps > 0 else None
        )

        prefix_hit_pct = _r(100.0 * cached_total / prefix_queries, 1) if prefix_queries > 0 else None
        cache_saved_s = _r(cached_total / avg_prompt_tps, 1) if cached_total > 0 and avg_prompt_tps and avg_prompt_tps > 0 else None
        if drafted <= 0 and live_slot_doff > 0:
            drafted = float(live_slot_doff)
            accepted = float(live_slot_dacc)
        accept_pct = round(100.0 * accepted / drafted, 1) if drafted > 0 else 0.0
        live_accept_pct = (
            accept_pct
            if drafted > 0
            else (round(sum(new_per_pos) / len(new_per_pos), 1) if new_per_pos else 0.0)
        )

        best_dec = to_float((jbest.get("decode") or {}).get("tok_s") or 0.0) if isinstance(jbest.get("decode"), dict) else 0.0
        best_pf = to_float((jbest.get("prefill") or {}).get("tok_s") or 0.0) if isinstance(jbest.get("prefill"), dict) else 0.0
        last_hit_rate = _total(samples, "strata:last_hit_rate")
        if last_hit_rate is None and jreqs and isinstance(jreqs[0], dict) and jreqs[0].get("hit_rate") is not None:
            last_hit_rate = to_float(jreqs[0]["hit_rate"])
        hw_ext = self._build_hw_ext(gpu, host, jhw, jhw_static)

        with self._lock:
            self._engine = "Strata"
            if (
                (self._basalt_prev_reqs is not None and reqs_count < self._basalt_prev_reqs)
                or (self._basalt_prev_gen is not None and gen_total < self._basalt_prev_gen)
            ):
                self._basalt_req_ids.clear()
                self._strata_finish.clear()
                self._basalt_mark = None
                self._totals["peak_gen_tps"] = 0.0
                self._totals["peak_prompt_tps"] = 0.0
            self._basalt_prev_reqs = to_float(reqs_count)
            self._basalt_prev_gen = to_float(gen_total)
            self._set_activity_locked(activity, now)
            self._seqs = seqs
            if new_per_pos:
                self._per_pos = new_per_pos
            if new_accept_hist:
                self._accept_hist = new_accept_hist

            if jreqs:
                for raw in reversed(jreqs):
                    if not isinstance(raw, dict):
                        continue
                    rid = str(raw.get("id") or "")
                    if rid and rid in self._basalt_req_ids:
                        continue
                    if rid:
                        self._basalt_req_ids.add(rid)
                    pt = to_int(raw.get("prompt_tokens") or 0)
                    reused = to_int(raw.get("reused") or 0)
                    new_pt = max(0, pt - reused)
                    out_tok = to_int(raw.get("output_tokens") or 0)
                    p_ms = to_float(raw.get("prompt_ms") or 0.0)
                    pf_tps = _r(_safe_prompt_tps(new_pt, p_ms / 1000.0), 0)
                    ttft = raw.get("ttft_s") if raw.get("ttft_s") is not None else raw.get("first_engine_token_s")
                    d_ms = to_float(raw.get("decode_ms"))
                    dur_s = to_float(raw.get("duration_s"))
                    if raw.get("decode_tok_s") is not None:
                        dec_tps = _r(_clamp_tps(to_float(raw["decode_tok_s"]), MAX_DECODE_TPS), 1)
                    elif out_tok >= 2 and d_ms > 0:
                        dec_tps = _r(_clamp_tps(out_tok / (d_ms / 1000.0), MAX_DECODE_TPS), 1)
                    elif out_tok >= 8 and _opt_float(ttft) is not None and dur_s - to_float(ttft) >= 0.5:
                        # No engine decode timer: wall clock after the first token is the closest honest figure.
                        # Without a TTFT the duration includes prefill, so no rate is derived at all.
                        dec_tps = _r(_clamp_tps((out_tok - 1) / (dur_s - to_float(ttft)), MAX_DECODE_TPS), 1)
                    else:
                        dec_tps = None
                    d_off = to_int(raw.get("drafts_offered") or 0)
                    d_acc = to_int(raw.get("drafts_accepted") or 0)
                    d_len = _r(to_float(raw["draft_len"]), 2) if raw.get("draft_len") is not None else None
                    self._requests.append({
                        "id": rid,
                        "t": _fmt_time(raw.get("time")),
                        "slot": to_int(raw.get("slot") or 0),
                        "prompt_tokens": pt,
                        "cached_tokens": reused,
                        "new_prompt_tokens": new_pt,
                        "cache_hit_pct": _r(100.0 * reused / pt, 1) if pt > 0 else None,
                        "prompt_tps": pf_tps,
                        "ttft_s": _r(ttft, 2),
                        "gen_tokens": out_tok,
                        "gen_tps": dec_tps,
                        "tpot_ms": _r(1000.0 / dec_tps, 2) if dec_tps and dec_tps > 0 else None,
                        "duration_s": _r(raw.get("duration_s"), 2),
                        "drafted": d_off,
                        "accepted": d_acc,
                        "accept_pct": _r(100.0 * d_acc / d_off, 1) if d_off > 0 else None,
                        "draft_len": d_len,
                        "finish": str(raw.get("finish") or "stop"),
                    })
                    if raw.get("finish"):
                        reason = str(raw["finish"])
                        self._strata_finish[reason] = self._strata_finish.get(reason, 0) + 1

            recent_dlens = [r["draft_len"] for r in self._requests if r.get("draft_len")]
            live_mean_accept = (
                round(sum(live_draft_lens) / len(live_draft_lens), 2)
                if live_draft_lens
                else (round(sum(recent_dlens[-12:]) / len(recent_dlens[-12:]), 2) if recent_dlens else 0.0)
            )
            sess_mean_accept = (
                round(sum(recent_dlens) / len(recent_dlens), 2)
                if recent_dlens
                else (live_mean_accept if live_mean_accept > 0 else None)
            )

            if avg_gen_tps is None:
                # Engines without a decode-seconds total: token-weighted mean over the recorded requests.
                timed = [(r["gen_tokens"], r["gen_tps"]) for r in self._requests if r.get("gen_tps") and r.get("gen_tokens")]
                busy_s = sum(tok / tps for tok, tps in timed)
                if busy_s > 0:
                    avg_gen_tps = _r(sum(tok for tok, _ in timed) / busy_s, 1)
                    if tpot_avg_ms is None and avg_gen_tps:
                        tpot_avg_ms = _r(1000.0 / avg_gen_tps, 2)
            # Only reasons the engine reported since its last start; requests it did not describe stay uncounted.
            finish_reasons = dict(self._strata_finish)

            req_dec_peaks = [to_float(r["gen_tps"]) for r in self._requests if r.get("gen_tps")]
            req_pf_peaks = [to_float(r["prompt_tps"]) for r in self._requests if r.get("prompt_tps")]
            last_prom_dec = _num(samples, "strata:last_decode_tok_s")
            peak_gen = max(
                to_float(self._totals.get("peak_gen_tps") or 0.0),
                best_dec,
                live_gen,
                last_prom_dec,
                max(req_dec_peaks, default=0.0),
            )
            peak_pf = max(
                to_float(self._totals.get("peak_prompt_tps") or 0.0),
                best_pf,
                live_prompt,
                max(req_pf_peaks, default=0.0),
            )
            last_req = self._requests[-1] if self._requests else None
            last_gen = to_float(last_req["gen_tps"]) if (last_req and last_req.get("gen_tps")) else (
                live_gen if live_gen > 0 else (last_prom_dec if last_prom_dec > 0 else to_float(self._totals.get("last_gen_tps") or 0.0))
            )
            last_pf = to_float(last_req["prompt_tps"]) if (last_req and last_req.get("prompt_tps")) else (
                live_prompt if live_prompt > 0 else to_float(self._totals.get("last_prompt_tps") or 0.0)
            )

            kv_label = str(eng_meta.get("kv") or eng_meta.get("kv_dtype") or "INT8").upper()
            self._live = {
                "gen_tps": round(live_gen, 1),
                "prompt_tps": round(live_prompt, 1),
                "running": running,
                "waiting": waiting,
                "activity": activity,
                "activity_seconds": round(now - self._activity_since, 1),
                "phase": jlive_phase if running > 0 else "",
                "prefill_progress": _r(slot_prefill_prog, 3) if slot_prefilling else None,
                "prefill_done": int(slot_prefill_done_sum) if (slot_prefilling and slot_prefill_total_sum > 0) else None,
                "prefill_total": int(slot_prefill_total_sum) if (slot_prefilling and slot_prefill_total_sum > 0) else None,
                "prefill_total_approx": False,
                "prefill_eta_s": _estimate_prefill_eta(
                    slot_prefill_done_sum, slot_prefill_total_sum, live_prompt or jlive_pf
                ) if (slot_prefilling and slot_prefill_total_sum > 0) else None,
                "prefill_elapsed_s": round(now - self._activity_since, 1) if activity == "prefill" else None,
                "kv_pct": round(kv_pct, 1),
                "kv_active_pct": round(kv_active_pct, 1),
                "kv_cache_pct": round(kv_cache_pct, 1),
                "kv_tokens": to_int(kv_used),
                "kv_active_tokens": to_int(active_kv),
                "kv_cache_tokens": to_int(cache_kv),
                "kv_capacity": to_int(kv_cap),
                "accept_pct": live_accept_pct,
                "mean_accept": live_mean_accept,
                "t": round(now, 3),
            }
            self._totals = {
                "gen_tokens": to_int(round(gen_total)),
                "prompt_tokens": to_int(round(prompt_total)),
                "new_prompt_tokens": to_int(round(new_prompt_total)),
                "cached_tokens": to_int(round(cached_total)),
                "prefix_hit_rate_pct": prefix_hit_pct,
                "cache_saved_s": cache_saved_s,
                "requests": to_int(reqs_count),
                "finish_reasons": finish_reasons if reqs_count > 0 else {},
                "preemptions": 0,
                "drafts": 0,
                "drafted": to_int(round(drafted)),
                "accepted": to_int(round(accepted)),
                "accept_pct": accept_pct,
                "mean_accept": sess_mean_accept,
                "avg_gen_tps": avg_gen_tps,
                "avg_prompt_tps": avg_prompt_tps,
                "peak_gen_tps": round(peak_gen, 1),
                "peak_prompt_tps": round(peak_pf, 1),
                "last_gen_tps": round(last_gen, 1),
                "last_prompt_tps": round(last_pf, 1),
                "avg_prompt_tokens": round(prompt_total / reqs_count) if reqs_count > 0 else None,
                "avg_gen_tokens": round(gen_total / reqs_count) if reqs_count > 0 else None,
                "ttft_avg_s": ttft_avg,
                "ttft_p50_s": ttft_p50,
                "ttft_p95_s": ttft_p95,
                "e2e_avg_s": e2e_avg,
                "e2e_p50_s": e2e_p50,
                "e2e_p95_s": e2e_p95,
                "tpot_avg_ms": tpot_avg_ms,
                "decode_busy_s": _r(decode_s, 1) if decode_s > 0 else None,
                "decode_gap_last_ms": None,
                "decode_gaps_over_bar": 0,
            }
            self._kv_pool = {
                "used": to_int(kv_used),
                "active_tokens": to_int(active_kv),
                "cache_tokens": to_int(cache_kv),
                "free_tokens": max(0, to_int(kv_cap) - to_int(kv_used)),
                "total": to_int(kv_cap),
                "pct": round(kv_pct, 1),
                "active_pct": round(kv_active_pct, 1),
                "cache_pct": round(kv_cache_pct, 1),
                "checkpoints": None,
                "evicted": None,
                "kv_dtype": kv_label,
            }
            hit_pct = (
                round(last_hit_rate * 100.0, 1)
                if last_hit_rate is not None and last_hit_rate <= 1.0
                else _r(last_hit_rate, 1)
            )
            self._engine_info = {
                "engine": "Strata",
                "version": str(eng_meta.get("version") or "0.2.33"),
                "backend": str(eng_meta.get("backend") or ""),
                "kv_dtype": kv_label,
                # `spec` names the drafting mode on some engines ("mtp"); only a number is a draft depth.
                "mtp_max": to_int(eng_meta.get("mtp_max")) or to_int(eng_meta.get("spec")) or (2 if drafted > 0 else 0),
                "batch_slots": to_int(eng_meta.get("batch_slots")) or to_int(eng_meta.get("parallel")) or max(1, len(seqs)),
                "expert_slots": to_int(eng_meta.get("expert_slots") or 0),
                "expert_total": to_int(eng_meta.get("expert_total") or 0),
                "expert_cache_mib": to_int(eng_meta.get("expert_cache_mib") or 0),
                "ram_experts_mib": to_int(eng_meta.get("ram_experts_mib") or 0),
                "expert_hit_rate_pct": hit_pct,
            }
            self._hardware_ext = hw_ext
            self._append_history_locked(
                now,
                gen_tps=live_gen,
                prompt_tps=live_prompt,
                kv_pct=kv_pct,
                kv_active_pct=kv_active_pct,
                kv_cache_pct=kv_cache_pct,
                running=running,
                waiting=waiting,
                draft_len=live_mean_accept if running > 0 and live_mean_accept > 0 else None,
                gpu=gpu,
                hw_ext=hw_ext,
            )

    # =========================================================================
    # LLAMA.CPP (b13435) INGESTION
    # =========================================================================

    def ingest_llamacpp(
        self,
        prom_text: str,
        slots_data: list | None = None,
        *,
        context_cap: int = 0,
        gpu: dict | None = None,
        host: dict | None = None,
        now: float | None = None,
    ) -> None:
        now = time.time() if now is None else now
        samples = parse_prometheus_samples(prom_text)

        prompt_new = _num(samples, "llamacpp:prompt_tokens_total")
        prompt_cached = _num(samples, "llamacpp:prompt_tokens_cached_total")
        prompt_total = prompt_new + prompt_cached
        prompt_s = _num(samples, "llamacpp:prompt_seconds_total")
        gen_total = _num(samples, "llamacpp:tokens_predicted_total")
        decode_s = _num(samples, "llamacpp:tokens_predicted_seconds_total")
        prompt_gauge = _num(samples, "llamacpp:prompt_tokens_seconds")
        decode_gauge = _num(samples, "llamacpp:predicted_tokens_seconds")

        drafts = _num(samples, "llamacpp:spec_decode_num_drafts_total")
        drafted = _num(
            samples,
            "llamacpp:spec_decode_num_draft_tokens_total",
            "llamacpp:speculative_draft_total",
            "llamacpp:draft_tokens_total",
        )
        accepted = _num(
            samples,
            "llamacpp:spec_decode_num_accepted_tokens_total",
            "llamacpp:speculative_accept_total",
            "llamacpp:draft_tokens_accepted_total",
        )
        per_pos_raw = _by_label(samples, "position", "llamacpp:spec_decode_num_accepted_tokens_per_pos_total")
        per_pos_map: dict[int, float] = {}
        for k, v in per_pos_raw.items():
            try:
                per_pos_map[int(k)] = v
            except ValueError:
                continue
        new_per_pos = _trim_per_pos(per_pos_map, drafts)

        running = int(_num(samples, "llamacpp:requests_processing"))
        waiting = int(_num(samples, "llamacpp:requests_deferred"))
        kv_ratio = _num(samples, "llamacpp:kv_cache_usage_ratio")
        kv_tokens_metric = int(_num(samples, "llamacpp:kv_cache_tokens"))
        n_tokens_max = int(_num(samples, "llamacpp:n_tokens_max"))
        kv_cap = max(n_tokens_max, int(context_cap or 0))

        # Parse live /slots for zero-spike sliding-window tok/s and active/warm KV pool
        seqs: list[dict] = []
        slot_meta: list[tuple[int, int, int | None, int, int, bool, bool]] = []
        slot_processing = 0
        slot_n_decoded = 0
        slot_pt_proc = 0
        active_kv = 0
        cache_kv = 0
        slot_cap_sum = 0
        task_sig_list: list[tuple] = []

        if isinstance(slots_data, list):
            for idx, s in enumerate(slots_data):
                if not isinstance(s, dict):
                    continue
                sid = int(s.get("id", idx))
                is_proc = bool(s.get("is_processing"))
                n_ctx = int(s.get("n_ctx") or context_cap or 0)
                pt_tot = int(s.get("n_prompt_tokens") or 0)
                pt_proc = int(s.get("n_prompt_tokens_processed") or 0)
                pt_cache = int(s.get("n_prompt_tokens_cache") or 0)
                raw_tid = s.get("id_task")
                id_task = int(raw_tid) if isinstance(raw_tid, int) and not isinstance(raw_tid, bool) else None
                next_list = s.get("next_token")
                n_dec = 0
                if isinstance(next_list, list) and next_list and isinstance(next_list[0], dict):
                    n_dec = int(next_list[0].get("n_decoded") or 0)
                n_past = int(s.get("n_past") or 0)
                ctx_used = max(n_past, pt_tot, pt_proc + pt_cache, pt_proc + max(0, n_dec))
                n_predict = int((s.get("params") or {}).get("n_predict") or 0) if isinstance(s.get("params"), dict) else 0
                slot_cap_sum += n_ctx

                if is_proc:
                    slot_processing += 1
                    slot_n_decoded += max(0, n_dec)
                    slot_pt_proc += max(0, pt_proc)
                    active_kv += min(n_ctx, ctx_used) if n_ctx > 0 else ctx_used
                    task_sig_list.append((sid, id_task))
                    phase = "decode" if n_dec > 0 else "prefill"
                else:
                    cache_kv += min(n_ctx, ctx_used) if n_ctx > 0 else ctx_used
                    phase = "cached" if ctx_used > 0 else "idle"

                slot_meta.append((len(seqs), sid, id_task, max(0, pt_proc), max(0, pt_cache), is_proc, n_dec > 0))
                seqs.append({
                    "id": sid,
                    "rid": f"Slot {sid + 1}",
                    "role": "agent",
                    "state": "running" if is_proc else ("warm" if ctx_used > 0 else "idle"),
                    "phase": phase,
                    "n_ctx": n_ctx,
                    "n_past": ctx_used,
                    "ctx_used": ctx_used,
                    "prompt": max(pt_tot, pt_proc + pt_cache),
                    "cached": pt_cache,
                    "fed": pt_proc + pt_cache,
                    "out": max(0, n_dec),
                    "max_new": max(0, n_predict),
                    "spec": bool(s.get("speculative")),
                })

        running = max(running, slot_processing)
        if slot_cap_sum > 0:
            kv_cap = max(kv_cap, slot_cap_sum)
            active_kv = min(active_kv, kv_cap)
            cache_kv = min(cache_kv, max(0, kv_cap - active_kv))
            kv_used = max(kv_tokens_metric, active_kv + cache_kv)
        else:
            kv_used = kv_tokens_metric
            active_kv = kv_used if running > 0 else 0
            cache_kv = 0 if running > 0 else kv_used
        kv_pct = kv_ratio * 100.0 if kv_ratio > 0 else ((100.0 * kv_used / kv_cap) if kv_cap > 0 else 0.0)
        kv_active_pct = (100.0 * active_kv / kv_cap) if kv_cap > 0 else 0.0
        kv_cache_pct = (100.0 * cache_kv / kv_cap) if kv_cap > 0 else 0.0

        cur_snap = {
            "prompt_new": prompt_new,
            "prompt_cached": prompt_cached,
            "prompt_total": prompt_total,
            "prompt_s": prompt_s,
            "gen_total": gen_total,
            "decode_s": decode_s,
            "drafts": drafts,
            "drafted": drafted,
            "accepted": accepted,
        }
        hw_ext = self._build_hw_ext(gpu, host)

        with self._lock:
            self._engine = "llama.cpp"
            prev = self._llama_prev
            if prev is not None and (gen_total < prev["gen_total"] or prompt_new < prev["prompt_new"]):
                prev = None
                self._llama_mark = None
                self._reset_slot_windows_locked()
                self._llama_prefill_log.clear()
                self._was_running = False
                self._saw_live_decode = False
                self._llama_ttft_sum = 0.0
                self._llama_ttft_count = 0
            if prev is None or self._llama_mark is None:
                self._llama_mark = dict(cur_snap)

            # Prune stale log-derived prefill state for idle, decoding, or replaced tasks
            for _seq_idx, sid, id_task, _pt_p, _pt_c, is_proc, is_dec in slot_meta:
                if not is_proc or is_dec:
                    self._llama_prefill_log.pop(sid, None)
                elif id_task is not None:
                    ent = self._llama_prefill_log.get(sid)
                    if ent is not None and ent.get("task_id") is not None and ent["task_id"] != id_task:
                        self._llama_prefill_log.pop(sid, None)

            # Live /slots speeds (zero spikes even when batch duration > SPEED_WINDOW_SECONDS!)
            live_gen: float = 0.0
            live_prompt: float = 0.0
            prefill_progress: float | None = None
            prefill_done: int | None = None
            prefill_total: int | None = None
            prefill_total_approx: bool = False
            prefill_eta_s: float | None = None
            prefill_elapsed_s: float | None = None

            if slot_processing > 0:
                sig = tuple(task_sig_list)
                if sig != self._slot_task_sig:
                    self._reset_slot_windows_locked()
                    self._slot_task_sig = sig
                    self._slot_prefill_start = self._last_t if self._last_t and (now - self._last_t) <= 2.5 else now
                    self._slot_prefill_attached_midway = self._last_t == 0.0 and slot_pt_proc > 0
                if slot_n_decoded > 0:
                    if self._slot_decode_start is None:
                        self._slot_decode_start = self._last_t if self._last_t and (now - self._last_t) <= 2.5 else now
                    self._slot_decode_window.append((now, slot_n_decoded))
                    while len(self._slot_decode_window) > 2 and now - self._slot_decode_window[0][0] > self.SPEED_WINDOW_SECONDS:
                        self._slot_decode_window.popleft()
                    dt = now - self._slot_decode_window[0][0]
                    dn = slot_n_decoded - self._slot_decode_window[0][1]
                    if dt >= 0.4 and dn > 0:
                        live_gen = _clamp_tps(dn / dt, MAX_DECODE_TPS) or 0.0
                    elif self._slot_decode_start is not None and now - self._slot_decode_start >= 0.25:
                        live_gen = _clamp_tps(slot_n_decoded / (now - self._slot_decode_start), MAX_DECODE_TPS) or 0.0
                elif slot_pt_proc > 0:
                    # llama.cpp updates n_prompt_tokens_processed in discrete batches (e.g. +2048 every 15s at
                    # long context). Tracking only change-point transitions measures the true batch duration
                    # instead of dividing a 2048-token jump by the 2-3s polling window (~1000 tok/s fake spikes).
                    if not self._slot_prefill_window:
                        if (
                            self._slot_prefill_start is not None
                            and now - self._slot_prefill_start >= 0.25
                            and not self._slot_prefill_attached_midway
                        ):
                            self._slot_prefill_window.append((self._slot_prefill_start, 0))
                        self._slot_prefill_window.append((now, slot_pt_proc))
                    elif slot_pt_proc > self._slot_prefill_window[-1][1]:
                        self._slot_prefill_window.append((now, slot_pt_proc))
                        while (
                            len(self._slot_prefill_window) > 2
                            and self._slot_prefill_window[-1][0] - self._slot_prefill_window[0][0] > self.SPEED_WINDOW_SECONDS
                        ):
                            self._slot_prefill_window.popleft()
                    if len(self._slot_prefill_window) >= 2:
                        dt_p = self._slot_prefill_window[-1][0] - self._slot_prefill_window[0][0]
                        dn_p = self._slot_prefill_window[-1][1] - self._slot_prefill_window[0][1]
                        if dt_p >= 0.25 and dn_p > 0:
                            live_prompt = _clamp_tps(dn_p / dt_p, MAX_PROMPT_TPS) or 0.0
            elif running == 0:
                self._reset_slot_windows_locked()
                self._llama_prefill_log.clear()

            # Fallback when /slots was not polled (e.g. idle_unload guard or minimal test)
            d_gen_tick = max(0.0, gen_total - prev["gen_total"]) if prev else 0.0
            d_dec_s_tick = max(0.0, decode_s - prev["decode_s"]) if prev else 0.0
            d_pf_tick = max(0.0, prompt_new - prev["prompt_new"]) if prev else 0.0
            d_pf_s_tick = max(0.0, prompt_s - prev["prompt_s"]) if prev else 0.0

            if running > 0:
                if live_gen > 0 or slot_n_decoded > 0:
                    self._saw_live_decode = True
                    activity = "decode"
                elif d_gen_tick > 0 and d_dec_s_tick > 0:
                    rate = _safe_decode_tps(d_gen_tick, d_dec_s_tick)
                    if rate is not None:
                        live_gen = rate
                        self._saw_live_decode = True
                        activity = "decode"
                    else:
                        activity = "prefill"
                elif d_gen_tick > 0 and d_dec_s_tick == 0 and self._last_t > 0 and now - self._last_t >= 0.15:
                    rate = _safe_decode_tps(d_gen_tick, now - self._last_t)
                    if rate is not None:
                        live_gen = rate
                        self._saw_live_decode = True
                        activity = "decode"
                    else:
                        activity = "prefill"
                else:
                    activity = "prefill"
                    if live_prompt <= 0 and d_pf_tick > 0 and d_pf_s_tick > 0:
                        live_prompt = _safe_prompt_tps(d_pf_tick, d_pf_s_tick) or 0.0
            else:
                activity = "idle"
                if self._was_running and not self._saw_live_decode and d_gen_tick > 0 and d_dec_s_tick > 0:
                    live_gen = _safe_decode_tps(d_gen_tick, d_dec_s_tick) or 0.0
                self._saw_live_decode = False

            self._set_activity_locked(activity, now)

            # Fuse true llama.cpp prefill progress & exact microsecond-timed batch rate from
            # `slot print_timing: ... prompt processing, n_tokens = ..., progress = ..., t = ... s / ... tok/s`.
            # Note: llama.cpp `/slots` `n_prompt_tokens` is `prompt.tokens.size()` (tokens queued so far),
            # NOT `task->n_tokens()`, so dividing by `/slots` `n_prompt_tokens` produces fake 98-100% bounces.
            if activity == "prefill":
                pf_slots = [m for m in slot_meta if m[5] and not m[6]]
                log_tps_vals: list[float] = []
                prog_entries: list[tuple[float, int, int | None, bool, float | None, float | None]] = []
                done_sum = 0
                if pf_slots:
                    for seq_idx, sid, id_task, pt_proc_s, pt_cache_s, _is_proc, _is_dec in pf_slots:
                        ent = self._llama_prefill_log.get(sid)
                        matched = (
                            ent is not None
                            and (id_task is None or ent.get("task_id") is None or ent["task_id"] == id_task)
                            and (now - float(ent.get("ts") or 0.0) <= 120.0)
                        )
                        if matched and ent is not None:
                            if ent.get("done_override") is not None:
                                done_at_log = int(ent["done_override"])
                            else:
                                done_at_log = int(ent.get("n_tokens") or 0) + pt_cache_s
                            done_now = max(done_at_log, pt_proc_s + pt_cache_s)
                            done_sum += done_now
                            if ent.get("exact_total"):
                                est_total: int | None = max(done_now, int(ent["exact_total"]))
                                approx = False
                            elif ent.get("progress") is not None and float(ent["progress"]) > 0.0:
                                prev_bounds = ent.get("bounds") if ent.get("bounds_cache") == pt_cache_s else None
                                if ent.get("bounds_n") != done_at_log or ent.get("bounds_cache") != pt_cache_s:
                                    est_total, new_bounds = _estimate_prompt_total(
                                        done_at_log, float(ent["progress"]), prev_bounds
                                    )
                                    ent["bounds"] = new_bounds
                                    ent["bounds_cache"] = pt_cache_s
                                    ent["bounds_n"] = done_at_log
                                    ent["est_total"] = est_total
                                else:
                                    est_total = ent.get("est_total")
                                if est_total is not None:
                                    est_total = max(done_now, int(est_total))
                                approx = True
                            else:
                                est_total = None
                                approx = True

                            s_prog = float(ent["progress"]) if ent.get("progress") is not None else None
                            if (
                                s_prog is not None
                                and pt_proc_s > int(ent.get("n_tokens") or 0)
                                and est_total
                                and est_total > 0
                            ):
                                s_prog = max(s_prog, min(0.999, done_now / est_total))
                            s_tps = ent.get("batch_tps") or ent.get("cum_tps")
                            if s_tps and float(s_tps) > 0:
                                log_tps_vals.append(float(s_tps))
                            since_log = max(0.0, now - float(ent.get("ts") or now))
                            s_elapsed = (float(ent["t_s"]) + since_log) if ent.get("t_s") is not None else None
                            rate_for_eta = float(s_tps) if s_tps else (live_prompt if len(pf_slots) == 1 else 0.0)
                            s_eta = _estimate_prefill_eta(done_now, est_total, rate_for_eta, elapsed_since_update=since_log)

                            seqs[seq_idx]["prefill_progress"] = _r(s_prog, 3) if s_prog is not None else None
                            seqs[seq_idx]["prefill_done"] = int(done_now) if done_now > 0 else None
                            seqs[seq_idx]["prefill_total"] = int(est_total) if est_total is not None else None
                            seqs[seq_idx]["prefill_total_approx"] = approx
                            seqs[seq_idx]["prefill_tps"] = _r(rate_for_eta, 1) if rate_for_eta > 0 else None
                            seqs[seq_idx]["prefill_eta_s"] = s_eta
                            if s_prog is not None:
                                prog_entries.append((s_prog, done_now, est_total, approx, s_eta, s_elapsed))
                        else:
                            done_now = pt_proc_s + pt_cache_s
                            done_sum += done_now
                            seqs[seq_idx]["prefill_progress"] = None
                            seqs[seq_idx]["prefill_done"] = int(done_now) if done_now > 0 else None
                            seqs[seq_idx]["prefill_total"] = None
                            seqs[seq_idx]["prefill_total_approx"] = True
                            seqs[seq_idx]["prefill_tps"] = _r(live_prompt, 1) if (live_prompt > 0 and len(pf_slots) == 1) else None
                            seqs[seq_idx]["prefill_eta_s"] = None

                    if len(log_tps_vals) == len(pf_slots) and log_tps_vals:
                        live_prompt = _clamp_tps(sum(log_tps_vals), MAX_PROMPT_TPS) or live_prompt
                else:
                    # /slots not polled or unavailable: fall back to fresh `slot print_timing` log entries
                    for ent in self._llama_prefill_log.values():
                        if now - float(ent.get("ts") or 0.0) > 120.0:
                            continue
                        done_now = int(ent["done_override"]) if ent.get("done_override") is not None else int(ent.get("n_tokens") or 0)
                        done_sum += done_now
                        if ent.get("exact_total"):
                            est_total = max(done_now, int(ent["exact_total"]))
                            approx = False
                        elif ent.get("progress") is not None and float(ent["progress"]) > 0.0:
                            if ent.get("bounds_n") != done_now:
                                est_total, new_bounds = _estimate_prompt_total(done_now, float(ent["progress"]), ent.get("bounds"))
                                ent["bounds"] = new_bounds
                                ent["bounds_n"] = done_now
                                ent["est_total"] = est_total
                            else:
                                est_total = ent.get("est_total")
                            approx = True
                        else:
                            est_total = None
                            approx = True
                        s_tps = ent.get("batch_tps") or ent.get("cum_tps")
                        if s_tps and float(s_tps) > 0:
                            log_tps_vals.append(float(s_tps))
                        since_log = max(0.0, now - float(ent.get("ts") or now))
                        s_elapsed = (float(ent["t_s"]) + since_log) if ent.get("t_s") is not None else None
                        s_eta = _estimate_prefill_eta(done_now, est_total, float(s_tps) if s_tps else None, elapsed_since_update=since_log)
                        if ent.get("progress") is not None:
                            prog_entries.append((float(ent["progress"]), done_now, est_total, approx, s_eta, s_elapsed))
                    if log_tps_vals:
                        live_prompt = _clamp_tps(sum(log_tps_vals), MAX_PROMPT_TPS) or live_prompt

                if prog_entries:
                    if len(prog_entries) == 1:
                        prefill_progress = prog_entries[0][0]
                        prefill_total = prog_entries[0][2]
                        prefill_total_approx = prog_entries[0][3]
                    elif all(p[2] is not None and p[2] > 0 for p in prog_entries):
                        tot_all = sum(int(p[2]) for p in prog_entries if p[2] is not None)
                        done_all = sum(p[1] for p in prog_entries)
                        prefill_progress = min(1.0, done_all / tot_all) if tot_all > 0 else None
                        prefill_total = tot_all
                        prefill_total_approx = any(p[3] for p in prog_entries)
                    else:
                        prefill_progress = sum(p[0] for p in prog_entries) / len(prog_entries)
                        prefill_total = None
                        prefill_total_approx = True
                    etas = [p[4] for p in prog_entries if p[4] is not None]
                    prefill_eta_s = round(max(etas), 1) if etas else None
                    elapseds = [p[5] for p in prog_entries if p[5] is not None]
                    prefill_elapsed_s = round(max(elapseds), 1) if elapseds else None

                if done_sum > 0:
                    prefill_done = int(done_sum)
                if prefill_elapsed_s is None:
                    start_ref = self._slot_prefill_start if self._slot_prefill_start is not None else self._activity_since
                    prefill_elapsed_s = round(max(0.0, now - start_ref), 1)

            # Record completed request from /metrics counter delta when transitioning running -> idle
            mark = self._llama_mark
            d_gen_mark = gen_total - mark["gen_total"]
            d_pt_mark = prompt_total - mark["prompt_total"]
            if (self._was_running and running == 0 and (d_gen_mark > 0 or d_pt_mark > 0)) or (
                running == 0 and not self._was_running and d_gen_mark > 0 and prev is not None
            ):
                d_new = max(0.0, prompt_new - mark["prompt_new"])
                d_cache = max(0.0, prompt_cached - mark["prompt_cached"])
                d_pt = d_new + d_cache
                d_out = max(0.0, d_gen_mark)
                d_ps = max(0.0, prompt_s - mark["prompt_s"])
                d_ds = max(0.0, decode_s - mark["decode_s"])
                d_dr = max(0.0, drafts - mark["drafts"])
                d_doff = max(0.0, drafted - mark["drafted"])
                d_dacc = max(0.0, accepted - mark["accepted"])
                if d_ps > 0:
                    self._llama_ttft_sum += d_ps
                    self._llama_ttft_count += 1
                self._llama_req_seq += 1
                dec_tps = _r(_safe_decode_tps(d_out, d_ds), 1)
                pf_tps = _r(_safe_prompt_tps(d_new, d_ps), 0)
                # Avoid duplicate row if ingest_log_line already recorded this exact request < 2s ago
                recent_dup = bool(
                    self._requests
                    and self._requests[-1].get("_src") == "log"
                    and abs(now - float(self._requests[-1].get("_ts") or 0)) <= 2.5
                    and abs(int(self._requests[-1].get("gen_tokens") or 0) - int(round(d_out))) <= 2
                )
                row = {
                    "_src": "metrics",
                    "_ts": now,
                    "id": f"r_{self._llama_req_seq:04d}",
                    "t": _fmt_time(now),
                    "slot": 0,
                    "prompt_tokens": int(round(d_pt)),
                    "cached_tokens": int(round(d_cache)),
                    "new_prompt_tokens": int(round(d_new)),
                    "cache_hit_pct": _r(100.0 * d_cache / d_pt, 1) if d_pt > 0 else None,
                    "prompt_tps": pf_tps,
                    "ttft_s": _r(d_ps, 2) if d_ps > 0 else None,
                    "gen_tokens": int(round(d_out)),
                    "gen_tps": dec_tps,
                    "tpot_ms": _r(1000.0 / dec_tps, 2) if dec_tps and dec_tps > 0 else None,
                    "duration_s": _r(d_ps + d_ds, 2) if (d_ps + d_ds) > 0 else None,
                    "drafted": int(round(d_doff)),
                    "accepted": int(round(d_dacc)),
                    "accept_pct": _r(100.0 * d_dacc / d_doff, 1) if d_doff > 0 else None,
                    "draft_len": _r(1.0 + d_dacc / d_dr, 2) if d_dr > 0 else None,
                    "finish": "stop",
                }
                if recent_dup:
                    # Enrich log row with cached/ttft/draft_len fields
                    for k, v in row.items():
                        if v is not None and not self._requests[-1].get(k):
                            self._requests[-1][k] = v
                else:
                    self._requests.append(row)
                self._llama_mark = dict(cur_snap)

            self._was_running = running > 0
            self._last_t = now
            self._llama_prev = cur_snap
            self._seqs = seqs
            if new_per_pos:
                self._per_pos = new_per_pos

            accept_pct = round(100.0 * accepted / drafted, 1) if drafted > 0 else 0.0
            mean_accept = round(1.0 + accepted / drafts, 2) if drafts > 0 else (
                round(1.0 + (accepted / drafted) * 3.0, 2) if drafted > 0 else 0.0
            )
            avg_gen = _r(_safe_decode_tps(gen_total, decode_s), 1) or _r(
                _clamp_tps(decode_gauge, MAX_DECODE_TPS), 1
            )
            avg_pf = _r(_safe_prompt_tps(prompt_new, prompt_s), 1) or _r(
                _clamp_tps(prompt_gauge, MAX_PROMPT_TPS), 1
            )
            prefix_hit_pct = _r(100.0 * prompt_cached / prompt_total, 1) if prompt_total > 0 else None
            cache_saved_s = _r(prompt_cached / avg_pf, 1) if prompt_cached > 0 and avg_pf and avg_pf > 0 else None
            reqs_total = max(self._llama_req_seq, int(self._totals.get("requests") or 0))
            req_dec_peaks = [float(r["gen_tps"]) for r in self._requests if r.get("gen_tps")]
            req_pf_peaks = [float(r["prompt_tps"]) for r in self._requests if r.get("prompt_tps")]
            peak_gen = max(float(self._totals.get("peak_gen_tps") or 0.0), live_gen, max(req_dec_peaks, default=0.0))
            peak_pf = max(float(self._totals.get("peak_prompt_tps") or 0.0), live_prompt, max(req_pf_peaks, default=0.0))

            self._live = {
                "gen_tps": round(live_gen, 1),
                "prompt_tps": round(live_prompt, 1),
                "running": running,
                "waiting": waiting,
                "activity": activity,
                "activity_seconds": round(now - self._activity_since, 1),
                "phase": "decoding" if activity == "decode" else ("prefilling" if activity == "prefill" else ""),
                "prefill_progress": _r(prefill_progress, 3),
                "prefill_done": prefill_done,
                "prefill_total": prefill_total,
                "prefill_total_approx": prefill_total_approx,
                "prefill_eta_s": prefill_eta_s,
                "prefill_elapsed_s": prefill_elapsed_s,
                "kv_pct": round(kv_pct, 1),
                "kv_active_pct": round(kv_active_pct, 1),
                "kv_cache_pct": round(kv_cache_pct, 1),
                "kv_tokens": int(kv_used),
                "kv_active_tokens": int(active_kv),
                "kv_cache_tokens": int(cache_kv),
                "kv_capacity": int(kv_cap),
                "accept_pct": accept_pct,
                "mean_accept": mean_accept,
                "t": round(now, 3),
            }
            self._totals = {
                "gen_tokens": int(round(gen_total)),
                "prompt_tokens": int(round(prompt_total)),
                "new_prompt_tokens": int(round(prompt_new)),
                "cached_tokens": int(round(prompt_cached)),
                "prefix_hit_rate_pct": prefix_hit_pct,
                "cache_saved_s": cache_saved_s,
                "requests": reqs_total,
                "finish_reasons": {"stop": reqs_total} if reqs_total > 0 else {},
                "preemptions": 0,
                "drafts": int(round(drafts)),
                "drafted": int(round(drafted)),
                "accepted": int(round(accepted)),
                "accept_pct": accept_pct,
                "mean_accept": mean_accept if mean_accept > 0 else None,
                "avg_gen_tps": avg_gen,
                "avg_prompt_tps": avg_pf,
                "peak_gen_tps": round(peak_gen, 1),
                "peak_prompt_tps": round(peak_pf, 1),
                "last_gen_tps": round(live_gen, 1) if live_gen > 0.5 else float(self._totals.get("last_gen_tps") or 0.0),
                "last_prompt_tps": round(live_prompt, 1) if live_prompt > 0.5 else float(self._totals.get("last_prompt_tps") or 0.0),
                "avg_prompt_tokens": round(prompt_total / reqs_total) if reqs_total > 0 else None,
                "avg_gen_tokens": round(gen_total / reqs_total) if reqs_total > 0 else None,
                "ttft_avg_s": _r(self._llama_ttft_sum / self._llama_ttft_count, 2) if self._llama_ttft_count > 0 else None,
                "ttft_p50_s": None,
                "ttft_p95_s": None,
                "e2e_avg_s": _r((prompt_s + decode_s) / reqs_total, 2) if reqs_total > 0 and (prompt_s + decode_s) > 0 else None,
                "e2e_p50_s": None,
                "e2e_p95_s": None,
                "tpot_avg_ms": _r(1000.0 / avg_gen, 2) if avg_gen and avg_gen > 0 else None,
                "decode_busy_s": _r(decode_s, 1) if decode_s >= MIN_DECODE_SECONDS else None,
                "decode_gap_last_ms": None,
                "decode_gaps_over_bar": 0,
            }
            self._kv_pool = {
                "used": int(kv_used),
                "active_tokens": int(active_kv),
                "cache_tokens": int(cache_kv),
                "free_tokens": max(0, int(kv_cap) - int(kv_used)),
                "total": int(kv_cap),
                "pct": round(kv_pct, 1),
                "active_pct": round(kv_active_pct, 1),
                "cache_pct": round(kv_cache_pct, 1),
                "checkpoints": None,
                "evicted": None,
                "kv_dtype": "",
            }
            self._engine_info = {"engine": "llama.cpp", "batch_slots": len(seqs) or 1}
            self._hardware_ext = hw_ext
            self._append_history_locked(
                now,
                gen_tps=live_gen,
                prompt_tps=live_prompt,
                kv_pct=kv_pct,
                kv_active_pct=kv_active_pct,
                kv_cache_pct=kv_cache_pct,
                running=running,
                waiting=waiting,
                draft_len=mean_accept if running > 0 and mean_accept > 0 else None,
                gpu=gpu,
                hw_ext=hw_ext,
            )

    # =========================================================================
    # Q27 0.12.0 (QWEN3.8) INGESTION
    # =========================================================================

    def ingest_q27(
        self,
        prom_text: str,
        ui_state: dict | None = None,
        *,
        gpu: dict | None = None,
        host: dict | None = None,
        now: float | None = None,
    ) -> None:
        now = time.time() if now is None else now
        samples = parse_prometheus_samples(prom_text)
        ui = ui_state if isinstance(ui_state, dict) else {}
        tick = ui.get("tick") if isinstance(ui.get("tick"), dict) else {}

        gen_total = _num(samples, "q27:generation_tokens_total", "q27_tokens_generated_total", "vllm:generation_tokens_total")
        prompt_total = _num(samples, "q27:prompt_tokens_total", "q27_prompt_tokens_total", "vllm:prompt_tokens_total")
        prefill_total = _num(samples, "q27:prefill_tokens_total")
        cached_total = _num(samples, "q27:cached_tokens_total", "q27:prompt_tokens_cached_total")
        reusable_total = _num(samples, "q27:reusable_tokens_total")
        verify_calls = _num(samples, "q27:spec_verify_calls_total", "q27:spec_decode_num_drafts_total")
        drafted_prom = _num(samples, "q27_spec_draft_tokens_total", "q27:spec_decode_num_draft_tokens_total")
        accepted_prom = _num(samples, "q27_spec_accepted_tokens_total", "q27:spec_decode_num_accepted_tokens_total")
        preemptions = int(_num(samples, "q27:preemptions_total", "q27:num_preemptions_total"))
        finish_raw = _by_label(samples, "reason", "q27:requests_finished_total") or _by_label(
            samples, "finished_reason", "q27:request_success_total"
        )
        finish_map = {k: int(v) for k, v in finish_raw.items() if v > 0}

        running = int(_num(samples, "q27:num_requests_running", "q27_running_requests", "vllm:num_requests_running"))
        waiting = int(_num(samples, "q27:num_requests_waiting", "q27_waiting_requests", "vllm:num_requests_waiting"))

        # KV pool from real q27 tick.cache (64-token pages) or legacy ui_state["kv_pool"]
        active_kv = cache_kv = free_kv = kv_cap = 0
        checkpoints: int | None = None
        evicted: int | None = None
        cache_obj = tick.get("cache") if isinstance(tick.get("cache"), dict) else None
        if cache_obj and int(cache_obj.get("pool_pages") or 0) > 0:
            pool_p = int(cache_obj["pool_pages"])
            free_p = max(0, int(cache_obj.get("free_pages") or 0))
            ckpt_p = max(0, int(cache_obj.get("checkpoint_only_pages") or 0))
            act_p = max(0, pool_p - free_p - ckpt_p)
            kv_cap = pool_p * PAGE_TOKENS
            active_kv = act_p * PAGE_TOKENS
            cache_kv = ckpt_p * PAGE_TOKENS
            free_kv = free_p * PAGE_TOKENS
            checkpoints = int(cache_obj.get("checkpoints") or 0)
            evicted = int(cache_obj.get("evicted") or 0)
        elif isinstance(ui.get("kv_pool"), dict) and ui["kv_pool"].get("total_tokens"):
            kv_cap = int(ui["kv_pool"]["total_tokens"])
            active_kv = int(ui["kv_pool"].get("used_tokens") or 0)
            free_kv = max(0, kv_cap - active_kv)
        else:
            kv_used_p = int(_num(samples, "q27_kv_pages_used"))
            kv_tot_p = int(_num(samples, "q27_kv_pages_total"))
            kv_cap = kv_tot_p * PAGE_TOKENS if kv_tot_p else 0
            active_kv = kv_used_p * PAGE_TOKENS if kv_used_p else 0
            free_kv = max(0, kv_cap - active_kv)

        kv_used = active_kv + cache_kv
        kv_pct = (100.0 * kv_used / kv_cap) if kv_cap > 0 else (_num(samples, "vllm:kv_cache_usage_perc") * 100.0)
        kv_active_pct = (100.0 * active_kv / kv_cap) if kv_cap > 0 else 0.0
        kv_cache_pct = (100.0 * cache_kv / kv_cap) if kv_cap > 0 else 0.0

        # Active sequences from tick.seqs or fallback ui_state["slots"]
        seqs: list[dict] = []
        q27_prefill_slots: list[tuple[int, int, int]] = []
        raw_seqs = tick.get("seqs") if isinstance(tick.get("seqs"), list) else (ui.get("slots") or ui.get("seqs") or [])
        if isinstance(raw_seqs, list):
            for idx, s in enumerate(raw_seqs[:8]):
                if not isinstance(s, dict):
                    continue
                pt = int(s.get("prompt") or 0)
                cached = int(s.get("cached") or 0)
                fed = int(s.get("fed") or 0)
                out_t = int(s.get("out") or 0)
                n_ctx = int(s.get("max_tokens") or s.get("n_ctx") or kv_cap)
                st_str = str(s.get("state") or "running")
                phase_str = str(s.get("phase") or ("decode" if out_t > 0 else "prefill"))
                if out_t == 0 and pt > 0 and phase_str.lower() in ("prefill", "prefilling", "reading"):
                    q27_prefill_slots.append((len(seqs), fed, pt))
                seqs.append({
                    "id": s.get("id", idx),
                    "rid": str(s.get("rid") or f"Slot {idx + 1}"),
                    "role": str(s.get("role") or "main"),
                    "state": st_str,
                    "phase": phase_str,
                    "n_ctx": n_ctx,
                    "n_past": fed + out_t if (fed or out_t) else int(s.get("pos") or s.get("n_past") or 0),
                    "ctx_used": fed + out_t if (fed or out_t) else int(s.get("pos") or s.get("n_past") or 0),
                    "prompt": pt,
                    "cached": cached,
                    "fed": fed,
                    "out": out_t,
                    "max_new": int(s.get("max_new") or 0),
                    "ttft_s": _r(s.get("ttft"), 2),
                    "preempted": int(s.get("preempted") or 0),
                })

        new_per_pos: list[float] = []
        if isinstance(ui.get("spec_per_pos"), list):
            new_per_pos = [
                round(float(x) * 100.0 if float(x) <= 1.0 else float(x), 1)
                for x in ui["spec_per_pos"][:16]
                if isinstance(x, (int, float))
            ]

        hw_ext = self._build_hw_ext(gpu, host)

        with self._lock:
            self._engine = "q27"
            # Ingest q27 /ui/state done log records into exact per-request rows
            log_entries = ui.get("log")
            if isinstance(log_entries, list):
                for entry in log_entries:
                    if not isinstance(entry, dict) or entry.get("kind") != "done" or not isinstance(entry.get("rec"), dict):
                        continue
                    n = int(entry.get("n") or 0)
                    if n <= self._q27_seen_n:
                        continue
                    self._q27_seen_n = n
                    rec = entry["rec"]
                    pt = int(rec.get("prompt_tokens") or 0)
                    cached = int(rec.get("cached_tokens") or 0)
                    comp = int(rec.get("computed_tokens") or max(0, pt - cached))
                    out_t = int(rec.get("completion_tokens") or 0)
                    ttft = float(rec["ttft"]) if rec.get("ttft") is not None else None
                    pf_s = float(rec.get("prefill_s") or 0.0)
                    dec_s = float(rec.get("decode_s") or 0.0)
                    tot_s = float(rec.get("total") or 0.0)
                    if dec_s <= 0 and ttft is not None and tot_s > ttft:
                        dec_s = tot_s - ttft
                    steps = int(rec.get("steps") or 0)
                    d_off = int(rec.get("drafted") or 0)
                    d_acc = int(rec.get("draft_accepted") or 0)
                    dec_tps = (
                        _clamp_tps(float(rec["decode_tps"]), MAX_DECODE_TPS)
                        if rec.get("decode_tps") is not None
                        else _safe_decode_tps(out_t, dec_s)
                    )
                    pf_tps = (
                        _clamp_tps(float(rec["prefill_tps"]), MAX_PROMPT_TPS)
                        if rec.get("prefill_tps") is not None
                        else _safe_prompt_tps(comp, pf_s)
                    )
                    self._requests.append({
                        "id": f"q_{n:04d}",
                        "t": _fmt_time(entry.get("t")),
                        "slot": 0,
                        "prompt_tokens": pt,
                        "cached_tokens": cached,
                        "new_prompt_tokens": comp,
                        "cache_hit_pct": _r(100.0 * cached / pt, 1) if pt > 0 else None,
                        "prompt_tps": _r(pf_tps, 0),
                        "ttft_s": _r(ttft, 2),
                        "gen_tokens": out_t,
                        "gen_tps": _r(dec_tps, 1),
                        "tpot_ms": _r(1000.0 / dec_tps, 2) if dec_tps and dec_tps > 0 else None,
                        "duration_s": _r(tot_s, 2) if tot_s > 0 else None,
                        "drafted": d_off,
                        "accepted": d_acc,
                        "accept_pct": _r(100.0 * d_acc / d_off, 1) if d_off > 0 else None,
                        "draft_len": _r(out_t / steps, 2) if steps > 0 else None,
                        "finish": str(rec.get("reason") or "stop"),
                    })
                    acc = self._q27_acc
                    acc["requests"] += 1
                    acc["prompt_tokens"] += pt
                    acc["cached_tokens"] += cached
                    acc["computed_tokens"] += comp
                    acc["output_tokens"] += out_t
                    if ttft is not None:
                        acc["ttft_sum"] += ttft
                        acc["ttft_count"] += 1
                    acc["prefill_sum"] += pf_s
                    acc["decode_sum"] += dec_s
                    if tot_s > 0:
                        acc["e2e_sum"] += tot_s
                        acc["e2e_count"] += 1
                    acc["steps"] += steps
                    acc["drafted"] += d_off
                    acc["draft_accepted"] += d_acc
            elif isinstance(ui.get("requests"), list) and ui["requests"]:
                self._requests.clear()
                for r in ui["requests"][-40:]:
                    if isinstance(r, dict):
                        self._requests.append(r)

            # Live smooth 3s sliding window speeds (q27 updates generation_tokens_total every step!)
            if self._q27_gen_win and gen_total < self._q27_gen_win[-1][1]:
                self._q27_gen_win.clear()
                self._q27_prefill_win.clear()
                self._q27_seen_n = 0
                self._q27_acc = self._empty_q27_acc()
            self._q27_gen_win.append((now, gen_total))
            while len(self._q27_gen_win) > 2 and now - self._q27_gen_win[0][0] > self.SPEED_WINDOW_SECONDS:
                self._q27_gen_win.popleft()
            span = now - self._q27_gen_win[0][0]
            live_gen = (gen_total - self._q27_gen_win[0][1]) / span if span > 0.1 else 0.0
            if ui.get("decode_tps") and live_gen <= 0.1:
                live_gen = float(ui["decode_tps"])

            if not self._q27_prefill_win or prefill_total > self._q27_prefill_win[-1][1]:
                self._q27_prefill_win.append((now, prefill_total))
                while (
                    len(self._q27_prefill_win) > 2
                    and self._q27_prefill_win[-1][0] - self._q27_prefill_win[0][0] > self.SPEED_WINDOW_SECONDS
                ):
                    self._q27_prefill_win.popleft()
            if len(self._q27_prefill_win) >= 2:
                pspan = self._q27_prefill_win[-1][0] - self._q27_prefill_win[0][0]
                pdelta = self._q27_prefill_win[-1][1] - self._q27_prefill_win[0][1]
                live_prompt = _clamp_tps(pdelta / pspan, MAX_PROMPT_TPS) or 0.0 if pspan >= 0.1 and pdelta > 0 else 0.0
            else:
                live_prompt = 0.0

            if running > 0:
                activity = "decode" if live_gen > 0.5 else "prefill"
            else:
                activity = "idle"
                live_gen = 0.0
                live_prompt = 0.0
                self._q27_prefill_win.clear()
            self._set_activity_locked(activity, now)

            q27_pf_prog: float | None = None
            q27_pf_done: int | None = None
            q27_pf_total: int | None = None
            q27_pf_eta: float | None = None
            if q27_prefill_slots and running > 0:
                done_sum = sum(d for _, d, _ in q27_prefill_slots)
                tot_sum = sum(t for _, _, t in q27_prefill_slots)
                if tot_sum > 0:
                    q27_pf_done = int(done_sum)
                    q27_pf_total = int(tot_sum)
                    q27_pf_prog = min(1.0, done_sum / tot_sum)
                    q27_pf_eta = _estimate_prefill_eta(q27_pf_done, q27_pf_total, live_prompt)
                for seq_idx, s_done, s_pt in q27_prefill_slots:
                    seqs[seq_idx]["prefill_progress"] = _r(min(1.0, s_done / s_pt), 3)
                    seqs[seq_idx]["prefill_done"] = int(s_done)
                    seqs[seq_idx]["prefill_total"] = int(s_pt)
                    seqs[seq_idx]["prefill_total_approx"] = False
                    seqs[seq_idx]["prefill_tps"] = _r(live_prompt, 1) if (live_prompt > 0 and len(q27_prefill_slots) == 1) else None
                    seqs[seq_idx]["prefill_eta_s"] = _estimate_prefill_eta(s_done, s_pt, live_prompt)

            acc = self._q27_acc
            drafted = max(drafted_prom, float(acc["drafted"]))
            accepted = max(accepted_prom, float(acc["draft_accepted"]))
            accept_pct = round(100.0 * accepted / drafted, 1) if drafted > 0 else 0.0
            mean_accept = (
                round(acc["output_tokens"] / acc["steps"], 2)
                if acc["steps"] > 0
                else (round(gen_total / verify_calls, 2) if verify_calls > 0 else 0.0)
            )
            reqs_total = max(sum(finish_map.values()), acc["requests"])
            tot_prompt = max(int(round(prompt_total)), acc["prompt_tokens"])
            tot_cached = max(int(round(cached_total)), acc["cached_tokens"])
            tot_gen = max(int(round(gen_total)), acc["output_tokens"])
            tot_new = max(0, tot_prompt - tot_cached)
            prefix_denom = reusable_total if reusable_total > 0 else float(tot_prompt)
            prefix_hit_pct = _r(100.0 * tot_cached / prefix_denom, 1) if prefix_denom > 0 else None
            avg_gen = _r(_safe_decode_tps(acc["output_tokens"], acc["decode_sum"]), 1)
            avg_pf = _r(_safe_prompt_tps(acc["computed_tokens"], acc["prefill_sum"]), 1)
            cache_saved_s = _r(tot_cached / avg_pf, 1) if tot_cached > 0 and avg_pf and avg_pf > 0 else None

            req_dec_peaks = [float(r["gen_tps"]) for r in self._requests if r.get("gen_tps")]
            req_pf_peaks = [float(r["prompt_tps"]) for r in self._requests if r.get("prompt_tps")]
            peak_gen = max(float(self._totals.get("peak_gen_tps") or 0.0), live_gen, max(req_dec_peaks, default=0.0))
            peak_pf = max(float(self._totals.get("peak_prompt_tps") or 0.0), live_prompt, max(req_pf_peaks, default=0.0))

            self._seqs = seqs
            if new_per_pos:
                self._per_pos = new_per_pos

            self._live = {
                "gen_tps": round(live_gen, 1),
                "prompt_tps": round(live_prompt, 1),
                "running": running,
                "waiting": waiting,
                "activity": activity,
                "activity_seconds": round(now - self._activity_since, 1),
                "phase": "decoding" if activity == "decode" else ("prefilling" if activity == "prefill" else ""),
                "prefill_progress": _r(q27_pf_prog, 3) if activity == "prefill" else None,
                "prefill_done": q27_pf_done if activity == "prefill" else None,
                "prefill_total": q27_pf_total if activity == "prefill" else None,
                "prefill_total_approx": False,
                "prefill_eta_s": q27_pf_eta if activity == "prefill" else None,
                "prefill_elapsed_s": round(now - self._activity_since, 1) if activity == "prefill" else None,
                "kv_pct": round(kv_pct, 1),
                "kv_active_pct": round(kv_active_pct, 1),
                "kv_cache_pct": round(kv_cache_pct, 1),
                "kv_tokens": int(kv_used),
                "kv_active_tokens": int(active_kv),
                "kv_cache_tokens": int(cache_kv),
                "kv_capacity": int(kv_cap),
                "accept_pct": accept_pct,
                "mean_accept": mean_accept,
                "t": round(now, 3),
            }
            self._totals = {
                "gen_tokens": tot_gen,
                "prompt_tokens": tot_prompt,
                "new_prompt_tokens": tot_new,
                "cached_tokens": tot_cached,
                "prefix_hit_rate_pct": prefix_hit_pct,
                "cache_saved_s": cache_saved_s,
                "requests": reqs_total,
                "finish_reasons": finish_map,
                "preemptions": preemptions,
                "drafts": int(round(verify_calls)) or acc["steps"],
                "drafted": int(round(drafted)),
                "accepted": int(round(accepted)),
                "accept_pct": accept_pct,
                "mean_accept": mean_accept if mean_accept > 0 else None,
                "avg_gen_tps": avg_gen,
                "avg_prompt_tps": avg_pf,
                "peak_gen_tps": round(peak_gen, 1),
                "peak_prompt_tps": round(peak_pf, 1),
                "last_gen_tps": round(live_gen, 1) if live_gen > 0.5 else float(self._totals.get("last_gen_tps") or 0.0),
                "last_prompt_tps": round(live_prompt, 1) if live_prompt > 0.5 else float(self._totals.get("last_prompt_tps") or 0.0),
                "avg_prompt_tokens": round(tot_prompt / reqs_total) if reqs_total > 0 else None,
                "avg_gen_tokens": round(tot_gen / reqs_total) if reqs_total > 0 else None,
                "ttft_avg_s": _r(acc["ttft_sum"] / acc["ttft_count"], 2) if acc["ttft_count"] > 0 else None,
                "ttft_p50_s": None,
                "ttft_p95_s": None,
                "e2e_avg_s": _r(acc["e2e_sum"] / acc["e2e_count"], 2) if acc["e2e_count"] > 0 else None,
                "e2e_p50_s": None,
                "e2e_p95_s": None,
                "tpot_avg_ms": _r(1000.0 / avg_gen, 2) if avg_gen and avg_gen > 0 else None,
                "decode_busy_s": _r(float(tick.get("busy_s") or 0.0), 1) if tick.get("busy_s") else None,
                "decode_gap_last_ms": None,
                "decode_gaps_over_bar": 0,
            }
            self._kv_pool = {
                "used": int(kv_used),
                "active_tokens": int(active_kv),
                "cache_tokens": int(cache_kv),
                "free_tokens": int(free_kv),
                "total": int(kv_cap),
                "pct": round(kv_pct, 1),
                "active_pct": round(kv_active_pct, 1),
                "cache_pct": round(kv_cache_pct, 1),
                "checkpoints": checkpoints,
                "evicted": evicted,
                "kv_dtype": "NVFP4",
            }
            self._engine_info = {
                "engine": "q27",
                "target_seqs": int(tick.get("target_seqs") or 0),
                "blocked": tick.get("blocked"),
            }
            self._hardware_ext = hw_ext
            self._append_history_locked(
                now,
                gen_tps=live_gen,
                prompt_tps=live_prompt,
                kv_pct=kv_pct,
                kv_active_pct=kv_active_pct,
                kv_cache_pct=kv_cache_pct,
                running=running,
                waiting=waiting,
                draft_len=mean_accept if running > 0 and mean_accept > 0 else None,
                gpu=gpu,
                hw_ext=hw_ext,
            )

    def record_hardware_tick(
        self,
        gpu: dict | None = None,
        host: dict | None = None,
        *,
        now: float | None = None,
    ) -> None:
        """Keep GPU & Host telemetry charts alive even when the inference server is idle or stopped."""
        now = time.time() if now is None else now
        hw_ext = self._build_hw_ext(gpu, host)
        with self._lock:
            self._hardware_ext = hw_ext
            self._append_history_locked(
                now,
                hardware_only=True,
                gen_tps=0.0,
                prompt_tps=0.0,
                kv_pct=float(self._live.get("kv_pct") or 0.0),
                kv_active_pct=0.0,
                kv_cache_pct=float(self._live.get("kv_cache_pct") or 0.0),
                running=0,
                waiting=0,
                gpu=gpu,
                hw_ext=hw_ext,
            )

    def ingest_log_line(self, line: str, *, now: float | None = None) -> None:
        """Parse llama.cpp `slot print_timing` stdout lines for live prefill progress and Recent Requests."""
        tm = _PROMPT_TASK_TOTAL.search(line)
        if tm:
            sid, task_id, total_toks = int(tm.group(1)), int(tm.group(2)), int(tm.group(3))
            ts = time.time() if now is None else now
            if total_toks > 0:
                with self._lock:
                    prev = self._llama_prefill_log.get(sid)
                    if prev and prev.get("task_id") == task_id:
                        prev["exact_total"] = total_toks
                        prev["ts"] = ts
                    else:
                        self._llama_prefill_log[sid] = {
                            "slot_id": sid,
                            "task_id": task_id,
                            "n_tokens": 0,
                            "progress": None,
                            "t_s": None,
                            "cum_tps": None,
                            "batch_tps": None,
                            "exact_total": total_toks,
                            "bounds": None,
                            "bounds_cache": None,
                            "bounds_n": -1,
                            "est_total": total_toks,
                            "done_override": None,
                            "ts": ts,
                        }
            return
        ppm = _PROMPT_PROGRESS_TIMING.search(line)
        if ppm:
            sid = int(ppm.group(1))
            task_id = int(ppm.group(2))
            n_tokens = int(ppm.group(3))
            prog = max(0.0, min(1.0, float(ppm.group(4))))
            t_s = float(ppm.group(5))
            raw_tps = float(ppm.group(6))
            cum_tps = _clamp_tps(raw_tps, MAX_PROMPT_TPS) or _safe_prompt_tps(n_tokens, t_s)
            ts = time.time() if now is None else now
            with self._lock:
                prev = self._llama_prefill_log.get(sid)
                same_task = prev is not None and prev.get("task_id") == task_id
                batch_tps: float | None = None
                if same_task and prev is not None:
                    prev_n = int(prev.get("n_tokens") or 0)
                    prev_t = prev.get("t_s")
                    dn = n_tokens - prev_n
                    dt = (t_s - float(prev_t)) if prev_t is not None else 0.0
                    if dn > 0 and dt >= 0.25:
                        batch_tps = _clamp_tps(dn / dt, MAX_PROMPT_TPS)
                    else:
                        batch_tps = prev.get("batch_tps")
                exact_total = prev.get("exact_total") if (same_task and prev is not None) else None
                bounds = prev.get("bounds") if (same_task and prev is not None) else None
                bounds_cache = prev.get("bounds_cache") if (same_task and prev is not None) else None
                bounds_n = prev.get("bounds_n", -1) if (same_task and prev is not None) else -1
                est_total = prev.get("est_total") if (same_task and prev is not None) else None
                entry = {
                    "slot_id": sid,
                    "task_id": task_id,
                    "n_tokens": n_tokens,
                    "progress": prog,
                    "t_s": t_s,
                    "cum_tps": cum_tps,
                    "batch_tps": batch_tps,
                    "exact_total": exact_total,
                    "bounds": bounds,
                    "bounds_cache": bounds_cache,
                    "bounds_n": bounds_n,
                    "est_total": est_total,
                    "done_override": None,
                    "ts": ts,
                }
                self._llama_prefill_log[sid] = entry
                if self._activity == "prefill" and (self._engine in ("", "llama.cpp")):
                    rate_now = batch_tps or cum_tps
                    self._live["prefill_progress"] = _r(prog, 3)
                    if rate_now:
                        self._live["prompt_tps"] = round(float(rate_now), 1)
                    if t_s >= 0:
                        self._live["prefill_elapsed_s"] = round(t_s, 1)
                    # If single slot and we can update done/total immediately, do so cleanly
                    if len(self._llama_prefill_log) == 1:
                        cached_hint = int(bounds_cache) if bounds_cache is not None else 0
                        done_est = n_tokens + cached_hint
                        if exact_total:
                            tot_est: int | None = max(done_est, int(exact_total))
                            approx = False
                        elif prog > 0.0:
                            tot_est, new_bounds = _estimate_prompt_total(done_est, prog, bounds if bounds_cache == cached_hint else None)
                            entry["bounds"] = new_bounds
                            entry["bounds_cache"] = cached_hint
                            entry["bounds_n"] = done_est
                            entry["est_total"] = tot_est
                            approx = True
                        else:
                            tot_est = None
                            approx = True
                        self._live["prefill_done"] = int(done_est) if done_est > 0 else None
                        self._live["prefill_total"] = int(tot_est) if tot_est is not None else None
                        self._live["prefill_total_approx"] = approx
                        self._live["prefill_eta_s"] = _estimate_prefill_eta(done_est, tot_est, rate_now)
            return
        plm = _PROMPT_PROGRESS_LEGACY.search(line)
        if plm:
            sid = int(plm.group(1))
            task_id = int(plm.group(2))
            n_past = int(plm.group(3))
            prog = max(0.0, min(1.0, float(plm.group(5))))
            ts = time.time() if now is None else now
            with self._lock:
                prev = self._llama_prefill_log.get(sid)
                same_task = prev is not None and prev.get("task_id") == task_id
                self._llama_prefill_log[sid] = {
                    "slot_id": sid,
                    "task_id": task_id,
                    "n_tokens": n_past,
                    "progress": prog,
                    "t_s": prev.get("t_s") if (same_task and prev is not None) else None,
                    "cum_tps": prev.get("cum_tps") if (same_task and prev is not None) else None,
                    "batch_tps": prev.get("batch_tps") if (same_task and prev is not None) else None,
                    "exact_total": prev.get("exact_total") if (same_task and prev is not None) else None,
                    "bounds": prev.get("bounds") if (same_task and prev is not None) else None,
                    "bounds_cache": prev.get("bounds_cache") if (same_task and prev is not None) else None,
                    "bounds_n": prev.get("bounds_n", -1) if (same_task and prev is not None) else -1,
                    "est_total": prev.get("est_total") if (same_task and prev is not None) else None,
                    "done_override": n_past,
                    "ts": ts,
                }
                if self._activity == "prefill" and (self._engine in ("", "llama.cpp")):
                    self._live["prefill_progress"] = _r(prog, 3)
            return
        pm = _PROMPT_TIMING.search(line)
        if pm:
            p_ms, toks, tps = float(pm.group(1)), int(pm.group(2)), float(pm.group(3))
            valid_p_tps = _safe_prompt_tps(toks, p_ms / 1000.0) or (
                _clamp_tps(tps, MAX_PROMPT_TPS) if p_ms >= MIN_PROMPT_SECONDS * 1000.0 else None
            )
            tag = _SLOT_ID_TAG.search(line)
            with self._lock:
                self._pending_prompt[int(tag.group(1)) if tag else 0] = (toks, valid_p_tps or 0.0)
                if tag:
                    self._llama_prefill_log.pop(int(tag.group(1)), None)
                else:
                    self._llama_prefill_log.clear()
            return
        em = _EVAL_TIMING.search(line)
        if em:
            ms, toks, tps = float(em.group(1)), int(em.group(2)), float(em.group(3))
            valid_tps = _safe_decode_tps(toks, ms / 1000.0)
            if valid_tps is None and ms >= MIN_DECODE_SECONDS * 1000.0 and not (toks <= 1 and ms < 5.0):
                valid_tps = _clamp_tps(tps, MAX_DECODE_TPS)
            ts = time.time() if now is None else now
            tag = _SLOT_ID_TAG.search(line)
            with self._lock:
                if tag:
                    self._llama_prefill_log.pop(int(tag.group(1)), None)
                else:
                    self._llama_prefill_log.clear()
                slot_id = int(tag.group(1)) if tag else 0
                p_toks, p_tps = self._pending_prompt.pop(slot_id, (0, 0.0))
                if valid_tps is not None:
                    self._totals["last_gen_tps"] = round(valid_tps, 1)
                    if valid_tps > float(self._totals.get("peak_gen_tps") or 0.0):
                        self._totals["peak_gen_tps"] = round(valid_tps, 1)
                if p_tps > 0:
                    self._totals["last_prompt_tps"] = round(p_tps, 1)
                    if p_tps > float(self._totals.get("peak_prompt_tps") or 0.0):
                        self._totals["peak_prompt_tps"] = round(p_tps, 1)
                # Avoid duplicate row if ingest_llamacpp already recorded this exact request < 3s ago
                recent_metrics_dup = bool(
                    self._requests
                    and self._requests[-1].get("_src") == "metrics"
                    and abs(ts - float(self._requests[-1].get("_ts") or 0)) <= 3.0
                    and abs(int(self._requests[-1].get("gen_tokens") or 0) - toks) <= 2
                )
                if recent_metrics_dup:
                    last = self._requests[-1]
                    last["slot"] = slot_id
                    if p_tps > 0 and not last.get("prompt_tps"):
                        last["prompt_tps"] = round(p_tps, 1)
                    if valid_tps is not None and not last.get("gen_tps"):
                        last["gen_tps"] = round(valid_tps, 1)
                    if ms >= MIN_DECODE_SECONDS * 1000.0 and not last.get("ms"):
                        last["ms"] = round(ms, 1)
                    return
                self._totals["requests"] = int(self._totals.get("requests") or 0) + 1
                self._requests.append({
                    "_src": "log",
                    "_ts": ts,
                    "id": f"r_{self._totals['requests']:04d}",
                    "t": _fmt_time(ts),
                    "slot": slot_id,
                    "prompt_tokens": p_toks,
                    "cached_tokens": 0,
                    "new_prompt_tokens": p_toks,
                    "cache_hit_pct": None,
                    "prompt_tps": round(p_tps, 1) if p_tps > 0 else None,
                    "ttft_s": _r(p_toks / p_tps, 2) if p_tps > 0 and p_toks > 0 else None,
                    "gen_tokens": toks,
                    "gen_tps": round(valid_tps, 1) if valid_tps is not None else None,
                    "tpot_ms": _r(1000.0 / valid_tps, 2) if valid_tps is not None and valid_tps > 0 else None,
                    "duration_s": _r(ms / 1000.0, 2) if ms >= MIN_DECODE_SECONDS * 1000.0 else None,
                    "ms": round(ms, 1) if ms >= MIN_DECODE_SECONDS * 1000.0 else None,
                    "finish": "stop",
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
            clean_reqs = [
                {k: v for k, v in r.items() if not k.startswith("_")}
                for r in list(self._requests)[-30:][::-1]
            ]
            return {
                "engine": self._engine,
                "sampled_at": time.time(),
                "live": dict(self._live),
                "totals": dict(self._totals),
                "history": list(self._history),
                "requests": clean_reqs,
                "seqs": list(self._seqs),
                "kv_pool": dict(self._kv_pool),
                "per_pos": list(self._per_pos),
                "accept_hist": list(self._accept_hist),
                "engine_info": dict(self._engine_info),
                "hardware_ext": dict(self._hardware_ext),
            }
