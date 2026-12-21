"""Workload selection for the automatic model pool."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import re
import sqlite3
import time
import threading

from . import benchmark, catalog, hardware

ALIASES = {
    "station/auto": "Automatic workload selection",
    "station/fast": "Low latency",
    "station/coding": "Coding and tool use",
    "station/reasoning": "Reasoning and analysis",
    "station/subagent": "Parallel helper",
    "station/vision": "Image input",
}


def card(name, created):
    return {"id": name, "name": ALIASES[name], "object": "model", "created": created,
            "owned_by": "ai-station", "status": {"value": "virtual"},
            "ai_station": {"virtual": True}, "architecture": {
                "input_modalities": ["text", "image"] if name in ("station/auto", "station/vision") else ["text"],
                "output_modalities": ["text"]}}


@dataclass(frozen=True)
class Workload:
    kind: str
    context: int
    tools: bool
    affinity: bytes | None
    output: int


def workload(body, session=None):
    """Estimate input size without counting base64 image data as text tokens."""
    alias = body["model"]
    kind = alias.split("/")[1]
    inputs = body.get("messages", body.get("input", body.get("prompt", "")))
    images = size = 0
    first = last = ""
    for item in inputs if isinstance(inputs, list) else [inputs]:
        msg = item if isinstance(item, dict) else {"content": item}
        content = msg.get("content", msg)
        size += 8
        for part in content if isinstance(content, list) else [content]:
            if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image"):
                images += 1
                continue
            text = part if isinstance(part, str) else json.dumps(part, ensure_ascii=False)
            size += len(text.encode("utf8")) // 3
            if msg.get("role", "user") == "user":
                first = first or text
                last = text
        if msg.get("tool_calls"):
            size += len(json.dumps(msg["tool_calls"])) // 3
    for field in ("tools", "functions", "instructions", "response_format"):
        if body.get(field):
            size += len(json.dumps(body[field], ensure_ascii=False).encode("utf8")) // 3
    tools = bool(body.get("tools") or body.get("functions"))
    if images:
        kind = "vision"
    elif kind == "auto":
        if tools or re.search(r"\b(code|debug|python|refactor|implement\w*|unittest|programmier\w*)\b|\x60{3}", last[-4096:], re.I):
            kind = "coding"
        elif body.get("reasoning_effort") or body.get("reasoning") or re.search(
                r"\b(analy[sz]\w*|reasoning|prove|beweise|begründe)\b", last[-4096:], re.I):
            kind = "reasoning"
        else:
            kind = "fast"
    key = session or body.get("prompt_cache_key") or first
    affinity = hashlib.sha256((alias + "\0" + key).encode()).digest() if isinstance(key, str) and key else None
    output = next((body[k] for k in ("max_completion_tokens", "max_output_tokens", "max_tokens")
                   if type(body.get(k)) is int and body[k] > 0), 256)
    return Workload(kind, size + images*1024 + output, tools, affinity, output)


def can_see(engine, assets, cfg, cmd):
    if not cfg.vision:
        return False
    if engine == "basalt":
        return "--vision" in cmd and cmd[cmd.index("--vision")+1] != "off"
    return engine == "q27" or bool(assets.get("mmproj_path") or assets.get("vision_path"))


def evidence(config):
    try:
        return benchmark.history(benchmark.history_path(config))
    except (OSError, sqlite3.Error, ValueError):
        return []


def measured(rows, name, gpu, build, slots, context):
    matches = {}
    for row in rows:
        if row["model"] != name or row["gpu"] != gpu or (build and row["build"] != build):
            continue
        if row["slots"] == slots:
            matches.setdefault(row["size"], row)
    return min(matches.values(), key=lambda row: abs(row["size"]-context), default=None)


def cost(task, spec, row, active, slots, load):
    """Approximate seconds for latency, then reward workload-specific evidence."""
    decode = (row or {}).get("decode") or 35
    ttft = (row or {}).get("ttft")
    seconds = load + (ttft if ttft is not None else 2) + min(task.output, 1024)/decode
    if task.kind == "subagent" and row and row.get("parallel_tps"):
        seconds = load + 256/row["parallel_tps"]
    if task.kind in ("coding", "reasoning") and row:
        result = row["checks"].get(task.kind)
        if result is True:
            seconds *= .5
        elif result is False:
            seconds += 45
    if task.kind == "coding":
        if row and row["checks"].get("tools") and benchmark.verified(row):
            seconds *= .2
        if "cod" in str(spec.get("best_for", "")).lower():
            seconds *= .75
    if task.kind == "reasoning":
        if spec.get("family") in ("qwen4", "qwen38", "glm5", "mistral5", "gemma4"):
            seconds *= .45
        if row and benchmark.verified(row):
            seconds *= .6
    if row and any(row["checks"].get(k) is False for k in benchmark.CORE):
        seconds += 60
    return seconds * (1 + active/slots) + (30 if active >= slots else 0)


class Router:
    def __init__(self):
        self.sticky = OrderedDict()
        self.cooldown = {}
        self._sampling = threading.Lock()
        self._devices = (0, {})

    def update_devices(self, cards):
        if cards:
            self._devices = (time.monotonic(), cards)

    def devices(self):
        from .model_pool import pool_cards
        # Desktop telemetry normally supplies this. Headless requests share a short-lived
        # sample for ranking only. The pool still rechecks free memory before each launch.
        with self._sampling:
            sampled, cards = self._devices
            if time.monotonic() - sampled > 2 or not cards:
                cards = pool_cards()
                self.update_devices(cards)
            return cards

    def success(self, task, name):
        self.cooldown.pop(name, None)
        if task.affinity:
            self.sticky[task.affinity] = (name, time.monotonic()+1800)
            self.sticky.move_to_end(task.affinity)
            if len(self.sticky) > 512:
                self.sticky.popitem(last=False)

    def failed(self, name):
        self.cooldown[name] = time.monotonic()+30

    def rank(self, pool, task, cards, rows):
        """Called under the pool condition, after sampling devices and SQLite outside it."""
        from .model_pool import backends

        now = time.monotonic()
        sticky, expires = self.sticky.get(task.affinity, (None, 0))
        choices = []
        for name, route in pool.routes.items():
            spec = catalog.get_model(route.model, pool.library) or {}
            slot = pool.live.get(name)
            live = slot and slot.worker.state == "running" and pool.starting != name
            plan = slot.plan if live else {}
            cfg = slot.worker.config if live else pool.config.for_model(route.model)
            if task.kind == "vision" and not (slot.vision if live else cfg.vision and (
                    spec.get("engine") in ("basalt", "q27", "strata", "llama_local", "llama_qwen4")
                    or spec.get("mmproj"))):
                continue
            if task.kind == "reasoning" and cfg.reasoning_mode == "off":
                continue
            context = plan.get("context") or cfg.context_size or spec.get("context")
            if task.kind == "subagent" and cfg.main_first:
                context = plan.get("subagent_context") or cfg.subagent_context or context
            if context and context < task.context:
                continue
            slots = max(1, plan.get("slots") or cfg.slots or 1)
            active = (slot.active if live else 0) + pool.waiting[name]
            load = 0 if live else pool.load_times.get(name, 6 if name in pool.cache.entries else 15)
            devices = [slot.gpus[0]] if live and slot.gpus else list(cards)
            options = []
            for index in devices:
                gpu = cards.get(index)
                if not live and (not gpu or not backends(route.model, spec.get("engine"), gpu, cfg.backend)):
                    continue
                key = " + ".join(hardware.gpu_key(cards[i]) for i in slot.gpus if i in cards) if live else hardware.gpu_key(gpu)
                build = slot.worker.engine_label if live else None
                row = measured(rows, name, key, build, slots, task.context)
                if row and (row["checks"].get("no_loop") is False or row["checks"].get("answer") is False
                            or task.tools and row["checks"].get("tools") is False):
                    continue
                seconds = cost(task, spec, row, active, slots, load)
                free = (gpu or {}).get("mem_free") or 0
                needed = (spec.get("min_vram_gib") or 0)*1024
                if not live and free < needed + pool.reserve:
                    seconds += 20
                if gpu and gpu.get("util") is not None:
                    seconds += gpu["util"]/10
                options.append((seconds, -free, index))
            if options:
                seconds, _, idx = min(options)
                pin = sticky == name and expires > now
                choices.append(((self.cooldown.get(name, 0) > now, not pin, seconds, name), name, idx))
        return [(name, idx) for _, name, idx in sorted(choices)[:3]]
