"""Workload selection for the automatic model pool."""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import json
import re
import sqlite3
import time
import threading

from . import adaptive, agentbench, benchmark, catalog, hardware, quality

ALIASES = {
    "station/auto": "Automatic workload selection",
    "station/fast": "Low latency",
    "station/coding": "Coding and tool use",
    "station/reasoning": "Reasoning and analysis",
    "station/subagent": "Parallel helper",
    "station/vision": "Image input",
}


PRIORITIES = {"background": 0, "normal": 1, "high": 2}


def profile(alias, data=None):
    if alias not in ALIASES:
        raise ValueError("Unknown virtual model")
    default = "background" if alias == "station/subagent" else "normal"
    if data is None:
        data = {}
    if not isinstance(data, dict) or set(data) - {"models", "fallback", "priority", "gpu"}:
        raise ValueError("Invalid routing profile")
    models = data.get("models", [])
    priority = data.get("priority", default)
    fallback = data.get("fallback", True)
    if (not isinstance(models, list) or len(models) > 3
            or not all(isinstance(m, str) and m.strip() and m not in ALIASES for m in models)
            or len(set(models)) != len(models)):
        raise ValueError("Choose up to three distinct model IDs")
    if type(fallback) is not bool or not (fallback or models):
        raise ValueError("Restricted profiles need at least one model")
    if not isinstance(priority, str) or priority not in PRIORITIES:
        raise ValueError("Invalid priority")
    result = {"models": list(models), "fallback": fallback, "priority": priority}
    gpu = data.get("gpu", "auto")
    if gpu != "auto":
        if not isinstance(gpu, str) or not re.fullmatch(r"gpu-[0-9a-f]{20}", gpu):
            raise ValueError("Choose Auto or a GPU from the device list")
        result["gpu"] = gpu
    return result


def profiles(config):
    return {alias: profile(alias, config.routing_profiles.get(alias)) for alias in ALIASES}


def gpu_id(card):
    """Stable across CUDA index changes. Other backends expose only name and index."""
    identity = card.get("uuid") or f"{card.get('vendor')}:{hardware.gpu_key(card)}"
    return "gpu-" + hashlib.sha256(identity.encode()).hexdigest()[:20]


def desktop_reserve(card):
    """Extra headroom for compositor and application spikes, beyond current usage."""
    return 1024 if card and card.get("display_active") else 0


def helper_capacity(plan, cfg, slots):
    """Do not promise concurrent helper contexts the worker could not reserve."""
    if cfg.main_first and plan.get("subagent_fits") is False:
        return 1
    return slots


def footprint_mib(spec):
    """Catalog VRAM floors include offload. Local GGUFs only expose weight size."""
    if spec.get("min_vram_gib"):
        return spec["min_vram_gib"] * 1024
    size = spec.get("bytes") or 0
    return size / 2**20 + 512 if size else 0


def gpu_inventory(cards):
    return [dict(id=gpu_id(c), index=i, name=c.get("name") or f"GPU {i}",
                 total_mib=c.get("mem_total"), free_mib=c.get("mem_free"),
                 display_active=c.get("display_active"), desktop_reserve_mib=desktop_reserve(c))
            for i, c in sorted(cards.items())]


def assignment(alias, policy, cards):
    """Choose a stable home device. Per-model feasibility and pressure are checked separately."""
    if policy.get("gpu"):
        index = next((i for i, c in cards.items() if gpu_id(c) == policy["gpu"]), None)
        return dict(mode="manual", target=index, reason="Pinned GPU" if index is not None else "Pinned GPU unavailable")
    discrete = [i for i, card in cards.items() if hardware.is_discrete(card)]
    order = sorted(discrete or cards, key=lambda i: (-(cards[i].get("mem_total") or 0),
                                                     bool(cards[i].get("display_active")), i))
    if not order:
        return dict(mode="auto", target=None, reason="No GPU available")
    if alias == "station/subagent" and len(order) > 1:
        secondary = next((i for i in order[1:] if not cards[i].get("display_active")), order[1])
        return dict(mode="auto", target=secondary, reason="Keep the primary GPU free for main requests")
    return dict(mode="auto", target=order[0], reason="Largest VRAM capacity" if len(order) > 1 else "Primary GPU")


def capabilities(pool):
    """Snapshot only. Never load a model or query an engine for discovery."""
    from .clients import family_compat
    results = by_model(evidence(pool.config))
    with pool.changed:
        devices = pool.router._devices[1]
        result = []
        for name, route in pool.routes.items():
            item = pool._model_card_locked(name)
            spec = catalog.get_model(route.model, pool.library) or {}
            slot = pool.live.get(name)
            if slot and (slot.worker.state != "running" or pool.starting == name):
                slot = None
            cfg = slot.worker.config if slot else pool.config.for_model(route.model)
            slots = slot.plan.get("slots") if slot else route.slots
            slots = slots or cfg.slots or 1
            compat = family_compat(spec.get("family", "local"), local_meta=spec.get("local_meta"))
            build = slot.worker.engine_label if slot else None
            gpu = " + ".join(hardware.gpu_key(devices[i]) for i in slot.gpus if i in devices) if slot else None
            rows = results.get(route.model, [])
            if gpu:
                row = measured(rows, route.model, gpu, build, slots, 4096)
            else:
                # Long-context rows carry no suite results. Merge them from the same setup.
                last = next((r for r in rows if r["slots"] == slots and (not build or r["build"] == build)), None)
                row = last and measured(rows, route.model, last["gpu"], last["build"], slots, 4096)
            agent_row = next((r for r in results.get(name, []) if r.get("agent") and
                              (not build or r["build"] == build) and (not gpu or r["gpu"] == gpu)), None)
            used = slot.active + pool.waiting[name] if slot else 0
            available = max(0, slots - used) if slot else 0
            helpers = max(0, helper_capacity(slot.plan, cfg, slots) - used) if slot else 0
            result.append(dict(id=name, model=route.model, engine=spec.get("engine"),
                               state=item["ai_station"]["state"], slots=slots, free_slots=available,
                               free_helper_slots=helpers,
                               context=item.get("context_length"), live=bool(slot),
                               vision=slot.vision if slot else "image" in item["architecture"]["input_modalities"],
                               reasoning=bool(compat["reasoning"] and cfg.reasoning_mode != "off"),
                               tools=row["checks"].get("tools") if row else None,
                               quality=row.get("quality") if row else None,
                               agent=agentbench.rating(agent_row["agent"] if agent_row else None),
                               localbench=pool.router.challenge.get(name),
                               benchmark_build=row["build"] if row else None,
                               benchmark_gpu=row["gpu"] if row else None))
        virtual = []
        if pool.automatic:
            for alias, policy in profiles(pool.config).items():
                placement = assignment(alias, policy, devices)
                eligible = [r for r in result if (policy["fallback"] or r["id"] in policy["models"])
                            and (alias != "station/vision" or r["vision"])]
                if "gpu" in policy:
                    from .model_pool import backends
                    card = devices.get(placement["target"])
                    eligible = [r for r in eligible if card and backends(
                        r["model"], r["engine"], card, pool.config.for_model(r["model"]).backend)]
                virtual.append(dict(id=alias, **policy, placement=placement, candidates=len(eligible),
                                    context=max((r["context"] or 0 for r in eligible), default=0),
                                    vision=any(r["vision"] for r in eligible),
                                    reasoning=any(r["reasoning"] for r in eligible),
                                    tools=True if any(r["tools"] for r in eligible) else
                                    False if eligible and all(r["tools"] is False for r in eligible) else None))
        return {"models": result, "virtual": virtual, "gpus": gpu_inventory(devices)}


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
    structured: bool = False
    role: str = ""

    def quality_groups(self):
        yield self.kind
        if self.tools:
            yield "tools"
        if self.structured:
            yield "json"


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
    fmt = body.get("response_format")
    if fmt is None and isinstance(body.get("text"), dict):
        fmt = body["text"].get("format")
    structured = isinstance(fmt, dict) and fmt.get("type") in ("json_object", "json_schema")
    return Workload(kind, size + images*1024 + output, tools, affinity, output, structured, adaptive.role(kind, last[-4096:]))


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


def by_model(rows):
    """Ranking visits every installed model. Do not scan the complete history each time."""
    index = {}
    for row in rows:
        index.setdefault(row["model"], []).append(row)
    return index


def measured(rows, name, gpu, build, slots, context):
    matches = {}
    for row in rows:
        if row["model"] != name or row["gpu"] != gpu or (build and row["build"] != build):
            continue
        if row["slots"] == slots:
            matches.setdefault(row["size"], row)
    best = min(matches.values(), key=lambda row: abs(row["size"]-context), default=None)
    if best and not best.get("agent"):
        fields = ("model", "gpu", "slots", "engine", "build", "config", "context")
        prior = next((r for r in rows if r.get("agent") and all(r.get(k) == best.get(k) for k in fields)), None)
        if prior:
            best = dict(best, agent=prior["agent"])
    if best and not best.get("quality"):
        keys = ("model", "gpu", "slots", "engine", "build", "config", "context")
        prior = next((r for r in rows if r.get("quality") and
                      all(r.get(k) == best.get(k) for k in keys)), None)
        if prior:
            return dict(best, quality=prior["quality"])
    return best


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
    for group in task.quality_groups():
        result = quality.score(row, group)
        if result is not None:
            seconds *= 1.5 - result
    return seconds * (1 + active/slots) + (30 if active >= slots else 0)


class Router:
    def __init__(self):
        self.decisions = deque(maxlen=200)
        self.demand = adaptive.Demand()
        self.challenge = {}
        self.sticky = OrderedDict()
        self.cooldown = {}
        self._sampling = threading.Lock()
        self._devices = (0, {})

    def update_devices(self, cards, *, telemetry=False):
        if telemetry:
            # Dashboard samples omit UUIDs. Do not lose the pool inventory's device identity.
            previous = self._devices[1]
            if cards.keys() != previous.keys() or any(
                    hardware.gpu_key(c) != hardware.gpu_key(previous[i]) for i, c in cards.items()):
                return
            cards = {i: {**previous[i], **c} for i, c in cards.items()}
            for i, card in cards.items():
                if card.get("display_active") is None:
                    card["display_active"] = previous[i].get("display_active")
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

    def record(self, report, outcome, name=None, gpus=()):
        """Only routing metadata. Caller holds the pool condition."""
        self.decisions.appendleft({**report, "time": time.time(), "outcome": outcome,
                                   "selected": name, "gpus": list(gpus)})

    def rank(self, pool, task, cards, rows, *, alias=None, report=None):
        """Called under the pool condition, after sampling devices and SQLite outside it."""
        from .model_pool import backends
        from .engines import qwen4

        now = time.monotonic()
        sticky, expires = self.sticky.get(task.affinity, (None, 0))
        role = task.role or task.kind
        choices = []
        alias = alias or "station/" + task.kind
        policy = profile(alias, pool.config.routing_profiles.get(alias))
        preferred = policy["models"]
        placement = assignment(alias, policy, cards)
        pinned = policy.get("gpu")
        helper = alias == "station/subagent"
        target = placement["target"]
        if report is not None:
            report.update(alias=alias, workload=task.kind, role=role, context=task.context,
                          priority=policy["priority"], placement=placement, required_gpu=pinned, candidates=[])
        if pinned and target is None:
            return []
        results = by_model(rows)
        for name, route in pool.routes.items():
            rows = results.get(name, [])
            if name not in preferred and not policy["fallback"]:
                continue
            spec = catalog.get_model(route.model, pool.library) or {}
            slot = pool.live.get(name)
            live = slot and slot.worker.state == "running" and pool.starting != name
            if live and pinned and slot.device_ids != (pinned,):
                live = False
            plan = slot.plan if live else {}
            cfg = slot.worker.config if live else pool.config.for_model(route.model)
            if task.kind == "vision" and "image" not in pool._model_card_locked(name)["architecture"]["input_modalities"]:
                continue
            if task.kind == "reasoning" and cfg.reasoning_mode == "off":
                continue
            context = plan.get("context") or cfg.context_size or spec.get("context")
            if helper and cfg.main_first:
                context = plan.get("subagent_context") or cfg.subagent_context or context
            if context and context < task.context:
                if not plan.get("adaptive_context") or (spec.get("context") or task.context) < task.context:
                    continue
            worker_slots = max(1, plan.get("slots") or cfg.slots or 1)
            slots = helper_capacity(plan, cfg, worker_slots) if helper and live else worker_slots
            active = (slot.active if live else 0) + pool.waiting[name]
            load = 0 if live else pool.load_times.get(name, 6 if name in pool.cache.entries else 15)
            devices = [target] if pinned else list(cards)
            if live and slot.gpus:
                devices = [slot.gpus[0]]
            # Correctness can inform a cold start on another device. Never transfer its timings.
            prior = next((r for r in rows if r.get("agent")
                          and (not live or r["build"] == slot.worker.engine_label)), None)
            verdict = agentbench.rating((prior or {}).get("agent"))["label"]
            graded = next((share for share in (quality.overall(r) for r in rows)
                           if share is not None), None)
            failing = verdict == "Unsuitable" or graded is not None and graded < .6
            proven = not failing and (verdict != "Untested" or graded is not None)
            options = []
            target_reason = "incompatible GPU or benchmark result"
            for index in devices:
                gpu = cards.get(index)
                if not live and (not gpu or not backends(route.model, spec.get("engine"), gpu, cfg.backend)):
                    continue
                key = " + ".join(hardware.gpu_key(cards[i]) for i in slot.gpus if i in cards) if live else hardware.gpu_key(gpu)
                build = slot.worker.engine_label if live else None
                row = measured(rows, name, key, build, worker_slots, task.context)
                if row and (row["checks"].get("no_loop") is False or row["checks"].get("answer") is False
                            or task.tools and row["checks"].get("tools") is False):
                    continue
                seconds = cost(task, spec, row, active, slots, load)
                free = (gpu or {}).get("mem_free") or 0
                needed = footprint_mib(spec)
                desktop = desktop_reserve(gpu)
                budget = free - pool.reserve - desktop
                tight = not live and budget < needed
                offload = None
                if (tight and gpu.get("vendor") == "nvidia" and qwen4.is_ista_profile(route.model)
                        and budget >= 4.5 * 1024):
                    # ISTA can move experts into host RAM. The catalog tier alone
                    # overstates the GPU minimum, especially on desktop cards.
                    estimate = qwen4.plan_ista(cfg, route.model, dict(gpu, mem_free=budget))
                    if (estimate["ok"] and estimate["needed_mib"] <= budget
                            and estimate["context"] >= task.context):
                        tight = False
                        offload = estimate["cpu_layers"]
                undersized = tight and (gpu.get("mem_total") or 0) < needed
                if tight:
                    seconds += 20
                if gpu and gpu.get("util") is not None:
                    seconds += gpu["util"]/10
                reasons = ["resident" if live else "parked" if name in pool.cache.entries else "cold",
                           f"{active}/{slots} slots busy", "measured" if row else "estimated"]
                agent = (row or {}).get("agent")
                same_setup = bool(agent)
                if not agent and prior and role in adaptive.SIGNALS:
                    if not row or all(row.get(k) == prior.get(k) for k in ("engine", "build", "config")):
                        agent = prior["agent"]
                        reasons.append("Agent accuracy from another setup")
                seconds = adaptive.adjust(seconds, role, self.challenge.get(name), agent, reasons, same_setup=same_setup)
                weak = role in adaptive.SIGNALS and agentbench.rating(agent)["label"] == "Unsuitable"
                if weak:
                    reasons.append("Agent unsuitable")
                reliability = self.demand.factor(name, role)
                if reliability > 1:
                    reasons.append("Recent transport failures")
                    seconds *= reliability
                if offload is not None:
                    reasons.append(f"ISTA fits with {offload} expert layers on CPU")
                if desktop:
                    reasons.append(f"desktop GPU · {desktop} MiB extra reserve")
                if row and row.get("quality"):
                    for group in task.quality_groups():
                        score = quality.score(row, group)
                        if score is not None:
                            reasons.append(f"{group} quality {score:.0%}")
                if active >= slots:
                    reasons.append("queued")
                # Keep the home GPU stable across small sampling fluctuations. Allow a
                # cold request to use another card if the home device is under pressure.
                busy = not live and (((gpu or {}).get("util") or 0) >= 90 or
                                     any(s.active and index in s.gpus for s in pool.live.values()))
                if index == target:
                    if tight:
                        target_reason = "limited VRAM on target"
                    elif busy:
                        target_reason = "target GPU busy"
                if pinned:
                    reasons.append("manual GPU pin")
                elif live:
                    reasons.append("reuse loaded GPU")
                elif index == target:
                    reasons.append("automatic profile GPU")
                integrated = not live and not hardware.is_discrete(gpu)
                options.append(((undersized, tight, integrated, busy, index != target, seconds, -free, index), reasons, weak))
            if options:
                best, reasons, weak = min(options)
                seconds, _, idx = best[-3:]
                if not live and not pinned and idx != target:
                    reasons.append("alternate GPU: " + target_reason)
                pin = sticky == name and expires > now
                cooling = self.cooldown.get(name, 0) > now
                preference = preferred.index(name) if name in preferred else len(preferred)
                if name in preferred:
                    reasons.insert(0, f"preference {preference+1}")
                if pin:
                    reasons.insert(0, "session affinity")
                if cooling:
                    reasons.insert(0, "failure cooldown")
                # For helpers prefer a spare slot over a new load. If a cold model
                # would spill off the target, try a fitting model there first.
                saturated = live and active >= slots
                share = helper and live and slots > 1 and not saturated
                if share:
                    reasons.insert(0, "reuse free subagent slot")
                tight = best[1]
                if tight:
                    reasons.append("estimated VRAM exceeds free budget")
                capacity = 1
                if share:
                    capacity = 0
                elif helper and (saturated or tight):
                    capacity = 3
                elif helper and not live and idx != target:
                    capacity = 2
                elif tight and not pinned and desktop_reserve(cards.get(target)):
                    capacity = 2
                # Fitting the helper GPU is no reason to answer with a model that failed the
                # suites, or with an untested one while the profile names tested choices.
                if helper and name not in preferred and (failing or preferred and not proven and not live):
                    capacity = 4
                    reasons.append("failed local quality checks" if failing else "not tested yet, last resort")
                key = (cooling, capacity, not pin, weak, preference, seconds, name)
                choices.append((key, name, idx, reasons))
        ranked = sorted(choices)[:3]
        if helper and ranked and preferred and ranked[0][1] != preferred[0]:
            key, _, idx, reasons = ranked[0]
            if key[1] == 1 and idx == target and "cold" in reasons:
                reasons.append("helper fits target GPU budget")
        if report is not None:
            report["candidates"] = [dict(model=name, gpu=idx, cost=round(key[-2], 3), reasons=reasons)
                                    for key, name, idx, reasons in ranked]
        return [(name, idx) for _, name, idx, _ in ranked]
