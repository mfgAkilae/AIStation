"""Empirical single-device tuning. Only validated launch recipes can serve requests."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import statistics
import time

from . import agentbench, catalog
from .config import Config, KV_CACHE_CHOICES, NATIVE_MAX_CONTEXT


GOALS = ("Interactive", "Coding", "Multi Agent", "Long Context", "Desktop Friendly")
CONTEXTS = (8192, 32768, 131072, 524288, 1048576)
# Results from other methods stay on disk but no longer apply. Version 1 took single samples,
# version 2 trusted a single launch.
METHOD = 3
SAMPLES = 3
MARGIN = .05
# Growing sessions would need a reload, so a smaller context has to pay for itself.
SHRINK_MARGIN = .25
FREE_MARGIN = 1024


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def samples(config):
    path = config.save_path().with_suffix(".tuning-probes.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(data, list) or not 1 <= len(data) <= 8 or not all(
        isinstance(p, dict) and isinstance(p.get("prompt"), str) and len(p["prompt"]) <= 16384
        and isinstance(p.get("expected"), list) and len(p["expected"]) == 4
        and (p.get("fields") is None or isinstance(p["fields"], list) and len(p["fields"]) == 4
             and all(isinstance(f, str) for f in p["fields"])) for p in data
    ):
        raise ValueError("Invalid LocalBench tuning probes")
    return data


def candidates(config, model, engine, limit, max_context):
    cfg = config.for_model(model)
    saved = config.model_settings.get(model, {})
    default = Config()

    def adjustable(key):
        return key not in saved and getattr(cfg, key) == getattr(default, key)

    yield {}
    if cfg.autotune_mode == "custom" or cfg.extra_args or cfg.main_first:
        return
    if adjustable("slots"):
        for n in (2, 4, 8):
            if n <= limit:
                yield {"slots": n}
    if adjustable("context_size"):
        for size in CONTEXTS:
            if size <= (max_context or NATIVE_MAX_CONTEXT):
                yield {"context_size": size}
    kv, values = {
        "basalt": ("basalt_kv", ("int8", "fp8", "fp16")),
        "strata": ("strata_kv", ("int8", "k8v4")),
        "q27": ("q27_kv", ("fp8", "nvfp4")),
    }.get(engine, ("kv_cache", ("q8_0/q8_0", "q4_0/q4_0")))
    if engine == "strata" and catalog.family_of(model) == "muse":
        kv, values = "glimmer_kv", ("q8_0", "q4_1")
    if adjustable(kv):
        for value in values:
            if getattr(cfg, kv) != value:
                yield {kv: value}
    if adjustable("spec_enabled") and not cfg.drafter_override and all(
            adjustable(key) for key in ("gemma_spec_mode", "basalt_drafter", "strata_drafting", "q27_spec")):
        yield {"spec_enabled": False}
    if engine.startswith("llama"):
        yield {"batch": 1024}
        yield {"ubatch": 128}
        yield {"batch": 512, "ubatch": 128}
        yield {"offload": 4}
        yield {"offload": 12}
        if adjustable("reasoning_budget") and cfg.reasoning_mode != "off":
            for value in (256, 1024):
                yield {"reasoning_budget": value}


def configure(cfg, patch):
    trial = copy.copy(cfg)
    for k, v in patch.items():
        if k not in ("batch", "ubatch", "offload"):
            setattr(trial, k, v)
    return trial


def restore(cfg, shape):
    """Reproduce the measured launch when automatic buffer choices fluctuate."""
    cfg = copy.copy(cfg)
    cfg.slots = shape["slots"]
    cfg.context_size = shape["context"]
    kv = shape.get("kv_label")
    if cfg.kv_cache == "auto" and kv in KV_CACHE_CHOICES:
        cfg.kv_cache = kv
    return cfg


def adjust_command(launch, patch, spec):
    """Only reduce existing buffer sizes or GPU residency relative to a fitting plan."""
    cmd, plan = launch["cmd"], launch["plan"]

    def set_flag(flag, value):
        if flag not in cmd:
            raise ValueError("Unsupported option")
        cmd[cmd.index(flag)+1] = str(value)

    for key, flag in (("batch", "--batch-size"), ("ubatch", "--ubatch-size")):
        if key in patch:
            if flag not in cmd or int(cmd[cmd.index(flag)+1]) < patch[key]:
                raise ValueError("Buffer would exceed planner allowance")
            set_flag(flag, patch[key])
            plan[key+"_size"] = patch[key]
    if "--batch-size" in cmd and "--ubatch-size" in cmd:
        if int(cmd[cmd.index("--batch-size")+1]) < int(cmd[cmd.index("--ubatch-size")+1]):
            raise ValueError("Microbatch exceeds batch")
    if "offload" in patch:
        if launch["engine"] == "llama_qwen4":
            from .engines.qwen4 import EXPERT_LAYERS
            n = min(EXPERT_LAYERS, int(plan.get("cpu_layers") or 0) + patch["offload"])
            if "--n-cpu-moe" in cmd:
                set_flag("--n-cpu-moe", n)
            else:
                cmd.extend(["--n-cpu-moe", str(n)])
        else:
            layers = int(spec.get("layers") or ((spec.get("local_meta") or {}).get("geometry") or {}).get("block_count") or 0)
            if layers <= patch["offload"] or "--n-gpu-layers" not in cmd:
                raise ValueError("No compatible layer control")
            n = patch["offload"]
            set_flag("--n-gpu-layers", min(int(cmd[cmd.index("--n-gpu-layers")+1]), layers-n))
        plan["cpu_layers"] = n


def effective(launch):
    plan, cmd = launch["plan"], launch["cmd"]
    fields = ("slots", "context", "kv_k", "kv_v", "kv_label", "spec_type", "cpu_layers")
    shape = {k: plan.get(k) for k in fields}
    for flag in ("--batch-size", "--ubatch-size", "--reasoning-budget", "--spec", "--kv",
                 "--n-cpu-moe", "--n-gpu-layers", "--spec-type", "--cache-type-k", "--cache-type-v"):
        if flag in cmd:
            shape[flag] = cmd[cmd.index(flag)+1]
    return shape


def stamp(path):
    try:
        st = Path(path).stat()
        return [st.st_size, st.st_mtime_ns]
    except (OSError, TypeError):
        return None


def _engine_stamp(launch):
    engine = launch.get("engine") or ""
    assets = launch.get("assets") or {}
    plan = launch.get("plan") or {}
    raw = assets.get("engine_path")
    candidates = []
    if raw:
        path = Path(raw)
        if engine == "basalt":
            from .engines import basalt
            candidates.append(basalt.binary(path))
        elif engine == "strata":
            from .engines import strata
            pkg_exe = (plan.get("strata_pkg") or {}).get("exe")
            route = assets.get("strata_route") or plan.get("strata_route")
            if pkg_exe:
                candidates.append(path / pkg_exe)
            if route == "glimmer":
                candidates.append(path / ("strata-glimmer.exe" if os.name == "nt" else "strata-glimmer"))
            elif route == "main":
                candidates.append(path / strata.main_engine_exe_name())
                candidates.append(path / strata.engine_exe_name())
            else:
                candidates.append(path / strata.engine_exe_name())
                candidates.append(path / strata.main_engine_exe_name())
        elif engine == "q27":
            from .engines import q27
            candidates.append(q27.q27_library_path(path))
        if not path.is_dir():
            candidates.append(path)
    cmd = launch.get("cmd") or []
    if cmd:
        candidates.append(Path(cmd[0]))
    for cand in candidates:
        if not cand.is_dir():
            stamped = stamp(cand)
            if stamped is not None:
                return stamped
    return None


def _weight_stamps(launch):
    from .model_pool import weight_paths
    assets = launch.get("assets") or {}
    paths = list(weight_paths(assets, launch.get("plan")))
    ple = assets.get("ple_path")
    if ple:
        ple_path = Path(ple)
        if ple_path not in paths:
            paths.append(ple_path)
    if not paths:
        return None
    return [[str(p), stamp(p)] for p in paths]


def revision(pool, name):
    cfg = pool.config.for_model(name)
    return digest([cfg.effective_model_values(name), pool.config.model_settings.get(name),
                   pool.reserve, bool(getattr(pool.config, "vulkan_flat_vram", False)), pool.tuner.probes])


def scope(pool, name, card, launch, backend):
    from .routing import gpu_id
    return dict(model=name, device=gpu_id(card), gpu=card["name"], desktop=bool(card.get("display_active")),
                build=launch["engine_label"], engine=launch["engine"], backend=backend,
                stamp=_engine_stamp(launch), weights=_weight_stamps(launch),
                revision=revision(pool, name))


class Store:
    def __init__(self, config):
        self.path = config.save_path().with_suffix(".tuning.sqlite3")
        self.enabled = True
        self.results = {}
        self.probes = []
        self.pending = {}
        self.partial = {}
        self.not_before = time.monotonic() + 180
        self.error = ""
        try:
            self.probes = samples(config)
            if self.path.is_file():
                with closing(sqlite3.connect(self.path)) as db:
                    has_table = db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tuning'"
                    ).fetchone()
                    if has_table:
                        for key, raw in db.execute("SELECT id, data FROM tuning"):
                            record = json.loads(raw)
                            if record.get("method", 1) != METHOD:
                                continue
                            scope_key = record["scope"]
                            required = {"model", "device", "build", "revision", "desktop"}
                            if (not required.issubset(scope_key) or key != digest(scope_key)
                                    or not isinstance(record["time"], (int, float))
                                    or not isinstance(record["winners"], dict)):
                                raise ValueError("Invalid tuning record")
                            self.results[key] = record
        except (KeyError, TypeError, ValueError, sqlite3.Error, OSError, RecursionError):
            self.results.clear()
            self.error = "Unable to read tuning data. Check the LocalBench probes and tuning database."
            self.enabled = False

    def check_updates(self, routes):
        latest = {}
        for result in sorted(self.results.values(), key=lambda r: r["time"]):
            s = result["scope"]
            latest[s["model"]] = s
        for name, old in latest.items():
            if name in routes and routes[name].build and routes[name].build != old["build"]:
                self.pending[name] = old["device"]

    def save(self, data):
        data = dict(data, method=METHOD)
        key = digest(data["scope"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS tuning(id TEXT PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("INSERT OR REPLACE INTO tuning VALUES (?, ?)", (key, json.dumps(data, allow_nan=False)))
        self.results[key] = copy.deepcopy(data)

    def summaries(self):
        return sorted(list(self.results.values()), key=lambda r: r["time"], reverse=True)[:30]


def goal(role, context, slots, desktop):
    if context > 32768:
        return "Long Context"
    if slots > 1 or role == "subagent":
        return "Multi Agent"
    if role in ("coding", "review", "debug", "orchestrate", "reasoning"):
        return "Coding"
    return "Desktop Friendly" if desktop else "Interactive"


def improves(row, base, profile):
    """A challenger must beat the untouched launch by more than either one's own noise."""
    if row is base or not base.get("ok"):
        return True
    if profile == "Desktop Friendly":
        return base.get("free") is None or row["free"] - base["free"] >= FREE_MARGIN
    if profile == "Long Context" and row["context"] != base["context"]:
        return row["context"] > base["context"]
    if profile == "Coding" and row["quality"] != base["quality"]:
        return row["quality"] > base["quality"]
    if profile == "Multi Agent":
        if not base.get("parallel"):
            return True
        gain, noise = row["parallel"] / base["parallel"] - 1, "parallel_spread"
    else:
        gain, noise = 1 - row["latency"] / base["latency"], "latency_spread"
    needed = max(MARGIN, row.get(noise) or 0, base.get(noise) or 0)
    if row["context"] < base["context"]:
        needed = max(needed, SHRINK_MARGIN)
    return gain > needed


def merge(row, other, favor):
    """Combine two launches of one setup. They differ more than repeated requests in either one.

    The unchanged launch keeps its better numbers and a challenger its worse ones.
    """
    better = max if favor else min
    if (other["latency"] < row["latency"]) == favor:
        row.update({k: other[k] for k in ("latency", "latency_spread", "decode")})
    if row.get("parallel") and other.get("parallel") and (other["parallel"] > row["parallel"]) == favor:
        row.update({k: other[k] for k in ("parallel", "parallel_spread")})
    if row.get("free") is not None and other.get("free") is not None:
        row["free"] = better(row["free"], other["free"])
    row["quality"] = better(row["quality"], other["quality"])
    row["ok"] = better(row["ok"], other["ok"])
    row["launches"] = 2


def select(rows, profile, base=None):
    def rank(r):
        latency = r["latency"]
        if profile == "Multi Agent":
            return -r["parallel"], latency
        if profile == "Long Context":
            return -r["context"], latency
        if profile == "Desktop Friendly":
            return -r["free"], latency
        if profile == "Coding":
            return -r["quality"], latency
        return (latency,)

    eligible = [r for r in rows if r.get("ok") and
                (profile != "Multi Agent" or r.get("parallel")) and
                (profile != "Desktop Friendly" or r.get("free") is not None) and
                (base is None or improves(r, base, profile))]
    return min(eligible, key=rank, default=None)


def replay(pool, name, cfg, cards, launch, role, context, slots):
    """Replan on fresh telemetry, never copy a command from a previous run."""
    from .model_pool import prepare
    store = pool.tuner
    if not store.enabled or not store.results or len(cards) != 1 or not launch.get("engine_label"):
        return None
    key = scope(pool, name, cards[0], launch, cfg.backend)
    result = store.results.get(digest(key))
    profile = goal(role, context, slots, key["desktop"])
    row = (result or {}).get("winners", {}).get(profile)
    if not row or row["context"] < context or row["slots"] < slots:
        return None
    route = pool.routes[name]
    spec = catalog.get_model(route.model, pool.library) or {}
    patch = row["patch"]
    if patch not in list(variants(pool, name, spec)):
        return None
    new = configure(cfg, patch)
    if (row["shape"].get("slots") != row["slots"] or row["shape"].get("context") != row["context"]
            or not 1 <= row["slots"] <= 8 or not 8192 <= row["context"] <= NATIVE_MAX_CONTEXT):
        return None
    original = pool.config.for_model(name)
    if original.context_size and original.context_size != row["context"]:
        return None
    new = restore(new, row["shape"])
    verified = prepare(new, route, pool.library, cards, pool.reserve)
    adjust_command(verified, patch, spec)
    if effective(verified) != row["shape"] or scope(pool, name, cards[0], verified, new.backend) != key:
        return None
    verified["plan"].update(measured_profile=profile, adaptive_context=not original.context_size and not original.main_first)
    return new, verified


def variants(pool, name, spec):
    from .model_pool import slot_limit
    engine = spec["engine"]
    yield from candidates(pool.config, name, engine, slot_limit(name, engine), spec.get("context"))


def probe(worker, cancel, size, number=0):
    from . import benchmark as b
    # Change the prefix so parallel workers cannot reuse the serial prefix cache.
    prompt = f"Trial {number}. " + b.prompt(size)
    result = b.request(worker, cancel, [b.user(prompt)], stream=True, max_tokens=1536,
                       stream_options={"include_usage": True})
    if not all(result.get(k) for k in ("stream", "answer", "no_loop", "outputs", "decode")):
        raise b.Inconclusive("Incomplete recall or timing probe")
    return result


def repeat(measurement):
    """Median and relative spread of independent samples. Very slow setups stop after two."""
    values, started = [], time.monotonic()
    while len(values) < SAMPLES and (len(values) < 2 or time.monotonic() - started < 90):
        values.append(measurement(len(values)))
    middle = statistics.median(values)
    return middle, round((max(values)-min(values)) / middle, 4), len(values)


def screen(slot, patch, shape, opt):
    from . import benchmark as b
    worker = slot.worker
    context, slots = shape["context"], shape["slots"] or 1
    if not context or context < 8192 or slots > 8:
        raise ValueError("Unsupported benchmark dimensions")
    serial = []

    def latency(n):
        # Numbered prefixes keep the prefix cache from answering repeated samples.
        sample = probe(worker, opt.cancel, 4096, 100*n)
        serial.append(sample)
        return (sample["visible"] or sample["ttft"]) + 128/sample["decode"]

    def throughput(n):
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=slots) as executor:
            jobs = [executor.submit(probe, worker, opt.cancel, 4096, 100*n+i+1) for i in range(slots)]
            return sum(job.result()["outputs"] for job in jobs) / max(.001, time.monotonic()-start)

    # The first request after a load fills caches. Its delay says nothing about the settings.
    probe(worker, opt.cancel, 4096, 99)
    with b.Sensors(opt.station, slot.gpus) as sensors:
        seconds, spread, taken = repeat(latency)
        parallel, parallel_spread, _ = repeat(throughput) if slots > 1 else (None, None, 0)
    checks = {k: b.check(worker, opt.cancel, k) for k in ("json", "tools", "coding", "reasoning")}
    return dict(patch=patch, shape=shape, context=context, slots=slots, checks=checks,
                ok=checks["json"] and checks["tools"], quality=sum(checks.values()),
                latency=round(seconds, 4), latency_spread=spread, samples=taken,
                decode=statistics.median(s["decode"] for s in serial),
                parallel=parallel, parallel_spread=parallel_spread,
                free=sensors.metrics(sum(s["outputs"] for s in serial)).get("free"))


def local_match(value, expected):
    """Match the integer and letter sequence representations in Challenge 2.1."""
    if agentbench.same(value, expected):
        return True
    if isinstance(value, str):
        value = value.strip()
        if type(expected) in (str, int):
            return value == str(expected)
        if isinstance(expected, list) and all(isinstance(s, str) and len(s) == 1 for s in expected):
            return "".join(value.split()) == "".join(expected)
    if isinstance(expected, str):
        if type(value) is int:
            return str(value) == expected
        if isinstance(value, list) and all(isinstance(s, str) and len(s) == 1 for s in value):
            return "".join(value) == expected
    return type(value) is float and type(expected) is int and value == expected


def answer_fields(text, names=None):
    """Read an answer array, or an object with the requested field names."""
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw[3:-3].removeprefix("json").strip()
    try:
        answer = json.loads(raw)
    except (json.JSONDecodeError, RecursionError):
        return []
    if names and isinstance(answer, list) and len(answer) == 1 and isinstance(answer[0], dict):
        answer = answer[0]
    if names and isinstance(answer, dict):
        return [answer.get(name) for name in names]
    return answer if isinstance(answer, list) else []


def validate(slot, store, opt, decode=100):
    from . import benchmark as b
    agent = agentbench.run(slot.worker, opt.cancel)
    rating = agentbench.rating(agent)
    hits = 0
    # Reasoning models spend thousands of tokens here. Leave room for the prompt and
    # stay within the request timeout on slow setups.
    context = (getattr(slot, "plan", None) or {}).get("context") or 10240
    budget = int(max(1024, min(8192, context - 2048, 120*decode)))
    for task in store.probes:
        try:
            reply = b.request(slot.worker, opt.cancel, [b.user(task["prompt"])], max_tokens=budget)
        except (b.Inconclusive, OSError):
            continue
        hits += sum(local_match(value, expected) for value, expected in
                    zip(answer_fields(reply["content"], task.get("fields")), task["expected"]))
    return dict(agent=rating, local=hits, fields=len(store.probes)*4,
                tools=agent["tasks"]["tools"]["passed"] is True)


def acceptable(row, baseline):
    result = row["validation"]
    return (row["ok"] and result["tools"] and result["agent"]["scored"] >= 4
            and result["agent"]["passed"] >= max(3, baseline["agent"]["passed"])
            and result["local"] >= baseline["local"]
            and row["quality"] >= baseline.get("quality", 0))


def _trial_kwargs(opt):
    return {"allow_evict": True} if getattr(opt, "idle_run", None) is False else {}


def tune(pool, name, device, opt):
    """Screen one axis at a time and validate finalists against the unchanged launch."""
    from . import benchmark as b
    if not device:
        raise ValueError("Select an available GPU for tuning")
    store = pool.tuner
    spec = catalog.get_model(pool.routes[name].model, pool.library) or {}
    options = list(variants(pool, name, spec))
    work = store.partial.get((name, device))
    if work:
        # An earlier run was interrupted. Continue only if the unchanged launch is identical.
        with pool.tuning_trial(name, device, {}, opt.cancel, work["seen"], **_trial_kwargs(opt)) as (slot, key, _):
            if slot or key != work["scope"]:
                work = None
        store.partial.pop((name, device))
    work = work or dict(scope=None, rows=[], seen=set(), failed=[], tried=[])
    try:
        compare(pool, name, device, opt, options, work)
    except b.Cancelled:
        if work["rows"]:
            store.partial[name, device] = work
        raise


def compare(pool, name, device, opt, options, work):
    from . import benchmark as b
    store = pool.tuner
    rows, seen, failed = work["rows"], work["seen"], work["failed"]
    scope_key = work["scope"]
    trial_kw = _trial_kwargs(opt)

    def progress(label):
        if opt.cancel.is_set() or pool.closing.is_set():
            raise b.Cancelled
        opt.progress = f"{name} · {label}"

    for index, patch in enumerate(options):
        if patch in work["tried"]:
            continue
        progress(f"Autotune {index+1}/{len(options)} · {patch or 'baseline'}")
        try:
            with pool.tuning_trial(name, device, patch, opt.cancel, seen, **trial_kw) as (slot, key, shape):
                if slot:
                    if scope_key is None:
                        scope_key = work["scope"] = key
                    if scope_key != key:
                        raise b.Cancelled
                    row = screen(slot, patch, shape, opt)
                    if not patch:
                        progress("Validating baseline")
                        row["validation"] = validate(slot, store, opt, row["decode"])
                    seen.add(digest(shape))
                    rows.append(row)
        except (RuntimeError,) + b.ERRORS as exc:
            if not patch:
                raise
            failed.append(dict(patch=patch, reason=b.issue_message(exc)))
        work["tried"].append(patch)
    base = next(r for r in rows if not r["patch"])
    if base["ok"] and "launches" not in base and any(
            (select(rows, profile, base) or base) is not base for profile in GOALS):
        # The unchanged launch always runs first. Do not let one slow start decide.
        progress("Measuring the unchanged launch again")
        with pool.tuning_trial(name, device, {}, opt.cancel, expected=base["shape"], **trial_kw) as (slot, key, shape):
            if key != scope_key:
                raise b.Cancelled
            if shape != base["shape"]:
                raise ValueError("Measured settings no longer fit")
            merge(base, screen(slot, {}, shape, opt), True)
    progress("Comparing configurations")
    baseline = dict(base["validation"], quality=base["quality"])
    winners = {}
    for profile in GOALS:
        available = [r for r in rows if r["ok"]]
        while available:
            # Once the unchanged launch is ruled out, any validated setup is an improvement.
            rival = base if any(r is base for r in available) else None
            row = select(available, profile, rival)
            if not row:
                break
            progress(f"Validating {profile}")
            try:
                if "validation" not in row or profile == "Long Context":
                    with pool.tuning_trial(name, device, row["patch"], opt.cancel, expected=row["shape"], **trial_kw) as (slot, key, shape):
                        if key != scope_key:
                            raise b.Cancelled
                        if row is not base and "launches" not in row:
                            merge(row, screen(slot, row["patch"], shape, opt), False)
                            if select(available, profile, rival) is not row:
                                continue
                        if profile == "Long Context":
                            long = probe(slot.worker, opt.cancel, row["context"]-2048)
                            if (long["inputs"] or 0) < .7*row["context"]:
                                raise ValueError("Unverified context length")
                            row["tested_tokens"] = long["inputs"]
                        if "validation" not in row:
                            row["validation"] = validate(slot, store, opt, base["decode"])
                if acceptable(row, baseline):
                    winners[profile] = row
                    break
                row["ok"] = False
            except (RuntimeError,) + b.ERRORS as exc:
                failed.append(dict(patch=row["patch"], reason=b.issue_message(exc)))
                if profile != "Long Context":
                    row["ok"] = False
            available.remove(row)
    progress("Saving validated profiles")
    if not winners or scope_key is None:
        raise b.Inconclusive("No compatible configuration passed validation")
    store.save(dict(scope=scope_key, time=time.time(), winners=winners, trials=rows, failed=failed))
