"""Local, opt-in benchmarks. Only synthetic requests and numeric results leave the runner."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import http.client
import json
import logging
import re
import sqlite3
import threading
import time

from . import hardware
from .config import LOCAL_HOST

LOG = logging.getLogger(__name__)
SIZES = (4096, 32768, 131072)


class Cancelled(Exception):
    pass


def history_path(config):
    return config.save_path().with_suffix(".benchmarks.sqlite3")


def history(path, limit=200):
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='runs'").fetchone():
            return []
        return [json.loads(row[0]) for row in db.execute(
            "SELECT result FROM runs ORDER BY id DESC LIMIT ?", (limit,))]


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, result TEXT NOT NULL)")
        db.execute("INSERT INTO runs(result) VALUES (?)", (json.dumps(row, allow_nan=False),))


def changes(row, previous):
    """Compare like-for-like workloads across builds, including regressions in checks."""
    keys = ("suite", "model", "gpu", "config", "engine", "size", "slots", "context")
    old = next((r for r in previous if all(r.get(k) == row.get(k) for k in keys)
                and r["build"] != row["build"]), None)
    if not old:
        return {}
    result = {"from": old["build"], "alerts": []}
    for key in ("decode", "prefill", "ttft", "vram"):
        if old.get(key) and row.get(key) is not None:
            delta = round(100 * (row[key] / old[key] - 1), 1)
            result[key] = delta
            if (delta if key in ("vram", "ttft") else -delta) >= 10:
                result["alerts"].append(key)
    result["alerts"].extend(k for k, passed in old["checks"].items()
                            if passed and not row["checks"].get(k))
    return result


def verified(row):
    return all(row["checks"].get(k) for k in ("stream", "answer", "multi_turn", "json", "no_loop"))


def best(rows, gpu, installed, parallel=False):
    candidates = []
    seen = set()
    for r in rows:
        key = (r["model"], r["gpu"], r["slots"])
        if r["size"] != SIZES[0] or key in seen or r["gpu"] != gpu or r["model"] not in installed:
            continue
        seen.add(key)
        if not verified(r):
            continue
        if parallel and not (r.get("parallel_tps") and r["checks"].get("tools")):
            continue
        if r.get("decode") and r.get("ttft") is not None:
            cost = 1 / r["parallel_tps"] if parallel else r["ttft"] + 128 / r["decode"]
            candidates.append((cost, r))
    return min(candidates, key=lambda x: x[0])[1] if candidates else None


def prompt(size):
    # Approximate target. Tokenization varies by model. Report actual usage separately.
    return "Remember key ORBIT. " + " blue" * (size - 96) + (
        "\nReturn the key first, then count from 1 to 200 in decimal, separated by spaces.")


def repeated(text):
    return bool(re.search(r"(.{12,80}?)\1{5}", text[-4096:], re.S))


def request(worker, cancelled, messages, **options):
    from .model_pool import _reserve_gemma_answer

    body = dict(model=worker.api_model_id, messages=messages, temperature=0, max_tokens=384)
    body.update(options)
    _reserve_gemma_answer(worker.plan, body)
    cfg = worker.config
    start = time.monotonic()
    first = visible = None
    content = reasoning = ""
    usage = {}
    finished = False
    if cancelled.is_set():
        raise Cancelled
    with closing(http.client.HTTPConnection(LOCAL_HOST, cfg.api_port, timeout=180)) as conn:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                     {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            if not body.get("stream"):
                return json.loads(response.read(1048576))["choices"][0]["message"]
            for line in response:
                if cancelled.is_set():
                    raise Cancelled
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = True
                    break
                event = json.loads(data)
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    content += delta.get("content") or ""
                    reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if not first and (content or reasoning):
                        first = time.monotonic()
                    if not visible and content:
                        visible = time.monotonic()
                    finished |= bool(choice.get("finish_reason"))
    end = time.monotonic()
    n = usage.get("completion_tokens") or 0
    inputs = usage.get("prompt_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(ttft=round(first-start, 4) if first else None,
                visible=round(visible-start, 4) if visible else None,
                seconds=end-start, inputs=inputs, outputs=n, cached=cached,
                decode=round((n-1)/(end-first), 2) if first and end > first and n > 1 else None,
                prefill=round((inputs-(cached or 0))/(first-start), 2) if inputs and first and first > start else None,
                answer="ORBIT" in content.upper(), stream=finished and bool(content.strip()),
                no_loop=bool(content.strip()) and not repeated(reasoning) and not repeated(content))


def user(text):
    return {"role": "user", "content": text}


def check(worker, cancel, name):
    if name == "coding":
        msg = request(worker, cancel, [user(
            "Return only the output of this Python code as a JSON list. "
            "x = [3, 5, 2, 8, 1]; print([i*v for i,v in enumerate(x[::-1]) if v % 2])")])
        return json.loads(msg["content"]) == [0, 15, 12]
    if name == "reasoning":
        msg = request(worker, cancel, [user(
            "Four books A, B, C and D occupy positions 1 through 4. A immediately follows C. "
            "B is last. D precedes C. Return just the four letters in order without spaces.")])
        return msg["content"].strip().upper() == "DCAB"
    if name == "tools":
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}}
        msg = request(worker, cancel, [user("Call lookup with id 17.")], tools=[tool])
        func = msg["tool_calls"][0]["function"]
        return func["name"] == "lookup" and json.loads(func["arguments"]) == {"id": 17}
    if name == "json":
        msg = request(worker, cancel, [user('Reply only with the JSON object {"ok":true}')],
                      response_format={"type": "json_object"})
        return json.loads(msg["content"]) == {"ok": True}
    msg = request(worker, cancel, [user("Remember number 7319."),
                                  {"role": "assistant", "content": "OK."},
                                  user("Repeat the number. Digits only.")])
    return msg["content"].strip() == "7319"


ERRORS = (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, http.client.HTTPException)


def measure(worker, cancel, size, parallel, sensors):
    # Leave room for chat wrapping and generation at the context boundary.
    context = worker.plan.get("context") or worker.config.context_size
    target = min(size, context - 512) if context else size
    messages = [user(prompt(target))]

    def stream():
        return request(worker, cancel, messages, stream=True, stream_options={"include_usage": True})

    with sensors:
        row = stream()
    row.update(sensors.metrics(row["outputs"]))
    row["checks"] = {key: row.pop(key) for key in ("stream", "answer", "no_loop")}
    warm = stream()
    row.update(warm_ttft=warm["ttft"], warm_cached=warm["cached"])
    for name in ("json", "tools", "multi_turn", "coding", "reasoning"):
        try:
            row["checks"][name] = check(worker, cancel, name)
        except ERRORS:
            row["checks"][name] = False
    if parallel and size == SIZES[0]:
        with ThreadPoolExecutor(max_workers=2) as executor:
            start = time.monotonic()
            pair = list(executor.map(lambda _: stream(), range(2)))
            if all(p["stream"] and p["answer"] and p["outputs"] for p in pair):
                row["parallel_tps"] = round(sum(p["outputs"] for p in pair)/(time.monotonic()-start), 2)
    return row


class Sensors:
    def __init__(self, station, indices):
        self.monitor = station.gpu_monitor
        self.indices = indices
        self.stop = threading.Event()
        self.samples = []

    def sample(self):
        cards = [c for c in self.monitor.all_gpus if c["index"] in self.indices]
        if len(cards) != len(self.indices):
            return
        power = sum(c["power"] for c in cards) if all(c.get("power") for c in cards) else None
        if all(c.get("mem_free") is not None and c.get("mem_total") for c in cards):
            self.samples.append((time.monotonic(), power, sum(c["mem_total"]-c["mem_free"] for c in cards),
                                 min(c["mem_free"] for c in cards)))

    def collect(self):
        while not self.stop.wait(.5):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()

    def metrics(self, tokens):
        if not self.samples:
            return {}
        joules = sum((b[0]-a[0])*(a[1]+b[1])/2 for a, b in zip(self.samples, self.samples[1:])) \
            if all(s[1] for s in self.samples) else None
        return dict(vram=max(s[2] for s in self.samples), free=min(s[3] for s in self.samples),
                    efficiency=round(tokens/joules, 3) if tokens and joules else None)


class Optimizer:
    def __init__(self, station):
        self.station = station
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.running = False
        self.progress = "Ready"
        self.failures = []
        self.skipped = []
        self.pending = set()
        self.recheck = False

    @property
    def path(self):
        return history_path(self.station.config)

    def snapshot(self):
        pool = self.station.desktop_pool.pool
        names = []
        if pool and pool.automatic:
            with pool.changed:
                names = sorted(pool.routes)
        card = self.station.current_card()
        gpu = hardware.gpu_key(card) if card else ""
        rows = history(self.path)
        with self.lock:
            return dict(running=self.running, progress=self.progress, errors=list(self.failures), skipped=list(self.skipped),
                        recheck=self.recheck, pending=sorted(self.pending), models=names, history=rows, gpu=gpu,
                        fast=best(rows, gpu, names), multi=best(rows, gpu, names, True))

    def action(self, body):
        action = body.get("action")
        if action == "recheck" and type(body.get("enabled")) is bool:
            self.recheck = body["enabled"]
            if not self.recheck:
                self.pending.clear()
            return
        if action == "cancel":
            self.cancel.set()
            return
        if action in ("fast", "multi"):
            data = self.snapshot()
            row = data[action]
            if not row or body.get("time") != row["time"] or data["running"]:
                raise ValueError("Recommendation changed. Refresh and retry.")
            self.station.save_preset_tuning("gpu_fast" if action == "fast" else "gpu_multi", data["gpu"],
                                           dict(model=row["model"], slots=row["slots"], context_size=row["context"], measured=True))
            return
        if action != "run" or type(body.get("full", False)) is not bool:
            raise ValueError("Unknown benchmark action")
        self.start(body.get("models"), body.get("full", False))

    def start(self, names, full):
        pool = self.station.desktop_pool.pool
        if not pool or not pool.automatic:
            raise ValueError("Start the automatic model pool first.")
        with pool.changed:
            if not isinstance(names, list) or not names or not all(isinstance(n, str) and n in pool.routes for n in names):
                raise ValueError("Select installed models.")
            if pool.starting or any(s.active for s in pool.live.values()):
                raise ValueError("Wait for active requests and loads to finish.")
        with self.lock:
            if self.running:
                raise ValueError("Benchmark already running")
            self.running = True
            self.cancel.clear()
            self.failures = []
            self.skipped = []
            self.progress = "Preparing"
            self.pending.difference_update(names)
        threading.Thread(target=self.run, args=(pool, list(dict.fromkeys(names)), full),
                         name="benchmark", daemon=True).start()

    def after_update(self):
        # Never launch a model just because an engine was updated.
        if not self.recheck:
            return
        with self.lock:
            self.pending.update(r["model"] for r in history(self.path) if r["size"] == SIZES[0])

    def check_idle(self, pool):
        if not self.pending or self.running or not pool.automatic:
            return
        with pool.changed:
            ready = {name: s.worker.engine_label for name, s in pool.live.items()
                     if name in self.pending and s.worker.state == "running"}
        if not ready:
            return
        try:
            rows = history(self.path)
        except (sqlite3.Error, OSError, ValueError):
            self.pending.clear()
            LOG.warning("Cannot read benchmark history")
            return
        for row in rows:
            if row["size"] != SIZES[0]:
                continue
            label = ready.pop(row["model"], None)
            if label and label != row["build"]:
                try:
                    self.start([row["model"]], False)
                except ValueError:
                    pass
                return

    def run(self, pool, names, full):
        try:
            for i, name in enumerate(names, 1):
                if self.cancel.is_set() or pool.closing.is_set():
                    raise Cancelled
                self.progress = f"{i}/{len(names)} · Loading {name}"
                try:
                    card = self.station.current_card()
                    preferred = (card["index"],) if card else None
                    with pool.lease(name, timeout=1, preferred_gpus=preferred) as worker:
                        slot = pool.live[name]
                        for size in SIZES if full else SIZES[:1]:
                            if self.cancel.is_set():
                                raise Cancelled
                            self.progress = f"{i}/{len(names)} · {name} · {size//1024}K"
                            try:
                                self.trial(pool, name, slot, worker, size)
                            except ERRORS as exc:
                                self.failures.append(f"{name} · {size//1024}K · {type(exc).__name__} (check context and API support)")
                    if full and not self.cancel.is_set():
                        from .model_pool import slot_limit
                        other = 2 if (slot.plan.get("slots") or 1) == 1 else 1
                        if other <= slot_limit(name, worker.engine):
                            self.progress = f"{i}/{len(names)} · {name} · {other} slot trial"
                            with pool.trial_slots(name, other, preferred) as alternate:
                                self.trial(pool, name, pool.live[name], alternate, SIZES[0])
                except (RuntimeError,) + ERRORS as exc:
                    self.failures.append(f"{name} · {type(exc).__name__} during load")
            self.progress = "Completed with errors" if self.failures else "Completed"
        except Cancelled:
            self.progress = "Cancelled"
        except Exception:
            LOG.exception("Benchmark stopped")
            self.progress = "Failed. Check the station log."
        finally:
            with self.lock:
                self.running = False

    def trial(self, pool, name, slot, worker, size):
        cards = {c["index"]: c for c in self.station.gpu_monitor.all_gpus}
        gpu = " + ".join(hardware.gpu_key(cards[i]) for i in slot.gpus)
        plan = slot.plan
        ctx = plan.get("context") or worker.config.context_size
        slots = plan.get("slots") or 1
        if ctx and size > ctx:
            self.skipped.append(f"Skipped {name} · {size//1024}K exceeds {ctx} context")
            return
        settings = worker.config.effective_model_values()
        signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
        before = slot.tracker.snapshot()["totals"]
        row = measure(worker, self.cancel, size, slots >= 2, Sensors(self.station, slot.gpus))
        after = slot.tracker.snapshot()["totals"]
        drafted = (after.get("drafted") or 0) - (before.get("drafted") or 0)
        accepted = (after.get("accepted") or 0) - (before.get("accepted") or 0)
        row.update(time=time.time(), suite=2 if ctx and size > ctx-512 else 1, model=name, gpu=gpu, config=signature,
                   context=ctx, slots=slots, size=size, build=worker.engine_label,
                   engine=f"{worker.engine}/{worker.config.backend}",
                   acceptance=round(100*accepted/drafted, 1) if 0 <= accepted <= drafted and drafted else None)
        row["comparison"] = changes(row, history(self.path))
        save(self.path, row)
