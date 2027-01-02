"""Local, opt-in benchmarks. Only synthetic requests and numeric results leave the runner."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import http.client
import json
import logging
import os
import socket
import sqlite3
import threading
import time

from . import adaptive, agentbench, benchmark_checks, catalog, cyberbench, hardware, measured, quality
from .config import LOCAL_HOST

LOG = logging.getLogger(__name__)
SIZES = (4096, 32768, 131072)
GRADING = 2
CORE = ("stream", "answer", "multi_turn", "json", "no_loop")
_Thread = threading.Thread
class _ActiveRequest:
    __slots__ = ("conn", "response")

    def __init__(self, conn: http.client.HTTPConnection) -> None:
        self.conn = conn
        self.response: http.client.HTTPResponse | None = None


_active_lock = threading.Lock()
_active_conns: dict[int, tuple[threading.Event, set[_ActiveRequest]]] = {}
_watchdog_thread: threading.Thread | None = None


def _shutdown_sock(sock) -> None:
    if sock is None:
        return
    if isinstance(sock, socket.socket):
        try:
            if sock.fileno() == -1:
                return
        except OSError:
            return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    if os.name == "nt" and isinstance(sock, socket.socket):
        try:
            super(socket.socket, sock).close()
        except OSError:
            pass


def _shutdown_entry(entry: _ActiveRequest) -> None:
    with _active_lock:
        conn = entry.conn
        resp = entry.response
    conn_sock = getattr(conn, "sock", None)
    fp = getattr(resp, "fp", None) if resp is not None else None
    raw = getattr(fp, "raw", None) if fp is not None else None
    resp_sock = getattr(raw, "_sock", None) if raw is not None else None
    _shutdown_sock(conn_sock)
    if resp_sock is not conn_sock:
        _shutdown_sock(resp_sock)


def _watch_active() -> None:
    global _watchdog_thread
    while True:
        time.sleep(0.05)
        to_abort = []
        with _active_lock:
            if not _active_conns:
                _watchdog_thread = None
                return
            for ev, entries in list(_active_conns.values()):
                if ev.is_set():
                    to_abort.extend(entries)
        for entry in to_abort:
            _shutdown_entry(entry)


def _register_conn(cancelled: threading.Event | None, entry: _ActiveRequest) -> None:
    global _watchdog_thread
    if cancelled is None:
        return
    key = id(cancelled)
    with _active_lock:
        active = _active_conns.get(key)
        if active is None:
            _active_conns[key] = (cancelled, {entry})
        else:
            active[1].add(entry)
        if _watchdog_thread is None or not _watchdog_thread.is_alive():
            _watchdog_thread = _Thread(target=_watch_active, daemon=True, name="benchmark-abort")
            _watchdog_thread.start()


def _unregister_conn(cancelled: threading.Event | None, entry: _ActiveRequest) -> None:
    if cancelled is None:
        return
    key = id(cancelled)
    with _active_lock:
        active = _active_conns.get(key)
        if active is not None:
            active[1].discard(entry)
            if not active[1]:
                _active_conns.pop(key, None)


def abort(cancelled: threading.Event | None) -> None:
    """Set `cancelled` and immediately close in-flight benchmark HTTP connections bound to it."""
    if cancelled is None:
        return
    cancelled.set()
    with _active_lock:
        active = _active_conns.get(id(cancelled))
        entries = list(active[1]) if active else []
    for entry in entries:
        _shutdown_entry(entry)


class Cancelled(Exception):
    pass


def history_path(config):
    return config.save_path().with_suffix(".benchmarks.sqlite3")


def _read_result(raw):
    row = json.loads(raw)
    if row.get("grading") != GRADING:
        # Legacy failures mix wrong answers with formatting and transport errors.
        # Only change the read view. There are no stored answers to regrade.
        for key, passed in row["checks"].items():
            if passed is False:
                row["checks"][key] = None
                row.setdefault("check_notes", {})[key] = "Legacy result, rerun to verify"
        comparison = row.get("comparison")
        if comparison:
            comparison["alerts"] = [k for k in comparison["alerts"] if k not in row["checks"]]
    return row


def _table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()


def recent(rows):
    """Bound history per setup, newest first. A large run must not displace other models."""
    setups, suites = {}, Counter()
    for row in rows:
        setup = tuple(row.get(k) for k in ("model", "gpu", "slots", "size"))
        versions = setups.setdefault(setup, Counter())
        version = (row.get("config"), row.get("build"))
        keep = versions[version] < 2 and (version in versions or len(versions) < 3)
        if keep:
            versions[version] += 1
        # Agent, quality and opt-in cyber verdicts are rare. Newer speed runs do not replace them.
        for suite in ("agent", "quality", "cyber"):
            if row.get(suite):
                suites[suite, setup] += 1
                keep |= suites[suite, setup] <= 2
        if keep:
            yield row


_history_lock = threading.Lock()
_history_cache = {}


def history(path):
    """Treat the rows as read-only. Requests share one parsed copy until the file changes."""
    try:
        stat = path.stat()
    except OSError:
        return []
    signature = (stat.st_mtime_ns, stat.st_size)
    with _history_lock:
        cached = _history_cache.get(path)
        if cached and cached[0] == signature:
            return list(cached[1])
        with closing(sqlite3.connect(path)) as db:
            rows = list(recent(_read_result(row[0]) for row in db.execute(
                "SELECT result FROM runs ORDER BY id DESC"))) if _table(db, "runs") else []
        _history_cache[path] = signature, rows
        return list(rows)


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _history_lock:
        _history_cache.pop(path, None)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, result TEXT NOT NULL)")
            db.execute("INSERT INTO runs(result) VALUES (?)", (json.dumps(row, allow_nan=False),))


def save_batch(path, batch, key=None):
    """Keep what a run covered and why models failed. Messages are the redacted ones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(batch, allow_nan=False)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS batches(id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
        if key is None:
            key = db.execute("INSERT INTO batches(data) VALUES (?)", (data,)).lastrowid
            db.execute("DELETE FROM batches WHERE id <= ?", (key - 20,))
        else:
            db.execute("UPDATE batches SET data = ? WHERE id = ?", (data, key))
    return key


def last_batch(path):
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path)) as db:
        row = _table(db, "batches") and db.execute("SELECT data FROM batches ORDER BY id DESC LIMIT 1").fetchone()
    return json.loads(row[0]) if row else None


def changes(row, previous):
    """Compare like-for-like workloads across builds, including regressions in checks."""
    keys = ("suite", "model", "gpu", "config", "engine", "size", "slots", "context")
    old = next((r for r in previous if all(r.get(k) == row.get(k) for k in keys)
                and r.get("stream_limit", 384) == row.get("stream_limit", 384)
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
    if old.get("grading") == row.get("grading"):
        result["alerts"].extend(k for k, passed in old["checks"].items()
                                if passed and row["checks"].get(k) is False)
    for group in ("coding", "reasoning", "tools", "json"):
        before, after = quality.score(old, group), quality.score(row, group)
        if before is not None and after is not None and after < before:
            result["alerts"].append(f"{group} quality")
    old_cyber, new_cyber = old.get("cyber") or {}, row.get("cyber") or {}
    if (old_cyber.get("digest") and old_cyber.get("digest") == new_cyber.get("digest")
            and old_cyber.get("overall") is not None and new_cyber.get("overall") is not None
            and new_cyber["overall"] < old_cyber["overall"]):
        result["alerts"].append("cyber quality")
    return result


def verified(row):
    return all(row["checks"].get(k) for k in CORE)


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
    # Ignore runs the model recovered from. Short cycles can repeat too.
    tail = text.strip()
    for width in range(1, min(80, len(tail) // 6) + 1):
        repeats = max(6, (48 + width - 1) // width)
        if tail.endswith(tail[-width:] * repeats):
            return True
    return False


class Inconclusive(ValueError):
    """Only fixed labels or HTTP status codes may be stored as check notes."""


def request(worker, cancelled, messages, **options):
    from .model_pool import _reserve_gemma_answer

    limit = 384 if worker.config.reasoning_mode == "off" else 1024
    body = dict(model=worker.api_model_id, messages=messages, temperature=0, max_tokens=limit)
    body.update(options)
    _reserve_gemma_answer(worker.plan, body)
    cfg = worker.config
    start = time.monotonic()
    first = visible = None
    content = reasoning = ""
    usage = {}
    finished = truncated = False
    if cancelled is not None and cancelled.is_set():
        raise Cancelled
    with closing(http.client.HTTPConnection(LOCAL_HOST, cfg.api_port, timeout=180)) as conn:
        req_entry = _ActiveRequest(conn)
        _register_conn(cancelled, req_entry)
        try:
            if cancelled is not None and cancelled.is_set():
                raise Cancelled
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                         {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"})
            with conn.getresponse() as response:
                with _active_lock:
                    req_entry.response = response
                try:
                    if cancelled is not None and cancelled.is_set():
                        raise Cancelled
                    if response.status != 200:
                        raise Inconclusive(f"HTTP {response.status}")
                    if not body.get("stream"):
                        raw = response.read(1048576)
                        if cancelled is not None and cancelled.is_set():
                            raise Cancelled
                        choice = json.loads(raw)["choices"][0]
                        if choice.get("finish_reason") in ("length", "content_filter", "error"):
                            raise Inconclusive("Incomplete response")
                        msg = choice["message"]
                        if not isinstance(msg, dict):
                            raise Inconclusive("Invalid response")
                        if not msg.get("tool_calls") and not (msg.get("content") or "").strip():
                            raise Inconclusive("No visible answer")
                        return msg
                    for line in response:
                        if cancelled is not None and cancelled.is_set():
                            raise Cancelled
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            finished = True
                            break
                        if not data:
                            continue
                        event = json.loads(data)
                        if event.get("error"):
                            raise Inconclusive("Stream error")
                        usage = event.get("usage") or usage
                        for choice in event.get("choices", []):
                            delta = choice.get("delta") or {}
                            content += delta.get("content") or ""
                            reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
                            if not first and (content or reasoning):
                                first = time.monotonic()
                            if not visible and content:
                                visible = time.monotonic()
                            if choice.get("finish_reason") in ("error", "content_filter"):
                                raise Inconclusive("Stream interrupted")
                            truncated |= choice.get("finish_reason") == "length"
                            finished |= bool(choice.get("finish_reason"))
                    if cancelled is not None and cancelled.is_set():
                        raise Cancelled
                finally:
                    with _active_lock:
                        req_entry.response = None
        except (OSError, http.client.HTTPException, ValueError, AttributeError) as exc:
            if cancelled is not None and cancelled.is_set():
                raise Cancelled from exc
            raise
        finally:
            _unregister_conn(cancelled, req_entry)
    end = time.monotonic()
    n = usage.get("completion_tokens") or 0
    inputs = usage.get("prompt_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    exhausted = finished and not content.strip() and (truncated or n >= body["max_tokens"])
    return dict(ttft=round(first-start, 4) if first else None,
                visible=round(visible-start, 4) if visible else None,
                seconds=end-start, inputs=inputs, outputs=n, cached=cached,
                decode=round((n-1)/(end-first), 2) if first and end > first and n > 1 else None,
                prefill=round((inputs-(cached or 0))/(first-start), 2) if inputs and first and first > start else None,
                answer=benchmark_checks.recalled(content) if content.strip() and finished else None,
                stream=bool(content.strip()) if finished and not exhausted else None,
                stream_note=None if finished else "Stream ended before completion",
                no_loop=loop_check(content, reasoning, finished))


def loop_check(content, reasoning, finished):
    if not finished:
        return None
    if content.strip():
        return not repeated(content)
    return False if repeated(reasoning) else None


def user(text):
    return {"role": "user", "content": text}


def check(worker, cancel, name):
    if name == "coding":
        msg = request(worker, cancel, [user(
            "Return only the output of this Python code as a JSON list. "
            "x = [3, 5, 2, 8, 1]; print([i*v for i,v in enumerate(x[::-1]) if v % 2])")])
    elif name == "reasoning":
        msg = request(worker, cancel, [user(
            "Four books A, B, C and D occupy positions 1 through 4. A immediately follows C. "
            "B is last. D precedes C. Return just the four letters in order without spaces.")])
    elif name == "tools":
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {
            "type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}}
        msg = request(worker, cancel, [user("Call lookup with id 17.")], tools=[tool])
    elif name == "json":
        msg = request(worker, cancel, [user('Reply only with the JSON object {"ok":true}')],
                      response_format={"type": "json_object"})
    elif name == "multi_turn":
        msg = request(worker, cancel, [user("Remember number 7319."),
                                      {"role": "assistant", "content": "OK."},
                                      user("Repeat the number. Digits only.")])
    else:
        raise ValueError("Unknown check")
    return benchmark_checks.correct(name, msg)


ERRORS = (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, http.client.HTTPException)


def measure(worker, cancel, size, parallel, sensors):
    # Leave room for chat wrapping and generation at the context boundary.
    context = worker.plan.get("context") or worker.config.context_size
    target = min(size, context - 512) if context else size
    messages = [user(prompt(target))]
    # Reasoning and visible output share the completion budget. Keep the same
    # input across engines and leave 128 tokens for the chat template.
    limit = 384 if worker.config.reasoning_mode == "off" else 1536
    if context:
        limit = min(limit, context - target - 128)

    def stream():
        return request(worker, cancel, messages, max_tokens=limit, stream=True, stream_options={"include_usage": True})

    with sensors:
        row = stream()
    row.update(sensors.metrics(row["outputs"]))
    row["checks"] = {key: row.pop(key) for key in ("stream", "answer", "no_loop")}
    row["grading"] = GRADING
    row["stream_limit"] = limit
    notes = row["check_notes"] = {}
    stream_note = row.pop("stream_note", None)
    if row["checks"]["stream"] is None:
        notes["stream"] = stream_note or f"Output limit reached before a visible answer ({limit} tokens)"
    elif not row["checks"]["stream"]:
        notes["stream"] = "Missing visible output"
    warm = stream()
    row.update(warm_ttft=warm["ttft"], warm_cached=warm["cached"])
    for name in ("json", "tools", "multi_turn", "coding", "reasoning"):
        try:
            row["checks"][name] = check(worker, cancel, name)
            if not row["checks"][name]:
                notes[name] = benchmark_checks.FAILURE[name]
        except ERRORS as exc:
            row["checks"][name] = None
            notes[name] = str(exc) if isinstance(exc, Inconclusive) else "Request or response error"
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


def issue_message(exc):
    """Return user actions without exposing raw engine output or local paths."""
    from .model_pool import PoolConflictError
    reason = str(exc).lower()
    if isinstance(exc, cyberbench.DatasetError):
        return "Cannot download or verify the public cybersecurity dataset. Check network access or fetch via LocalBench."
    if reason == "no compatible configuration passed validation":
        return "No configuration passed the quality checks. Existing profiles are unchanged."
    if reason in ("measured settings no longer fit", "selected context cannot fit this configuration"):
        return "Current memory cannot reproduce these settings. Retry with more free VRAM."
    if reason == "incomplete recall or timing probe":
        return "Recall or streaming metrics were incomplete for this configuration."
    if isinstance(exc, PoolConflictError) or "pool is busy" in reason:
        return "GPU busy. Wait for active requests and model loads to finish, then retry."
    if "vram" in reason or "out of memory" in reason:
        return "Insufficient VRAM. Free GPU memory or reduce the context or slot count."
    if "server exited" in reason:
        return "The engine could not load this model. Its own message is in station.log."
    if "context" in reason:
        return "Context limit reached. Increase the model context or use the Quick test."
    if "requires" in reason or "does not support" in reason:
        return "Incompatible GPU or runtime. Check the engine requirements in Models."
    if isinstance(exc, TimeoutError):
        return "The worker timed out. Check the running engine in Telemetry."
    if isinstance(exc, Inconclusive):
        return "Incomplete engine response. Check API support and retry."
    return "Worker unavailable. Check the engine and model files in Models and the log in Telemetry."


class Optimizer:
    def __init__(self, station):
        self.station = station
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.running = False
        self.progress = "Ready"
        self.failures = []
        self.issues = []
        self.batch = []
        self.suite = "quick"
        self.cyber_suites = list(cyberbench.PROFILES[cyberbench.DEFAULT_PROFILE]["suites"])
        self.finished = 0
        self.step_done = 0
        self.step_total = 0
        self.skipped = []
        self.pending = set()
        self.recheck = False
        self.qualify = True
        self.idle_run = False
        self.user_cancelled = False
        self.examined = set()
        self.tune_checked = set()
        self.next_tune = time.monotonic() + 180
        self.next_check = time.monotonic() + 120
        self.batch_key = None
        self.restored = False

    @property
    def path(self):
        return history_path(self.station.config)

    def store_batch(self, state):
        """Background checks never replace the outcome of the user's last run."""
        if self.idle_run:
            return
        with self.lock:
            data = dict(state=state, suite=self.suite, cyber_suites=list(self.cyber_suites),
                        models=list(self.batch), finished=self.finished,
                        issues=list(self.issues), skipped=list(self.skipped), time=time.time())
        try:
            self.batch_key = save_batch(self.path, data, self.batch_key)
        except (OSError, sqlite3.Error) as exc:
            LOG.warning("Cannot save the benchmark outcome: %s", exc)

    def restore_batch(self):
        """Show the last manual run again after a restart or a background check."""
        self.restored = True
        try:
            data = last_batch(self.path)
            if not data:
                return
            issues = [{k: str(i[k]) for k in ("model", "stage", "message")} for i in data["issues"]]
            models, finished = [str(m) for m in data["models"]], int(data["finished"])
            suite, skipped, state = str(data["suite"]), [str(s) for s in data["skipped"]], data["state"]
            saved_cyber = data.get("cyber_suites")
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(data["time"]))
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, OverflowError):
            LOG.warning("Cannot read the last benchmark outcome")
            return
        if state == "running":
            state = "interrupted"
            issues += [dict(model=m, stage="Not run", message="AI Station closed before this model finished.")
                       for m in models[finished:]]
        with self.lock:
            if self.running:
                return
            self.batch, self.finished, self.suite = models, finished, suite
            if isinstance(saved_cyber, list) and saved_cyber:
                try:
                    self.cyber_suites = list(cyberbench.resolve_suites(saved_cyber))
                except ValueError:
                    pass
            self.issues, self.skipped = issues, skipped
            self.failures = [f"{i['model']} · {i['stage']} · {i['message']}" for i in issues]
            self.progress = f"Last run {state} · {when}"

    def snapshot(self):
        pool = self.station.desktop_pool.pool
        names = []
        catalog_rows = {}
        if pool and pool.automatic:
            with pool.changed:
                names = sorted(pool.routes)
                for name in names:
                    spec = catalog.get_model(pool.routes[name].model, pool.library) or {}
                    engine = spec.get("engine") or ""
                    catalog_rows[name] = dict(title=spec.get("title") or name, quant=spec.get("quant_badge"),
                                              engine="llama.cpp" if engine.startswith("llama") else engine.title(),
                                              live=name in pool.live and pool.live[name].worker.state == "running")
        card = self.station.current_card()
        gpu = hardware.gpu_key(card) if card else ""
        if not self.restored and not self.running:
            self.restore_batch()
        rows = history(self.path)
        speeds = {}
        cyber_results = []
        seen_cyber = set()
        for r in rows:
            if r["size"] == SIZES[0] and r["gpu"] == gpu:
                speeds.setdefault(r["model"], r.get("decode"))
            if r.get("cyber") and (r["model"], r["cyber"].get("digest")) not in seen_cyber:
                seen_cyber.add((r["model"], r["cyber"].get("digest")))
                cyber_results.append({
                    **r["cyber"],
                    "model": r["model"], "gpu": r.get("gpu"), "build": r.get("build"),
                    "time": r.get("time"), "origin": "ai-station",
                })
        for model_id, item in adaptive.localbench_cyber(self.station.config).items():
            if (model_id, item.get("digest")) not in seen_cyber:
                seen_cyber.add((model_id, item.get("digest")))
                cyber_results.append({
                    **item,
                    "model": model_id, "gpu": "LocalBench", "build": "LocalBench",
                    "origin": "localbench",
                })
        tuner = getattr(pool, "tuner", None)
        with self.lock:
            return dict(running=self.running, progress=self.progress, errors=list(self.failures), skipped=list(self.skipped),
                        catalog=catalog_rows, issues=list(self.issues), batch=self.batch, finished=self.finished,
                        step_done=self.step_done, step_total=self.step_total,
                        suite=self.suite, qualify=self.qualify,
                        cyber_catalog=cyberbench.catalog_info(), cyber_suites=list(self.cyber_suites),
                        cyber_results=cyber_results,
                        tuning=tuner.summaries() if tuner else [], tune_enabled=bool(tuner and tuner.enabled),
                        tuning_error=tuner.error if tuner else "", local_probes=len(tuner.probes) if tuner else 0,
                        recheck=self.recheck, pending=sorted(self.pending), models=names, gpu=gpu,
                        history=rows[:200], runs=len(rows), speeds=speeds,
                        fast=best(rows, gpu, names), multi=best(rows, gpu, names, True))

    def action(self, body):
        action = body.get("action")
        if action == "recheck" and type(body.get("enabled")) is bool:
            with self.lock:
                self.recheck = body["enabled"]
                if not self.recheck:
                    self.pending.clear()
            return
        if action == "qualify" and type(body.get("enabled")) is bool:
            self.qualify = body["enabled"]
            if not self.qualify and self.idle_run and self.suite == "agent":
                abort(self.cancel)
            return
        if action == "tuning" and type(body.get("enabled")) is bool:
            pool = self.station.desktop_pool.pool
            if not pool or pool.tuner.error:
                raise ValueError("Check tuning storage and restart the automatic pool.")
            pool.tuner.enabled = body["enabled"]
            if not pool.tuner.enabled and self.suite == "tune":
                self.user_cancelled = True
                abort(self.cancel)
            return
        if action == "cancel":
            self.user_cancelled = True
            abort(self.cancel)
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
        if type(body.get("quality", False)) is not bool:
            raise ValueError("Invalid quality option")
        if type(body.get("agent", False)) is not bool:
            raise ValueError("Invalid agent option")
        if type(body.get("tune", False)) is not bool:
            raise ValueError("Invalid tuning option")
        if type(body.get("cyber", False)) is not bool:
            raise ValueError("Invalid cybersecurity option")
        cyber_suites = body.get("cyber_suites")
        if cyber_suites is not None and not body.get("cyber", False):
            raise ValueError("Cybersecurity suites require the Cybersecurity test suite")
        self.start(body.get("models"), body.get("full", False), body.get("quality", False),
                   body.get("agent", False), tune=body.get("tune", False),
                   cyber=body.get("cyber", False), cyber_suites=cyber_suites)

    def start(self, names, full, extended=False, agent=False, idle=False, tune=False, device=None,
              cyber=False, cyber_suites=None):
        pool = self.station.desktop_pool.pool
        if not pool or not pool.automatic:
            raise ValueError("Start the automatic model pool first.")
        with pool.changed:
            if not isinstance(names, list) or not names or not all(isinstance(n, str) and n in pool.routes for n in names):
                raise ValueError("Select installed models.")
            if pool.starting or any(s.active for s in pool.live.values()):
                raise ValueError("Wait for active requests and loads to finish.")
        if cyber:
            if idle or full or agent or extended or tune:
                raise ValueError("Select only the Cybersecurity suite for opt-in cybersecurity runs.")
            resolved_cyber = list(cyberbench.resolve_suites(cyber_suites))
        else:
            resolved_cyber = None
        if tune:
            if not pool.tuner.enabled or full or agent or extended:
                raise ValueError("Enable measured tuning and select only the Autotune suite.")
            if not device:
                card = self.station.current_card()
                if not card:
                    raise ValueError("Select an available GPU.")
                from . import routing
                device = routing.gpu_id(pool.router.devices().get(card["index"], card))
        with self.lock:
            if self.running:
                raise ValueError("Benchmark already running")
            self.running = True
            self.cancel.clear()
            self.failures = []
            self.issues = []
            self.batch = list(dict.fromkeys(names))
            self.user_cancelled = False
            self.tune_device = device
            self.suite = "cyber" if cyber else "tune" if tune else "full" if full else "agent" if agent else "quality" if extended else "quick"
            if resolved_cyber:
                self.cyber_suites = resolved_cyber
            self.idle_run = idle
            self.finished = 0
            self.step_done = 0
            self.step_total = 0
            self.skipped = []
            self.progress = "Preparing"
            self.restored = True
            self.batch_key = None
            self.pending.difference_update(names)
        self.store_batch("running")
        threading.Thread(target=self.run, args=(pool, self.batch, full, extended or full),
                         name="benchmark", daemon=True).start()

    def after_update(self):
        self.tune_checked.clear()
        if not self.recheck:
            return
        with self.lock:
            self.pending.update(r["model"] for r in history(self.path) if r["size"] == SIZES[0])

    def _idle_tune(self, pool):
        from . import routing
        if time.monotonic() < max(self.next_tune, pool.tuner.not_before) or not pool.tuner.enabled:
            return False
        self.next_tune = time.monotonic() + 30
        devices = pool.router.devices()
        with pool.changed:
            if (pool.starting or pool.closing.is_set() or pool._queue or pool.router.demand.running
                    or any(s.active or time.perf_counter()-s.last_used < 180 for s in pool.live.values())):
                return False
            for name, slot in pool.live.items():
                if len(slot.device_ids) != 1 or slot.worker.state != "running":
                    continue
                device = slot.device_ids[0]
                card = next((g for g in devices.values() if routing.gpu_id(g) == device), None)
                if not card:
                    continue
                revision = measured.revision(pool, name)
                desktop = bool(card.get("display_active"))
                key = (name, device, slot.worker.engine_label, revision, desktop)
                if key in self.tune_checked:
                    continue
                if any(r["scope"]["model"] == name and r["scope"]["device"] == device and
                       r["scope"]["build"] == slot.worker.engine_label and
                       r["scope"]["desktop"] == desktop and r["scope"]["revision"] == revision
                       for r in pool.tuner.results.values()):
                    self.tune_checked.add(key)
                    continue
                pool.tuner.pending[name] = device
            for name, requested in list(pool.tuner.pending.items()):
                if name not in pool.routes:
                    pool.tuner.pending.pop(name, None)
                    continue
                card = next((g for g in devices.values() if routing.gpu_id(g) == requested), None)
                if not requested:
                    card = self.station.current_card()
                    if card:
                        card = devices.get(card["index"])
                if not card or (card.get("util") or 0) > 20:
                    continue
                target_device = routing.gpu_id(card)
                if any(
                    other != name and target_device in getattr(other_slot, "device_ids", ())
                    for other, other_slot in pool.live.items()
                ):
                    continue
                try:
                    self.start([name], False, tune=True, idle=True, device=target_device)
                except ValueError:
                    return False
                return True
        return False

    def check_idle(self, pool):
        if pool.automatic and not self.running and self._idle_tune(pool):
            return
        if self.qualify and pool.automatic and not self.running and time.monotonic() >= self.next_check:
            self.next_check = time.monotonic() + 30
            with self.lock:
                examined = set(self.examined)
            with pool.changed:
                ready = [(n, s.worker.engine_label) for n, s in pool.live.items()
                         if s.worker.state == "running" and time.perf_counter()-s.last_used >= 120
                         and (n, s.worker.engine_label) not in examined]
                if pool.starting or pool._queue or any(s.active for s in pool.live.values()):
                    return
            if ready:
                try:
                    rows = history(self.path)
                    for name, build in ready:
                        if not any(r.get("agent") and r["model"] == name and r["build"] == build for r in rows):
                            self.start([name], False, agent=True, idle=True)
                            with self.lock:
                                self.examined.add((name, build))
                            return
                        with self.lock:
                            self.examined.add((name, build))
                except (sqlite3.Error, OSError, ValueError):
                    return
        if not self.pending or self.running or not pool.automatic:
            return
        with pool.changed:
            if pool.starting or pool._queue or any(s.active for s in pool.live.values()):
                return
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
                    self.start([row["model"]], False, idle=True)
                except ValueError:
                    pass
                return

    def record_issue(self, name, stage, exc):
        detail = issue_message(exc)
        # The dashboard shows a redacted hint. Keep the cause in the local log.
        LOG.warning("Benchmark failed for %s (%s): %s: %s", name, stage, type(exc).__name__, exc)
        with self.lock:
            self.issues.append(dict(model=name, stage=stage, message=detail))
            self.failures.append(f"{name} · {stage} · {detail}")

    def reload(self, pool, name, resident):
        """Return the model a benchmark or tuning run unloaded. A waiting request decides for itself."""
        if not resident or pool.closing.is_set() or (self.cancel.is_set() and not self.user_cancelled):
            return
        self.progress = f"Reloading {name}"
        role, context = getattr(resident, "goal", None) or ("", 0)
        gpus = getattr(resident, "gpus", None)
        try:
            with pool.lease(name, timeout=10, preferred_gpus=gpus, priority="background",
                            demand_context=context, role=role):
                pass
        except (RuntimeError,) + ERRORS as exc:
            LOG.warning("Cannot reload %s after benchmark: %s", name, exc)

    def _restore_originals(self, pool, originals):
        """Restore previously resident models after a manual benchmark completes, fails, or is cancelled."""
        if not originals or pool.closing.is_set() or (self.cancel.is_set() and not self.user_cancelled):
            return
        saved_progress = self.progress
        try:
            for orig_name, resident in originals:
                if pool.closing.is_set() or (self.cancel.is_set() and not self.user_cancelled):
                    return
                with pool.changed:
                    if (pool.starting or getattr(pool, "_stopping", None)
                            or getattr(pool, "_queue", None)
                            or any(s.active for s in pool.live.values())):
                        return
                    if orig_name not in pool.routes:
                        continue
                    cur = pool.live.get(orig_name)
                    if cur is not None and getattr(cur.worker, "state", None) == "running":
                        continue
                self.reload(pool, orig_name, resident)
        finally:
            self.progress = saved_progress

    def run(self, pool, names, full, extended=False):
        from .model_pool import PoolConflictError

        state = "failed"
        recheck_run = self.idle_run and self.suite == "quick"
        originals = []
        if not self.idle_run:
            with pool.changed:
                originals = [
                    (rname, slot) for rname, slot in pool.live.items()
                    if getattr(slot.worker, "state", None) == "running"
                ]
        try:
            for i, name in enumerate(names, 1):
                if self.cancel.is_set() or pool.closing.is_set():
                    raise Cancelled
                stage = "Load"
                self.step_done = 0
                self.step_total = 0
                self.progress = f"{i}/{len(names)} · Loading {name}"
                try:
                    if self.suite == "tune":
                        stage = "Autotune"
                        with pool.changed:
                            original = pool.live.get(name) if self.idle_run else None
                            live_slot = pool.live.get(name)
                            if live_slot and live_slot.device_ids == (self.tune_device,):
                                card = pool.router.devices().get(live_slot.gpus[0], {})
                                self.tune_checked.add((name, self.tune_device, live_slot.worker.engine_label,
                                                       measured.revision(pool, name), bool(card.get("display_active"))))
                            pool.tuner.pending.pop(name, None)
                        try:
                            measured.tune(pool, name, self.tune_device, self)
                        finally:
                            if self.idle_run:
                                self.reload(pool, name, original)
                        self.finished = i
                        self.store_batch("running")
                        continue
                    card = self.station.current_card()
                    preferred = (card["index"],) if card else None
                    lease = pool.lease_resident(name, self.cancel) if self.idle_run else pool.lease(
                        name, timeout=10, preferred_gpus=preferred, priority="background")
                    with lease as worker:
                        slot = pool.live[name]
                        for size in SIZES if full else SIZES[:1]:
                            if self.cancel.is_set():
                                raise Cancelled
                            self.progress = f"{i}/{len(names)} · {name} · {size//1024}K"
                            try:
                                self.trial(pool, name, slot, worker, size, extended)
                            except (RuntimeError,) + ERRORS as exc:
                                if self.idle_run and self.cancel.is_set():
                                    raise Cancelled from exc
                                self.record_issue(name, f"{size//1024}K test", exc)
                    if self.idle_run and self.cancel.is_set():
                        raise Cancelled
                    if full and not self.cancel.is_set():
                        from .model_pool import slot_limit
                        other = 2 if (slot.plan.get("slots") or 1) == 1 else 1
                        if other <= slot_limit(name, worker.engine):
                            stage = f"{other} slot trial"
                            self.progress = f"{i}/{len(names)} · {name} · {stage}"
                            with pool.trial_slots(name, other, preferred) as alternate:
                                self.trial(pool, name, pool.live[name], alternate, SIZES[0], extended)
                except (RuntimeError,) + ERRORS as exc:
                    if self.idle_run and isinstance(exc, PoolConflictError) and exc.code in ("active_generations", "device_occupied"):
                        raise Cancelled from exc
                    self.record_issue(name, stage, exc)
                self.finished = i
                self.store_batch("running")
            self.progress = "Completed with errors" if self.failures else "Completed"
            state = "completed"
        except Cancelled:
            state = "cancelled"
            if recheck_run:
                with self.lock:
                    if self.recheck and not self.user_cancelled:
                        self.pending.update(names[self.finished:])
            if self.suite == "tune" and self.idle_run and not self.user_cancelled:
                with pool.changed:
                    pool.tuner.pending[name] = self.tune_device
                self.next_tune = time.monotonic() + 180
            if self.idle_run and self.suite == "agent":
                with self.lock:
                    self.examined = {key for key in self.examined if key[0] not in names}
                self.next_check = time.monotonic() + 120
            self.progress = "Cancelled"
        except Exception:
            LOG.exception("Benchmark stopped")
            self.progress = "Failed. Check the station log."
        finally:
            self.store_batch(state)
            if not self.idle_run:
                self._restore_originals(pool, originals)
            with self.lock:
                self.running = False
                self.step_done = 0
                self.step_total = 0
            if self.idle_run:
                self.restore_batch()

    def trial(self, pool, name, slot, worker, size, extended=False):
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
        if size == SIZES[0] and extended:
            self.progress = f"{name} · Quality suite · {slots} slot(s)"
            row["quality"] = quality.run(worker, self.cancel)
        if size == SIZES[0] and self.suite == "agent":
            def progress(task):
                self.progress = f"{name} · Agent · {task}"
                if self.idle_run and (not self.qualify or pool._queue or slot.active > 1):
                    raise Cancelled
            row["agent"] = agentbench.run(worker, self.cancel, progress)
            row["agent"]["rating"] = agentbench.rating(row["agent"])
        if size == SIZES[0] and self.suite == "cyber":
            def cyber_progress(label):
                self.progress = f"{name} · Cyber · {label}"

            def cyber_step(done, total):
                self.step_done = done
                self.step_total = total

            row["cyber"] = cyberbench.run(worker, self.cancel, self.station.config,
                                          self.cyber_suites, progress=cyber_progress, on_step=cyber_step)
        if self.idle_run and self.cancel.is_set():
            raise Cancelled
        row["comparison"] = changes(row, history(self.path))
        save(self.path, row)
