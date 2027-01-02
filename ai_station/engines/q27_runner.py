#!/usr/bin/env python3
"""Native q27 launcher wrapper for AI Station (Windows & Linux).

Starts mkyt/qwen3-27b-5090's frontend/server.py without modifying upstream files, adding:
- Automatic Q27_LIB and Q27_DRAFT_VOCAB resolution (avoids Windows MAX_PATH issues)
- Explicit --draft-dir binding so AI Station's models folder is used directly
- Optional API key enforcement via AI_STATION_API_KEY / QWEN_STATION_API_KEY (Bearer or x-api-key)
- Second served model alias with its own context limit and optional main-session-first priority
"""

from __future__ import annotations

import collections
import hmac
import ipaddress
import os
import pathlib
import sys
import threading
import time

_REQ_LOCAL = threading.local()


def _pop_opt(argv: list[str], flag: str) -> str:
    if flag not in argv:
        return ""
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise SystemExit(f"{flag} requires a value")
    value = argv[idx + 1]
    del argv[idx : idx + 2]
    return value


def _env(name: str, fallback: str, default: str = "") -> str:
    return (os.environ.get(name) or os.environ.get(fallback) or default).strip()


def _insert_waiting(sched, seq, front: bool = False) -> None:
    items = [o for o in sched.waiting if o is not seq]
    prio = getattr(seq, "priority", 0)
    idx = 0
    for i, item in enumerate(items):
        item_prio = getattr(item, "priority", 0)
        if item_prio < prio or (not front and item_prio == prio):
            idx = i + 1
        else:
            break
    items.insert(idx, seq)
    sched.waiting = collections.deque(items)


def _install_worker_main_first(worker_module) -> None:
    if getattr(worker_module, "_station_main_first", False):
        return
    worker_module._station_main_first = True

    seq_cls = worker_module.Seq
    sched_cls = worker_module.Scheduler
    orig_seq_init = seq_cls.__init__
    orig_submit = sched_cls.submit
    orig_can_prefill = sched_cls.can_prefill
    orig_suspend = sched_cls.suspend
    orig_stats = getattr(sched_cls, "stats", None)

    def seq_init(self, rid, req, now):
        orig_seq_init(self, rid, req, now)
        self.priority = int(req.get("priority", 0))

    def submit(self, rid, req):
        orig_submit(self, rid, req)
        s = self.by_id.get(rid)
        if s is None:
            return
        if s.share_with is not None and getattr(s.share_with, "priority", 0) > s.priority:
            s.share_with, s.share_len = None, 0
            s.reusable = self.reusable(s.prompt)
            s.at = self.checkpoints(s.prompt, s.reusable)
            s.est_cached = s.reusable
        if s in self.waiting:
            _insert_waiting(self, s, front=False)
            if self.waiting and self.waiting[0] is s:
                self.held_until = (None, 0.0)

    def can_prefill(self, s):
        o = s.share_with
        if o is not None and (o.dead or o not in self.alive or getattr(o, "priority", 0) > s.priority):
            s.share_with, s.share_len = None, 0
        return orig_can_prefill(self, s)

    def suspend(self, v):
        if not v.started:
            if v in self.alive:
                self.alive.remove(v)
            v.est_cached = v.reusable
            v.held = False
            _insert_waiting(self, v, front=True)
            return
        orig_suspend(self, v)
        if v in self.waiting:
            _insert_waiting(self, v, front=True)

    def _needs_room(self, s) -> bool:
        if not self.alive:
            return False
        if (self.admit_kv or s.preempted) and not self.kv_room(s):
            return True
        if self.min_tps > 0 and self.predicted_rate(len(self.alive) + 1) < self.min_tps:
            return True
        return False

    def admit_main_first(self):
        while self.waiting:
            head = self.waiting[0]
            if getattr(head, "priority", 0) == 0:
                if len(self.alive) >= self.max_seqs or _needs_room(self, head):
                    subs = [o for o in self.alive if getattr(o, "priority", 0) > 0 and not o.dead]
                    if subs:
                        victim = max(subs, key=lambda o: o.arrival)
                        self.suspend(victim)
                        self.held_until = (None, 0.0)
                        continue
                    if len(self.alive) >= self.max_seqs:
                        break
                if not self.admit(head):
                    break
                self.alive.append(self.waiting.popleft())
            else:
                if len(self.alive) >= self.max_seqs or not self.admit(head):
                    break
                self.alive.append(self.waiting.popleft())

    def pick(self):
        prefills = [s for s in self.alive if s.phase == worker_module.PREFILL and self.can_prefill(s)]
        decodes = [s for s in self.alive if s.phase == worker_module.DECODE]
        if not prefills:
            self.credit = 0.0
        main_prefills = [s for s in prefills if getattr(s, "priority", 0) == 0]
        main_decodes = [s for s in decodes if getattr(s, "priority", 0) == 0]
        if main_prefills and (not main_decodes or self.credit <= 0):
            return ("prefill", min(main_prefills, key=lambda s: (s.rest(), s.arrival)))
        if prefills and (not decodes or self.credit <= 0):
            return ("prefill", min(prefills, key=lambda s: (getattr(s, "priority", 0), s.rest(), s.arrival)))
        if self.batch and len(decodes) >= 2:
            return ("batch", decodes)
        if decodes:
            return ("decode", min(decodes, key=lambda s: (getattr(s, "priority", 0), s.last_run)))
        return None

    def _guarded(self, kind, s):
        while True:
            if kind == "batch":
                s = [o for o in s if o.phase == worker_module.DECODE and not o.dead]
                if len(s) < 2:
                    if not s:
                        return None
                    kind, s = "decode", s[0]
            try:
                if kind == "batch":
                    return self.batch_turn(s)
                return self.prefill_turn(s) if kind == "prefill" else self.decode_turn(s)
            except self.KvFull:
                if kind != "batch" and s.started and s is self.cur:
                    s.fed = self.engine.pos
                started = [o for o in self.alive if o.started and not o.dead]
                victim = max(started, key=lambda o: (getattr(o, "priority", 0), o.arrival), default=None)
                if victim is None or (kind != "batch" and started == [s]):
                    worker_module.log(f"{s.rid}: the KV pool cannot hold it ({self.engine.pos} tokens)")
                    self.finish(s, "length")
                    return None
                self.suspend(victim)
                if victim is s:
                    return None
            except worker_module.ImageError as e:
                worker_module.log(f"{s.rid}: {e}")
                self.send("error", s.rid, str(e), 400)
                self.finish(s, "error", save=False, notify=False)
                self.engine.reset()
                self.cur = None
                return None
            except RuntimeError as e:
                msg = str(e)
                if "check failed" not in msg:
                    raise
                for o in s if kind == "batch" else [s]:
                    worker_module.log(f"{o.rid}: {msg}")
                    self.send("event", o.rid, "error", msg)
                    self.send("error", o.rid, msg)
                    self.finish(o, "error", save=False, notify=False)
                self.engine.reset()
                self.cur = None
                return None

    guarded_attr = "guarded" if hasattr(sched_cls, "guarded") else "_guarded"

    def run(self):
        self.send("ready", {"max_tokens": self.engine.max_tokens, "max_seqs": self.engine_seqs, "spec": self.spec,
                            "vision": self.engine.has_vision})
        self.send("memory", self.engine.memory_report())
        self.send("config", self.settings(), None)
        while True:
            self.poll(block=not self.alive and not self.waiting)
            if not self.waiting or self.held_until[0] is not self.waiting[0]:
                self.blocked = None
            self._admit_main_first()
            job = self.pick()
            if job:
                getattr(self, guarded_attr)(*job)
            self.report(force=not (self.alive or self.waiting))

    seq_cls.__init__ = seq_init
    sched_cls.submit = submit
    sched_cls.can_prefill = can_prefill
    sched_cls.suspend = suspend
    sched_cls._admit_main_first = admit_main_first
    sched_cls.pick = pick
    setattr(sched_cls, guarded_attr, _guarded)
    sched_cls.run = run
    if orig_stats is not None:
        def stats_with_role(self):
            snap = orig_stats(self)
            seqs = snap.get("seqs") if isinstance(snap, dict) else None
            if isinstance(seqs, list):
                for entry in seqs:
                    if isinstance(entry, dict):
                        seq_obj = self.by_id.get(entry.get("rid"))
                        entry["role"] = "subagent" if getattr(seq_obj, "priority", 0) > 0 else "main"
            return snap

        sched_cls.stats = stats_with_role


def run_worker(conn, cfg) -> None:
    extra_paths: list[str] = []
    eng_py = cfg.get("engine_python") if isinstance(cfg, dict) else None
    if eng_py:
        root = pathlib.Path(eng_py).resolve().parents[1]
        for candidate in (root / "frontend", pathlib.Path(eng_py), root / "reference"):
            if candidate.is_dir():
                extra_paths.append(str(candidate))
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry:
            extra_paths.append(entry)
    for path_str in reversed(extra_paths):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    import worker as q27_worker

    _install_worker_main_first(q27_worker)
    q27_worker.run(conn, cfg)


def _install_subagent(server_module, subagent_model: str, subagent_context: int = 0, main_first: bool = False) -> None:
    if not subagent_model or subagent_model == getattr(server_module, "MODEL_NAME", ""):
        return

    handler_cls = server_module.Handler
    server_cls = server_module.Server
    engine_cls = getattr(server_module, "EngineClient", None)
    main_model = server_module.MODEL_NAME
    margin = getattr(server_module, "SPEC_MARGIN", 16)

    def _subagent_cap(srv) -> int:
        if subagent_context > 0:
            return min(subagent_context, srv.max_tokens)
        return srv.max_tokens

    def _card(model_id: str, max_len: int) -> dict:
        start_t = getattr(server_module, "START_TIME", time.time())
        return {
            "id": model_id,
            "object": "model",
            "type": "model",
            "display_name": model_id,
            "created": int(start_t),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start_t)),
            "owned_by": "local",
            "max_model_len": max_len,
        }

    orig_get = handler_cls.do_GET

    def subagent_get(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/v1/models":
            main_card = _card(main_model, self.srv.max_tokens)
            sub_card = _card(subagent_model, _subagent_cap(self.srv))
            self._json(200, {
                "object": "list",
                "data": [main_card, sub_card],
                "has_more": False,
                "first_id": main_model,
                "last_id": subagent_model,
            })
            return
        if path == f"/v1/models/{main_model}":
            self._json(200, _card(main_model, self.srv.max_tokens))
            return
        if path == f"/v1/models/{subagent_model}":
            self._json(200, _card(subagent_model, _subagent_cap(self.srv)))
            return
        return orig_get(self)

    handler_cls.do_GET = subagent_get

    def _wrap_route(orig_fn):
        def wrapped(self, body):
            is_sub = self._model(body) == subagent_model
            _REQ_LOCAL.is_subagent = is_sub
            try:
                return orig_fn(self, body)
            finally:
                _REQ_LOCAL.is_subagent = False

        return wrapped

    for route_name in ("chat", "completions", "messages", "responses_api"):
        if hasattr(handler_cls, route_name):
            setattr(handler_cls, route_name, _wrap_route(getattr(handler_cls, route_name)))

    def patched_limit(self, n_prompt, anthropic=False):
        cap = _subagent_cap(self) if getattr(_REQ_LOCAL, "is_subagent", False) else self.max_tokens
        left = cap - n_prompt - margin
        if left <= 0:
            if anthropic:
                raise server_module.ApiError(
                    400, f"prompt is too long: {n_prompt} tokens > {cap - margin - 1} maximum"
                )
            raise server_module.ApiError(
                400,
                f"This model's maximum context length is {cap} tokens. However, your "
                f"request has {n_prompt} input tokens. Please reduce the length of the input.",
            )
        return left

    server_cls.limit = patched_limit

    if main_first and engine_cls is not None and hasattr(engine_cls, "submit"):
        orig_submit = engine_cls.submit

        def priority_submit(self, req, *args, **kwargs):
            tagged = dict(req)
            tagged["priority"] = 1 if getattr(_REQ_LOCAL, "is_subagent", False) else 0
            return orig_submit(self, tagged, *args, **kwargs)

        engine_cls.submit = priority_submit


_REASONING_OFF = {"none", "off", "disabled"}
_REASONING_MAP = {
    "minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh",
}


def _normalize_template_kwargs(kw: dict, effort: object = None, enable_thinking: object = None, thinking_default: bool = True) -> dict:
    out = dict(kw)
    if "enable_thinking" not in out and isinstance(enable_thinking, bool):
        out["enable_thinking"] = enable_thinking
    if "reasoning_effort" not in out and "enable_thinking" not in out and isinstance(effort, str):
        key = effort.strip().lower()
        if key in _REASONING_OFF:
            out["enable_thinking"] = False
        elif key in _REASONING_MAP:
            out["reasoning_effort"] = _REASONING_MAP[key]
    if "reasoning_effort" in out:
        raw = out["reasoning_effort"]
        if isinstance(raw, str):
            key = raw.strip().lower()
            if key in _REASONING_OFF:
                out.pop("reasoning_effort", None)
                out["enable_thinking"] = False
            elif key in _REASONING_MAP:
                out["reasoning_effort"] = _REASONING_MAP[key]
        elif raw is None:
            out.pop("reasoning_effort", None)
    out.setdefault("enable_thinking", thinking_default)
    return out


def _float_env(name: str, default: float, lo: float = -2.0, hi: float = 2.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    return max(lo, min(hi, val))


def _install_reasoning_compat(server_module) -> None:
    def _merge_profile(kw: dict, effort: object, enable: object, profile: object) -> tuple[dict, object]:
        if not isinstance(profile, dict):
            return kw, effort
        base = dict(profile.get("chat_template_kwargs") or {})
        base.update(kw)
        if effort is None and enable is None and "enable_thinking" not in kw and "reasoning_effort" not in kw:
            effort = profile.get("reasoning_effort")
        return base, effort

    def compat_template_kwargs(body, thinking_default=True, efforts=None, profile=None):
        del efforts
        kw = dict(body.get("chat_template_kwargs") or {})
        effort = body.get("reasoning_effort")
        if effort is None and isinstance(body.get("reasoning"), dict):
            effort = body["reasoning"].get("effort")
        enable = body.get("enable_thinking") if isinstance(body.get("enable_thinking"), bool) else None
        if enable is None and isinstance(body.get("thinking"), dict):
            ttype = body["thinking"].get("type")
            if ttype in ("enabled", "adaptive", "disabled"):
                enable = ttype != "disabled"
        kw, effort = _merge_profile(kw, effort, enable, profile)
        resolved = _normalize_template_kwargs(kw, effort=effort, enable_thinking=enable, thinking_default=thinking_default)
        _REQ_LOCAL.thinking_for = (body, resolved.get("enable_thinking", True) is not False)
        return resolved

    def compat_responses_kwargs(body, thinking_default=True, efforts=None, profile=None):
        del efforts
        kw = dict(body.get("chat_template_kwargs") or {})
        effort = (body.get("reasoning") or {}).get("effort") if isinstance(body.get("reasoning"), dict) else None
        if effort is None:
            effort = body.get("reasoning_effort")
        kw, effort = _merge_profile(kw, effort, None, profile)
        resolved = _normalize_template_kwargs(kw, effort=effort, thinking_default=thinking_default)
        _REQ_LOCAL.thinking_for = (body, resolved.get("enable_thinking", True) is not False)
        return resolved

    def compat_anthropic_kwargs(body, thinking_default=True, efforts=None, profile=None):
        del efforts
        kw = {}
        th = body.get("thinking")
        if isinstance(th, dict) and th.get("type") in ("enabled", "adaptive", "disabled"):
            kw["enable_thinking"] = th["type"] != "disabled"
        effort = (body.get("output_config") or {}).get("effort") if isinstance(body.get("output_config"), dict) else None
        if isinstance(effort, str):
            key = effort.strip().lower()
            if key in _REASONING_OFF:
                kw["enable_thinking"] = False
            elif key in _REASONING_MAP:
                kw["reasoning_effort"] = _REASONING_MAP[key]
        kw.update(body.get("chat_template_kwargs") or {})
        kw, prof_effort = _merge_profile(kw, None, kw.get("enable_thinking"), profile)
        resolved = _normalize_template_kwargs(kw, effort=prof_effort, thinking_default=thinking_default)
        _REQ_LOCAL.thinking_for = (body, resolved.get("enable_thinking", True) is not False)
        return resolved

    server_module.template_kwargs = compat_template_kwargs
    server_module.responses_template_kwargs = compat_responses_kwargs
    server_module.anthropic_template_kwargs = compat_anthropic_kwargs

    orig_sampling_of = getattr(server_module, "sampling_of", None)
    if orig_sampling_of is not None:
        def compat_sampling_of(body, top_k_key="top_k", *args, **kwargs):
            entry = getattr(_REQ_LOCAL, "thinking_for", None)
            _REQ_LOCAL.thinking_for = None
            thinking = entry[1] if (isinstance(entry, tuple) and entry[0] is body) else None
            result = dict(orig_sampling_of(body, top_k_key, *args, **kwargs))
            if result.get("temperature", 0.0) <= 0.0:
                return result
            if thinking is False:
                if body.get("temperature") is None:
                    result["temperature"] = 0.7
                if body.get("top_p") is None:
                    result["top_p"] = 0.8
                if body.get("presence_penalty") is None:
                    result["presence_penalty"] = _float_env("AI_STATION_NONTHINK_PRESENCE_PENALTY", 1.5)
            elif thinking is True:
                if body.get("presence_penalty") is None:
                    result["presence_penalty"] = _float_env("AI_STATION_PRESENCE_PENALTY", 0.2)
            return result

        server_module.sampling_of = compat_sampling_of


def _install_auth(server_module, api_key: str) -> None:
    if not api_key:
        return
    handler_cls = server_module.Handler
    orig_get = handler_cls.do_GET
    orig_post = handler_cls.do_POST
    exempt_get = {"/health", "/metrics", "/ui/state", "/version"}

    def _authorized(handler) -> bool:
        auth = (handler.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            if hmac.compare_digest(auth[7:].strip(), api_key):
                return True
        xkey = (handler.headers.get("x-api-key") or "").strip()
        if xkey and hmac.compare_digest(xkey, api_key):
            return True
        return False

    def _is_loopback(handler) -> bool:
        try:
            return ipaddress.ip_address(handler.client_address[0]).is_loopback
        except ValueError:
            return False

    def checked_get(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in exempt_get and _is_loopback(self):
            return orig_get(self)
        if not _authorized(self):
            return self._error(401, "Invalid or missing API key.", "authentication_error")
        return orig_get(self)

    def checked_post(self):
        if not _authorized(self):
            return self._error(401, "Invalid or missing API key.", "authentication_error")
        return orig_post(self)

    handler_cls.do_GET = checked_get
    handler_cls.do_POST = checked_post


def main() -> int:
    argv = list(sys.argv[1:])
    runtime_dir = pathlib.Path(_pop_opt(argv, "--runtime-dir") or ".").resolve()
    draft_dir = _pop_opt(argv, "--draft-dir")
    app_root = runtime_dir / "app" if (runtime_dir / "app" / "frontend" / "server.py").is_file() else runtime_dir

    lib = app_root / "engine" / "build" / "q27.dll" if os.name == "nt" else runtime_dir / "lib" / "libq27.so"
    if lib.is_file():
        os.environ["Q27_LIB"] = str(lib)
        os.environ["QJET_LIB"] = str(lib)
    vocab = app_root / "bench" / "draft-vocab" / "vocab-128k.txt"
    if vocab.is_file():
        os.environ.setdefault("Q27_DRAFT_VOCAB", str(vocab))

    runner_dir = pathlib.Path(__file__).resolve().parent
    added: list[str] = []
    for extra in (
        runner_dir,
        runtime_dir / "site-packages",
        app_root / "frontend",
        app_root / "engine" / "python",
        app_root / "reference",
    ):
        if extra.is_dir():
            s = str(extra)
            if s not in sys.path:
                sys.path.insert(0, s)
            added.append(s)
    if added:
        prev = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = os.pathsep.join([*added, *([prev] if prev else [])])

    if draft_dir:
        import qwen27b.paths as q27_paths

        draft_path = pathlib.Path(draft_dir)
        draft_pins = set(q27_paths.DRAFTS.values())
        orig_snapshot = q27_paths.snapshot

        def _patched_snapshot(repo: str, rev: str) -> pathlib.Path:
            if (repo, rev) in draft_pins:
                return draft_path
            return orig_snapshot(repo, rev)

        q27_paths.snapshot = _patched_snapshot
        q27_paths.draft_snapshot = lambda spec=None, _p=draft_path: _p

    import server as q27_server

    subagent_model = _env("AI_STATION_SUBAGENT_MODEL", "QWEN_STATION_SUBAGENT_MODEL")
    try:
        subagent_context = max(0, int(_env("AI_STATION_SUBAGENT_CONTEXT", "QWEN_STATION_SUBAGENT_CONTEXT", "0") or "0"))
    except ValueError:
        subagent_context = 0
    main_first = _env("AI_STATION_MAIN_FIRST", "QWEN_STATION_MAIN_FIRST") == "1"

    _install_reasoning_compat(q27_server)
    _install_subagent(q27_server, subagent_model, subagent_context=subagent_context, main_first=main_first)
    if main_first:
        import q27_runner as runner_mod

        q27_server.worker.run = runner_mod.run_worker

    _install_auth(q27_server, _env("AI_STATION_API_KEY", "QWEN_STATION_API_KEY"))

    sys.argv = [str(app_root / "frontend" / "server.py"), *argv]
    q27_server.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
