"""Unified process supervisor across Basalt 0.6.2, llama.cpp b12977 (Qwen4), q27 0.8.1 (Qwen3.8),
and llama.cpp b12910 (Gemma 4, Inkling 2 Mini, and arbitrary local GGUFs).

Uses single-owner start cancellation (_start_cancel) so overlapping start/stop/switch actions never race.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from . import catalog, clients, hardware, provision, vram
from .config import Config, resource_path
from .engines import basalt as basalt_engine
from .engines import llamacpp as llamacpp_engine
from .engines import q27 as q27_engine
from .engines import qwen4 as qwen4_engine
from .gguf_meta import LocalLibrary

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
IS_WINDOWS = os.name == "nt"
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_POLL_NOISE = re.compile(r'"GET /(?:metrics|health|ping|slots|ui/state|v1/models|v1/status)(?:\?[^ ]*)? HTTP')
_SLEEP_MARKER = re.compile(r"sleeping|unloading model|model unloaded due to idle", re.I)
_WAKE_MARKER = re.compile(r"waking up|reloading model|model reloaded", re.I)

_READY_MARKERS = (
    "[api] engine ready:",
    "Application startup complete.",
    "server is listening on",
    "starting the main loop",
    "HTTP server listening",
)

_NTSTATUS = {
    0xC0000005: "Access violation (0xC0000005) — check GPU driver or reduce context/KV.",
    0xC0000135: "Missing DLL (0xC0000135) — CUDA 13.5 runtime DLLs missing; re-run engine install.",
    0xC0000409: "Stack buffer overrun (0xC0000409).",
    0xC000001D: "Illegal instruction (0xC000001D) — CPU/binary mismatch.",
}

_HINTS = (
    (re.compile(r"out of memory|cudaMalloc failed|ggml_backend_cuda_buffer_type_alloc_buffer|failed to allocate", re.I),
     "GPU ran out of VRAM. Lower Context Size, enable 4-bit KV cache, disable the drafter, or choose a smaller quant."),
    (re.compile(r"cublas|cudart|libcudart|nvcuda|driver version is insufficient", re.I),
     "CUDA runtime/driver issue. Update your NVIDIA driver (570+ for CUDA 13.5) or switch Backend to Vulkan."),
    (re.compile(r"draft model.*incompatible|vocab.*mismatch|speculative", re.I),
     "Speculative drafter incompatible with this checkpoint. Disable Speculative Decoding or switch drafter in Settings."),
    (re.compile(r"sm_120|blackwell|no kernel image", re.I),
     "Selected model/engine requires an RTX 50-series Blackwell GPU (sm_120). Choose a Gemma 4, Inkling, or Qwen4 Q4 model instead."),
)


def write_api_key_file(config: Config) -> None:
    path = config.key_file_path
    if not config.api_key:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config.api_key + "\n", encoding="utf-8")
    if not IS_WINDOWS:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def probe_api(config: Config, timeout: float = 1.5, *, require_ready: bool = False) -> dict | None:
    """Probe if the inference server on config.api_port is up (and optionally finished loading weights)."""
    headers = {"Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    base = f"http://{config.local_host}:{config.api_port}"
    if require_ready:
        try:
            req = urllib.request.Request(f"{base}/health", headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                raw_health = resp.read().decode("utf-8", errors="replace")
                try:
                    health = json.loads(raw_health) if raw_health.strip() else {}
                except ValueError:
                    health = {}
                if isinstance(health, dict) and (
                    health.get("loading") is True
                    or (health.get("service") == "basalt" and health.get("loaded") is False)
                ):
                    return None
        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                return None  # Still loading weights (llama.cpp & Basalt return 503 until ready)
            if exc.code not in (401, 403, 404):
                return None
        except Exception:
            return None
    try:
        req = urllib.request.Request(f"{base}/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
                models = [m.get("id") for m in (body.get("data") or []) if isinstance(m, dict) and m.get("id")]
                return {"ok": True, "models": models}
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return {"ok": True, "models": [], "auth_required": True}
    except Exception:
        pass
    return None


def build_launch_spec(
    config: Config,
    model_id: str,
    backend: str,
    card: dict | None,
    *,
    second_card: dict | None = None,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    library: LocalLibrary | None = None,
) -> dict:
    """Resolve plan + assets + exact subprocess command & env for any model (shared by start & --dry-run)."""
    mid = catalog.resolve_model_id(model_id)
    spec = catalog.get_model(mid, library)
    if spec is None:
        return {"ok": False, "error": f"Unknown model: {model_id}"}

    plan = vram.plan_fit(
        config, mid, card,
        host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib,
        second_card=second_card, library=library,
    )
    if not plan.get("ok"):
        return {"ok": False, "error": plan.get("error") or "Model does not fit", "plan": plan}

    inst = provision.check_installation(config, mid, backend, library=library, plan=plan)
    if not inst.get("ready"):
        return {
            "ok": False,
            "needs_setup": True,
            "error": f"Model/engine files missing ({inst.get('missing_gb', 0):.1f} GB to download).",
            "plan": plan,
            "install": inst,
        }

    assets = inst["assets"]
    engine = spec["engine"]
    gpu_idx = int(card["index"]) if (card and card.get("index") is not None) else None
    sec_idx = int(second_card["index"]) if (plan.get("split") and second_card and second_card.get("index") is not None) else None
    free_mib = float(card["mem_free"]) if (card and card.get("mem_free") is not None) else None
    api_id = catalog.model_api_id(mid, library)
    sub_id = catalog.subagent_api_id(mid, library)

    if engine == "basalt":
        bootstrap = resource_path("engines/basalt_runner.py")
        cuda_dir = Path(assets["cuda_lib_dir"]) if assets.get("cuda_lib_dir") else None
        cmd, env = basalt_engine.build_command(
            config,
            Path(assets["engine_path"]),
            Path(assets["model_dir"]),
            bootstrap,
            model_id=api_id,
            free_mib=free_mib,
            gpu_index=gpu_idx,
            cuda_lib_dir=cuda_dir,
        )
    elif engine == "llama_qwen4":
        cmd, env = qwen4_engine.build_command(
            config, mid,
            Path(assets["engine_path"]),
            Path(assets["model_dir"]),
            free_mib=free_mib,
            gpu_index=gpu_idx,
        )
    elif engine == "q27":
        cmd, env = q27_engine.build_command(
            config,
            Path(assets["engine_path"]),
            Path(assets["target_path"]),
            Path(assets["drafter_path"]) if assets.get("drafter_path") else None,
            context=int(plan["context"]),
            subagent_context=int(plan.get("subagent_context") or 0),
            gpu_index=gpu_idx,
        )
    elif engine == "llama_inkling":
        server_bin = Path(assets["engine_path"])
        device_id = llamacpp_engine.resolve_ggml_device(server_bin, card, backend) if backend != "cuda" else None
        kv_k, kv_v = llamacpp_engine.sanitize_kv_for_server(server_bin, plan["kv_k"], plan["kv_v"], backend=backend)
        cmd, env = llamacpp_engine.build_inkling_command(
            config, server_bin,
            target_path=Path(assets["target_path"]),
            model_id=api_id,
            subagent_model_id=sub_id,
            context=int(plan["context"]),
            kv_k=kv_k, kv_v=kv_v,
            batch_size=int(plan.get("batch_size") or 2048),
            ubatch_size=int(plan.get("ubatch_size") or 512),
            backend=backend,
            spec_type=str(plan.get("spec_type") or "none"),
            drafter_path=Path(assets["drafter_path"]) if assets.get("drafter_path") else None,
            draft_max=int(plan.get("draft_max") or 7),
            mmproj_path=Path(assets["mmproj_path"]) if assets.get("mmproj_path") else None,
            gpu_index=gpu_idx,
            device_id=device_id,
        )
    else:
        server_bin = Path(assets["engine_path"])
        device_id = llamacpp_engine.resolve_ggml_device(server_bin, card, backend) if backend != "cuda" else None
        kv_k, kv_v = llamacpp_engine.sanitize_kv_for_server(server_bin, plan["kv_k"], plan["kv_v"], backend=backend)
        cmd, env = llamacpp_engine.build_gemma_command(
            config, server_bin,
            target_path=Path(assets["target_path"]),
            model_id=api_id,
            subagent_model_id=sub_id,
            context=int(plan["context"]),
            kv_k=kv_k, kv_v=kv_v,
            batch_size=int(plan.get("batch_size") or 2048),
            ubatch_size=int(plan.get("ubatch_size") or 512),
            backend=backend,
            tuning=plan.get("tuning") or {},
            spec_type=str(plan.get("spec_type") or "none"),
            drafter_path=Path(assets["drafter_path"]) if assets.get("drafter_path") else None,
            draft_max=int(plan.get("draft_max") or 4),
            mmproj_path=Path(assets["mmproj_path"]) if assets.get("mmproj_path") else None,
            gpu_index=gpu_idx,
            second_gpu_index=sec_idx,
            device_id=device_id,
        )

    return {
        "ok": True,
        "model_id": mid,
        "api_model_id": api_id,
        "engine": engine,
        "engine_label": assets.get("engine_label", engine),
        "family": spec["family"],
        "plan": plan,
        "assets": assets,
        "cmd": cmd,
        "env": env,
    }


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if IS_WINDOWS:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True, timeout=10, creationflags=NO_WINDOW,
            )
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass


class Supervisor:
    """Owns the active inference subprocess across all 4 engines with cancel-safe transitions."""

    def __init__(self, config: Config, on_log_line=None) -> None:
        self.config = config
        self._on_log_line = on_log_line
        self._lock = threading.Lock()
        self._start_cancel = threading.Event()
        self._proc: subprocess.Popen | None = None
        self.state: str = "stopped"  # stopped | starting | running | sleeping | stopping | error
        self.model_id: str = ""
        self.api_model_id: str = ""
        self.engine: str = ""
        self.engine_label: str = ""
        self.family: str = ""
        self.backend: str = ""
        self.plan: dict | None = None
        self.error: str = ""
        self.hint: str = ""
        self.external: bool = False
        self.started_at: float = 0.0
        self.ready_at: float = 0.0
        self.agent_results: list[dict] = []
        self.free_before: dict[str, float] = {}
        self.log: deque[str] = deque(maxlen=400)

    def _append_log(self, line: str) -> None:
        clean = _ANSI.sub("", line).rstrip("\r\n")
        if not clean or _POLL_NOISE.search(clean):
            return
        with self._lock:
            self.log.append(clean)
            if self.state == "running" and _SLEEP_MARKER.search(clean):
                self.state = "sleeping"
            elif self.state == "sleeping" and _WAKE_MARKER.search(clean):
                self.state = "running"
        if self._on_log_line:
            try:
                self._on_log_line(clean)
            except Exception:
                pass

    def _diagnose(self, returncode: int | None, tail_lines: list[str]) -> tuple[str, str]:
        text = "\n".join(tail_lines[-60:])
        hint = ""
        for pat, msg in _HINTS:
            if pat.search(text):
                hint = msg
                break
        if returncode is not None and IS_WINDOWS:
            u32 = returncode & 0xFFFFFFFF
            if u32 in _NTSTATUS:
                return _NTSTATUS[u32], hint
        if returncode is not None:
            return f"Server exited with code {returncode}", hint
        return "Server stopped unexpectedly", hint

    def adopt_external(self) -> bool:
        probe = probe_api(self.config, timeout=1.0)
        if not probe:
            return False
        detected_engine = ""
        detected_label = ""
        base = f"http://{self.config.local_host}:{self.config.api_port}"
        headers = {"Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{base}/props", headers=headers), timeout=1.0) as resp:
                props = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(props, dict) and props.get("basalt"):
                detected_engine = "basalt"
                ver = (props.get("basalt") or {}).get("version") or "0.6.2"
                detected_label = f"Basalt {ver} (external)"
            elif isinstance(props, dict) and props.get("default_generation_settings"):
                detected_engine = "llama_gemma"
                detected_label = "llama.cpp (external)"
        except Exception:
            pass
        if not detected_engine:
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{base}/ui/state", headers=headers), timeout=1.0) as resp:
                    if resp.status == 200:
                        detected_engine = "q27"
                        detected_label = "q27 (external)"
            except Exception:
                pass
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False
            self.state = "running"
            self.external = True
            self.error = ""
            self.hint = ""
            if detected_engine:
                self.engine = detected_engine
                self.engine_label = detected_label
            models = probe.get("models") or []
            if models:
                self.api_model_id = str(models[0])
            self.started_at = self.started_at or time.time()
            self.ready_at = self.ready_at or time.time()
        return True

    def start(
        self,
        model_id: str,
        backend: str,
        card: dict | None,
        *,
        all_gpus: list[dict] | None = None,
        host_ram_gib: float = 0.0,
        avail_ram_gib: float = 0.0,
        library: LocalLibrary | None = None,
    ) -> tuple[bool, str]:
        self.stop()

        rows = all_gpus or ([card] if card else [])
        free_snap = {hardware.gpu_key(r): float(r["mem_free"]) for r in rows if r.get("mem_free") is not None}
        sec = hardware.second_card(rows, card) if self.config.second_gpu else None

        launch = build_launch_spec(
            self.config, model_id, backend, card,
            second_card=sec, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library,
        )
        if not launch.get("ok"):
            err = launch.get("error") or "Unable to start model"
            with self._lock:
                self.state = "error" if not launch.get("needs_setup") else "stopped"
                self.error = err
                self.plan = launch.get("plan")
            return False, err

        cancel_ev = threading.Event()
        with self._lock:
            self._start_cancel = cancel_ev
            self.state = "starting"
            self.model_id = launch["model_id"]
            self.api_model_id = launch["api_model_id"]
            self.engine = launch["engine"]
            self.engine_label = launch["engine_label"]
            self.family = launch["family"]
            self.backend = backend
            self.plan = launch["plan"]
            self.error = ""
            self.hint = ""
            self.external = False
            self.started_at = time.time()
            self.ready_at = 0.0
            self.free_before = free_snap
            self.log.clear()

        def _stale() -> bool:
            return cancel_ev.is_set() or self._start_cancel is not cancel_ev

        def worker() -> None:
            try:
                write_api_key_file(self.config)
                self._append_log(f"=== AI Station launching {launch['model_id']} ({launch['engine_label']}) ===")
                self._append_log("Plan: " + vram.describe_plan(launch["plan"]))
                if _stale():
                    return

                popen_kw: dict = {
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "stdin": subprocess.DEVNULL,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "bufsize": 1,
                    "env": launch["env"],
                }
                if IS_WINDOWS:
                    popen_kw["creationflags"] = NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    popen_kw["start_new_session"] = True

                proc = subprocess.Popen(launch["cmd"], **popen_kw)
                with self._lock:
                    if _stale():
                        _terminate_process_tree(proc)
                        return
                    self._proc = proc

                ready_ev = threading.Event()

                def reader() -> None:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        self._append_log(raw_line)
                        if not ready_ev.is_set() and any(m in raw_line for m in _READY_MARKERS):
                            ready_ev.set()

                t_read = threading.Thread(target=reader, name="engine-stdout", daemon=True)
                t_read.start()

                # Wait until server reports ready on /health + /v1/models or process exits
                deadline = time.time() + 600.0
                became_ready = False
                while time.time() < deadline:
                    if _stale():
                        _terminate_process_tree(proc)
                        return
                    if proc.poll() is not None:
                        break
                    if probe_api(self.config, timeout=1.5, require_ready=True) is not None:
                        became_ready = True
                        break
                    time.sleep(0.6)

                if _stale():
                    _terminate_process_tree(proc)
                    return

                if became_ready:
                    ctx = int(launch["plan"].get("context") or 131_072)
                    sub_ctx = int(launch["plan"].get("subagent_context") or 0)
                    agent_res = clients.sync_agents(
                        self.config, launch["model_id"], ctx, library=library, subagent_ctx=sub_ctx,
                    )
                    with self._lock:
                        if _stale():
                            return
                        self.state = "running"
                        self.ready_at = time.time()
                        self.agent_results = agent_res
                    self._append_log(f"=== Engine ready on http://{self.config.local_host}:{self.config.api_port}/v1 ===")
                    # Monitor until exit
                    rc = proc.wait()
                    t_read.join(timeout=2.0)
                    with self._lock:
                        if _stale() or self.state in ("stopping", "stopped"):
                            self._proc = None
                            return
                        err, hint = self._diagnose(rc, list(self.log))
                        self.state = "error"
                        self.error = err
                        self.hint = hint
                        self._proc = None
                else:
                    rc = proc.poll()
                    if rc is None:
                        _terminate_process_tree(proc)
                    t_read.join(timeout=2.0)
                    with self._lock:
                        if _stale():
                            return
                        err, hint = self._diagnose(rc, list(self.log))
                        if rc is None:
                            err = "Timed out waiting for inference engine to become ready."
                        self.state = "error"
                        self.error = err
                        self.hint = hint
                        self._proc = None
            except Exception as exc:
                with self._lock:
                    if _stale():
                        return
                    self.state = "error"
                    self.error = str(exc)
                    self._proc = None

        threading.Thread(target=worker, name="supervisor-start", daemon=True).start()
        return True, "Starting"

    def stop(self) -> None:
        with self._lock:
            self._start_cancel.set()
            proc = self._proc
            self._proc = None
            if self.state != "stopped":
                self.state = "stopping"
        if proc is not None:
            _terminate_process_tree(proc)
        with self._lock:
            self.state = "stopped"
            self.external = False
            self.error = ""
            self.hint = ""

    def snapshot(self) -> dict:
        with self._lock:
            uptime = round(time.time() - self.ready_at, 1) if (self.state in ("running", "sleeping") and self.ready_at) else 0.0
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
                "log": list(self.log)[-150:],
            }
