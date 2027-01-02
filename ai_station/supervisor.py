"""Unified process supervisor across Basalt, Strata (AMD HIP / CUDA Qwen4),
llama.cpp b13895-nvfp4kv (Qwen4), q27 0.18.1 (Qwen3.8), and llama.cpp b13895 (Gemma 4, Inkling 2 Mini, and local GGUFs).

Uses single-owner start cancellation (_start_cancel) so overlapping start/stop/switch actions never race.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from . import catalog, clients, engine_trial, hardware, provision, vram
from .config import Config, data_dir, resource_path
from .engines import basalt as basalt_engine
from .engines import llamacpp as llamacpp_engine
from .engines import q27 as q27_engine
from .engines import qwen4 as qwen4_engine
from .engines import runtime_store
from .engines import glimmer, strata as strata_engine
from .gguf_meta import LocalLibrary

LOG = logging.getLogger("ai-station")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
IS_WINDOWS = os.name == "nt"
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_POLL_NOISE = re.compile(r'"GET /(?:metrics|health|ping|slots|ui/state|v1/models|v1/status)(?:\?[^ ]*)? HTTP')
_SLEEP_MARKER = re.compile(r"sleeping|unloading model|model unloaded due to idle", re.I)
_WAKE_MARKER = re.compile(r"waking up|reloading model|model reloaded", re.I)

_READY_MARKERS = (
    "[api] engine ready:",
    "ready: http://",
    "Application startup complete.",
    "server is listening on",
    "listening on http://",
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
    (re.compile(r"out of (?:device )?memory|cudaMalloc failed|ggml_backend_cuda_buffer_type_alloc_buffer|failed to allocate|lower --max-context|needs \d+ MiB,\s*\d+ MiB available", re.I),
     "GPU ran out of VRAM. Lower Context Size, enable 4-bit KV cache (NVFP4), disable the drafter, or choose a smaller quant."),
    (re.compile(r"cublas|cudart|libcudart|nvcuda|driver version is insufficient", re.I),
     "CUDA runtime/driver issue. Update your NVIDIA driver (570+ for CUDA 13.5) or switch Backend to Vulkan."),
    (re.compile(r"draft model.*incompatible|vocab.*mismatch|speculative", re.I),
     "Speculative drafter incompatible with this checkpoint. Disable Speculative Decoding or switch drafter in Settings."),
    (re.compile(r"sm_120|blackwell|no kernel image", re.I),
     "Selected model/engine requires an RTX 50-series Blackwell GPU (sm_120). Choose a Strata, Gemma 4, Inkling, or Qwen4 Q4 model instead."),
    (re.compile(r"tokenizer is missing|vocab\.json", re.I),
     "Strata tokenizer files (vocab.json / merges.txt) were missing or incomplete. Retry Load to compile automatically, or update AI Station."),
    (re.compile(r"hipError|hipGetDeviceCount|no hip device|amdgpu|adrenalin|strata-q4-lite.*exit", re.I),
     "AMD HIP/Strata GPU error. Update AMD Adrenalin drivers (Windows) or verify /dev/kfd + video/render permissions (Linux), or raise Desktop VRAM Reserve."),
)

_CLI_ERROR_RE = re.compile(
    r"(?:(?:^|\b)(?:server\.py|strata-q4-lite|llama-server|basalt)(?:\.exe)?:\s*error:|\[(?:server|engine)\]\s*error:)\s*(.+)",
    re.I,
)
# llama.cpp log lines: time, level, component, message.
_LLAMA_ERROR_RE = re.compile(r"^[\d.]+ E .*?error loading model: (.+)|^[\d.]+ E (?:\S+ +)?(\S.*)")
_PYTHON_ERROR_RE = re.compile(r"^(?:[A-Za-z_][\w.]*)?(?:Error|Exception): \S")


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
                    or health.get("loaded") is False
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


def _wait_for_basalt_experts(plan: dict, mode: str, card: dict | None, cancel: threading.Event, log) -> None:
    """Give a departing GPU workload time to release VRAM before Basalt sizes its cache."""
    nvfp4_keys = (
        basalt_engine.KEY,
        basalt_engine.KEY_CYBER_REZRAF,
        basalt_engine.KEY_CYBER_SERGIOGMN,
        basalt_engine.KEY_CYBER_RUMIII,
    )
    if (mode != "max_speed" or plan.get("model_id") not in nvfp4_keys
            or plan.get("split") or not card or card.get("index") is None):
        return
    target = vram.BASALT_NVFP4_EXPERTS_MIB + vram.basalt_headroom_mib(plan.get("basalt_loop", "off"))
    # The dashboard snapshot may predate the previous engine's shutdown.
    deadline = time.monotonic() + 30
    for attempt in range(31):
        rows = hardware._query_nvidia(timeout=1.0)
        free = next((r.get("mem_free") for r in rows if hardware.gpu_key(r) == hardware.gpu_key(card)), None)
        if free is None or free >= target:
            return
        if not attempt:
            log(f"Max Speed: waiting up to 30s for {target} MiB free on {card.get('name') or 'GPU'} to fit all experts.")
        remaining = deadline - time.monotonic()
        if remaining <= 0 or attempt == 30:
            log(f"Max Speed: only {free:.0f} MiB free. Starting with adaptive GPU/RAM placement.")
            return
        if cancel.wait(min(1.0, remaining)):
            return


def build_launch_spec(config: Config, model_id: str, *args, library: LocalLibrary | None = None, **kwargs) -> dict:
    """Plan a start with the engine selected for this model's family."""
    spec = catalog.get_model(catalog.resolve_model_id(model_id), library) or {}
    with runtime_store.for_family(spec.get("family", "")):
        return _build_launch_spec(config, model_id, *args, library=library, **kwargs)


def _build_launch_spec(
    config: Config,
    model_id: str,
    backend: str,
    card: dict | None,
    *,
    second_card: dict | None = None,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    library: LocalLibrary | None = None,
    extra_vram_reserve_mib: int = 0,
    require_split: bool = False,
    all_gpus: list[dict] | None = None,
) -> dict:
    """Resolve plan + assets + exact subprocess command & env for any model (shared by start & --dry-run)."""
    mid = catalog.resolve_model_id(model_id)
    spec = catalog.get_model(mid, library)
    if spec is None:
        return {"ok": False, "error": f"Unknown model: {model_id}"}
    config = config.for_model(mid)

    fit_options = dict(
        backend=backend,
        host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib,
        second_card=second_card, library=library,
        extra_vram_reserve_mib=extra_vram_reserve_mib,
        require_split=require_split,
    )
    plan = vram.plan_fit(config, mid, card, **fit_options)
    if not plan.get("ok"):
        return {"ok": False, "error": plan.get("error") or "Model does not fit", "plan": plan}
    if require_split and not plan.get("split"):
        return {"ok": False, "error": "Requested GPU split is unavailable or does not fit", "plan": plan}

    inst = provision.check_installation(
        config, mid, backend, library=library, plan=plan, card=card, host_ram_gib=host_ram_gib,
    )
    if not inst.get("ready"):
        miss_gb = float(inst.get("missing_gb") or 0.0)
        miss_keys = {f.get("key") for f in (inst.get("missing") or [])}
        if "basalt_ista_pack" in miss_keys and miss_gb == 0.0 and inst.get("engine_ready"):
            err_msg = "ISTA -> Basalt pack needs one-time local conversion (~2 min, 0 GB download)."
        elif "basalt_muse_pack" in miss_keys and miss_gb == 0.0 and inst.get("engine_ready"):
            err_msg = "Muse Glimmer 1.5 -> Basalt pack needs one-time local conversion (~2 min, 0 GB download)."
        elif "basalt_mistral5_pack" in miss_keys and miss_gb == 0.0 and inst.get("engine_ready"):
            err_msg = "Mistral 5 Nano -> Basalt pack needs one-time local conversion (~4 min, 0 GB download)."
        elif basalt_engine.is_museglimmer(mid) and not inst.get("engine_ready"):
            err_msg = (
                "Basalt 0.10.0+ (museglimmer engine) is required for Muse Glimmer 1.5 Basalt packs. "
                "Click Setup/Load to install Basalt automatically, or select a llama.cpp GGUF variant."
            )
        elif basalt_engine.is_mistral5(mid) and not inst.get("engine_ready"):
            err_msg = (
                "Basalt 0.10.0+ (mistral5 engine) is required for Mistral 5 Nano Basalt packs. "
                "Click Setup/Load to install Basalt automatically, or select a llama.cpp GGUF variant."
            )
        elif spec.get("engine") == "llama_mistral5" and not inst.get("engine_ready"):
            err_msg = (
                f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}+ (nemochonk engine) is required for Mistral 5 Nano GGUFs. "
                "Click Setup/Load to install it automatically."
            )
        elif (miss_keys & {"strata_main_prep", "strata_gguf_prep"}) and miss_gb == 0.0 and inst.get("engine_ready"):
            err_msg = "Strata main engine needs one-time local conversion (0 GB download)."
        else:
            err_msg = f"Model/engine files missing ({miss_gb:.1f} GB to download)."
        return {
            "ok": False,
            "needs_setup": True,
            "error": err_msg,
            "plan": plan,
            "install": inst,
        }

    assets = inst["assets"]
    engine = spec["engine"]
    if engine in ("llama_gemma", "llama_local", "llama_inkling", "llama_mistral5", "llama_muse"):
        # A trial or fallback may have selected a different binary during provisioning.
        server_bin = Path(assets["engine_path"])
        if llamacpp_engine.sanitize_kv_for_server(server_bin, plan["kv_k"], plan["kv_v"], backend=backend) != (
            plan["kv_k"], plan["kv_v"]
        ):
            plan = vram.plan_fit(config, mid, card, server_bin=server_bin, **fit_options)
            if not plan.get("ok") or (require_split and not plan.get("split")):
                return {"ok": False, "error": plan.get("error") or "Model does not fit the selected server", "plan": plan}
            # A different KV budget can change the selected drafter, too.
            inst = provision.check_installation(
                config, mid, backend, library=library, plan=plan, card=card, host_ram_gib=host_ram_gib,
            )
            if not inst.get("ready") or Path(inst["assets"]["engine_path"]) != server_bin:
                return {"ok": False, "error": "Model assets changed during planning. Retry Setup/Load.",
                        "plan": plan, "install": inst}
            assets = inst["assets"]
    gpu_idx = int(card["index"]) if (card and card.get("index") is not None) else None
    sec_idx = int(second_card["index"]) if (plan.get("split") and second_card and second_card.get("index") is not None) else None
    free_mib = float(card["mem_free"]) if (card and card.get("mem_free") is not None) else None
    api_id = catalog.model_api_id(mid, library)
    sub_id = catalog.subagent_api_id(mid, library)
    run_cfg: dict | None = None

    if engine == "basalt":
        rt_path = Path(assets["engine_path"])
        if basalt_engine.is_museglimmer(mid) and not basalt_engine.supports_museglimmer(rt_path):
            return {
                "ok": False,
                "needs_setup": True,
                "error": (
                    "Basalt 0.10.0+ (museglimmer engine) is required for Muse Glimmer 1.5 Basalt packs. "
                    "Click Setup/Load to install Basalt automatically, or select a llama.cpp GGUF variant."
                ),
                "plan": plan,
                "install": inst,
            }
        if basalt_engine.is_mistral5(mid) and not basalt_engine.supports_mistral5(rt_path):
            return {
                "ok": False,
                "needs_setup": True,
                "error": (
                    "Basalt 0.10.0+ (mistral5 engine) is required for Mistral 5 Nano Basalt packs. "
                    "Install Basalt 0.10.0+ or select a Mistral 5 Nano llama.cpp GGUF variant."
                ),
                "plan": plan,
                "install": inst,
            }
        bootstrap = resource_path("engines/basalt_runner.py")
        cuda_dir = Path(assets["cuda_lib_dir"]) if assets.get("cuda_lib_dir") else None
        pack_path = Path(assets["target_path"]) if assets.get("target_path") else None
        py_env = Path(assets["py_env_path"]) if assets.get("py_env_path") else None
        cmd, env = basalt_engine.build_command(
            config,
            rt_path,
            Path(assets["model_dir"]),
            bootstrap,
            model_id=api_id,
            model_key=mid,
            pack_path=pack_path,
            py_env_root=py_env,
            free_mib=free_mib,
            gpu_index=gpu_idx,
            second_gpu_index=sec_idx,
            cuda_lib_dir=cuda_dir,
            conversation_cache_gib=int(plan.get("basalt_conversation_cache_gib") or 0),
            context=int(plan.get("context") or 0) or None,
            kv_mode=str(plan.get("basalt_kv_effective") or "") or None,
            host_ram_gib=host_ram_gib,
        )
    elif engine == "strata" and spec["family"] == "muse":
        cmd, env, run_cfg = glimmer.build_command(
            config, mid, api_id, sub_id, assets, plan, card, resource_path("engines/strata_runner.py"),
        )
    elif engine == "strata":
        bootstrap = resource_path("engines/strata_runner.py")
        launch_plan = dict(plan)
        if assets.get("strata_route"):
            launch_plan["strata_route"] = str(assets["strata_route"])
        raw_prep = assets.get("prep_paths") or {}
        prep_paths = {k: Path(v) for k, v in raw_prep.items() if v} or None
        cmd, env, run_cfg = strata_engine.build_command(
            config,
            model_id=mid,
            api_model_id=api_id,
            subagent_model_id=sub_id,
            control_root=Path(assets["control_path"]),
            engine_dir=Path(assets["engine_path"]),
            comp_dir=Path(assets["comp_dir"]),
            bootstrap=bootstrap,
            model_path=Path(assets["target_path"]),
            ple_path=Path(assets["ple_path"]),
            tokenizer_dir=Path(assets["tokenizer_dir"]) if assets.get("tokenizer_dir") else None,
            plan=launch_plan,
            mtp_path=Path(assets["mtp_path"]) if assets.get("mtp_path") else None,
            loop_path=Path(assets["loop_path"]) if assets.get("loop_path") else None,
            vision_path=Path(assets["vision_path"]) if assets.get("vision_path") else None,
            gpu_index=gpu_idx,
            prep_paths=prep_paths,
            dflash2_path=Path(assets["dflash2_path"]) if assets.get("dflash2_path") else None,
            run_config_path=getattr(config, "_pool_run_config_path", None),
            strata_data_root=Path(assets["strata_data_root"]) if assets.get("strata_data_root") else None,
        )
    elif engine == "llama_qwen4":
        fpaths = {k: Path(v) for k, v in (assets.get("file_paths") or {}).items() if v}
        cmd, env = qwen4_engine.build_command(
            config, mid,
            Path(assets["engine_path"]),
            Path(assets["model_dir"]),
            free_mib=free_mib,
            gpu_index=gpu_idx,
            plan=plan,
            card=card,
            backend=assets.get("runtime_backend") or backend,
            file_paths=fpaths or None,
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
            cpu_moe_blocks=tuple(plan.get("cpu_moe_blocks") or ()),
            card=card,
        )
    elif engine == "llama_mistral5":
        server_bin = Path(assets["engine_path"])
        device_id = llamacpp_engine.resolve_ggml_device(server_bin, card, backend) if backend != "cuda" else None
        kv_k, kv_v = llamacpp_engine.sanitize_kv_for_server(server_bin, plan["kv_k"], plan["kv_v"], backend=backend)
        cmd, env = llamacpp_engine.build_mistral5_command(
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
            draft_max=int(plan.get("draft_max") or 3),
            mmproj_path=Path(assets["mmproj_path"]) if assets.get("mmproj_path") else None,
            cpu_layers=int(plan.get("cpu_layers") or 0),
            gpu_index=gpu_idx,
            second_gpu_index=sec_idx,
            device_id=device_id,
            card=card,
        )
    elif engine == "llama_muse":
        server_bin = Path(assets["engine_path"])
        device_id = llamacpp_engine.resolve_ggml_device(server_bin, card, backend) if backend != "cuda" else None
        kv_k, kv_v = llamacpp_engine.sanitize_kv_for_server(server_bin, plan["kv_k"], plan["kv_v"], backend=backend)
        cmd, env = llamacpp_engine.build_muse_command(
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
            draft_max=int(plan.get("draft_max") or 16),
            mmproj_path=Path(assets["mmproj_path"]) if assets.get("mmproj_path") else None,
            lora_path=Path(assets["lora_path"]) if assets.get("lora_path") else None,
            gpu_index=gpu_idx,
            second_gpu_index=sec_idx,
            device_id=device_id,
            card=card,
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
            card=card,
        )

    if (
        engine == "strata"
        and plan.get("strata_backend") == "hip"
        and card
        and not env.get("HIP_VISIBLE_DEVICES")
        and not env.get("ROCR_VISIBLE_DEVICES")
    ):
        # With one usable Radeon, Strata finds it itself and skips a Ryzen's integrated graphics.
        # With multiple usable AMD HIP cards, resolve the engine's own HIP ordinal explicitly.
        hip_cards = card.get("strata_hip_cards")
        if hip_cards is None:
            if all_gpus is not None:
                gpu_rows = all_gpus
            else:
                try:
                    gpu_rows = hardware.pool_gpus()
                except Exception:
                    gpu_rows = []
            hip_cards = sum(
                1 for r in gpu_rows
                if r.get("vendor") == "amd" and strata_engine.select_engine_package(r) is not None
            )
        if int(hip_cards) > 1:
            engine_path = assets.get("engine_path")
            card_name = str(card.get("name") or "").strip()
            archs = tuple((plan.get("strata_pkg") or {}).get("archs") or ())
            if engine_path and card_name:
                try:
                    hip_idx = strata_engine.find_hip_device(Path(engine_path), card_name, archs, env)
                except RuntimeError as exc:
                    return {"ok": False, "error": str(exc), "plan": plan}
                env["HIP_VISIBLE_DEVICES"] = str(hip_idx)

    out = {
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
    if run_cfg is not None:
        out["run_config"] = run_cfg
    return out


WARN_INTERVAL = 60.0
_warned: dict[str, float] = {}


def _warn(key: str, message: str, *args, exc_info: bool = False) -> None:
    """Log a warning at most once a minute per key. Engines can print hundreds of lines per second."""
    now = time.monotonic()
    if now - _warned.get(key, -WARN_INTERVAL) >= WARN_INTERVAL:
        _warned[key] = now
        LOG.warning(message, *args, exc_info=exc_info)


EXIT_LIMIT = 180.0 if IS_WINDOWS else 30.0
_exits: list = []
_exits_lock = threading.Lock()


def _track_exit(gone, forget=lambda: None) -> None:
    with _exits_lock:
        _exits.append((time.monotonic() + EXIT_LIMIT, gone, forget))


def exiting() -> bool:
    """True while a killed engine still holds RAM or VRAM.

    Its launcher exits at once, but the OS can need a minute to tear down 160 GiB of weights.
    """
    with _exits_lock:
        now = time.monotonic()
        for entry in list(_exits):
            deadline, gone, forget = entry
            if gone() or now > deadline:
                _exits.remove(entry)
                try:
                    forget()
                except Exception:
                    pass
        return bool(_exits)


def reap_exits() -> bool:
    """Reap finished entries from `_exits` so OS wait handles do not linger while idle."""
    return exiting()


class _WinJobObject:
    """Windows Job Object with KILL_ON_JOB_CLOSE to prevent orphaned engines on crash/Task-Manager kill.

    Calling `release_for_keep()` clears KILL_ON_JOB_CLOSE before closing the handle so intentional
    `--keep` / `close_action="keep"` exits leave the inference engine running cleanly.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handle: int | None = None
        self._assigned: bool = False
        self._tracked: bool = False
        if not IS_WINDOWS:
            return
        try:
            import ctypes.wintypes as wt

            class _IoCounters(ctypes.Structure):
                _fields_ = [
                    (n, ctypes.c_ulonglong)
                    for n in (
                        "ReadOperationCount",
                        "WriteOperationCount",
                        "OtherOperationCount",
                        "ReadTransferCount",
                        "WriteTransferCount",
                        "OtherTransferCount",
                    )
                ]

            class _BasicLimit(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wt.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wt.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wt.DWORD),
                    ("SchedulingClass", wt.DWORD),
                ]

            class _ExtLimit(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BasicLimit),
                    ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wt.HANDLE
            k32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
            k32.SetInformationJobObject.restype = wt.BOOL
            k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
            k32.AssignProcessToJobObject.restype = wt.BOOL
            k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
            k32.TerminateJobObject.restype = wt.BOOL
            k32.TerminateJobObject.argtypes = [wt.HANDLE, wt.UINT]
            k32.CloseHandle.restype = wt.BOOL
            k32.CloseHandle.argtypes = [wt.HANDLE]
            k32.QueryInformationJobObject.restype = wt.BOOL
            k32.QueryInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD, wt.LPVOID]
            k32.OpenProcess.restype = wt.HANDLE
            k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
            k32.WaitForSingleObject.restype = wt.DWORD
            k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]

            handle = k32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = _ExtLimit()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
                k32.CloseHandle(handle)
                return
            self._k32 = k32
            self._ext_cls = _ExtLimit
            self._handle = int(handle)
        except Exception:
            self._handle = None

    def assign(self, proc: subprocess.Popen) -> bool:
        if not IS_WINDOWS:
            return False
        with self._lock:
            handle = self._handle
            if not handle:
                return False
            try:
                proc_handle = getattr(proc, "_handle", None)
                if not proc_handle:
                    return False
                ok = bool(self._k32.AssignProcessToJobObject(handle, int(proc_handle)))
                if ok:
                    self._assigned = True
                return ok
            except Exception:
                return False

    def _track_members(self, handle: int | None = None) -> None:
        """Watch every process about to be killed. The job itself reports them gone too early."""
        if not IS_WINDOWS:
            return
        with self._lock:
            target = self._handle if handle is None else handle
            if not target:
                return
            self._track_members_locked(target)

    def _track_members_locked(self, handle: int) -> None:
        if self._tracked:
            return
        self._tracked = True

        class _Pids(ctypes.Structure):
            _fields_ = [("assigned", ctypes.c_ulong), ("count", ctypes.c_ulong), ("ids", ctypes.c_size_t * 64)]

        try:
            k32, pids = self._k32, _Pids()
            untracked = []
            if not k32.QueryInformationJobObject(handle, 3, ctypes.byref(pids), ctypes.sizeof(pids), None):
                untracked.append(f"process list: error {ctypes.get_last_error()}")
            for pid in pids.ids[:min(pids.count, 64)]:
                process = k32.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
                if not process:
                    error = ctypes.get_last_error()
                    if error != 87:  # ERROR_INVALID_PARAMETER: the process has already ended.
                        untracked.append(f"process {pid}: error {error}")
                else:
                    # WAIT_TIMEOUT is the only answer that means the process still exists.
                    _track_exit(
                        lambda p=process, k=k32: k.WaitForSingleObject(p, 0) != 258,
                        lambda p=process, k=k32: k.CloseHandle(p),
                    )
            if untracked:
                _warn("track", "Cannot watch the stopped engine exit (%s). The next model may be planned before its "
                      "memory is free.", ", ".join(untracked))
        except Exception:
            _warn("track", "Cannot watch the stopped engine exit. The next model may be planned before its memory "
                  "is free.", exc_info=True)

    def terminate(self, exit_code: int = 1) -> bool:
        if not IS_WINDOWS:
            return False
        with self._lock:
            handle = self._handle
            if not handle or not self._assigned:
                return False
            self._track_members_locked(handle)
            try:
                return bool(self._k32.TerminateJobObject(handle, exit_code))
            except Exception:
                return False

    def release_for_keep(self) -> None:
        """Clear KILL_ON_JOB_CLOSE before closing the handle so the engine survives intentional --keep exit."""
        if not IS_WINDOWS:
            return
        with self._lock:
            handle, self._handle = self._handle, None
            if not handle:
                return
            try:
                info = self._ext_cls()
                info.BasicLimitInformation.LimitFlags = 0
                self._k32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info))
            except Exception:
                pass
            try:
                self._k32.CloseHandle(handle)
            except Exception:
                pass

    def close(self) -> None:
        if not IS_WINDOWS:
            return
        with self._lock:
            handle, self._handle = self._handle, None
            if not handle:
                return
            if self._assigned:
                self._track_members_locked(handle)
            try:
                self._k32.CloseHandle(handle)
            except Exception:
                pass


def _engine_state_path(config: Config) -> Path:
    return data_dir() / f"engine-{config.api_port}.json"


def _write_engine_state(config: Config, payload: dict) -> None:
    path = _engine_state_path(config)
    payload = dict(payload, process_identity=_process_identity(payload["pid"]))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    except OSError:
        pass


def _read_engine_state(config: Config) -> dict | None:
    path = _engine_state_path(config)
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("pid"), int) and data["pid"] > 0:
            return data
    except (OSError, ValueError):
        pass
    return None


def _clear_engine_state(config: Config, *, expected_pid: int | None = None) -> None:
    path = _engine_state_path(config)
    try:
        if expected_pid is not None:
            cur = _read_engine_state(config)
            if cur is not None and cur.get("pid") != expected_pid:
                return
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if IS_WINDOWS:
        try:
            import ctypes.wintypes as wt

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = wt.HANDLE
            k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
            k32.GetExitCodeProcess.restype = wt.BOOL
            k32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
            k32.CloseHandle.restype = wt.BOOL
            k32.CloseHandle.argtypes = [wt.HANDLE]

            handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                code = wt.DWORD(0)
                if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat_text.rfind(")")
        if rparen != -1:
            fields = stat_text[rparen + 1 :].split()
            if fields and fields[0] in ("Z", "X", "x"):
                return False
    except OSError:
        pass
    return True


def _listening_pid_windows(port: int) -> int | None:
    """Query Windows TCP listener tables directly via iphlpapi.GetExtendedTcpTable (locale-independent)."""
    try:
        import ctypes.wintypes as wt

        class _MibTcpRowOwnerPid(ctypes.Structure):
            _fields_ = [
                ("dwState", wt.DWORD),
                ("dwLocalAddr", wt.DWORD),
                ("dwLocalPort", wt.DWORD),
                ("dwRemoteAddr", wt.DWORD),
                ("dwRemotePort", wt.DWORD),
                ("dwOwningPid", wt.DWORD),
            ]

        class _MibTcp6RowOwnerPid(ctypes.Structure):
            _fields_ = [
                ("ucLocalAddr", ctypes.c_ubyte * 16),
                ("dwLocalScopeId", wt.DWORD),
                ("dwLocalPort", wt.DWORD),
                ("ucRemoteAddr", ctypes.c_ubyte * 16),
                ("dwRemoteScopeId", wt.DWORD),
                ("dwRemotePort", wt.DWORD),
                ("dwState", wt.DWORD),
                ("dwOwningPid", wt.DWORD),
            ]

        iphlpapi = ctypes.WinDLL("iphlpapi", use_last_error=True)
        get_table = iphlpapi.GetExtendedTcpTable
        get_table.restype = wt.DWORD
        get_table.argtypes = [
            wt.LPVOID,
            ctypes.POINTER(wt.DWORD),
            wt.BOOL,
            wt.ULONG,
            ctypes.c_int,
            wt.ULONG,
        ]

        tcp_table_owner_pid_listener = 3
        error_insufficient_buffer = 122
        hdr_size = ctypes.sizeof(wt.DWORD)

        for af, row_cls in ((2, _MibTcpRowOwnerPid), (23, _MibTcp6RowOwnerPid)):
            size = wt.DWORD(0)
            rc = get_table(None, ctypes.byref(size), False, af, tcp_table_owner_pid_listener, 0)
            for _ in range(4):
                if rc != error_insufficient_buffer or size.value < hdr_size:
                    break
                buf = ctypes.create_string_buffer(size.value)
                rc = get_table(buf, ctypes.byref(size), False, af, tcp_table_owner_pid_listener, 0)
                if rc == 0:
                    num_entries = wt.DWORD.from_buffer(buf, 0).value
                    row_size = ctypes.sizeof(row_cls)
                    max_rows = (len(buf) - hdr_size) // row_size
                    for i in range(min(num_entries, max_rows)):
                        row = row_cls.from_buffer(buf, hdr_size + i * row_size)
                        if socket.ntohs(row.dwLocalPort & 0xFFFF) == port and row.dwOwningPid > 0:
                            return int(row.dwOwningPid)
                    break
    except Exception:
        return None
    return None


def _listening_pid_from_proc(port: int, proc_root: Path = Path("/proc")) -> int | None:
    """Pure-Python Linux fallback: resolve TCP LISTENING port -> socket inode -> owning PID via /proc."""
    inodes: set[str] = set()
    for name in ("tcp", "tcp6"):
        table_path = proc_root / "net" / name
        try:
            lines = table_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 10 or parts[3].upper() != "0A":
                continue
            local = parts[1]
            if ":" not in local:
                continue
            try:
                local_port = int(local.rsplit(":", 1)[1], 16)
            except ValueError:
                continue
            if local_port == port and parts[9] and parts[9] != "0":
                inodes.add(parts[9])
    if not inodes:
        return None
    targets = {f"socket:[{inode}]" for inode in inodes}
    try:
        entries = list(os.scandir(proc_root))
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        fd_dir = Path(entry.path) / "fd"
        try:
            with os.scandir(fd_dir) as fds:
                for fd in fds:
                    try:
                        if os.readlink(fd.path) in targets:
                            pid = int(entry.name)
                            if pid > 0:
                                return pid
                    except OSError:
                        continue
        except OSError:
            continue
    return None


def _listening_pid_on_port(port: int) -> int | None:
    """Best-effort lookup of the TCP LISTENING process ID bound to `port`."""
    if port <= 0 or port > 65535:
        return None
    if IS_WINDOWS:
        return _listening_pid_windows(port)
    try:
        res = subprocess.run(
            ["ss", "-lntp", f"sport = :{port}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
        if res.returncode == 0:
            m = re.search(r"pid=(\d+)", res.stdout)
            if m:
                return int(m.group(1))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return _listening_pid_from_proc(port)


def _process_identity(pid: int) -> str | None:
    """Return a creation stamp that distinguishes reuse of the same process ID."""
    if type(pid) is not int or pid <= 0:
        return None
    if IS_WINDOWS:
        import ctypes.wintypes as wt

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        kernel.OpenProcess.restype = wt.HANDLE
        kernel.GetProcessTimes.argtypes = [wt.HANDLE] + [ctypes.POINTER(wt.FILETIME)] * 4
        kernel.CloseHandle.argtypes = [wt.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            created, exited, system, user = (wt.FILETIME() for _ in range(4))
            if kernel.GetProcessTimes(handle, created, exited, system, user):
                return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
        finally:
            kernel.CloseHandle(handle)
        return None
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        # The command name in field 2 can contain spaces and closing parentheses.
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        return f"{boot}:{int(fields[19])}"  # /proc field 22, start time in ticks
    except (OSError, ValueError, IndexError):
        return None


def _group_gone(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return False
    except PermissionError:
        return False
    except OSError:
        return True


def _terminate_pgid(pgid: int, proc: subprocess.Popen | None = None) -> bool:
    """Terminate an entire POSIX process group, polling `_group_gone` and escalating to SIGKILL."""
    if _group_gone(pgid):
        if proc is not None:
            proc.poll()
        return True
    _track_exit(lambda g=pgid: _group_gone(g))
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        if proc is not None:
            proc.poll()
        return _group_gone(pgid)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if proc is not None:
            proc.poll()
        if _group_gone(pgid):
            return True
        time.sleep(0.05)
    if proc is not None:
        proc.poll()
    if _group_gone(pgid):
        return True
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if proc is not None:
            proc.poll()
        if _group_gone(pgid):
            return True
        time.sleep(0.05)
    if proc is not None:
        proc.poll()
    return _group_gone(pgid)


def _win_process_creation_time(k32, pid: int) -> int | None:
    import ctypes.wintypes as wt

    handle = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        created, exited, system, user = (wt.FILETIME() for _ in range(4))
        if k32.GetProcessTimes(
            handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(system), ctypes.byref(user),
        ):
            return (created.dwHighDateTime << 32) | created.dwLowDateTime
    finally:
        k32.CloseHandle(handle)
    return None


def _win_descendant_pids(root_pid: int) -> list[int]:
    """Snapshot `root_pid` and its live descendant PIDs on Windows via CreateToolhelp32Snapshot."""
    if not IS_WINDOWS or root_pid <= 0:
        return []
    try:
        import ctypes.wintypes as wt

        class _ProcessEntry32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wt.DWORD),
                ("cntUsage", wt.DWORD),
                ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wt.DWORD),
                ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD),
                ("pcPriClassBase", wt.LONG),
                ("dwFlags", wt.DWORD),
                ("szExeFile", wt.WCHAR * 260),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
        k32.Process32FirstW.restype = wt.BOOL
        k32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(_ProcessEntry32W)]
        k32.Process32NextW.restype = wt.BOOL
        k32.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(_ProcessEntry32W)]
        k32.OpenProcess.restype = wt.HANDLE
        k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        k32.GetProcessTimes.restype = wt.BOOL
        k32.GetProcessTimes.argtypes = [wt.HANDLE] + [ctypes.POINTER(wt.FILETIME)] * 4
        k32.CloseHandle.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]

        invalid_handle = ctypes.c_void_p(-1).value
        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
        if not snap or snap == invalid_handle:
            return [root_pid]
        children_by_ppid: dict[int, list[int]] = {}
        try:
            entry = _ProcessEntry32W()
            entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
            if k32.Process32FirstW(snap, ctypes.byref(entry)):
                while True:
                    p = int(entry.th32ProcessID)
                    pp = int(entry.th32ParentProcessID)
                    if p > 0 and pp > 0 and p != pp:
                        children_by_ppid.setdefault(pp, []).append(p)
                    if not k32.Process32NextW(snap, ctypes.byref(entry)):
                        break
        finally:
            k32.CloseHandle(snap)

        root_created = _win_process_creation_time(k32, root_pid)
        ordered: list[int] = [root_pid]
        seen: set[int] = {root_pid}
        queue: deque[tuple[int, int | None]] = deque([(root_pid, root_created)])
        while queue:
            cur_pid, cur_created = queue.popleft()
            for child_pid in children_by_ppid.get(cur_pid, ()):
                if child_pid in seen:
                    continue
                child_created = _win_process_creation_time(k32, child_pid)
                if cur_created is not None and child_created is not None and child_created < cur_created:
                    continue
                seen.add(child_pid)
                ordered.append(child_pid)
                queue.append((child_pid, child_created if child_created is not None else cur_created))
        return ordered
    except Exception:
        return [root_pid]


def _track_win_pids(pids: list[int]) -> None:
    """Register SYNCHRONIZE handles for Windows PIDs in `_exits` before termination."""
    if not IS_WINDOWS or not pids:
        return
    try:
        import ctypes.wintypes as wt

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wt.HANDLE
        k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        k32.WaitForSingleObject.restype = wt.DWORD
        k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
        k32.CloseHandle.restype = wt.BOOL
        k32.CloseHandle.argtypes = [wt.HANDLE]

        untracked: list[str] = []
        for pid in dict.fromkeys(pids):
            if pid <= 0:
                continue
            process = k32.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
            if not process:
                error = ctypes.get_last_error()
                if error != 87:  # ERROR_INVALID_PARAMETER: the process has already ended.
                    untracked.append(f"process {pid}: error {error}")
            else:
                _track_exit(
                    lambda p=process, k=k32: k.WaitForSingleObject(p, 0) != 258,
                    lambda p=process, k=k32: k.CloseHandle(p),
                )
        if untracked:
            _warn("track", "Cannot watch the stopped engine exit (%s). The next model may be planned before its "
                  "memory is free.", ", ".join(untracked))
    except Exception:
        _warn("track", "Cannot watch the stopped engine exit. The next model may be planned before its memory "
              "is free.", exc_info=True)


def _terminate_process_tree(proc: subprocess.Popen, pgid: int | None = None) -> bool:
    """Terminate `proc` and its child process tree; returns True only once the tree has exited."""
    if IS_WINDOWS:
        if proc.poll() is not None:
            return True
        try:
            res = subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True, timeout=10, creationflags=NO_WINDOW,
            )
            if res.returncode != 0 and proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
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
        return proc.poll() is not None

    own_pgrp = os.getpgrp()
    target_pgid: int | None = None
    if pgid is not None and pgid > 0 and pgid != own_pgrp:
        target_pgid = pgid
    elif proc.poll() is None:
        try:
            found = os.getpgid(proc.pid)
            if found != own_pgrp:
                target_pgid = found
        except ProcessLookupError:
            return proc.poll() is not None or not _pid_alive(proc.pid)
        except OSError:
            target_pgid = None

    if target_pgid is not None:
        try:
            return _terminate_pgid(target_pgid, proc=proc)
        except Exception:
            pass

    if proc.poll() is not None:
        return True
    try:
        try:
            os.kill(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return proc.poll() is not None or not _pid_alive(proc.pid)
        try:
            proc.wait(timeout=5.0)
            return True
        except subprocess.TimeoutExpired:
            try:
                os.kill(proc.pid, signal.SIGKILL)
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
    return proc.poll() is not None


def _terminate_pid_tree(pid: int) -> bool:
    """Terminate an adopted station-owned PID tree; returns True only once the PID tree is gone."""
    if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
        return False
    if IS_WINDOWS:
        if not _pid_alive(pid):
            return True
        try:
            _track_win_pids(_win_descendant_pids(pid))
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True, timeout=10, creationflags=NO_WINDOW,
            )
        except Exception:
            pass
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not _pid_alive(pid):
                return True
            time.sleep(0.1)
        return not _pid_alive(pid)

    own_pgrp = os.getpgrp()
    pgid: int | None = None
    alive = _pid_alive(pid)
    if alive:
        try:
            found = os.getpgid(pid)
            if found != own_pgrp:
                pgid = found
        except ProcessLookupError:
            alive = False
        except OSError:
            pgid = None
    if not alive:
        if pid != own_pgrp and not _group_gone(pid):
            pgid = pid
        else:
            return True

    if pgid is not None:
        try:
            return _terminate_pgid(pgid)
        except PermissionError:
            if not alive:
                return True
        except Exception:
            pass

    try:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return True
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and _pid_alive(pid):
            time.sleep(0.05)
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                return True
    except Exception:
        pass
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


class Supervisor:
    """Owns the active inference subprocess across all 4 engines with cancel-safe transitions."""

    def __init__(self, config: Config, on_log_line=None) -> None:
        self.config = config
        self._on_log_line = on_log_line
        self._lock = threading.Lock()
        self._start_cancel = threading.Event()
        self._start_wake = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._pgid: int | None = None
        self._start_thread: threading.Thread | None = None
        self._adopted_pid: int | None = None
        self._adopted_identity: str | None = None
        self._adoption = object()
        self._external_refused = False
        self._job: _WinJobObject | None = None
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
        self.notice: str = ""
        self.launch: dict | None = None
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
            except Exception as exc:
                _warn(f"log-line:{type(exc).__name__}", "Telemetry could not read an engine log line: %.200s", clean,
                      exc_info=True)

    def _attempt_log(self) -> list[str]:
        """Log lines of the current engine, without those of a failed one before it."""
        with self._lock:
            lines = list(self.log)
        first = max((i for i, line in enumerate(lines) if line.startswith("=== AI Station launching")), default=0)
        return lines[first:]

    def _diagnose(self, returncode: int | None, tail_lines: list[str]) -> tuple[str, str]:
        recent = tail_lines[-60:]
        text = "\n".join(recent)
        hint = ""
        for pat, msg in _HINTS:
            if pat.search(text):
                hint = msg
                break
        if returncode is not None and IS_WINDOWS:
            u32 = returncode & 0xFFFFFFFF
            if u32 in _NTSTATUS:
                return _NTSTATUS[u32], hint
        cli_detail = ""
        for ln in reversed(recent):
            m = _CLI_ERROR_RE.search(ln)
            if m:
                cli_detail = m.group(1).strip()
                break
        if not cli_detail:
            # The loader names the cause. Later lines only repeat that loading failed.
            errors = [m for m in map(_LLAMA_ERROR_RE.match, recent) if m]
            cause = next((m.group(1) for m in errors if m.group(1)), errors[0].group(2) if errors else "")
            cli_detail = cause.strip()
        if not cli_detail:
            # A Python engine names its cause in the last line of the traceback.
            cli_detail = next((ln.strip() for ln in reversed(recent) if _PYTHON_ERROR_RE.match(ln)), "")
        if returncode is not None:
            if cli_detail:
                return f"Server exited with code {returncode}: {cli_detail[:220]}", hint
            return f"Server exited with code {returncode}", hint
        return "Server stopped unexpectedly", hint

    def adopt_external(self) -> bool:
        probe = probe_api(self.config, timeout=1.0)
        if not probe:
            _clear_engine_state(self.config)
            return False
        ready = probe_api(self.config, timeout=1.0, require_ready=True)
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
                with urllib.request.urlopen(urllib.request.Request(f"{base}/health", headers=headers), timeout=1.0) as resp:
                    if resp.status == 200:
                        health = json.loads(resp.read().decode("utf-8", errors="replace"))
                        if isinstance(health, dict) and health.get("service") == "strata":
                            detected_engine = "strata"
                            ver = health.get("version") or strata_engine.CONTROL_VERSION
                            detected_label = f"Strata {ver} (external)"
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

        # Recover ownership of a station-spawned engine (from --keep or a previous crash)
        # so Stop / Switch / Lifecycle Unload remain fully functional instead of deadlocking.
        saved = _read_engine_state(self.config)
        adopted_pid: int | None = None
        if saved:
            pid = saved["pid"]
            if (saved.get("port") == self.config.api_port and saved.get("process_identity")
                    and _listening_pid_on_port(self.config.api_port) == pid
                    and _process_identity(pid) == saved["process_identity"]):
                adopted_pid = pid
            else:
                _clear_engine_state(self.config, expected_pid=pid)

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False
            self._proc = None
            self.state = "running" if ready else "starting"
            self._adoption = object()
            self._external_refused = False
            self._adopted_pid = adopted_pid
            self._adopted_identity = saved["process_identity"] if adopted_pid else None
            self.external = adopted_pid is None
            self.error = ""
            self.hint = ""
            self.notice = ""
            if adopted_pid is not None and saved and saved.get("pid") == adopted_pid:
                self.model_id = str(saved.get("model_id") or self.model_id)
                self.api_model_id = str(saved.get("api_model_id") or self.api_model_id)
                self.engine = str(saved.get("engine") or detected_engine or self.engine)
                base_lbl = str(saved.get("engine_label") or detected_label.replace(" (external)", ""))
                self.engine_label = f"{base_lbl} (recovered)" if base_lbl and "(recovered)" not in base_lbl else base_lbl
                self.family = str(saved.get("family") or self.family)
            elif detected_engine:
                self.engine = detected_engine
                self.engine_label = (
                    detected_label.replace(" (external)", " (recovered)")
                    if adopted_pid is not None
                    else detected_label
                )
            models = probe.get("models") or []
            if models and not self.api_model_id:
                self.api_model_id = str(models[0])
            self.started_at = self.started_at or time.time()
            self.ready_at = time.time() if ready else 0.0
        return True

    def poll_adopted(self) -> None:
        """Track readiness and disappearance without taking ownership of an external listener."""
        with self._lock:
            pid = self._adopted_pid
            identity = self._adopted_identity
            external = self.external
            adoption = self._adoption
            state = self.state
            if self._proc is not None or (pid is None and not external) or state not in ("starting", "running", "sleeping"):
                return

        gone = pid is not None and (not _pid_alive(pid) or _process_identity(pid) != identity)
        ready = None
        if state == "starting" and not gone:
            ready = probe_api(self.config, timeout=1.0, require_ready=True)
        refused = False
        if external and not ready:
            # A busy engine can time out or return HTTP errors. Only repeated TCP
            # refusals indicate that the unmanaged listener has actually closed.
            try:
                with socket.create_connection((self.config.local_host, self.config.api_port), timeout=3.0):
                    pass
            except ConnectionRefusedError:
                refused = True
            except OSError:
                pass

        with self._lock:
            if (self._adoption is not adoption or self._proc is not None or self._adopted_pid != pid
                    or self.external != external or self.state != state):
                return
            if gone or (refused and self._external_refused):
                if pid is not None:
                    _clear_engine_state(self.config, expected_pid=pid)
                self._adopted_pid = None
                self.external = False
                self.free_before = {}
                self.state = "stopped"
            elif ready:
                self.state = "running"
                self.ready_at = time.time()
                if not self.api_model_id and ready.get("models"):
                    self.api_model_id = str(ready["models"][0])
            self._external_refused = refused

    def prepare_keep_on_exit(self) -> None:
        """Release the Job Object kill-on-close flag so intentional --keep exits preserve the engine."""
        with self._lock:
            job = self._job
            self._job = None
        if job is not None:
            job.release_for_keep()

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
        extra_vram_reserve_mib: int = 0,
        prepared_launch: dict | None = None,
        skip_port_probe: bool = False,
        on_state_change=None,
    ) -> tuple[bool, str]:
        stopped_ok, stop_err = self.stop()
        if not stopped_ok:
            return False, stop_err

        if not skip_port_probe and probe_api(self.config, timeout=0.8) is not None:
            err = f"Port {self.config.api_port} is already occupied by another running server."
            with self._lock:
                self.state = "error"
                self.error = err
            return False, err

        rows = all_gpus or ([card] if card else [])
        free_snap = {hardware.gpu_key(r): float(r["mem_free"]) for r in rows if r.get("mem_free") is not None}
        resolved_mid = catalog.resolve_model_id(model_id)
        model_cfg = self.config.for_model(resolved_mid)
        sec_min = vram.minimum_second_gpu_free_mib(resolved_mid)
        sec = hardware.second_card(rows, card, min_free_mib=sec_min) if model_cfg.second_gpu else None

        def plan_again() -> dict:
            return build_launch_spec(
                model_cfg, model_id, backend, card,
                second_card=sec, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library,
                extra_vram_reserve_mib=extra_vram_reserve_mib,
                all_gpus=all_gpus,
            )

        launch = prepared_launch or plan_again()
        plan_again = launch.get("plan_again") or plan_again
        if not launch.get("ok"):
            err = launch.get("error") or "Unable to start model"
            with self._lock:
                self.state = "error" if not launch.get("needs_setup") else "stopped"
                self.error = err
                self.plan = launch.get("plan")
            return False, err

        cancel_ev = threading.Event()
        wake_ev = threading.Event()

        def _stale() -> bool:
            return cancel_ev.is_set() or self._start_cancel is not cancel_ev

        def _guarded_plan_again() -> dict:
            if _stale():
                return {"ok": False, "error": "Cancelled"}
            return plan_again()

        def _notify_state() -> None:
            if on_state_change is None:
                return
            try:
                on_state_change()
            except Exception:
                pass

        def settle(proc, launch, trial, failed_trial) -> tuple[str, dict | None] | None:
            """Let a new engine answer once. Return (error, replacement) if the start has to be given up."""
            verdict, detail = engine_trial.probe(self.config, launch["api_model_id"], proc)
            if _stale():
                return None
            if verdict == "answered":
                if failed_trial:
                    failed_trial.failed()
                if trial:
                    trial.passed()
                return None
            self._append_log(f"[station] {detail}")
            replacement = None
            if verdict == "failed" and trial and not failed_trial and not _stale():
                replacement = engine_trial.spare(launch, trial, _guarded_plan_again, "\n".join(self._attempt_log()))
            if proc.poll() is None and replacement is None:
                return None  # A live engine is better than none.
            return detail, replacement

        def attempt(launch: dict, failed_trial=None) -> tuple[str, str, dict | None] | None:
            """Run one engine until it ends. Return (error, hint, replacement) if it never became ready."""
            proc: subprocess.Popen | None = None
            pgid: int | None = None
            job: _WinJobObject | None = None
            t_read: threading.Thread | None = None

            def _cleanup_stale() -> None:
                if proc is not None:
                    if proc.poll() is None or (not IS_WINDOWS and pgid is not None and not _group_gone(pgid)):
                        _terminate_process_tree(proc, pgid=pgid)
                    if t_read is not None:
                        t_read.join(timeout=2.0)
                    if proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except OSError:
                            pass
                    _clear_engine_state(self.config, expected_pid=proc.pid)
                if job is not None:
                    job.close()
                with self._lock:
                    if self._job is job:
                        self._job = None
                    if proc is not None and self._proc is proc:
                        self._proc = None
                        self._pgid = None

            try:
                if _stale():
                    return None
                write_api_key_file(self.config)
                self._append_log(f"=== AI Station launching {launch['model_id']} ({launch['engine_label']}) ===")
                self._append_log("Plan: " + vram.describe_plan(launch["plan"]))
                if _stale():
                    return None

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

                if exiting():
                    self._append_log("Waiting for the previous engine to release its memory.")
                    while exiting() and not cancel_ev.wait(0.1):
                        pass
                if _stale():
                    return None
                _wait_for_basalt_experts(launch["plan"], model_cfg.autotune_mode, card, cancel_ev, self._append_log)
                if _stale():
                    return None
                trial = engine_trial.pending(launch)
                if (trial or failed_trial) and not engine_trial.port_free(
                        self.config.local_host, self.config.api_port, timeout=10.0):
                    if failed_trial:
                        return f"Port {self.config.api_port} is still occupied.", "", None
                    trial = None
                if _stale():
                    return None
                proc = subprocess.Popen(launch["cmd"], **popen_kw)
                pgid = proc.pid if not IS_WINDOWS else None
                job = _WinJobObject()
                job.assign(proc)
                stale_after_spawn = False
                with self._lock:
                    if _stale():
                        stale_after_spawn = True
                    else:
                        self._proc = proc
                        self._pgid = pgid
                        self._job = job
                if stale_after_spawn:
                    if IS_WINDOWS and job.terminate():
                        try:
                            proc.wait(timeout=5.0)
                        except Exception:
                            pass
                    else:
                        _terminate_process_tree(proc, pgid=pgid)
                    if proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except OSError:
                            pass
                    job.close()
                    return None
                if _stale():
                    _cleanup_stale()
                    return None

                _write_engine_state(self.config, {
                    "pid": proc.pid,
                    "port": self.config.api_port,
                    "model_id": launch["model_id"],
                    "api_model_id": launch["api_model_id"],
                    "engine": launch["engine"],
                    "engine_label": launch["engine_label"],
                    "family": launch["family"],
                    "started_at": self.started_at,
                })

                ready_ev = threading.Event()

                def reader() -> None:
                    assert proc is not None and proc.stdout is not None
                    try:
                        for raw_line in proc.stdout:
                            self._append_log(raw_line)
                            if not ready_ev.is_set() and any(m in raw_line for m in _READY_MARKERS):
                                ready_ev.set()
                                wake_ev.set()
                    finally:
                        proc.stdout.close()
                        wake_ev.set()

                t_read = threading.Thread(target=reader, name="engine-stdout", daemon=True)
                t_read.start()

                # Wake immediately on ready stdout markers (or EOF/cancel), with a fallback HTTP probe.
                deadline = time.time() + 600.0
                became_ready = False
                fallback_interval = 1.5 if skip_port_probe else 0.6
                fallback_timeout = 0.15 if skip_port_probe else 1.5
                next_fallback_probe = time.monotonic() + fallback_interval if skip_port_probe else 0.0
                while time.time() < deadline:
                    if _stale():
                        _cleanup_stale()
                        return None
                    if proc.poll() is not None:
                        break
                    if ready_ev.is_set():
                        if probe_api(self.config, timeout=1.5, require_ready=True) is not None:
                            became_ready = True
                            break
                        wake_ev.clear()
                        if not _stale() and proc.poll() is None:
                            wake_ev.wait(0.1)
                    else:
                        if time.monotonic() >= next_fallback_probe:
                            if probe_api(self.config, timeout=fallback_timeout, require_ready=True) is not None:
                                became_ready = True
                                break
                            next_fallback_probe = time.monotonic() + fallback_interval
                        wake_ev.clear()
                        if not ready_ev.is_set() and not _stale() and proc.poll() is None:
                            wait_s = max(0.02, min(0.1, next_fallback_probe - time.monotonic()))
                            wake_ev.wait(wait_s)

                if _stale():
                    _cleanup_stale()
                    return None

                gave_up = settle(proc, launch, trial, failed_trial) if became_ready and (trial or failed_trial) else None
                if _stale():
                    _cleanup_stale()
                    return None
                if became_ready and gave_up is None:
                    ctx = int(launch["plan"].get("context") or 131_072)
                    sub_ctx = int(launch["plan"].get("subagent_context") or 0)
                    if _stale():
                        _cleanup_stale()
                        return None
                    agent_res = clients.sync_agents(
                        self.config, launch["model_id"], ctx, library=library, subagent_ctx=sub_ctx,
                    )
                    stale_after_sync = False
                    with self._lock:
                        if _stale():
                            stale_after_sync = True
                        else:
                            self.state = "running"
                            self.ready_at = time.time()
                            self.agent_results = agent_res
                    if stale_after_sync:
                        _cleanup_stale()
                        return None
                    _notify_state()
                    self._append_log(f"=== Engine ready on http://{self.config.local_host}:{self.config.api_port}/v1 ===")
                    # Monitor until exit
                    rc = proc.wait()
                    if not IS_WINDOWS and pgid is not None and not _group_gone(pgid):
                        _terminate_process_tree(proc, pgid=pgid)
                    t_read.join(timeout=2.0)
                    _clear_engine_state(self.config, expected_pid=proc.pid)
                    job.close()
                    with self._lock:
                        if self._job is job:
                            self._job = None
                        if _stale() or self.state in ("stopping", "stopped"):
                            if self._proc is proc:
                                self._proc = None
                                self._pgid = None
                            return None
                        err, hint = self._diagnose(rc, list(self.log))
                        self.state = "error"
                        self.error = err
                        self.hint = hint
                        if self._proc is proc:
                            self._proc = None
                            self._pgid = None
                        self.free_before = {}
                else:
                    rc = proc.poll()
                    if rc is None or (not IS_WINDOWS and pgid is not None and not _group_gone(pgid)):
                        _terminate_process_tree(proc, pgid=pgid)
                    t_read.join(timeout=2.0)
                    _clear_engine_state(self.config, expected_pid=proc.pid)
                    job.close()
                    tail = self._attempt_log()
                    with self._lock:
                        if self._job is job:
                            self._job = None
                        if _stale():
                            if self._proc is proc:
                                self._proc = None
                                self._pgid = None
                            return None
                        err, hint = self._diagnose(rc, tail)
                        if rc is None:
                            err = gave_up[0] if gave_up else "Timed out waiting for inference engine to become ready."
                        if self._proc is proc:
                            self._proc = None
                            self._pgid = None
                    if gave_up:
                        return err, hint, gave_up[1]
                    return err, hint, _replacement(launch, trial, failed_trial, "\n".join(tail))
            except Exception as exc:
                if proc is not None:
                    if proc.poll() is None or (not IS_WINDOWS and pgid is not None and not _group_gone(pgid)):
                        _terminate_process_tree(proc, pgid=pgid)
                    if t_read is not None:
                        t_read.join(timeout=1.0)
                    if proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except OSError:
                            pass
                    _clear_engine_state(self.config, expected_pid=proc.pid)
                if job is not None:
                    job.close()
                with self._lock:
                    if self._job is job:
                        self._job = None
                    if _stale():
                        if proc is None or self._proc is proc:
                            self._proc = None
                            self._pgid = None
                        return None
                    if proc is None or self._proc is proc:
                        self._proc = None
                        self._pgid = None
                return str(exc), "", _replacement(launch, engine_trial.pending(launch), failed_trial, str(exc))

        def _replacement(launch, trial, failed_trial, log: str) -> dict | None:
            if _stale():
                return None
            return engine_trial.spare(launch, trial, _guarded_plan_again, log) if trial and not failed_trial else None

        def worker() -> None:
            try:
                try:
                    failed = attempt(launch)
                    if failed is None:
                        return
                    error, hint, other = failed
                    if other is not None and not _stale():
                        old, new = other["engine_label"], launch["engine_label"]
                        self._append_log(f"[station] {new} did not start: {error}")
                        self._append_log(f"[station] Starting the same model with {old} instead.")
                        with self._lock:
                            if _stale():
                                return
                            self.launch = other
                            self.engine_label = old
                            self.plan = other["plan"]
                            self.notice = f"Running on {old} because {new} did not start: {error}"
                        second = attempt(other, engine_trial.install(launch))
                        if second is None:
                            return
                        error = f"{error.rstrip('.')}. {old} did not start either: {second[0]}"
                except Exception as exc:
                    LOG.exception("Engine start failed")
                    error, hint = str(exc), ""
                with self._lock:
                    if _stale():
                        return
                    self.state = "error"
                    self.error = error
                    self.hint = hint
                    self.notice = ""
                    self.free_before = {}
                _notify_state()
            finally:
                with self._lock:
                    if self._start_thread is threading.current_thread():
                        self._start_thread = None

        t_start = threading.Thread(target=worker, name="supervisor-start", daemon=True)
        with self._lock:
            self._start_cancel = cancel_ev
            self._start_wake = wake_ev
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
            self.notice = ""
            self.launch = launch
            self.external = False
            self._adopted_pid = None
            self._pgid = None
            self.started_at = time.time()
            self.ready_at = 0.0
            self.free_before = free_snap
            self.log.clear()
            t_start.start()
            self._start_thread = t_start
        return True, "Starting"

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            if self.external:
                return False, "AI Station adopted an external server and cannot stop it"
            cancel_ev = self._start_cancel
            cancel_ev.set()
            self._start_wake.set()
            proc = self._proc
            pgid = self._pgid
            adopted_pid = self._adopted_pid
            identity = self._adopted_identity
            job = self._job
            start_thread = self._start_thread
            if self.state != "stopped":
                self.state = "stopping"

        terminated = True
        if proc is not None:
            if IS_WINDOWS:
                killed = job is not None and proc.poll() is None and job.terminate()
                if killed:
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        # Nothing stops it faster. exiting() reports when its memory is back.
                        pass
                elif proc.poll() is None:
                    terminated = _terminate_process_tree(proc) and terminated
            else:
                terminated = _terminate_process_tree(proc, pgid=pgid) and terminated
        elif not IS_WINDOWS and pgid is not None and pgid != os.getpgrp() and not _group_gone(pgid):
            terminated = _terminate_pgid(pgid) and terminated
        if adopted_pid is not None:
            # Recheck just before stopping. The recovered engine may have exited
            # since the last poll and the OS may have reassigned its PID.
            if identity and _process_identity(adopted_pid) == identity:
                terminated = _terminate_pid_tree(adopted_pid) and terminated
        if job is not None:
            job.close()

        if not terminated:
            reap_exits()
            err = "Failed to stop inference engine process (process is still running)."
            with self._lock:
                if self._job is job:
                    self._job = None
                self.state = "error"
                self.error = err
            return False, err

        if start_thread is not None and start_thread is not threading.current_thread():
            start_thread.join(timeout=10.0)

        if proc is not None:
            _clear_engine_state(self.config, expected_pid=proc.pid)
        elif adopted_pid is not None:
            _clear_engine_state(self.config, expected_pid=adopted_pid)

        with self._lock:
            if self._proc is proc:
                self._proc = None
                self._pgid = None
            elif self._pgid == pgid:
                self._pgid = None
            if self._adopted_pid == adopted_pid:
                self._adopted_pid = None
                self._adopted_identity = None
            if self._job is job:
                self._job = None
            if self._start_thread is start_thread and (start_thread is None or not start_thread.is_alive()):
                self._start_thread = None
            if self._start_cancel is cancel_ev:
                self.free_before = {}
                self.state = "stopped"
                self.external = False
                self.error = ""
                self.hint = ""
                self.notice = ""
        reap_exits()
        return True, "Stopped"

    def snapshot(self) -> dict:
        with self._lock:
            uptime = round(time.time() - self.ready_at, 1) if (self.state in ("running", "sleeping") and self.ready_at) else 0.0
            return {
                "state": self.state,
                "pid": self._proc.pid if self._proc is not None else self._adopted_pid,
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
                "notice": self.notice,
                "external": self.external,
                "uptime": uptime,
                "agents": list(self.agent_results),
                "log": list(self.log)[-150:],
            }
