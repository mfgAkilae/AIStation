"""Unified asset resolution (zero-copy sibling reuse), SHA-256 verification, catalog building, and downloads."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable

from . import catalog, gguf_meta, hardware, vram
from .config import Config, data_dir, discover_sibling_assets, is_blackwell
from .engines import basalt as basalt_engine
from .engines import llamacpp as llamacpp_engine
from .engines import q27 as q27_engine
from .engines import qwen4 as qwen4_engine
from .engines.runtime_download import (
    DownloadCancelled,
    TargetExists,
    download_file_resumable,
    file_sha256,
    publish_no_replace,
    set_aside,
)
from .gguf_meta import LocalLibrary

# ---- Persistent SHA-256 verification cache ----
_VERIFIED_LOCK = threading.Lock()
_VERIFIED_CACHE: dict[str, dict] | None = None
_VERIFIED_CACHE_PATH: Path | None = None
_BAD_FILES: dict[str, tuple[int, int]] = {}


def _verified_file_path() -> Path:
    return data_dir() / "verified-files.json"


def _load_verified() -> dict[str, dict]:
    global _VERIFIED_CACHE, _VERIFIED_CACHE_PATH
    with _VERIFIED_LOCK:
        path = _verified_file_path()
        if _VERIFIED_CACHE is None or _VERIFIED_CACHE_PATH != path:
            _BAD_FILES.clear()
            try:
                raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
                _VERIFIED_CACHE = raw if isinstance(raw, dict) else {}
            except (OSError, ValueError):
                _VERIFIED_CACHE = {}
            _VERIFIED_CACHE_PATH = path
            for key, entry in _VERIFIED_CACHE.items():
                if (
                    isinstance(entry, dict)
                    and entry.get("ok") is False
                    and isinstance(entry.get("size"), int)
                    and isinstance(entry.get("mtime_ns"), int)
                ):
                    _BAD_FILES[key] = (entry["size"], entry["mtime_ns"])
        return _VERIFIED_CACHE


def _save_verified() -> None:
    with _VERIFIED_LOCK:
        if _VERIFIED_CACHE is None:
            return
        try:
            path = _verified_file_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_VERIFIED_CACHE, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass


def _stat_sig(path: Path | str) -> tuple[int, int] | None:
    try:
        st = Path(path).stat()
        return st.st_size, st.st_mtime_ns
    except OSError:
        return None


def remember_checksum(path: Path, expected_sha: str, ok: bool) -> None:
    sig = _stat_sig(path)
    if sig is None:
        return
    key = str(path.resolve()).lower()
    cache = _load_verified()
    with _VERIFIED_LOCK:
        cache[key] = {"size": sig[0], "mtime_ns": sig[1], "sha256": expected_sha.lower(), "ok": bool(ok)}
        if not ok:
            _BAD_FILES[key] = sig
        else:
            _BAD_FILES.pop(key, None)
    _save_verified()


def checksum_state(path: Path, expected_sha: str) -> str:
    """Return 'ok', 'bad', or 'unverified' based on persistent mtime+size cache."""
    if not expected_sha:
        return "ok"
    sig = _stat_sig(path)
    if sig is None:
        return "unverified"
    key = str(path.resolve()).lower()
    entry = _load_verified().get(key)
    if (
        entry
        and entry.get("size") == sig[0]
        and entry.get("mtime_ns") == sig[1]
        and entry.get("sha256") == expected_sha.lower()
    ):
        return "ok" if entry.get("ok") else "bad"
    return "unverified"


def known_bad(path: Path | str) -> bool:
    p = Path(path)
    sig = _stat_sig(p)
    if sig is None:
        return False
    _load_verified()
    key = str(p.resolve()).lower()
    return _BAD_FILES.get(key) == sig


# Hook into gguf_meta so corrupted files are skipped during local library scans
gguf_meta.rejected_file = known_bad


def verify_artifact_file(path: Path, art: dict, cancel_event: threading.Event | None = None) -> bool:
    expected = (art.get("sha256") or "").lower()
    if not expected:
        return True
    state = checksum_state(path, expected)
    if state == "ok":
        return True
    if state == "bad":
        return False
    actual = file_sha256(path, cancel_event=cancel_event)
    ok = actual.lower() == expected
    remember_checksum(path, expected, ok)
    return ok


def _source_label(path: Path, own_root: Path) -> str:
    """Human label describing where an existing asset is being reused from."""
    try:
        rp = path.resolve()
        if rp.is_relative_to(own_root.resolve()):
            return ""
    except OSError:
        rp = path
    low = str(rp).lower()
    if "qwenstation" in low or "qwen-station" in low:
        return "QwenStation"
    if "gemmastation" in low or "gemma-station" in low:
        return "GemmaStation"
    if "inklingstation" in low or "inkling-station" in low:
        return "InklingStation"
    if "lmstudio" in low or "lm-studio" in low:
        return "LM Studio"
    if "huggingface" in low:
        return "HF Cache"
    return str(rp.parent.name or "Local library")


def find_gguf_artifact(config: Config, art_key: str, library: LocalLibrary | None = None) -> Path | None:
    """Locate a Gemma 4 / Inkling GGUF artifact in AI Station's own dir or any scanned/sibling dir."""
    art = catalog.ALL_ARTIFACTS.get(art_key)
    if not art:
        return None
    expected_bytes = int(art["bytes"])
    names = catalog.artifact_filenames(art)

    # 1. AI Station's own models dir
    own = config.resolved_models_dir()
    for name in names:
        p = own / name
        try:
            if p.is_file() and p.stat().st_size == expected_bytes and not known_bad(p):
                return p
        except OSError:
            pass

    # 2. LocalLibrary index (covers all scan_dirs, GemmaStation, InklingStation, E:\AI\llm, LM Studio, HF cache)
    if library is not None:
        for name in names:
            found = library.find_file_match(name, expected_bytes)
            if found is not None and not known_bad(found):
                return found

    # 3. Direct scan across scan_dirs in case library wasn't passed
    for folder in config.all_scan_dirs():
        for name in names:
            p = folder / name
            try:
                if p.is_file() and p.stat().st_size == expected_bytes and not known_bad(p):
                    return p
            except OSError:
                pass
    return None


def resolve_model_assets(
    config: Config,
    model_id: str,
    library: LocalLibrary | None = None,
    *,
    plan: dict | None = None,
) -> dict:
    """Resolve all required runtime & weight paths for a model (with zero-copy sibling reuse)."""
    mid = catalog.resolve_model_id(model_id)
    spec = catalog.get_model(mid, library)
    if spec is None:
        return {"ok": False, "error": f"Unknown model: {model_id}", "files": [], "missing": [], "reused_from": []}

    engine = spec["engine"]
    own_work = config.resolved_work_dir()
    own_models = config.resolved_models_dir()
    files: list[dict] = []
    reused_sources: list[str] = []

    def _track_reuse(path: Path | None) -> str:
        if path is None:
            return ""
        src = _source_label(path, own_work)
        if src and src not in reused_sources:
            reused_sources.append(src)
        return src

    # ---- Basalt (Qwen4 NVFP4) ----
    if engine == "basalt":
        need_pinned = basalt_engine.needs_pinned_build(config)
        rt = basalt_engine.find_runtime(own_work, need_loop=need_pinned)
        rt_src = _track_reuse(rt)
        mdir = basalt_engine.find_model_dir(own_models)
        pack_path = (mdir / basalt_engine.PACK) if mdir else None
        pack_src = _track_reuse(pack_path)
        files.append({
            "key": "basalt_pack",
            "name": basalt_engine.PACK,
            "role": "target",
            "bytes": basalt_engine.PACK_SIZE,
            "gb": round(basalt_engine.PACK_SIZE / 1e9, 2),
            "present": pack_path is not None,
            "path": str(pack_path) if pack_path else "",
            "reused_from": pack_src,
        })
        loop_mode = config.basalt_loop
        loop_path = basalt_engine.find_loop_adapter_path(own_models, loop_mode) if loop_mode != "off" else None
        if loop_mode != "off":
            tier = basalt_engine.LOOP_PROFILES[loop_mode]["tier"]
            lsize = sum(sz for _, sz, _ in basalt_engine.LOOP_ADAPTER_FILES[tier].values())
            lsrc = _track_reuse(loop_path)
            files.append({
                "key": f"basalt_loop_{tier}",
                "name": f"Looped-Qwen4 ({tier})",
                "role": "adapter",
                "bytes": lsize,
                "gb": round(lsize / 1e9, 3),
                "present": loop_path is not None,
                "path": str(loop_path) if loop_path else "",
                "reused_from": lsrc,
            })
        cuda_dir = qwen4_engine.find_executable(own_work)
        return {
            "ok": True,
            "engine": engine,
            "engine_ready": rt is not None,
            "engine_path": str(rt) if rt else "",
            "engine_reused_from": rt_src,
            "engine_label": basalt_engine.ENGINE,
            "cuda_lib_dir": str(cuda_dir.parent) if cuda_dir else "",
            "model_dir": str(mdir) if mdir else "",
            "target_path": str(pack_path) if pack_path else "",
            "loop_adapter_path": str(loop_path) if loop_path else "",
            "installed": all(f["present"] for f in files),
            "files": files,
            "missing": [f for f in files if not f["present"]],
            "reused_from": reused_sources,
        }

    # ---- Qwen4 llama.cpp ----
    if engine == "llama_qwen4":
        exe = qwen4_engine.find_executable(own_work)
        exe_src = _track_reuse(exe)
        prof = qwen4_engine.GGUF_PROFILES[mid]
        mdir = qwen4_engine.find_model_dir(own_models, mid)
        for fname, fbytes in prof["files"].items():
            fpath = (mdir / fname) if mdir and (mdir / fname).is_file() else None
            if fpath is None:
                cand = own_models / prof["dir"] / fname
                if cand.is_file() and cand.stat().st_size == fbytes:
                    fpath = cand
            fsrc = _track_reuse(fpath)
            role = "mmproj" if "mmproj" in fname.lower() else ("drafter" if fname.startswith("mtp-") else ("ple" if fname.startswith("ple-") else "target"))
            files.append({
                "key": fname,
                "name": fname,
                "role": role,
                "bytes": fbytes,
                "gb": round(fbytes / 1e9, 2),
                "present": fpath is not None,
                "path": str(fpath) if fpath else "",
                "reused_from": fsrc,
            })
        return {
            "ok": True,
            "engine": engine,
            "engine_ready": exe is not None,
            "engine_path": str(exe) if exe else "",
            "engine_reused_from": exe_src,
            "engine_label": qwen4_engine.ENGINE,
            "model_dir": str(mdir) if mdir else "",
            "target_path": str(mdir / prof["base"]) if mdir else "",
            "installed": all(f["present"] for f in files),
            "files": files,
            "missing": [f for f in files if not f["present"]],
            "reused_from": reused_sources,
        }

    # ---- Qwen3.8 q27 ----
    if engine == "q27":
        rt = q27_engine.find_runtime(own_work)
        rt_src = _track_reuse(rt)
        wp = q27_engine.WEIGHT_PROFILES[mid]
        wdir = q27_engine.find_checkpoint_dir(own_models, wp["dir"])
        wsrc = _track_reuse(wdir)
        files.append({
            "key": mid,
            "name": wp["dir"],
            "role": "target",
            "bytes": wp["bytes"],
            "gb": round(wp["bytes"] / 1e9, 2),
            "present": wdir is not None,
            "path": str(wdir) if wdir else "",
            "reused_from": wsrc,
        })
        spec_key = config.q27_spec if config.spec_enabled else "none"
        sdir = None
        if spec_key != "none" and spec_key in q27_engine.SPEC_PROFILES:
            sp = q27_engine.SPEC_PROFILES[spec_key]
            sdir = q27_engine.find_checkpoint_dir(own_models, sp["dir"])
            ssrc = _track_reuse(sdir)
            files.append({
                "key": f"q27_spec_{spec_key}",
                "name": sp["dir"],
                "role": "drafter",
                "bytes": sp["bytes"],
                "gb": round(sp["bytes"] / 1e9, 2),
                "present": sdir is not None,
                "path": str(sdir) if sdir else "",
                "reused_from": ssrc,
            })
        return {
            "ok": True,
            "engine": engine,
            "engine_ready": rt is not None,
            "engine_path": str(rt) if rt else "",
            "engine_reused_from": rt_src,
            "engine_label": q27_engine.ENGINE_LABEL,
            "model_dir": str(wdir) if wdir else "",
            "target_path": str(wdir) if wdir else "",
            "drafter_path": str(sdir) if sdir else "",
            "installed": all(f["present"] for f in files),
            "files": files,
            "missing": [f for f in files if not f["present"]],
            "reused_from": reused_sources,
        }

    # ---- Gemma 4 / Inkling 2 Mini / Local GGUFs (llama.cpp b12910) ----
    # Engine binary resolution depends on backend; check cuda or vulkan
    is_local = bool(spec.get("is_local"))
    target_path: Path | None = None
    drafter_path: Path | None = None
    mmproj_path: Path | None = None

    if is_local:
        lm = spec.get("local_meta") or {}
        tp = Path(lm["path"]) if lm.get("path") else None
        if tp and tp.is_file():
            target_path = tp
        tsrc = _track_reuse(target_path)
        files.append({
            "key": mid,
            "name": lm.get("filename") or (tp.name if tp else mid),
            "role": "target",
            "bytes": int(lm.get("bytes") or 0),
            "gb": round(int(lm.get("bytes") or 0) / 1e9, 2),
            "present": target_path is not None,
            "path": str(target_path) if target_path else "",
            "reused_from": tsrc or "Local GGUF",
        })
        if config.spec_enabled and plan and plan.get("drafter"):
            dm = plan["drafter"]
            if dm.get("path") and Path(dm["path"]).is_file():
                drafter_path = Path(dm["path"])
            elif dm.get("key"):
                drafter_path = find_gguf_artifact(config, dm["key"], library)
            dsrc = _track_reuse(drafter_path)
            files.append({
                "key": dm.get("key") or "local_drafter",
                "name": dm.get("filename") or dm.get("label") or "drafter",
                "role": "drafter",
                "bytes": int(dm.get("bytes") or 0),
                "gb": round(int(dm.get("bytes") or 0) / 1e9, 2),
                "present": drafter_path is not None,
                "path": str(drafter_path) if drafter_path else "",
                "reused_from": dsrc,
            })
        if config.vision and library is not None and lm:
            mm = library.best_mmproj_for(lm)
            if mm and Path(mm["path"]).is_file():
                mmproj_path = Path(mm["path"])
                msrc = _track_reuse(mmproj_path)
                files.append({
                    "key": "local_mmproj",
                    "name": mm["filename"],
                    "role": "mmproj",
                    "bytes": int(mm["bytes"]),
                    "gb": round(int(mm["bytes"]) / 1e9, 2),
                    "present": True,
                    "path": str(mmproj_path),
                    "reused_from": msrc,
                })
    else:
        tkey = spec["target"]
        tart = catalog.ALL_ARTIFACTS[tkey]
        target_path = find_gguf_artifact(config, tkey, library)
        tsrc = _track_reuse(target_path)
        files.append({
            "key": tkey,
            "name": tart["local"],
            "role": "target",
            "repo": tart["repo"],
            "bytes": tart["bytes"],
            "gb": round(tart["bytes"] / 1e9, 2),
            "present": target_path is not None,
            "path": str(target_path) if target_path else "",
            "reused_from": tsrc,
        })
        dkey = None
        if config.spec_enabled:
            if plan and plan.get("drafter_dropped"):
                dkey = None
            elif plan and isinstance(plan.get("drafter"), dict) and plan["drafter"].get("key"):
                dkey = plan["drafter"]["key"]
            elif spec.get("drafter"):
                dkey = spec["drafter"]
        if dkey and dkey in catalog.ALL_ARTIFACTS:
            dart = catalog.ALL_ARTIFACTS[dkey]
            drafter_path = find_gguf_artifact(config, dkey, library)
            dsrc = _track_reuse(drafter_path)
            files.append({
                "key": dkey,
                "name": dart["local"],
                "role": "drafter",
                "repo": dart["repo"],
                "bytes": dart["bytes"],
                "gb": round(dart["bytes"] / 1e9, 2),
                "present": drafter_path is not None,
                "path": str(drafter_path) if drafter_path else "",
                "reused_from": dsrc,
            })
        if config.vision and spec.get("mmproj") and spec["mmproj"] in catalog.ALL_ARTIFACTS:
            mkey = spec["mmproj"]
            mart = catalog.ALL_ARTIFACTS[mkey]
            mmproj_path = find_gguf_artifact(config, mkey, library)
            msrc = _track_reuse(mmproj_path)
            files.append({
                "key": mkey,
                "name": mart["local"],
                "role": "mmproj",
                "repo": mart["repo"],
                "bytes": mart["bytes"],
                "gb": round(mart["bytes"] / 1e9, 2),
                "present": mmproj_path is not None,
                "path": str(mmproj_path) if mmproj_path else "",
                "reused_from": msrc,
            })

    return {
        "ok": True,
        "engine": engine,
        "engine_ready": None,  # filled by caller once backend is known
        "engine_label": f"llama.cpp {llamacpp_engine.LLAMA_CPP_TAG}",
        "target_path": str(target_path) if target_path else "",
        "drafter_path": str(drafter_path) if drafter_path else "",
        "mmproj_path": str(mmproj_path) if mmproj_path else "",
        "installed": all(f["present"] for f in files),
        "files": files,
        "missing": [f for f in files if not f["present"]],
        "reused_from": reused_sources,
    }


def check_installation(
    config: Config,
    model_id: str,
    backend: str,
    library: LocalLibrary | None = None,
    *,
    plan: dict | None = None,
) -> dict:
    """Complete installation status for both the model's engine runtime and its weight files."""
    assets = resolve_model_assets(config, model_id, library, plan=plan)
    if not assets.get("ok"):
        return {
            "ready": False, "engine_ready": False, "weights_ready": False,
            "missing": [], "assets": assets, "error": assets.get("error", "Unknown model"),
        }
    engine = assets["engine"]
    if engine in ("llama_gemma", "llama_inkling", "llama_local"):
        server = llamacpp_engine.installed_server(config, backend)
        assets["engine_ready"] = server is not None
        assets["engine_path"] = str(server) if server else ""
        if server is not None:
            src = _source_label(server, config.resolved_work_dir())
            assets["engine_reused_from"] = src
            if src and src not in assets["reused_from"]:
                assets["reused_from"].append(src)
    engine_ready = bool(assets.get("engine_ready"))
    weights_ready = bool(assets.get("installed"))
    missing_bytes = sum(int(f.get("bytes") or 0) for f in assets.get("missing") or [])
    if not engine_ready:
        if engine == "basalt":
            missing_bytes += 220_000_000
        elif engine == "q27":
            missing_bytes += 290_000_000
        elif engine == "llama_qwen4":
            missing_bytes += 520_000_000
        else:
            missing_bytes += 660_000_000 if backend == "cuda" else 40_000_000
    return {
        "ready": engine_ready and weights_ready,
        "engine_ready": engine_ready,
        "weights_ready": weights_ready,
        "missing_bytes": missing_bytes,
        "missing_gb": round(missing_bytes / 1e9, 2),
        "missing": assets.get("missing") or [],
        "reused_from": assets.get("reused_from") or [],
        "assets": assets,
    }


def download_gguf_artifact(
    config: Config,
    art_key: str,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download a single GGUF artifact with resume, SHA-256 verification, and non-destructive publish."""
    art = catalog.ALL_ARTIFACTS[art_key]
    dest = config.resolved_models_dir() / art["local"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if dest.stat().st_size == int(art["bytes"]) and verify_artifact_file(dest, art, cancel_event=cancel_event):
            return dest
        kept = set_aside(dest)
        if kept is not None and log_cb:
            log_cb(f"Moved unverified or incomplete {dest.name} aside as {kept.name}")

    url = f"https://huggingface.co/{art['repo']}/resolve/{art['rev']}/{art['remote']}?download=true"
    expected_sha = (art.get("sha256") or "").lower() or None
    if log_cb:
        log_cb(f"Downloading {art['local']} ({art['bytes'] / 1e9:.2f} GB) from {art['repo']}")
    try:
        download_file_resumable(
            url, dest,
            expected_bytes=int(art["bytes"]),
            expected_sha256=expected_sha,
            progress=log_cb,
            on_bytes=progress_cb,
            cancel_event=cancel_event,
            label=art["local"],
            reuse=False,
        )
    except TargetExists:
        if expected_sha and not verify_artifact_file(dest, art, cancel_event=cancel_event):
            raise RuntimeError(
                f"{dest.name}: an existing file blocked publish and failed SHA-256 verification"
            ) from None
        return dest
    if expected_sha:
        remember_checksum(dest, expected_sha, True)
    return dest


def provision_model(
    config: Config,
    model_id: str,
    backend: str,
    library: LocalLibrary | None = None,
    *,
    plan: dict | None = None,
    progress_cb: Callable[[str, int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> dict:
    """Download & verify any missing runtime and model files for `model_id`."""
    mid = catalog.resolve_model_id(model_id)
    spec = catalog.get_model(mid, library)
    if spec is None:
        raise ValueError(f"Unknown model: {model_id}")

    def cancelled() -> bool:
        return bool(cancel_event and cancel_event.is_set())

    def log(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    def emit(step: str, done: int, total: int, detail: str = "") -> None:
        if progress_cb:
            progress_cb(step, done, total, detail)

    engine = spec["engine"]
    own_work = config.resolved_work_dir()
    own_models = config.resolved_models_dir()
    own_work.mkdir(parents=True, exist_ok=True)
    own_models.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: Engine runtime ----
    if engine == "basalt":
        need_pinned = basalt_engine.needs_pinned_build(config)
        if not basalt_engine.ready(own_work, need_loop=need_pinned):
            emit("engine", 0, 1, "Installing Basalt 0.6.2 runtime")
            basalt_engine.install(
                own_work,
                lambda d, t: emit("engine", d, t, "Basalt 0.6.2"),
                cancelled,
                log,
                need_loop=need_pinned,
            )
        # Ensure CUDA runtime DLLs exist if not already in sibling QwenStation
        if os.name == "nt" and qwen4_engine.find_executable(own_work) is None:
            emit("engine", 0, 1, "Installing CUDA 13.5 runtime DLLs")
            qwen4_engine.install_runtime(own_work, lambda d, t: emit("engine", d, t, "CUDA 13.5 runtime"), cancelled, log)
    elif engine == "llama_qwen4":
        if qwen4_engine.find_executable(own_work) is None:
            emit("engine", 0, 1, f"Installing {qwen4_engine.ENGINE}")
            qwen4_engine.install_runtime(own_work, lambda d, t: emit("engine", d, t, qwen4_engine.ENGINE), cancelled, log)
    elif engine == "q27":
        if q27_engine.find_runtime(own_work) is None:
            emit("engine", 0, 1, f"Installing {q27_engine.ENGINE_LABEL}")
            q27_engine.install_runtime(own_work, lambda d, t: emit("engine", d, t, q27_engine.ENGINE_LABEL), cancelled, log)
    else:
        if llamacpp_engine.find_llama_server(config, backend=backend) is None:
            emit("engine", 0, 1, f"Installing llama.cpp {llamacpp_engine.LLAMA_CPP_TAG} ({backend})")
            llamacpp_engine.install_llama_cpp(
                config, backend,
                progress=log,
                on_bytes=lambda d, t: emit("engine", d, t, f"llama.cpp {llamacpp_engine.LLAMA_CPP_TAG}"),
                cancel_event=cancel_event,
            )

    if cancelled():
        raise DownloadCancelled("Setup cancelled")

    # ---- Step 2: Model & drafter weights ----
    if engine == "basalt":
        if basalt_engine.find_model_dir(own_models) is None:
            dest_dir = own_models / basalt_engine.PACK_DIR
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / basalt_engine.PACK
            url = f"https://huggingface.co/{basalt_engine.PACK_REPO}/resolve/{basalt_engine.PACK_REV}/{basalt_engine.PACK}?download=true"
            log(f"Downloading {basalt_engine.PACK} ({basalt_engine.PACK_SIZE / 1e9:.1f} GB)")
            try:
                download_file_resumable(
                    url, dest,
                    expected_bytes=basalt_engine.PACK_SIZE,
                    progress=log,
                    on_bytes=lambda d, t: emit("model", d, t, basalt_engine.PACK),
                    cancel_event=cancel_event,
                    label=basalt_engine.PACK,
                )
            except TargetExists:
                pass
        if config.basalt_loop != "off" and not basalt_engine.loop_adapter_ready(own_models, config.basalt_loop):
            basalt_engine.install_loop_adapter(
                own_models, config.basalt_loop,
                lambda d, t: emit("drafter", d, t, f"Looped-Qwen4 ({config.basalt_loop})"),
                cancelled, log,
            )
    elif engine == "llama_qwen4":
        prof = qwen4_engine.GGUF_PROFILES[mid]
        if qwen4_engine.find_model_dir(own_models, mid) is None:
            dest_dir = own_models / prof["dir"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            total_b = sum(prof["files"].values())
            done_b = 0
            for fname, fsize in prof["files"].items():
                if cancelled():
                    raise DownloadCancelled("Cancelled")
                dest = dest_dir / fname
                if dest.is_file() and dest.stat().st_size == fsize:
                    done_b += fsize
                    continue
                url = f"https://huggingface.co/{prof['repo']}/resolve/{prof['rev']}/{fname}?download=true"
                log(f"Downloading {fname} ({fsize / 1e9:.2f} GB)")
                base = done_b
                try:
                    download_file_resumable(
                        url, dest,
                        expected_bytes=fsize,
                        progress=log,
                        on_bytes=lambda d, _t, b=base, fn=fname: emit("model", b + d, total_b, fn),
                        cancel_event=cancel_event,
                        label=fname,
                    )
                except TargetExists:
                    pass
                done_b += fsize
    elif engine == "q27":
        wp = q27_engine.WEIGHT_PROFILES[mid]
        if q27_engine.find_checkpoint_dir(own_models, wp["dir"]) is None:
            dest_dir = own_models / wp["dir"]
            log(f"Downloading {wp['label']} from {wp['repo']}")
            q27_engine.download_repo(
                wp["repo"], wp["rev"], dest_dir,
                progress=lambda d, t, lbl=wp["label"]: emit("model", d, t, lbl),
                cancelled=cancelled, log=log,
            )
        spec_key = config.q27_spec if config.spec_enabled else "none"
        if spec_key != "none" and spec_key in q27_engine.SPEC_PROFILES:
            sp = q27_engine.SPEC_PROFILES[spec_key]
            if q27_engine.find_checkpoint_dir(own_models, sp["dir"]) is None:
                dest_dir = own_models / sp["dir"]
                log(f"Downloading {sp['label']} drafter from {sp['repo']}")
                q27_engine.download_repo(
                    sp["repo"], sp["rev"], dest_dir,
                    progress=lambda d, t, lbl=sp["label"]: emit("drafter", d, t, lbl),
                    cancelled=cancelled, log=log,
                )
    else:
        # Gemma 4 / Inkling 2 Mini / Local GGUF
        assets = resolve_model_assets(config, mid, library, plan=plan)
        missing = assets.get("missing") or []
        total_b = sum(int(f.get("bytes") or 0) for f in missing)
        done_b = 0
        for item in missing:
            if cancelled():
                raise DownloadCancelled("Cancelled")
            akey = item["key"]
            if akey not in catalog.ALL_ARTIFACTS:
                raise RuntimeError(f"Missing local file: {item['name']}")
            base = done_b
            download_gguf_artifact(
                config, akey,
                progress_cb=lambda d, _t, b=base, fn=item["name"], r=item["role"]: emit(r, b + d, total_b, fn),
                cancel_event=cancel_event,
                log_cb=log,
            )
            done_b += int(item.get("bytes") or 0)

    return check_installation(config, mid, backend, library=library, plan=plan)


def build_catalog(
    config: Config,
    card: dict | None,
    *,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    backend: str = "cuda",
    library: LocalLibrary | None = None,
    recommendation: dict | None = None,
) -> list[dict]:
    """Build the unified annotated catalog (all 48 curated models + discovered local GGUFs)."""
    rec = recommendation or hardware.recommend_for_hardware(
        card, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library,
    )
    default_id = rec["model_id"]
    family_picks = rec.get("family_picks") or {}
    mem_total = float(card.get("mem_total") or 0.0) if card else 0.0
    gpu_total_gib = round(mem_total / 1024.0, 1) if mem_total > 0 else 0.0

    # Cache engine availability per engine type so we don't probe repeatedly
    own_work = config.resolved_work_dir()
    need_pinned = basalt_engine.needs_pinned_build(config)
    engine_ready_map = {
        "basalt": basalt_engine.ready(own_work, need_loop=need_pinned),
        "llama_qwen4": qwen4_engine.find_executable(own_work) is not None,
        "q27": q27_engine.find_runtime(own_work) is not None,
        "llama_b12910": llamacpp_engine.installed_server(config, backend) is not None,
    }

    items: list[dict] = []
    # 1. All 48 curated models
    model_ids = list(catalog.MODELS.keys())
    # 2. All discovered local GGUFs
    if library is not None:
        for lm in library.models:
            model_ids.append(lm["id"])

    for mid in model_ids:
        spec = catalog.get_model(mid, library)
        if spec is None:
            continue
        engine = spec["engine"]
        family = spec["family"]
        fit_gpu = vram.model_fits_card(mid, card, host_ram_gib=host_ram_gib, use_free=False, library=library)
        fit_now = vram.model_fits_card(mid, card, host_ram_gib=host_ram_gib, use_free=True, library=library)
        assets = resolve_model_assets(config, mid, library)
        eng_key = engine if engine in engine_ready_map else "llama_b12910"
        eng_ready = engine_ready_map[eng_key]

        missing_bytes = sum(int(f.get("bytes") or 0) for f in assets.get("missing") or [])
        reused_bytes = sum(int(f.get("bytes") or 0) for f in assets.get("files") or [] if f.get("present") and f.get("reused_from"))
        total_bytes = sum(int(f.get("bytes") or 0) for f in assets.get("files") or [])
        is_def = (mid == default_id)
        is_fam_pick = (family_picks.get(family) == mid)
        fits_gpu = bool(fit_gpu.get("ok"))
        fits_now = bool(fit_now.get("ok"))

        if is_def:
            group = "recommended"
        elif not fits_gpu:
            group = "too_large"
        elif is_fam_pick or spec.get("tier") in (rec["tier"], "local"):
            group = "tailored"
        else:
            group = "compact"

        items.append({
            "id": mid,
            "family": family,
            "family_label": catalog.FAMILIES.get(family, {}).get("short", family),
            "source_family": spec.get("source_family", family),
            "engine": engine,
            "engine_label": assets.get("engine_label", ""),
            "engine_ready": eng_ready,
            "category": spec.get("category", "standard"),
            "category_label": catalog.CATEGORY_LABELS.get(spec.get("category", "standard"), "Standard"),
            "tone": spec.get("tone", "accent"),
            "short": spec.get("short", mid),
            "title": spec.get("title", mid),
            "quant_badge": spec.get("quant_badge", ""),
            "badge": spec.get("badge", ""),
            "tier": spec.get("tier", ""),
            "api_model_id": spec.get("api_model_id", "ai-station"),
            "context_target": int(spec.get("context") or 0),
            "context_fit_gpu": int(fit_gpu.get("context") or 0),
            "context_fit_now": int(fit_now.get("context") or 0),
            "vram_gib": round(float(fit_gpu.get("needed_gib") or spec.get("vram_gib") or 0.0), 1),
            "kv_gib": round(float(fit_gpu.get("kv_gib") or 0.0), 1),
            "kv_label": fit_gpu.get("kv_label", ""),
            "gpu_total_gib": gpu_total_gib,
            "fits_gpu": fits_gpu,
            "fits_now": fits_now,
            "fit_error": fit_gpu.get("error", "") if not fits_gpu else (fit_now.get("error", "") if not fits_now else ""),
            "is_default": is_def,
            "is_family_pick": is_fam_pick,
            "is_local": bool(spec.get("is_local")),
            "group": group,
            "installed": bool(assets.get("installed")),
            "ready": bool(assets.get("installed")) and eng_ready,
            "reused_from": assets.get("reused_from") or [],
            "total_gb": round(total_bytes / 1e9, 2),
            "missing_gb": round(missing_bytes / 1e9, 2),
            "reused_gb": round(reused_bytes / 1e9, 2),
            "files": assets.get("files") or [],
            "quality_label": spec.get("quality_label", ""),
            "tagline": spec.get("tagline", ""),
            "why_choose": spec.get("why_choose", ""),
            "best_for": spec.get("best_for", ""),
            "tradeoff": spec.get("tradeoff", ""),
            "drafter_label": spec.get("drafter_label", ""),
            "path": spec.get("path", ""),
        })

    # Rank: recommended first, then family picks, then installed, then fits_gpu, then family order
    fam_rank = {f: i for i, f in enumerate(catalog.FAMILY_ORDER)}
    group_rank = {"recommended": 0, "tailored": 1, "compact": 2, "too_large": 3}
    items.sort(key=lambda x: (
        0 if x["is_default"] else 1,
        0 if x["is_family_pick"] else 1,
        group_rank.get(x["group"], 9),
        0 if x["installed"] else 1,
        fam_rank.get(x["family"], 9),
        x["title"].lower(),
    ))
    return items
