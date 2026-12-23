"""Unified asset resolution (zero-copy sibling reuse), SHA-256 verification, catalog building, and downloads."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Callable

from . import catalog, gguf_meta, hardware, vram
from .config import Config, catalog_scan, data_dir, resource_path
from .engines import basalt as basalt_engine
from .engines import basalt_ista, runtime_store
from .engines import llamacpp as llamacpp_engine
from .engines import q27 as q27_engine
from .engines import qwen4 as qwen4_engine
from .engines import strata as strata_engine
from .engines.runtime_download import (
    DownloadCancelled,
    TargetExists,
    download_file_resumable,
    file_sha256,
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
    if "strata" in low:
        return "Strata"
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
    card: dict | None = None,
    host_ram_gib: float = 0.0,
) -> dict:
    """Resolve all required runtime & weight paths for a model (with zero-copy sibling reuse)."""
    mid = catalog.resolve_model_id(model_id)
    spec = catalog.get_model(mid, library)
    if spec is None:
        return {"ok": False, "error": f"Unknown model: {model_id}", "files": [], "missing": [], "reused_from": []}
    config = config.for_model(mid)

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

    # ---- Basalt (Qwen4 NVFP4, MXFP8 & ISTA GSQ-RCO) ----
    if engine == "basalt":
        need_loop = basalt_engine.needs_loop_build(config, mid)
        rt = basalt_engine.find_runtime(own_work, need_loop=need_loop, model_id=mid)
        rt_src = _track_reuse(rt)
        py_env = basalt_engine.find_py_env(own_work, rt)
        spec_pack = basalt_engine.pack_spec(mid)
        pack_path = basalt_engine.find_model_file(own_models, mid, need_loop=need_loop)
        pack_src = _track_reuse(pack_path)
        mdir = pack_path.parent if pack_path is not None else None
        is_ista = basalt_engine.is_ista_basalt(mid)
        is_splice = basalt_engine.is_local_nvfp4_splice(mid)
        is_muse = basalt_engine.is_museglimmer(mid)
        is_mistral5 = basalt_engine.is_mistral5(mid)
        is_m5_ckpt = basalt_engine.is_mistral5_checkpoint_build(mid)
        base_pack_path: Path | None = None

        if is_m5_ckpt and pack_path is None:
            for fname, (_rem, fsize, _sha) in (spec_pack.get("checkpoint_files") or {}).items():
                fp = basalt_engine.find_mistral5_checkpoint_file(own_models, mid, fname)
                files.append({
                    "key": f"m5_ckpt_{fname}",
                    "name": fname,
                    "role": "target",
                    "bytes": int(fsize),
                    "gb": round(int(fsize) / 1e9, 3),
                    "present": fp is not None,
                    "path": str(fp) if fp else "",
                    "reused_from": _track_reuse(fp),
                })
            files.append({
                "key": "basalt_mistral5_pack",
                "name": f"{spec_pack['file']} (local convert ~4 min)",
                "role": "target",
                "bytes": 0,
                "gb": 0.0,
                "present": False,
                "path": "",
                "reused_from": "",
            })
        elif is_muse and pack_path is None:
            if basalt_engine.muse_gguf_source(mid):
                base = resolve_model_assets(config, basalt_engine.KEY_MUSE_OFFICIAL, library, card=card,
                                            host_ram_gib=host_ram_gib)
                files.extend(dict(row, key="base_" + row["key"]) for row in base["files"])
            for fname, (_rem, fsize, _sha) in (spec_pack.get("checkpoint_files") or {}).items():
                fp = basalt_engine.find_muse_checkpoint_file(own_models, mid, fname)
                files.append({
                    "key": f"muse_ckpt_{fname}",
                    "name": fname,
                    "role": "target",
                    "bytes": int(fsize),
                    "gb": round(int(fsize) / 1e9, 3),
                    "present": fp is not None,
                    "path": str(fp) if fp else "",
                    "reused_from": _track_reuse(fp),
                })
            draft_files = {} if basalt_engine.muse_gguf_source(mid) else spec_pack.get("drafter_files")
            for fname, (_rem, fsize, _sha) in (draft_files or {}).items():
                fp = basalt_engine.find_muse_drafter_file(own_models, mid, fname)
                files.append({
                    "key": f"muse_draft_{fname}",
                    "name": f"assistant-dflash2/{fname}",
                    "role": "drafter",
                    "bytes": int(fsize),
                    "gb": round(int(fsize) / 1e9, 3),
                    "present": fp is not None,
                    "path": str(fp) if fp else "",
                    "reused_from": _track_reuse(fp),
                })
            files.append({
                "key": "basalt_muse_pack",
                "name": f"{spec_pack['file']} (local conversion)",
                "role": "target",
                "bytes": 0,
                "gb": 0.0,
                "present": False,
                "path": "",
                "reused_from": "",
            })
        elif is_splice and pack_path is None:
            bkey = str(spec_pack.get("base_pack_key") or basalt_engine.KEY)
            bspec = basalt_engine.pack_spec(bkey)
            base_pack_path = basalt_engine.find_model_file(own_models, bkey, need_loop=False)
            files.append({
                "key": f"basalt_base_{bkey}",
                "name": bspec["file"],
                "role": "target",
                "bytes": int(bspec["size"]),
                "gb": round(int(bspec["size"]) / 1e9, 2),
                "present": base_pack_path is not None,
                "path": str(base_pack_path) if base_pack_path else "",
                "reused_from": _track_reuse(base_pack_path),
            })
            for fname, (_rem, fsize, _sha) in (spec_pack.get("bf16_files") or {}).items():
                fp = basalt_engine.find_bf16_override_file(own_models, mid, fname)
                files.append({
                    "key": f"bf16_ov_{fname}",
                    "name": fname,
                    "role": "target",
                    "bytes": int(fsize),
                    "gb": round(int(fsize) / 1e9, 2),
                    "present": fp is not None,
                    "path": str(fp) if fp else "",
                    "reused_from": _track_reuse(fp),
                })
            files.append({
                "key": "basalt_splice_pack",
                "name": f"{spec_pack['file']} (local splice ~1 min)",
                "role": "target",
                "bytes": 0,
                "gb": 0.0,
                "present": False,
                "path": "",
                "reused_from": "",
            })
        elif is_ista and pack_path is None:
            src_key = basalt_engine.ista_source_key(mid)
            prof = qwen4_engine.GGUF_PROFILES[src_key]
            base_pack_path = basalt_engine.find_base_pack_for_graft(own_models, model_id=mid)
            base_has_vis = bool(
                base_pack_path is not None
                and "vision/mmproj" in basalt_ista.pack_sections(base_pack_path)
            )
            if spec_pack.get("build_mode") == "rezraf_ista_rco":
                rco_fp = basalt_engine.find_rco_base_file(own_models, mid)
                rco_sz = int(spec_pack["rco_base_size"])
                files.append({
                    "key": "ista_rco_base",
                    "name": spec_pack["rco_base_file"],
                    "role": "target",
                    "bytes": rco_sz,
                    "gb": round(rco_sz / 1e9, 2),
                    "present": rco_fp is not None,
                    "path": str(rco_fp) if rco_fp else "",
                    "reused_from": _track_reuse(rco_fp),
                })
                ple_name = prof["ple"]
                ple_fp = qwen4_engine.find_profile_file(own_models, src_key, ple_name, library=library)
                ple_sz = int(prof["files"][ple_name])
                files.append({
                    "key": f"ista_src_{ple_name}",
                    "name": ple_name,
                    "role": "ple",
                    "bytes": ple_sz,
                    "gb": round(ple_sz / 1e9, 2),
                    "present": ple_fp is not None,
                    "path": str(ple_fp) if ple_fp else "",
                    "reused_from": _track_reuse(ple_fp),
                })
                d8_key = str(spec_pack.get("dense_i8_pack_key") or "")
                d8_fp = basalt_engine.find_model_file(own_models, d8_key, need_loop=False) if d8_key else None
                if d8_fp is None:
                    for fname, (_rem, fsize, _sha) in (spec_pack.get("lora_files") or {}).items():
                        lfp = basalt_engine.find_lora_file(own_models, mid, fname)
                        files.append({
                            "key": f"lora_ov_{fname}",
                            "name": fname,
                            "role": "adapter",
                            "bytes": int(fsize),
                            "gb": round(int(fsize) / 1e9, 3),
                            "present": lfp is not None,
                            "path": str(lfp) if lfp else "",
                            "reused_from": _track_reuse(lfp),
                        })
                if config.vision and not base_has_vis and prof.get("vision"):
                    vname = prof["vision"]
                    vfp = qwen4_engine.find_profile_file(own_models, src_key, vname, library=library)
                    vsz = int(prof["files"][vname])
                    files.append({
                        "key": f"ista_src_{vname}",
                        "name": vname,
                        "role": "vision",
                        "bytes": vsz,
                        "gb": round(vsz / 1e9, 2),
                        "present": vfp is not None,
                        "path": str(vfp) if vfp else "",
                        "reused_from": _track_reuse(vfp),
                    })
            else:
                req_names = [prof["base"], prof["ple"]]
                if config.vision and not base_has_vis and prof.get("vision"):
                    req_names.append(prof["vision"])
                for fname in req_names:
                    fsize = int(prof["files"][fname])
                    fp = qwen4_engine.find_profile_file(own_models, src_key, fname, library=library)
                    fsrc = _track_reuse(fp)
                    role = "ple" if fname == prof.get("ple") else ("vision" if fname == prof.get("vision") else "target")
                    files.append({
                        "key": f"ista_src_{fname}",
                        "name": fname,
                        "role": role,
                        "bytes": fsize,
                        "gb": round(fsize / 1e9, 2),
                        "present": fp is not None,
                        "path": str(fp) if fp else "",
                        "reused_from": fsrc,
                    })
                for fname, (_rem, fsize, _sha) in (spec_pack.get("bf16_files") or {}).items():
                    fp = basalt_engine.find_bf16_override_file(own_models, mid, fname)
                    files.append({
                        "key": f"bf16_ov_{fname}",
                        "name": fname,
                        "role": "target",
                        "bytes": int(fsize),
                        "gb": round(int(fsize) / 1e9, 2),
                        "present": fp is not None,
                        "path": str(fp) if fp else "",
                        "reused_from": _track_reuse(fp),
                    })
            files.append({
                "key": "basalt_ista_pack",
                "name": f"{spec_pack['file']} (local conversion)",
                "role": "target",
                "bytes": 0,
                "gb": 0.0,
                "present": False,
                "path": "",
                "reused_from": "",
            })
        else:
            expected_bytes = (
                pack_path.stat().st_size if (pack_path and pack_path.is_file()) else int(spec_pack["size"])
            )
            files.append({
                "key": "basalt_pack",
                "name": spec_pack["file"],
                "role": "target",
                "bytes": expected_bytes,
                "gb": round(expected_bytes / 1e9, 2),
                "present": pack_path is not None,
                "path": str(pack_path) if pack_path else "",
                "reused_from": pack_src,
            })
        loop_mode = "off" if (basalt_engine.is_glm5(mid) or is_muse or is_mistral5) else config.basalt_loop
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
        engine_ready = (
            (rt is not None)
            and (not is_muse or basalt_engine.supports_museglimmer(rt))
            and (not is_mistral5 or basalt_engine.supports_mistral5(rt))
            and (os.name == "nt" or not qwen4_engine.cublas_missing(own_work))
        )
        if is_muse:
            if engine_ready and rt is not None:
                eng_label = (
                    f"Basalt {runtime_store.version(rt)} (museglimmer)"
                    if runtime_store.managed(rt)
                    else "Basalt 0.10.0+ (museglimmer)"
                )
            else:
                eng_label = "Basalt 0.10.0+ required (museglimmer)"
        elif is_mistral5:
            if engine_ready and rt is not None:
                eng_label = (
                    f"Basalt {runtime_store.version(rt)} (mistral5)"
                    if runtime_store.managed(rt)
                    else "Basalt 0.10.0+ (mistral5)"
                )
            else:
                eng_label = "Basalt 0.10.0+ required (mistral5)"
        else:
            if rt and runtime_store.managed(rt):
                eng_label = f"Basalt {runtime_store.version(rt)}"
            elif rt:
                eng_label = "Basalt " + rt.name.removeprefix("basalt-")
            else:
                eng_label = basalt_engine.engine_label_for(need_loop=need_loop)
        return {
            "ok": True,
            "engine": engine,
            "engine_ready": engine_ready,
            "engine_path": str(rt) if rt else "",
            "py_env_path": str(py_env) if py_env else "",
            "engine_reused_from": rt_src,
            "engine_label": eng_label,
            "cuda_lib_dir": str(cuda_dir.parent) if cuda_dir else "",
            "model_dir": str(mdir) if mdir else "",
            "target_path": str(pack_path) if pack_path else "",
            "pack_legacy": basalt_engine.is_legacy_nvfp4_pack(pack_path),
            "graft_base_path": str(base_pack_path) if base_pack_path else "",
            "loop_adapter_path": str(loop_path) if loop_path else "",
            "installed": all(f["present"] for f in files),
            "files": files,
            "missing": [f for f in files if not f["present"]],
            "reused_from": reused_sources,
        }

    # ---- Strata (Qwen4-35B-A3B cross-vendor AMD HIP / NVIDIA CUDA: main `strata` & `strata-q4-lite`) ----
    if engine == "strata":
        build = strata_engine.BUILDS[mid]
        is_gguf = strata_engine.is_gguf_build(mid)
        pkg = (plan or {}).get("strata_pkg")
        if pkg is None and card is not None:
            pkg = strata_engine.select_engine_package(card)
        if pkg is None and card is None:
            # Best-effort reuse check when caller didn't pass card/plan
            cur_plat = strata_engine.current_platform()
            for (p_plat, _p_be, _p_var), cand_pkg in strata_engine.ENGINE_PACKAGES.items():
                if p_plat == cur_plat and strata_engine.resolve_runtime(own_work, cand_pkg)[1] is not None:
                    pkg = cand_pkg
                    break
        control, eng_dir, comp_dir, pkg = strata_engine.resolve_runtime(own_work, pkg)
        ctrl_src = _track_reuse(control)
        eng_src = _track_reuse(eng_dir)

        backend = str((plan or {}).get("strata_backend") or (pkg["backend"] if pkg else "hip"))
        variant = str((plan or {}).get("strata_variant") or (pkg["variant"] if pkg else ""))
        loop_on = (plan.get("strata_loop") == "t2") if (plan and "strata_loop" in plan) else (config.strata_loop == "t2")
        if is_gguf and backend == "hip":
            loop_on = False
        slots = int((plan or {}).get("slots") or (1 if loop_on else max(1, min(4, int(config.slots or 1)))))
        if is_gguf and backend == "hip":
            slots = 1
        req_draft = str(getattr(config, "strata_drafting", "auto") or "auto").strip().lower()
        if plan and "strata_drafting" in plan:
            draft_mode = str(plan["strata_drafting"])
        elif loop_on or not config.spec_enabled or req_draft == "off":
            draft_mode = "off"
        elif req_draft == "dflash2" and slots == 1:
            draft_mode = "dflash2"
        else:
            draft_mode = "mtp"
        dflash2_on = draft_mode == "dflash2"
        mtp_on = draft_mode == "mtp"

        pack_name = build["file"]
        pack_size = int(build["bytes"])
        pack_path = (
            strata_engine.find_gguf_file(own_models, pack_name)
            if is_gguf
            else strata_engine.find_model_file(own_models, pack_name)
        )
        files.append({
            "key": f"strata_pack_{mid}",
            "name": pack_name,
            "role": "target",
            "source": "gguf" if is_gguf else "strata",
            "bytes": pack_size,
            "gb": round(pack_size / 1e9, 2),
            "present": pack_path is not None,
            "path": str(pack_path) if pack_path else "",
            "reused_from": _track_reuse(pack_path),
        })

        if is_gguf:
            ple_kind = "q8"
            ple_name = strata_engine.ISTA_PLE_Q8_FILE
            ple_size = int(strata_engine.GGUF_FILES[ple_name][3])
            ple_path = strata_engine.find_gguf_file(
                own_models, ple_name, alt_names=(strata_engine.ISTA_PLE_Q8_ALT,),
            )
        else:
            if plan and plan.get("strata_ple") in strata_engine.PLE_FILES:
                ple_kind = str(plan["strata_ple"])
            else:
                free_vram_gib = float((card or {}).get("mem_free") or (card or {}).get("mem_total") or 0.0) / 1024.0
                ple_kind, _ = strata_engine.effective_ple(
                    config, mid, host_ram_gib, free_vram_gib, own_models_dir=own_models,
                )
            ple_name = strata_engine.PLE_FILES[ple_kind]
            ple_size = int(strata_engine.FILES[ple_name][1])
            ple_path = strata_engine.find_model_file(own_models, ple_name)
        files.append({
            "key": f"strata_ple_{ple_kind}",
            "name": ple_name,
            "role": "ple",
            "source": "gguf" if is_gguf else "strata",
            "bytes": ple_size,
            "gb": round(ple_size / 1e9, 2),
            "present": ple_path is not None,
            "path": str(ple_path) if ple_path else "",
            "reused_from": _track_reuse(ple_path),
        })

        data_root = strata_engine.strata_data_dir(own_work)
        prep_paths: dict[str, Path] | None = None
        if is_gguf:
            eff_route = "main"
            prep_base = own_models / strata_engine.MODEL_DIR
            cand_prep = strata_engine.gguf_prep_paths(prep_base, build)
            prep_ok = strata_engine.is_gguf_prepared(cand_prep, need_mtp=mtp_on)
            if prep_ok:
                prep_paths = cand_prep
            need_gb = strata_engine.gguf_disk_need_bytes(build, mtp=mtp_on) / 1e9
            files.append({
                "key": "strata_gguf_prep",
                "name": f"Strata main pack for {build['build']} (~{need_gb:.1f} GB disk, 0 GB download)",
                "role": "convert",
                "bytes": 0,
                "gb": 0.0,
                "present": prep_ok,
                "path": str(cand_prep["gguf"]) if prep_ok else "",
                "reused_from": "",
            })
            tok_dir = (prep_paths["pack"] / "tokenizer") if (prep_paths and (prep_paths["pack"] / "tokenizer" / "vocab.json").is_file()) else None
        else:
            existing_any_main = strata_engine.find_main_tier_paths(
                own_models, pack_path, build["build"], need_mtp=False, need_vision=False,
            )
            probe_base = pack_path.parent if pack_path is not None else (own_models / strata_engine.MODEL_DIR)
            disk_ok = True if existing_any_main is not None else strata_engine.main_disk_ok(
                probe_base, build["build"], mtp=mtp_on, vision=bool(config.vision),
            )[0]
            eff_route, _ = strata_engine.select_route(
                mid, backend, variant,
                slots=slots, loop_on=loop_on, engine_dir=eng_dir,
                extra_env=getattr(config, "extra_env", ""), disk_ok=disk_ok,
            )
            if eff_route != "main" and dflash2_on:
                dflash2_on = False
                mtp_on = bool(config.spec_enabled) and not loop_on
            if eff_route == "main":
                prep_paths = strata_engine.find_main_tier_paths(
                    own_models, pack_path, build["build"], need_mtp=mtp_on, need_vision=bool(config.vision),
                )
                tok_dir = (
                    strata_engine.find_tokenizer_dir(own_models) or (prep_paths["pack"] / "tokenizer")
                    if prep_paths is not None
                    else strata_engine.find_raw_tokenizer_dir(own_models)
                )
            else:
                tok_dir = strata_engine.find_tokenizer_dir(own_models)
            tok_size = sum(int(sz) for _, sz, _ in strata_engine.TOKENIZER_FILES.values())
            files.append({
                "key": "strata_tokenizer",
                "name": "tokenizer (4 files)",
                "role": "tokenizer",
                "bytes": tok_size,
                "gb": round(tok_size / 1e9, 3),
                "present": tok_dir is not None,
                "path": str(tok_dir) if tok_dir else "",
                "reused_from": _track_reuse(tok_dir),
            })
            if eff_route == "main":
                need_gb = strata_engine.main_disk_need_bytes(
                    build["build"], mtp=mtp_on, vision=bool(config.vision),
                ) / 1e9
                files.append({
                    "key": "strata_main_prep",
                    "name": f"Strata main conversion for {build['build']} (~{need_gb:.1f} GB disk, 0 GB download)",
                    "role": "convert",
                    "bytes": 0,
                    "gb": 0.0,
                    "present": prep_paths is not None,
                    "path": str(prep_paths["gguf"]) if prep_paths is not None else "",
                    "reused_from": _track_reuse(prep_paths["dir"]) if prep_paths is not None else "",
                })

        loop_path: Path | None = None
        mtp_path: Path | None = None
        vision_path: Path | None = None
        df2_path: Path | None = None

        if loop_on:
            lsize = int(strata_engine.FILES[strata_engine.LOOP_FILE][1])
            loop_path = strata_engine.find_model_file(own_models, strata_engine.LOOP_FILE)
            files.append({
                "key": "strata_loop",
                "name": strata_engine.LOOP_FILE,
                "role": "adapter",
                "bytes": lsize,
                "gb": round(lsize / 1e9, 3),
                "present": loop_path is not None,
                "path": str(loop_path) if loop_path else "",
                "reused_from": _track_reuse(loop_path),
            })

        if mtp_on and not is_gguf:
            msize = int(strata_engine.FILES[strata_engine.MTP_FILE][1])
            mtp_path = strata_engine.find_model_file(own_models, strata_engine.MTP_FILE)
            files.append({
                "key": "strata_mtp",
                "name": strata_engine.MTP_FILE,
                "role": "drafter",
                "bytes": msize,
                "gb": round(msize / 1e9, 3),
                "present": mtp_path is not None,
                "path": str(mtp_path) if mtp_path else "",
                "reused_from": _track_reuse(mtp_path),
            })

        if dflash2_on and eff_route == "main":
            df2_path = strata_engine.find_dflash2_pack(data_root)
            files.append({
                "key": "strata_dflash2",
                "name": "Qwen4-35B-A3B DFlash-2 drafter",
                "role": "drafter",
                "bytes": strata_engine.DFLASH2_DOWNLOAD_BYTES,
                "gb": round(strata_engine.DFLASH2_DOWNLOAD_BYTES / 1e9, 2),
                "present": df2_path is not None,
                "path": str(df2_path) if df2_path else "",
                "reused_from": _track_reuse(df2_path),
            })

        if config.vision:
            if is_gguf:
                vname = strata_engine.ISTA_VISION_FILE
                vsize = int(strata_engine.GGUF_FILES[vname][3])
                vision_path = strata_engine.find_gguf_file(own_models, vname)
            else:
                vname = strata_engine.VISION_FILE
                vsize = int(strata_engine.FILES[vname][1])
                vision_path = strata_engine.find_model_file(own_models, vname)
            files.append({
                "key": "strata_vision",
                "name": vname,
                "role": "mmproj",
                "source": "gguf" if is_gguf else "strata",
                "bytes": vsize,
                "gb": round(vsize / 1e9, 3),
                "present": vision_path is not None,
                "path": str(vision_path) if vision_path else "",
                "reused_from": _track_reuse(vision_path),
            })

        engine_ok = control is not None and eng_dir is not None and comp_dir is not None
        if engine_ok and is_gguf and not strata_engine.has_main_engine(eng_dir):
            engine_ok = False
        return {
            "ok": True,
            "engine": engine,
            "engine_ready": engine_ok,
            "control_ready": control is not None,
            "shape_engine_ready": eng_dir is not None and comp_dir is not None and (not is_gguf or strata_engine.has_main_engine(eng_dir)),
            "control_path": str(control) if control else "",
            "engine_path": str(eng_dir) if eng_dir else "",
            "comp_dir": str(comp_dir) if comp_dir else "",
            "engine_reused_from": eng_src or ctrl_src,
            "engine_label": pkg["label"] if pkg else strata_engine.ENGINE_LABEL,
            "strata_pkg": pkg,
            "strata_ple": ple_kind,
            "strata_route": eff_route,
            "strata_data_root": str(data_root),
            "prep_paths": {k: str(v) for k, v in prep_paths.items()} if prep_paths else {},
            "dflash2_path": str(df2_path) if df2_path else "",
            "model_dir": str(pack_path.parent) if pack_path else "",
            "target_path": str(pack_path) if pack_path else "",
            "ple_path": str(ple_path) if ple_path else "",
            "tokenizer_dir": str(tok_dir) if tok_dir else "",
            "mtp_path": str(mtp_path) if mtp_path else "",
            "loop_path": str(loop_path) if loop_path else "",
            "vision_path": str(vision_path) if vision_path else "",
            "installed": all(f["present"] for f in files),
            "files": files,
            "missing": [f for f in files if not f["present"]],
            "reused_from": reused_sources,
        }

    # ---- Qwen4 llama.cpp ----
    if engine == "llama_qwen4":
        rt_backend = (
            (plan or {}).get("runtime_backend")
            or qwen4_engine.effective_runtime_backend(mid, getattr(config, "backend", "auto"), card)
        )
        exe = qwen4_engine.find_executable(own_work, key=mid, backend=rt_backend)
        exe_src = _track_reuse(exe)
        prof = qwen4_engine.GGUF_PROFILES[mid]
        mdir = qwen4_engine.find_model_dir(own_models, mid, library=library)
        file_paths: dict[str, str] = {}
        for fname, fbytes in prof["files"].items():
            fpath = (mdir / fname) if mdir and (mdir / fname).is_file() else None
            if fpath is not None:
                try:
                    if fpath.stat().st_size != fbytes:
                        fpath = None
                except OSError:
                    fpath = None
            if fpath is None:
                fpath = qwen4_engine.find_profile_file(own_models, mid, fname, library=library)
            if fpath is not None:
                file_paths[fname] = str(fpath)
            fsrc = _track_reuse(fpath)
            low_f = fname.lower()
            role = (
                "mmproj" if "mmproj" in low_f
                else ("drafter" if low_f.startswith("mtp-") else ("ple" if ("ple-" in low_f or "ngram-" in low_f) else "target"))
            )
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
        want_dflash2 = bool(
            qwen4_engine.is_ista_profile(mid)
            and config.spec_enabled
            and (
                plan.get("spec_type") in ("ngram-mod,draft-dflash2", "draft-dflash2")
                if (plan and "spec_type" in plan)
                else rt_backend == "vulkan"
            )
        )
        if want_dflash2:
            df_name = qwen4_engine.ISTA_DFLASH2_Q4
            df_bytes = qwen4_engine.ISTA_DFLASH2_SIZE
            df_path = (mdir / df_name) if mdir and (mdir / df_name).is_file() else None
            if df_path is not None:
                try:
                    if df_path.stat().st_size != df_bytes:
                        df_path = None
                except OSError:
                    df_path = None
            if df_path is None:
                df_path = qwen4_engine.find_dflash2_file(own_models, library=library)
            if df_path is not None:
                file_paths[df_name] = str(df_path)
            files.append({
                "key": df_name,
                "name": df_name,
                "role": "drafter",
                "bytes": df_bytes,
                "gb": round(df_bytes / 1e9, 2),
                "present": df_path is not None,
                "path": str(df_path) if df_path else "",
                "reused_from": _track_reuse(df_path),
            })
        base_path = file_paths.get(prof["base"], "")
        resolved_dir = str(Path(base_path).parent) if base_path else (str(mdir) if mdir else "")
        return {
            "ok": True,
            "engine": engine,
            "engine_ready": exe is not None,
            "engine_path": str(exe) if exe else "",
            "engine_reused_from": exe_src,
            "engine_label": (f"llama.cpp {runtime_store.version(exe.parent)} ({rt_backend})"
                             if exe and runtime_store.managed(exe.parent)
                             else qwen4_engine.engine_label_for(mid, rt_backend, card)),
            "runtime_backend": rt_backend,
            "model_dir": resolved_dir,
            "target_path": base_path,
            "file_paths": file_paths,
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
            "engine_label": (f"q27 {runtime_store.version(rt)}" if rt and runtime_store.managed(rt)
                             else q27_engine.ENGINE_LABEL),
            "model_dir": str(wdir) if wdir else "",
            "target_path": str(wdir) if wdir else "",
            "drafter_path": str(sdir) if sdir else "",
            "installed": all(f["present"] for f in files),
            "files": files,
            "missing": [f for f in files if not f["present"]],
            "reused_from": reused_sources,
        }

    # ---- Gemma 4 / Inkling 2 Mini / Muse Glimmer 1.5 / Local GGUFs (llama.cpp) ----
    # Engine binary resolution depends on backend; check cuda or vulkan
    is_local = bool(spec.get("is_local"))
    target_path: Path | None = None
    drafter_path: Path | None = None
    mmproj_path: Path | None = None
    lora_path: Path | None = None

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
        if spec.get("lora") and spec["lora"] in catalog.ALL_ARTIFACTS:
            lkey = spec["lora"]
            lart = catalog.ALL_ARTIFACTS[lkey]
            lora_path = find_gguf_artifact(config, lkey, library)
            lsrc = _track_reuse(lora_path)
            files.append({
                "key": lkey,
                "name": lart["local"],
                "role": "adapter",
                "repo": lart["repo"],
                "bytes": lart["bytes"],
                "gb": round(lart["bytes"] / 1e9, 2),
                "present": lora_path is not None,
                "path": str(lora_path) if lora_path else "",
                "reused_from": lsrc,
            })

    return {
        "ok": True,
        "engine": engine,
        "engine_ready": None,  # filled by caller once backend is known
        "engine_label": f"llama.cpp {llamacpp_engine.LLAMA_CPP_TAG}",
        "target_path": str(target_path) if target_path else "",
        "drafter_path": str(drafter_path) if drafter_path else "",
        "mmproj_path": str(mmproj_path) if mmproj_path else "",
        "lora_path": str(lora_path) if lora_path else "",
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
    card: dict | None = None,
    host_ram_gib: float = 0.0,
) -> dict:
    """Complete installation status for both the model's engine runtime and its weight files."""
    assets = resolve_model_assets(config, model_id, library, plan=plan, card=card, host_ram_gib=host_ram_gib)
    if not assets.get("ok"):
        return {
            "ready": False, "engine_ready": False, "weights_ready": False,
            "missing": [], "assets": assets, "error": assets.get("error", "Unknown model"),
        }
    engine = assets["engine"]
    if engine == "llama_mistral5":
        server = llamacpp_engine.installed_nemochonk_server(config, backend)
        assets["engine_ready"] = server is not None
        assets["engine_path"] = str(server) if server else ""
        if server is not None:
            if runtime_store.managed(server.parent):
                assets["engine_label"] = f"llama.cpp {runtime_store.version(server.parent)}"
            else:
                bno = llamacpp_engine.server_build_number(server)
                assets["engine_label"] = f"llama.cpp b{bno}" if bno else f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}"
            src = _source_label(server, config.resolved_work_dir())
            assets["engine_reused_from"] = src
            if src and src not in assets["reused_from"]:
                assets["reused_from"].append(src)
        else:
            assets["engine_label"] = f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}+ required (nemochonk)"
    elif engine in ("llama_gemma", "llama_inkling", "llama_muse", "llama_local"):
        server = llamacpp_engine.installed_server(config, backend)
        assets["engine_ready"] = server is not None
        assets["engine_path"] = str(server) if server else ""
        if server is not None:
            if runtime_store.managed(server.parent):
                assets["engine_label"] = f"llama.cpp {runtime_store.version(server.parent)}"
            src = _source_label(server, config.resolved_work_dir())
            assets["engine_reused_from"] = src
            if src and src not in assets["reused_from"]:
                assets["reused_from"].append(src)
    engine_ready = bool(assets.get("engine_ready"))
    weights_ready = bool(assets.get("installed"))
    missing_bytes = sum(int(f.get("bytes") or 0) for f in assets.get("missing") or [])
    if not engine_ready:
        if engine == "basalt":
            if not assets.get("engine_path"):
                missing_bytes += 85_000_000 if assets.get("py_env_path") else 300_000_000
            if qwen4_engine.cublas_missing(config.resolved_work_dir()):
                missing_bytes += qwen4_engine.RUNTIME_BYTES
        elif engine == "strata":
            if not assets.get("control_ready"):
                version = strata_engine.control_version(assets.get("strata_pkg"))
                missing_bytes += int(strata_engine.CONTROL_ASSETS[version][strata_engine.current_platform()][1])
            if not assets.get("shape_engine_ready"):
                pkg = assets.get("strata_pkg")
                missing_bytes += int(pkg["size"]) if pkg else 250_000_000
        elif engine == "q27":
            missing_bytes += 290_000_000
        elif engine == "llama_qwen4":
            rt_be = assets.get("runtime_backend")
            missing_bytes += 40_000_000 if rt_be == "vulkan" else (450_000_000 if rt_be == "rocm" else 660_000_000)
        else:
            missing_bytes += 660_000_000 if backend == "cuda" else (450_000_000 if backend == "rocm" else 40_000_000)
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
    card: dict | None = None,
    host_ram_gib: float = 0.0,
    progress_cb: Callable[[str, int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> dict:
    """Download & verify any missing runtime and model files for `model_id`."""
    mid = catalog.resolve_model_id(model_id)
    spec = catalog.get_model(mid, library)
    if spec is None:
        raise ValueError(f"Unknown model: {model_id}")
    config = config.for_model(mid)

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
        is_muse = basalt_engine.is_museglimmer(mid)
        is_mistral5 = basalt_engine.is_mistral5(mid)
        need_loop = basalt_engine.needs_loop_build(config, mid)
        if is_muse or is_mistral5:
            rt_v0100 = basalt_engine.find_runtime(own_work, need_loop=False, model_id=mid)
            need_v0100 = (
                rt_v0100 is None
                or (is_muse and not basalt_engine.supports_museglimmer(rt_v0100))
                or (is_mistral5 and not basalt_engine.supports_mistral5(rt_v0100))
            )
            if need_v0100:
                emit("engine", 0, 1, f"Installing {basalt_engine.V0100_ENGINE} runtime")
                basalt_engine.install_v0100(
                    own_work,
                    lambda d, t: emit("engine", d, t, basalt_engine.V0100_ENGINE),
                    cancelled,
                    log,
                )
        else:
            lbl = basalt_engine.engine_label_for(need_loop=need_loop)
            if basalt_engine.find_runtime(own_work, need_loop=need_loop, model_id=mid) is None:
                emit("engine", 0, 1, f"Installing {lbl} runtime")
                basalt_engine.install(
                    own_work,
                    lambda d, t, label=lbl: emit("engine", d, t, label),
                    cancelled,
                    log,
                    need_loop=need_loop,
                    model_id=mid,
                )
        if qwen4_engine.cublas_missing(own_work):
            emit("engine", 0, 1, "Installing CUDA 13.5 runtime libraries")
            qwen4_engine.install_runtime(own_work, lambda d, t: emit("engine", d, t, "CUDA 13.5 runtime"), cancelled, log)
    elif engine == "strata":
        pkg = (plan or {}).get("strata_pkg") or strata_engine.select_engine_package(card)
        if pkg is None:
            raise RuntimeError(strata_engine.unsupported_card_reason(card))
        control, shape, _, _ = strata_engine.resolve_runtime(own_work, pkg)
        if control is None:
            control_label = f"Strata Control {strata_engine.control_version(pkg)}"
            emit("engine", 0, 1, f"Installing {control_label}")
            strata_engine.install_control(
                own_work,
                lambda d, t: emit("engine", d, t, control_label),
                cancelled,
                log,
                pkg,
            )
        if cancelled():
            raise DownloadCancelled("Setup cancelled")
        if shape is None:
            emit("engine", 0, 1, f"Installing {pkg['label']}")
            strata_engine.install_engine(
                own_work,
                pkg,
                lambda d, t, lbl=pkg["label"]: emit("engine", d, t, lbl),
                cancelled,
                log,
            )
    elif engine == "llama_qwen4":
        rt_backend = (plan or {}).get("runtime_backend") or qwen4_engine.effective_runtime_backend(mid, backend, card)
        if qwen4_engine.find_executable(own_work, key=mid, backend=rt_backend) is None:
            lbl = qwen4_engine.engine_label_for(mid, rt_backend, card)
            emit("engine", 0, 1, f"Installing {lbl}")
            qwen4_engine.install_runtime(
                own_work,
                lambda d, t, label=lbl: emit("engine", d, t, label),
                cancelled, log,
                key=mid, backend=rt_backend,
            )
    elif engine == "q27":
        if q27_engine.find_runtime(own_work) is None:
            emit("engine", 0, 1, f"Installing {q27_engine.ENGINE_LABEL}")
            q27_engine.install_runtime(own_work, lambda d, t: emit("engine", d, t, q27_engine.ENGINE_LABEL), cancelled, log)
    elif engine == "llama_mistral5":
        if llamacpp_engine.find_nemochonk_llama_server(config, backend=backend) is None:
            emit("engine", 0, 1, f"Installing llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG} ({backend})")
            llamacpp_engine.install_nemochonk_llama_cpp(
                config, backend,
                progress=log,
                on_bytes=lambda d, t: emit("engine", d, t, f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}"),
                cancel_event=cancel_event,
            )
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
        need_loop = basalt_engine.needs_loop_build(config, mid)
        spec_pack = basalt_engine.pack_spec(mid)
        is_ista = basalt_engine.is_ista_basalt(mid)
        is_splice = basalt_engine.is_local_nvfp4_splice(mid)
        is_muse = basalt_engine.is_museglimmer(mid)
        is_mistral5 = basalt_engine.is_mistral5(mid)
        is_m5_ckpt = basalt_engine.is_mistral5_checkpoint_build(mid)
        existing = basalt_engine.find_model_file(own_models, mid, need_loop=need_loop)

        def _basalt_python_env() -> tuple[Path, Path, Path | None]:
            rt = basalt_engine.find_runtime(own_work, need_loop=False, model_id=mid)
            if rt is None:
                raise RuntimeError(
                    "Basalt 0.10.0+ runtime is required for pack conversion."
                    if (is_muse or is_mistral5)
                    else "Basalt 0.8.0+ runtime is required for Basalt pack conversion."
                )
            py_env = basalt_engine.find_py_env(own_work, rt) or rt
            if os.name == "nt":
                py_exe = (rt / "python/python.exe") if (rt / "python/python.exe").is_file() else (py_env / "python/python.exe")
            else:
                py_exe = Path(sys.executable)
            vendor_dir = (rt / "vendor") if (rt / "vendor").is_dir() else ((py_env / "vendor") if (py_env / "vendor").is_dir() else None)
            return rt, py_exe, vendor_dir

        def _run_downloads(dl_rows: list[tuple[str, Path, str, int, str, str]]) -> None:
            total_b = sum(r[3] for r in dl_rows)
            done_b = 0
            for fname, dest, url, fsize, expected_sha, repo_lbl in dl_rows:
                if cancelled():
                    raise DownloadCancelled("Cancelled")
                dest.parent.mkdir(parents=True, exist_ok=True)
                log(f"Downloading {fname} ({fsize / 1e9:.2f} GB) from {repo_lbl}")
                base = done_b
                try:
                    download_file_resumable(
                        url, dest,
                        expected_bytes=fsize,
                        expected_sha256=expected_sha or None,
                        progress=log,
                        on_bytes=lambda d, _t, b=base, fn=fname: emit("model", b + d, total_b, fn),
                        cancel_event=cancel_event,
                        label=fname,
                    )
                except TargetExists:
                    if not (dest.is_file() and dest.stat().st_size == fsize):
                        raise
                done_b += fsize
            if cancelled():
                raise DownloadCancelled("Cancelled")

        if existing is None and is_m5_ckpt:
            ckpt_dir = own_models / spec_pack["dir"] / spec_pack.get("checkpoint_subdir", "checkpoint")
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            dl_rows = []
            for fname, (rem, fsize, fsha) in (spec_pack.get("checkpoint_files") or {}).items():
                dest = ckpt_dir / fname
                if dest.is_file() and dest.stat().st_size == int(fsize):
                    continue
                reused = basalt_engine.find_mistral5_checkpoint_file(own_models, mid, fname)
                if reused is not None and reused.resolve() != dest.resolve():
                    try:
                        os.link(reused, dest)
                    except OSError:
                        shutil.copy2(reused, dest)
                    log(f"Reused verified shard {fname} zero-copy from {reused.parent.name}")
                    continue
                url = f"https://huggingface.co/{spec_pack['repo']}/resolve/{spec_pack['rev']}/{rem}?download=true"
                dl_rows.append((fname, dest, url, int(fsize), str(fsha or ""), spec_pack["repo"]))
            _run_downloads(dl_rows)
            rt, py_exe, vendor_dir = _basalt_python_env()
            if not basalt_engine.supports_mistral5(rt):
                raise RuntimeError(
                    "Basalt 0.10.0+ (with mistral5 engine) is required to convert Mistral 5 Nano checkpoints."
                )
            conv_root = basalt_engine.find_converter_root(own_work, rt)
            if conv_root is None:
                emit("engine", 0, 1, f"Installing {basalt_engine.V0100_ENGINE} converter tools")
                conv_root = basalt_engine.install_v0100_converter(
                    own_work,
                    lambda d, t: emit("engine", d, t, f"{basalt_engine.V0100_ENGINE} converter tools"),
                    cancelled,
                    log,
                    runtime_root=rt,
                )
            out_dir = own_models / spec_pack["dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            out_pack = out_dir / spec_pack["file"]
            log(f"Converting Mistral 5 Nano checkpoint ({ckpt_dir.name}) -> {out_pack.name}")
            emit("model", 0, 100, f"Converting {out_pack.name}")
            basalt_engine.convert_mistral5_via_basalt_python(
                py_exe,
                vendor_dir,
                rt,
                ckpt_dir,
                out_pack,
                name=out_pack.stem,
                converter_root=conv_root,
                progress_cb=lambda d, t, fn=out_pack.name: emit("model", d, t, f"Converting {fn}"),
                cancel_event=cancel_event,
                log_cb=log,
            )
        elif existing is None and is_muse:
            gguf_base = None
            gguf_source = basalt_engine.muse_gguf_source(mid)
            if gguf_source:
                base_key = basalt_engine.KEY_MUSE_OFFICIAL
                gguf_base = basalt_engine.find_model_file(own_models, base_key, need_loop=False)
                if gguf_base is None:
                    provision_model(config, base_key, backend, library, card=card, host_ram_gib=host_ram_gib,
                                    progress_cb=progress_cb, cancel_event=cancel_event, log_cb=log_cb)
                    gguf_base = basalt_engine.find_model_file(own_models, base_key, need_loop=False)
                if gguf_base is None:
                    raise RuntimeError(f"{spec_pack['file']} requires the official Muse Glimmer Basalt pack")
                # The base pack already contains the drafter.
                spec_pack = dict(spec_pack, drafter_files={})
            ckpt_dir = own_models / spec_pack["dir"] / spec_pack.get("checkpoint_subdir", "checkpoint")
            draft_dir = own_models / spec_pack["dir"] / spec_pack.get("drafter_subdir", basalt_engine.MUSE_DRAFTER_SUBDIR)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            dl_rows = []
            for fname, (rem, fsize, fsha) in (spec_pack.get("checkpoint_files") or {}).items():
                dest = ckpt_dir / fname
                if dest.is_file() and dest.stat().st_size == int(fsize):
                    continue
                reused = basalt_engine.find_muse_checkpoint_file(own_models, mid, fname)
                if reused is not None and reused.resolve() != dest.resolve():
                    try:
                        os.link(reused, dest)
                    except OSError:
                        shutil.copy2(reused, dest)
                    log(f"Reused verified shard {fname} zero-copy from {reused.parent.parent.name}")
                    continue
                ckpt_repo = spec_pack.get("checkpoint_repo") or spec_pack["repo"]
                ckpt_rev = spec_pack.get("checkpoint_rev") or spec_pack["rev"]
                url = f"https://huggingface.co/{ckpt_repo}/resolve/{ckpt_rev}/{rem}?download=true"
                dl_rows.append((fname, dest, url, int(fsize), str(fsha or ""), ckpt_repo))
            reused_drafter_dirs: set[Path] = set()
            all_drafter_reused = bool(spec_pack.get("drafter_files"))
            for fname, (rem, fsize, fsha) in (spec_pack.get("drafter_files") or {}).items():
                fp = basalt_engine.find_muse_drafter_file(own_models, mid, fname)
                if fp is not None:
                    reused_drafter_dirs.add(fp.parent)
                else:
                    all_drafter_reused = False
            resolved_draft_dir: Path | None = None
            if all_drafter_reused and len(reused_drafter_dirs) == 1:
                resolved_draft_dir = next(iter(reused_drafter_dirs))
            elif spec_pack.get("drafter_files"):
                draft_dir.mkdir(parents=True, exist_ok=True)
                for fname, (rem, fsize, fsha) in (spec_pack.get("drafter_files") or {}).items():
                    dest = draft_dir / fname
                    if dest.is_file() and dest.stat().st_size == int(fsize):
                        continue
                    reused = basalt_engine.find_muse_drafter_file(own_models, mid, fname)
                    if reused is not None and reused.resolve() != dest.resolve():
                        try:
                            os.link(reused, dest)
                        except OSError:
                            shutil.copy2(reused, dest)
                        continue
                    url = f"https://huggingface.co/{spec_pack['drafter_repo']}/resolve/{spec_pack['drafter_rev']}/{rem}?download=true"
                    dl_rows.append((f"assistant-dflash2/{fname}", dest, url, int(fsize), str(fsha or ""), spec_pack["drafter_repo"]))
                resolved_draft_dir = draft_dir
            _run_downloads(dl_rows)
            rt, py_exe, vendor_dir = _basalt_python_env()
            if not basalt_engine.supports_museglimmer(rt):
                raise RuntimeError(
                    "Basalt 0.10.0+ (with museglimmer engine) is required to convert Muse Glimmer 1.5 NVFP4 packs."
                )
            conv_root = basalt_engine.find_converter_root(own_work, rt)
            if conv_root is None:
                emit("engine", 0, 1, f"Installing {basalt_engine.V0100_ENGINE} converter tools")
                conv_root = basalt_engine.install_v0100_converter(
                    own_work,
                    lambda d, t: emit("engine", d, t, f"{basalt_engine.V0100_ENGINE} converter tools"),
                    cancelled,
                    log,
                    runtime_root=rt,
                )
            out_dir = own_models / spec_pack["dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            out_pack = out_dir / spec_pack["file"]
            log(
                f"Converting {ckpt_dir.name}"
                + (f" + DFlash-2 drafter ({resolved_draft_dir.name})" if resolved_draft_dir else "")
                + f" -> {out_pack.name}"
            )
            emit("model", 0, 100, f"Converting {out_pack.name}")
            basalt_engine.convert_museglimmer_via_basalt_python(
                py_exe,
                vendor_dir,
                rt,
                ckpt_dir,
                resolved_draft_dir,
                out_pack,
                gguf_base=gguf_base,
                gguf_source=gguf_source,
                name=out_pack.stem,
                converter_root=conv_root,
                progress_cb=lambda d, t, fn=out_pack.name: emit("model", d, t, f"Converting {fn}"),
                cancel_event=cancel_event,
                log_cb=log,
            )
        elif existing is None and is_splice:
            bkey = str(spec_pack.get("base_pack_key") or basalt_engine.KEY)
            bspec = basalt_engine.pack_spec(bkey)
            dl_rows: list[tuple[str, Path, str, int, str, str]] = []
            base_pack = basalt_engine.find_model_file(own_models, bkey, need_loop=False)
            if base_pack is None:
                bremote = bspec.get("remote") or bspec["file"]
                burl = f"https://huggingface.co/{bspec['repo']}/resolve/{bspec['rev']}/{bremote}?download=true"
                dl_rows.append((
                    bspec["file"], own_models / bspec["dir"] / bspec["file"], burl,
                    int(bspec["size"]), str(bspec.get("sha256") or ""), bspec["repo"],
                ))
            bf16_dir = own_models / spec_pack["dir"] / spec_pack.get("bf16_subdir", "bf16")
            for fname, (rem, fsize, fsha) in (spec_pack.get("bf16_files") or {}).items():
                if basalt_engine.find_bf16_override_file(own_models, mid, fname) is None:
                    url = f"https://huggingface.co/{spec_pack['bf16_repo']}/resolve/{spec_pack['bf16_rev']}/{rem}?download=true"
                    dl_rows.append((fname, bf16_dir / fname, url, int(fsize), str(fsha or ""), spec_pack["bf16_repo"]))
            _run_downloads(dl_rows)
            base_pack = basalt_engine.find_model_file(own_models, bkey, need_loop=False)
            sample_bf16 = next(iter((spec_pack.get("bf16_files") or {}).keys()), "")
            found_bf16 = basalt_engine.find_bf16_override_file(own_models, mid, sample_bf16) if sample_bf16 else None
            resolved_bf16_dir = found_bf16.parent if found_bf16 is not None else bf16_dir
            if base_pack is None or not resolved_bf16_dir.is_dir():
                raise RuntimeError("Missing base NVFP4 pack or BF16 diff shards for Basalt splice.")
            rt, py_exe, vendor_dir = _basalt_python_env()
            out_dir = own_models / spec_pack["dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            out_pack = out_dir / spec_pack["file"]
            log(f"Splicing {resolved_bf16_dir.name} BF16 dense weights onto {base_pack.name} -> {out_pack.name}")
            emit("model", 0, 100, f"Splicing {out_pack.name}")
            basalt_ista.splice_via_basalt_python(
                py_exe,
                vendor_dir,
                rt,
                base_pack,
                resolved_bf16_dir,
                out_pack,
                name=out_pack.stem,
                script_path=resource_path("engines/basalt_ista.py"),
                progress_cb=lambda d, t, fn=out_pack.name: emit("model", d, t, f"Splicing {fn}"),
                cancel_event=cancel_event,
                log_cb=log,
            )
        elif existing is None and is_ista:
            src_key = basalt_engine.ista_source_key(mid)
            prof = qwen4_engine.GGUF_PROFILES[src_key]
            base_pack = basalt_engine.find_base_pack_for_graft(own_models, model_id=mid)
            base_has_vis = bool(
                base_pack is not None and "vision/mmproj" in basalt_ista.pack_sections(base_pack)
            )
            dl_rows = []
            dest_src_dir = own_models / prof["dir"]
            remote_map = prof.get("remote_paths") or {}
            file_repos = prof.get("file_repos") or {}
            sha_map = prof.get("sha256s") or {}

            if spec_pack.get("build_mode") == "rezraf_ista_rco":
                rco_dir = own_models / spec_pack["dir"] / spec_pack.get("rco_base_subdir", "ista-base")
                if basalt_engine.find_rco_base_file(own_models, mid) is None:
                    rfile = spec_pack["rco_base_file"]
                    rurl = f"https://huggingface.co/{spec_pack['rco_base_repo']}/resolve/{spec_pack['rco_base_rev']}/{rfile}?download=true"
                    dl_rows.append((
                        rfile, rco_dir / rfile, rurl,
                        int(spec_pack["rco_base_size"]), str(spec_pack.get("rco_base_sha256") or ""),
                        spec_pack["rco_base_repo"],
                    ))
                req_names = [prof["ple"]]
                if config.vision and not base_has_vis and prof.get("vision"):
                    req_names.append(prof["vision"])
                for fname in req_names:
                    if qwen4_engine.find_profile_file(own_models, src_key, fname, library=library) is None:
                        r_repo, r_rev = file_repos.get(fname, (prof["repo"], prof["rev"]))
                        r_path = remote_map.get(fname, fname)
                        url = f"https://huggingface.co/{r_repo}/resolve/{r_rev}/{r_path}?download=true"
                        dl_rows.append((fname, dest_src_dir / fname, url, int(prof["files"][fname]), str(sha_map.get(fname) or ""), r_repo))
                d8_key = str(spec_pack.get("dense_i8_pack_key") or "")
                d8_pack = basalt_engine.find_model_file(own_models, d8_key, need_loop=False) if d8_key else None
                lora_dir = own_models / spec_pack["dir"] / spec_pack.get("lora_subdir", "lora")
                if d8_pack is None:
                    for fname, (rem, fsize, fsha) in (spec_pack.get("lora_files") or {}).items():
                        if basalt_engine.find_lora_file(own_models, mid, fname) is None:
                            lurl = f"https://huggingface.co/{spec_pack['lora_repo']}/resolve/{spec_pack['lora_rev']}/{rem}?download=true"
                            dl_rows.append((fname, lora_dir / fname, lurl, int(fsize), str(fsha or ""), spec_pack["lora_repo"]))
                _run_downloads(dl_rows)

                rco_fp = basalt_engine.find_rco_base_file(own_models, mid)
                ple_fp = qwen4_engine.find_profile_file(own_models, src_key, prof["ple"], library=library)
                mmproj = qwen4_engine.find_profile_file(own_models, src_key, prof["vision"], library=library) if prof.get("vision") else None
                d8_pack = basalt_engine.find_model_file(own_models, d8_key, need_loop=False) if d8_key else None
                found_lora = basalt_engine.find_lora_file(own_models, mid, "adapter_model.safetensors")
                resolved_lora_dir = found_lora.parent if found_lora is not None else None
                if rco_fp is None or ple_fp is None or (d8_pack is None and resolved_lora_dir is None):
                    raise RuntimeError("Missing required RCO base GGUF, Q8_0 PLE, or rezraf dense/LoRA weights.")
                rt, py_exe, vendor_dir = _basalt_python_env()
                out_dir = own_models / spec_pack["dir"]
                out_dir.mkdir(parents=True, exist_ok=True)
                out_pack = out_dir / spec_pack["file"]
                log(
                    f"Converting {rco_fp.name} + {ple_fp.name} -> {out_pack.name}"
                    + (f" (dense_i8 from {d8_pack.name})" if d8_pack else " (PEFT LoRA merge)")
                )
                emit("model", 0, 100, f"Converting {out_pack.name}")
                basalt_ista.convert_via_basalt_python(
                    py_exe,
                    vendor_dir,
                    rt,
                    rco_fp,
                    None,
                    out_pack,
                    name=out_pack.stem,
                    script_path=resource_path("engines/basalt_ista.py"),
                    base_pack=base_pack,
                    mmproj_path=mmproj,
                    ple_shard=ple_fp,
                    dense_i8_source_pack=d8_pack,
                    lora_dir=None if d8_pack is not None else resolved_lora_dir,
                    progress_cb=lambda d, t, fn=out_pack.name: emit("model", d, t, f"Converting {fn}"),
                    cancel_event=cancel_event,
                    log_cb=log,
                )
            else:
                req_names = [prof["base"], prof["ple"]]
                if config.vision and not base_has_vis and prof.get("vision"):
                    req_names.append(prof["vision"])
                for fname in req_names:
                    if qwen4_engine.find_profile_file(own_models, src_key, fname, library=library) is not None:
                        continue
                    r_repo, r_rev = file_repos.get(fname, (prof["repo"], prof["rev"]))
                    remote_path = remote_map.get(fname, fname)
                    url = f"https://huggingface.co/{r_repo}/resolve/{r_rev}/{remote_path}?download=true"
                    dl_rows.append((fname, dest_src_dir / fname, url, int(prof["files"][fname]), str(sha_map.get(fname) or ""), r_repo))
                bf16_dir = own_models / spec_pack["dir"] / spec_pack.get("bf16_subdir", "bf16")
                for fname, (rem, fsize, fsha) in (spec_pack.get("bf16_files") or {}).items():
                    if basalt_engine.find_bf16_override_file(own_models, mid, fname) is None:
                        url = f"https://huggingface.co/{spec_pack['bf16_repo']}/resolve/{spec_pack['bf16_rev']}/{rem}?download=true"
                        dl_rows.append((fname, bf16_dir / fname, url, int(fsize), str(fsha or ""), spec_pack["bf16_repo"]))
                _run_downloads(dl_rows)

                shard1 = qwen4_engine.find_profile_file(own_models, src_key, prof["base"], library=library)
                shard2 = qwen4_engine.find_profile_file(own_models, src_key, prof["ple"], library=library)
                mmproj = (
                    qwen4_engine.find_profile_file(own_models, src_key, prof["vision"], library=library)
                    if prof.get("vision")
                    else None
                )
                resolved_bf16_dir: Path | None = None
                if spec_pack.get("bf16_files"):
                    sample_bf16 = next(iter(spec_pack["bf16_files"].keys()))
                    found_bf16 = basalt_engine.find_bf16_override_file(own_models, mid, sample_bf16)
                    resolved_bf16_dir = found_bf16.parent if found_bf16 is not None else bf16_dir
                if shard1 is None or shard2 is None:
                    raise RuntimeError("Missing required ISTA GGUF source files for Basalt pack conversion.")
                rt, py_exe, vendor_dir = _basalt_python_env()
                out_dir = own_models / spec_pack["dir"]
                out_dir.mkdir(parents=True, exist_ok=True)
                out_pack = out_dir / spec_pack["file"]
                log(
                    f"Converting {shard1.name} + {shard2.name} -> {out_pack.name}"
                    + (f" (+ BF16 dense override {resolved_bf16_dir.name})" if resolved_bf16_dir else "")
                    + (f" (grafting drafters/vision from {base_pack.name})" if base_pack is not None else " (standalone Dec-7 MTP)")
                )
                emit("model", 0, 100, f"Converting {out_pack.name}")
                basalt_ista.convert_via_basalt_python(
                    py_exe,
                    vendor_dir,
                    rt,
                    shard1,
                    shard2,
                    out_pack,
                    name=out_pack.stem,
                    script_path=resource_path("engines/basalt_ista.py"),
                    base_pack=base_pack,
                    mmproj_path=mmproj,
                    bf16_override_dir=resolved_bf16_dir,
                    progress_cb=lambda d, t, fn=out_pack.name: emit("model", d, t, f"Converting {fn}"),
                    cancel_event=cancel_event,
                    log_cb=log,
                )
        elif existing is None:
            if need_loop and mid == basalt_engine.KEY:
                dest_dir = own_models / basalt_engine.LEGACY_PACK_DIR
                fname = basalt_engine.PACK
                fsize = basalt_engine.LEGACY_PACK_SIZE
                fsha = None
                url = f"https://huggingface.co/{basalt_engine.LEGACY_PACK_REPO}/resolve/{basalt_engine.LEGACY_PACK_REV}/{fname}?download=true"
            else:
                dest_dir = own_models / spec_pack["dir"]
                fname = spec_pack["file"]
                if not spec_pack.get("repo") or not spec_pack.get("rev"):
                    hint = spec_pack.get("local_build_hint") or "Convert locally with Basalt's converter."
                    raise RuntimeError(f"{fname} is a locally built Basalt pack — place it in {dest_dir}. {hint}")
                remote_path = spec_pack.get("remote") or fname
                fsize = int(spec_pack["size"])
                fsha = spec_pack.get("sha256") or None
                url = f"https://huggingface.co/{spec_pack['repo']}/resolve/{spec_pack['rev']}/{remote_path}?download=true"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / fname
            log(f"Downloading {fname} ({fsize / 1e9:.1f} GB)")
            try:
                download_file_resumable(
                    url, dest,
                    expected_bytes=fsize,
                    expected_sha256=fsha,
                    progress=log,
                    on_bytes=lambda d, t, fn=fname: emit("model", d, t, fn),
                    cancel_event=cancel_event,
                    label=fname,
                )
            except TargetExists:
                pass
        loop_mode = "off" if (basalt_engine.is_glm5(mid) or is_muse or is_mistral5) else config.basalt_loop
        if loop_mode != "off" and not basalt_engine.loop_adapter_ready(own_models, loop_mode):
            basalt_engine.install_loop_adapter(
                own_models, loop_mode,
                lambda d, t: emit("drafter", d, t, f"Looped-Qwen4 ({loop_mode})"),
                cancelled, log,
            )
    elif engine == "strata":
        assets = resolve_model_assets(config, mid, library, plan=plan, card=card, host_ram_gib=host_ram_gib)
        build = strata_engine.BUILDS[mid]
        is_gguf = strata_engine.is_gguf_build(mid)
        dest_dir = own_models / strata_engine.MODEL_DIR
        ista_dest = own_models / strata_engine.ISTA_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)
        missing_keys = {item["key"] for item in (assets.get("missing") or [])}
        downloads: list[tuple[str, Path, str, int, str, str, str]] = []
        for item in assets.get("missing") or []:
            key = item["key"]
            if key in ("strata_main_prep", "strata_gguf_prep", "strata_dflash2"):
                continue
            if key == "strata_tokenizer":
                tok_dir = dest_dir / "tokenizer"
                tok_dir.mkdir(parents=True, exist_ok=True)
                for tname, (tremote, tsize, tsha) in strata_engine.TOKENIZER_FILES.items():
                    tdest = tok_dir / tname
                    if not (tdest.is_file() and tdest.stat().st_size == tsize):
                        downloads.append((
                            "tokenizer", tdest, strata_engine.hf_url(tremote),
                            int(tsize), tsha, f"tokenizer/{tname}", strata_engine.HF_REPO,
                        ))
            elif item.get("source") == "gguf":
                fname = item["name"]
                if fname not in strata_engine.GGUF_FILES:
                    raise RuntimeError(f"Unknown Strata GGUF artifact: {fname}")
                repo, _rev, _remote, fsize, fsha = strata_engine.GGUF_FILES[fname]
                ista_dest.mkdir(parents=True, exist_ok=True)
                downloads.append((
                    item["role"], ista_dest / fname, strata_engine.gguf_hf_url(fname),
                    int(fsize), fsha, fname, repo,
                ))
            else:
                fname = item["name"]
                if fname not in strata_engine.FILES:
                    raise RuntimeError(f"Unknown Strata model artifact: {fname}")
                fremote, fsize, fsha = strata_engine.FILES[fname]
                downloads.append((
                    item["role"], dest_dir / fname, strata_engine.hf_url(fremote),
                    int(fsize), fsha, fname, strata_engine.HF_REPO,
                ))
        total_b = sum(row[3] for row in downloads)
        done_b = 0
        for role, dest, url, fsize, fsha, label, repo_lbl in downloads:
            if cancelled():
                raise DownloadCancelled("Cancelled")
            log(f"Downloading {label} ({fsize / 1e9:.2f} GB) from {repo_lbl}")
            base = done_b
            step_name = "model" if role in ("target", "ple", "tokenizer") else role
            try:
                download_file_resumable(
                    url, dest,
                    expected_bytes=fsize,
                    expected_sha256=fsha,
                    progress=log,
                    on_bytes=lambda d, _t, b=base, fn=label, st=step_name: emit(st, b + d, total_b, fn),
                    cancel_event=cancel_event,
                    label=label,
                )
            except TargetExists:
                if not (dest.is_file() and dest.stat().st_size == fsize):
                    raise
            done_b += fsize

        ctrl_root, eng_dir, _, _ = strata_engine.resolve_runtime(own_work, pkg)
        data_root = strata_engine.strata_data_dir(own_work)
        if ctrl_root is not None and not cancelled():
            eff_route = str(assets.get("strata_route") or "q4_lite")
            if is_gguf and "strata_gguf_prep" in missing_keys:
                shard1 = strata_engine.find_gguf_file(own_models, build["file"])
                if shard1 is None:
                    raise RuntimeError(f"Missing downloaded GSQ-RCO shard: {build['file']}")
                want_mtp = (plan.get("spec_type") != "none") if plan else bool(config.spec_enabled)
                if str(getattr(config, "strata_drafting", "auto") or "auto").lower() == "dflash2":
                    want_mtp = False
                emit("model", 0, 1, f"Preparing {build['build']} for Strata main engine")
                strata_engine.ensure_gguf_prepared(
                    ctrl_root,
                    shard1,
                    build,
                    backend=str((pkg or {}).get("backend") or "hip"),
                    prepare_mtp=want_mtp,
                    out_base=dest_dir,
                    data_root=data_root,
                    log=log,
                )
            elif not is_gguf and eff_route == "main" and "strata_main_prep" in missing_keys:
                model_p = strata_engine.find_model_file(own_models, build["file"])
                ple_kind = str(assets.get("strata_ple") or "q8")
                ple_p = strata_engine.find_model_file(own_models, strata_engine.PLE_FILES[ple_kind])
                raw_tok = strata_engine.find_raw_tokenizer_dir(own_models)
                mtp_p = strata_engine.find_model_file(own_models, strata_engine.MTP_FILE) if (
                    bool(config.spec_enabled) and config.strata_loop != "t2" and str(getattr(config, "strata_drafting", "auto") or "auto").lower() != "off"
                ) else None
                vis_p = strata_engine.find_model_file(own_models, strata_engine.VISION_FILE) if config.vision else None
                if model_p is not None and ple_p is not None and raw_tok is not None:
                    emit("model", 0, 1, f"Preparing Strata {build['build']} for main engine")
                    prep_res = strata_engine.ensure_main_tier_prepared(
                        ctrl_root,
                        model_p,
                        ple_p,
                        raw_tok,
                        build["build"],
                        mtp_path=mtp_p,
                        vision_path=vis_p,
                        out_base=model_p.parent,
                        data_root=data_root,
                        log=log,
                    )
                    if not prep_res.get("ok"):
                        if prep_res.get("reason") == "disk" and strata_engine.has_q4lite_engine(eng_dir):
                            log(f"WARNING: {prep_res.get('message') or 'Not enough disk space for main-engine conversion'}; staying on strata-q4-lite.")
                        else:
                            raise RuntimeError(str(prep_res.get("message") or f"Failed to prepare Strata {build['build']} for main engine"))
            elif not is_gguf:
                raw_tok = strata_engine.find_tokenizer_dir(own_models)
                if raw_tok is not None and not strata_engine.is_compiled_tokenizer_dir(raw_tok):
                    try:
                        strata_engine.ensure_compiled_tokenizer(ctrl_root, raw_tok, log=log)
                    except Exception as exc:
                        log(f"Deferred Strata tokenizer compilation to launch ({exc})")

            if "strata_dflash2" in missing_keys and not cancelled():
                emit("drafter", 0, 1, "Downloading & packing Qwen4 DFlash-2 drafter")
                main_exe = (eng_dir / strata_engine.main_engine_exe_name()) if (eng_dir and strata_engine.has_main_engine(eng_dir)) else None
                strata_engine.ensure_dflash2_pack(ctrl_root, data_root, engine_exe=main_exe, log=log)
    elif engine == "llama_qwen4":
        prof = qwen4_engine.GGUF_PROFILES[mid]
        dest_dir = own_models / prof["dir"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        remote_map = prof.get("remote_paths") or {}
        file_repos = prof.get("file_repos") or {}
        sha_map = prof.get("sha256s") or {}
        downloads: list[tuple[str, str, int, str, str, str]] = []
        for fname, fsize in prof["files"].items():
            if qwen4_engine.find_profile_file(own_models, mid, fname, library=library) is not None:
                continue
            r_repo, r_rev = file_repos.get(fname, (prof["repo"], prof["rev"]))
            remote_path = remote_map.get(fname, fname)
            url = f"https://huggingface.co/{r_repo}/resolve/{r_rev}/{remote_path}?download=true"
            downloads.append((fname, url, int(fsize), str(sha_map.get(fname) or ""), r_repo, "model"))
        rt_backend = (plan or {}).get("runtime_backend") or qwen4_engine.effective_runtime_backend(mid, backend, card)
        want_dflash2 = bool(
            qwen4_engine.is_ista_profile(mid)
            and config.spec_enabled
            and (
                plan.get("spec_type") in ("ngram-mod,draft-dflash2", "draft-dflash2")
                if (plan and "spec_type" in plan)
                else rt_backend == "vulkan"
            )
        )
        if want_dflash2 and qwen4_engine.find_dflash2_file(own_models, library=library) is None:
            downloads.append((
                qwen4_engine.ISTA_DFLASH2_Q4,
                qwen4_engine.dflash2_download_url(),
                qwen4_engine.ISTA_DFLASH2_SIZE,
                qwen4_engine.ISTA_DFLASH2_SHA256,
                qwen4_engine.ISTA_DFLASH2_REPO,
                "drafter",
            ))
        total_b = sum(row[2] for row in downloads)
        done_b = 0
        for fname, url, fsize, expected_sha, repo_lbl, step_name in downloads:
            if cancelled():
                raise DownloadCancelled("Cancelled")
            dest = dest_dir / fname
            if dest.is_file() and dest.stat().st_size == fsize:
                done_b += fsize
                continue
            log(f"Downloading {fname} ({fsize / 1e9:.2f} GB) from {repo_lbl}")
            base = done_b
            try:
                download_file_resumable(
                    url, dest,
                    expected_bytes=fsize,
                    expected_sha256=expected_sha or None,
                    progress=log,
                    on_bytes=lambda d, _t, b=base, fn=fname, st=step_name: emit(st, b + d, total_b, fn),
                    cancel_event=cancel_event,
                    label=fname,
                )
            except TargetExists:
                if not (dest.is_file() and dest.stat().st_size == fsize):
                    raise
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

    return check_installation(config, mid, backend, library=library, plan=plan, card=card, host_ram_gib=host_ram_gib)


@catalog_scan()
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
    """Build the unified annotated catalog (all 51 curated models + discovered local GGUFs)."""
    rec = recommendation or hardware.recommend_for_hardware(
        card, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library,
    )
    default_id = rec["model_id"]
    family_picks = rec.get("family_picks") or {}
    mem_total = float(card.get("mem_total") or 0.0) if card else 0.0
    gpu_total_gib = round(mem_total / 1024.0, 1) if mem_total > 0 else 0.0

    # Cache engine availability per engine type so we don't probe repeatedly
    own_work = config.resolved_work_dir()
    need_pinned = basalt_engine.needs_pinned_build(config.for_model("qwen4-basalt"))
    strata_pkg = strata_engine.select_engine_package(card)
    control, shape, _, _ = strata_engine.resolve_runtime(own_work, strata_pkg)
    strata_ready = control is not None and shape is not None
    server = llamacpp_engine.installed_server(config, backend)
    nemochonk_server = llamacpp_engine.installed_nemochonk_server(config, backend)
    engine_ready_map = {
        "basalt": basalt_engine.ready(own_work, need_loop=need_pinned),
        "strata": strata_ready,
        "llama_qwen4": qwen4_engine.find_executable(own_work) is not None,
        "q27": q27_engine.find_runtime(own_work) is not None,
        "llama_mistral5": nemochonk_server is not None,
        "llama": server is not None,
    }

    items: list[dict] = []
    # 1. All 51 curated models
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
        fit_gpu = vram.model_fits_card(mid, card, host_ram_gib=host_ram_gib, use_free=False, library=library, config=config)
        fit_now = vram.model_fits_card(mid, card, host_ram_gib=host_ram_gib, use_free=True, library=library, config=config)
        assets = resolve_model_assets(config, mid, library, card=card, host_ram_gib=host_ram_gib)
        if engine in ("llama_qwen4", "basalt"):
            eng_ready = bool(assets.get("engine_ready"))
        else:
            eng_key = engine if engine in engine_ready_map else "llama"
            eng_ready = engine_ready_map[eng_key]
            if eng_key == "llama_mistral5":
                if nemochonk_server is not None:
                    if runtime_store.managed(nemochonk_server.parent):
                        assets["engine_label"] = f"llama.cpp {runtime_store.version(nemochonk_server.parent)}"
                    else:
                        bno = llamacpp_engine.server_build_number(nemochonk_server)
                        assets["engine_label"] = f"llama.cpp b{bno}" if bno else f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}"
                else:
                    assets["engine_label"] = f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}+ required (nemochonk)"
            elif eng_key == "llama" and server and runtime_store.managed(server.parent):
                assets["engine_label"] = f"llama.cpp {runtime_store.version(server.parent)}"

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
            "vram_gib_now": round(float(fit_now.get("needed_gib") or fit_gpu.get("needed_gib") or spec.get("vram_gib") or 0.0), 1),
            "kv_gib": round(float(fit_gpu.get("kv_gib") or 0.0), 1),
            "kv_gib_now": round(float(fit_now.get("kv_gib") if fit_now.get("kv_gib") is not None else (fit_gpu.get("kv_gib") or 0.0)), 1),
            "kv_label": fit_gpu.get("kv_label", ""),
            "kv_label_now": fit_now.get("kv_label") or fit_gpu.get("kv_label", ""),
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
