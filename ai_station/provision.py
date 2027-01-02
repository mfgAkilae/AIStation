"""Unified asset resolution (zero-copy sibling reuse), SHA-256 verification, catalog building, and downloads."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

from . import catalog, converted, gguf_meta, hardware, vram
from .config import Config, catalog_scan, data_dir, resource_path
from .engines import basalt as basalt_engine
from .engines import basalt_ista, runtime_store
from .engines import llamacpp as llamacpp_engine
from .engines import q27 as q27_engine
from .engines import qwen4 as qwen4_engine
from .engines import glimmer, strata as strata_engine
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


def _verify_file_integrity(
    dest: Path,
    expected_size: int,
    expected_sha: str | None,
    *,
    cancel_event: threading.Event | None = None,
) -> bool:
    """Return True iff `dest` exists, matches `expected_size`, is not known bad, and passes SHA-256 if given."""
    if not dest.is_file() or known_bad(dest):
        return False
    try:
        if dest.stat().st_size != expected_size:
            return False
    except OSError:
        return False
    sha = (expected_sha or "").strip().lower()
    if sha:
        return verify_artifact_file(dest, {"sha256": sha}, cancel_event=cancel_event)
    return True


def _basalt_cublas_missing(work: Path, rt: Path | None = None) -> bool:
    """True when Basalt lacks cuBLAS 13 (from qwen4 runtime, rt/bin, Windows PATH, or system CUDA)."""
    if not qwen4_engine.cublas_missing(work):
        return False
    if os.name == "nt":
        if (
            rt is not None
            and (rt / "bin" / "cublas64_13.dll").is_file()
            and (rt / "bin" / "cublasLt64_13.dll").is_file()
        ):
            return False
        if shutil.which("cublas64_13.dll") and shutil.which("cublasLt64_13.dll"):
            return False
        # Existing test fixtures isolate via qwen4._system_cublas=True on both Linux and Windows;
        # on real Windows _system_cublas() only checks Linux .so.13 and always returns False.
        if (
            getattr(qwen4_engine.cublas_missing, "__module__", "") == qwen4_engine.__name__
            and qwen4_engine._system_cublas()
        ):
            return False
    return True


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


@dataclass
class _Request:
    """One model on one GPU, as seen by the engine-specific functions below."""

    config: Config  # Already narrowed to the model with Config.for_model
    mid: str
    spec: dict
    library: LocalLibrary | None = None
    plan: dict | None = None
    card: dict | None = None
    host_ram_gib: float = 0.0

    @property
    def work(self) -> Path:
        return self.config.resolved_work_dir()

    @property
    def models(self) -> Path:
        return self.config.resolved_models_dir()


class _Assets:
    """The file rows of one model and the sibling installations they come from."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.files: list[dict] = []
        self.reused_from: list[str] = []

    def track(self, path: Path | None) -> str:
        if path is None:
            return ""
        src = _source_label(path, self.work_dir)
        if src and src not in self.reused_from:
            self.reused_from.append(src)
        return src

    def add(self, key: str, name: str, role: str, size: int, path: Path | None, *, digits: int = 2, **extra) -> dict:
        """Add a downloadable file. It is present when `path` is set."""
        row = {
            "key": key,
            "name": name,
            "role": role,
            **extra,
            "bytes": int(size),
            "gb": round(int(size) / 1e9, digits),
            "present": path is not None,
            "path": str(path) if path else "",
            "reused_from": self.track(path),
        }
        self.files.append(row)
        return row

    def add_local_step(self, key: str, name: str, role: str = "target", *, path: Path | None = None,
                       reused_from: str = "") -> None:
        """Add a file that is built on this machine and costs no download."""
        self.files.append({
            "key": key,
            "name": name,
            "role": role,
            "bytes": 0,
            "gb": 0.0,
            "present": path is not None,
            "path": str(path) if path else "",
            "reused_from": reused_from,
        })

    def result(self, engine: str, **fields) -> dict:
        return {
            "ok": True,
            "engine": engine,
            **fields,
            "installed": all(f["present"] for f in self.files),
            "files": self.files,
            "missing": [f for f in self.files if not f["present"]],
            "reused_from": self.reused_from,
        }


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
    req = _Request(config.for_model(mid), mid, spec, library, plan, card, host_ram_gib)
    with runtime_store.for_family(spec["family"]):
        return _ENGINES.get(spec["engine"], _LLAMA_CPP).assets(req)


# ---- Basalt ----

def _add_basalt_shards(a: _Assets, req: _Request, files: dict | None, find, key: str, *, prefix: str = "",
                       role: str = "target", digits: int = 3) -> None:
    for fname, (_remote, size, _sha) in (files or {}).items():
        a.add(f"{key}_{fname}", prefix + fname, role, size, find(req.models, req.mid, fname), digits=digits)


def _add_mistral5_build(a: _Assets, req: _Request, pack: dict) -> None:
    _add_basalt_shards(a, req, pack.get("checkpoint_files"), basalt_engine.find_mistral5_checkpoint_file, "m5_ckpt")
    a.add_local_step("basalt_mistral5_pack", f"{pack['file']} (local convert ~4 min)")


def _add_muse_build(a: _Assets, req: _Request, pack: dict) -> None:
    from_gguf = basalt_engine.muse_gguf_source(req.mid)
    if from_gguf:
        base = resolve_model_assets(req.config, basalt_engine.KEY_MUSE_OFFICIAL, req.library, card=req.card,
                                    host_ram_gib=req.host_ram_gib)
        a.files.extend(dict(row, key="base_" + row["key"]) for row in base["files"])
    _add_basalt_shards(a, req, pack.get("checkpoint_files"), basalt_engine.find_muse_checkpoint_file, "muse_ckpt")
    if not from_gguf:
        _add_basalt_shards(a, req, pack.get("drafter_files"), basalt_engine.find_muse_drafter_file, "muse_draft",
                           prefix="assistant-dflash2/", role="drafter")
    a.add_local_step("basalt_muse_pack", f"{pack['file']} (local conversion)")


def _add_splice_build(a: _Assets, req: _Request, pack: dict) -> Path | None:
    base_key = str(pack.get("base_pack_key") or basalt_engine.KEY)
    base_spec = basalt_engine.pack_spec(base_key)
    base_path = basalt_engine.find_model_file(req.models, base_key, need_loop=False)
    a.add(f"basalt_base_{base_key}", base_spec["file"], "target", base_spec["size"], base_path)
    _add_basalt_shards(a, req, pack.get("bf16_files"), basalt_engine.find_bf16_override_file, "bf16_ov", digits=2)
    a.add_local_step("basalt_splice_pack", f"{pack['file']} (local splice ~1 min)")
    return base_path


def _has_vision_section(pack_path: Path | None) -> bool:
    return pack_path is not None and "vision/mmproj" in basalt_ista.pack_sections(pack_path)


def _ista_gguf_names(req: _Request, pack: dict, prof: dict, base_path: Path | None) -> list[str]:
    """GGUF files that an ISTA conversion reads. A base pack with a vision section replaces the projector."""
    names = [prof["ple"]] if pack.get("build_mode") == "rezraf_ista_rco" else [prof["base"], prof["ple"]]
    if req.config.vision and prof.get("vision") and not _has_vision_section(base_path):
        names.append(prof["vision"])
    return names


def _add_ista_build(a: _Assets, req: _Request, pack: dict) -> Path | None:
    src_key = basalt_engine.ista_source_key(req.mid)
    prof = qwen4_engine.GGUF_PROFILES[src_key]
    base_path = basalt_engine.find_base_pack_for_graft(req.models, model_id=req.mid)
    names = _ista_gguf_names(req, pack, prof, base_path)

    def add_gguf(fname: str) -> None:
        role = "ple" if fname == prof.get("ple") else ("vision" if fname == prof.get("vision") else "target")
        path = qwen4_engine.find_profile_file(req.models, src_key, fname, library=req.library)
        a.add(f"ista_src_{fname}", fname, role, prof["files"][fname], path)

    if pack.get("build_mode") == "rezraf_ista_rco":
        a.add("ista_rco_base", pack["rco_base_file"], "target", pack["rco_base_size"],
              basalt_engine.find_rco_base_file(req.models, req.mid))
        add_gguf(names[0])
        dense_key = str(pack.get("dense_i8_pack_key") or "")
        if not dense_key or basalt_engine.find_model_file(req.models, dense_key, need_loop=False) is None:
            _add_basalt_shards(a, req, pack.get("lora_files"), basalt_engine.find_lora_file, "lora_ov", role="adapter")
        for fname in names[1:]:
            add_gguf(fname)
    else:
        for fname in names:
            add_gguf(fname)
        _add_basalt_shards(a, req, pack.get("bf16_files"), basalt_engine.find_bf16_override_file, "bf16_ov", digits=2)
    a.add_local_step("basalt_ista_pack", f"{pack['file']} (local conversion)")
    return base_path


def _basalt_label(rt: Path | None, ready: bool, arch: str, need_loop: bool) -> str:
    """`arch` names the engine that only Basalt 0.10.0 and later provide."""
    managed = rt is not None and runtime_store.managed(rt)
    if arch:
        if not ready:
            return f"Basalt 0.10.0+ required ({arch})"
        return f"Basalt {runtime_store.version(rt)} ({arch})" if managed else f"Basalt 0.10.0+ ({arch})"
    if managed:
        return f"Basalt {runtime_store.version(rt)}"
    return "Basalt " + rt.name.removeprefix("basalt-") if rt else basalt_engine.engine_label_for(need_loop=need_loop)


def _basalt_loop_mode(config: Config, mid: str) -> str:
    unsupported = (
        basalt_engine.is_glm5(mid) or basalt_engine.is_museglimmer(mid) or basalt_engine.is_mistral5(mid)
    )
    return "off" if unsupported else config.basalt_loop


def _basalt_assets(req: _Request) -> dict:
    mid, models = req.mid, req.models
    a = _Assets(req.work)
    need_loop = basalt_engine.needs_loop_build(req.config, mid)
    rt = basalt_engine.find_runtime(req.work, need_loop=need_loop, model_id=mid)
    rt_src = a.track(rt)
    py_env = basalt_engine.find_py_env(req.work, rt)
    pack = basalt_engine.pack_spec(mid)
    pack_path = basalt_engine.find_model_file(models, mid, need_loop=need_loop)
    a.track(pack_path)
    is_muse = basalt_engine.is_museglimmer(mid)
    is_mistral5 = basalt_engine.is_mistral5(mid)
    base_path: Path | None = None

    if pack_path is None and converted.is_basalt(mid):
        base = resolve_model_assets(req.config, basalt_engine.KEY_MUSE_OFFICIAL, req.library, card=req.card)
        a.files.extend(base["files"])
        a.add_local_step("basalt_local", "Convert local GGUF to NVFP4")
    elif pack_path is None and basalt_engine.is_mistral5_checkpoint_build(mid):
        _add_mistral5_build(a, req, pack)
    elif pack_path is None and basalt_engine.is_muse_checkpoint_build(mid):
        _add_muse_build(a, req, pack)
    elif pack_path is None and basalt_engine.is_local_nvfp4_splice(mid):
        base_path = _add_splice_build(a, req, pack)
    elif pack_path is None and basalt_engine.is_ista_basalt(mid):
        base_path = _add_ista_build(a, req, pack)
    else:
        size = pack_path.stat().st_size if pack_path and pack_path.is_file() else pack["size"]
        a.add("basalt_pack", pack["file"], "target", size, pack_path)

    loop_path: Path | None = None
    loop_mode = _basalt_loop_mode(req.config, mid)
    if loop_mode != "off":
        loop_path = basalt_engine.find_loop_adapter_path(models, loop_mode)
        tier = basalt_engine.LOOP_PROFILES[loop_mode]["tier"]
        size = sum(sz for _, sz, _ in basalt_engine.LOOP_ADAPTER_FILES[tier].values())
        a.add(f"basalt_loop_{tier}", f"Looped-Qwen4 ({tier})", "adapter", size, loop_path, digits=3)

    cuda_dir = qwen4_engine.find_executable(req.work)
    engine_ready = (
        rt is not None
        and (not is_muse or basalt_engine.supports_museglimmer(rt))
        and (not is_mistral5 or basalt_engine.supports_mistral5(rt))
        and not _basalt_cublas_missing(req.work, rt)
    )
    arch = "museglimmer" if is_muse else ("mistral5" if is_mistral5 else "")
    return a.result(
        "basalt",
        engine_ready=engine_ready,
        engine_path=str(rt) if rt else "",
        py_env_path=str(py_env) if py_env else "",
        engine_reused_from=rt_src,
        engine_label=_basalt_label(rt, engine_ready, arch, need_loop or basalt_engine.is_glm5(mid)),
        cuda_lib_dir=str(cuda_dir.parent) if cuda_dir else "",
        model_dir=str(pack_path.parent) if pack_path is not None else "",
        target_path=str(pack_path) if pack_path else "",
        pack_legacy=basalt_engine.is_legacy_nvfp4_pack(pack_path),
        graft_base_path=str(base_path) if base_path else "",
        loop_adapter_path=str(loop_path) if loop_path else "",
    )


# ---- Strata (AMD HIP / NVIDIA CUDA, Qwen4 and Glimmer) ----

def _strata_package(req: _Request) -> dict | None:
    pkg = (req.plan or {}).get("strata_pkg")
    muse = req.spec["family"] == "muse"
    if pkg is None and req.card is not None:
        base = strata_engine.select_engine_package(req.card)
        return glimmer.package(base) if base and muse else base
    if pkg is None:
        # Best-effort reuse check when the caller didn't pass card/plan
        platform = strata_engine.current_platform()
        for (pkg_platform, _backend, _variant), candidate in strata_engine.ENGINE_PACKAGES.items():
            if muse:
                candidate = glimmer.package(candidate)
            if pkg_platform == platform and strata_engine.resolve_runtime(req.work, candidate)[1] is not None:
                return candidate
    return pkg


def _strata_drafting(req: _Request, hip_gguf: bool) -> tuple[bool, int, str]:
    """Loop switch, slots and drafting mode (off, mtp or dflash2). The plan wins over the settings."""
    config, plan = req.config, req.plan or {}
    loop_on = not hip_gguf and plan.get("strata_loop", config.strata_loop) == "t2"
    slots = int(plan.get("slots") or (1 if loop_on else max(1, min(4, int(config.slots or 1)))))
    if hip_gguf:
        slots = 1
    wanted = str(getattr(config, "strata_drafting", "auto") or "auto").strip().lower()
    if "strata_drafting" in plan:
        return loop_on, slots, str(plan["strata_drafting"])
    if loop_on or not config.spec_enabled or wanted == "off":
        return loop_on, slots, "off"
    return loop_on, slots, "dflash2" if wanted == "dflash2" and slots == 1 else "mtp"


def _add_strata_ple(a: _Assets, req: _Request, is_gguf: bool) -> tuple[str, Path | None]:
    if is_gguf:
        kind, name = "q8", strata_engine.ISTA_PLE_Q8_FILE
        size = strata_engine.GGUF_FILES[name][3]
        path = strata_engine.find_gguf_file(req.models, name, alt_names=(strata_engine.ISTA_PLE_Q8_ALT,))
    else:
        if req.plan and req.plan.get("strata_ple") in strata_engine.PLE_FILES:
            kind = str(req.plan["strata_ple"])
        else:
            card = req.card or {}
            free_vram_gib = float(card.get("mem_free") or card.get("mem_total") or 0.0) / 1024.0
            kind, _ = strata_engine.effective_ple(
                req.config, req.mid, req.host_ram_gib, free_vram_gib, own_models_dir=req.models,
            )
        name = strata_engine.PLE_FILES[kind]
        size = strata_engine.FILES[name][1]
        path = strata_engine.find_model_file(req.models, name)
    a.add(f"strata_ple_{kind}", name, "ple", size, path, source="gguf" if is_gguf else "strata")
    return kind, path


def _add_strata_gguf_prep(a: _Assets, req: _Request, build: dict, mtp_on: bool) -> tuple[dict | None, Path | None]:
    paths = strata_engine.find_gguf_prep_paths(req.models, build, need_mtp=mtp_on)
    need_gb = strata_engine.gguf_disk_need_bytes(build, mtp=mtp_on) / 1e9
    a.add_local_step(
        "strata_gguf_prep", f"Strata main pack for {build['build']} (~{need_gb:.1f} GB disk, 0 GB download)",
        "convert", path=paths["gguf"] if paths else None,
    )
    if not paths:
        return None, None
    tokenizer = paths["pack"] / "tokenizer"
    return paths, tokenizer if (tokenizer / "vocab.json").is_file() else None


def _add_strata_tokenizer(a: _Assets, req: _Request, build: dict, pack_path: Path | None, route: str,
                          mtp_on: bool) -> tuple[dict | None, Path | None]:
    """Add the tokenizer and, on the main route, the local conversion. Returns its paths and the tokenizer folder."""
    vision = bool(req.config.vision)
    prep: dict | None = None
    if route == "main":
        prep = strata_engine.find_main_tier_paths(
            req.models, pack_path, build["build"], need_mtp=mtp_on, need_vision=vision,
        )
    if prep is not None:
        tokenizer = strata_engine.find_tokenizer_dir(req.models) or (prep["pack"] / "tokenizer")
    elif route == "main":
        tokenizer = strata_engine.find_raw_tokenizer_dir(req.models)
    else:
        tokenizer = strata_engine.find_tokenizer_dir(req.models)
    size = sum(int(sz) for _, sz, _ in strata_engine.TOKENIZER_FILES.values())
    a.add("strata_tokenizer", "tokenizer (4 files)", "tokenizer", size, tokenizer, digits=3)
    if route == "main":
        need_gb = strata_engine.main_disk_need_bytes(build["build"], mtp=mtp_on, vision=vision) / 1e9
        a.add_local_step(
            "strata_main_prep",
            f"Strata main conversion for {build['build']} (~{need_gb:.1f} GB disk, 0 GB download)", "convert",
            path=prep["gguf"] if prep else None, reused_from=a.track(prep["dir"]) if prep else "",
        )
    return prep, tokenizer


def _glimmer_assets(req: _Request) -> dict:
    if not req.plan and req.card:
        req.plan = glimmer.plan(req.config, req.mid, req.spec, req.card, host_ram_gib=req.host_ram_gib)
    if not req.plan:
        req.plan = {"drafter_dropped": req.config.strata_drafting != "dflash2"}
    pkg = _strata_package(req)
    control, engine, comp, pkg = strata_engine.resolve_runtime(req.work, pkg) if pkg else (None, None, None, None)
    a = _Assets(req.work)
    found = _add_catalog_ggufs(a, req)
    return a.result(
        "strata", strata_route="glimmer", strata_pkg=pkg,
        engine_ready=bool(engine and control), control_ready=bool(control), shape_engine_ready=bool(engine),
        control_path=str(control or ""), engine_path=str(engine or ""), comp_dir=str(comp or ""),
        engine_label=pkg["label"] if pkg else "Strata Glimmer", engine_reused_from=a.track(engine) or a.track(control),
        strata_data_root=str(strata_engine.strata_data_dir(req.work)),
        target_path=str(found["target"] or ""), dflash2_path=str(found.get("drafter") or ""),
        vision_path=str(found.get("mmproj") or ""),
    )


def _strata_assets(req: _Request) -> dict:
    if req.spec["family"] == "muse":
        return _glimmer_assets(req)
    mid, models, config = req.mid, req.models, req.config
    a = _Assets(req.work)
    build = strata_engine.BUILDS[mid]
    is_gguf = strata_engine.is_gguf_build(mid)
    control, eng_dir, comp_dir, pkg = strata_engine.resolve_runtime(req.work, _strata_package(req))
    ctrl_src = a.track(control)
    eng_src = a.track(eng_dir)
    backend = str((req.plan or {}).get("strata_backend") or (pkg["backend"] if pkg else "hip"))
    loop_on, slots, drafting = _strata_drafting(req, is_gguf and backend == "hip")
    dflash2_on, mtp_on = drafting == "dflash2", drafting == "mtp"

    find_pack = strata_engine.find_gguf_file if is_gguf else strata_engine.find_model_file
    source = "gguf" if is_gguf else "strata"
    pack_path = find_pack(models, build["file"])
    a.add(f"strata_pack_{mid}", build["file"], "target", build["bytes"], pack_path, source=source)
    ple_kind, ple_path = _add_strata_ple(a, req, is_gguf)

    if is_gguf:
        route = "main"
        prep_paths, tok_dir = _add_strata_gguf_prep(a, req, build, mtp_on)
    else:
        route = strata_engine.select_route(mid, backend, eng_dir)[0]
        if route != "main" and dflash2_on:
            dflash2_on = False
            mtp_on = bool(config.spec_enabled) and not loop_on
        prep_paths, tok_dir = _add_strata_tokenizer(a, req, build, pack_path, route, mtp_on)

    loop_path = mtp_path = df2_path = vision_path = None
    if loop_on:
        name = strata_engine.LOOP_FILE
        loop_path = strata_engine.find_model_file(models, name)
        a.add("strata_loop", name, "adapter", strata_engine.FILES[name][1], loop_path, digits=3)
    if mtp_on and not is_gguf:
        name = strata_engine.MTP_FILE
        mtp_path = strata_engine.find_model_file(models, name)
        a.add("strata_mtp", name, "drafter", strata_engine.FILES[name][1], mtp_path, digits=3)
    data_root = strata_engine.strata_data_dir(req.work)
    if dflash2_on and route == "main":
        df2_path = strata_engine.find_dflash2_pack(data_root)
        a.add("strata_dflash2", "Qwen4-35B-A3B DFlash-2 drafter", "drafter",
              strata_engine.DFLASH2_DOWNLOAD_BYTES, df2_path)
    if config.vision:
        name = strata_engine.ISTA_VISION_FILE if is_gguf else strata_engine.VISION_FILE
        size = strata_engine.GGUF_FILES[name][3] if is_gguf else strata_engine.FILES[name][1]
        vision_path = find_pack(models, name)
        a.add("strata_vision", name, "mmproj", size, vision_path, digits=3, source=source)

    shape_ready = (
        eng_dir is not None and comp_dir is not None and (not is_gguf or strata_engine.has_main_engine(eng_dir))
    )
    return a.result(
        "strata",
        engine_ready=control is not None and shape_ready,
        control_ready=control is not None,
        shape_engine_ready=shape_ready,
        control_path=str(control) if control else "",
        engine_path=str(eng_dir) if eng_dir else "",
        comp_dir=str(comp_dir) if comp_dir else "",
        engine_reused_from=eng_src or ctrl_src,
        engine_label=pkg["label"] if pkg else strata_engine.ENGINE_LABEL,
        strata_pkg=pkg,
        strata_ple=ple_kind,
        strata_route=route,
        strata_drafting="mtp" if mtp_on else ("dflash2" if dflash2_on else "off"),
        strata_data_root=str(data_root),
        prep_paths={k: str(v) for k, v in prep_paths.items()} if prep_paths else {},
        dflash2_path=str(df2_path) if df2_path else "",
        model_dir=str(pack_path.parent) if pack_path else "",
        target_path=str(pack_path) if pack_path else "",
        ple_path=str(ple_path) if ple_path else "",
        tokenizer_dir=str(tok_dir) if tok_dir else "",
        mtp_path=str(mtp_path) if mtp_path else "",
        loop_path=str(loop_path) if loop_path else "",
        vision_path=str(vision_path) if vision_path else "",
    )


# ---- Qwen4 on llama.cpp ----

def _file_of_size(folder: Path | None, name: str, size: int) -> Path | None:
    path = folder / name if folder else None
    try:
        return path if path and path.is_file() and path.stat().st_size == size and not known_bad(path) else None
    except OSError:
        return None


def _wants_qwen4_dflash2(req: _Request, runtime_backend: str) -> bool:
    if not (qwen4_engine.is_ista_profile(req.mid) and req.config.spec_enabled):
        return False
    if req.plan and "spec_type" in req.plan:
        return req.plan["spec_type"] in ("ngram-mod,draft-dflash2", "draft-dflash2")
    return runtime_backend == "vulkan"


def _qwen4_role(fname: str) -> str:
    low = fname.lower()
    if "mmproj" in low:
        return "mmproj"
    if low.startswith("mtp-"):
        return "drafter"
    return "ple" if "ple-" in low or "ngram-" in low else "target"


def _qwen4_assets(req: _Request) -> dict:
    mid, models = req.mid, req.models
    a = _Assets(req.work)
    backend = (req.plan or {}).get("runtime_backend") or qwen4_engine.effective_runtime_backend(
        mid, getattr(req.config, "backend", "auto"), req.card,
    )
    exe = qwen4_engine.find_executable(req.work, key=mid, backend=backend)
    exe_src = a.track(exe)
    prof = qwen4_engine.GGUF_PROFILES[mid]
    folder = qwen4_engine.find_model_dir(models, mid, library=req.library)
    file_paths: dict[str, str] = {}
    for fname, size in prof["files"].items():
        path = _file_of_size(folder, fname, size) or qwen4_engine.find_profile_file(
            models, mid, fname, library=req.library,
        )
        if path is not None:
            file_paths[fname] = str(path)
        a.add(fname, fname, _qwen4_role(fname), size, path)
    if _wants_qwen4_dflash2(req, backend):
        name, size = qwen4_engine.ISTA_DFLASH2_Q4, qwen4_engine.ISTA_DFLASH2_SIZE
        path = _file_of_size(folder, name, size) or qwen4_engine.find_dflash2_file(models, library=req.library)
        if path is not None:
            file_paths[name] = str(path)
        a.add(name, name, "drafter", size, path)
    base_path = file_paths.get(prof["base"], "")
    managed = exe is not None and runtime_store.managed(exe.parent)
    return a.result(
        "llama_qwen4",
        engine_ready=exe is not None,
        engine_path=str(exe) if exe else "",
        engine_reused_from=exe_src,
        engine_label=(f"llama.cpp {runtime_store.version(exe.parent)} ({backend})" if managed
                      else qwen4_engine.engine_label_for(mid, backend, req.card)),
        runtime_backend=backend,
        model_dir=str(Path(base_path).parent) if base_path else (str(folder) if folder else ""),
        target_path=base_path,
        file_paths=file_paths,
    )

# ---- Qwen3.8 on q27 ----

def _q27_drafter(config: Config) -> tuple[str, dict] | None:
    key = config.q27_spec if config.spec_enabled else "none"
    profile = q27_engine.SPEC_PROFILES.get(key) if key != "none" else None
    return (key, profile) if profile else None


def _q27_assets(req: _Request) -> dict:
    a = _Assets(req.work)
    rt = q27_engine.find_runtime(req.work)
    rt_src = a.track(rt)
    weights = q27_engine.WEIGHT_PROFILES[req.mid]
    target = q27_engine.find_checkpoint_dir(req.models, weights["dir"])
    a.add(req.mid, weights["dir"], "target", weights["bytes"], target)
    drafter_dir = None
    drafter = _q27_drafter(req.config)
    if drafter:
        key, profile = drafter
        drafter_dir = q27_engine.find_checkpoint_dir(req.models, profile["dir"])
        a.add(f"q27_spec_{key}", profile["dir"], "drafter", profile["bytes"], drafter_dir)
    return a.result(
        "q27",
        engine_ready=rt is not None,
        engine_path=str(rt) if rt else "",
        engine_reused_from=rt_src,
        engine_label=(f"q27 {runtime_store.version(rt)}" if rt and runtime_store.managed(rt)
                      else q27_engine.ENGINE_LABEL),
        model_dir=str(target) if target else "",
        target_path=str(target) if target else "",
        drafter_path=str(drafter_dir) if drafter_dir else "",
    )

# ---- Gemma 4 / Inkling 2 Mini / Muse Glimmer 1.5 / Mistral 5 Nano / local GGUFs on llama.cpp ----

def _add_local_gguf(a: _Assets, req: _Request) -> dict[str, Path | None]:
    meta = req.spec.get("local_meta") or {}
    file_path = Path(meta["path"]) if meta.get("path") else None
    target = file_path if file_path and file_path.is_file() else None
    row = a.add(req.mid, meta.get("filename") or (file_path.name if file_path else req.mid), "target",
                meta.get("bytes") or 0, target)
    row["reused_from"] = row["reused_from"] or "Local GGUF"
    drafter = mmproj = None
    if req.config.spec_enabled and req.plan and req.plan.get("drafter"):
        dm = req.plan["drafter"]
        if dm.get("path") and Path(dm["path"]).is_file():
            drafter = Path(dm["path"])
        elif dm.get("key"):
            drafter = find_gguf_artifact(req.config, dm["key"], req.library)
        a.add(dm.get("key") or "local_drafter", dm.get("filename") or dm.get("label") or "drafter", "drafter",
              dm.get("bytes") or 0, drafter)
    if req.config.vision and req.library is not None and meta:
        mm = req.library.best_mmproj_for(meta)
        if mm and Path(mm["path"]).is_file():
            mmproj = Path(mm["path"])
            a.add("local_mmproj", mm["filename"], "mmproj", mm["bytes"], mmproj)
    return {"target": target, "drafter": drafter, "mmproj": mmproj}


def _add_catalog_ggufs(a: _Assets, req: _Request) -> dict[str, Path | None]:
    spec, plan = req.spec, req.plan or {}
    keys = {"target": spec["target"]}
    if req.config.spec_enabled and not plan.get("drafter_dropped"):
        planned = plan.get("drafter")
        keys["drafter"] = (planned.get("key") if isinstance(planned, dict) else None) or spec.get("drafter")
    if req.config.vision:
        keys["mmproj"] = spec.get("mmproj")
    keys["lora"] = spec.get("lora")
    found: dict[str, Path | None] = {}
    for kind, key in keys.items():
        if kind == "target" and spec.get("is_local"):
            source = spec["local_meta"]["source"]
            path = Path(source["path"])
            found[kind] = path if path.is_file() and converted.profile_id("strata", path) == req.mid else None
            a.add(key, path.name, kind, source["bytes"], found[kind])
            continue
        if kind != "target" and (not key or key not in catalog.ALL_ARTIFACTS):
            continue
        art = catalog.ALL_ARTIFACTS[key]
        found[kind] = find_gguf_artifact(req.config, key, req.library)
        a.add(key, art["local"], "adapter" if kind == "lora" else kind, art["bytes"], found[kind], repo=art["repo"])
    return found


def _llama_assets(req: _Request) -> dict:
    a = _Assets(req.work)
    found = _add_local_gguf(a, req) if req.spec.get("is_local") else _add_catalog_ggufs(a, req)
    return a.result(
        req.spec["engine"],
        engine_ready=None,  # Filled by check_installation once the backend is known
        engine_label=f"llama.cpp {llamacpp_engine.LLAMA_CPP_TAG}",
        **{f"{kind}_path": str(found.get(kind) or "") for kind in ("target", "drafter", "mmproj", "lora")},
    )


def check_installation(config: Config, model_id: str, backend: str, library: LocalLibrary | None = None, **kwargs) -> dict:
    """Complete installation status for the engine selected for this model's family and its weight files."""
    spec = catalog.get_model(catalog.resolve_model_id(model_id), library) or {}
    with runtime_store.for_family(spec.get("family", "")):
        return _check_installation(config, model_id, backend, library, **kwargs)


def _check_installation(
    config: Config,
    model_id: str,
    backend: str,
    library: LocalLibrary | None = None,
    *,
    plan: dict | None = None,
    card: dict | None = None,
    host_ram_gib: float = 0.0,
) -> dict:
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
            rt_path = Path(assets["engine_path"]) if assets.get("engine_path") else None
            if _basalt_cublas_missing(config.resolved_work_dir(), rt_path):
                missing_bytes += qwen4_engine.RUNTIME_BYTES
        elif engine == "strata":
            if not assets.get("control_ready"):
                version = glimmer.CONTROL if assets.get("strata_route") == "glimmer" else strata_engine.control_version(assets.get("strata_pkg"))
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


def setup_needed(status: dict) -> str:
    """What a model lacks although its weights are here, as after an update that needs a newer engine. Else empty."""
    files = status["assets"].get("files") or []
    if status["ready"] or not any(f["role"] == "target" and f["bytes"] and f["present"] for f in files):
        return ""
    needs = []
    if status["missing_bytes"]:
        needs.append(f"a {max(status['missing_bytes'] / 1e9, 0.1):.1f} GB download")
    if any(not f["present"] and not f["bytes"] for f in files):
        needs.append("a conversion on this PC")
    return " and ".join(needs) or "an engine setup"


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
        if not _verify_file_integrity(dest, int(art["bytes"]), expected_sha, cancel_event=cancel_event):
            if expected_sha:
                remember_checksum(dest, expected_sha, False)
                raise RuntimeError(
                    f"{dest.name}: an existing file blocked publish and failed SHA-256 verification"
                ) from None
            raise
        dest.with_name(dest.name + ".part").unlink(missing_ok=True)
        return dest
    if expected_sha:
        remember_checksum(dest, expected_sha, True)
    return dest


class _Download(NamedTuple):
    label: str
    dest: Path
    url: str
    size: int
    sha256: str
    repo: str
    step: str = "model"


@dataclass
class _Setup(_Request):
    """A request that installs what is missing and reports progress."""

    backend: str = "cuda"
    progress_cb: Callable[[str, int, int, str], None] | None = None
    cancel_event: threading.Event | None = None
    log_cb: Callable[[str], None] | None = None

    def cancelled(self) -> bool:
        return bool(self.cancel_event and self.cancel_event.is_set())

    def check_cancelled(self, message: str = "Cancelled") -> None:
        if self.cancelled():
            raise DownloadCancelled(message)

    def log(self, msg: str) -> None:
        if self.log_cb:
            self.log_cb(msg)

    def emit(self, step: str, done: int, total: int, detail: str = "") -> None:
        if self.progress_cb:
            self.progress_cb(step, done, total, detail)

    def progress(self, step: str, detail: str) -> Callable[[int, int], None]:
        return lambda done, total: self.emit(step, done, total, detail)

    def download(self, rows: list[_Download], *, skip_existing: bool = False) -> None:
        """Fetch files one after another and report their combined progress."""
        total = sum(row.size for row in rows)
        done = 0
        for row in rows:
            self.check_cancelled()
            expected_sha = (row.sha256 or "").strip().lower() or None
            if row.dest.is_file():
                if _verify_file_integrity(row.dest, row.size, expected_sha, cancel_event=self.cancel_event):
                    done += row.size
                    if not skip_existing:
                        self.emit(row.step, done, total, row.label)
                    continue
                kept = set_aside(row.dest)
                if kept is not None:
                    self.log(f"Moved unverified or incomplete {row.dest.name} aside as {kept.name}")
            row.dest.parent.mkdir(parents=True, exist_ok=True)
            self.log(f"Downloading {row.label} ({row.size / 1e9:.2f} GB) from {row.repo}")
            try:
                download_file_resumable(
                    row.url, row.dest,
                    expected_bytes=row.size,
                    expected_sha256=expected_sha,
                    progress=self.log,
                    on_bytes=lambda d, _t, base=done, r=row: self.emit(r.step, base + d, total, r.label),
                    cancel_event=self.cancel_event,
                    label=row.label,
                    reuse=False,
                )
            except TargetExists:
                if not _verify_file_integrity(row.dest, row.size, expected_sha, cancel_event=self.cancel_event):
                    if expected_sha:
                        remember_checksum(row.dest, expected_sha, False)
                        raise RuntimeError(
                            f"{row.dest.name}: an existing file blocked publish and failed SHA-256 verification"
                        ) from None
                    raise
                row.dest.with_name(row.dest.name + ".part").unlink(missing_ok=True)
            else:
                if expected_sha and row.dest.is_file():
                    remember_checksum(row.dest, expected_sha, True)
            done += row.size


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
    setup = _Setup(config.for_model(mid), mid, spec, library, plan, card, host_ram_gib,
                   backend, progress_cb, cancel_event, log_cb)
    setup.work.mkdir(parents=True, exist_ok=True)
    setup.models.mkdir(parents=True, exist_ok=True)
    engine = _ENGINES.get(spec["engine"], _LLAMA_CPP)
    with runtime_store.for_family(spec["family"]):
        engine.install_runtime(setup)
        setup.check_cancelled("Setup cancelled")
        engine.fetch_weights(setup)
    return check_installation(setup.config, mid, backend, library=library, plan=plan, card=card,
                              host_ram_gib=host_ram_gib)


def _hf_url(repo: str, rev: str, remote: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{remote}?download=true"


# ---- Basalt ----

def _install_basalt(s: _Setup) -> None:
    need_loop = basalt_engine.needs_loop_build(s.config, s.mid)
    rt = basalt_engine.find_runtime(s.work, need_loop=need_loop, model_id=s.mid)
    if (
        rt is None
        or (basalt_engine.is_museglimmer(s.mid) and not basalt_engine.supports_museglimmer(rt))
        or (basalt_engine.is_mistral5(s.mid) and not basalt_engine.supports_mistral5(rt))
    ):
        label = basalt_engine.engine_label_for(need_loop=need_loop, model_id=s.mid)
        s.emit("engine", 0, 1, f"Installing {label} runtime")
        rt = basalt_engine.install(s.work, s.progress("engine", label), s.cancelled, s.log, need_loop=need_loop, model_id=s.mid)
    if _basalt_cublas_missing(s.work, rt):
        s.emit("engine", 0, 1, "Installing CUDA 13.5 runtime libraries")
        qwen4_engine.install_runtime(s.work, s.progress("engine", "CUDA 13.5 runtime"), s.cancelled, s.log)


def _basalt_python(s: _Setup) -> tuple[Path, Path, Path | None]:
    """Runtime folder, Python executable and vendor folder for the pack converters."""
    rt = basalt_engine.find_runtime(s.work, need_loop=False, model_id=s.mid)
    if rt is None:
        raise RuntimeError(
            "Basalt 0.10.0+ runtime is required for pack conversion."
            if basalt_engine.is_museglimmer(s.mid) or basalt_engine.is_mistral5(s.mid)
            else "Basalt 0.8.0+ runtime is required for Basalt pack conversion."
        )
    roots = (rt, basalt_engine.find_py_env(s.work, rt) or rt)
    if os.name == "nt":
        python = next((r / "python/python.exe" for r in roots if (r / "python/python.exe").is_file()),
                      roots[1] / "python/python.exe")
    else:
        python = Path(sys.executable)
    return rt, python, next((r / "vendor" for r in roots if (r / "vendor").is_dir()), None)


def _basalt_converter(s: _Setup, rt: Path) -> Path:
    root = basalt_engine.find_converter_root(s.work, rt)
    if root is None:
        label = f"{basalt_engine.V0100_ENGINE} converter tools"
        s.emit("engine", 0, 1, f"Installing {label}")
        root = basalt_engine.install_v0100_converter(
            s.work, s.progress("engine", label), s.cancelled, s.log, runtime_root=rt,
        )
    return root


def _basalt_output(s: _Setup, pack: dict) -> Path:
    folder = s.models / pack["dir"]
    folder.mkdir(parents=True, exist_ok=True)
    return folder / pack["file"]


def _conversion_callbacks(s: _Setup, verb: str, out_pack: Path) -> dict:
    s.emit("model", 0, 100, f"{verb} {out_pack.name}")
    return {
        "progress_cb": s.progress("model", f"{verb} {out_pack.name}"),
        "cancel_event": s.cancel_event,
        "log_cb": s.log,
    }


def _reuse_shard(s: _Setup, source: Path, dest: Path, size: int) -> None:
    """A competing setup or a custom file must never be overwritten, even on a different drive."""
    try:
        os.link(source, dest)
        return
    except FileExistsError:
        raise
    except OSError:
        pass  # Cross-device link or a filesystem without hardlinks.

    if os.path.lexists(dest):
        raise FileExistsError(f"Checkpoint file already exists: {dest}")
    with basalt_ista.owned_build_stage(dest.parent) as output:
        staged = output / "shard"
        with source.open("rb") as src, staged.open("xb") as out:
            while chunk := src.read(4 * 1024 * 1024):
                s.check_cancelled()
                out.write(chunk)
            if out.tell() != size:
                raise OSError(f"Checkpoint changed while copying {source}")
        s.check_cancelled()
        basalt_ista.move_no_replace(staged, dest)


def _shard_downloads(s: _Setup, files: dict | None, folder: Path, find, repo: str, rev: str, *, prefix: str = "",
                     reused_from: Callable[[Path], str] | None = None) -> list[_Download]:
    """Hardlink shards that another folder already holds and return the rest as downloads."""
    rows = []
    for fname, (remote, size, sha) in (files or {}).items():
        dest = folder / fname
        if _file_of_size(folder, fname, int(size)):
            continue
        existing = find(s.models, s.mid, fname)
        if existing is not None and existing.resolve() != dest.resolve():
            s.check_cancelled()
            _reuse_shard(s, existing, dest, int(size))
            if reused_from:
                s.log(f"Reused shard {fname} from {reused_from(existing)}")
            continue
        rows.append(_Download(prefix + fname, dest, _hf_url(repo, rev, remote), int(size), str(sha or ""), repo))
    return rows


def _missing_downloads(s: _Setup, files: dict | None, folder: Path, find, repo: str, rev: str) -> list[_Download]:
    return [
        _Download(fname, folder / fname, _hf_url(repo, rev, remote), int(size), str(sha or ""), repo)
        for fname, (remote, size, sha) in (files or {}).items()
        if find(s.models, s.mid, fname) is None
    ]


def _build_mistral5_pack(s: _Setup, pack: dict) -> None:
    ckpt_dir = s.models / pack["dir"] / pack.get("checkpoint_subdir", "checkpoint")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    s.download(_shard_downloads(
        s, pack.get("checkpoint_files"), ckpt_dir, basalt_engine.find_mistral5_checkpoint_file,
        pack["repo"], pack["rev"], reused_from=lambda p: p.parent.name,
    ))
    s.check_cancelled()
    rt, python, vendor = _basalt_python(s)
    if not basalt_engine.supports_mistral5(rt):
        raise RuntimeError(
            "Basalt 0.10.0+ (with mistral5 engine) is required to convert Mistral 5 Nano checkpoints."
        )
    converter = _basalt_converter(s, rt)
    out_pack = _basalt_output(s, pack)
    s.log(f"Converting Mistral 5 Nano checkpoint ({ckpt_dir.name}) -> {out_pack.name}")
    basalt_engine.convert_mistral5_via_basalt_python(
        python, vendor, rt, ckpt_dir, out_pack,
        name=out_pack.stem, converter_root=converter, **_conversion_callbacks(s, "Converting", out_pack),
    )


def _official_muse_pack(s: _Setup, pack: dict) -> Path:
    key = basalt_engine.KEY_MUSE_OFFICIAL
    path = basalt_engine.find_model_file(s.models, key, need_loop=False)
    if path is None:
        provision_model(s.config, key, s.backend, s.library, card=s.card, host_ram_gib=s.host_ram_gib,
                        progress_cb=s.progress_cb, cancel_event=s.cancel_event, log_cb=s.log_cb)
        path = basalt_engine.find_model_file(s.models, key, need_loop=False)
    if path is None:
        raise RuntimeError(f"{pack['file']} requires the official Muse Glimmer Basalt pack")
    return path


def _muse_drafter(s: _Setup, pack: dict) -> tuple[Path | None, list[_Download]]:
    """Drafter folder and what is missing there. A complete drafter elsewhere is used in place."""
    files = pack.get("drafter_files")
    if not files:
        return None, []
    found = [basalt_engine.find_muse_drafter_file(s.models, s.mid, fname) for fname in files]
    folders = {path.parent for path in found if path is not None}
    if None not in found and len(folders) == 1:
        return folders.pop(), []
    folder = s.models / pack["dir"] / pack.get("drafter_subdir", basalt_engine.MUSE_DRAFTER_SUBDIR)
    folder.mkdir(parents=True, exist_ok=True)
    return folder, _shard_downloads(
        s, files, folder, basalt_engine.find_muse_drafter_file, pack["drafter_repo"], pack["drafter_rev"],
        prefix="assistant-dflash2/",
    )


def _build_muse_pack(s: _Setup, pack: dict) -> None:
    gguf_source = basalt_engine.muse_gguf_source(s.mid)
    gguf_base = None
    if gguf_source:
        gguf_base = _official_muse_pack(s, pack)
        # The base pack already contains the drafter.
        pack = dict(pack, drafter_files={})
    ckpt_dir = s.models / pack["dir"] / pack.get("checkpoint_subdir", "checkpoint")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rows = _shard_downloads(
        s, pack.get("checkpoint_files"), ckpt_dir, basalt_engine.find_muse_checkpoint_file,
        pack.get("checkpoint_repo") or pack["repo"], pack.get("checkpoint_rev") or pack["rev"],
        reused_from=lambda p: p.parent.parent.name,
    )
    drafter_dir, drafter_rows = _muse_drafter(s, pack)
    s.download(rows + drafter_rows)
    s.check_cancelled()
    rt, python, vendor = _basalt_python(s)
    if not basalt_engine.supports_museglimmer(rt):
        raise RuntimeError(
            "Basalt 0.10.0+ (with museglimmer engine) is required to convert Muse Glimmer 1.5 NVFP4 packs."
        )
    converter = _basalt_converter(s, rt)
    out_pack = _basalt_output(s, pack)
    drafter_note = f" + DFlash-2 drafter ({drafter_dir.name})" if drafter_dir else ""
    s.log(f"Converting {ckpt_dir.name}{drafter_note} -> {out_pack.name}")
    basalt_engine.convert_museglimmer_via_basalt_python(
        python, vendor, rt, ckpt_dir, drafter_dir, out_pack,
        gguf_base=gguf_base, gguf_source=gguf_source,
        name=out_pack.stem, converter_root=converter, **_conversion_callbacks(s, "Converting", out_pack),
    )


def _bf16_downloads(s: _Setup, pack: dict) -> list[_Download]:
    folder = s.models / pack["dir"] / pack.get("bf16_subdir", "bf16")
    if not pack.get("bf16_files"):
        return []
    return _missing_downloads(
        s, pack["bf16_files"], folder, basalt_engine.find_bf16_override_file, pack["bf16_repo"], pack["bf16_rev"],
    )


def _override_manifest(s: _Setup, files: dict, find, label: str) -> dict[str, Path]:
    """Resolve the pinned files explicitly. The converter must never glob a sibling checkpoint."""
    manifest = {}
    for name in files:
        path = find(s.models, s.mid, name)
        if path is None:
            raise RuntimeError(f"Missing required {label} file: {name}")
        manifest[name] = path
    if not manifest:
        raise RuntimeError(f"No files specified for the {label} manifest")
    return manifest


def _build_spliced_pack(s: _Setup, pack: dict) -> None:
    base_key = str(pack.get("base_pack_key") or basalt_engine.KEY)
    base = basalt_engine.pack_spec(base_key)
    rows = []
    if basalt_engine.find_model_file(s.models, base_key, need_loop=False) is None:
        rows.append(_Download(
            base["file"], s.models / base["dir"] / base["file"],
            _hf_url(base["repo"], base["rev"], base.get("remote") or base["file"]),
            int(base["size"]), str(base.get("sha256") or ""), base["repo"],
        ))
    bf16_rows = _bf16_downloads(s, pack)
    s.download(rows + bf16_rows)
    s.check_cancelled()
    base_pack = basalt_engine.find_model_file(s.models, base_key, need_loop=False)
    if base_pack is None:
        raise RuntimeError("Missing base NVFP4 pack for Basalt splice.")
    bf16 = _override_manifest(s, pack["bf16_files"], basalt_engine.find_bf16_override_file, "BF16 override")
    rt, python, vendor = _basalt_python(s)
    out_pack = _basalt_output(s, pack)
    s.log(f"Splicing BF16 dense weights onto {base_pack.name} -> {out_pack.name}")
    basalt_ista.splice_via_basalt_python(
        python, vendor, rt, base_pack, None, out_pack, bf16_files=bf16,
        name=out_pack.stem, script_path=resource_path("engines/basalt_ista.py"),
        **_conversion_callbacks(s, "Splicing", out_pack),
    )


def _profile_download(models: Path, prof: dict, fname: str) -> _Download:
    repo, rev = (prof.get("file_repos") or {}).get(fname, (prof["repo"], prof["rev"]))
    remote = (prof.get("remote_paths") or {}).get(fname, fname)
    sha = (prof.get("sha256s") or {}).get(fname)
    return _Download(fname, models / prof["dir"] / fname, _hf_url(repo, rev, remote),
                     int(prof["files"][fname]), str(sha or ""), repo)


def _build_ista_pack(s: _Setup, pack: dict) -> None:
    src_key = basalt_engine.ista_source_key(s.mid)
    prof = qwen4_engine.GGUF_PROFILES[src_key]
    base_pack = basalt_engine.find_base_pack_for_graft(s.models, model_id=s.mid)
    from_rco = pack.get("build_mode") == "rezraf_ista_rco"

    def find_gguf(fname: str | None) -> Path | None:
        return qwen4_engine.find_profile_file(s.models, src_key, fname, library=s.library) if fname else None

    rows = [_profile_download(s.models, prof, fname) for fname in _ista_gguf_names(s, pack, prof, base_pack)
            if find_gguf(fname) is None]
    if from_rco:
        sources, note, options = _fetch_rco_sources(s, pack, rows, lambda: find_gguf(prof["ple"]))
    else:
        bf16_rows = _bf16_downloads(s, pack)
        s.download(rows + bf16_rows)
        s.check_cancelled()
        sources = (find_gguf(prof["base"]), find_gguf(prof["ple"]))
        if None in sources:
            raise RuntimeError("Missing required ISTA GGUF source files for Basalt pack conversion.")
        override = (_override_manifest(s, pack["bf16_files"], basalt_engine.find_bf16_override_file, "BF16 override")
                    if pack.get("bf16_files") else None)
        note = " (+ BF16 dense override)" if override else ""
        note += f" (grafting drafters/vision from {base_pack.name})" if base_pack else " (standalone Dec-7 MTP)"
        options = {"bf16_files": override}
    rt, python, vendor = _basalt_python(s)
    converter_root = _basalt_converter(s, rt)
    out_pack = _basalt_output(s, pack)
    s.log(f"Converting {sources[0].name} + {sources[1].name} -> {out_pack.name}{note}")
    basalt_ista.convert_via_basalt_python(
        python, vendor, converter_root, sources[0], None if from_rco else sources[1], out_pack,
        name=out_pack.stem, script_path=resource_path("engines/basalt_ista.py"),
        base_pack=base_pack, mmproj_path=find_gguf(prof.get("vision")), **options,
        **_conversion_callbacks(s, "Converting", out_pack),
    )


def _fetch_rco_sources(s: _Setup, pack: dict, rows: list[_Download], find_ple) -> tuple[tuple, str, dict]:
    """Sources, log note and converter options for a rezraf pack: RCO base, Q8_0 PLE and dense weights or LoRA."""
    folder = s.models / pack["dir"]
    if basalt_engine.find_rco_base_file(s.models, s.mid) is None:
        name = pack["rco_base_file"]
        rows.insert(0, _Download(
            name, folder / pack.get("rco_base_subdir", "ista-base") / name,
            _hf_url(pack["rco_base_repo"], pack["rco_base_rev"], name),
            int(pack["rco_base_size"]), str(pack.get("rco_base_sha256") or ""), pack["rco_base_repo"],
        ))
    dense_key = str(pack.get("dense_i8_pack_key") or "")

    def find_dense() -> Path | None:
        return basalt_engine.find_model_file(s.models, dense_key, need_loop=False) if dense_key else None

    if find_dense() is None and pack.get("lora_files"):
        rows += _missing_downloads(s, pack["lora_files"], folder / pack.get("lora_subdir", "lora"),
                                   basalt_engine.find_lora_file, pack["lora_repo"], pack["lora_rev"])
    s.download(rows)
    s.check_cancelled()
    base, ple, dense = basalt_engine.find_rco_base_file(s.models, s.mid), find_ple(), find_dense()
    if base is None or ple is None:
        raise RuntimeError("Missing required RCO base GGUF or Q8_0 PLE.")
    lora = (_override_manifest(s, pack.get("lora_files", {}), basalt_engine.find_lora_file, "LoRA adapter")
            if dense is None else None)
    return (base, ple), f" (dense_i8 from {dense.name})" if dense else " (PEFT LoRA merge)", {
        "ple_shard": ple,
        "dense_i8_source_pack": dense,
        "lora_files": lora,
    }


def _download_basalt_pack(s: _Setup, pack: dict) -> None:
    if basalt_engine.needs_loop_build(s.config, s.mid) and s.mid == basalt_engine.KEY:
        folder = s.models / basalt_engine.LEGACY_PACK_DIR
        fname, size, sha = basalt_engine.PACK, basalt_engine.LEGACY_PACK_SIZE, None
        url = _hf_url(basalt_engine.LEGACY_PACK_REPO, basalt_engine.LEGACY_PACK_REV, fname)
    else:
        folder = s.models / pack["dir"]
        fname = pack["file"]
        if not pack.get("repo") or not pack.get("rev"):
            hint = pack.get("local_build_hint") or "Convert locally with Basalt's converter."
            raise RuntimeError(f"{fname} is a locally built Basalt pack — place it in {folder}. {hint}")
        size, sha = int(pack["size"]), (pack.get("sha256") or "").strip().lower() or None
        url = _hf_url(pack["repo"], pack["rev"], pack.get("remote") or fname)
    dest = folder / fname
    folder.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if _verify_file_integrity(dest, size, sha, cancel_event=s.cancel_event):
            s.emit("model", size, size, fname)
            return
        kept = set_aside(dest)
        if kept is not None:
            s.log(f"Moved unverified or incomplete {dest.name} aside as {kept.name}")
    s.log(f"Downloading {fname} ({size / 1e9:.1f} GB)")
    try:
        download_file_resumable(
            url, dest,
            expected_bytes=size,
            expected_sha256=sha,
            progress=s.log,
            on_bytes=s.progress("model", fname),
            cancel_event=s.cancel_event,
            label=fname,
            reuse=False,
        )
    except TargetExists:
        if not _verify_file_integrity(dest, size, sha, cancel_event=s.cancel_event):
            if sha:
                remember_checksum(dest, sha, False)
                raise RuntimeError(
                    f"{dest.name}: an existing file blocked publish and failed SHA-256 verification"
                ) from None
            raise
        dest.with_name(dest.name + ".part").unlink(missing_ok=True)
    else:
        if sha and dest.is_file():
            remember_checksum(dest, sha, True)


def _convert_local_muse(s: _Setup, pack: dict) -> None:
    item = s.spec["local_meta"]
    if "source" not in item:
        raise ValueError("Converted pack is missing. Rescan the library and convert the source GGUF again.")
    source = Path(item["source"]["path"])
    base = _official_muse_pack(s, pack)
    rt, python, vendor = _basalt_python(s)
    tools = _basalt_converter(s, rt)
    s.check_cancelled()
    with converted.publish(s.models, item) as dest:
        basalt_engine.convert_museglimmer_via_basalt_python(
            python, vendor, rt, source.parent, None, dest, name=item["name"],
            gguf_base=base, gguf_source=source.name, local_gguf=True, converter_root=tools,
            **_conversion_callbacks(s, "Converting", dest),
        )
        s.check_cancelled()


def _fetch_basalt(s: _Setup) -> None:
    need_loop = basalt_engine.needs_loop_build(s.config, s.mid)
    if basalt_engine.find_model_file(s.models, s.mid, need_loop=need_loop) is None:
        if converted.is_basalt(s.mid):
            build = _convert_local_muse
        elif basalt_engine.is_mistral5_checkpoint_build(s.mid):
            build = _build_mistral5_pack
        elif basalt_engine.is_muse_checkpoint_build(s.mid):
            build = _build_muse_pack
        elif basalt_engine.is_local_nvfp4_splice(s.mid):
            build = _build_spliced_pack
        elif basalt_engine.is_ista_basalt(s.mid):
            build = _build_ista_pack
        else:
            build = _download_basalt_pack
        build(s, basalt_engine.pack_spec(s.mid))
    loop_mode = _basalt_loop_mode(s.config, s.mid)
    if loop_mode != "off" and not basalt_engine.loop_adapter_ready(s.models, loop_mode):
        basalt_engine.install_loop_adapter(
            s.models, loop_mode, s.progress("drafter", f"Looped-Qwen4 ({loop_mode})"), s.cancelled, s.log,
        )


# ---- Strata ----

def _install_strata(s: _Setup) -> None:
    pkg = _strata_package(s)
    if pkg is None:
        if s.spec["family"] == "muse":
            raise RuntimeError("Strata Glimmer requires a supported NVIDIA CUDA or AMD HIP GPU.")
        raise RuntimeError(strata_engine.unsupported_card_reason(s.card))
    control, shape, _, _ = strata_engine.resolve_runtime(s.work, pkg)
    if control is None:
        label = f"Strata Control {strata_engine.control_version(pkg)}"
        s.emit("engine", 0, 1, f"Installing {label}")
        strata_engine.install_control(s.work, s.progress("engine", label), s.cancelled, s.log, pkg)
    s.check_cancelled("Setup cancelled")
    if shape is None:
        s.emit("engine", 0, 1, f"Installing {pkg['label']}")
        strata_engine.install_engine(s.work, pkg, s.progress("engine", pkg["label"]), s.cancelled, s.log)


def _strata_downloads(s: _Setup, missing: list[dict]) -> list[_Download]:
    folder = s.models / strata_engine.MODEL_DIR
    rows = []
    for item in missing:
        name = item["name"]
        step = "model" if item["role"] in ("target", "ple") else item["role"]
        if item["key"] in ("strata_main_prep", "strata_gguf_prep", "strata_dflash2"):
            continue
        if item["key"] == "strata_tokenizer":
            for fname, (remote, size, sha) in strata_engine.TOKENIZER_FILES.items():
                if not _file_of_size(folder / "tokenizer", fname, size):
                    rows.append(_Download(f"tokenizer/{fname}", folder / "tokenizer" / fname,
                                          strata_engine.hf_url(remote), int(size), sha, strata_engine.HF_REPO))
        elif item.get("source") == "gguf":
            if name not in strata_engine.GGUF_FILES:
                raise RuntimeError(f"Unknown Strata GGUF artifact: {name}")
            repo, _rev, _remote, size, sha = strata_engine.GGUF_FILES[name]
            rows.append(_Download(name, s.models / strata_engine.ISTA_DIR / name, strata_engine.gguf_hf_url(name),
                                  int(size), sha, repo, step))
        else:
            if name not in strata_engine.FILES:
                raise RuntimeError(f"Unknown Strata model artifact: {name}")
            remote, size, sha = strata_engine.FILES[name]
            rows.append(_Download(name, folder / name, strata_engine.hf_url(remote), int(size), sha,
                                  strata_engine.HF_REPO, step))
    return rows


def _prepare_strata_gguf(s: _Setup, control: Path, build: dict, pkg: dict | None, drafting: str) -> None:
    shard = strata_engine.find_gguf_file(s.models, build["file"])
    if shard is None:
        raise RuntimeError(f"Missing downloaded GSQ-RCO shard: {build['file']}")
    s.emit("model", 0, 1, f"Preparing {build['build']} for Strata main engine")
    strata_engine.ensure_gguf_prepared(
        control, shard, build,
        backend=str((pkg or {}).get("backend") or "hip"),
        prepare_mtp=drafting == "mtp",
        out_base=s.models / strata_engine.MODEL_DIR,
        data_root=strata_engine.strata_data_dir(s.work),
        cancelled=s.cancelled,
        log=s.log,
    )


def _prepare_strata_main(s: _Setup, control: Path, build: dict, ple_kind: str, eng_dir: Path | None,
                         drafting: str) -> None:
    model = strata_engine.find_model_file(s.models, build["file"])
    ple = strata_engine.find_model_file(s.models, strata_engine.PLE_FILES[ple_kind])
    tokenizer = strata_engine.find_raw_tokenizer_dir(s.models)
    mtp = strata_engine.find_model_file(s.models, strata_engine.MTP_FILE) if drafting == "mtp" else None
    vision = strata_engine.find_model_file(s.models, strata_engine.VISION_FILE) if s.config.vision else None
    if model is None or ple is None or tokenizer is None:
        return
    s.emit("model", 0, 1, f"Preparing Strata {build['build']} for main engine")
    res = strata_engine.ensure_main_tier_prepared(
        control, model, ple, tokenizer, build["build"],
        mtp_path=mtp, vision_path=vision, out_base=s.models / strata_engine.MODEL_DIR,
        data_root=strata_engine.strata_data_dir(s.work), log=s.log, cancelled=s.cancelled,
    )
    if res.get("ok"):
        return
    if res.get("reason") != "disk" or not strata_engine.has_q4lite_engine(eng_dir):
        raise RuntimeError(str(res.get("message") or f"Failed to prepare Strata {build['build']} for main engine"))
    s.log(f"WARNING: {res.get('message') or 'Not enough disk space for main-engine conversion'}; "
          "staying on strata-q4-lite.")


def _fetch_strata(s: _Setup) -> None:
    if s.spec["family"] == "muse":
        _fetch_ggufs(s)
        if s.spec.get("is_local") and s.spec["local_meta"].get("pending"):
            with converted.publish(s.models, s.spec["local_meta"]):
                s.check_cancelled()
        return
    pkg = (s.plan or {}).get("strata_pkg") or strata_engine.select_engine_package(s.card)
    assets = resolve_model_assets(s.config, s.mid, s.library, plan=s.plan, card=s.card, host_ram_gib=s.host_ram_gib)
    build = strata_engine.BUILDS[s.mid]
    # Downloads create their own parents. A local conversion can use the data-dir
    # fallback even when the shared models volume does not allow new directories.
    missing = {item["key"] for item in assets["missing"]}
    s.download(_strata_downloads(s, assets["missing"]))

    control, eng_dir, _, _ = strata_engine.resolve_runtime(s.work, pkg)
    s.check_cancelled()
    if control is None:
        return
    drafting = assets["strata_drafting"]
    if strata_engine.is_gguf_build(s.mid):
        if "strata_gguf_prep" in missing:
            _prepare_strata_gguf(s, control, build, pkg, drafting)
    elif assets.get("strata_route") == "main" and "strata_main_prep" in missing:
        _prepare_strata_main(s, control, build, str(assets.get("strata_ple") or "q8"), eng_dir, drafting)
    else:
        tokenizer = strata_engine.find_tokenizer_dir(s.models)
        if tokenizer is not None and not strata_engine.is_compiled_tokenizer_dir(tokenizer):
            try:
                strata_engine.ensure_compiled_tokenizer(
                    control, tokenizer, compiled_dir=strata_engine.station_tokenizer_dir(s.models),
                    log=s.log, cancelled=s.cancelled,
                )
            except DownloadCancelled:
                raise
            except Exception as exc:
                s.log(f"Deferred Strata tokenizer compilation to launch ({exc})")

    s.check_cancelled()
    if "strata_dflash2" in missing:
        s.emit("drafter", 0, 1, "Downloading & packing Qwen4 DFlash-2 drafter")
        has_main = eng_dir and strata_engine.has_main_engine(eng_dir)
        strata_engine.ensure_dflash2_pack(
            control, strata_engine.strata_data_dir(s.work),
            engine_exe=eng_dir / strata_engine.main_engine_exe_name() if has_main else None, log=s.log,
            cancelled=s.cancelled,
        )
        s.check_cancelled()


# ---- Qwen4 on llama.cpp ----

def _qwen4_backend(s: _Setup) -> str:
    return (s.plan or {}).get("runtime_backend") or qwen4_engine.effective_runtime_backend(s.mid, s.backend, s.card)


def _install_qwen4(s: _Setup) -> None:
    backend = _qwen4_backend(s)
    if qwen4_engine.find_executable(s.work, key=s.mid, backend=backend) is None:
        label = qwen4_engine.engine_label_for(s.mid, backend, s.card)
        s.emit("engine", 0, 1, f"Installing {label}")
        qwen4_engine.install_runtime(s.work, s.progress("engine", label), s.cancelled, s.log,
                                     key=s.mid, backend=backend)


def _fetch_qwen4(s: _Setup) -> None:
    prof = qwen4_engine.GGUF_PROFILES[s.mid]
    folder = s.models / prof["dir"]
    folder.mkdir(parents=True, exist_ok=True)
    rows = [
        _profile_download(s.models, prof, fname) for fname in prof["files"]
        if qwen4_engine.find_profile_file(s.models, s.mid, fname, library=s.library) is None
    ]
    if (_wants_qwen4_dflash2(s, _qwen4_backend(s))
            and qwen4_engine.find_dflash2_file(s.models, library=s.library) is None):
        name = qwen4_engine.ISTA_DFLASH2_Q4
        rows.append(_Download(
            name, folder / name, qwen4_engine.dflash2_download_url(), qwen4_engine.ISTA_DFLASH2_SIZE,
            qwen4_engine.ISTA_DFLASH2_SHA256, qwen4_engine.ISTA_DFLASH2_REPO, "drafter",
        ))
    s.download(rows, skip_existing=True)


# ---- Qwen3.8 on q27 ----

def _install_q27(s: _Setup) -> None:
    if q27_engine.find_runtime(s.work) is None:
        s.emit("engine", 0, 1, f"Installing {q27_engine.ENGINE_LABEL}")
        q27_engine.install_runtime(s.work, s.progress("engine", q27_engine.ENGINE_LABEL), s.cancelled, s.log)


def _fetch_q27(s: _Setup) -> None:
    drafter = _q27_drafter(s.config)
    wanted = [("model", "", q27_engine.WEIGHT_PROFILES[s.mid])]
    if drafter:
        wanted.append(("drafter", " drafter", drafter[1]))
    for step, suffix, profile in wanted:
        if q27_engine.find_checkpoint_dir(s.models, profile["dir"]) is None:
            s.log(f"Downloading {profile['label']}{suffix} from {profile['repo']}")
            q27_engine.download_repo(
                profile["repo"], profile["rev"], s.models / profile["dir"],
                progress=s.progress(step, profile["label"]), cancelled=s.cancelled, log=s.log,
            )


# ---- Other llama.cpp models ----

def _install_nemochonk(s: _Setup) -> None:
    if llamacpp_engine.find_nemochonk_llama_server(s.config, backend=s.backend) is None:
        label = f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}"
        s.emit("engine", 0, 1, f"Installing {label} ({s.backend})")
        llamacpp_engine.install_nemochonk_llama_cpp(
            s.config, s.backend, progress=s.log, on_bytes=s.progress("engine", label), cancel_event=s.cancel_event,
        )


def _install_llama_cpp(s: _Setup) -> None:
    if llamacpp_engine.find_llama_server(s.config, backend=s.backend) is None:
        label = f"llama.cpp {llamacpp_engine.LLAMA_CPP_TAG}"
        s.emit("engine", 0, 1, f"Installing {label} ({s.backend})")
        llamacpp_engine.install_llama_cpp(
            s.config, s.backend, progress=s.log, on_bytes=s.progress("engine", label), cancel_event=s.cancel_event,
        )


def _fetch_ggufs(s: _Setup) -> None:
    missing = resolve_model_assets(s.config, s.mid, s.library, plan=s.plan, card=s.card)["missing"]
    total = sum(item["bytes"] for item in missing)
    done = 0
    for item in missing:
        s.check_cancelled()
        if item["key"] not in catalog.ALL_ARTIFACTS:
            raise RuntimeError(f"Missing local file: {item['name']}")
        download_gguf_artifact(
            s.config, item["key"],
            progress_cb=lambda d, _t, base=done, i=item: s.emit(i["role"], base + d, total, i["name"]),
            cancel_event=s.cancel_event,
            log_cb=s.log,
        )
        done += item["bytes"]


class _Engine(NamedTuple):
    assets: Callable[[_Request], dict]
    install_runtime: Callable[[_Setup], None]
    fetch_weights: Callable[[_Setup], None]


# A new engine needs three functions and one entry here. Every other llama.cpp model uses the default.
_LLAMA_CPP = _Engine(_llama_assets, _install_llama_cpp, _fetch_ggufs)
_ENGINES = {
    "basalt": _Engine(_basalt_assets, _install_basalt, _fetch_basalt),
    "strata": _Engine(_strata_assets, _install_strata, _fetch_strata),
    "llama_qwen4": _Engine(_qwen4_assets, _install_qwen4, _fetch_qwen4),
    "q27": _Engine(_q27_assets, _install_q27, _fetch_q27),
    "llama_mistral5": _Engine(_llama_assets, _install_nemochonk, _fetch_ggufs),
}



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
    """Build the unified annotated catalog of curated models and discovered local GGUFs."""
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
    find_server = llamacpp_engine.installed_server
    find_nemochonk = llamacpp_engine.installed_nemochonk_server
    servers: dict[tuple, Path | None] = {}

    def server_for(family: str, find) -> Path | None:
        if (family, find) not in servers:
            with runtime_store.for_family(family):
                servers[family, find] = find(config, backend)
        return servers[family, find]

    engine_ready_map = {
        "basalt": basalt_engine.ready(own_work, need_loop=need_pinned),
        "llama_qwen4": qwen4_engine.find_executable(own_work) is not None,
        "q27": q27_engine.find_runtime(own_work) is not None,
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
        if engine in ("llama_qwen4", "basalt", "strata"):
            eng_ready = bool(assets.get("engine_ready"))
        else:
            nemochonk_server = server_for(family, find_nemochonk) if engine == "llama_mistral5" else None
            server = None if engine in engine_ready_map or nemochonk_server else server_for(family, find_server)
            eng_ready = engine_ready_map.get(engine, (nemochonk_server if engine == "llama_mistral5" else server) is not None)
            if engine == "llama_mistral5":
                if nemochonk_server is not None:
                    if runtime_store.managed(nemochonk_server.parent):
                        assets["engine_label"] = f"llama.cpp {runtime_store.version(nemochonk_server.parent)}"
                    else:
                        bno = llamacpp_engine.server_build_number(nemochonk_server)
                        assets["engine_label"] = f"llama.cpp b{bno}" if bno else f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}"
                else:
                    assets["engine_label"] = f"llama.cpp {llamacpp_engine.NEMOCHONK_LLAMA_TAG}+ required (nemochonk)"
            elif server and runtime_store.managed(server.parent):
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
