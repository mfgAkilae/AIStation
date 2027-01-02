"""llama.cpp b13895 binary discovery, SHA-256 verified install, KV probe, and command builders
for Gemma 4, Inkling 2 Mini, and arbitrary local GGUF models.

Reuses sibling GemmaStation / InklingStation b13895 binaries automatically when pinned commit matches.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from . import runtime_store

from ..config import (
    Config,
    canonical_template_path,
    discover_sibling_assets,
    linux_ld_library_path,
)
from .runtime_download import (
    DownloadCancelled,
    download_file_resumable,
    extract_archive,
    file_sha256,
    replace_dir_with_retry,
)

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_DEVICE_LINE = re.compile(r"^\s*([A-Za-z0-9_.-]+):\s*(.+?)\s*(?:\([^)]*\))?\s*$")

LLAMA_CPP_TAG = "b13895"
LLAMA_CPP_ROCM_VERSION = "10.0"
LLAMA_CPP_WIN_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip"
LLAMA_CPP_LINUX_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-vulkan-x64.tar.gz"
LLAMA_CPP_WIN_ROCM_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-rocm-{LLAMA_CPP_ROCM_VERSION}-x64.zip"
# Upstream stopped publishing Ubuntu ROCm builds after this tag (ggml-org/llama.cpp#35140).
LLAMA_CPP_LINUX_ROCM_TAG = "b13468"
LLAMA_CPP_LINUX_ROCM_ASSET = f"llama-{LLAMA_CPP_LINUX_ROCM_TAG}-bin-ubuntu-rocm-{LLAMA_CPP_ROCM_VERSION}-x64.tar.gz"
LLAMA_CPP_WIN_CUDA_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDART_ASSET = "cudart-llama-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDA_NVFP4_ASSET = f"llama-{LLAMA_CPP_TAG}-nvfp4kv-win-x64.zip"
LLAMA_CPP_WIN_CUDA_NVFP4_URL = (
    f"https://github.com/mfgAkilae/AIStation/releases/download/runtime-llama-{LLAMA_CPP_TAG}-nvfp4kv/{LLAMA_CPP_WIN_CUDA_NVFP4_ASSET}"
)
LLAMA_CPP_WIN_CUDA_NVFP4_COMMIT = "30f7272"
LLAMA_CPP_LINUX_CUDA_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"
LLAMA_CPP_LINUX_CUDART_ASSET = f"cudart-llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"

# Mistral 5 Nano (NemoChonk) requires llama.cpp >= b13500 (PR #35028 arch + PR #35052 MTP + PR #35206 rollback).
NEMOCHONK_MIN_BUILD = 13500
NEMOCHONK_LLAMA_TAG = LLAMA_CPP_TAG
NEMOCHONK_MOE_BLOCKS: tuple[int, ...] = (
    3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19,
    20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37,
)

ENGINE_SHA256: dict[str, str] = {
    LLAMA_CPP_WIN_CUDA_NVFP4_ASSET: "702323c20422784af0984508d9f0c92e299700cc36c64f90f48569da64221cf9",
    LLAMA_CPP_WIN_CUDA_ASSET: "d7f0e7cc6ebbee954d2a462456db11ee3b10fc76f24bcf3e6bdd1ce38b1a6471",
    LLAMA_CPP_WIN_CUDART_ASSET: "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    LLAMA_CPP_WIN_VULKAN_ASSET: "6ac73346eb5f5f1b561ea5e15e33f1db6199ea00d85c093d8ba399024a752c40",
    LLAMA_CPP_WIN_ROCM_ASSET: "28a970e9015b58dd2c2c321f6a7a0be6e82fce8b6c92a2356cfe9a140774c24e",
    LLAMA_CPP_LINUX_CUDA_ASSET: "171ac43e19ceab110e8cd6832dc53b8981da0251be625b6d07327f900a77951b",
    LLAMA_CPP_LINUX_CUDART_ASSET: "073d90869d39999687a02fc0ceff202ccab456cb28cc6970966a2de27c6ed191",
    LLAMA_CPP_LINUX_VULKAN_ASSET: "f17b1e82308365ed0a097a7737816b80e0fde820843edd4412f9ae25b11dee75",
    LLAMA_CPP_LINUX_ROCM_ASSET: "edc8af6129f54553980025ff7c65c05a00298c6328b9cc5c8d794b13c5f66dda",
}

# Only RDNA 2 mid-range (gfx1031 / gfx1032) needs HSA_OVERRIDE_GFX_VERSION=10.3.0 on Linux ROCm.
# Applying it globally corrupts RDNA 4 (gfx1200/gfx1201, RX 9060/9070), RDNA 3 (gfx11xx), and gfx1030.
_ROCM_GFX1030_OVERRIDE_RE = re.compile(r"\b(?:rx\s*6[67][05]0|pro\s*w6600|w6600|gfx103[12])\b", re.I)

STOCK_KV = {"nvfp4": "q4_0", "f8_e4m3": "q8_0"}
SPLIT_FIT_TARGET_MIB = 768

_version_cache: dict[tuple[str, int, int], str] = {}
_kv_support_cache: dict[tuple[str, int, str, str], bool] = {}
_engine_cache: dict[tuple[str, str, str], tuple[float, Path]] = {}


def pinned_tag(backend: str) -> str:
    return LLAMA_CPP_LINUX_ROCM_TAG if backend == "rocm" and os.name != "nt" else LLAMA_CPP_TAG


def earlier_builds(folder: Path, suffix: str) -> list[Path]:
    """Our older `b<number><suffix>` installs, newest first. They keep working until the user updates."""
    try:
        found = [(int(m[1]), p) for p in folder.iterdir()
                 if (m := re.fullmatch(r"(?:llama-)?b(\d+)" + re.escape(suffix), p.name))]
    except OSError:
        return []
    return [p for _, p in sorted(found, reverse=True)]


def release_assets(backend: str, tag: str | None = None, *, prefer_nvfp4_kv: bool = True) -> list[tuple[str, str]]:
    tag = tag or pinned_tag(backend)
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
    if backend == "cuda":
        if os.name == "nt" and prefer_nvfp4_kv and tag == LLAMA_CPP_TAG:
            return [
                (LLAMA_CPP_WIN_CUDA_NVFP4_URL, LLAMA_CPP_WIN_CUDA_NVFP4_ASSET),
                (f"{base}/{LLAMA_CPP_WIN_CUDART_ASSET}", LLAMA_CPP_WIN_CUDART_ASSET),
            ]
        assets = (
            [f"llama-{tag}-bin-win-cuda-13.5-x64.zip", LLAMA_CPP_WIN_CUDART_ASSET]
            if os.name == "nt"
            else [f"llama-{tag}-bin-ubuntu-cuda-13.5-x64.tar.gz", f"cudart-llama-{tag}-bin-ubuntu-cuda-13.5-x64.tar.gz"]
        )
    elif backend == "rocm":
        if tag == pinned_tag(backend):
            assets = [LLAMA_CPP_WIN_ROCM_ASSET if os.name == "nt" else LLAMA_CPP_LINUX_ROCM_ASSET]
        else:
            assets = [
                f"llama-{tag}-bin-{'win' if os.name == 'nt' else 'ubuntu'}-rocm-{LLAMA_CPP_ROCM_VERSION}-x64."
                f"{'zip' if os.name == 'nt' else 'tar.gz'}"
            ]
    else:
        assets = [
            f"llama-{tag}-bin-{'win' if os.name == 'nt' else 'ubuntu'}-vulkan-x64."
            f"{'zip' if os.name == 'nt' else 'tar.gz'}"
        ]
    return [(f"{base}/{name}", name) for name in assets]


def backend_bin_dir(config: Config, backend: str, tag: str | None = None) -> Path:
    return config.resolved_bin_dir() / f"{tag or pinned_tag(backend)}-{backend}"


def server_build_number(server: Path | None) -> int:
    """Extract numeric llama.cpp build number from binary `--version` or its managed/tag parent folder."""
    if server is None:
        return 0
    for part in (server.parent.name, server.parent.parent.name):
        m = re.match(r"^b(\d+)\b", part, re.I)
        if m:
            return int(m.group(1))
    ver = llama_server_version(server)
    if ver:
        m = re.search(r"\bbuild\s+(\d+)\b", ver, re.I) or re.match(r"^b?(\d+)\b", ver, re.I)
        if m:
            return int(m.group(1))
    return 0


def server_supports_nemochonk(server: Path | None) -> bool:
    """True when `server` is llama.cpp >= b13500 (Mistral 5 Nano / NemoChonk architecture & MTP)."""
    return server_build_number(server) >= NEMOCHONK_MIN_BUILD


def find_nemochonk_llama_server(config: Config, backend: str = "vulkan") -> Path | None:
    """Locate a NemoChonk-capable llama-server (>= b13500): explicit -> managed -> bin/b13525-<be> -> PATH."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if config.llama_server_bin:
        p = Path(config.llama_server_bin)
        return p if p.is_file() else None
    managed = runtime_store.llama_server(config.resolved_work_dir(), backend)
    if managed and server_supports_nemochonk(managed):
        return managed
    sub = f"{NEMOCHONK_LLAMA_TAG}-{backend}"
    own = backend_bin_dir(config, backend, tag=NEMOCHONK_LLAMA_TAG)
    folders = [own, *(root / sub for root in discover_sibling_assets()["llama_bin_roots"])]
    for folder in folders:
        if not folder.is_dir():
            continue
        for candidate in [folder / exe, *folder.rglob(exe)]:
            if candidate.is_file():
                if backend == "cuda" and not _cuda_runtime_present(candidate):
                    continue
                if backend == "rocm" and not _rocm_runtime_present(candidate):
                    continue
                return candidate
    fallback = find_llama_server(config, backend=backend)
    if fallback is not None and server_supports_nemochonk(fallback):
        return fallback
    return None


def installed_nemochonk_server(config: Config, backend: str) -> Path | None:
    if config.mock:
        return None
    return find_nemochonk_llama_server(config, backend=backend)


def install_nemochonk_llama_cpp(
    config: Config,
    backend: str = "vulkan",
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Install SHA-256 verified llama.cpp b13525+ required for Mistral 5 Nano (NemoChonk) GGUFs."""
    existing = find_nemochonk_llama_server(config, backend=backend)
    if existing is not None:
        if progress:
            progress(f"llama-server ({NEMOCHONK_LLAMA_TAG}, {backend}) already present: {existing}")
        return existing

    if backend == "rocm" and os.name != "nt":
        raise RuntimeError("Mistral 5 Nano needs llama.cpp b13500 or newer, but upstream no longer publishes "
                           "Linux ROCm builds. Choose the Vulkan backend.")
    if NEMOCHONK_LLAMA_TAG == LLAMA_CPP_TAG:
        return install_llama_cpp(
            config,
            backend=backend,
            progress=progress,
            on_bytes=on_bytes,
            cancel_event=cancel_event,
            min_build=NEMOCHONK_MIN_BUILD,
        )
    assets = release_assets(backend, NEMOCHONK_LLAMA_TAG, prefer_nvfp4_kv=False)
    bin_dir = config.resolved_bin_dir()
    target_dir = backend_bin_dir(config, backend, tag=NEMOCHONK_LLAMA_TAG)
    staging = target_dir.with_name(target_dir.name + ".partial")
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"

    try:
        shutil.rmtree(staging, ignore_errors=True)
        for url, asset in assets:
            archive = bin_dir / asset
            expected = ENGINE_SHA256.get(asset)
            if expected and archive.is_file() and file_sha256(archive, cancel_event=cancel_event) != expected:
                archive.unlink()
            if progress:
                progress(f"=== Downloading llama.cpp {NEMOCHONK_LLAMA_TAG} ({asset})")
            download_file_resumable(
                url, archive, progress=progress, on_bytes=on_bytes, cancel_event=cancel_event,
                label=asset, expected_sha256=expected,
            )
            if progress:
                progress(f"--- Extracting {asset} to {target_dir}")
            extract_archive(archive, staging)
            archive.unlink(missing_ok=True)
        found = [p for p in [staging / exe, *staging.rglob(exe)] if p.is_file()]
        if not found:
            raise RuntimeError("llama-server not found after archive extraction")
        staged_server = found[0]
        if backend in ("cuda", "rocm"):
            _flatten_libs_next_to_server(staged_server, staging)
        if os.name != "nt":
            staged_server.chmod(staged_server.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        relative = staged_server.relative_to(staging)
        kept = replace_dir_with_retry(staging, target_dir)
        _engine_cache.clear()
        if kept is not None and progress:
            progress(f"--- Moved incomplete {target_dir.name} aside as {kept.name}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    server = target_dir / relative
    if progress:
        progress(f"llama-server ({NEMOCHONK_LLAMA_TAG}, {backend}) ready: {server}")
    return server


def _cuda_runtime_present(server_path: Path) -> bool:
    folder = server_path.parent
    patterns = ("cudart64_*.dll", "cublas64_*.dll") if os.name == "nt" else ("libcudart.so*", "libcublas.so*")
    return any(list(folder.glob(pat)) for pat in patterns)


def _rocm_runtime_present(server_path: Path) -> bool:
    folder = server_path.parent
    patterns = ("ggml-hip*.dll",) if os.name == "nt" else ("libggml-hip*.so*",)
    return any(list(folder.glob(pat)) for pat in patterns)


def needs_hsa_gfx1030_override(card: dict | None, *, plat: str | None = None) -> bool:
    """True only on Linux for RDNA 2 gfx1031/gfx1032 cards that historically needed HSA_OVERRIDE_GFX_VERSION=10.3.0."""
    is_win = (sys.platform == "win32") if plat is None else (plat == "windows")
    if is_win or not card:
        return False
    name = str(card.get("name") or "")
    return bool(_ROCM_GFX1030_OVERRIDE_RE.search(name))


def rocm_windows_blas_missing(*, env: dict[str, str] | None = None) -> list[str]:
    """Return required ROCm 10.0 BLAS DLLs missing from PATH / HIP_PATH / ROCM_PATH on Windows.

    Upstream `llama-*-bin-win-rocm-10.0-x64.zip` intentionally bundles `amdhip64_7.dll`,
    `rocm_kpack.dll`, and `amd_comgr.dll` while resolving `rocblas.dll` / `hipblaslt.dll` from PATH.
    """
    if os.name != "nt":
        return []
    src = os.environ if env is None else env
    search_dirs: list[Path] = []
    for var in ("HIP_PATH", "ROCM_PATH"):
        val = (src.get(var) or "").strip()
        if val:
            search_dirs.append(Path(val) / "bin")
    for entry in (src.get("PATH") or "").split(os.pathsep):
        if entry.strip():
            search_dirs.append(Path(entry.strip()))
    missing: list[str] = []
    for dll in ("rocblas.dll", "hipblaslt.dll"):
        if not any((d / dll).is_file() for d in search_dirs):
            missing.append(dll)
    return missing


def apply_rocm_env(env: dict[str, str], card: dict | None = None) -> None:
    """Populate ROCm environment variables without forcing GFX 10.3.0 onto newer architectures."""
    if sys.platform == "win32":
        extra: list[str] = []
        existing = {p.strip().lower() for p in (env.get("PATH") or "").split(os.pathsep) if p.strip()}
        for var in ("HIP_PATH", "ROCM_PATH"):
            val = (env.get(var) or "").strip()
            if val:
                bdir = str(Path(val) / "bin")
                if Path(bdir).is_dir() and bdir.lower() not in existing:
                    extra.append(bdir)
                    existing.add(bdir.lower())
        if extra:
            env["PATH"] = os.pathsep.join((*extra, env.get("PATH") or ""))
    elif needs_hsa_gfx1030_override(card):
        env.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")


def llama_server_version(server: Path) -> str:
    try:
        info = server.stat()
    except OSError:
        return ""
    key = (str(server), info.st_size, info.st_mtime_ns)
    if key not in _version_cache:
        text = ""
        try:
            env = dict(os.environ)
            if os.name != "nt":
                env["LD_LIBRARY_PATH"] = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), server.parent)
            result = subprocess.run(
                [str(server), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=15, creationflags=NO_WINDOW, env=env,
            )
            if result.returncode:
                return ""
            for line in ((result.stderr or "") + "\n" + (result.stdout or "")).splitlines():
                if line.lower().startswith("version:"):
                    text = line.split(":", 1)[1].strip()
                    break
        except (OSError, subprocess.SubprocessError):
            text = ""
        _version_cache[key] = text
    return _version_cache[key]


def is_pinned_engine(server: Path, backend: str) -> bool:
    if backend != "cuda" or os.name != "nt":
        return True
    return LLAMA_CPP_WIN_CUDA_NVFP4_COMMIT in llama_server_version(server)


def find_llama_server(config: Config, backend: str = "vulkan") -> Path | None:
    """Locate llama-server b13895: explicit -> AIStation/bin -> sibling Gemma/Inkling bin -> PATH."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if config.llama_server_bin:
        p = Path(config.llama_server_bin)
        return p if p.is_file() else None

    managed = runtime_store.llama_server(config.resolved_work_dir(), backend)
    if managed:
        return managed
    sub = f"{pinned_tag(backend)}-{backend}"
    own = backend_bin_dir(config, backend)
    earlier = earlier_builds(config.resolved_bin_dir(), f"-{backend}")
    folders = [own, *(root / sub for root in discover_sibling_assets()["llama_bin_roots"]), *earlier]
    if backend == "rocm":
        folders.append(config.resolved_bin_dir() / "rocm-gfx1030")
        folders.extend(root / "rocm-gfx1030" for root in discover_sibling_assets()["llama_bin_roots"])
    for folder in folders:
        if not folder.is_dir():
            continue
        for candidate in [folder / exe, *folder.rglob(exe)]:
            if candidate.is_file():
                if backend == "cuda" and not _cuda_runtime_present(candidate):
                    continue
                if backend == "rocm" and folder.name != "rocm-gfx1030" and not _rocm_runtime_present(candidate):
                    continue
                if folder != own and folder not in earlier and not is_pinned_engine(candidate, backend):
                    continue
                return candidate
    on_path = shutil.which(exe)
    return Path(on_path) if on_path else None


def installed_server(config: Config, backend: str) -> Path | None:
    if config.mock:
        return None
    key = (backend, str(config.llama_server_bin), str(config.resolved_bin_dir()))
    if not config.llama_server_bin:
        managed = runtime_store.llama_server(config.resolved_work_dir(), backend)
        if managed:
            return managed
    cached = _engine_cache.get(key)
    now = time.monotonic()
    if cached and now - cached[0] < 30.0 and cached[1].is_file():
        return cached[1]
    server = find_llama_server(config, backend=backend)
    if server is None:
        _engine_cache.pop(key, None)
        return None
    _engine_cache[key] = (now, Path(server))
    return Path(server)


def server_help(server_bin: Path, backend: str = "cuda") -> str:
    """Text of `llama-server --help`, or "" if it does not run."""
    env = dict(os.environ)
    if sys.platform != "win32":
        env["LD_LIBRARY_PATH"] = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), server_bin.parent)
    elif backend == "vulkan":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    try:
        res = subprocess.run(
            [str(server_bin), "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=8, creationflags=NO_WINDOW, env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (res.stdout or "") + "\n" + (res.stderr or "")


def server_supports_kv_type(server_bin: Path, kv_type: str, backend: str = "cuda") -> bool:
    if kv_type in ("f16", "f32", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl"):
        return True
    if (kv_type == "nvfp4" and backend != "cuda") or not server_bin.is_file():
        return False
    try:
        mtime = server_bin.stat().st_mtime_ns
    except OSError:
        return False
    cache_key = (str(server_bin), mtime, backend, kv_type)
    cached = _kv_support_cache.get(cache_key)
    if cached is not None:
        return cached
    text = server_help(server_bin, backend)
    if not text:
        return False
    m = re.search(r"--cache-type-k\b[^\n]*\n(?:[ \t]+[^\n]*\n){0,4}", text)
    block = m.group(0) if m else text
    supported = re.search(rf"\b{re.escape(kv_type)}\b", block) is not None
    _kv_support_cache[cache_key] = supported
    return supported


def engine_has_kv(config: Config, backend: str, kv_type: str = "nvfp4", server_bin: Path | None = None) -> bool:
    if kv_type not in STOCK_KV:
        return True
    return kv_type not in resolve_kv_fallbacks(config, backend, server_bin=server_bin, kv_types=(kv_type,))


def resolve_kv_fallbacks(
    config: Config,
    backend: str,
    *,
    family: str = "",
    nemochonk: bool = False,
    server_bin: Path | None = None,
    kv_types: tuple[str, ...] = tuple(STOCK_KV),
) -> dict[str, str]:
    """Resolve stock KV substitutes for the server selected for this launch."""
    fallbacks = {kv_type: STOCK_KV[kv_type] for kv_type in kv_types}
    probe_types = [kv_type for kv_type in fallbacks if kv_type != "nvfp4" or backend == "cuda"]
    if not probe_types:
        return fallbacks

    if server_bin is None:
        find_server = installed_nemochonk_server if nemochonk else installed_server
        if family:
            with runtime_store.for_family(family):
                server_bin = find_server(config, backend)
        else:
            server_bin = find_server(config, backend)
    if server_bin is not None:
        for kv_type in probe_types:
            if server_supports_kv_type(server_bin, kv_type, backend=backend):
                del fallbacks[kv_type]
    elif backend == "cuda" and os.name == "nt" and not nemochonk and not config.llama_server_bin:
        # First-time setup prefers the custom Windows CUDA build for standard installs.
        # The next plan probes the installed build, including when setup falls back to stock.
        fallbacks.pop("nvfp4", None)
    return fallbacks


def sanitize_kv_for_server(server_bin: Path, kv_k: str, kv_v: str, backend: str = "cuda") -> tuple[str, str]:
    """Downgrade custom KV formats (nvfp4/f8_e4m3) to stock llama.cpp equivalents if unsupported by `server_bin`."""
    out_k = kv_k if server_supports_kv_type(server_bin, kv_k, backend=backend) else STOCK_KV.get(kv_k, kv_k)
    out_v = kv_v if server_supports_kv_type(server_bin, kv_v, backend=backend) else STOCK_KV.get(kv_v, kv_v)
    return out_k, out_v


def _parse_ggml_device_lines(output: str) -> list[tuple[str, str, str]]:
    devices: list[tuple[str, str, str]] = []
    for raw in output.splitlines():
        line = _ANSI.sub("", raw).strip()
        if not line or line.lower().startswith("available devices"):
            continue
        match = _DEVICE_LINE.match(line)
        if not match:
            continue
        dev_id, desc = match.group(1), match.group(2).strip()
        if any(dev_id.lower().startswith(p) for p in ("vulkan", "cuda", "rocm", "hip", "sycl", "metal")):
            devices.append((dev_id, desc, line))
    return devices


def parse_ggml_devices(output: str) -> list[tuple[str, str]]:
    return [(dev_id, desc) for dev_id, desc, _ in _parse_ggml_device_lines(output)]


def _gpu_name_variants(name: str) -> set[str]:
    base = name.casefold().split(" (", 1)[0].strip()
    if not base:
        return set()
    variants = {base}
    if "/" in base:
        tokens = base.split()
        if tokens and "/" in tokens[-1]:
            head = " ".join(tokens[:-1])
            for alt in tokens[-1].split("/"):
                alt = alt.strip()
                if alt:
                    variants.add(f"{head} {alt}".strip() if head else alt)
        else:
            left, right = base.split("/", 1)
            left_s, right_s = left.strip(), right.strip()
            if left_s:
                variants.add(left_s)
            if right_s:
                ltoks = left_s.split()
                if ltoks:
                    prefix = " ".join(ltoks[:-1])
                    variants.add(f"{prefix} {right_s}".strip() if prefix else right_s)
    if base.endswith(" graphics"):
        stripped = base.removesuffix(" graphics").strip()
        if re.search(r"\d", stripped):
            variants.add(stripped)
    return variants


def _pci_bus_matches(text: str, pci_bus: str) -> bool:
    bus = pci_bus.strip().casefold()
    if not bus:
        return False
    low = text.casefold()
    if re.search(rf"(?<![0-9a-f:]){re.escape(bus)}(?![0-9a-f.])", low):
        return True
    if bus.startswith("0000:"):
        short = bus[5:]
        if short and re.search(rf"(?<![0-9a-f:])(?:0000:)?{re.escape(short)}(?![0-9a-f.])", low):
            return True
    return False


def _device_vendor(dev_id: str, raw_line: str) -> str:
    if dev_id.lower().startswith(("rocm", "hip")):
        return "amd"
    if dev_id.lower().startswith("cuda"):
        return "nvidia"
    low = raw_line.casefold()
    if any(tok in low for tok in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        return "nvidia"
    if any(tok in low for tok in ("amd", "radeon", "radv", "navi", "gfx")):
        return "amd"
    if any(tok in low for tok in ("intel", "arc", "anv")):
        return "intel"
    return "unknown"


def match_ggml_device(devices: list[tuple[str, str]], card_name: str, backend: str) -> str | None:
    if not devices or not card_name:
        return None
    prefixes = {"vulkan": ("vulkan",), "rocm": ("rocm", "hip"), "cuda": ("cuda",)}.get(backend, ())
    pool = [(d, desc) for d, desc in devices if not prefixes or d.lower().startswith(prefixes)]
    if not pool:
        return None
    card_variants = _gpu_name_variants(card_name)
    for dev_id, desc in pool:
        if card_variants & _gpu_name_variants(desc):
            return dev_id
    target = card_name.lower()
    for dev_id, desc in pool:
        if target in desc.lower() or desc.lower() in target:
            return dev_id
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", target) if len(tok) >= 2 and tok not in ("nvidia", "geforce", "amd", "radeon", "graphics")]
    if tokens:
        scored = sorted(((sum(1 for tok in tokens if tok in desc.lower()), dev_id) for dev_id, desc in pool), key=lambda item: -item[0])
        if scored and scored[0][0] > 0:
            return scored[0][1]
    return None


def resolve_ggml_device(server_bin: Path, card: dict | None, backend: str) -> str | None:
    if backend not in ("vulkan", "rocm") or not card or not card.get("name") or not server_bin.is_file():
        return None
    env = dict(os.environ)
    if sys.platform != "win32":
        env["LD_LIBRARY_PATH"] = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), server_bin.parent)
    if backend == "rocm":
        apply_rocm_env(env, card)
    elif sys.platform == "win32" and backend == "vulkan":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    try:
        result = subprocess.run(
            [str(server_bin), "--list-devices"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=8, creationflags=NO_WINDOW, env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    raw_output = (result.stdout or "") + "\n" + (result.stderr or "")
    device_rows = _parse_ggml_device_lines(raw_output)
    devices = [(dev, desc) for dev, desc, _ in device_rows]
    if card.get("pool_device"):
        if result.returncode:
            return None
        # A fuzzy match can assign a worker to the wrong GPU on a mixed host.
        prefixes = ("vulkan",) if backend == "vulkan" else ("rocm", "hip")
        pool = [(dev, desc, line) for dev, desc, line in device_rows if dev.lower().startswith(prefixes)]
        pci_bus = str(card.get("pci_bus") or "").strip()
        if pci_bus:
            pci_matches = [dev for dev, _desc, line in pool if _pci_bus_matches(line, pci_bus)]
            if len(pci_matches) == 1:
                return pci_matches[0]
            if len(pci_matches) > 1:
                return None
        card_name = str(card["name"])
        card_base = card_name.casefold().split(" (", 1)[0].strip()
        exact = [dev for dev, desc, _ in pool if desc.casefold().split(" (", 1)[0].strip() == card_base]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            return None
        card_variants = _gpu_name_variants(card_name)
        variant_matches = [dev for dev, desc, _ in pool if card_variants & _gpu_name_variants(desc)]
        if len(variant_matches) == 1:
            return variant_matches[0]
        if len(variant_matches) > 1:
            return None
        if card_name.startswith(("AMD GPU (", "GPU card")):
            if int(card.get("strata_hip_cards") or 1) > 1 or int(card.get("vendor_card_count") or 1) > 1:
                return None
            vendor = str(card.get("vendor") or "").strip().lower()
            if not vendor and card_name.startswith("AMD GPU ("):
                vendor = "amd"
            if vendor and vendor != "unknown":
                vendor_matches = [dev for dev, _desc, line in pool if _device_vendor(dev, line) == vendor]
                return vendor_matches[0] if len(vendor_matches) == 1 else None
            return pool[0][0] if len(pool) == 1 else None
        return None
    pci_bus = str(card.get("pci_bus") or "").strip()
    if pci_bus:
        prefixes = ("vulkan",) if backend == "vulkan" else ("rocm", "hip")
        pci_matches = [dev for dev, _desc, line in device_rows
                       if dev.lower().startswith(prefixes) and _pci_bus_matches(line, pci_bus)]
        if len(pci_matches) == 1:
            return pci_matches[0]
    return match_ggml_device(devices, card["name"], backend)


def _flatten_libs_next_to_server(server: Path, root: Path) -> None:
    server_dir = server.parent
    exts = (".dll",) if os.name == "nt" else (".so",)
    for item in root.rglob("*"):
        if not item.is_file() or item.parent == server_dir:
            continue
        if any(ext in item.name for ext in exts):
            dest = server_dir / item.name
            if not dest.exists():
                shutil.copy2(item, dest)


def install_llama_cpp(
    config: Config,
    backend: str = "vulkan",
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    *,
    min_build: int = 0,
) -> Path:
    existing = find_llama_server(config, backend=backend)
    if existing is not None and (min_build <= 0 or server_build_number(existing) >= min_build):
        if progress:
            progress(f"llama-server ({backend}) already present: {existing}")
        return existing

    assets = release_assets(backend)
    bin_dir = config.resolved_bin_dir()
    target_dir = backend_bin_dir(config, backend)
    staging = target_dir.with_name(target_dir.name + ".partial")
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"

    def unpack(asset_list: list[tuple[str, str]]) -> None:
        shutil.rmtree(staging, ignore_errors=True)
        for url, asset in asset_list:
            archive = bin_dir / asset
            expected = ENGINE_SHA256.get(asset)
            if expected and archive.is_file() and file_sha256(archive, cancel_event=cancel_event) != expected:
                archive.unlink()
            if progress:
                progress(f"=== Downloading llama.cpp {pinned_tag(backend)} ({asset})")
            download_file_resumable(
                url, archive, progress=progress, on_bytes=on_bytes, cancel_event=cancel_event,
                label=asset, expected_sha256=expected,
            )
            if progress:
                progress(f"--- Extracting {asset} to {target_dir}")
            extract_archive(archive, staging)
            archive.unlink(missing_ok=True)

    try:
        try:
            unpack(assets)
        except DownloadCancelled:
            raise
        except Exception as exc:
            if not (backend == "cuda" and os.name == "nt" and assets and assets[0][1] == LLAMA_CPP_WIN_CUDA_NVFP4_ASSET):
                raise
            if progress:
                progress(f"WARNING: Custom NVFP4-KV CUDA 13.5 bundle unavailable ({exc}); falling back to stock {LLAMA_CPP_TAG} CUDA 13.5.")
            unpack(release_assets(backend, LLAMA_CPP_TAG, prefer_nvfp4_kv=False))

        found = [p for p in [staging / exe, *staging.rglob(exe)] if p.is_file()]
        if not found:
            raise RuntimeError("llama-server not found after archive extraction")
        staged_server = found[0]
        if backend in ("cuda", "rocm"):
            _flatten_libs_next_to_server(staged_server, staging)
        if os.name != "nt":
            staged_server.chmod(staged_server.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        relative = staged_server.relative_to(staging)
        kept = replace_dir_with_retry(staging, target_dir)
        _engine_cache.clear()
        if kept is not None and progress:
            progress(f"--- Moved incomplete {target_dir.name} aside as {kept.name}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    server = target_dir / relative
    if backend == "rocm" and progress:
        missing_blas = rocm_windows_blas_missing()
        if missing_blas:
            progress(
                f"WARNING: Windows ROCm 10.0 build omits {', '.join(missing_blas)}. "
                "Install AMD ROCm 10.0 (and add its bin folder to PATH or HIP_PATH) to run llama.cpp on ROCm."
            )
    if progress:
        progress(f"llama-server ({backend}) ready: {server}")
    return server


def _common_env(
    config: Config,
    server_bin: Path,
    backend: str,
    gpu_index: int | None,
    second_gpu_index: int | None,
    *,
    card: dict | None = None,
) -> dict[str, str]:
    split = second_gpu_index is not None and gpu_index is not None
    env = dict(os.environ)
    if backend == "cuda":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = f"{gpu_index},{second_gpu_index}" if split else str(gpu_index)
        env.setdefault("GGML_CUDA_PDL", "1")
        env.setdefault("GGML_CUDA_GRAPH_OPT", "1")
        env.setdefault("GGML_CUDA_GRAPH_CHUNK_SIZE", "4096")
    elif backend == "rocm":
        apply_rocm_env(env, card)
    elif backend == "vulkan" and sys.platform == "win32":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    if sys.platform != "win32":
        env["LD_LIBRARY_PATH"] = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), server_bin.parent)
    if config.extra_env.strip():
        for pair in config.extra_env.strip().split():
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k:
                    env[k] = v
    return env


def build_gemma_command(
    config: Config,
    server_bin: Path,
    *,
    target_path: Path,
    model_id: str,
    subagent_model_id: str,
    context: int,
    kv_k: str,
    kv_v: str,
    batch_size: int,
    ubatch_size: int,
    backend: str,
    tuning: dict,
    spec_type: str = "none",
    drafter_path: Path | None = None,
    draft_max: int = 4,
    mmproj_path: Path | None = None,
    gpu_index: int | None = None,
    second_gpu_index: int | None = None,
    device_id: str | None = None,
    card: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build tuned llama-server command line for Gemma 4 (or generic local GGUFs)."""
    split = second_gpu_index is not None and gpu_index is not None
    slots = max(1, min(4, int(config.slots)))
    aliases = f"{model_id},{subagent_model_id}" if (config.main_first and slots > 1) else model_id

    cmd: list[str] = [
        str(server_bin),
        "--model", str(target_path),
        "--alias", aliases,
        "--host", config.bind_host,
        "--port", str(config.api_port),
        "--ctx-size", str(context),
        "--parallel", str(slots),
    ]
    if split:
        cmd += ["--split-mode", "layer", "--main-gpu", "0", "--fit", "on", "--fit-target", str(SPLIT_FIT_TARGET_MIB)]
    else:
        cmd += ["--n-gpu-layers", "99", "--split-mode", "none", "--main-gpu", "0"]
    if slots > 1:
        cmd += ["--kv-unified"]
    if config.api_key:
        cmd += ["--api-key-file", str(config.key_file_path)]
    if device_id and not split:
        cmd += ["--device", device_id]

    cmd += [
        "--flash-attn", "on",
        "--cache-type-k", kv_k,
        "--cache-type-v", kv_v,
        "--batch-size", str(batch_size),
        "--ubatch-size", str(ubatch_size),
        "--cache-ram", str(config.effective_cache_ram_mib),
        "--ctx-checkpoints", str(config.ctx_checkpoints),
        "--checkpoint-min-step", str(config.checkpoint_min_step),
        "--jinja",
    ]
    if config.idle_unload_minutes > 0:
        cmd += ["--sleep-idle-seconds", str(int(config.idle_unload_minutes) * 60)]

    if tuning.get("chat_template_mode") == "canonical":
        tmpl = canonical_template_path()
        if tmpl.is_file():
            cmd += ["--chat-template-file", str(tmpl)]

    # Gemma 4 thinking is boolean on/off + optional budget; NEVER pass --reasoning-effort!
    reasoning_flag = "off" if tuning.get("reasoning") == "off" else "on"
    reasoning_budget = int(tuning.get("reasoning_budget", -1))
    cmd += ["--reasoning", reasoning_flag]
    bounded_thinking = reasoning_flag != "off" and reasoning_budget >= 0
    if bounded_thinking:
        cmd += ["--reasoning-budget", str(reasoning_budget)]

    temp = float(tuning.get("temp", 1.0))
    top_p = float(tuning.get("top_p", 0.95))
    top_k = int(tuning.get("top_k", 64))
    min_p = float(tuning.get("min_p", 0.05))
    repeat_penalty = float(tuning.get("repeat_penalty", 1.0))
    presence_penalty = float(tuning.get("presence_penalty", 0.0))
    dry_multiplier = float(tuning.get("dry_multiplier", 0.0))

    has_penalties = abs(repeat_penalty - 1.0) > 1e-4 or abs(presence_penalty) > 1e-4
    has_dry = dry_multiplier > 1e-4
    chain: list[str] = []
    if has_penalties:
        chain.append("penalties")
    if has_dry:
        chain.append("dry")
    chain.extend(["top_k", "top_p"])
    if min_p > 1e-5:
        chain.append("min_p")
    chain.append("temperature")

    # llama.cpp needs the host sampler to close the thinking channel at the budget.
    if not has_penalties and not has_dry and not bounded_thinking:
        cmd += ["--backend-sampling"]
    cmd += [
        "--samplers", ";".join(chain),
        "--temp", f"{temp:g}",
        "--top-p", f"{top_p:g}",
        "--top-k", str(top_k),
        "--min-p", f"{min_p:g}",
        "--repeat-penalty", f"{repeat_penalty:g}",
    ]
    if abs(presence_penalty) > 1e-4:
        cmd += ["--presence-penalty", f"{presence_penalty:g}"]
    if has_dry:
        cmd += ["--dry-multiplier", f"{dry_multiplier:g}"]
    cmd += ["--metrics"]

    if config.vision and mmproj_path is not None:
        cmd += ["--mmproj", str(mmproj_path)]

    if config.spec_enabled and spec_type and spec_type != "none":
        cmd += ["--spec-type", spec_type]
        if drafter_path is not None and "draft-" in spec_type:
            cmd += ["--spec-draft-model", str(drafter_path), "--n-gpu-layers-draft", "99"]
            if "dflash" in spec_type:
                cmd += ["--spec-draft-type-k", "f16", "--spec-draft-type-v", "f16"]
            cmd += [
                "--spec-draft-n-max", str(draft_max),
                "--spec-draft-n-min", "0",
                "--spec-draft-sampling", config.draft_sampling,
            ]
        elif draft_max:
            cmd += ["--spec-draft-n-max", str(draft_max)]

    if config.extra_args.strip():
        cmd += shlex.split(config.extra_args.strip(), posix=os.name != "nt")

    return cmd, _common_env(config, server_bin, backend, gpu_index, second_gpu_index, card=card)


def inkling_cpu_moe_override(blocks: tuple[int, ...] | list[int]) -> str:
    """Build llama.cpp `-ot` regex offloading ONLY the specified Inkling Prelude/Coda MoE blocks to CPU."""
    cleaned = [int(b) for b in blocks if 0 <= int(b) < 24]
    if not cleaned:
        return ""
    alts = "|".join(str(b) for b in cleaned)
    return rf"blk\.({alts})\.ffn_.*_exps\.=CPU"


def build_inkling_command(
    config: Config,
    server_bin: Path,
    *,
    target_path: Path,
    model_id: str,
    subagent_model_id: str,
    context: int,
    kv_k: str,
    kv_v: str,
    batch_size: int,
    ubatch_size: int,
    backend: str,
    spec_type: str = "none",
    drafter_path: Path | None = None,
    draft_max: int = 7,
    mmproj_path: Path | None = None,
    gpu_index: int | None = None,
    device_id: str | None = None,
    cpu_moe_blocks: tuple[int, ...] = (),
    card: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build tuned llama-server command line for Inkling 2 Mini (CUDA 13.5 / Vulkan / ROCm)."""
    slots = max(1, min(4, int(config.slots)))
    aliases = f"{model_id},{subagent_model_id}" if (config.main_first and slots > 1) else model_id

    cmd: list[str] = [
        str(server_bin),
        "--model", str(target_path),
        "--alias", aliases,
        "--host", config.bind_host,
        "--port", str(config.api_port),
        "--ctx-size", str(context),
        "--parallel", str(slots),
        "--n-gpu-layers", "99",
        "--split-mode", "none",
        "--main-gpu", "0",
    ]
    if slots > 1:
        cmd += ["--kv-unified"]
    ot_override = inkling_cpu_moe_override(cpu_moe_blocks)
    if ot_override:
        cmd += ["-ot", ot_override, "--threads", str(min(8, os.cpu_count() or 1))]
    if config.api_key:
        cmd += ["--api-key-file", str(config.key_file_path)]
    if device_id:
        cmd += ["--device", device_id]

    cmd += [
        "--flash-attn", "on",
        "--cache-type-k", kv_k,
        "--cache-type-v", kv_v,
        "--batch-size", str(batch_size),
        "--ubatch-size", str(ubatch_size),
        "--cache-ram", str(config.effective_cache_ram_mib),
        "--ctx-checkpoints", str(config.ctx_checkpoints),
        "--checkpoint-min-step", str(config.checkpoint_min_step),
        "--jinja",
        "--reasoning", "on",
        "--reasoning-effort", config.reasoning_effort,
        "--backend-sampling",
        "--samplers", "top_k;top_p;temperature",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "64",
        "--min-p", "0.0",
        "--repeat-penalty", "1.0",
        "--metrics",
    ]
    if config.idle_unload_minutes > 0:
        cmd += ["--sleep-idle-seconds", str(int(config.idle_unload_minutes) * 60)]

    if config.vision and mmproj_path is not None:
        cmd += ["--mmproj", str(mmproj_path)]

    if config.spec_enabled and spec_type and spec_type != "none":
        cmd += ["--spec-type", spec_type]
        if drafter_path is not None and "draft-" in spec_type:
            # DFlash2 draft KV stays F16 (+26.8% acceptance vs quantized draft KV, tiny ~14-27 MiB cost)
            dk, dv = ("f16", "f16") if "dflash" in spec_type.lower() else (kv_k, kv_v)
            cmd += [
                "--spec-draft-model", str(drafter_path),
                "--n-gpu-layers-draft", "99",
                "--spec-draft-type-k", dk,
                "--spec-draft-type-v", dv,
                "--spec-draft-n-max", str(draft_max),
                "--spec-draft-n-min", "0",
                "--spec-draft-sampling", config.draft_sampling,
            ]
        elif draft_max:
            cmd += ["--spec-draft-n-max", str(draft_max)]

    if config.extra_args.strip():
        cmd += shlex.split(config.extra_args.strip(), posix=os.name != "nt")

    return cmd, _common_env(config, server_bin, backend, gpu_index, None, card=card)


def muse_reasoning_effort(raw_effort: str) -> str:
    """Normalize AI Station's reasoning_effort into Muse Glimmer 1.5's native levels (low/medium/high/xhigh/none)."""
    eff = str(raw_effort or "high").strip().lower()
    if eff == "max":
        return "xhigh"
    if eff == "minimal":
        return "low"
    if eff in ("none", "low", "medium", "high", "xhigh"):
        return eff
    return "high"


def build_muse_command(
    config: Config,
    server_bin: Path,
    *,
    target_path: Path,
    model_id: str,
    subagent_model_id: str,
    context: int,
    kv_k: str,
    kv_v: str,
    batch_size: int,
    ubatch_size: int,
    backend: str,
    spec_type: str = "none",
    drafter_path: Path | None = None,
    draft_max: int = 16,
    mmproj_path: Path | None = None,
    lora_path: Path | None = None,
    gpu_index: int | None = None,
    second_gpu_index: int | None = None,
    device_id: str | None = None,
    card: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build tuned llama-server command line for Muse Glimmer 1.5 (CUDA 13.5 / Vulkan / ROCm)."""
    split = second_gpu_index is not None and gpu_index is not None
    slots = max(1, min(4, int(config.slots)))
    aliases = f"{model_id},{subagent_model_id}" if (config.main_first and slots > 1) else model_id

    cmd: list[str] = [
        str(server_bin),
        "--model", str(target_path),
        "--alias", aliases,
        "--host", config.bind_host,
        "--port", str(config.api_port),
        "--ctx-size", str(context),
        "--parallel", str(slots),
    ]
    if split:
        cmd += ["--split-mode", "layer", "--main-gpu", "0", "--fit", "on", "--fit-target", str(SPLIT_FIT_TARGET_MIB)]
    else:
        cmd += ["--n-gpu-layers", "99", "--split-mode", "none", "--main-gpu", "0"]
    if slots > 1:
        cmd += ["--kv-unified"]
    if config.api_key:
        cmd += ["--api-key-file", str(config.key_file_path)]
    if device_id and not split:
        cmd += ["--device", device_id]

    eff = muse_reasoning_effort(getattr(config, "reasoning_effort", "high"))
    cmd += [
        "--flash-attn", "on",
        "--cache-type-k", kv_k,
        "--cache-type-v", kv_v,
        "--batch-size", str(batch_size),
        "--ubatch-size", str(ubatch_size),
        "--cache-ram", str(config.effective_cache_ram_mib),
        "--ctx-checkpoints", str(config.ctx_checkpoints),
        "--checkpoint-min-step", str(config.checkpoint_min_step),
        "--jinja",
        "--reasoning", "off" if eff == "none" else "on",
    ]
    if eff != "none":
        cmd += ["--reasoning-effort", eff]

    # Meta official recommended Muse Glimmer 1.5 sampling: T=1.0, top_p=0.95, top_k=64 (greedy discouraged).
    cmd += [
        "--backend-sampling",
        "--samplers", "top_k;top_p;temperature",
        "--temp", "1.0",
        "--top-p", "0.95",
        "--top-k", "64",
        "--min-p", "0.0",
        "--repeat-penalty", "1.0",
        "--metrics",
    ]
    if config.idle_unload_minutes > 0:
        cmd += ["--sleep-idle-seconds", str(int(config.idle_unload_minutes) * 60)]

    if lora_path is not None:
        cmd += ["--lora", str(lora_path)]

    if config.vision and mmproj_path is not None:
        cmd += ["--mmproj", str(mmproj_path)]

    if config.spec_enabled and spec_type and spec_type != "none":
        cmd += ["--spec-type", spec_type]
        if drafter_path is not None and "draft-" in spec_type:
            dk, dv = ("f16", "f16") if "dflash" in spec_type.lower() else (kv_k, kv_v)
            cmd += [
                "--spec-draft-model", str(drafter_path),
                "--n-gpu-layers-draft", "99",
                "--spec-draft-type-k", dk,
                "--spec-draft-type-v", dv,
                "--spec-draft-n-max", str(draft_max),
                "--spec-draft-n-min", "0",
                "--spec-draft-sampling", config.draft_sampling,
            ]
        elif draft_max:
            cmd += ["--spec-draft-n-max", str(draft_max)]

    if config.extra_args.strip():
        cmd += shlex.split(config.extra_args.strip(), posix=os.name != "nt")

    return cmd, _common_env(config, server_bin, backend, gpu_index, second_gpu_index, card=card)


def mistral5_reasoning_effort(raw_effort: str) -> str:
    """Normalize AI Station's reasoning_effort into Mistral 5 Nano's native v15 levels (low/high/max)."""
    eff = str(raw_effort or "high").strip().lower()
    if eff in ("none", "minimal", "low"):
        return "low"
    if eff in ("xhigh", "max"):
        return "max"
    return "high"


def mistral5_cpu_moe_override(cpu_layers: int) -> str:
    """Build llama.cpp `-ot` regex offloading exactly `cpu_layers` of the 28 NemoChonk MoE blocks to CPU."""
    n = max(0, min(len(NEMOCHONK_MOE_BLOCKS), int(cpu_layers)))
    if n <= 0:
        return ""
    alts = "|".join(str(b) for b in NEMOCHONK_MOE_BLOCKS[:n])
    return rf"blk\.({alts})\.ffn_.*_exps\.=CPU"


def build_mistral5_command(
    config: Config,
    server_bin: Path,
    *,
    target_path: Path,
    model_id: str,
    subagent_model_id: str,
    context: int,
    kv_k: str,
    kv_v: str,
    batch_size: int,
    ubatch_size: int,
    backend: str,
    spec_type: str = "none",
    drafter_path: Path | None = None,
    draft_max: int = 3,
    mmproj_path: Path | None = None,
    cpu_layers: int = 0,
    gpu_index: int | None = None,
    second_gpu_index: int | None = None,
    device_id: str | None = None,
    card: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build tuned llama-server command line for Mistral 5 Nano (NemoChonk 95B-A7B, CUDA / Vulkan / ROCm)."""
    split = second_gpu_index is not None and gpu_index is not None
    slots = max(1, min(4, int(config.slots)))
    aliases = f"{model_id},{subagent_model_id}" if (config.main_first and slots > 1) else model_id

    cmd: list[str] = [
        str(server_bin),
        "--model", str(target_path),
        "--alias", aliases,
        "--host", config.bind_host,
        "--port", str(config.api_port),
        "--ctx-size", str(context),
        "--parallel", str(slots),
    ]
    if split:
        cmd += ["--split-mode", "layer", "--main-gpu", "0", "--fit", "on", "--fit-target", str(SPLIT_FIT_TARGET_MIB)]
    else:
        cmd += ["--n-gpu-layers", "99", "--split-mode", "none", "--main-gpu", "0"]
    if slots > 1:
        cmd += ["--kv-unified"]
    ot_override = mistral5_cpu_moe_override(cpu_layers)
    if ot_override and not split:
        threads = max(4, min(12, os.cpu_count() or 8))
        cmd += ["-ot", ot_override, "--threads", str(threads)]
    if config.api_key:
        cmd += ["--api-key-file", str(config.key_file_path)]
    if device_id and not split:
        cmd += ["--device", device_id]

    eff = mistral5_reasoning_effort(getattr(config, "reasoning_effort", "high"))
    cmd += [
        "--flash-attn", "on",
        "--cache-type-k", kv_k,
        "--cache-type-v", kv_v,
        "--batch-size", str(batch_size),
        "--ubatch-size", str(ubatch_size),
        "--cache-ram", str(config.effective_cache_ram_mib),
        "--ctx-checkpoints", str(config.ctx_checkpoints),
        "--checkpoint-min-step", str(config.checkpoint_min_step),
        "--jinja",
        "--reasoning", "on",
        "--reasoning-effort", eff,
    ]

    # Official calibrated Mistral 5 Nano sampling (Mistral / Unsloth / LT-01): T=1.0, top_p=1.0, min_p=0.005.
    cmd += [
        "--backend-sampling",
        "--samplers", "min_p;top_p;temperature",
        "--temp", "1.0",
        "--top-p", "1.0",
        "--min-p", "0.005",
        "--repeat-penalty", "1.0",
        "--metrics",
    ]
    if config.idle_unload_minutes > 0:
        cmd += ["--sleep-idle-seconds", str(int(config.idle_unload_minutes) * 60)]

    if config.vision and mmproj_path is not None:
        cmd += ["--mmproj", str(mmproj_path)]

    if config.spec_enabled and spec_type and spec_type != "none":
        cmd += ["--spec-type", spec_type]
        if drafter_path is not None and "draft-" in spec_type:
            cmd += [
                "--spec-draft-model", str(drafter_path),
                "--n-gpu-layers-draft", "99",
                "--spec-draft-type-k", kv_k,
                "--spec-draft-type-v", kv_v,
                "--spec-draft-n-max", str(draft_max),
                "--spec-draft-n-min", "0",
                "--spec-draft-sampling", config.draft_sampling,
            ]
        elif draft_max:
            cmd += ["--spec-draft-n-max", str(draft_max)]

    if config.extra_args.strip():
        cmd += shlex.split(config.extra_args.strip(), posix=os.name != "nt")

    return cmd, _common_env(config, server_bin, backend, gpu_index, second_gpu_index, card=card)
