"""Pinned q27 native engine for Qwen3.8 27B (Windows & Linux, zero WSL, with sibling reuse)."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from . import runtime_store

from .. import __version__, installer
from ..config import discover_sibling_assets, linux_ld_library_path, resource_path
from .runtime_download import replace_dir_with_retry

Q27_VERSION = "0.18.1"
ENGINE_LABEL = f"q27 {Q27_VERSION}"
MODEL_ID = "qwen38-gittensor-dflash"
SUBAGENT_MODEL_ID = MODEL_ID + "-subagent"
NATIVE_CONTEXT = 262_144

Q27_WIN_URL = f"https://github.com/mkyt/qwen3-27b-5090/releases/download/v{Q27_VERSION}/qwen3-27b-5090-v{Q27_VERSION}-windows-x64.zip"
Q27_WIN_SHA256 = "b2a2bf4890564709b1c3d33f487f469d9821a5e93d72407239d042c07c09da8b"
Q27_WIN_ARCHIVE = "q27-windows-x64.zip"

# Pinned OCI layers (linux/amd64) of ghcr.io/mkyt/qwen3-27b-5090:0.18.1 for native Linux q27 runtime
# (libq27.so, libqjet_common.so, libcudart.so.13, q27/QJet frontend, and its 5 Python 3.12 packages — zero Docker required).
Q27_OCI_REPO = "mkyt/qwen3-27b-5090"
Q27_OCI_LAYERS: tuple[str, ...] = (
    "sha256:7ff26cf5f8f75e8467e94c0ce7f55694fdc70cc689962f28ee1696cb0f726c47",
    "sha256:4297b58eaf2be299baebc29a3cd68388b75246f41723a88a22b5c3d563d16a4f",
    "sha256:ce56dd1e3b03f980dd52c9eb5badf2ef64f3003316e05f43a457b935b6b22040",
    "sha256:8315d683100bc5c0ffca33daccd474ca6b43b4c981ddc2d3df3ffc88bee6a0ca",
    "sha256:fa4cd21bac1a461c6416d0851093f26ad44cfd8a3bf6cd57708795824c07309b",
    "sha256:3f057b85c9fc026ec097b01edcb215d5eae5a3cae3b9ee757fc66f0b9a18d1eb",
    "sha256:e4ef795f11116c6e251538450331f34f51909f2e5f9b817c54058bafa6885be8",
    "sha256:45c09ccec8082be22c771d43b8dda3c2dfde1a4d7f6429a743b286ea288e52dd",
    "sha256:92cfd854a8abc063cd078bca0addb0c9c8119a6f6a9a671cc2e0ccb5f16585c4",
    "sha256:d90cb08bb0e00f95c46639be7b8f895b4ecafe4426f2953eed29419324184321",
    "sha256:037fffb3ec57526f212abcd98082771ea5476f2fd21882c1f46babe4def06941",
    "sha256:6659ff0b8e9a8471b0ff99a82db709a7b5019c8a27e2c4603259d94d8c885356",
    "sha256:f1ac2b482df6afcda5900387b2ee569146a76d71eccdc38e6b72dcb7b0c9718e",
)
_SITE_DROP_PREFIXES = ("pip", "setuptools", "wheel", "pkg_resources", "_distutils_hack", "__pycache__")

WEIGHT_PROFILES: dict[str, dict] = {
    "qwen38-gittensor": {
        "label": "Qwen3.8 27B · Gittensor NVFP4",
        "short": "Qwen3.8 NVFP4",
        "category": "standard",
        "badge": "500+ tok/s · q27",
        "tone": "accent",
        "repo": "gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090",
        "rev": "5b7a687fc8211a5d631c8ca6a593dd37eb26ce33",
        "dir": "Qwen3.8-27B-NVFP4-RTX5090-Gittensor",
        "bytes": 17_950_000_000,
        "vram_gib": 15.1,
        "reserve_gib": 17.5,
        "quant": "NVFP4",
        "tagline": "Native RTX 5090 Qwen3.8 27B NVFP4 + DSpine Block 16 — 481–545 tok/s greedy, full 262K in ~24.8 GiB VRAM, 15s cold boot.",
        "why_choose": "Runs directly via native q27 CUDA kernels (zero WSL, zero JIT compilation) with two-term NVFP4 activations, host-streamed vision (0 VRAM cost), up to 8 batched slots, and priority subagent preemption.",
        "best_for": "Peak single-card decode speed (500+ tok/s) and coding agents on RTX 5090, especially when host RAM is modest (< 48 GB).",
        "tradeoff": "Requires an RTX 5090 (Blackwell sm_120, 32 GB) and caps at 262K context (use Qwen4 for 1M context).",
    },
    "qwen38-gdnfp4": {
        "label": "Qwen3.8 27B · mkyt gdnfp4 (FP8 Attn)",
        "short": "Qwen3.8 gdnfp4",
        "category": "standard",
        "badge": "Precision · FP8 Attn",
        "tone": "good",
        "repo": "juzbox/Qwen3.8-27B-NVFP4-GDN",
        "rev": "3e686408cf61c2b579c67ab21696c9fc94e41e25",
        "dir": "Qwen3.8-27B-NVFP4-GDN",
        "bytes": 19_200_000_000,
        "vram_gib": 16.2,
        "reserve_gib": 18.8,
        "quant": "NVFP4 + FP8",
        "tagline": "Official Qwen3.8 27B with FP8 attention layers and GPTQ NVFP4 Gated DeltaNet projections for slightly higher recall fidelity.",
        "why_choose": "Keeps sensitive attention layers at FP8 precision while retaining native q27 NVFP4 speed and DSpine speculative decoding.",
        "best_for": "Precision-focused long-context recall and debugging on RTX 5090.",
        "tradeoff": "16.2 GiB weights (+1.1 GiB VRAM vs Gittensor NVFP4).",
    },
    "qwen38-whitehat": {
        "label": "Qwen3.8 27B · Whitehat Cybersecurity",
        "short": "Qwen3.8 Whitehat",
        "category": "cybersecurity",
        "badge": "Cybersecurity · Red-Team",
        "tone": "warn",
        "repo": "QuaduxIT/Qwen3.8-27B-Whitehat-NVFP4",
        "rev": "ce586453ae55557d6e02ff627451fb0ee8738fdd",
        "dir": "Qwen3.8-27B-Whitehat-NVFP4",
        "bytes": 20_586_298_950,
        "vram_gib": 15.1,
        "reserve_gib": 17.5,
        "quant": "NVFP4",
        "tagline": "Specialized IT-security and red-team Qwen3.8 fine-tune by Quadux IT for authorized pentesting, vulnerability review, and reverse engineering.",
        "why_choose": "Avoids false refusals on legitimate security work while keeping full q27 NVFP4 speed, vision, and all reasoning levels intact.",
        "best_for": "Authorized security auditing, exploit/defense review, and reverse engineering on RTX 5090.",
        "tradeoff": "Requires RTX 5090 (sm_120); same 15.1 GiB footprint as default Qwen3.8.",
    },
    "qwen38-huihui": {
        "label": "Qwen3.8 27B · Huihui Abliterated (Upd 3)",
        "short": "Qwen3.8 Huihui",
        "category": "uncensored",
        "badge": "Uncensored · Balanced",
        "tone": "sub",
        "repo": "sakamakismile/Huihui-Qwen3.8-27B-abliterated-NVFP4",
        "rev": "36276309d30211d9babf72f22d1605dc2dc6357c",
        "dir": "Huihui-Qwen3.8-27B-abliterated-NVFP4",
        "bytes": 20_586_268_654,
        "vram_gib": 15.1,
        "reserve_gib": 17.5,
        "quant": "NVFP4",
        "tagline": "Surgically abliterated middle layers (18–51) preserving Qwen3.8's coding sharpness, xhigh reasoning, and DSpine speed.",
        "why_choose": "Minimal quality drift vs base Qwen3.8 while removing refusals; full 500+ tok/s q27 NVFP4 speed.",
        "best_for": "Uncensored daily coding and unrestricted technical workflows on RTX 5090.",
        "tradeoff": "Requires RTX 5090 (sm_120).",
    },
    "qwen38-fleetml": {
        "label": "Qwen3.8 27B · OrcaRouter Uncensored",
        "short": "Qwen3.8 OrcaRouter",
        "category": "uncensored",
        "badge": "Uncensored · Direct",
        "tone": "sub",
        "repo": "fleetml/Qwen3.8-27B-Uncensored-NVFP4-RTX5090",
        "rev": "64f45f22a357b63f269e7d1745e13b078087b392",
        "dir": "Qwen3.8-27B-Uncensored-NVFP4-RTX5090",
        "bytes": 20_613_025_544,
        "vram_gib": 15.1,
        "reserve_gib": 17.5,
        "quant": "NVFP4",
        "tagline": "Direct, low-refusal RTX 5090 NVFP4 build of OrcaRouter's uncensored Qwen3.8 with full vision support.",
        "why_choose": "Unrestricted creative writing, brainstorming, and sensitive technical topics at full native q27 speed.",
        "best_for": "Direct uncensored chat and technical research on RTX 5090.",
        "tradeoff": "Requires RTX 5090 (sm_120).",
    },
    "qwen38-aeon": {
        "label": "Qwen3.8 27B · AEON Ultimate Mixed",
        "short": "Qwen3.8 AEON Mixed",
        "category": "uncensored",
        "badge": "Uncensored · FP8 Mixed",
        "tone": "good",
        "repo": "AEON-7/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED",
        "rev": "32ec5067f15d30cbb6b2c30e172616d4e3ccffd2",
        "dir": "Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-NVFP4-MIXED",
        "bytes": 24_712_310_641,
        "vram_gib": 18.9,
        "reserve_gib": 21.4,
        "quant": "NVFP4 + FP8",
        "tagline": "Highest-precision uncensored Qwen3.8: keeps attention, GDN writers, and final 8 MLP layers in FP8 for sharper code & prose.",
        "why_choose": "Noticeably less quantization drift on complex code and long prose while still fitting full 262K NVFP4 KV on RTX 5090.",
        "best_for": "Maximum-precision uncensored coding and writing on RTX 5090.",
        "tradeoff": "18.9 GiB weights (+3.8 GiB VRAM vs Gittensor NVFP4); requires RTX 5090.",
    },
}

SPEC_PROFILES: dict[str, dict] = {
    "dspine": {
        "label": "DSpine Block 16",
        "repo": "tencent/Qwen3.8-27B-DSpine-b16",
        "rev": "5f54174d301dbca65d9aa4448dc47e56732d9a12",
        "dir": "Qwen3.8-27B-DSpine-b16",
        "bytes": 4_050_000_000,
        "note": "Default: adaptive 4-16 token speculative blocks (fastest for code and JSON)",
    },
    "dflash2": {
        "label": "DFlash2 Block 8",
        "repo": "incoai/Qwen3.8-27B-DFlash2",
        "rev": "015e795645c74b1a0eeef3b570031fb62e769bc5",
        "dir": "Qwen3.8-27B-DFlash2",
        "bytes": 4_050_000_000,
        "note": "8-token speculative blocks (slightly faster with 4+ concurrent reasoning requests)",
    },
    "none": {
        "label": "Off",
        "repo": "", "rev": "", "dir": "", "bytes": 0,
        "note": "No speculative decoding",
    },
}

_SKIP_EXTENSIONS = (".md", ".txt", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf")
_KEEP_NAMES = {"LICENSE", "LICENSE.txt", "README.md", "chat_template.jinja"}
_CHUNK_BYTES = 1 << 20
_USER_AGENT = f"AIStation/{__version__}"


def q27_library_path(runtime: Path) -> Path:
    if os.name == "nt":
        for rel in ("app/engine/build/q27.dll", "engine/build/q27.dll", "q27.dll"):
            p = runtime / rel
            if p.is_file():
                return p
        return runtime / "app" / "engine" / "build" / "q27.dll"
    for rel in ("lib/libq27.so", "libq27.so"):
        p = runtime / rel
        if p.is_file():
            return p
    return runtime / "lib" / "libq27.so"


def q27_app_root(runtime: Path) -> Path:
    return runtime / "app" if (runtime / "app" / "frontend" / "server.py").is_file() else runtime


def q27_server_path(runtime: Path) -> Path:
    return q27_app_root(runtime) / "frontend" / "server.py"


def q27_python_path(runtime: Path, fallback_python: str) -> Path:
    if os.name == "nt":
        bundled = runtime / "python" / "python.exe"
        if bundled.is_file():
            return bundled
    return Path(fallback_python)


def find_runtime(own_prefix: Path) -> Path | None:
    """Locate unpacked q27 runtime across AI Station, bundled Linux root, and sibling QwenStation installs."""
    candidates: list[Path] = []
    env_dir = os.environ.get("AI_STATION_Q27_DIR") or os.environ.get("QWEN_STATION_Q27_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    managed = runtime_store.selected(own_prefix, "q27")
    if managed:
        candidates.append(managed)
    candidates.append(own_prefix / "engine" / "q27")
    bundled_root = installer.installed_app_root()
    if bundled_root is not None:
        candidates.append(bundled_root / "q27")
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "engine" / "q27")
    for base in candidates:
        if q27_library_path(base).is_file() and q27_server_path(base).is_file():
            return base
    return None


def is_checkpoint_complete(folder: Path) -> bool:
    from .basalt_ista import safetensors_header

    try:
        config_path = folder / "config.json"
        if not config_path.is_file() or config_path.stat().st_size > 4 << 20:
            return False
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not config:
            return False
        index = folder / "model.safetensors.index.json"
        if not os.path.lexists(index):
            safetensors_header(folder / "model.safetensors")
            return True
        if not index.is_file() or index.stat().st_size > 64 << 20:
            return False
        data = json.loads(index.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        shards: dict[str, set[str]] = {}
        for name, shard in weight_map.items():
            if (not name or not isinstance(shard, str) or not shard.endswith(".safetensors")
                    or any(char in shard for char in "/\\:")):
                return False
            shards.setdefault(shard, set()).add(name)
        return all(names <= safetensors_header(folder / shard)[1].keys() for shard, names in shards.items())
    except (OSError, ValueError, RecursionError):
        return False


def find_checkpoint_dir(own_models_dir: Path, dir_name: str) -> Path | None:
    """Locate a complete safetensors checkpoint in-place across AI Station and sibling folders."""
    candidates = [own_models_dir / dir_name]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "models" / dir_name)
    for mdir in discover_sibling_assets()["model_dirs"]:
        candidates.append(mdir / dir_name)
    if os.name == "nt":
        candidates.append(Path(r"\\wsl.localhost\QwenStation\opt\qwen-station\models") / dir_name)
    for cand in candidates:
        try:
            if is_checkpoint_complete(cand):
                return cand
        except OSError:
            continue
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_windows_q27(archive: Path, dest: Path, cancelled=None) -> None:
    staging = dest.with_name(dest.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    staging_root = staging.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        names = [n for n in zf.namelist() if n]
        for n in names:
            parts = n.replace("\\", "/").split("/")
            if n.startswith(("/", "\\")) or ".." in parts:
                shutil.rmtree(staging, ignore_errors=True)
                raise ValueError(f"Unsafe path in archive: {n}")
        roots = {n.split("/", 1)[0] for n in names}
        only_root = next(iter(roots)) if len(roots) == 1 else ""
        strip_prefix = f"{only_root}/" if only_root not in ("", ".", "..") else ""
        for info in zf.infolist():
            if cancelled and cancelled():
                shutil.rmtree(staging, ignore_errors=True)
                raise InterruptedError("Setup cancelled")
            rel = info.filename
            if strip_prefix and rel.startswith(strip_prefix):
                rel = rel[len(strip_prefix):]
            if not rel or rel.endswith("/"):
                continue
            target = (staging / rel).resolve()
            if not target.is_relative_to(staging_root):
                shutil.rmtree(staging, ignore_errors=True)
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
    (staging / ".engine_version").write_text(f"q27-{Q27_VERSION}\n", encoding="utf-8")
    replace_dir_with_retry(staging, dest)


def _install_linux_q27_from_oci(prefix: Path, progress, cancelled, log) -> Path:
    """Download and extract the pinned native Linux q27 OCI layers (zero Docker required)."""
    engine_dir = prefix / "engine"
    engine_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = engine_dir / "q27-oci-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    q27_dir = engine_dir / "q27"

    tok_url = f"https://ghcr.io/token?service=ghcr.io&scope=repository:{Q27_OCI_REPO}:pull"
    token = ""
    blobs: list[Path] = []
    total_layers = len(Q27_OCI_LAYERS)
    for idx, digest in enumerate(Q27_OCI_LAYERS):
        if cancelled and cancelled():
            raise InterruptedError("Cancelled")
        hex_digest = digest.split(":", 1)[1]
        target = cache_dir / f"{hex_digest}.tar.gz"
        if not target.is_file() or _sha256_file(target) != hex_digest:
            if not token:
                req_tok = urllib.request.Request(tok_url, headers={"User-Agent": _USER_AGENT})
                with urllib.request.urlopen(req_tok, timeout=60) as resp:
                    token = str(json.load(resp)["token"])
            blob_url = f"https://ghcr.io/v2/{Q27_OCI_REPO}/blobs/{digest}"
            if log:
                log(f"Downloading native Linux q27 layer {idx + 1}/{total_layers} ({hex_digest[:12]})...")
            req = urllib.request.Request(
                blob_url,
                headers={"Authorization": f"Bearer {token}", "User-Agent": _USER_AGENT},
            )
            part = target.with_name(target.name + ".part")
            with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as out:
                while chunk := resp.read(_CHUNK_BYTES):
                    if cancelled and cancelled():
                        part.unlink(missing_ok=True)
                        raise InterruptedError("Cancelled")
                    out.write(chunk)
            actual = _sha256_file(part)
            if actual != hex_digest:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"q27 OCI layer {hex_digest[:12]} SHA-256 mismatch: got {actual[:12]}")
            os.replace(part, target)
        blobs.append(target)
        if progress:
            progress(idx + 1, total_layers)

    if log:
        log(f"Extracting native Linux q27 {Q27_VERSION} into {q27_dir} ...")
    staging = q27_dir.with_name(q27_dir.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=engine_dir) as tmp:
        stage = Path(tmp) / "oci"
        stage.mkdir(parents=True, exist_ok=True)
        for blob in blobs:
            if cancelled and cancelled():
                raise InterruptedError("Cancelled")
            with tarfile.open(blob, "r:*") as tf:
                if hasattr(tarfile, "tar_filter"):
                    tf.extractall(stage, filter="tar")
                else:
                    tf.extractall(stage)

        lib_dst = staging / "lib"
        app_dst = staging / "app"
        site_dst = staging / "site-packages"
        lib_dst.mkdir(parents=True, exist_ok=True)
        site_dst.mkdir(parents=True, exist_ok=True)

        src_lib = stage / "opt" / "q27"
        if not src_lib.is_dir():
            raise RuntimeError("Linux q27 OCI archive missing /opt/q27 libraries")
        for item in sorted(src_lib.iterdir()):
            dst = lib_dst / item.name
            if item.is_symlink():
                dst.symlink_to(os.readlink(item))
            elif item.is_file():
                shutil.copy2(item, dst)

        src_work = stage / "work"
        if not src_work.is_dir():
            raise RuntimeError("Linux q27 OCI archive missing /work frontend")
        shutil.copytree(
            src_work, app_dst, symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
        )

        src_site = stage / "opt" / "venv" / "lib" / "python3.12" / "site-packages"
        if src_site.is_dir():
            for item in sorted(src_site.iterdir()):
                if any(item.name.startswith(p) for p in _SITE_DROP_PREFIXES):
                    continue
                dst = site_dst / item.name
                if item.is_dir() and not item.is_symlink():
                    shutil.copytree(item, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                elif item.is_symlink():
                    dst.symlink_to(os.readlink(item))
                else:
                    shutil.copy2(item, dst)

        (staging / ".engine_version").write_text(f"q27-{Q27_VERSION}\n", encoding="utf-8")
        replace_dir_with_retry(staging, q27_dir)
    return q27_dir


def install_runtime(prefix: Path, progress, cancelled, log) -> Path:
    existing = find_runtime(prefix)
    if existing is not None:
        return existing
    if os.name != "nt":
        return _install_linux_q27_from_oci(prefix, progress, cancelled, log)
    engine_dir = prefix / "engine"
    engine_dir.mkdir(parents=True, exist_ok=True)
    q27_dir = engine_dir / "q27"
    archive = engine_dir / Q27_WIN_ARCHIVE
    if not archive.is_file() or _sha256_file(archive) != Q27_WIN_SHA256:
        log(f"Downloading {Q27_WIN_URL} ...")
        part = archive.with_name(archive.name + ".part")
        req = urllib.request.Request(Q27_WIN_URL, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(_CHUNK_BYTES):
                if cancelled and cancelled():
                    raise InterruptedError("Cancelled")
                out.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(done, total)
        actual = _sha256_file(part)
        if actual != Q27_WIN_SHA256:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"q27 archive SHA-256 mismatch: expected {Q27_WIN_SHA256[:12]}, got {actual[:12]}")
        os.replace(part, archive)
    log(f"Unpacking q27 {Q27_VERSION} into {q27_dir} ...")
    _extract_windows_q27(archive, q27_dir, cancelled=cancelled)
    return q27_dir


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": _USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def list_repo_files(repo: str, rev: str) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=60) as resp:
        entries = json.load(resp)
    files = []
    for entry in entries:
        if entry.get("type") != "file":
            continue
        rel = str(entry.get("path", ""))
        if not rel or rel.startswith(".") or "/." in rel:
            continue
        name = Path(rel).name
        if name not in _KEEP_NAMES and rel.lower().endswith(_SKIP_EXTENSIONS):
            continue
        lfs = entry.get("lfs") or {}
        files.append({
            "path": rel,
            "size": int(lfs.get("size") or entry.get("size") or 0),
            "sha256": str(lfs.get("oid") or ""),
        })
    return sorted(files, key=lambda item: item["path"])


def download_repo(
    repo: str,
    rev: str,
    target: Path,
    progress: Callable[[int, int], None] | None = None,
    log: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    retries: int = 5,
    include: dict[str, int] | None = None,
) -> None:
    """Resumable, SHA-256 checked download of a pinned Hugging Face revision using stdlib HTTP only."""
    files = list_repo_files(repo, rev)
    if include is not None:
        files = [item for item in files if item["path"] in include]
        if {item["path"]: item["size"] for item in files} != include:
            raise RuntimeError(f"Incomplete file manifest for {repo}@{rev}")
        if any(len(item["sha256"]) != 64 for item in files):
            raise RuntimeError(f"Missing SHA-256 in {repo}@{rev}")
    if not files:
        raise RuntimeError(f"No downloadable files found in {repo}@{rev}")
    target.mkdir(parents=True, exist_ok=True)
    total_bytes = sum(item["size"] for item in files)

    def current_done() -> int:
        acc = 0
        for item in files:
            dest = target / item["path"]
            part = dest.with_name(dest.name + ".part")
            if dest.is_file() and dest.stat().st_size == item["size"]:
                acc += item["size"]
            elif part.is_file():
                acc += min(part.stat().st_size, item["size"])
        return acc

    if progress:
        progress(current_done(), total_bytes)

    for item in files:
        if cancelled and cancelled():
            raise InterruptedError("Download cancelled")
        rel, expected_size, expected_sha = item["path"], item["size"], item["sha256"]
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size == expected_size:
            continue
        part = dest.with_name(dest.name + ".part")
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(rel)}"
        if log:
            log(f"Downloading {rel} ({expected_size / 1e6:.1f} MB)")

        for attempt in range(1, retries + 1):
            if cancelled and cancelled():
                raise InterruptedError("Download cancelled")
            existing = part.stat().st_size if part.is_file() else 0
            if existing == expected_size and expected_sha and existing:
                if _sha256_file(part) == expected_sha:
                    os.replace(part, dest)
                    if progress:
                        progress(current_done(), total_bytes)
                    break
                part.unlink()
                existing = 0
            if existing > expected_size > 0:
                part.unlink(missing_ok=True)
                existing = 0
            headers = _hf_headers()
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing > 0 and status == 206) else "wb"
                    if mode == "wb":
                        existing = 0
                    last_tick = 0.0
                    with part.open(mode) as handle:
                        while True:
                            if cancelled and cancelled():
                                raise InterruptedError("Download cancelled")
                            chunk = resp.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            handle.write(chunk)
                            existing += len(chunk)
                            now = time.monotonic()
                            if progress and (now - last_tick >= 0.4 or existing >= expected_size):
                                last_tick = now
                                progress(current_done(), total_bytes)
                if expected_size > 0 and part.stat().st_size != expected_size:
                    raise OSError(f"Incomplete download of {rel}: got {part.stat().st_size} of {expected_size} bytes")
                if expected_sha and len(expected_sha) == 64:
                    actual_sha = _sha256_file(part)
                    if actual_sha != expected_sha:
                        part.unlink(missing_ok=True)
                        raise OSError(f"SHA-256 mismatch for {rel}: expected {expected_sha[:12]}, got {actual_sha[:12]}")
                os.replace(part, dest)
                if progress:
                    progress(current_done(), total_bytes)
                break
            except InterruptedError:
                raise
            except (OSError, urllib.error.URLError) as exc:
                if attempt >= retries:
                    raise RuntimeError(f"Failed to download {rel} after {retries} attempts: {exc}") from exc
                wait = min(30, 2 ** attempt)
                if log:
                    log(f"Download interrupted ({exc}); retrying {rel} in {wait}s (attempt {attempt}/{retries})...")
                time.sleep(wait)


def build_command(
    config,
    runtime_dir: Path,
    weights_dir: Path,
    draft_dir: Path | None,
    *,
    context: int,
    subagent_context: int = 0,
    gpu_index: int | None = None,
) -> tuple[list[str], dict[str, str]]:
    python = q27_python_path(runtime_dir, sys.executable)
    runner = resource_path("engines/q27_runner.py")
    spec_mode = config.q27_spec if config.spec_enabled else "none"
    args = [str(python), str(runner), "--runtime-dir", str(runtime_dir)]
    if draft_dir is not None and spec_mode != "none":
        args.extend(["--draft-dir", str(draft_dir)])
    args.extend([
        "--host", config.bind_host,
        "--port", str(config.api_port),
        "--max-tokens", str(context),
        "--kv-dtype", config.q27_kv,
        "--spec", spec_mode,
        "--weights", str(weights_dir),
        "--max-seqs", str(max(1, min(8, int(config.slots)))),
    ])
    if config.extra_args.strip():
        args.extend(shlex.split(config.extra_args.strip(), posix=os.name != "nt"))

    env = dict(os.environ)
    env.pop("AI_STATION_API_KEY", None)
    env.pop("QWEN_STATION_API_KEY", None)
    env["SERVED_MODEL_NAME"] = MODEL_ID
    env["AI_STATION_SUBAGENT_MODEL"] = SUBAGENT_MODEL_ID
    if subagent_context > 0:
        env["AI_STATION_MAIN_FIRST"] = "1"
        env["AI_STATION_SUBAGENT_CONTEXT"] = str(subagent_context)
    else:
        env["AI_STATION_MAIN_FIRST"] = "0"
        env["AI_STATION_SUBAGENT_CONTEXT"] = "0"
    env["VISION"] = "host" if config.vision else "off"
    env["MAX_TOKENS_FIT"] = "1" if config.fit_context else "0"
    env["Q27_ACT_A4X2"] = "decode"
    env["PYTHONUNBUFFERED"] = "1"
    if config.api_key:
        env["AI_STATION_API_KEY"] = config.api_key
    if gpu_index is not None:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if os.name != "nt":
        lib_dir = runtime_dir / "lib"
        extra_libs = [lib_dir] if lib_dir.is_dir() else []
        ld_val = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), *extra_libs)
        if ld_val:
            env["LD_LIBRARY_PATH"] = ld_val
    if config.extra_env.strip():
        for pair in config.extra_env.strip().split():
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k:
                    env[k] = v
    return args, env
