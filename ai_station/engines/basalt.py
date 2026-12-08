"""Station-managed Basalt 0.6.2 runtime and Looped-Qwen4 adapters (reuses QwenStation if present)."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from ..config import discover_sibling_assets
from .runtime_download import download_verified, replace_dir_with_retry

KEY = "qwen4-basalt"
ENGINE = "Basalt 0.6.2"
BUILD = "basalt-0.6.2-21e0661f-station3"
RELEASE = "https://github.com/mfgAkilae/QwenStation/releases/download/runtime-basalt-0.6.2-station3"
ARCHIVE_HASHES = {
    "windows": "7025b4d75325cf3964ed10a55fee60081c0b370e67df001492a4a61731daf47e",
    "linux": "19dbb0fcc673e8f6bffa5796d05e862e665e890999cbbe3ab9cbeea829dca101",
}
PACK = "Qwen4-35B-A3B-NVFP4.basalt"
PACK_SIZE = 45_371_275_429
PACK_REPO = "kaushikvira/Qwen4-35B-A3B-nvfp4-basalt"
PACK_REV = "82f9c4ad6810cf1fea32dc97f7853e3412e8e187"
PACK_DIR = "Qwen4-35B-A3B-NVFP4-Basalt"

MEMORY_MODES = ("auto", "ram", "ssd")
LOOP_MODES = ("off", "t2", "t3", "t3_cd")
KV_MODES = ("auto", "int8", "nvfp4")
LOOP_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
LOOP_REV = "7b08957d6bf36562a825e3c248285c37f6c361b6"
LOOP_DIR = "Looped-Qwen4-35B-A3B"
LOOP_ADAPTER_FILES = {
    "t2": {
        "loop_adapter_mlx.safetensors": (
            "mlx/default_t2/loop_adapter_mlx.safetensors",
            23_891_136,
            "28aa4d1c8d8d84ed565f085655266cd8eec67f3443075084d631f21185e227ee",
        ),
        "loop_adapter_mlx.json": (
            "mlx/default_t2/loop_adapter_mlx.json",
            800,
            "1a1b2dd98be781d75f17925f34158923ceb97c9800d9db93b2c017391a99465d",
        ),
    },
    "t3": {
        "loop_adapter_mlx.safetensors": (
            "mlx/default_t3/loop_adapter_mlx.safetensors",
            24_515_568,
            "524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a",
        ),
        "loop_adapter_mlx.json": (
            "mlx/default_t3/loop_adapter_mlx.json",
            800,
            "d36b1297fc699a221ba3269c023b03183d043be8967cba5bbca935e00ff31efe",
        ),
    },
}
LOOP_PROFILES = {
    "off": {"label": "Off (T=1)", "short": "", "tier": "", "omega": 0.0,
            "note": "Base Qwen4-35B-A3B speed (no recurrent passes)."},
    "t2": {"label": "Deep (T=2)", "short": "Recurrent T=2", "tier": "t2", "omega": 0.0,
           "note": "2 passes over layers 12-27 (~24 MB adapter, ~1.4x compute)."},
    "t3": {"label": "Max (T=3)", "short": "Recurrent T=3", "tier": "t3", "omega": 0.0,
           "note": "3 passes over layers 12-27 (~24.5 MB adapter, ~1.8x compute)."},
    "t3_cd": {"label": "Max + LoopCD (T=3, ω=0.15)", "short": "Recurrent T=3 + LoopCD", "tier": "t3", "omega": 0.15,
              "note": "3 passes + LoopCD-Hidden contrastive extrapolation for strongest reasoning."},
}


def effective_kv(config, slots: int | None = None) -> str:
    """Resolve effective Basalt --kv dtype.

    Basalt's batched multi-slot attention kernels require INT8 (or resident FP16), whereas NVFP4
    runs slots sequentially on the solo path. In 'auto' mode, pick INT8 for >1 slot so all active
    slots batch in one pass, and NVFP4 for single-slot runs to halve KV VRAM footprint.
    """
    mode = str(getattr(config, "basalt_kv", "auto") or "auto").strip().lower()
    if mode in ("int8", "nvfp4"):
        return mode
    n_slots = max(1, min(4, int(config.slots if slots is None else slots)))
    return "int8" if n_slots > 1 else "nvfp4"


# Host RAM Basalt holds besides parked conversations, measured on Qwen4 35B A3B: RAM placement keeps the
# 20.3 GiB n-gram table, 17.5 GB of resident experts and the 4 GiB checkpoint pool; SSD placement the pool.
PLACEMENT_RAM_GIB = {"ram": 42.0, "ssd": 6.0}
OS_HEADROOM_GIB = 16.0
CONVERSATION_CACHE_AUTO_MAX_GIB = 32
CONVERSATION_CACHE_MIN_GIB = 2


def ram_beside_model_gib(host_ram_gib: float, placement: str) -> float:
    """Host RAM left after Basalt's own footprint for this placement and a 16 GiB OS headroom."""
    return host_ram_gib - PLACEMENT_RAM_GIB.get(placement, PLACEMENT_RAM_GIB["ram"]) - OS_HEADROOM_GIB


def conversation_cache_gib(config, host_ram_gib: float, placement: str) -> int:
    """GiB of RAM for parked conversations (Basalt's --conversation-cache-mib); 0 turns the cache off.

    Without it, a conversation that loses its slot to another one reads its whole prompt again when it
    returns. Auto sizes the budget from total RAM so preview, dry-run and start agree: a quarter of what
    the model and a 16 GiB OS headroom leave, at most 32 GiB. Basalt parks only while 2.5 GiB of
    physical RAM stay free, so the budget is a ceiling, not a reservation.
    """
    setting = int(getattr(config, "basalt_conversation_cache_gib", -1))
    if setting >= 0:
        return setting
    if host_ram_gib <= 0:
        return 0
    budget = min(CONVERSATION_CACHE_AUTO_MAX_GIB, int(ram_beside_model_gib(host_ram_gib, placement) // 4))
    return budget if budget >= CONVERSATION_CACHE_MIN_GIB else 0


def conversation_cache_slots(gib: int) -> int:
    """Parked conversations the budget holds; a 38K-token conversation took about 0.6 GiB."""
    return max(4, min(16, gib // 2))


def needs_pinned_build(config) -> bool:
    """Return True when the pinned station3 runtime is required (Looped-Qwen4 or multi-slot)."""
    return getattr(config, "basalt_loop", "off") != "off" or max(1, int(getattr(config, "slots", 1))) > 1


def binary(root: Path) -> Path:
    return root / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")


def _complete(root: Path) -> bool:
    return (
        binary(root).is_file()
        and (root / "serve/server.py").is_file()
        and (root / "vendor/numpy/__init__.py").is_file()
        and (os.name != "nt" or (root / "python/python.exe").is_file())
    )


def find_runtime(own_prefix: Path, *, need_loop: bool = False) -> Path | None:
    """Locate Basalt runtime in AI Station's own prefix or any sibling QwenStation prefix.

    Prefers the pinned `BUILD` (with Looped-Qwen4 support). When `need_loop` is False, also reuses
    an existing complete `basalt-0.6.2-*` runtime from a sibling QwenStation install.
    """
    roots = [own_prefix, *discover_sibling_assets()["qwen_prefixes"]]
    for root in roots:
        cand = root / "engine" / BUILD
        if _complete(cand):
            return cand
    if not need_loop:
        for root in roots:
            eng = root / "engine"
            if not eng.is_dir():
                continue
            for cand in sorted(eng.glob("basalt-0.6.2-*"), reverse=True):
                if _complete(cand):
                    return cand
    return None


def ready(own_prefix: Path, *, need_loop: bool = False) -> bool:
    return find_runtime(own_prefix, need_loop=need_loop) is not None


def find_model_dir(own_models_dir: Path) -> Path | None:
    """Locate the Basalt pack in-place across AI Station and sibling QwenStation folders."""
    candidates = [own_models_dir / PACK_DIR]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "models" / PACK_DIR)
    for mdir in discover_sibling_assets()["model_dirs"]:
        candidates.append(mdir / PACK_DIR)
    for folder in candidates:
        pack = folder / PACK
        try:
            if pack.is_file() and pack.stat().st_size == PACK_SIZE:
                return folder
        except OSError:
            continue
    return None


def loop_adapter_dir(models_root: Path, mode: str) -> Path | None:
    tier = LOOP_PROFILES.get(mode, {}).get("tier", "")
    return models_root / LOOP_DIR / tier if tier else None


def find_loop_adapter_path(own_models_dir: Path, mode: str) -> Path | None:
    tier = LOOP_PROFILES.get(mode, {}).get("tier", "")
    if not tier:
        return None
    roots = [own_models_dir, *(sib / "models" for sib in discover_sibling_assets()["qwen_prefixes"])]
    for root in roots:
        folder = root / LOOP_DIR / tier
        if all((folder / name).is_file() and (folder / name).stat().st_size == size
               for name, (_, size, _) in LOOP_ADAPTER_FILES[tier].items()):
            return folder / "loop_adapter_mlx.safetensors"
    return None


def loop_adapter_ready(own_models_dir: Path, mode: str) -> bool:
    tier = LOOP_PROFILES.get(mode, {}).get("tier", "")
    if not tier:
        return True
    return find_loop_adapter_path(own_models_dir, mode) is not None


def install_loop_adapter(models_root: Path, mode: str, progress, cancelled, log) -> None:
    tier = LOOP_PROFILES.get(mode, {}).get("tier", "")
    if not tier or loop_adapter_ready(models_root, mode):
        return
    target = models_root / LOOP_DIR / tier
    target.parent.mkdir(parents=True, exist_ok=True)
    files = LOOP_ADAPTER_FILES[tier]
    total = sum(size for _, size, _ in files.values())
    done_before = 0
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / tier
        stage.mkdir()
        for local_name, (repo_path, size, digest) in files.items():
            if cancelled():
                raise InterruptedError("Cancelled")
            url = f"https://huggingface.co/{LOOP_REPO}/resolve/{LOOP_REV}/{repo_path}"
            log(f"Downloading Looped-Qwen4 adapter ({tier}/{local_name})")
            offset = done_before

            def _prog(cur, _tot, base=offset):
                if progress:
                    progress(base + cur, total)

            download_verified(url, stage / local_name, digest, _prog, cancelled)
            done_before += size
        if cancelled():
            raise InterruptedError("Cancelled")
        target.mkdir(parents=True, exist_ok=True)
        for local_name in files:
            os.replace(stage / local_name, target / local_name)


def install(prefix: Path, progress, cancelled, log, *, need_loop: bool = False) -> Path:
    found = find_runtime(prefix, need_loop=need_loop)
    if found is not None:
        return found
    target = prefix / "engine" / BUILD
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "runtime"
        plat = "windows" if os.name == "nt" else "linux"
        archive = Path(temp) / f"{BUILD}-{plat}-x64.zip"
        log(f"Downloading Basalt runtime for {plat} ({ENGINE})")
        download_verified(f"{RELEASE}/{archive.name}", archive, ARCHIVE_HASHES[plat], progress, cancelled)
        log("Installing verified Basalt runtime")
        with zipfile.ZipFile(archive) as packed:
            for entry in packed.infolist():
                if cancelled():
                    raise InterruptedError("Cancelled")
                packed.extract(entry, stage)
        if not _complete(stage):
            raise RuntimeError("The Basalt runtime archive is incomplete.")
        if os.name != "nt":
            for tool in (stage / "bin").iterdir():
                tool.chmod(0o755)
        if cancelled():
            raise InterruptedError("Cancelled")
        replace_dir_with_retry(stage, target, is_complete=_complete)
    return target


def build_command(
    config,
    runtime_root: Path,
    model_folder: Path,
    bootstrap: Path,
    *,
    model_id: str,
    free_mib: float | None = None,
    gpu_index: int | None = None,
    cuda_lib_dir: Path | None = None,
    conversation_cache_gib: int = 0,
) -> tuple[list[str], dict[str, str]]:
    root = runtime_root.resolve()
    python = root / "python/python.exe" if os.name == "nt" else Path(sys.executable)
    slots = max(1, min(4, int(config.slots)))
    kv_mode = effective_kv(config, slots)
    max_ctx = (
        max(8192, min(1_048_576, int(config.context_size)))
        if int(getattr(config, "context_size", 0) or 0) > 0
        else 1_048_576
    )
    args = [
        str(python), "-I", "-B", "-u", str(bootstrap), str(root), config.basalt_memory,
        "--engine-bin", str(binary(root)), "--model", str((model_folder / PACK).resolve()),
        "--alias", model_id, "--host", config.bind_host, "--port", str(config.api_port),
        "--gpu", "0", "--max-running", str(slots), "--max-context", str(max_ctx),
        "--spec", "0" if not config.spec_enabled else "8", "--kv", kv_mode,
        "--vision", "dynamic" if config.vision else "off", "--vram-reserve-mib", "1024",
    ]
    loop_mode = getattr(config, "basalt_loop", "off")
    loop_profile = LOOP_PROFILES.get(loop_mode) or LOOP_PROFILES["off"]
    adapter = find_loop_adapter_path(config.resolved_models_dir(), loop_mode)
    if adapter is not None:
        args.extend(["--loop-adapter", str(adapter.resolve())])
        if loop_profile["omega"] > 0.0:
            args.extend(["--loop-cd-omega", f"{loop_profile['omega']:.2f}"])

    if conversation_cache_gib > 0:
        args.extend([
            "--conversation-cache-mib", str(conversation_cache_gib * 1024),
            "--conversation-cache-slots", str(conversation_cache_slots(conversation_cache_gib)),
        ])

    if free_mib is not None:
        reserve_mib = 6656 if adapter is not None else 6144
        cache_slots = max(1, (int(free_mib) - reserve_mib) * 16 // 27)
        if cache_slots < 10240:
            args.extend(["--expert-cache", str(cache_slots), "--diag-fixed-experts"])

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if cuda_lib_dir is not None and cuda_lib_dir.is_dir():
        path_key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[path_key] = os.pathsep.join(filter(None, (str(cuda_lib_dir.resolve()), env.get(path_key))))
    if config.api_key:
        env["AI_STATION_BASALT_API_KEY"] = config.api_key
    else:
        env.pop("AI_STATION_BASALT_API_KEY", None)
        env.pop("QWEN_STATION_BASALT_API_KEY", None)
    return args, env
