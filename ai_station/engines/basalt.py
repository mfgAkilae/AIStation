"""Station-managed Basalt 0.7.3 runtime (NVFP4, MXFP8, ISTA GSQ-RCO) and Basalt 0.6.2 Looped-Qwen4 runtime."""

from __future__ import annotations

import os
import shlex
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from ..config import discover_sibling_assets
from . import basalt_ista
from .runtime_download import download_verified, replace_dir_with_retry

KEY = "qwen4-basalt"
KEY_MXFP8 = "qwen4-basalt-mxfp8"
KEY_ISTA_IQ3 = "qwen4-basalt-ista-iq3xxs"
KEY_ISTA_IQ2 = "qwen4-basalt-ista-iq2s"
ISTA_KEYS = (KEY_ISTA_IQ3, KEY_ISTA_IQ2)
KEYS = (KEY, KEY_MXFP8, KEY_ISTA_IQ3, KEY_ISTA_IQ2)

ENGINE = "Basalt 0.7.3"
BUILD = "basalt-0.7.3"
RELEASE = "https://github.com/jesdga95/basalt/releases/download/v0.7.3"
ARCHIVE_NAMES = {
    "windows": "basalt-v0.7.3-windows-x64.zip",
    "linux": "basalt-v0.7.3-linux-x64.tar.gz",
}
ARCHIVE_HASHES = {
    "windows": "7da2e73c36262bec8d7d320eea5ac13eb8257989ff031332bd4975535ab11fbb",
    "linux": "800395a6520157e02096d397548e8da0f492077e13b4c8fbc409659132852a3",
}

# Pinned Basalt 0.6.2 build: required for Looped-Qwen4 (recurrent depth T=2/T=3/LoopCD) and
# supplies the self-contained Windows Python 3.14 + pinned vendor/ dependencies shared by v0.7.3.
LOOP_ENGINE = "Basalt 0.6.2 (Looped-Qwen4)"
LOOP_BUILD = "basalt-0.6.2-21e0661f-station3"
LOOP_RELEASE = "https://github.com/mfgAkilae/QwenStation/releases/download/runtime-basalt-0.6.2-station3"
LOOP_ARCHIVE_HASHES = {
    "windows": "7025b4d75325cf3964ed10a55fee60081c0b370e67df001492a4a61731daf47e",
    "linux": "19dbb0fcc673e8f6bffa5796d05e862e665e890999cbbe3ab9cbeea829dca101",
}

# Official calibrated Qwen4-35B-A3B Basalt 0.7.x packs (jesdga/Qwen4-35B-A3B-Basalt):
# both carry DFlash-2 + Dec-7 MTP drafters, int8 output head, and vision tower.
PACK_REPO = "jesdga/Qwen4-35B-A3B-Basalt"
PACK_REV = "fde27ca96fb02865c677d689a453ae23e826ddfb"
PACK_DIR = "Qwen4-35B-A3B-Basalt"

PACK = "Qwen4-35B-A3B-NVFP4.basalt"
PACK_SIZE = 34_384_266_513
PACK_SHA256 = "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"

MXFP8_PACK = "Qwen4-35B-A3B-MXFP8.basalt"
MXFP8_PACK_SIZE = 61_871_688_510
MXFP8_PACK_SHA256 = "70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6"

# Legacy 0.6.2-compatible NVFP4 pack (zero-copy reused if already on disk; also required by Looped-Qwen4).
LEGACY_PACK_REPO = "kaushikvira/Qwen4-35B-A3B-nvfp4-basalt"
LEGACY_PACK_REV = "82f9c4ad6810cf1fea32dc97f7853e3412e8e187"
LEGACY_PACK_DIR = "Qwen4-35B-A3B-NVFP4-Basalt"
LEGACY_PACK_SIZE = 45_371_275_429

# Locally built ISTA GSQ-RCO native Basalt 0.7.3 packs (pure-Python + NumPy conversion from ISTA GGUFs):
# bit-identical ISTA routed experts + Q8_0 PLE + Dec-7 MTP (+ grafted DFlash-2 & vision when available).
ISTA_IQ3_PACK = "Qwen4-35B-A3B-ISTA-IQ3_XXS.basalt"
ISTA_IQ3_EST_SIZE = 38_700_000_000
ISTA_IQ2_PACK = "Qwen4-35B-A3B-ISTA-IQ2_S.basalt"
ISTA_IQ2_EST_SIZE = 36_500_000_000

PACKS: dict[str, dict] = {
    KEY: {
        "file": PACK,
        "size": PACK_SIZE,
        "sha256": PACK_SHA256,
        "repo": PACK_REPO,
        "rev": PACK_REV,
        "dir": PACK_DIR,
        "legacy_sizes": (LEGACY_PACK_SIZE,),
        "legacy_dirs": (LEGACY_PACK_DIR,),
        "ram_min_gib": 40.0,
        "legacy_ram_min_gib": 48.0,
        "placement_ram_gib": {"ram": 42.0, "ssd": 6.0},
        "vram_reserve_mib": 700,
        "default_kv": "nvfp4",
        "min_total_mib": 28_000,
        "min_free_mib": 10_000,
        "est_vram_gib": 26.5,
        "ram_thresh_gib": 48.0,
    },
    KEY_MXFP8: {
        "file": MXFP8_PACK,
        "size": MXFP8_PACK_SIZE,
        "sha256": MXFP8_PACK_SHA256,
        "repo": PACK_REPO,
        "rev": PACK_REV,
        "dir": PACK_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (LEGACY_PACK_DIR,),
        "ram_min_gib": 48.0,
        "legacy_ram_min_gib": 48.0,
        "placement_ram_gib": {"ram": 50.0, "ssd": 14.0},
        "vram_reserve_mib": 512,
        "default_kv": "int8",
        "default_context": 262_144,
        "default_drafter": "mtp",
        "min_total_mib": 28_000,
        "min_free_mib": 12_000,
        "est_vram_gib": 29.0,
        "ram_thresh_gib": 56.0,
    },
    KEY_ISTA_IQ3: {
        "file": ISTA_IQ3_PACK,
        "size": ISTA_IQ3_EST_SIZE,
        "sha256": "",
        "repo": "",
        "rev": "",
        "dir": PACK_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (LEGACY_PACK_DIR,),
        "source_ista_key": "qwen4-ista-iq3xxs",
        "ram_min_gib": 32.0,
        "legacy_ram_min_gib": 32.0,
        "placement_ram_gib": {"ram": 26.0, "ssd": 6.0},
        "vram_reserve_mib": 700,
        "default_kv": "nvfp4",
        "default_drafter": "mtp",
        "min_total_mib": 14_500,
        "min_free_mib": 10_000,
        "est_vram_gib": 18.5,
        "ram_thresh_gib": 36.0,
    },
    KEY_ISTA_IQ2: {
        "file": ISTA_IQ2_PACK,
        "size": ISTA_IQ2_EST_SIZE,
        "sha256": "",
        "repo": "",
        "rev": "",
        "dir": PACK_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (LEGACY_PACK_DIR,),
        "source_ista_key": "qwen4-ista-iq2s",
        "ram_min_gib": 32.0,
        "legacy_ram_min_gib": 32.0,
        "placement_ram_gib": {"ram": 26.0, "ssd": 6.0},
        "vram_reserve_mib": 700,
        "default_kv": "nvfp4",
        "default_drafter": "mtp",
        "min_total_mib": 10_500,
        "min_free_mib": 8_000,
        "est_vram_gib": 16.0,
        "ram_thresh_gib": 36.0,
    },
}

MEMORY_MODES = ("auto", "ram", "ssd")
LOOP_MODES = ("off", "t2", "t3", "t3_cd")
KV_MODES = ("auto", "int8", "nvfp4")
DRAFTER_MODES = ("auto", "dflash2", "mtp")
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


def is_mxfp8(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() == KEY_MXFP8


def is_ista_basalt(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in ISTA_KEYS


def ista_source_key(model_id: str | None) -> str:
    mid = str(model_id or "").strip().lower()
    return str(PACKS.get(mid, {}).get("source_ista_key") or "")


def pack_spec(model_id: str | None = None) -> dict:
    mid = str(model_id or "").strip().lower()
    return PACKS.get(mid, PACKS[KEY])


def is_legacy_nvfp4_pack(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.is_file() and path.stat().st_size == LEGACY_PACK_SIZE
    except OSError:
        return False


def is_v073_runtime(root: Path | None) -> bool:
    if root is None:
        return True
    name = root.name.lower()
    return not name.startswith("basalt-0.6")


def effective_drafter(
    config,
    *,
    model_id: str | None = None,
    is_v073: bool | None = None,
) -> str:
    """Resolve effective Basalt 0.7.3 speculative drafter ('dflash2', 'mtp', or 'none').

    - On NVFP4 (100% experts in 32 GB VRAM): DFlash-2 delivers peak decode (up to 1,177 tok/s struct).
    - On MXFP8 (8-bit experts spill partially to RAM on 32 GB): Dec-7 MTP saves ~500 MiB VRAM over
      DFlash-2, keeping ~200 more 8-bit experts GPU-resident (+18-20% conv/prose decode on RTX 5090).
    - On ISTA GSQ-RCO (IQ3_XXS / IQ2_S): Dec-7 MTP beats DFlash-2 across conv/struct/prose AND works
      out-of-the-box in standalone conversions without needing a grafted base pack.
    """
    if not getattr(config, "spec_enabled", True):
        return "none"
    loop_on = getattr(config, "basalt_loop", "off") != "off"
    v073 = (not loop_on) if is_v073 is None else bool(is_v073)
    if not v073:
        return "mtp"
    raw = str(getattr(config, "basalt_drafter", "auto") or "auto").strip().lower()
    if raw in ("dflash2", "mtp"):
        return raw
    mid = model_id or getattr(config, "model", KEY)
    return "mtp" if (is_mxfp8(mid) or is_ista_basalt(mid)) else "dflash2"


def effective_context(config, *, model_id: str | None = None) -> int:
    """Resolve effective Basalt --max-context.

    Auto (`context_size == 0`) uses 1M on NVFP4 (100% VRAM resident) and 256K on MXFP8 INT8
    (saving ~1.1 GiB draft KV + ~7 GiB host RAM for +10% higher conv decode on RTX 5090;
    choose Max Context or set context=1048576 for full 1M on MXFP8).
    """
    req = int(getattr(config, "context_size", 0) or 0)
    if req > 0:
        return max(8192, min(1_048_576, req))
    mid = model_id or getattr(config, "model", KEY)
    if is_mxfp8(mid) and str(getattr(config, "autotune_mode", "balanced") or "balanced").lower() != "max_context":
        return int(PACKS[KEY_MXFP8].get("default_context", 262_144))
    return 1_048_576


def effective_kv(
    config,
    slots: int | None = None,
    *,
    model_id: str | None = None,
    is_v073: bool | None = None,
) -> str:
    """Resolve effective Basalt --kv dtype.

    Basalt 0.7.3 runs resident NVFP4 KV on tensor-core attention across both solo and batched
    multi-slot windows (up to 64 slots), beating INT8 in both speed and VRAM on NVFP4 packs.
    For MXFP8 (Max Precision), Auto picks INT8 KV (near-FP16 KLD, +0.001 vs FP16).
    Legacy Basalt 0.6.2 (used for Looped-Qwen4) requires INT8 for batched multi-slot runs.
    """
    mode = str(getattr(config, "basalt_kv", "auto") or "auto").strip().lower()
    if mode in ("int8", "nvfp4"):
        return mode
    mid = model_id or getattr(config, "model", KEY)
    if is_mxfp8(mid):
        return "int8"
    loop_on = getattr(config, "basalt_loop", "off") != "off"
    v073 = (not loop_on) if is_v073 is None else bool(is_v073)
    if v073:
        return "nvfp4"
    n_slots = max(1, min(4, int(config.slots if slots is None else slots)))
    return "int8" if n_slots > 1 else "nvfp4"


# Host RAM Basalt holds besides parked conversations (default NVFP4 profile; MXFP8 uses PACKS[KEY_MXFP8]).
PLACEMENT_RAM_GIB = {"ram": 42.0, "ssd": 6.0}
OS_HEADROOM_GIB = 16.0
CONVERSATION_CACHE_AUTO_MAX_GIB = 32
CONVERSATION_CACHE_MIN_GIB = 2


def ram_beside_model_gib(host_ram_gib: float, placement: str, *, model_id: str | None = None) -> float:
    """Host RAM left after Basalt's own footprint for this placement and a 16 GiB OS headroom."""
    table = pack_spec(model_id)["placement_ram_gib"]
    return host_ram_gib - table.get(placement, table["ram"]) - OS_HEADROOM_GIB


def conversation_cache_gib(config, host_ram_gib: float, placement: str, *, model_id: str | None = None) -> int:
    """GiB of RAM for parked conversations (Basalt's --conversation-cache-mib); 0 turns the cache off."""
    setting = int(getattr(config, "basalt_conversation_cache_gib", -1))
    if setting >= 0:
        return setting
    if host_ram_gib <= 0:
        return 0
    budget = min(
        CONVERSATION_CACHE_AUTO_MAX_GIB,
        int(ram_beside_model_gib(host_ram_gib, placement, model_id=model_id) // 4),
    )
    return budget if budget >= CONVERSATION_CACHE_MIN_GIB else 0


def conversation_cache_slots(gib: int) -> int:
    """Parked conversations the budget holds; a 38K-token conversation took about 0.6 GiB."""
    return max(4, min(16, gib // 2))


def needs_loop_build(config, model_id: str | None = None) -> bool:
    """Return True when the Looped-Qwen4 Basalt 0.6.2-station3 runtime is required."""
    mid = model_id or getattr(config, "model", "")
    if is_mxfp8(mid) or is_ista_basalt(mid):
        return False
    return getattr(config, "basalt_loop", "off") != "off"


def needs_pinned_build(config, model_id: str | None = None) -> bool:
    """Alias for `needs_loop_build` (v0.7.3 handles multi-slot natively without station3)."""
    return needs_loop_build(config, model_id=model_id)


def engine_label_for(*, need_loop: bool = False) -> str:
    return LOOP_ENGINE if need_loop else ENGINE


def binary(root: Path) -> Path:
    return root / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")


def _has_core(root: Path) -> bool:
    return binary(root).is_file() and (root / "serve/server.py").is_file()


def _has_py_env(root: Path) -> bool:
    return (
        (root / "vendor/numpy/__init__.py").is_file()
        and (os.name != "nt" or (root / "python/python.exe").is_file())
    )


def _complete(root: Path) -> bool:
    return _has_core(root) and _has_py_env(root)


def find_py_env(own_prefix: Path, runtime_root: Path | None = None) -> Path | None:
    """Locate the bundled Python 3.14 + pinned vendor/ environment for Basalt's HTTP server."""
    if runtime_root is not None and _has_py_env(runtime_root):
        return runtime_root
    roots = [own_prefix, *discover_sibling_assets()["qwen_prefixes"]]
    for root in roots:
        cand = root / "engine" / LOOP_BUILD
        if _has_py_env(cand):
            return cand
    for root in roots:
        eng = root / "engine"
        if not eng.is_dir():
            continue
        for cand in sorted(eng.glob("basalt-*"), reverse=True):
            if _has_py_env(cand):
                return cand
    return None


def find_runtime(own_prefix: Path, *, need_loop: bool = False) -> Path | None:
    """Locate the Basalt runtime in AI Station's own prefix or sibling QwenStation prefixes.

    When `need_loop` is True, requires `LOOP_BUILD` (`basalt-0.6.2-21e0661f-station3`).
    Otherwise requires `BUILD` (`basalt-0.7.3`) together with a usable Python/vendor environment.
    """
    roots = [own_prefix, *discover_sibling_assets()["qwen_prefixes"]]
    if need_loop:
        for root in roots:
            cand = root / "engine" / LOOP_BUILD
            if _complete(cand):
                return cand
        return None
    for root in roots:
        cand = root / "engine" / BUILD
        if _has_core(cand) and find_py_env(own_prefix, cand) is not None:
            return cand
    for root in roots:
        eng = root / "engine"
        if not eng.is_dir():
            continue
        for cand in sorted(eng.glob("basalt-*"), reverse=True):
            if is_v073_runtime(cand) and _has_core(cand) and find_py_env(own_prefix, cand) is not None:
                return cand
    return None


def ready(own_prefix: Path, *, need_loop: bool = False) -> bool:
    return find_runtime(own_prefix, need_loop=need_loop) is not None


def _pack_search_dirs(own_models_dir: Path, model_id: str) -> list[Path]:
    spec = pack_spec(model_id)
    folder_names = [spec["dir"], *spec.get("legacy_dirs", ())]
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            candidates.append(p)

    for fname in folder_names:
        _add(own_models_dir / fname)
    _add(own_models_dir)
    sibs = discover_sibling_assets()
    for sib in sibs["qwen_prefixes"]:
        for fname in folder_names:
            _add(sib / "models" / fname)
        _add(sib / "models")
    for mdir in sibs["model_dirs"]:
        for fname in folder_names:
            _add(mdir / fname)
        _add(mdir)
    return candidates


def find_model_file(
    own_models_dir: Path,
    model_id: str = KEY,
    *,
    need_loop: bool = False,
) -> Path | None:
    """Locate a Basalt `.basalt` pack in-place across AI Station and sibling folders.

    For `qwen4-basalt` (NVFP4): prefers the calibrated 34.4 GB `jesdga` pack when running v0.7.3,
    and falls back zero-copy to the legacy 45.4 GB pack if already present. When `need_loop=True`,
    prefers the 0.6.2-compatible legacy pack.
    """
    spec = pack_spec(model_id)
    pack_name = spec["file"]
    dirs = _pack_search_dirs(own_models_dir, model_id)
    if is_ista_basalt(model_id):
        for folder in dirs:
            pack = folder / pack_name
            if basalt_ista.verify_pack_header(pack):
                return pack
        return None
    preferred_sizes = (
        (*spec["legacy_sizes"], spec["size"])
        if (need_loop and spec["legacy_sizes"])
        else (spec["size"], *spec["legacy_sizes"])
    )
    for expected_size in preferred_sizes:
        for folder in dirs:
            pack = folder / pack_name
            try:
                if pack.is_file() and pack.stat().st_size == expected_size:
                    return pack
            except OSError:
                continue
    return None


def find_base_pack_for_graft(own_models_dir: Path) -> Path | None:
    """Locate an existing official Basalt Qwen4 pack (MXFP8 or NVFP4) to graft DFlash-2 & vision from."""
    for cand_key in (KEY_MXFP8, KEY):
        found = find_model_file(own_models_dir, cand_key, need_loop=False)
        if found is not None:
            return found
    return None


def find_model_dir(
    own_models_dir: Path,
    model_id: str = KEY,
    *,
    need_loop: bool = False,
) -> Path | None:
    """Locate the folder containing the Basalt pack (backwards-compatible helper)."""
    found = find_model_file(own_models_dir, model_id=model_id, need_loop=need_loop)
    return found.parent if found is not None else None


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


def _extract_archive(archive: Path, stage: Path, cancelled) -> Path:
    """Extract a `.zip` or `.tar.gz` archive into `stage`, flattening a single top-level directory."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as packed:
            for entry in packed.infolist():
                if cancelled():
                    raise InterruptedError("Cancelled")
                packed.extract(entry, stage)
    else:
        with tarfile.open(archive, "r:*") as packed:
            for member in packed.getmembers():
                if cancelled():
                    raise InterruptedError("Cancelled")
                packed.extract(member, stage)
    children = [p for p in stage.iterdir() if not p.name.startswith(".")]
    if len(children) == 1 and children[0].is_dir() and _has_core(children[0]):
        return children[0]
    return stage


def _install_loop_runtime(prefix: Path, progress, cancelled, log) -> Path:
    found = find_runtime(prefix, need_loop=True)
    if found is not None:
        return found
    target = prefix / "engine" / LOOP_BUILD
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir()
        plat = "windows" if os.name == "nt" else "linux"
        archive = Path(temp) / f"{LOOP_BUILD}-{plat}-x64.zip"
        log(f"Downloading Basalt Python/Loop runtime for {plat} ({LOOP_ENGINE})")
        download_verified(f"{LOOP_RELEASE}/{archive.name}", archive, LOOP_ARCHIVE_HASHES[plat], progress, cancelled)
        log("Installing verified Basalt Python/Loop runtime")
        inner = _extract_archive(archive, stage, cancelled)
        if not _complete(inner):
            raise RuntimeError("The Basalt Python/Loop runtime archive is incomplete.")
        if os.name != "nt":
            for tool in (inner / "bin").iterdir():
                if tool.is_file():
                    tool.chmod(0o755)
        if cancelled():
            raise InterruptedError("Cancelled")
        replace_dir_with_retry(inner, target, is_complete=_complete)
    return target


def install(prefix: Path, progress, cancelled, log, *, need_loop: bool = False) -> Path:
    found = find_runtime(prefix, need_loop=need_loop)
    if found is not None:
        return found
    if need_loop:
        return _install_loop_runtime(prefix, progress, cancelled, log)

    # Ensure bundled Python + pinned vendor/ deps exist (zero-copy reused if station3 is already present).
    if find_py_env(prefix) is None:
        _install_loop_runtime(prefix, progress, cancelled, log)
        if cancelled():
            raise InterruptedError("Cancelled")

    target = prefix / "engine" / BUILD
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir()
        plat = "windows" if os.name == "nt" else "linux"
        archive_name = ARCHIVE_NAMES[plat]
        archive = Path(temp) / archive_name
        log(f"Downloading Basalt runtime for {plat} ({ENGINE})")
        download_verified(f"{RELEASE}/{archive_name}", archive, ARCHIVE_HASHES[plat], progress, cancelled)
        log(f"Installing verified {ENGINE} runtime")
        inner = _extract_archive(archive, stage, cancelled)
        if not _has_core(inner):
            raise RuntimeError(f"The {ENGINE} runtime archive is incomplete.")
        if os.name != "nt":
            for tool in (inner / "bin").iterdir():
                if tool.is_file():
                    tool.chmod(0o755)
        if cancelled():
            raise InterruptedError("Cancelled")
        replace_dir_with_retry(inner, target, is_complete=_has_core)
    return target


def build_command(
    config,
    runtime_root: Path,
    model_folder: Path,
    bootstrap: Path,
    *,
    model_id: str,
    model_key: str = KEY,
    pack_path: Path | None = None,
    py_env_root: Path | None = None,
    free_mib: float | None = None,
    gpu_index: int | None = None,
    cuda_lib_dir: Path | None = None,
    conversation_cache_gib: int = 0,
    vram_reserve_mib: int | None = None,
) -> tuple[list[str], dict[str, str]]:
    root = runtime_root.resolve()
    py_root = py_env_root.resolve() if py_env_root is not None else root
    if os.name == "nt":
        py_cand = root / "python/python.exe"
        if not py_cand.is_file():
            py_cand = py_root / "python/python.exe"
        python = py_cand
    else:
        python = Path(sys.executable)

    spec = pack_spec(model_key)
    resolved_pack = (pack_path or (model_folder / spec["file"])).resolve()
    ista_pack = is_ista_basalt(model_key)
    loop_mode = "off" if (is_mxfp8(model_key) or ista_pack) else getattr(config, "basalt_loop", "off")
    loop_profile = LOOP_PROFILES.get(loop_mode) or LOOP_PROFILES["off"]
    adapter = find_loop_adapter_path(config.resolved_models_dir(), loop_mode) if loop_mode != "off" else None
    v073 = is_v073_runtime(root) and adapter is None

    slots = max(1, min(4, int(config.slots)))
    kv_mode = effective_kv(config, slots, model_id=model_key, is_v073=v073)
    max_ctx = effective_context(config, model_id=model_key)
    reserve_arg = (
        int(vram_reserve_mib)
        if vram_reserve_mib is not None
        else (spec["vram_reserve_mib"] if v073 else 1024)
    )
    pack_secs = basalt_ista.pack_sections(resolved_pack) if (ista_pack and resolved_pack.is_file()) else set()

    args = [
        str(python), "-I", "-B", "-u", str(bootstrap), str(root), config.basalt_memory,
        "--engine-bin", str(binary(root)), "--model", str(resolved_pack),
        "--alias", model_id, "--host", config.bind_host, "--port", str(config.api_port),
        "--gpu", "0", "--max-running", str(slots), "--max-context", str(max_ctx),
    ]
    if not config.spec_enabled:
        args.extend(["--spec", "0"])
    elif not v073:
        args.extend(["--spec", "8"])
    else:
        raw_drafter = str(getattr(config, "basalt_drafter", "auto") or "auto").strip().lower()
        eff_drafter = effective_drafter(config, model_id=model_key, is_v073=v073)
        if ista_pack and eff_drafter == "dflash2" and pack_secs and "dflash2" not in pack_secs:
            eff_drafter = "mtp"
        # Pass explicit --drafter when overridden OR on MXFP8 / ISTA auto (Dec-7 MTP delivers peak decode);
        # leave omitted for NVFP4 auto so Basalt 0.7.3 picks DFlash-2 on calibrated packs and MTP on legacy packs.
        if raw_drafter in ("dflash2", "mtp") or ((is_mxfp8(model_key) or ista_pack) and eff_drafter == "mtp"):
            args.extend(["--drafter", eff_drafter])

    want_vision = bool(config.vision)
    if ista_pack and want_vision and pack_secs and "vision/mmproj" not in pack_secs:
        want_vision = False
    args.extend([
        "--kv", kv_mode,
        "--vision", "dynamic" if want_vision else "off",
        "--vram-reserve-mib", str(reserve_arg),
    ])

    if adapter is not None:
        args.extend(["--loop-adapter", str(adapter.resolve())])
        if loop_profile["omega"] > 0.0:
            args.extend(["--loop-cd-omega", f"{loop_profile['omega']:.2f}"])

    if conversation_cache_gib > 0:
        args.extend([
            "--conversation-cache-mib", str(conversation_cache_gib * 1024),
            "--conversation-cache-slots", str(conversation_cache_slots(conversation_cache_gib)),
        ])

    # Legacy 0.6.2 required an explicit --expert-cache + --diag-fixed-experts cap to avoid WDDM
    # spillover. Basalt 0.7.3 queries NVML free VRAM natively on WDDM and relies on adaptive expert
    # swapping (especially critical for MXFP8's ~86% GPU / 14% RAM split).
    if not v073 and free_mib is not None:
        reserve_mib = 6656 if adapter is not None else 6144
        cache_slots = max(1, (int(free_mib) - reserve_mib) * 16 // 27)
        if cache_slots < 10240:
            args.extend(["--expert-cache", str(cache_slots), "--diag-fixed-experts"])

    extra_raw = str(getattr(config, "extra_args", "") or "").strip()
    if extra_raw:
        args.extend(shlex.split(extra_raw, posix=os.name != "nt"))

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if cuda_lib_dir is not None and cuda_lib_dir.is_dir():
        path_key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[path_key] = os.pathsep.join(filter(None, (str(cuda_lib_dir.resolve()), env.get(path_key))))
    if py_root != root and (py_root / "vendor").is_dir():
        env["AI_STATION_BASALT_VENDOR"] = str((py_root / "vendor").resolve())
    else:
        env.pop("AI_STATION_BASALT_VENDOR", None)
    ram_min = spec["legacy_ram_min_gib"] if is_legacy_nvfp4_pack(resolved_pack) else spec["ram_min_gib"]
    env["AI_STATION_BASALT_RAM_MIN_GIB"] = f"{ram_min:.0f}"
    if config.api_key:
        env["AI_STATION_BASALT_API_KEY"] = config.api_key
    else:
        env.pop("AI_STATION_BASALT_API_KEY", None)
        env.pop("QWEN_STATION_BASALT_API_KEY", None)
    extra_env_raw = str(getattr(config, "extra_env", "") or "").strip()
    if extra_env_raw:
        for pair in extra_env_raw.split():
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k:
                    env[k] = v
    return args, env
