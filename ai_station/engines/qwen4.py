"""Pinned llama.cpp b12977-nvfp4kv and b13083 (CUDA / Vulkan) runtimes and GGUF profiles for Qwen4 35B A3B."""

from __future__ import annotations

import math
import os
import shlex
import shutil
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

from ..config import discover_sibling_assets
from . import llamacpp as llamacpp_engine
from .runtime_download import download_verified, replace_dir_with_retry

MODEL_ID_BASE = "qwen4-35b-a3b"
TITLE = "Qwen4 35B A3B"
BUILD = "b12977"
RUNTIME = f"{BUILD}-nvfp4kv"
ENGINE = f"llama.cpp {BUILD} (NVFP4 KV)"
ENGINE_RELEASE = "https://github.com/mfgAkilae/QwenStation/releases/download/v3.0.0-q27.10"

ISTA_BUILD = "b13083"
ISTA_ENGINE = f"llama.cpp {ISTA_BUILD} (CUDA / Vulkan)"
ISTA_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{ISTA_BUILD}"
ISTA_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_REV = "5ad37d0645bfce69cab202c1077fad1243e25bed"
ISTA_DIR = "Qwen4-35B-A3B-ISTA-GSQ-RCO"
ISTA_IQ3_BASE = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
ISTA_IQ2_BASE = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
ISTA_PLE_Q8 = "Qwen4-35B-A3B-ngram-Q8_0.gguf"
ISTA_VISION = "mmproj-Qwen4-35B-A3B-BF16.gguf"

# local_name -> (remote_path, bytes, sha256)
ISTA_FILE_META: dict[str, tuple[str, int, str]] = {
    ISTA_IQ3_BASE: (
        ISTA_IQ3_BASE,
        15_537_914_144,
        "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
    ),
    ISTA_IQ2_BASE: (
        ISTA_IQ2_BASE,
        13_386_391_840,
        "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
    ),
    ISTA_PLE_Q8: (
        f"ngram/{ISTA_PLE_Q8}",
        21_760_487_616,
        "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
    ),
    ISTA_VISION: (
        ISTA_VISION,
        902_822_048,
        "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a",
    ),
}

NATIVE_CONTEXT = 1_048_576
CODING_TIMEOUT_SECONDS = 21_600
EXPERT_LAYERS = 40
MODES = ("coding", "coding-ram", "coding-agents", "throughput")
GIB = 1 << 30
# Qwen4 35B A3B hybrid KV cost: 10 sparse attention layers + indexer (1280 B/tok) + 30 DeltaNet GDN fixed state (~60 MiB/slot)
ISTA_KV_BYTES_PER_TOKEN: dict[str, int] = {
    "q4_0": 5_760 + 1_280,
    "q8_0": 10_560 + 1_280,
    "f16": 20_480 + 1_280,
}
ISTA_GDN_STATE_GIB = (30 * 32 * 128 * 128 * 4) / GIB  # ~0.058 GiB per slot
ISTA_MTP_GIB = 0.46  # 0.49 GB embedded Q4_K MTP layer (Dec 7 updated weights)

BASE = "Qwen4-35B-A3B-Q4_K_M.gguf"
MTP = "mtp-" + BASE
VISION = "mmproj-Qwen4-35B-A3B-BF16.gguf"
Q8_MTP = "mtp-Qwen4-35B-A3B-Q8_0.gguf"
NV_BASE = "Qwen4-35B-A3B-NVFP4.gguf"
NV_PLE = "ple-" + NV_BASE
NV_VISION = "mmproj-Qwen4-35B-A3B-NVFP4-BF16.gguf"

SIZES = {
    NV_BASE: 22_113_368_640, NV_PLE: 20_480_462_080, NV_VISION: 902_822_368,
    BASE: 36_007_915_136, MTP: 1_288_913_120, VISION: 902_822_368,
    "Qwen4-35B-A3B-Q6_K.gguf": 51_009_596_832,
    "Qwen4-35B-A3B-Q8_0.gguf": 59_402_710_432, Q8_MTP: 2_018_664_448,
    ISTA_IQ3_BASE: ISTA_FILE_META[ISTA_IQ3_BASE][1],
    ISTA_IQ2_BASE: ISTA_FILE_META[ISTA_IQ2_BASE][1],
    ISTA_PLE_Q8: ISTA_FILE_META[ISTA_PLE_Q8][1],
}


@dataclass(frozen=True)
class Tuning:
    pool_tokens: int
    max_slots: int
    cpu_layers: int
    min_free_mib: int
    threads: int
    draft_tokens: int
    cpu_vision: bool
    cache_k: str = "nvfp4"
    cache_v: str = "nvfp4"
    ubatch: int = 0
    shared_pool: bool = False

    def slot_context(self, slots: int) -> int:
        return self.pool_tokens if self.shared_pool else self.pool_tokens // max(1, slots)

    @property
    def kv_label(self) -> str:
        if self.cache_k == self.cache_v:
            return self.cache_k.upper()
        return f"{self.cache_k.upper()} K / {self.cache_v.upper()} V"


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    folder: str
    vision: str
    ple: str | None = None


GGUF = Source("ggml-org/Qwen4-35B-A3B-GGUF-old", "139730111990ae9f6dee8c4660d15a3b7a127c95",
              "Qwen4-35B-A3B-GGUF", VISION)
NVFP4 = Source("noctem-alveare/Qwen4-35B-A3B-NVFP4-GGUF", "7be71327d21bf4fbcf41d3dd3f917768d56d7565",
               "Qwen4-35B-A3B-NVFP4-GGUF", NV_VISION, NV_PLE)


def _profile(quant: str, suffix: str, head: str | None, *, coding_layers: int, expert_layer_mib: int,
             throughput: Tuning, coding_ubatch: int = 2048, source: Source = GGUF, ram_layers: int | None = None) -> dict:
    base = f"Qwen4-35B-A3B-{quant}.gguf"
    files = {name: SIZES[name] for name in (base, head, source.ple, source.vision) if name}
    coding = Tuning(pool_tokens=NATIVE_CONTEXT, max_slots=1, cpu_layers=coding_layers,
                    min_free_mib=28672, threads=12, draft_tokens=0, cpu_vision=True,
                    ubatch=coding_ubatch)
    ram_layers = coding_layers if ram_layers is None else ram_layers
    coding_ram = replace(coding, cpu_layers=ram_layers,
                         min_free_mib=coding.min_free_mib + (coding_layers - ram_layers) * expert_layer_mib)
    return {
        "label": f"{TITLE} ({quant})", "short": f"Qwen4 {quant}", "quant": quant,
        "model_id": MODEL_ID_BASE + suffix, "repo": source.repo, "rev": source.revision,
        "dir": source.folder, "bytes": sum(files.values()), "vram_gib": round(coding.min_free_mib / 1024, 1),
        "files": files, "base": base, "mtp": head, "vision": source.vision, "ple": source.ple,
        "modes": {
            "coding": coding,
            "coding-ram": coding_ram,
            "coding-agents": replace(coding_ram, max_slots=4, shared_pool=True),
            "throughput": throughput,
        },
        "expert_layer_mib": expert_layer_mib,
    }


def _ista_profile(
    quant: str,
    suffix: str,
    base_name: str,
    *,
    gpu_gib: float,
    trunk_gib: float,
    expert_layer_mib: int,
    bpw: float,
    recovery_pct: float,
) -> dict:
    file_names = (base_name, ISTA_PLE_Q8, ISTA_VISION)
    files = {name: ISTA_FILE_META[name][1] for name in file_names}
    remote_paths = {name: ISTA_FILE_META[name][0] for name in file_names}
    sha256s = {name: ISTA_FILE_META[name][2] for name in file_names}
    coding = Tuning(
        pool_tokens=NATIVE_CONTEXT, max_slots=1, cpu_layers=0,
        min_free_mib=int(round(gpu_gib * 1024)), threads=12, draft_tokens=3,
        cpu_vision=True, cache_k="q4_0", cache_v="q4_0", ubatch=2048,
    )
    throughput = Tuning(
        pool_tokens=262_144, max_slots=2, cpu_layers=0,
        min_free_mib=int(round(gpu_gib * 1024)), threads=0, draft_tokens=3,
        cpu_vision=True, cache_k="q8_0", cache_v="q8_0", ubatch=2048, shared_pool=True,
    )
    return {
        "label": f"{TITLE} (ISTA GSQ-RCO {quant})",
        "short": f"Qwen4 ISTA {quant}",
        "quant": f"GSQ-RCO {quant}",
        "model_id": MODEL_ID_BASE + suffix,
        "repo": ISTA_REPO,
        "rev": ISTA_REV,
        "dir": ISTA_DIR,
        "bytes": sum(files.values()),
        "vram_gib": round(gpu_gib, 1),
        "gpu_gib": gpu_gib,
        "trunk_gib": trunk_gib,
        "bpw": bpw,
        "recovery_pct": recovery_pct,
        "files": files,
        "remote_paths": remote_paths,
        "sha256s": sha256s,
        "base": base_name,
        "mtp": None,
        "embedded_mtp": True,
        "vision": ISTA_VISION,
        "ple": ISTA_PLE_Q8,
        "ista": True,
        "modes": {
            "coding": coding,
            "coding-ram": replace(coding),
            "coding-agents": replace(coding, max_slots=4, shared_pool=True),
            "throughput": throughput,
        },
        "expert_layer_mib": expert_layer_mib,
    }


GGUF_PROFILES: dict[str, dict] = {
    "qwen4-ista-iq3xxs": _ista_profile(
        "IQ3_XXS", "-ista-iq3xxs", ISTA_IQ3_BASE,
        gpu_gib=14.0, trunk_gib=2.68, expert_layer_mib=290, bpw=3.25, recovery_pct=100.2,
    ),
    "qwen4-ista-iq2s": _ista_profile(
        "IQ2_S", "-ista-iq2s", ISTA_IQ2_BASE,
        gpu_gib=12.0, trunk_gib=2.82, expert_layer_mib=235, bpw=2.75, recovery_pct=95.3,
    ),
    "qwen4-nvfp4": _profile(
        "NVFP4", "-nvfp4", None, source=NVFP4, coding_layers=17, ram_layers=14, expert_layer_mib=432,
        coding_ubatch=2048, throughput=Tuning(131072, 2, 0, 26624, threads=0, draft_tokens=2, cpu_vision=True),
    ),
    "qwen4-q4": _profile(
        "Q4_K_M", "", MTP, coding_layers=18, coding_ubatch=2048, expert_layer_mib=432,
        throughput=Tuning(131072, 2, 0, 26624, threads=0, draft_tokens=2, cpu_vision=False),
    ),
    "qwen4-q6": _profile(
        "Q6_K", "-q6-k", Q8_MTP, coding_layers=24, coding_ubatch=2048, expert_layer_mib=630,
        throughput=Tuning(65536, 2, 7, 27136, threads=8, draft_tokens=1, cpu_vision=True),
    ),
    "qwen4-q8": _profile(
        "Q8_0", "-q8-0", Q8_MTP, coding_layers=31, coding_ubatch=2048, expert_layer_mib=816,
        throughput=Tuning(65536, 2, 15, 26624, threads=8, draft_tokens=1, cpu_vision=True),
    ),
}

ASSETS = {
    "windows": {
        f"llama-{RUNTIME}-win-x64.zip":
            "71e98d2e3598958c403c3f6fa590655360086daa9edc7766652a0b51523b09f5",
        "cudart-llama-bin-win-cuda-13.5-x64.zip":
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
    "linux": {
        f"llama-{RUNTIME}-linux-x64.tar.gz":
            "cc6e61014ff8730093fe91a8e224be54a2434fccfaf6b9f2ea15f53c86f30c88",
        f"cudart-llama-{BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz":
            "3be25df1d65371c4d7bba014ed12b8c4f2fcc557c3df2202b781503b6b876ba2",
    },
}

ISTA_ASSETS: dict[tuple[str, str], dict[str, str]] = {
    ("windows", "cuda"): {
        f"llama-{ISTA_BUILD}-bin-win-cuda-13.5-x64.zip":
            "4e3e1c82c8f9ff1ee37ed28a08c266b671462c4343e9c994b8b27363797474dc",
        "cudart-llama-bin-win-cuda-13.5-x64.zip":
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
    ("windows", "vulkan"): {
        f"llama-{ISTA_BUILD}-bin-win-vulkan-x64.zip":
            "2481f9c9d63a03bbc9c0a116843f3e1ba5e4fb27472464f43def80b871728755",
    },
    ("linux", "cuda"): {
        f"llama-{ISTA_BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz":
            "5e387655642c9fba9d7c3b54931aaf9f5db0f92b6a3063338bba5831234956bf",
        f"cudart-llama-{ISTA_BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz":
            "1dc1e65067f663dcfe8d20a75d72eb23504ccde8064da67d1c980a910725a242",
    },
    ("linux", "vulkan"): {
        f"llama-{ISTA_BUILD}-bin-ubuntu-vulkan-x64.tar.gz":
            "ca9377735a47468e48e623e1ad3f7c5c87fb19f22884d73f75d131591e118a64",
    },
}


def is_ista_profile(key: str | None) -> bool:
    return bool(key and key in GGUF_PROFILES and GGUF_PROFILES[key].get("ista"))


def effective_runtime_backend(key: str | None, backend: str = "cuda", card: dict | None = None) -> str:
    """Resolve runtime backend (`'cuda'` or `'vulkan'`) for a Qwen4 llama.cpp profile."""
    if not is_ista_profile(key):
        return "cuda"
    be = str(backend or "auto").strip().lower()
    if be == "cuda":
        return "cuda"
    if be in ("vulkan", "rocm"):
        return "vulkan"
    if card is not None:
        vendor = str(card.get("vendor") or "").lower()
        name = str(card.get("name") or "").lower()
        if vendor == "nvidia" or any(t in name for t in ("nvidia", "geforce", "rtx", "gtx", "quadro")):
            return "cuda"
        return "vulkan"
    return "cuda"


def engine_label_for(key: str | None, backend: str = "cuda", card: dict | None = None) -> str:
    if is_ista_profile(key):
        rt = effective_runtime_backend(key, backend, card)
        return f"llama.cpp {ISTA_BUILD} ({'CUDA 13.5' if rt == 'cuda' else 'Vulkan'})"
    return ENGINE


def find_executable(own_prefix: Path, *, key: str | None = None, backend: str = "cuda") -> Path | None:
    """Locate llama-server for Qwen4 (`b13083` CUDA/Vulkan for ISTA, `b12977-nvfp4kv` for legacy profiles)."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if is_ista_profile(key):
        rt = "cuda" if backend == "cuda" else "vulkan"
        cand = own_prefix / "engine" / f"llama-{ISTA_BUILD}-{rt}" / exe
        return cand if cand.is_file() else None
    candidates = [own_prefix / "engine" / f"llama-{RUNTIME}" / exe]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "engine" / f"llama-{RUNTIME}" / exe)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def find_profile_file(own_models_dir: Path, key: str, fname: str, library=None) -> Path | None:
    """Locate a single Qwen4 GGUF/PLE/mmproj file in own dir, LocalLibrary, or sibling model dirs."""
    prof = GGUF_PROFILES[key]
    expected_size = int(prof["files"][fname])
    candidates = [
        own_models_dir / prof["dir"] / fname,
        own_models_dir / fname,
    ]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "models" / prof["dir"] / fname)
    for mdir in discover_sibling_assets()["model_dirs"]:
        candidates.append(mdir / prof["dir"] / fname)
        candidates.append(mdir / fname)
        if fname == ISTA_PLE_Q8:
            candidates.append(mdir / "ngram" / fname)
            candidates.append(mdir / "ISTA-DASLab" / "Qwen4-35B-A3B-GSQ-RCO-GGUF" / "ngram" / fname)
            candidates.append(mdir / "ISTA-DASLab" / "Qwen4-35B-A3B-GSQ-RCO-GGUF" / fname)
        elif is_ista_profile(key):
            candidates.append(mdir / "ISTA-DASLab" / "Qwen4-35B-A3B-GSQ-RCO-GGUF" / fname)
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size == expected_size:
                return cand
        except OSError:
            continue
    if library is not None:
        found = library.find_file_match(fname, expected_size)
        if found is not None:
            return found
    return None


def find_model_dir(own_models_dir: Path, key: str, library=None) -> Path | None:
    """Locate a complete Qwen4 GGUF folder in AI Station or sibling folders."""
    prof = GGUF_PROFILES[key]
    candidates = [own_models_dir / prof["dir"]]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "models" / prof["dir"])
    for mdir in discover_sibling_assets()["model_dirs"]:
        candidates.append(mdir / prof["dir"])
    for folder in candidates:
        if weights_ready(folder, key):
            return folder
    if is_ista_profile(key):
        base_p = find_profile_file(own_models_dir, key, prof["base"], library=library)
        ple_p = find_profile_file(own_models_dir, key, prof["ple"], library=library) if prof["ple"] else None
        vis_p = find_profile_file(own_models_dir, key, prof["vision"], library=library) if prof["vision"] else None
        if base_p is not None and (prof["ple"] is None or ple_p is not None) and (prof["vision"] is None or vis_p is not None):
            return base_p.parent
    return None


def weights_ready(folder: Path, key: str) -> bool:
    try:
        return all((folder / name).is_file() and (folder / name).stat().st_size == size
                   for name, size in GGUF_PROFILES[key]["files"].items())
    except OSError:
        return False


def ista_kv_gib(context: int, slots: int, kv_k: str, kv_v: str, *, checkpoints: int = 4) -> float:
    bpt_k = ISTA_KV_BYTES_PER_TOKEN.get(kv_k, ISTA_KV_BYTES_PER_TOKEN["q4_0"])
    bpt_v = ISTA_KV_BYTES_PER_TOKEN.get(kv_v, ISTA_KV_BYTES_PER_TOKEN["q4_0"])
    bpt = (bpt_k + bpt_v) / 2.0
    n_slots = max(1, int(slots))
    n_ckpt = max(0, int(checkpoints))
    # Each slot holds its live DeltaNet GDN recurrent state plus checkpoint snapshots
    gdn_gib = ISTA_GDN_STATE_GIB * n_slots * (1 + n_ckpt)
    return (max(8_192, int(context)) * bpt) / GIB + gdn_gib


def _sanitize_ista_kv(raw: str) -> tuple[str, str]:
    txt = str(raw or "auto").strip().lower()
    if "/" not in txt:
        return ("q4_0", "q4_0")
    k, v = (p.strip() for p in txt.split("/", 1))
    remap = {"nvfp4": "q4_0", "iq4_nl": "q4_0", "q4_0": "q4_0", "f8_e4m3": "q8_0", "q8_0": "q8_0", "f16": "f16"}
    return (remap.get(k, "q4_0"), remap.get(v, "q4_0"))


def plan_ista(
    config,
    key: str,
    card: dict | None,
    *,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    plat: str | None = None,
) -> dict:
    """Compute exact VRAM, context, KV cache, and dynamic GPU/CPU MoE placement for ISTA GSQ-RCO Qwen4."""
    prof = GGUF_PROFILES[key]
    p = plat or ("windows" if os.name == "nt" else "linux")
    is_win = p == "windows"
    rt_backend = effective_runtime_backend(key, getattr(config, "backend", "auto"), card)
    free_mib = float(card.get("mem_free") or 0.0) if card else 0.0
    total_mib = float(card.get("mem_total") or 0.0) if card else 0.0
    free_gib = free_mib / 1024.0
    total_gib = total_mib / 1024.0
    q4_mode = str(getattr(config, "qwen4_profile", "coding") or "coding")
    at_mode = str(getattr(config, "autotune_mode", "balanced") or "balanced").strip().lower()
    tuning = prof["modes"].get(q4_mode) or prof["modes"]["coding"]
    notes: list[str] = []
    warnings: list[str] = []

    if card is not None and free_gib < 4.5:
        err = f"Only {free_gib:.1f} GiB free VRAM; ISTA GSQ-RCO needs at least ~5.5 GiB free VRAM."
        return {
            "ok": False, "model_id": key, "family": "qwen4", "engine": "llama_qwen4",
            "context": 0, "slots": 1, "kv_k": "q4_0", "kv_v": "q4_0", "kv_label": "Q4_0",
            "kv_downgraded": False, "fixed_gib": round(prof["gpu_gib"], 1), "kv_gib": 0.0,
            "needed_gib": 5.5, "free_gib": round(free_gib, 2), "cpu_layers": EXPERT_LAYERS,
            "spec_type": "none", "split": False, "notes": notes, "warnings": [err], "error": err,
        }

    # Desktop VRAM headroom (keeps Windows WDDM well away from silent PCIe Sysmem Fallback)
    if at_mode == "max_context" and free_gib < 13.0:
        os_reserve_gib = 0.55 if is_win else 0.35
    elif free_gib < 14.5:
        os_reserve_gib = 0.85 if is_win else 0.50
    elif free_gib >= 20.0:
        os_reserve_gib = 1.50 if is_win else 0.80
    else:
        os_reserve_gib = 1.15 if is_win else 0.65
    usable_gib = max(0.0, free_gib - os_reserve_gib) if card else 28.0

    # Slots
    max_slots = 4 if (q4_mode == "coding-agents" or total_gib >= 22.0) else tuning.max_slots
    slots = max(1, min(max_slots, int(getattr(config, "slots", 1) or 1)))
    if q4_mode == "coding" and at_mode == "max_context":
        slots = 1
    checkpoints = 4 if slots == 1 else 2

    # Context window (explicit > 0 respected; Auto keeps fast 256K Balanced / 128K Max Speed to avoid WDDM spill)
    explicit_ctx = int(getattr(config, "context_size", 0) or 0) > 0
    if explicit_ctx:
        ctx = max(8_192, min(NATIVE_CONTEXT, int(config.context_size)))
    elif at_mode == "max_speed" or q4_mode == "throughput":
        if usable_gib >= 9.5:
            ctx = 131_072
        else:
            ctx = 65_536
    elif at_mode == "max_context":
        if usable_gib >= 10.2:
            ctx = NATIVE_CONTEXT
        elif usable_gib >= 6.8:
            ctx = 524_288
        else:
            ctx = 262_144
    else:
        # Balanced: 256K sweet spot on 12-32 GB GPUs (zero WDDM spill on RTX 5090, 8+ GiB VRAM margin!)
        ctx = 262_144 if usable_gib >= 9.5 else 131_072

    mtp_on = bool(getattr(config, "spec_enabled", True))
    # Account for CUDA/Vulkan runtime, FlashAttn workspace, compute graph, and long-context mask scratch
    ctx_scratch_gib = 1.10 if ctx >= 1_000_000 else (0.55 if ctx >= 524_288 else 0.0)
    runtime_gib = (1.85 if rt_backend == "cuda" else 1.95) + ctx_scratch_gib
    fixed_full_gib = prof["gpu_gib"] + (ISTA_MTP_GIB if mtp_on else 0.0) + runtime_gib
    trunk_min_gib = prof["trunk_gib"] + (ISTA_MTP_GIB if mtp_on else 0.0) + runtime_gib

    # KV precision: Q8_0 only when 40/40 layers fit cleanly in VRAM with headroom (never risk WDDM spillover)
    req_kv = str(getattr(config, "kv_cache", "auto") or "auto").strip().lower()
    kv_downgraded = False
    if req_kv != "auto" and "/" in req_kv:
        kv_k, kv_v = _sanitize_ista_kv(req_kv)
        if "nvfp4" in req_kv:
            notes.append("Stock llama.cpp b13083 uses Q4_0 KV instead of custom NVFP4 KV")
    else:
        q8_kv = ista_kv_gib(ctx, slots, "q8_0", "q8_0", checkpoints=checkpoints)
        q8_margin = 1.0 if ctx >= 524_288 else 0.25
        if fixed_full_gib + q8_kv + q8_margin <= usable_gib:
            kv_k, kv_v = ("q8_0", "q8_0")
        else:
            kv_k, kv_v = ("q4_0", "q4_0")
            if usable_gib >= 18.0:
                kv_downgraded = True

    kv_gib = ista_kv_gib(ctx, slots, kv_k, kv_v, checkpoints=checkpoints)
    # In auto mode, step context down if even with all 40 experts on CPU trunk + KV wouldn't fit
    if not explicit_ctx:
        while ctx > 32_768 and (trunk_min_gib + kv_gib > usable_gib):
            ctx //= 2
            ctx_scratch_gib = 1.10 if ctx >= 1_000_000 else (0.55 if ctx >= 524_288 else 0.0)
            runtime_gib = (1.85 if rt_backend == "cuda" else 1.95) + ctx_scratch_gib
            fixed_full_gib = prof["gpu_gib"] + (ISTA_MTP_GIB if mtp_on else 0.0) + runtime_gib
            trunk_min_gib = prof["trunk_gib"] + (ISTA_MTP_GIB if mtp_on else 0.0) + runtime_gib
            kv_gib = ista_kv_gib(ctx, slots, kv_k, kv_v, checkpoints=checkpoints)

    if card is not None and (trunk_min_gib + kv_gib > usable_gib):
        # Last check: if MTP pushes 12 GB 1M just over the edge, advise disabling MTP or lowering ctx
        need_min = trunk_min_gib + kv_gib
        err = (
            f"{ctx // 1024}K context with {kv_k.upper()} KV needs at least ~{need_min:.1f} GiB VRAM for dense trunk + KV "
            f"(usable {usable_gib:.1f} GiB of {free_gib:.1f} GiB free). Lower context size or use Q4_0 KV."
        )
        return {
            "ok": False, "model_id": key, "family": "qwen4", "engine": "llama_qwen4",
            "context": ctx, "slots": slots, "kv_k": kv_k, "kv_v": kv_v,
            "kv_label": kv_k.upper() if kv_k == kv_v else f"{kv_k.upper()}/{kv_v.upper()}",
            "kv_downgraded": kv_downgraded, "fixed_gib": round(trunk_min_gib, 2),
            "kv_gib": round(kv_gib, 2), "needed_gib": round(need_min + os_reserve_gib, 1),
            "free_gib": round(free_gib, 2), "cpu_layers": EXPERT_LAYERS,
            "spec_type": "draft-mtp" if mtp_on else "none", "split": False,
            "notes": notes, "warnings": [err], "error": err,
        }

    full_need_gib = fixed_full_gib + kv_gib
    if full_need_gib <= usable_gib:
        cpu_layers = 0
    else:
        deficit_mib = (full_need_gib - usable_gib) * 1024.0
        cpu_layers = min(EXPERT_LAYERS, max(1, math.ceil(deficit_mib / prof["expert_layer_mib"])))

    gpu_layers = EXPERT_LAYERS - cpu_layers
    est_ram_experts_gib = round(cpu_layers * prof["expert_layer_mib"] / 1024.0, 1)
    used_vram_gib = min(usable_gib, full_need_gib - (cpu_layers * prof["expert_layer_mib"] / 1024.0))
    kv_label = kv_k.upper() if kv_k == kv_v else f"{kv_k.upper()} K / {kv_v.upper()} V"
    # On >= 48 GiB RAM machines (with >= 26 GiB free) and 0 CPU layers, keep the 21.8 GB Q8_0 PLE resident in RAM
    # (--lazy-mode off --load-mode none) to eliminate per-token disk seeks during prefill & decode!
    ple_in_ram = bool(
        cpu_layers == 0
        and host_ram_gib >= 48.0
        and (avail_ram_gib <= 0.0 or avail_ram_gib >= 26.0)
    )
    ple_note = "PLE Q8_0 resident in RAM (0 GiB VRAM)" if ple_in_ram else "PLE Q8_0 via SSD mmap (0 GiB VRAM)"

    notes.append(f"{engine_label_for(key, rt_backend, card)} · ISTA GSQ-RCO {prof['bpw']:.2f}-bit ({prof['recovery_pct']:.1f}% BF16 avg)")
    if cpu_layers == 0:
        notes.append(f"100% VRAM resident (40/40 MoE expert layers on GPU) · {ple_note}")
    else:
        notes.append(
            f"Dynamic MoE split: {gpu_layers}/40 expert layers on GPU, {cpu_layers}/40 in RAM (~{est_ram_experts_gib:.1f} GiB) · "
            f"{ple_note}"
        )
        if avail_ram_gib > 0 and avail_ram_gib < est_ram_experts_gib + 2.0:
            warnings.append(
                f"Low free host RAM ({avail_ram_gib:.1f} GiB free vs ~{est_ram_experts_gib + 2.0:.1f} GiB needed for offloaded experts + token embedding)."
            )
    if mtp_on:
        notes.append("Embedded Dec 7 MTP layer active (--spec-type draft-mtp --spec-draft-n-max 3)")
    notes.append(f"Profile: {q4_mode} · {ctx:,} ctx · {slots} slot(s) · {kv_label} KV")

    return {
        "ok": True,
        "model_id": key,
        "family": "qwen4",
        "engine": "llama_qwen4",
        "context": ctx,
        "pool_context": ctx,
        "slots": slots,
        "kv_k": kv_k,
        "kv_v": kv_v,
        "kv_label": kv_label,
        "kv_downgraded": kv_downgraded,
        "fixed_gib": round(max(trunk_min_gib, used_vram_gib - kv_gib), 2),
        "kv_gib": round(kv_gib, 2),
        "needed_gib": round(used_vram_gib + os_reserve_gib, 1),
        "free_gib": round(free_gib, 2),
        "cpu_layers": cpu_layers,
        "gpu_expert_pct": int(round(100.0 * gpu_layers / EXPERT_LAYERS)),
        "ple_in_ram": ple_in_ram,
        "runtime_backend": rt_backend,
        "spec_type": "draft-mtp" if mtp_on else "none",
        "split": False,
        "notes": notes,
        "warnings": warnings,
        "error": "",
    }


def expert_placement(key: str, qwen4_profile: str, free_mib: float | None) -> tuple[int, int]:
    """Compute (cpu_expert_layers, min_free_mib) keeping 1M context as GPU free VRAM shifts."""
    prof = GGUF_PROFILES[key]
    tuning = prof["modes"][qwen4_profile]
    if qwen4_profile == "throughput":
        return tuning.cpu_layers, tuning.min_free_mib
    layer_mib = prof["expert_layer_mib"]
    available = tuning.min_free_mib if free_mib is None else int(free_mib)
    extra = math.ceil(max(0, tuning.min_free_mib - available) / layer_mib)
    minimum = tuning.min_free_mib - (EXPERT_LAYERS - tuning.cpu_layers) * layer_mib
    layers = min(EXPERT_LAYERS, tuning.cpu_layers + extra)
    return layers, 10752 if layers == EXPERT_LAYERS else minimum


def _map_reasoning_effort(effort: str) -> str:
    low = str(effort or "high").strip().lower()
    if low in ("none", "off"):
        return "off"
    if low in ("minimal", "low"):
        return "low"
    if low in ("xhigh", "max"):
        return "xhigh"
    return "high"


def build_command(
    config,
    key: str,
    server_bin: Path,
    folder: Path,
    *,
    free_mib: float | None = None,
    gpu_index: int | None = None,
    plan: dict | None = None,
    card: dict | None = None,
    backend: str = "cuda",
    file_paths: dict[str, Path] | None = None,
) -> tuple[list[str], dict[str, str]]:
    profile = GGUF_PROFILES[key]
    tuning = profile["modes"][config.qwen4_profile]
    is_ista = bool(profile.get("ista"))
    rt_backend = effective_runtime_backend(key, backend, card)
    paths = file_paths or {}

    def _fpath(name: str) -> Path:
        return paths.get(name) or (folder / name)

    if is_ista:
        slots = int(plan["slots"]) if (plan and plan.get("slots")) else max(1, min(4, int(config.slots)))
        pool_ctx = int(plan["context"]) if (plan and plan.get("context")) else 262_144
        kv_k = str(plan["kv_k"]) if (plan and plan.get("kv_k")) else "q4_0"
        kv_v = str(plan["kv_v"]) if (plan and plan.get("kv_v")) else "q4_0"
        cpu_layers = int(plan["cpu_layers"]) if (plan and "cpu_layers" in plan) else 0
        shared_pool = slots > 1
        ple_in_ram = bool(plan and plan.get("ple_in_ram"))
        ram = ple_in_ram or (config.qwen4_profile in ("coding-ram", "coding-agents"))
    else:
        slots = max(1, min(tuning.max_slots, int(config.slots)))
        ram = config.qwen4_profile in ("coding-ram", "coding-agents")
        ple_in_ram = False
        context = tuning.slot_context(slots)
        pool_ctx = tuning.pool_tokens if tuning.shared_pool else context * slots
        kv_k, kv_v = tuning.cache_k, tuning.cache_v
        shared_pool = tuning.shared_pool
        cpu_layers, _ = expert_placement(key, config.qwen4_profile, free_mib)

    args = [
        str(server_bin),
        "--model", str(_fpath(profile["base"])), "--alias", profile["model_id"],
        "--host", config.bind_host, "--port", str(config.api_port),
    ]
    if rt_backend == "cuda":
        args += ["--device", "CUDA0"]
    else:
        dev = llamacpp_engine.resolve_ggml_device(server_bin, card, "vulkan")
        if dev:
            args += ["--device", dev]
    args += [
        "--gpu-layers", "all", "--flash-attn", "on",
        "--ctx-size", str(pool_ctx),
        "--parallel", str(slots),
        "--kv-unified" if shared_pool else "--no-kv-unified",
        "--cache-type-k", kv_k, "--cache-type-v", kv_v,
        "--lazy-mode", "off" if (ple_in_ram if is_ista else ram) else "on", "--metrics", "--jinja",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
    ]
    if is_ista:
        eff = _map_reasoning_effort(getattr(config, "reasoning_effort", "high"))
        if eff:
            args += ["--reasoning-effort", eff]
    if profile["ple"]:
        args += ["--ple", str(_fpath(profile["ple"]))]
    if is_ista:
        # Keep the Q8_0 n-gram table resident in RAM on >= 48 GiB RAM machines (zero disk seeks),
        # or mmap from SSD on 16-32 GiB RAM machines (0 GiB VRAM in both cases).
        args += ["--load-mode", "none" if ple_in_ram else "mmap", "-ot", "per_layer_token_embd=CPU"]
    elif ram or profile["ple"]:
        args += ["--load-mode", "none" if ram else "mmap", "-ot", "per_layer_token_embd=CPU"]
    if ram and not is_ista:
        args += ["--cache-ram", "24576"]
    if is_ista:
        if cpu_layers == EXPERT_LAYERS:
            batch_sz, ubatch = 1024, 128
        elif cpu_layers > 0 or pool_ctx >= 524_288:
            batch_sz, ubatch = 2048, 512
        else:
            batch_sz, ubatch = 4096, 1024
        checkpoints = 4 if slots == 1 else 2
        args += [
            "--no-context-shift",
            "--batch-size", str(batch_sz),
            "--ubatch-size", str(ubatch),
            "--ctx-checkpoints", str(checkpoints),
            "--timeout", str(CODING_TIMEOUT_SECONDS),
        ]
    elif tuning.ubatch:
        ubatch = min(tuning.ubatch, 128) if cpu_layers == EXPERT_LAYERS else tuning.ubatch
        args += ["--no-context-shift", "--ubatch-size", str(ubatch), "--ctx-checkpoints", "8",
                 "--timeout", str(CODING_TIMEOUT_SECONDS)]
    if cpu_layers:
        args += ["--n-cpu-moe", str(cpu_layers)]
    if tuning.threads and (cpu_layers > 0 or not is_ista):
        args += ["--threads", str(min(tuning.threads, os.cpu_count() or 1))]
    if config.spec_enabled and tuning.draft_tokens:
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(tuning.draft_tokens),
                 "--spec-draft-type-k", kv_k, "--spec-draft-type-v", kv_v]
        if profile["mtp"]:
            args += ["-md", str(_fpath(profile["mtp"]))]
    if config.vision:
        args += ["--mmproj", str(_fpath(profile["vision"]))]
        if tuning.cpu_vision:
            args.append("--no-mmproj-offload")
    else:
        args.append("--no-mmproj")
    if config.idle_unload_minutes > 0:
        args += ["--sleep-idle-seconds", str(int(config.idle_unload_minutes) * 60)]
    if config.extra_args.strip():
        args += shlex.split(config.extra_args.strip(), posix=os.name != "nt")

    env = dict(os.environ)
    if rt_backend == "cuda":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        env.setdefault("GGML_CUDA_PDL", "1")
        env.setdefault("GGML_CUDA_GRAPH_OPT", "1")
        env.setdefault("GGML_CUDA_GRAPH_CHUNK_SIZE", "4096")
    elif sys.platform == "win32":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    if config.api_key:
        env["LLAMA_API_KEY"] = config.api_key
    else:
        env.pop("LLAMA_API_KEY", None)
    if os.name != "nt":
        lib = str(server_bin.parent)
        env["LD_LIBRARY_PATH"] = os.pathsep.join([lib, *filter(None, [env.get("LD_LIBRARY_PATH")])])
    if config.extra_env.strip():
        for pair in config.extra_env.strip().split():
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k:
                    env[k] = v
    return args, env


def install_runtime(
    prefix: Path,
    progress,
    cancelled,
    log,
    *,
    key: str | None = None,
    backend: str = "cuda",
) -> Path:
    existing = find_executable(prefix, key=key, backend=backend)
    if existing is not None:
        return existing
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    plat = "windows" if os.name == "nt" else "linux"
    if is_ista_profile(key):
        rt = "cuda" if backend == "cuda" else "vulkan"
        server = prefix / "engine" / f"llama-{ISTA_BUILD}-{rt}" / exe
        asset_map = ISTA_ASSETS[(plat, rt)]
        release_for = lambda _name: ISTA_RELEASE
    else:
        server = prefix / "engine" / f"llama-{RUNTIME}" / exe
        asset_map = ASSETS[plat]
        release_for = lambda name: (
            f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}"
            if name.startswith("cudart-")
            else ENGINE_RELEASE
        )
    server.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=server.parent.parent) as temp:
        work = Path(temp)
        stage = work / "runtime"
        stage.mkdir()
        for name, expected in asset_map.items():
            log(f"Downloading {name}")
            archive = work / name
            download_verified(f"{release_for(name)}/{name}", archive, expected, progress, cancelled)
            _unpack(archive, stage)
        if cancelled():
            raise InterruptedError("Cancelled")
        if not (stage / exe).is_file():
            raise RuntimeError(f"{exe} missing from llama.cpp Qwen4 release")
        replace_dir_with_retry(stage, server.parent, is_complete=lambda p: (p / exe).is_file())
    return server


def _unpack(archive: Path, dest: Path) -> None:
    def wanted(name: str) -> bool:
        return (name in ("llama-server", "llama-server.exe") or name.lower().startswith("license")
                or name.endswith(".dll") or ".so" in name)

    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as packed:
            for entry in packed.infolist():
                name = Path(entry.filename).name
                if not entry.is_dir() and wanted(name):
                    with packed.open(entry) as src, (dest / name).open("wb") as out:
                        shutil.copyfileobj(src, out)
    else:
        with tarfile.open(archive, "r:gz") as packed:
            for entry in packed:
                name = Path(entry.name).name
                if not wanted(name):
                    continue
                target = dest / name
                if target.exists() or target.is_symlink():
                    target.unlink()
                if entry.issym():
                    target.symlink_to(Path(entry.linkname).name)
                elif entry.isfile():
                    with packed.extractfile(entry) as src, target.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    target.chmod(entry.mode & 0o755)
