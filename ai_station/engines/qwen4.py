"""Pinned llama.cpp b13895-nvfp4kv and b13895 (CUDA / Vulkan) runtimes and GGUF profiles for Qwen4 35B A3B."""

from __future__ import annotations

import ctypes.util
import math
import os
import shlex
import shutil
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from . import runtime_store

from ..config import discover_sibling_assets, linux_ld_library_path
from . import llamacpp as llamacpp_engine
from .runtime_download import download_verified, replace_dir_with_retry

MODEL_ID_BASE = "qwen4-35b-a3b"
TITLE = "Qwen4 35B A3B"
BUILD = "b13895"
RUNTIME = f"{BUILD}-nvfp4kv"
RUNTIME_BYTES = 950_000_000 if os.name == "nt" else 748_000_000  # both archives, including cuBLAS
ENGINE = f"llama.cpp {BUILD} (NVFP4 KV)"
ENGINE_RELEASE = f"https://github.com/mfgAkilae/AIStation/releases/download/runtime-llama-{BUILD}-nvfp4kv"

ISTA_BUILD = BUILD
ISTA_ENGINE = f"llama.cpp {ISTA_BUILD} (CUDA / Vulkan)"
ISTA_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{ISTA_BUILD}"
ISTA_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_REV = "5ad37d0645bfce69cab202c1077fad1243e25bed"
ISTA_DIR = "Qwen4-35B-A3B-ISTA-GSQ-RCO"
ISTA_IQ3_BASE = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
ISTA_IQ2_BASE = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
ISTA_PLE_Q8 = "Qwen4-35B-A3B-ngram-Q8_0.gguf"
ISTA_VISION = "mmproj-Qwen4-35B-A3B-BF16.gguf"

# sergiogmn/Qwen4-35B-A3B-Cyber official ISTA GSQ-RCO IQ3_XXS build (shares byte-identical Q8_0 PLE!)
ISTA_CYBER_SERGIOGMN_REPO = "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF"
ISTA_CYBER_SERGIOGMN_REV = "eeb1d06e86b4bbbbd9bef6eae76f38b1829cadd2"
ISTA_CYBER_SERGIOGMN_DIR = "sergiogmn-Cyber-ISTA"
ISTA_CYBER_SERGIOGMN_IQ3_BASE = "Qwen4-35B-A3B-Cyber-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"

# Pinned DFlash-2 parallel block-diffusion drafter (RadixArk/Qwen4-35B-A3B-Dflash2, Apache-2.0, 229 MiB Q4_K_M).
# On Vulkan (AMD RX 6800 XT / Intel Arc) it replaces built-in MTP: lossless bit-exact verification, constant VRAM
# cost independent of context length, +20-34% decode on 100%-GPU and hybrid CPU-MoE setups.
ISTA_DFLASH2_REPO = "foobarbif/Qwen4-35B-A3B-B70-GGUF"
ISTA_DFLASH2_REV = "7a6dceccab8daface7a332ae9aa038e2168eb677"
ISTA_DFLASH2_Q4 = "dflash2-Qwen4-35B-A3B-Q4_K_M.gguf"
ISTA_DFLASH2_SIZE = 240_357_408
ISTA_DFLASH2_SHA256 = "91d2e9bee27dc2f275d4c162226c905a626bdad588bcb052b8d7d686c951e532"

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
    ISTA_CYBER_SERGIOGMN_IQ3_BASE: (
        ISTA_CYBER_SERGIOGMN_IQ3_BASE,
        15_537_914_144,
        "14b2beb9d235c645d9fdc98b791c075d1fedadd06a919f104b84dd7f1bbf111a",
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

# --- CUDA VRAM model, measured on llama.cpp b13171 CUDA (peak dedicated VRAM after prefill + decode, ubatch 512) ---
# Generic estimates overshot CUDA by ~2.5-3.2 GiB on 12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070), parking 27-29
# expert layers in RAM instead of 12-18. Measured on b13171-cuda at ~10.2 GiB budget: IQ2_S ncm=14 + ngram-mod
# runs 118.7 tok/s decode / 1,924 tok/s prefill vs 100.1 / 1,596 with MTP (which costs +1.1-1.5 GiB = 5-7 layers).
ISTA_CUDA_RUNTIME_MIB = 880               # CUDA context + compute graph + GDN recurrent state (ubatch 512)
ISTA_CUDA_SLOT_MIB = 64                   # every extra slot
ISTA_CUDA_KV_BYTES_PER_TOKEN: dict[str, int] = {"q4_0": 9_600, "q8_0": 15_280, "f16": 27_715}
ISTA_CUDA_MTP_MIB = 710                   # embedded MTP head weights + draft context + graph on CUDA
ISTA_CUDA_MTP_KV_SHARE = 0.355            # MTP draft KV scaling with main KV (up to 256K; >=512K adds >5 GiB)
ISTA_CUDA_BALANCED_CPU_LAYERS = 12        # keep 128K Balanced on tight CUDA when 256K would park >12 layers in RAM
ISTA_CUDA_BUDGET_MARGIN_MIB = 384         # distance kept to the per-process WDDM budget on CUDA

# --- Vulkan VRAM model, measured on llama.cpp b13083 (peak dedicated VRAM after prefill + decode, ubatch 512) ---
# The generic estimate above overshoots the Vulkan backend by ~2.5 GiB, which parked 10+ expert layers in
# RAM for nothing on 12-16 GB cards; each of those layers costs decode speed. Benchmarks: RTX 3080 Ti
# (Vulkan, IQ2_S) 41 tok/s with 18 layers in RAM, 56 with 13, 63 with 9, 70 with 6, 79 with 4.
ISTA_VK_RUNTIME_MIB = 496                 # compute graph, scratch and recurrent state beyond weights + KV
ISTA_VK_RESIDENT_OVERHEAD_MIB = 150       # single-graph GPU scratch when all 40 expert layers stay on GPU (ncm=0)
ISTA_VK_SLOT_MIB = 64                     # every extra slot
ISTA_VK_KV_BYTES_PER_TOKEN: dict[str, int] = {"q4_0": 8_352, "q8_0": 15_080, "f16": 27_715}
ISTA_VK_KV_LONG_FACTOR = 1.17             # tokens past 131,072 cost ~16% more (measured at 262K, 524K and 1M)
ISTA_VK_MTP_MIB = 575                     # MTP head weights + draft context
ISTA_VK_MTP_KV_SHARE = 0.344              # draft KV grows with the main KV
ISTA_VK_DFLASH2_MIB = 880                 # DFlash-2 Q4_K_M weights + 5-layer device feature buffer (constant vs ctx)
ISTA_VK_RESERVE_GIB = {"windows": 1.15, "linux": 0.40}
# Balanced keeps 256K while at most this many expert layers have to leave the GPU. Measured decode cost of
# RAM layers (12 GB card, IQ2_S): 4 -> -5%, 7 -> -15%, 9 -> -23%, 13 -> -35%, 18 -> -50%.
ISTA_VK_BALANCED_CPU_LAYERS = 12
ISTA_VK_BUDGET_MARGIN_MIB = 512           # distance kept below the WDDM budget ceiling (absorbs desktop/runtime growth)
ISTA_VK_WDDM_OS_CUT_CAP_MIB = 1280        # upper bound on inferred WDDM OS overhead (total - budget) to avoid double-counting other apps
ISTA_VK_WIN_HYBRID_HEADROOM_MIB = 512     # extra Windows Vulkan headroom when cpu_layers > 0 (hybrid op-offload + long-prefill DFlash-2 growth)
# Expert tensor bytes per transformer block (MiB), read from the pinned GGUF headers. GSQ-RCO mixes bit
# widths per block, so the first blocks `--n-cpu-moe` moves to RAM are smaller than the average.
ISTA_IQ3_EXPERT_LAYERS_MIB = (
    242, 178, 206, 246, 242, 258, 274, 330, 262, 242, 262, 274, 230, 306, 242, 330, 330, 274, 274, 330,
    330, 330, 258, 330, 330, 330, 246, 330, 246, 330, 330, 330, 330, 274, 306, 302, 330, 294, 330, 330,
)
ISTA_IQ2_EXPERT_LAYERS_MIB = (
    186, 166, 178, 242, 182, 166, 222, 206, 242, 206, 258, 206, 214, 206, 214, 258, 294, 258, 194, 274,
    330, 258, 206, 214, 242, 258, 246, 222, 246, 242, 242, 214, 318, 330, 214, 274, 294, 258, 302, 330,
)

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
    ISTA_CYBER_SERGIOGMN_IQ3_BASE: ISTA_FILE_META[ISTA_CYBER_SERGIOGMN_IQ3_BASE][1],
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
    vk_weights_mib: int,
    cuda_weights_mib: int,
    expert_layers_mib: tuple[int, ...],
    repo: str = ISTA_REPO,
    rev: str = ISTA_REV,
    folder: str = ISTA_DIR,
    label_override: str | None = None,
    short_override: str | None = None,
    ple_remote: str | None = None,
    vision_repo: str | None = None,
    vision_rev: str | None = None,
) -> dict:
    file_names = (base_name, ISTA_PLE_Q8, ISTA_VISION)
    files = {name: ISTA_FILE_META[name][1] for name in file_names}
    remote_paths = {name: ISTA_FILE_META[name][0] for name in file_names}
    if ple_remote:
        remote_paths[ISTA_PLE_Q8] = ple_remote
    sha256s = {name: ISTA_FILE_META[name][2] for name in file_names}
    file_repos: dict[str, tuple[str, str]] = {}
    if vision_repo and vision_rev:
        file_repos[ISTA_VISION] = (vision_repo, vision_rev)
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
        "label": label_override or f"{TITLE} (ISTA GSQ-RCO {quant})",
        "short": short_override or f"Qwen4 ISTA {quant}",
        "quant": f"GSQ-RCO {quant}",
        "model_id": MODEL_ID_BASE + suffix,
        "repo": repo,
        "rev": rev,
        "dir": folder,
        "bytes": sum(files.values()),
        "vram_gib": round(gpu_gib, 1),
        "gpu_gib": gpu_gib,
        "trunk_gib": trunk_gib,
        "bpw": bpw,
        "recovery_pct": recovery_pct,
        "files": files,
        "remote_paths": remote_paths,
        "file_repos": file_repos,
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
        # GPU-resident weights on Vulkan / CUDA (token embedding stays off the GPU via -ot per_layer_token_embd=CPU)
        "vk_weights_mib": vk_weights_mib,
        "cuda_weights_mib": cuda_weights_mib,
        "expert_layers_mib": expert_layers_mib,
    }


GGUF_PROFILES: dict[str, dict] = {
    "qwen4-ista-iq3xxs": _ista_profile(
        "IQ3_XXS", "-ista-iq3xxs", ISTA_IQ3_BASE,
        gpu_gib=14.0, trunk_gib=2.68, expert_layer_mib=290, bpw=3.25, recovery_pct=100.2,
        vk_weights_mib=13_256, cuda_weights_mib=13_404, expert_layers_mib=ISTA_IQ3_EXPERT_LAYERS_MIB,
    ),
    "qwen4-ista-iq2s": _ista_profile(
        "IQ2_S", "-ista-iq2s", ISTA_IQ2_BASE,
        gpu_gib=12.0, trunk_gib=2.82, expert_layer_mib=235, bpw=2.75, recovery_pct=95.3,
        vk_weights_mib=11_354, cuda_weights_mib=11_354, expert_layers_mib=ISTA_IQ2_EXPERT_LAYERS_MIB,
    ),
    "qwen4-ista-cyber-sergiogmn": _ista_profile(
        "IQ3_XXS", "-cyber-sergiogmn-ista-iq3xxs", ISTA_CYBER_SERGIOGMN_IQ3_BASE,
        gpu_gib=14.0, trunk_gib=2.68, expert_layer_mib=290, bpw=3.25, recovery_pct=100.2,
        vk_weights_mib=13_256, cuda_weights_mib=13_404, expert_layers_mib=ISTA_IQ3_EXPERT_LAYERS_MIB,
        repo=ISTA_CYBER_SERGIOGMN_REPO,
        rev=ISTA_CYBER_SERGIOGMN_REV,
        folder=ISTA_CYBER_SERGIOGMN_DIR,
        label_override=f"{TITLE} Cyber (sergiogmn, ISTA GSQ-RCO IQ3_XXS)",
        short_override="Qwen4 Cyber ISTA IQ3",
        ple_remote="Qwen4-35B-A3B-Cyber-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
        vision_repo=ISTA_REPO,
        vision_rev=ISTA_REV,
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
            "702323c20422784af0984508d9f0c92e299700cc36c64f90f48569da64221cf9",
        "cudart-llama-bin-win-cuda-13.5-x64.zip":
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
    "linux": {
        f"llama-{RUNTIME}-linux-x64.tar.gz":
            "f9bed3f378497047a3a27abf05d4645a9e9f0657c09afabd32672ec620504d21",
        f"cudart-llama-{BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz":
            "073d90869d39999687a02fc0ceff202ccab456cb28cc6970966a2de27c6ed191",
    },
}

ISTA_ASSETS: dict[tuple[str, str], dict[str, str]] = {
    ("windows", "cuda"): {
        f"llama-{ISTA_BUILD}-bin-win-cuda-13.5-x64.zip":
            "d7f0e7cc6ebbee954d2a462456db11ee3b10fc76f24bcf3e6bdd1ce38b1a6471",
        "cudart-llama-bin-win-cuda-13.5-x64.zip":
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    },
    ("windows", "vulkan"): {
        f"llama-{ISTA_BUILD}-bin-win-vulkan-x64.zip":
            "6ac73346eb5f5f1b561ea5e15e33f1db6199ea00d85c093d8ba399024a752c40",
    },
    ("windows", "rocm"): {
        llamacpp_engine.LLAMA_CPP_WIN_ROCM_ASSET:
            llamacpp_engine.ENGINE_SHA256[llamacpp_engine.LLAMA_CPP_WIN_ROCM_ASSET],
    },
    ("linux", "cuda"): {
        f"llama-{ISTA_BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz":
            "171ac43e19ceab110e8cd6832dc53b8981da0251be625b6d07327f900a77951b",
        f"cudart-llama-{ISTA_BUILD}-bin-ubuntu-cuda-13.5-x64.tar.gz":
            "073d90869d39999687a02fc0ceff202ccab456cb28cc6970966a2de27c6ed191",
    },
    ("linux", "vulkan"): {
        f"llama-{ISTA_BUILD}-bin-ubuntu-vulkan-x64.tar.gz":
            "f17b1e82308365ed0a097a7737816b80e0fde820843edd4412f9ae25b11dee75",
    },
    ("linux", "rocm"): {
        llamacpp_engine.LLAMA_CPP_LINUX_ROCM_ASSET:
            llamacpp_engine.ENGINE_SHA256[llamacpp_engine.LLAMA_CPP_LINUX_ROCM_ASSET],
    },
}


def is_ista_profile(key: str | None) -> bool:
    return bool(key and key in GGUF_PROFILES and GGUF_PROFILES[key].get("ista"))


def effective_runtime_backend(key: str | None, backend: str = "cuda", card: dict | None = None) -> str:
    """Resolve runtime backend (`'cuda'`, `'vulkan'`, or `'rocm'`) for a Qwen4 llama.cpp profile."""
    if not is_ista_profile(key):
        return "cuda"
    be = str(backend or "auto").strip().lower()
    if be == "cuda":
        return "cuda"
    if be == "rocm":
        return "rocm"
    if be == "vulkan":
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
        tag = llamacpp_engine.pinned_tag(rt)
        lbl = {"cuda": "CUDA 13.5", "rocm": f"ROCm {llamacpp_engine.LLAMA_CPP_ROCM_VERSION}"}.get(rt, "Vulkan")
        return f"llama.cpp {tag} ({lbl})"
    return ENGINE


def find_executable(own_prefix: Path, *, key: str | None = None, backend: str = "cuda") -> Path | None:
    """Locate llama-server for Qwen4 (`b13895` CUDA/Vulkan/ROCm for ISTA, `b13895-nvfp4kv` for legacy profiles)."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if is_ista_profile(key):
        rt = backend if backend in ("cuda", "rocm") else "vulkan"
        managed = runtime_store.llama_server(own_prefix, rt)
        if managed:
            return managed
        tag = llamacpp_engine.pinned_tag(rt)
        folders = [own_prefix / "engine" / f"llama-{tag}-{rt}",
                   *llamacpp_engine.earlier_builds(own_prefix / "engine", f"-{rt}")]
        return next((f / exe for f in folders if (f / exe).is_file()), None)
    managed = runtime_store.llama_server(own_prefix, "nvfp4")
    if managed:
        return managed
    candidates = [own_prefix / "engine" / f"llama-{RUNTIME}" / exe]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "engine" / f"llama-{RUNTIME}" / exe)
    candidates.extend(f / exe for f in llamacpp_engine.earlier_builds(own_prefix / "engine", "-nvfp4kv"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


@lru_cache(maxsize=1)
def _system_cublas() -> bool:
    dirs = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    return any(d and (Path(d) / "libcublasLt.so.13").is_file() for d in dirs) or (
        ctypes.util.find_library("cublasLt") or "").endswith(".so.13")


def cublas_missing(prefix: Path) -> bool:
    """Basalt loads cuBLAS 13 at run time. Our llama.cpp runtime ships it, and a Linux CUDA toolkit has it too."""
    return find_executable(prefix) is None and (os.name == "nt" or not _system_cublas())


def dflash2_download_url() -> str:
    return f"https://huggingface.co/{ISTA_DFLASH2_REPO}/resolve/{ISTA_DFLASH2_REV}/{ISTA_DFLASH2_Q4}?download=true"


def find_dflash2_file(own_models_dir: Path, library=None) -> Path | None:
    """Locate the pinned Qwen4 DFlash-2 Q4_K_M drafter in own dir, LocalLibrary, or sibling dirs."""
    candidates = [
        own_models_dir / ISTA_DIR / ISTA_DFLASH2_Q4,
        own_models_dir / ISTA_DFLASH2_Q4,
    ]
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "models" / ISTA_DIR / ISTA_DFLASH2_Q4)
    for mdir in discover_sibling_assets()["model_dirs"]:
        candidates.append(mdir / ISTA_DIR / ISTA_DFLASH2_Q4)
        candidates.append(mdir / ISTA_DFLASH2_Q4)
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size == ISTA_DFLASH2_SIZE:
                return cand
        except OSError:
            continue
    if library is not None:
        found = library.find_file_match(ISTA_DFLASH2_Q4, ISTA_DFLASH2_SIZE)
        if found is not None:
            return found
    return None


def find_profile_file(own_models_dir: Path, key: str, fname: str, library=None) -> Path | None:
    """Locate a single Qwen4 GGUF/PLE/mmproj file in own dir, LocalLibrary, or sibling model dirs."""
    if fname == ISTA_DFLASH2_Q4:
        return find_dflash2_file(own_models_dir, library=library)
    prof = GGUF_PROFILES[key]
    expected_size = int(prof["files"][fname])
    candidates = [
        own_models_dir / prof["dir"] / fname,
        own_models_dir / fname,
    ]
    if fname in (ISTA_PLE_Q8, ISTA_VISION) and prof["dir"] != ISTA_DIR:
        candidates.append(own_models_dir / ISTA_DIR / fname)
    for sib in discover_sibling_assets()["qwen_prefixes"]:
        candidates.append(sib / "models" / prof["dir"] / fname)
        if fname in (ISTA_PLE_Q8, ISTA_VISION) and prof["dir"] != ISTA_DIR:
            candidates.append(sib / "models" / ISTA_DIR / fname)
    for mdir in discover_sibling_assets()["model_dirs"]:
        candidates.append(mdir / prof["dir"] / fname)
        candidates.append(mdir / fname)
        if fname in (ISTA_PLE_Q8, ISTA_VISION) and prof["dir"] != ISTA_DIR:
            candidates.append(mdir / ISTA_DIR / fname)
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


def ista_cuda_kv_mib(context: int, kv_k: str, kv_v: str) -> float:
    """Measured CUDA KV cost in MiB for the whole context pool (calibrated on llama.cpp b13171 CUDA, 64K-1M)."""
    table = ISTA_CUDA_KV_BYTES_PER_TOKEN
    bpt = (table.get(kv_k, table["q4_0"]) + table.get(kv_v, table["q4_0"])) / 2.0
    return max(8_192, int(context)) * bpt / (1 << 20)


def ista_cuda_peak_mib(
    key: str,
    context: int,
    kv_k: str = "q4_0",
    kv_v: str = "q4_0",
    *,
    cpu_layers: int = 0,
    mtp: bool = False,
    slots: int = 1,
) -> float:
    """Predicted peak dedicated VRAM (MiB) of an ISTA profile on CUDA; calibrated against 24 b13171-cuda runs."""
    prof = GGUF_PROFILES[key]
    kv_mib = ista_cuda_kv_mib(context, kv_k, kv_v)
    mtp_mib = (ISTA_CUDA_MTP_MIB + ISTA_CUDA_MTP_KV_SHARE * kv_mib) if mtp else 0.0
    offload_mib = sum(prof["expert_layers_mib"][:max(0, int(cpu_layers))])
    return (
        prof["cuda_weights_mib"] + ISTA_CUDA_RUNTIME_MIB + ISTA_CUDA_SLOT_MIB * (max(1, int(slots)) - 1)
        + kv_mib + mtp_mib - offload_mib
    )


def ista_vulkan_kv_mib(context: int, kv_k: str, kv_v: str) -> float:
    """Measured Vulkan KV cost in MiB for the whole context pool (K and V may differ in precision)."""
    table = ISTA_VK_KV_BYTES_PER_TOKEN
    bpt = (table.get(kv_k, table["q4_0"]) + table.get(kv_v, table["q4_0"])) / 2.0
    tokens = max(8_192, int(context))
    weighted = min(tokens, 131_072) + max(0, tokens - 131_072) * ISTA_VK_KV_LONG_FACTOR
    return weighted * bpt / (1 << 20)


def ista_vulkan_peak_mib(
    key: str,
    context: int,
    kv_k: str = "q4_0",
    kv_v: str = "q4_0",
    *,
    cpu_layers: int = 0,
    mtp: bool = False,
    dflash2: bool = False,
    slots: int = 1,
) -> float:
    """Predicted peak dedicated VRAM (MiB) of an ISTA profile on Vulkan; calibrated against b13083/b13171 runs."""
    prof = GGUF_PROFILES[key]
    kv_mib = ista_vulkan_kv_mib(context, kv_k, kv_v)
    if dflash2:
        draft_mib = float(ISTA_VK_DFLASH2_MIB)
    elif mtp:
        draft_mib = ISTA_VK_MTP_MIB + ISTA_VK_MTP_KV_SHARE * kv_mib
    else:
        draft_mib = 0.0
    offload_mib = sum(prof["expert_layers_mib"][:max(0, int(cpu_layers))])
    resident_mib = ISTA_VK_RESIDENT_OVERHEAD_MIB if int(cpu_layers) <= 0 else 0
    return (
        prof["vk_weights_mib"] + ISTA_VK_RUNTIME_MIB + resident_mib + ISTA_VK_SLOT_MIB * (max(1, int(slots)) - 1)
        + kv_mib + draft_mib - offload_mib
    )


def cpu_layers_to_free(layers_mib: tuple[int, ...], deficit_mib: float) -> int:
    """How many leading expert blocks must move to RAM (`--n-cpu-moe N`) to free `deficit_mib` of VRAM."""
    if deficit_mib <= 0:
        return 0
    freed = 0.0
    for count, size in enumerate(layers_mib, start=1):
        freed += size
        if freed >= deficit_mib:
            return count
    return len(layers_mib)


def _is_amd_card(card: dict | None) -> bool:
    if not card:
        return False
    name = str(card.get("name") or "").lower()
    return card.get("vendor") == "amd" or "radeon" in name or name.startswith("amd ")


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
    extra_vram_reserve_mib: int = 0,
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
        err = f"Only {free_gib:.1f} GiB free VRAM; ISTA GSQ-RCO needs at least 4.5 GiB after reserves."
        return {
            "ok": False, "model_id": key, "family": "qwen4", "engine": "llama_qwen4",
            "context": 0, "slots": 1, "kv_k": "q4_0", "kv_v": "q4_0", "kv_label": "Q4_0",
            "kv_downgraded": False, "fixed_gib": round(prof["gpu_gib"], 1), "kv_gib": 0.0,
            "needed_gib": 4.5, "free_gib": round(free_gib, 2), "cpu_layers": EXPERT_LAYERS,
            "spec_type": "none", "split": False, "notes": notes, "warnings": [err], "error": err,
        }

    # Both Vulkan (b13083/b13171) and CUDA (b13171) have measured VRAM models with exact per-block expert sizes.
    vk_calibrated = rt_backend == "vulkan" and bool(prof.get("vk_weights_mib"))
    cuda_calibrated = rt_backend == "cuda" and bool(prof.get("cuda_weights_mib"))
    calibrated = vk_calibrated
    tight_cuda = cuda_calibrated and card is not None and (total_gib < 14.5 or free_gib < 12.2)
    layers_mib: tuple[int, ...] = tuple(prof.get("expert_layers_mib") or ())

    # Desktop VRAM headroom (keeps Windows WDDM well away from silent PCIe Sysmem Fallback)
    if vk_calibrated:
        # One step for the whole 8-16 GB class: a reserve that grows with free VRAM would move layers to RAM
        # exactly when the desktop frees memory. Past 20 GiB the larger 24 GB-class reserve phases in without
        # ever lowering usable VRAM.
        small = ISTA_VK_RESERVE_GIB["windows" if is_win else "linux"]
        large = 1.50 if is_win else 0.80
        os_reserve_gib = free_gib - max(free_gib - large, min(free_gib, 20.0) - small)
    elif at_mode == "max_context" and free_gib < 13.0:
        os_reserve_gib = 0.55 if is_win else 0.35
    elif cuda_calibrated and free_gib < 14.5:
        os_reserve_gib = 0.75 if is_win else 0.45
    elif free_gib < 14.5:
        os_reserve_gib = 0.85 if is_win else 0.50
    elif free_gib >= 20.0:
        os_reserve_gib = 1.50 if is_win else 0.80
    else:
        os_reserve_gib = 1.00 if (cuda_calibrated and is_win) else (1.15 if is_win else 0.65)
    usable_gib = max(0.0, free_gib - os_reserve_gib) if card else 28.0
    budget_mib = float(card.get("mem_budget") or 0.0) if card else 0.0
    if (vk_calibrated or cuda_calibrated) and is_win and 0.0 < budget_mib <= total_mib:
        # Windows grants one process less dedicated VRAM than the card has (~768-1,200 MiB less on the cards
        # measured), even when the card is idle. Past that budget WDDM moves the engine's buffers into
        # shared system memory and decode/prefill speed collapses.
        margin_mib = ISTA_VK_BUDGET_MARGIN_MIB if vk_calibrated else ISTA_CUDA_BUDGET_MARGIN_MIB
        budget_gib = max(0.0, budget_mib - margin_mib) / 1024.0
        if vk_calibrated:
            # DXGI QueryVideoMemoryInfo().Budget typically reflects total_mib minus WDDM's OS cut without
            # deducting VRAM already held by browsers/DWM/dashboard (other_used = total_mib - free_mib).
            # Capping the inferred OS cut avoids double-counting if a driver/RDP already lowered budget_mib
            # while keeping other_used + engine safely below the WDDM eviction wall.
            wddm_os_cut_mib = min(max(0.0, total_mib - budget_mib), float(ISTA_VK_WDDM_OS_CUT_CAP_MIB))
            adapter_cap_gib = max(0.0, free_mib - wddm_os_cut_mib - margin_mib) / 1024.0
            budget_gib = min(budget_gib, adapter_cap_gib)
        if budget_gib < usable_gib:
            usable_gib = budget_gib
            os_reserve_gib = max(0.0, free_gib - usable_gib)
    extra_mib = max(0, min(3072, int(extra_vram_reserve_mib or 0))) if (vk_calibrated or cuda_calibrated) else 0
    if extra_mib > 0 and card is not None:
        extra_gib = extra_mib / 1024.0
        usable_gib = max(0.0, usable_gib - extra_gib)
        os_reserve_gib += extra_gib
    win_vk_hybrid_headroom_mib = float(ISTA_VK_WIN_HYBRID_HEADROOM_MIB) if (vk_calibrated and is_win and card is not None) else 0.0

    # Slots
    max_slots = 4 if (q4_mode == "coding-agents" or total_gib >= 22.0) else tuning.max_slots
    slots = max(1, min(max_slots, int(getattr(config, "slots", 1) or 1)))
    if q4_mode == "coding" and at_mode == "max_context":
        slots = 1
    checkpoints = 4 if slots == 1 else 2

    explicit_ctx = int(getattr(config, "context_size", 0) or 0) > 0
    req_kv = str(getattr(config, "kv_cache", "auto") or "auto").strip().lower()

    def costs(c: int, k: str, v: str, mtp: bool, *, dflash2: bool = False) -> tuple[float, float, float]:
        """GiB for (everything but KV with all 40 expert layers on GPU, the same with none of them, KV)."""
        if vk_calibrated:
            # Measured up to 1M tokens (524K: 18,586 MiB, 1M: 23,374 MiB with IQ3_XXS fully on the GPU): the
            # long-context cost is all in the KV term, there is no separate mask scratch on Vulkan.
            kv_mib = ista_vulkan_kv_mib(c, k, v)
            full = (ista_vulkan_peak_mib(key, c, k, v, mtp=mtp, dflash2=dflash2, slots=slots) - kv_mib) / 1024.0
            trunk = (ista_vulkan_peak_mib(key, c, k, v, cpu_layers=EXPERT_LAYERS, mtp=mtp, dflash2=dflash2, slots=slots) - kv_mib) / 1024.0
            return full, trunk, kv_mib / 1024.0
        if cuda_calibrated:
            kv_mib = ista_cuda_kv_mib(c, k, v)
            full = (ista_cuda_peak_mib(key, c, k, v, mtp=mtp, slots=slots) - kv_mib) / 1024.0
            trunk = (ista_cuda_peak_mib(key, c, k, v, cpu_layers=EXPERT_LAYERS, mtp=mtp, slots=slots) - kv_mib) / 1024.0
            return full, trunk, kv_mib / 1024.0
        # Long-context mask scratch
        scratch_gib = 1.10 if c >= 1_000_000 else (0.55 if c >= 524_288 else 0.0)
        # Account for CUDA/Vulkan runtime, FlashAttn workspace, compute graph, and long-context mask scratch
        runtime_gib = (1.85 if rt_backend == "cuda" else 1.95) + scratch_gib
        mtp_gib = ISTA_MTP_GIB if mtp else 0.0
        return (
            prof["gpu_gib"] + mtp_gib + runtime_gib,
            prof["trunk_gib"] + mtp_gib + runtime_gib,
            ista_kv_gib(c, slots, k, v, checkpoints=checkpoints),
        )

    def ram_layers(c: int, *, dflash2: bool = False) -> int:
        """Expert layers that leave the GPU at context `c` (Q4_0 KV, no MTP head)."""
        full, _, kv = costs(c, "q4_0", "q4_0", False, dflash2=dflash2)
        deficit_mib = (full + kv - usable_gib) * 1024.0
        if deficit_mib <= 0:
            return 0
        split_deficit = deficit_mib - (ISTA_VK_RESIDENT_OVERHEAD_MIB if vk_calibrated else 0.0) + win_vk_hybrid_headroom_mib
        return max(1, cpu_layers_to_free(layers_mib, split_deficit))

    def resident(c: int, *, dflash2: bool = False) -> bool:
        return ram_layers(c, dflash2=dflash2) == 0

    def solve(mtp: bool, *, dflash2: bool = False) -> dict:
        # Context window (explicit > 0 respected; Auto keeps fast 256K Balanced / 128K on 12 GB / 64K Max Speed)
        if explicit_ctx:
            ctx = max(8_192, min(NATIVE_CONTEXT, int(config.context_size)))
        elif at_mode == "max_speed" or q4_mode == "throughput":
            if vk_calibrated or tight_cuda:
                ctx = 131_072 if resident(131_072, dflash2=dflash2) else 65_536
            else:
                ctx = 131_072 if usable_gib >= 9.5 else 65_536
        elif at_mode == "max_context":
            if usable_gib >= 10.2:
                ctx = NATIVE_CONTEXT
            elif usable_gib >= 6.8:
                ctx = 524_288
            else:
                ctx = 262_144
        elif vk_calibrated:
            # Balanced: if all 40 expert layers fit on the GPU at 128K, take the widest clean 32K step up to
            # 256K that stays 100% GPU-resident (zero CPU handover, ~3x faster prompt processing, no wasted VRAM).
            # Otherwise avoid a sudden cliff (e.g. IQ2_S jumping from 1-3 CPU layers at 128K to 7-8 at 256K)
            # while still keeping 256K for already-hybrid configs up to ISTA_VK_BALANCED_CPU_LAYERS.
            if resident(131_072, dflash2=dflash2):
                ctx = next(
                    (c for c in (262_144, 229_376, 196_608, 163_840) if resident(c, dflash2=dflash2)),
                    131_072,
                )
            else:
                l128 = ram_layers(131_072, dflash2=dflash2)
                l256 = ram_layers(262_144, dflash2=dflash2)
                if l256 <= ISTA_VK_BALANCED_CPU_LAYERS and not (l128 <= 7 and l256 >= l128 + 4):
                    ctx = 262_144
                else:
                    ctx = 131_072
        elif tight_cuda:
            # 8-12 GB CUDA (e.g. RTX 4070 Ti 12 GB / RTX 3080 Ti / RTX 4060): keep 128K Balanced when 256K
            # would push >12 MoE expert layers into RAM (saves ~5-6 CPU layers = ~1.2 GiB VRAM).
            ctx = 262_144 if ram_layers(262_144) <= ISTA_CUDA_BALANCED_CPU_LAYERS else 131_072
        else:
            # Balanced: 256K sweet spot on 16-32 GB CUDA GPUs (zero WDDM spill on RTX 5090, 8+ GiB VRAM margin!)
            ctx = 262_144 if usable_gib >= 9.5 else 131_072

        # KV precision: Q8_0 only when 40/40 layers fit cleanly in VRAM with headroom (never risk WDDM spillover)
        sol_notes: list[str] = []
        kv_downgraded = False
        if req_kv != "auto" and "/" in req_kv:
            kv_k, kv_v = _sanitize_ista_kv(req_kv)
            if "nvfp4" in req_kv:
                sol_notes.append(f"Stock llama.cpp {ISTA_BUILD} uses Q4_0 KV instead of custom NVFP4 KV")
        else:
            q8_full, _, q8_kv = costs(ctx, "q8_0", "q8_0", mtp, dflash2=dflash2)
            q8_margin = 1.0 if ctx >= 524_288 else 0.25
            if q8_full + q8_kv + q8_margin <= usable_gib:
                kv_k, kv_v = ("q8_0", "q8_0")
            else:
                kv_k, kv_v = ("q4_0", "q4_0")
                if usable_gib >= 18.0:
                    kv_downgraded = True

        fixed_full_gib, trunk_min_gib, kv_gib = costs(ctx, kv_k, kv_v, mtp, dflash2=dflash2)
        # In auto mode, step context down if even with all 40 experts on CPU trunk + KV wouldn't fit
        if not explicit_ctx:
            while ctx > 32_768 and (trunk_min_gib + kv_gib > usable_gib):
                ctx //= 2
                fixed_full_gib, trunk_min_gib, kv_gib = costs(ctx, kv_k, kv_v, mtp, dflash2=dflash2)

        full_need_gib = fixed_full_gib + kv_gib
        if full_need_gib <= usable_gib:
            cpu_layers = 0
        elif vk_calibrated or cuda_calibrated:
            split_deficit = (
                (full_need_gib - usable_gib) * 1024.0
                - (ISTA_VK_RESIDENT_OVERHEAD_MIB if vk_calibrated else 0.0)
                + win_vk_hybrid_headroom_mib
            )
            cpu_layers = max(1, cpu_layers_to_free(layers_mib, split_deficit))
        else:
            deficit_mib = (full_need_gib - usable_gib) * 1024.0
            cpu_layers = min(EXPERT_LAYERS, max(1, math.ceil(deficit_mib / prof["expert_layer_mib"])))
        offload_mib = float(sum(layers_mib[:cpu_layers])) if (vk_calibrated or cuda_calibrated) else cpu_layers * prof["expert_layer_mib"]
        return {
            "ctx": ctx, "kv_k": kv_k, "kv_v": kv_v, "kv_gib": kv_gib, "kv_downgraded": kv_downgraded,
            "fixed_full_gib": fixed_full_gib, "trunk_min_gib": trunk_min_gib, "full_need_gib": full_need_gib,
            "cpu_layers": cpu_layers, "offload_mib": offload_mib, "notes": sol_notes,
            "fits": card is None or trunk_min_gib + kv_gib <= usable_gib,
        }

    spec_requested = bool(getattr(config, "spec_enabled", True))
    mtp_on = False
    dflash2_on = False
    spec_note = ""
    if vk_calibrated:
        if spec_requested:
            # On Vulkan (AMD RX 6800 XT / Intel Arc / hybrid), DFlash-2 Q4_K_M stacked with ngram-mod beats
            # both built-in MTP and plain ngram-mod (+20-34% decode, bit-exact greedy parity, constant 880 MiB
            # VRAM regardless of context length). Drop to zero-VRAM ngram-mod only if trunk + KV + DFlash-2
            # cannot fit at the requested context (e.g. 1M on tight VRAM).
            sol = solve(False, dflash2=True)
            wider_no_df = (
                at_mode == "max_context"
                and not explicit_ctx
                and sol["ctx"] < NATIVE_CONTEXT
                and solve(False, dflash2=False)["ctx"] > sol["ctx"]
            )
            if sol["fits"] and not wider_no_df:
                dflash2_on = True
            else:
                sol = solve(False, dflash2=False)
                spec_note = "DFlash-2 skipped at this context to fit trunk + KV in VRAM; using zero-VRAM ngram-mod"
        else:
            sol = solve(False, dflash2=False)
    elif cuda_calibrated:
        if spec_requested:
            if tight_cuda:
                # On 8-12 GB CUDA GPUs (RTX 4070 Ti / 3080 Ti / 4070 / 4060), embedded MTP consumes ~1.1-1.5 GiB
                # VRAM (pushing 5-7 extra MoE layers to RAM) and slows both decode and prefill; zero-VRAM
                # ngram-mod keeps 60-78% of experts on-GPU for ~19% faster decode and ~21% faster prefill.
                sol = solve(False, dflash2=False)
                spec_note = (
                    "Using zero-VRAM n-gram drafting instead of embedded MTP on <=12 GB CUDA to keep "
                    "5-7 more MoE expert layers on GPU"
                )
            else:
                sol_mtp = solve(True, dflash2=False)
                if sol_mtp["ctx"] >= 524_288:
                    # On llama.cpp b13171 CUDA, MTP draft buffers grow by +5-6 GiB at >=512K context;
                    # drop to zero-VRAM ngram-mod so 512K-1M stays fast and WDDM-safe.
                    sol = solve(False, dflash2=False)
                    spec_note = (
                        "Embedded MTP skipped at >=512K CUDA context (saves ~5 GiB draft VRAM); "
                        "using zero-VRAM ngram-mod"
                    )
                else:
                    mtp_on = True
                    sol = sol_mtp
        else:
            sol = solve(False, dflash2=False)
    else:
        mtp_on = spec_requested
        sol = solve(mtp_on, dflash2=False)

    if dflash2_on:
        spec_type = "ngram-mod,draft-dflash2"
    elif mtp_on:
        spec_type = "ngram-mod,draft-mtp"
    elif (vk_calibrated or cuda_calibrated) and spec_requested:
        spec_type = "ngram-mod"
    else:
        spec_type = "none"

    ctx, kv_k, kv_v, kv_gib = sol["ctx"], sol["kv_k"], sol["kv_v"], sol["kv_gib"]
    kv_downgraded = sol["kv_downgraded"]
    trunk_min_gib, full_need_gib, cpu_layers = sol["trunk_min_gib"], sol["full_need_gib"], sol["cpu_layers"]
    notes.extend(sol["notes"])

    if not sol["fits"]:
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
            "spec_type": spec_type, "split": False,
            "notes": notes, "warnings": [err], "error": err,
        }

    gpu_layers = EXPERT_LAYERS - cpu_layers
    est_ram_experts_gib = round(sol["offload_mib"] / 1024.0, 1)
    if vk_calibrated:
        peak_mib = ista_vulkan_peak_mib(
            key, ctx, kv_k, kv_v, cpu_layers=cpu_layers, mtp=mtp_on, dflash2=dflash2_on, slots=slots,
        )
        if cpu_layers > 0:
            peak_mib += win_vk_hybrid_headroom_mib
        used_vram_gib = min(usable_gib, peak_mib / 1024.0)
    elif cuda_calibrated:
        used_vram_gib = min(
            usable_gib,
            ista_cuda_peak_mib(
                key, ctx, kv_k, kv_v, cpu_layers=cpu_layers, mtp=mtp_on, slots=slots,
            ) / 1024.0,
        )
    else:
        used_vram_gib = min(usable_gib, full_need_gib - sol["offload_mib"] / 1024.0)
    draft_max = (
        (3 if cpu_layers == 0 else 2)
        if dflash2_on
        else ((4 if cpu_layers == 0 else tuning.draft_tokens) if mtp_on else 0)
    )
    kv_label = kv_k.upper() if kv_k == kv_v else f"{kv_k.upper()} K / {kv_v.upper()} V"
    # On >= 48 GiB RAM machines with enough headroom for the 21.8 GB Q8_0 PLE plus any CPU-offloaded
    # MoE expert layers, keep PLE resident in RAM (--lazy-mode off) to avoid per-token disk seeks;
    # otherwise --lazy-mode on keeps PLE lazy on SSD while --load-mode none still repacks CPU-offloaded
    # MoE weights for SIMD (~2x prefill, 3x less working-set RAM).
    ple_need_gib = 26.0 + (est_ram_experts_gib if cpu_layers > 0 else 0.0)
    ple_in_ram = bool(
        host_ram_gib >= max(48.0, ple_need_gib + 6.0)
        and (avail_ram_gib <= 0.0 or avail_ram_gib >= ple_need_gib)
    )
    ple_note = "PLE Q8_0 resident in RAM (0 GiB VRAM)" if ple_in_ram else "PLE Q8_0 lazy on SSD (0 GiB VRAM)"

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
    if rt_backend == "rocm" and is_win:
        missing_blas = llamacpp_engine.rocm_windows_blas_missing()
        if missing_blas:
            warnings.append(
                f"ROCm 10.0 on Windows requires {', '.join(missing_blas)} on PATH/HIP_PATH "
                "(not bundled in upstream llama.cpp zip)."
            )
    if dflash2_on:
        notes.append(
            f"DFlash-2 Q4_K_M + n-gram drafting active (--spec-type ngram-mod,draft-dflash2 --spec-draft-n-max {draft_max}, lossless)"
        )
    elif mtp_on:
        cuda_note = " + GPU backend sampling" if (rt_backend == "cuda" and cpu_layers == 0) else ""
        notes.append(
            f"Embedded Dec 7 MTP + n-gram drafting active (--spec-type {spec_type} --spec-draft-n-max {draft_max}{cuda_note})"
        )
    elif spec_note:
        notes.append(spec_note)
    if spec_type == "ngram-mod":
        notes.append("n-gram drafting active (--spec-type ngram-mod, 0 GiB VRAM, output unchanged)")
    flat_vram = bool(calibrated and getattr(config, "vulkan_flat_vram", False))
    if flat_vram:
        notes.append("Flat VRAM mode on: an earlier run overflowed into shared memory (vulkan_flat_vram in the settings file)")
    if extra_mib > 0:
        notes.append(f"VRAM guard cushion active (+{extra_mib / 1024.0:.1f} GiB reserve to prevent WDDM shared-memory overflow)")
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
        "needed_mib": math.ceil((used_vram_gib + os_reserve_gib) * 1024 - 1e-6),
        "free_gib": round(free_gib, 2),
        "cpu_layers": cpu_layers,
        "offload_mib": round(sol["offload_mib"], 1),
        "gpu_expert_pct": int(round(100.0 * gpu_layers / EXPERT_LAYERS)),
        "ple_in_ram": ple_in_ram,
        "runtime_backend": rt_backend,
        "spec_type": spec_type,
        "draft_max": draft_max,
        "flat_vram": flat_vram,
        "extra_vram_reserve_mib": extra_mib,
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
        if config.context_size > 0:
            context = min(context, config.context_size)
        pool_ctx = context if tuning.shared_pool else context * slots
        kv_k, kv_v = tuning.cache_k, tuning.cache_v
        shared_pool = tuning.shared_pool
        cpu_layers, _ = expert_placement(key, config.qwen4_profile, free_mib)

    args = [
        str(server_bin),
        "--model", str(_fpath(profile["base"])), "--alias", profile["model_id"],
        "--host", config.bind_host, "--port", str(config.api_port),
    ]
    vk_dev = ""
    if rt_backend == "cuda":
        args += ["--device", "CUDA0"]
    else:
        vk_dev = llamacpp_engine.resolve_ggml_device(server_bin, card, rt_backend) or ""
        if vk_dev:
            args += ["--device", vk_dev]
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
        # `--load-mode none` lets llama.cpp repack CPU-offloaded MoE experts for AVX2/AVX-512 SIMD and avoids
        # mapping the entire 13-15 GB base GGUF into the host working set (measured: ~2x prefill 1.56k -> 3.02k
        # tok/s, +5-14% decode, 3-8x lower working-set RAM), while `--lazy-mode on` keeps the 21.8 GB PLE lazy.
        args += ["--load-mode", "none", "-ot", "per_layer_token_embd=CPU"]
    elif ram or profile["ple"]:
        args += ["--load-mode", "none" if ram else "mmap", "-ot", "per_layer_token_embd=CPU"]
    if ram and not is_ista:
        args += ["--cache-ram", "24576"]
    if is_ista:
        if cpu_layers == EXPERT_LAYERS:
            batch_sz, ubatch = 1024, 128
        elif cpu_layers > 0 or pool_ctx >= 524_288 or rt_backend == "vulkan" or (
            rt_backend == "cuda" and free_mib is not None and free_mib < 18_500.0
        ):
            # Vulkan & <=16 GB CUDA: the VRAM model behind the plan was measured at ubatch 512; a larger compute buffer
            # would eat the margin of a plan that keeps all 40 expert layers on the GPU.
            batch_sz, ubatch = 2048, 512
        elif (
            rt_backend == "cuda"
            and card is not None
            and float(card.get("mem_total") or 0.0) >= 28_000.0
            and (free_mib is None or free_mib >= 25_000.0)
            and pool_ctx <= 262_144
        ):
            # 32 GB CUDA (RTX 5090) with ample free VRAM (+794 MiB vs ubatch 1024):
            # measured +15.8% pp25k (8,700 -> 10,075 t/s) and +7.5% dec25k on llama.cpp b13171.
            batch_sz, ubatch = 4096, 2048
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
    extra_tokens = shlex.split(config.extra_args.strip(), posix=os.name != "nt") if config.extra_args.strip() else []
    extra_flag_set = {tok for tok in extra_tokens if tok.startswith("-")}

    if cpu_layers:
        args += ["--n-cpu-moe", str(cpu_layers)]
    if tuning.threads and (cpu_layers > 0 or not is_ista):
        args += ["--threads", str(min(tuning.threads, os.cpu_count() or 1))]
    elif is_ista and rt_backend == "cuda" and cpu_layers == 0:
        # RTX 5090 / 100%-GPU CUDA tuning (measured on b13171: +13-17% decode):
        # keep sampling on GPU (--backend-sampling) and trim idle CPU spin (--threads 4 --poll 0).
        if not ({"--backend-sampling", "-bs"} & extra_flag_set):
            args.append("--backend-sampling")
        if "--samplers" not in extra_flag_set and "--sampler-seq" not in extra_flag_set and "--sampling-seq" not in extra_flag_set:
            args += ["--samplers", "top_k;top_p;temperature"]
        if "--repeat-penalty" not in extra_flag_set:
            args += ["--repeat-penalty", "1.0"]
        if not ({"--threads", "-t"} & extra_flag_set):
            args += ["--threads", str(min(4, os.cpu_count() or 1))]
        if "--poll" not in extra_flag_set:
            args += ["--poll", "0"]
    spec_on = bool(config.spec_enabled and tuning.draft_tokens)
    planned_spec = str(plan.get("spec_type") or "") if (is_ista and plan) else ""
    if planned_spec in ("none", "ngram-mod", "ngram-mod,draft-dflash2", "draft-dflash2"):
        spec_on = False  # handled below (either off, ngram-mod, or DFlash-2 parallel drafter)
    if planned_spec in ("ngram-mod,draft-dflash2", "draft-dflash2") and config.spec_enabled:
        df_path = file_paths.get(ISTA_DFLASH2_Q4) if file_paths is not None else (folder / ISTA_DFLASH2_Q4)
        if df_path is not None:
            draft_n = int((plan or {}).get("draft_max") or (3 if cpu_layers == 0 else 2))
            args += [
                "-md", str(df_path),
                "--spec-type", planned_spec,
                "--spec-draft-n-max", str(draft_n),
                "--spec-draft-p-min", "0",
            ]
            if vk_dev:
                args += ["--spec-draft-device", vk_dev]
            if cpu_layers > 0:
                args += ["--spec-draft-type-k", "q4_0", "--spec-draft-type-v", "q4_0"]
        else:
            args += ["--spec-type", "ngram-mod"]
    elif planned_spec == "ngram-mod" and config.spec_enabled:
        args += ["--spec-type", "ngram-mod"]
    if spec_on:
        mtp_spec = (
            planned_spec
            if planned_spec in ("ngram-mod,draft-mtp", "draft-mtp")
            else ("ngram-mod,draft-mtp" if is_ista else "draft-mtp")
        )
        mtp_n = int((plan or {}).get("draft_max") or (4 if (is_ista and cpu_layers == 0) else tuning.draft_tokens))
        args += ["--spec-type", mtp_spec, "--spec-draft-n-max", str(mtp_n),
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
    if extra_tokens:
        args += extra_tokens

    env = dict(os.environ)
    if rt_backend == "cuda":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        env.setdefault("GGML_CUDA_PDL", "1")
        env.setdefault("GGML_CUDA_GRAPH_OPT", "1")
        env.setdefault("GGML_CUDA_GRAPH_CHUNK_SIZE", "4096")
    elif rt_backend == "rocm":
        llamacpp_engine.apply_rocm_env(env, card)
    elif sys.platform == "win32":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    if is_ista and rt_backend == "vulkan" and bool(getattr(config, "vulkan_flat_vram", False)):
        # Flat VRAM mode: no host-visible (ReBAR-mapped) VRAM. With expert layers in RAM the mapped buffers
        # make dedicated usage grow by 1.1-1.7 GiB during long prompts (measured); this keeps it level.
        env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"] = "1"
    if config.api_key:
        env["LLAMA_API_KEY"] = config.api_key
    else:
        env.pop("LLAMA_API_KEY", None)
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), server_bin.parent)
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
        rt = backend if backend in ("cuda", "rocm") else "vulkan"
        tag = llamacpp_engine.pinned_tag(rt)
        server = prefix / "engine" / f"llama-{tag}-{rt}" / exe
        asset_map = ISTA_ASSETS[(plat, rt)]
        release_for = lambda _name: ISTA_RELEASE.replace(ISTA_BUILD, tag)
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
    if is_ista_profile(key) and backend == "rocm":
        missing_blas = llamacpp_engine.rocm_windows_blas_missing()
        if missing_blas:
            log(
                f"WARNING: Windows ROCm 10.0 build omits {', '.join(missing_blas)}. "
                "Ensure AMD ROCm 10.0 bin is on PATH or HIP_PATH."
            )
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
