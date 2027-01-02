"""Station-managed Strata Control, HIP/CUDA engine packages and Qwen4-35B-A3B packs.

Runs Qwen4-35B-A3B natively on AMD Radeon GPUs (RDNA 2 RX 6800 XT / 6900 XT / 6700 XT, RDNA 3 RX 7900 / 7800,
Strix Halo 8060S, RDNA 4 RX 9070 / R9700) via Strata's self-contained HIP runtime as well as NVIDIA CUDA GPUs
(RTX 20/30/40/50 and Pascal/Volta) — zero ROCm toolkit install, zero WSL, zero Python install required.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

from . import runtime_store

from ..config import data_dir, discover_sibling_assets, is_rx9070_16gb, linux_ld_library_path
from .runtime_download import (
    DownloadCancelled,
    download_verified,
    extract_archive,
    file_sha256,
    replace_dir_with_retry,
)

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ENGINE_LABEL = "Strata 0.1.101"
SHAPE = "q4_lite"
ARCH = "qwen4exp_q4_lite"
NATIVE_CONTEXT = 1_048_576
DEFAULT_CONTEXT = 262_144
MIN_CONTEXT = 8_192

STRATA_KV_MODES: tuple[str, ...] = ("auto", "int8", "k8v4", "q4_0", "fp16", "fp8")
STRATA_PLE_MODES: tuple[str, ...] = ("auto", "q4", "q8")
STRATA_PLE_IO_MODES: tuple[str, ...] = ("auto", "mmap", "ram", "direct")
STRATA_LOOP_MODES: tuple[str, ...] = ("off", "t2")
STRATA_DRAFTING_MODES: tuple[str, ...] = ("auto", "mtp", "dflash2", "off")

MAIN_SUBDIR = "main"
GGUF_PREP_SUBDIR = "gguf"
MAIN_DENSE_BYTES: dict[str, int] = {
    "Compact": 3_600_000_000,
    "Balanced": 3_600_000_000,
    "Ultra": 5_700_000_000,
}
MAIN_PACK_OVERHEAD_BYTES = 100_000_000
MAIN_MTP_RT_BYTES = 120_000_000
MAIN_VISION_MMPROJ_BYTES = 902_822_144
MAIN_VISION_GGUF = "mmproj-Qwen4-35B-A3B-Vision.gguf"
MAIN_PROFILE_FILE = "profile.bin"
MAIN_ENV: tuple[tuple[str, str], ...] = (("STRATA_PREFILL_CPU_SHARE", "auto"),)
STRATA_LOOP_RECOVERY_ENV = "AI_STATION_STRATA_LOOP_RECOVERY"

DFLASH2_DOWNLOAD_BYTES = 790_000_000
DFLASH2_PACK_NAMES: tuple[str, ...] = (
    "qwen4-35b-a3b-dflash2.q4_0-selq4.pack",
    "qwen4-35b-a3b-dflash2.q4_0.pack",
)

# ---- Pinned Strata Control package (Niko1221/Strata, MIT license) ----
CONTROL_VERSION = "0.1.101"
CONTROL_RELEASES = {
    "0.1.101": "https://github.com/Niko1221/Strata/releases/download/v0.2.49",
}
HIP_MIN_VERSION = (0, 1, 89)  # The first AMD release tested without the separate strata-q4-lite program.
CONTROL_ASSETS: dict[str, dict[str, tuple[str, int, str]]] = {
    "0.1.101": {
        "windows": (
            "strata-control-0.1.101-windows-x86_64.zip",
            64_590_380,
            "87fcadd82587b9bed9c2e545f2b4bb9603f27fa854128781a3ca889fc933f4e5",
        ),
        "linux": (
            "strata-control-0.1.101-linux-x86_64.tar.gz",
            97_575_204,
            "ba99dde241a35c15811ad0430889b488367976e42431940007914588264fd9c6",
        ),
    },
}

# ---- Pinned Qwen4 engine packages (strata-feed.json of v0.2.49; upstream keeps the old name strata-q4-lite) ----
# Key: (platform, backend, variant) -> package metadata with exact URL, byte size & SHA-256.
# Every package holds only the main engine. On Windows, one AMD package covers all card classes.
ENGINE_PACKAGES: dict[tuple[str, str, str], dict] = {
    ("windows", "hip", "rdna2"): {
        "version": "0.1.101",
        "platform_tag": "windows-x86_64",
        "backend": "hip",
        "variant": "rdna2",
        "archs": ("gfx1030", "gfx1031", "gfx1032"),
        "label": "Strata 0.1.101 (HIP RDNA2)",
        "asset": "strata-q4-lite-0.1.101-windows-x86_64-hip.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-windows-x86_64-hip.tar.gz",
        "size": 862_623_664,
        "sha256": "956068c4d40e9576981c2435e29ca4ab9e2bb7e3197eea153fb999495e33c8fe",
    },
    ("windows", "hip", "rdna3"): {
        "version": "0.1.101",
        "platform_tag": "windows-x86_64",
        "backend": "hip",
        "variant": "rdna3",
        "archs": ("gfx1100", "gfx1101", "gfx1102", "gfx1151"),
        "label": "Strata 0.1.101 (HIP RDNA3)",
        "asset": "strata-q4-lite-0.1.101-windows-x86_64-hip.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-windows-x86_64-hip.tar.gz",
        "size": 862_623_664,
        "sha256": "956068c4d40e9576981c2435e29ca4ab9e2bb7e3197eea153fb999495e33c8fe",
    },
    ("windows", "hip", "rx9070"): {
        "version": "0.1.101",
        "platform_tag": "windows-x86_64",
        "backend": "hip",
        "variant": "rx9070",
        "archs": ("gfx1200", "gfx1201"),
        "label": "Strata 0.1.101 (HIP RDNA4)",
        "asset": "strata-q4-lite-0.1.101-windows-x86_64-hip.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-windows-x86_64-hip.tar.gz",
        "size": 862_623_664,
        "sha256": "956068c4d40e9576981c2435e29ca4ab9e2bb7e3197eea153fb999495e33c8fe",
    },
    ("windows", "cuda", "cuda13"): {
        "version": "0.1.101",
        "platform_tag": "windows-x86_64",
        "backend": "cuda",
        "variant": "cuda13",
        "archs": ("sm_75", "sm_86", "sm_89", "sm_120", "compute_120"),
        "label": "Strata 0.1.101 (CUDA 13)",
        "asset": "strata-q4-lite-0.1.101-windows-x86_64-cuda-cuda13.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-windows-x86_64-cuda-cuda13.tar.gz",
        "size": 708_305_649,
        "sha256": "359bdadb4de9a3717db4deba9bff78c7d4666609e47e00f8095dbdb982e470f1",
    },
    ("windows", "cuda", "cuda12"): {
        "version": "0.1.101",
        "platform_tag": "windows-x86_64",
        "backend": "cuda",
        "variant": "cuda12",
        "archs": ("sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_120"),
        "label": "Strata 0.1.101 (CUDA 12)",
        "asset": "strata-q4-lite-0.1.101-windows-x86_64-cuda-cuda12.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-windows-x86_64-cuda-cuda12.tar.gz",
        "size": 1_210_165_699,
        "sha256": "c11b06c5154e838e80e8fe23296f7dc1db6937b177ce16ab1833782b3a503a30",
    },
    ("linux", "hip", "rx6000"): {
        "version": "0.1.101",
        "platform_tag": "linux-x86_64",
        "backend": "hip",
        "variant": "rx6000",
        "archs": ("gfx1030", "gfx1031", "gfx1032"),
        "label": "Strata 0.1.101 (HIP RDNA2)",
        "asset": "strata-q4-lite-0.1.101-linux-x86_64-hip-rx6000.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-linux-x86_64-hip-rx6000.tar.gz",
        "size": 324_402_696,
        "sha256": "d2e103c6aca88d81542a2a293efe2f01e6cf637e5eb2ff8a55f3fb8661a3470a",
    },
    ("linux", "hip", "rx7900"): {
        "version": "0.1.101",
        "platform_tag": "linux-x86_64",
        "backend": "hip",
        "variant": "rx7900",
        "archs": ("gfx1100", "gfx1101", "gfx1102"),
        "label": "Strata 0.1.101 (HIP RDNA3)",
        "asset": "strata-q4-lite-0.1.101-linux-x86_64-hip-rx7900.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-linux-x86_64-hip-rx7900.tar.gz",
        "size": 451_014_718,
        "sha256": "68e6c1832f738442c18cfa02f4c340cde18bcf8563c3f3652015e1898bdbb887",
    },
    ("linux", "hip", "halo"): {
        "version": "0.1.101",
        "platform_tag": "linux-x86_64",
        "backend": "hip",
        "variant": "halo",
        "archs": ("gfx1151",),
        "label": "Strata 0.1.101 (HIP Strix Halo)",
        "asset": "strata-q4-lite-0.1.101-linux-x86_64-hip-halo.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-linux-x86_64-hip-halo.tar.gz",
        "size": 207_582_851,
        "sha256": "0c5806a0f981a3cc270631990acd21d83c5690413a50ec8bae3fb9c8177031a3",
    },
    ("linux", "hip", "rx9070"): {
        "version": "0.1.101",
        "platform_tag": "linux-x86_64",
        "backend": "hip",
        "variant": "rx9070",
        "archs": ("gfx1200", "gfx1201"),
        "label": "Strata 0.1.101 (HIP RDNA4)",
        "asset": "strata-q4-lite-0.1.101-linux-x86_64-hip-rx9070.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-linux-x86_64-hip-rx9070.tar.gz",
        "size": 661_959_989,
        "sha256": "b295de36a46e9333bd9649cc3ae7ba23562d9bbdd98a7f6660681e8855cf45fe",
    },
    ("linux", "cuda", "cuda13"): {
        "version": "0.1.101",
        "platform_tag": "linux-x86_64",
        "backend": "cuda",
        "variant": "cuda13",
        "archs": ("sm_75", "sm_86", "sm_89", "sm_120", "compute_120"),
        "label": "Strata 0.1.101 (CUDA 13)",
        "asset": "strata-q4-lite-0.1.101-linux-x86_64-cuda-cuda13.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-linux-x86_64-cuda-cuda13.tar.gz",
        "size": 734_001_059,
        "sha256": "086da87c6b1f093fd87197f8029b4866aaf68451314999700c8e4566b42a8438",
    },
    ("linux", "cuda", "cuda12"): {
        "version": "0.1.101",
        "platform_tag": "linux-x86_64",
        "backend": "cuda",
        "variant": "cuda12",
        "archs": ("sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_120"),
        "label": "Strata 0.1.101 (CUDA 12)",
        "asset": "strata-q4-lite-0.1.101-linux-x86_64-cuda-cuda12.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.49/strata-q4-lite-0.1.101-linux-x86_64-cuda-cuda12.tar.gz",
        "size": 1_240_648_383,
        "sha256": "39926c17724842ac5e5cd4cb99e077d92e583d9712f50db1255e60a50cb948b1",
    },
}

# ---- Pinned Hugging Face Qwen4-35B-A3B Strata Packs (Apache 2.0) ----
HF_REPO = "strata-engine/Qwen4-35B-A3B-Strata"
HF_REV = "be0314cb8e869650794a139c336a62af475ec561"
MODEL_DIR = "Qwen4-35B-A3B-Strata"

# local_name -> (remote_path, bytes, sha256)
FILES: dict[str, tuple[str, int, str]] = {
    "Qwen4-35B-A3B-Compact.strata": (
        "Qwen4-35B-A3B-Compact.strata",
        11_489_329_152,
        "57bd0ebba1813cbbc0677803fe63ea35a09bb6131273da765a8a2dde979a4829",
    ),
    "Qwen4-35B-A3B-Balanced.strata": (
        "Qwen4-35B-A3B-Balanced.strata",
        22_636_199_936,
        "8f2ee55fe78b42653909e2d21caa8a120e7e9cf055b4af30506b2beca1340be7",
    ),
    "Qwen4-35B-A3B-Ultra.strata": (
        "Qwen4-35B-A3B-Ultra.strata",
        28_078_309_376,
        "63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438",
    ),
    "Qwen4-35B-A3B-PLE-Q4.gguf": (
        "Qwen4-35B-A3B-PLE-Q4.gguf",
        11_520_226_288,
        "2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60",
    ),
    "Qwen4-35B-A3B-PLE-Q8_0.gguf": (
        "Qwen4-35B-A3B-PLE-Q8_0.gguf",
        21_760_423_792,
        "d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56",
    ),
    "Qwen4-35B-A3B-MTP.strata": (
        "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata",
        375_226_368,
        "33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248",
    ),
    "Qwen4-35B-A3B-Vision.strata": (
        "Qwen4-35B-A3B-Vision.strata",
        893_190_144,
        "950cf1924f70cc7022d77a8608e2530441c877c4668095571392ded39f2005b0",
    ),
    "Qwen4-35B-A3B-Loop.safetensors": (
        "Qwen4-35B-A3B-Loop.safetensors",
        147_355_424,
        "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2",
    ),
}

# Earlier MTP SHA-256 accepted if already on disk from a sibling Strata install
MTP_EARLIER_SHAS: frozenset[str] = frozenset({
    "a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2",
})

TOKENIZER_FILES: dict[str, tuple[str, int, str]] = {
    "tokenizer.json": (
        "tokenizer/tokenizer.json",
        13_305_274,
        "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    ),
    "tokenizer_config.json": (
        "tokenizer/tokenizer_config.json",
        8_645,
        "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
    ),
    "chat_template.jinja": (
        "tokenizer/chat_template.jinja",
        11_897,
        "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    ),
    "generation_config.json": (
        "tokenizer/generation_config.json",
        201,
        "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    ),
}

PLE_FILES: dict[str, str] = {
    "q4": "Qwen4-35B-A3B-PLE-Q4.gguf",
    "q8": "Qwen4-35B-A3B-PLE-Q8_0.gguf",
}
MTP_FILE = "Qwen4-35B-A3B-MTP.strata"
VISION_FILE = "Qwen4-35B-A3B-Vision.strata"
LOOP_FILE = "Qwen4-35B-A3B-Loop.safetensors"
TOKENIZER_PRE = "qwen35"
COMPILED_TOKENIZER_FILES: tuple[str, ...] = ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja")

# Calibrated Qwen4-35B-A3B Strata memory constants (from Niko1221/Strata qwen4_fit.py)
GIB = 1 << 30
KV_BYTES_PER_TOKEN: dict[str, int] = {
    "fp16": 20_480,
    "int8": 10_560,
    "fp8": 10_560,
    "k8v4": 8_160,
    "q4_0": 5_760,
}
KV_STEP_ORDER: tuple[str, ...] = ("int8", "k8v4", "q4_0")
INDEXER_BYTES_PER_TOKEN = 1_280
GDN_STATE_BYTES = 30 * 32 * 128 * 128 * 4  # ~60 MiB fixed per slot
TRUNK_GIB = 2.6
WORK_GIB = 1.2
VISION_GPU_GIB = 1.2
OS_RAM_RESERVE_GIB = 6.0
PLE_Q8_MIN_RAM_GIB = 28.0  # Prefer Q8_0 PLE (~6% less drift, 0 GiB VRAM, SSD-mmap) on >= 28 GiB RAM (32 GB+ PCs)

# Upstream Strata measured 1280 MiB as the stable Windows WDDM reserve floor on RX 9070 XT 16 GB (#8387;
# below it WDDM pages to RAM, while 1536 MiB was too tight with CPU prompt share).
RX9070_WIN_VRAM_RESERVE_MIB = 1280
RX9070_LINUX_MTP_VRAM_RESERVE_MIB = 1024
RX9070_LINUX_VRAM_RESERVE_MIB = 512

BUILDS: dict[str, dict] = {
    "qwen4-strata-compact": {
        "build": "Compact",
        "file": "Qwen4-35B-A3B-Compact.strata",
        "bytes": FILES["Qwen4-35B-A3B-Compact.strata"][1],
        "expert_gib": 8.0,
        "api_model_id": "qwen4-35b-a3b-compact",
        "short": "Qwen4 Strata Compact",
        "title": "Qwen4 35B A3B · Strata Compact",
        "quant_badge": "STRATA COMPACT",
        "badge": "AMD & 12-16 GB · 1M",
        "tier": "16gb",
        "min_vram_gib": 8,
        "recommended_ram_gib": 24,
        "top1_pct": 89.3,
        "kl": 0.213,
        "tagline": (
            "Qwen4 35B A3B via Strata (HIP / CUDA): 11.5 GB compact pack with dynamic GPU expert cache, "
            "MTP drafting, and optional Looped-Qwen4 — fits resident on 16 GB cards like RX 6800 XT even with desktop VRAM used."
        ),
        "why_choose": (
            "Fits virtually 100% resident in ~12–13 GiB free VRAM on 16 GB AMD/NVIDIA cards (with PLE table in host RAM), "
            "delivering fast decode and built-in MTP speculative drafting without needing ROCm or WSL."
        ),
        "best_for": "12–16 GB AMD Radeon (RX 9070 XT / 6800 XT / 6900 XT / 6700 XT / 7800 XT) and non-Blackwell NVIDIA GPUs.",
        "tradeoff": "89.3% next-token match vs BF16 (KL 0.21); choose Balanced if you have >= 32–48 GB RAM and prefer higher fidelity over peak speed.",
    },
    "qwen4-strata-balanced": {
        "build": "Balanced",
        "file": "Qwen4-35B-A3B-Balanced.strata",
        "bytes": FILES["Qwen4-35B-A3B-Balanced.strata"][1],
        "expert_gib": 18.2,
        "api_model_id": "qwen4-35b-a3b-balanced",
        "short": "Qwen4 Strata Balanced",
        "title": "Qwen4 35B A3B · Strata Balanced",
        "quant_badge": "STRATA BALANCED",
        "badge": "96.8% Match · Hybrid",
        "tier": "24gb",
        "min_vram_gib": 12,
        "recommended_ram_gib": 32,
        "top1_pct": 96.8,
        "kl": 0.027,
        "tagline": (
            "Near-lossless Qwen4 35B A3B (96.8% top-1 match) via Strata HIP/CUDA: resident on 24 GB GPUs "
            "or fast hybrid GPU-cache + host-RAM streaming on 16 GB cards like RX 6800 XT."
        ),
        "why_choose": (
            "Keeps hot MoE experts, attention, and KV cache on GPU while streaming cold experts from pinned host RAM — "
            "combining 96.8% BF16 fidelity with Strata's MTP drafting on both AMD HIP and NVIDIA CUDA."
        ),
        "best_for": "24 GB GPUs (RX 7900 XTX / RTX 4090 / 3090) or 16 GB GPUs (RX 9070 XT / 6800 XT) with >= 32–48 GB host RAM prioritizing quality.",
        "tradeoff": "22.6 GB pack; on 16 GB cards (~13 GiB free) roughly half of routed experts stream from host RAM.",
    },
    "qwen4-strata-ultra": {
        "build": "Ultra",
        "file": "Qwen4-35B-A3B-Ultra.strata",
        "bytes": FILES["Qwen4-35B-A3B-Ultra.strata"][1],
        "expert_gib": 23.3,
        "api_model_id": "qwen4-35b-a3b-ultra",
        "short": "Qwen4 Strata Ultra",
        "title": "Qwen4 35B A3B · Strata Ultra",
        "quant_badge": "STRATA ULTRA",
        "badge": "97.6% Match · 32 GB",
        "tier": "32gb",
        "min_vram_gib": 16,
        "recommended_ram_gib": 48,
        "top1_pct": 97.6,
        "kl": 0.013,
        "tagline": (
            "Highest-precision Strata Qwen4 35B A3B pack (97.6% BF16 match, KL 0.013) for 32 GB AMD/NVIDIA GPUs "
            "(Radeon AI PRO R9700, RTX 6000 Ada, RTX 5090) or 24 GB hybrid workstations."
        ),
        "why_choose": (
            "Maximum Qwen4 accuracy on non-Blackwell 32 GB AMD & NVIDIA GPUs with native MTP drafting and optional 2-step Loop."
        ),
        "best_for": "32 GB AMD (R9700) and non-Blackwell 32 GB NVIDIA workstations, or 24 GB GPUs with >= 48 GB RAM.",
        "tradeoff": "28.1 GB pack; spills cold experts to host RAM on < 32 GB GPUs.",
    },
    "qwen4-strata-iq2s": {
        "source": "gguf",
        "build": "GSQ-RCO-IQ2_S",
        "prep_slug": "gsq-rco-iq2_s",
        "file": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "bytes": 13_386_391_840,
        "trunk_view_bytes": 12_899_605_824,
        "pack_bytes": 1_800_000_000,
        "expert_gib": 9.8,
        "api_model_id": "qwen4-35b-a3b-gsq-rco-iq2_s",
        "short": "Qwen4 Strata IQ2_S",
        "title": "Qwen4 35B A3B · Strata GSQ-RCO IQ2_S",
        "quant_badge": "STRATA 2.75-BIT",
        "badge": "AMD HIP · 16 GB",
        "tier": "16gb",
        "min_vram_gib": 10,
        "recommended_ram_gib": 32,
        "bpw": 2.75,
        "recovery_pct": 95.3,
        "top1_pct": None,
        "kl": None,
        "run_env": {"STRATA_SPEC_COST": "1"},
        "tagline": (
            "ISTA-DASLab 2.75-bit GSQ-RCO GGUF (13.4 GB, 95.3% BF16 recovery) on Strata's native HIP/CUDA main engine "
            "with embedded MTP drafting and STRATA_SPEC_COST=1 — reuses the existing ISTA IQ2_S GGUF."
        ),
        "why_choose": (
            "Much higher fidelity than Strata Compact while keeping near-resident speed on 16 GB AMD RDNA 4 "
            "and faster prefill/decode than llama.cpp Vulkan (shares shard 1 + Q8_0 PLE with ISTA/Basalt)."
        ),
        "best_for": "16 GB AMD RX 9070 / RX 9070 XT / RX 7900 / RX 6800 XT and non-Blackwell 16–24 GB NVIDIA GPUs.",
        "tradeoff": "Requires one-time local trunk/pack preparation (~15.5 GB extra disk, 0 GB extra download).",
    },
    "qwen4-strata-iq3xxs": {
        "source": "gguf",
        "build": "GSQ-RCO-IQ3_XXS",
        "prep_slug": "gsq-rco-iq3_xxs",
        "file": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "bytes": 15_537_914_144,
        "trunk_view_bytes": 15_051_128_128,
        "pack_bytes": 1_800_000_000,
        "expert_gib": 11.7,
        "api_model_id": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
        "short": "Qwen4 Strata IQ3_XXS",
        "title": "Qwen4 35B A3B · Strata GSQ-RCO IQ3_XXS",
        "quant_badge": "STRATA 3.25-BIT",
        "badge": "Near-BF16 · HIP",
        "tier": "16gb",
        "min_vram_gib": 10,
        "recommended_ram_gib": 48,
        "bpw": 3.25,
        "recovery_pct": 100.0,
        "top1_pct": None,
        "kl": None,
        "run_env": {},
        "tagline": (
            "ISTA-DASLab 3.25-bit GSQ-RCO GGUF (15.5 GB, near-BF16 avg) on Strata's native HIP/CUDA main engine "
            "with embedded MTP drafting and dynamic expert cache — reuses the existing ISTA IQ3_XXS GGUF."
        ),
        "why_choose": (
            "Near-BF16 quality via native HIP/CUDA main engine with zero Vulkan offload penalty; "
            "hot experts stay in 16 GB VRAM while any overflow streams from host RAM."
        ),
        "best_for": "16–32 GB AMD RX 9070 / XT / RX 7900 / R9700 (with >= 32–64 GB RAM) and non-Blackwell NVIDIA GPUs.",
        "tradeoff": "Requires one-time local trunk/pack preparation (~17.5 GB extra disk, 0 GB extra download); 1 slot on AMD HIP.",
    },
    "qwen4-strata-q3kxxs": {
        "source": "gguf",
        "build": "GSQ-RCO-Q3_K_XXS",
        "prep_slug": "gsq-rco-q3_k_xxs",
        "file": "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf",
        "bytes": 14_460_526_880,
        "trunk_view_bytes": 13_973_740_864,
        "pack_bytes": 1_800_000_000,
        "expert_gib": 10.7,
        "api_model_id": "qwen4-35b-a3b-gsq-rco-q3_k_xxs",
        "short": "Qwen4 Strata Q3_K_XXS",
        "title": "Qwen4 35B A3B · Strata GSQ-RCO Q3_K_XXS",
        "quant_badge": "STRATA 3.0-BIT K",
        "badge": "K-Quant · 16 GB",
        "tier": "16gb",
        "min_vram_gib": 10,
        "recommended_ram_gib": 48,
        "bpw": 3.00,
        "recovery_pct": None,
        "top1_pct": None,
        "kl": 0.098,
        "run_env": {},
        "tagline": (
            "ISTA-DASLab 3.0-bit GSQ-RCO K-quant GGUF (14.5 GB, KL 0.098) on Strata's HIP/CUDA main engine "
            "with MMQ K-quant prefill on RDNA 4 and embedded MTP drafting."
        ),
        "why_choose": (
            "Uses standard K-quant experts (Q2_K/Q3_K) sized specifically for 16 GB cards, enabling Strata's "
            "STRATA_MMQ_KQ prompt kernels (+10–17% prefill on gfx12) without sacrificing accuracy."
        ),
        "best_for": "16 GB AMD RX 9070 / XT with >= 48–64 GB RAM wanting K-quant MMQ prefill speed.",
        "tradeoff": "Requires one-time local trunk/pack preparation (~16.5 GB extra disk); 1 slot on AMD HIP.",
    },
    "qwen4-strata-q3k": {
        "source": "gguf",
        "build": "GSQ-RCO-Q3_K",
        "prep_slug": "gsq-rco-q3_k",
        "file": "Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf",
        "bytes": 16_614_736_160,
        "trunk_view_bytes": 16_127_950_144,
        "pack_bytes": 1_800_000_000,
        "expert_gib": 12.6,
        "api_model_id": "qwen4-35b-a3b-gsq-rco-q3_k",
        "short": "Qwen4 Strata Q3_K",
        "title": "Qwen4 35B A3B · Strata GSQ-RCO Q3_K",
        "quant_badge": "STRATA 3.5-BIT K",
        "badge": "K-Quant · 16–24 GB",
        "tier": "16gb",
        "min_vram_gib": 12,
        "recommended_ram_gib": 48,
        "bpw": 3.50,
        "recovery_pct": None,
        "top1_pct": None,
        "kl": None,
        "run_env": {},
        "tagline": (
            "ISTA-DASLab 3.5-bit GSQ-RCO K-quant GGUF (16.6 GB) on Strata's HIP/CUDA main engine "
            "with MMQ K-quant prefill on RDNA 4 and embedded MTP drafting."
        ),
        "why_choose": (
            "Higher 3.5-bit K-quant precision for 16 GB cards with >= 48–64 GB RAM (small hybrid expert overflow) "
            "or 24 GB GPUs (100% resident), using Strata's fast MMQ K-quant prefill path."
        ),
        "best_for": "16–24 GB AMD RX 9070 / XT / RX 7900 XTX with >= 48–64 GB RAM.",
        "tradeoff": "Requires one-time local trunk/pack preparation (~19.5 GB extra disk); 1 slot on AMD HIP.",
    },
}

# Pinned Hugging Face GGUF artifacts for native Strata GSQ-RCO builds (shared with `qwen4-ista-*`).
# Key: local filename -> (repo, revision, remote_path, bytes, sha256)
ISTA_DIR = "Qwen4-35B-A3B-ISTA-GSQ-RCO"
ISTA_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_REV = "57c1c9fe6aeb68330d48cbe970f17e514896ba88"
ISTA_KQ_REV = "fb2076cf859b596140ca665b2f51b4d5ed91568d"
ISTA_PLE_Q8_FILE = "Qwen4-35B-A3B-ngram-Q8_0.gguf"
ISTA_PLE_Q8_ALT = "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
ISTA_VISION_FILE = "mmproj-Qwen4-35B-A3B-BF16.gguf"
GGUF_MTP_BYTES = 576 * 1024 * 1024
GGUF_MTP_RT_DIR = "mtp-rt-blk40"
GGUF_PROFILE_FILE = "expert-profile-40x256.bin"
GGUF_FILES: dict[str, tuple[str, str, str, int, str]] = {
    "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf": (
        ISTA_REPO, ISTA_REV, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        13_386_391_840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
    ),
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": (
        ISTA_REPO, ISTA_REV, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        15_537_914_144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
    ),
    "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf": (
        ISTA_REPO, ISTA_KQ_REV, "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf",
        14_460_526_880, "34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe",
    ),
    "Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf": (
        ISTA_REPO, ISTA_KQ_REV, "Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf",
        16_614_736_160, "9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5",
    ),
    ISTA_PLE_Q8_FILE: (
        ISTA_REPO, ISTA_REV, f"ngram/{ISTA_PLE_Q8_FILE}",
        21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
    ),
    ISTA_VISION_FILE: (
        ISTA_REPO, ISTA_REV, ISTA_VISION_FILE,
        902_822_048, "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a",
    ),
}


def is_gguf_build(model_id: str | None) -> bool:
    return bool(model_id and model_id in BUILDS and BUILDS[model_id].get("source") == "gguf")

_RDNA4_RE = re.compile(r"\b(?:rx\s*90[67]0(?:\s*(?:xt|gre))?|r9700|ai\s*pro\s*r9|gfx120[01])\b", re.I)
_STRIX_HALO_RE = re.compile(r"\b(?:8060s|strix\s*halo|ryzen\s*ai\s*max|gfx1151)\b", re.I)
_RDNA3_RE = re.compile(r"\b(?:rx\s*7[6789]\d0|pro\s*w7[6789]\d0|w7[6789]\d0|gfx110[012])\b", re.I)
_RDNA2_RE = re.compile(r"\b(?:rx\s*6[6789]\d0|pro\s*w6[68]\d0|w6[68]\d0|gfx103[012])\b", re.I)
_AMD_UNSUPPORTED_RE = re.compile(r"\b(?:780m|760m|890m|880m|8050s|8040s|rx\s*5[567]\d0|vega|gfx1103|gfx115[02]|gfx101\d|gfx90\d)\b", re.I)
_CUDA12_RE = re.compile(r"\b(?:gtx\s*10\d0|p100|p40|v100|titan\s*(?:xp|v)|quadro\s*p\d000)\b", re.I)
_AMD_PCI_TO_FAMILY: dict[str, str] = {
    # RDNA 4 (gfx1200 / gfx1201)
    "0x7550": "rdna4", "0x7551": "rdna4", "0x7590": "rdna4", "0x7591": "rdna4",
    # Strix Halo (gfx1151)
    "0x1586": "halo",
    # RDNA 3 (gfx1100 / gfx1101 / gfx1102)
    "0x7448": "rdna3", "0x7449": "rdna3", "0x744a": "rdna3", "0x744c": "rdna3", "0x745e": "rdna3",
    "0x7470": "rdna3", "0x7479": "rdna3", "0x747e": "rdna3",
    "0x7480": "rdna3", "0x7483": "rdna3", "0x7489": "rdna3",
    # RDNA 2 (gfx1030 / gfx1031 / gfx1032)
    "0x73a5": "rdna2", "0x73ab": "rdna2", "0x73ae": "rdna2", "0x73af": "rdna2", "0x73bf": "rdna2",
    "0x73d5": "rdna2", "0x73da": "rdna2", "0x73db": "rdna2", "0x73df": "rdna2",
    "0x73e3": "rdna2", "0x73ef": "rdna2", "0x73ff": "rdna2",
}


def current_platform() -> str:
    return "windows" if os.name == "nt" else "linux"


def detect_engine_target(card: dict | None, plat: str | None = None) -> tuple[str, str] | None:
    """Return `(backend, variant)` matching `ENGINE_PACKAGES[(plat, backend, variant)]`, or None if unsupported."""
    if not card:
        return None
    p = plat or current_platform()
    name = str(card.get("name") or "")
    vendor = str(card.get("vendor") or "").lower()
    low = name.lower()

    if vendor == "nvidia" or any(t in low for t in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "a100", "h100", "h200", "l40")):
        variant = "cuda12" if _CUDA12_RE.search(name) else "cuda13"
        return ("cuda", variant) if (p, "cuda", variant) in ENGINE_PACKAGES else None

    if vendor == "amd" or "radeon" in low or "amd" in low:
        probe = f"{name} {card.get('arch') or ''}".strip()
        if _AMD_UNSUPPORTED_RE.search(probe):
            return None
        if _RDNA4_RE.search(probe):
            variant = "rx9070"
        elif _STRIX_HALO_RE.search(probe):
            variant = "rdna3" if p == "windows" else "halo"
        elif _RDNA3_RE.search(probe):
            variant = "rdna3" if p == "windows" else "rx7900"
        elif _RDNA2_RE.search(probe):
            variant = "rdna2" if p == "windows" else "rx6000"
        else:
            pci_raw = str(card.get("pci_device_id") or "").strip().lower()
            if not pci_raw:
                m = re.search(r"\b(0x[0-9a-f]{4})\b", low)
                pci_raw = m.group(1) if m else ""
            elif not pci_raw.startswith("0x") and re.fullmatch(r"[0-9a-f]{4}", pci_raw):
                pci_raw = "0x" + pci_raw
            fam = _AMD_PCI_TO_FAMILY.get(pci_raw)
            if fam == "rdna4":
                variant = "rx9070"
            elif fam == "halo":
                variant = "rdna3" if p == "windows" else "halo"
            elif fam == "rdna3":
                variant = "rdna3" if p == "windows" else "rx7900"
            elif fam == "rdna2":
                variant = "rdna2" if p == "windows" else "rx6000"
            else:
                return None
        return ("hip", variant) if (p, "hip", variant) in ENGINE_PACKAGES else None

    return None


def select_engine_package(card: dict | None, plat: str | None = None) -> dict | None:
    p = plat or current_platform()
    target = detect_engine_target(card, p)
    if target is None:
        return None
    return ENGINE_PACKAGES.get((p, target[0], target[1]))


def unsupported_card_reason(card: dict | None) -> str:
    if not card:
        return "No GPU detected — cannot select a Strata engine package."
    name = str(card.get("name") or "this GPU")
    vendor = str(card.get("vendor") or "").lower()
    if vendor == "intel" or "intel" in name.lower() or "arc" in name.lower():
        return "Strata Qwen4 .strata packs require an AMD Radeon (RX 6000/7000/9000, Strix Halo) or NVIDIA CUDA GPU (no Intel SYCL .strata host yet)."
    if vendor == "amd" or "radeon" in name.lower():
        return f"{name} is not supported by Strata Qwen4 HIP packages (requires RX 6000 RDNA2, RX 7000 RDNA3, Strix Halo 8060S, or RX 9000 RDNA4)."
    return f"{name} is not supported by Strata Qwen4 prebuilt packages."


def components_root(own_prefix: Path) -> Path:
    """STRATA_COMPONENTS_DIR managed by AI Station."""
    return own_prefix / "engine" / "strata-components"


def strata_data_dir(own_prefix: Path) -> Path:
    """STRATA_DATA_DIR managed by AI Station (stores packed DFlash2 drafters and Control state)."""
    return own_prefix / "engine" / "strata-data"


def control_python(control_root: Path) -> Path:
    if os.name == "nt":
        return control_root / "python" / "python.exe"
    return control_root / "python" / "bin" / "python3"


def _control_complete(root: Path, pkg: dict | None = None) -> bool:
    if pkg and pkg.get("shape") == "glimmer" and not (root / "strata_control" / "glimmer_family.py").is_file():
        return False
    return (
        (root / "serve" / "server.py").is_file()
        and (root / "strata_control" / "qwen4_family.py").is_file()
        and control_python(root).is_file()
    )


def _locate_control_root(folder: Path, pkg: dict | None = None) -> Path | None:
    if _control_complete(folder, pkg):
        return folder
    if not folder.is_dir():
        return None
    for child in sorted(folder.iterdir()):
        if child.is_dir() and _control_complete(child, pkg):
            return child
    return None


def engine_exe_name() -> str:
    return "strata-q4-lite.exe" if os.name == "nt" else "strata-q4-lite"


def main_engine_exe_name() -> str:
    return "strata.exe" if os.name == "nt" else "strata"


def vision_exe_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("strata-vision.exe", "strata-vision-hip.exe")
    return ("strata-vision", "strata-vision-hip")


def has_q4lite_engine(folder: Path | None) -> bool:
    return bool(folder and (folder / engine_exe_name()).is_file())


def has_main_engine(folder: Path | None) -> bool:
    return bool(folder and (folder / main_engine_exe_name()).is_file())


def find_vision_exe(engine_dir: Path | None) -> Path | None:
    if not engine_dir:
        return None
    for name in vision_exe_names():
        cand = engine_dir / name
        if cand.is_file():
            return cand
    return None


def hip_devices(engine_dir: Path, env: dict[str, str]) -> list[dict]:
    """The AMD devices as the engine numbers them. Those it has no code for are left out."""
    exe = engine_dir / ("strata-device.exe" if os.name == "nt" else "strata-device")
    try:
        text = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, errors="replace", timeout=20,
                              creationflags=NO_WINDOW, env=env).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for block in re.split(r"^device (?=\d+:)", text, flags=re.M)[1:]:
        head, _, rest = block.partition("\n")
        index, _, name = head.partition(":")
        arch = re.search(r"^\s*arch\s+(gfx[0-9a-f]+)", rest, re.M)
        if not re.search(r"^\s*cannot run:", rest, re.M):
            found.append({"index": int(index), "name": name.strip(), "arch": arch[1] if arch else ""})
    return found


def _hip_name_variants(name: str) -> set[str]:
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


def find_hip_device(engine_dir: Path, name: str, archs: tuple[str, ...], env: dict[str, str]) -> int:
    """The engine's number for the card called `name`. Dashboard numbers say nothing about it."""
    devices = hip_devices(engine_dir, env)
    target = name.strip().casefold()
    matches = [d for d in devices if d["name"].casefold() == target]
    if not matches:
        want = _hip_name_variants(name)
        matches = [d for d in devices if want & _hip_name_variants(d["name"])]
    if not matches:
        matches = [d for d in devices if d["arch"] in archs]
    if len(matches) != 1:
        seen = ", ".join(f"{d['name']} ({d['arch']})" for d in devices) or "none"
        raise RuntimeError(f"Cannot tell which card is {name} for Strata. Cards it can use: {seen}")
    return matches[0]["index"]


def _engine_complete(folder: Path) -> bool:
    return (has_main_engine(folder) or has_q4lite_engine(folder)) and (folder / "engine-component.json").is_file()


def _engine_version(folder: Path) -> tuple[int, ...]:
    try:
        version = json.loads((folder / "engine-component.json").read_text(encoding="utf-8"))["version"]
        return tuple(int(part) for part in version.split("."))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return ()


def _engine_usable(folder: Path, pkg: dict) -> bool:
    """AMD needs `HIP_MIN_VERSION` or newer. Older ones run several slots or Loop on a separate program only."""
    if pkg.get("shape") == "glimmer":
        return (folder / pkg["exe"]).is_file() and _engine_version(folder) == tuple(map(int, pkg["version"].split(".")))
    if pkg["backend"] != "hip":
        return _engine_complete(folder)
    return _engine_complete(folder) and has_main_engine(folder) and _engine_version(folder) >= HIP_MIN_VERSION


def _locate_engine_root(folder: Path, pkg: dict | None = None) -> Path | None:
    def usable(path: Path) -> bool:
        return _engine_usable(path, pkg) if pkg else _engine_complete(path)

    if usable(folder):
        return folder
    if not folder.is_dir():
        return None
    for child in sorted(folder.iterdir()):
        if child.is_dir() and usable(child):
            return child
    return None


def _sibling_strata_roots() -> list[Path]:
    roots: list[Path] = []
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        roots.append(local_app / "Strata")
    else:
        home = Path.home()
        xdg_data = Path(os.environ.get("XDG_DATA_HOME") or str(home / ".local" / "share"))
        roots.append(xdg_data / "strata")
    explicit = os.environ.get("STRATA_DATA_DIR")
    if explicit:
        roots.insert(0, Path(explicit))
    return [r for r in roots if r.is_dir()]


def control_version(pkg: dict | None) -> str:
    if pkg and pkg.get("control_version"):
        return pkg["control_version"]
    return CONTROL_VERSION


def find_control(own_prefix: Path, pkg: dict | None = None) -> Path | None:
    """Locate Strata Control (serve/server.py + bundled Python 3.12) in AI Station or a sibling Strata install."""
    found = _locate_control_root(own_prefix / "engine" / f"strata-control-{control_version(pkg)}", pkg)
    if found is not None:
        return found
    for sib in _sibling_strata_roots():
        term = sib / "terminal"
        if not term.is_dir():
            continue
        for cand in sorted(term.iterdir(), reverse=True):
            if pkg and (pkg.get("control_version") or pkg["backend"] == "hip") and not re.search(
                rf"(?<![\d.]){re.escape(control_version(pkg))}(?![\d.])", cand.name
            ):
                continue
            found = _locate_control_root(cand, pkg)
            if found is not None:
                return found
    return None


def engine_install_dir(own_prefix: Path, pkg: dict) -> Path:
    return components_root(own_prefix) / "shapes" / pkg.get("shape", SHAPE) / "engine" / _package_tag(pkg)


def _package_tag(pkg: dict) -> str:
    """Version, platform and card class as upstream names the package. AMD on Windows has no card class."""
    return pkg["asset"].removeprefix("strata-q4-lite-").removeprefix("strata-glimmer-").removesuffix(".tar.gz")


def find_engine(own_prefix: Path, pkg: dict | None) -> tuple[Path | None, Path | None]:
    """Return `(engine_dir, components_dir)` for `pkg` in AI Station or a sibling Strata install."""
    if pkg is None:
        return None, None
    own_comp = components_root(own_prefix)
    own_dir = engine_install_dir(own_prefix, pkg)
    found = _locate_engine_root(own_dir, pkg)
    if found is not None:
        return found, own_comp

    # Check sibling Strata components directory (zero-copy reuse)
    tag_suffix = "-" + _package_tag(pkg).partition("-")[2]
    for sib in _sibling_strata_roots():
        comp = sib / "components"
        shape_eng = comp / "shapes" / pkg.get("shape", SHAPE) / "engine"
        if not shape_eng.is_dir():
            continue
        for cand in sorted(shape_eng.iterdir(), reverse=True):
            if cand.is_dir() and cand.name.endswith(tag_suffix):
                found = _locate_engine_root(cand, pkg)
                if found is not None:
                    return found, comp
    return None, None


def update_key(pkg: dict) -> str:
    return f"strata-{pkg['backend']}-{pkg['variant']}"


def resolve_runtime(prefix: Path, pkg: dict | None):
    """Select Control and its engine together, including during an atomic update.

    An AMD update older than `HIP_MIN_VERSION` is ignored, so the pinned pair is used or installed instead.
    """
    if pkg and not pkg.get("shape"):
        root = runtime_store.selected(prefix, update_key(pkg))
        if root and _control_complete(root / "control") and _engine_usable(root / "shape", pkg):
            control, version = runtime_store.version(root).split("-")
            label = f"Strata {version} ({pkg['variant']}) / Control {control}"
            return root / "control", root / "shape", root, dict(pkg, version=version, label=label)
    engine, comp = find_engine(prefix, pkg)
    return find_control(prefix, pkg), engine, comp, pkg


def candidate_model_dirs(own_models_dir: Path) -> list[Path]:
    dirs = [own_models_dir / MODEL_DIR]
    for mdir in discover_sibling_assets()["model_dirs"]:
        dirs.append(mdir / MODEL_DIR)
        dirs.append(mdir / "qwen4-35b-a3b")
    for sib in _sibling_strata_roots():
        dirs.append(sib / "models" / "qwen4-35b-a3b")
        dirs.append(sib / "models" / MODEL_DIR)
    seen: set[str] = set()
    out: list[Path] = []
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def find_model_file(own_models_dir: Path, filename: str) -> Path | None:
    meta = FILES.get(filename)
    expected_size = meta[1] if meta else None
    for folder in candidate_model_dirs(own_models_dir):
        cand = folder / filename
        try:
            if cand.is_file() and (expected_size is None or cand.stat().st_size == expected_size):
                return cand
        except OSError:
            continue
    return None


def candidate_gguf_dirs(own_models_dir: Path) -> list[Path]:
    dirs = [own_models_dir / ISTA_DIR, own_models_dir / MODEL_DIR]
    for mdir in discover_sibling_assets()["model_dirs"]:
        dirs.append(mdir / ISTA_DIR)
        dirs.append(mdir / "qwen4-35b-a3b")
        dirs.append(mdir / MODEL_DIR)
    for sib in _sibling_strata_roots():
        dirs.append(sib / "models" / "qwen4-35b-a3b")
        dirs.append(sib / "models" / ISTA_DIR)
    seen: set[str] = set()
    out: list[Path] = []
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def find_gguf_file(own_models_dir: Path, filename: str, *, alt_names: tuple[str, ...] = ()) -> Path | None:
    """Locate a pinned GGUF shard / PLE / mmproj across `ISTA_DIR`, Strata folders, and sibling installs."""
    meta = GGUF_FILES.get(filename)
    expected_size = meta[3] if meta else None
    names = (filename, *alt_names)
    for folder in candidate_gguf_dirs(own_models_dir):
        for name in names:
            cand = folder / name
            try:
                if cand.is_file() and (expected_size is None or cand.stat().st_size == expected_size):
                    return cand
            except OSError:
                continue
    return None


def gguf_hf_url(filename: str) -> str:
    repo, rev, remote_path, _size, _sha = GGUF_FILES[filename]
    return f"https://huggingface.co/{repo}/resolve/{rev}/{remote_path}?download=true"


def find_dflash2_pack(data_root: Path | None) -> Path | None:
    """Locate a packed Qwen4 DFlash2 drafter (`.q4_0-selq4.pack` preferred over `.q4_0.pack`)."""
    roots: list[Path] = []
    if data_root is not None:
        roots.append(data_root)
    roots.extend(_sibling_strata_roots())
    for root in roots:
        df_dir = root / "dflash2"
        if not df_dir.is_dir():
            continue
        for name in DFLASH2_PACK_NAMES:
            cand = df_dir / name
            try:
                if cand.is_file() and cand.stat().st_size > 100_000_000:
                    return cand
            except OSError:
                continue
    return None


def find_raw_tokenizer_dir(own_models_dir: Path) -> Path | None:
    """Locate the 4 raw Hugging Face tokenizer files required by `qwen4_main_prepare`."""
    for folder in candidate_model_dirs(own_models_dir):
        tok_dir = folder / "tokenizer"
        try:
            if tok_dir.is_dir() and all(
                (tok_dir / name).is_file() and (tok_dir / name).stat().st_size == size
                for name, (_, size, _) in TOKENIZER_FILES.items()
            ):
                return tok_dir
        except OSError:
            continue
    return None


def is_compiled_tokenizer_dir(folder: Path) -> bool:
    """Return True if `folder` holds a Strata-compiled tokenizer (`vocab.json`, `merges.txt`, `token_type.json`, `chat_template.jinja`)."""
    try:
        return folder.is_dir() and all(
            (folder / name).is_file() and (folder / name).stat().st_size > 0
            for name in COMPILED_TOKENIZER_FILES
        )
    except OSError:
        return False


def compiled_tokenizer_dir(raw_tokenizer_dir: Path) -> Path:
    """Return the Strata-compiled tokenizer directory corresponding to `raw_tokenizer_dir`.

    Never writes into `raw_tokenizer_dir` itself so the 13.3 MB Hugging Face `tokenizer.json`
    stays intact and verified alongside `strata-pack/tokenizer/{vocab.json, merges.txt, ...}`.
    """
    if is_compiled_tokenizer_dir(raw_tokenizer_dir):
        return raw_tokenizer_dir
    return raw_tokenizer_dir.parent / "strata-pack" / "tokenizer"


def find_tokenizer_dir(own_models_dir: Path) -> Path | None:
    for folder in candidate_model_dirs(own_models_dir):
        tok_dir = folder / "tokenizer"
        try:
            if tok_dir.is_dir() and all(
                (tok_dir / name).is_file() and (tok_dir / name).stat().st_size == size
                for name, (_, size, _) in TOKENIZER_FILES.items()
            ):
                return tok_dir
            if is_compiled_tokenizer_dir(tok_dir):
                return tok_dir
        except OSError:
            continue
    # Also accept already-compiled tokenizer from a sibling Strata install (`packs/qwen4*/tokenizer`)
    for sib in _sibling_strata_roots():
        packs = sib / "packs"
        if not packs.is_dir():
            continue
        try:
            for cand in sorted(packs.iterdir(), reverse=True):
                if cand.is_dir() and "qwen4" in cand.name.lower():
                    tdir = cand / "tokenizer"
                    if is_compiled_tokenizer_dir(tdir):
                        return tdir
        except OSError:
            continue
    return None


def station_tokenizer_dir(models: Path) -> Path:
    return models / MODEL_DIR / "strata-pack" / "tokenizer"


def _launch_tokenizer_dir(config, raw: Path) -> Path:
    existing = compiled_tokenizer_dir(raw)
    if is_compiled_tokenizer_dir(existing):
        return existing.resolve()
    # The runner can compile missing files here. A discovered raw tokenizer is read-only.
    own = station_tokenizer_dir(config.resolved_models_dir())
    fallback = data_dir() / "strata-packs" / MODEL_DIR / "tokenizer"
    return (fallback if not is_compiled_tokenizer_dir(own) and is_compiled_tokenizer_dir(fallback) else own).resolve()


def _run_helper(cmd: list[str], *, timeout: float, cancelled: Callable[[], bool] | None,
                **kwargs) -> subprocess.CompletedProcess:
    """Drain both pipes while checking cancellation, even when Control produces no output."""
    if cancelled and cancelled():
        raise DownloadCancelled("Strata preparation cancelled")
    deadline = time.monotonic() + timeout
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=os.name != "nt",
                          encoding="utf-8", errors="replace", creationflags=NO_WINDOW, **kwargs) as proc:
        try:
            while True:
                if cancelled and cancelled():
                    raise DownloadCancelled("Strata preparation cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                try:
                    stdout, stderr = proc.communicate(timeout=min(remaining, 0.25) if cancelled else remaining)
                    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            # Control can spawn a packer that inherits its pipes. Stop both before draining.
            from ..supervisor import _terminate_process_tree

            if not _terminate_process_tree(proc):
                proc.kill()
            proc.communicate()
            raise


def ensure_compiled_tokenizer(
    control_root: Path,
    raw_tokenizer_dir: Path,
    compiled_dir: Path | None = None,
    log: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Compile HF `tokenizer.json` -> Strata `vocab.json`/`merges.txt`/`token_type.json` using Strata's bundled Python."""
    if is_compiled_tokenizer_dir(raw_tokenizer_dir):
        return raw_tokenizer_dir
    target = compiled_dir or compiled_tokenizer_dir(raw_tokenizer_dir)
    if is_compiled_tokenizer_dir(target):
        return target
    py = control_python(control_root.resolve())
    if not py.is_file():
        return target
    out_parent = target.parent
    try:
        out_parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        out_parent = data_dir() / "strata-packs" / MODEL_DIR
        out_parent.mkdir(parents=True, exist_ok=True)
        target = out_parent / "tokenizer"
        if is_compiled_tokenizer_dir(target):
            return target
    if log:
        log("Compiling Strata tokenizer (vocab.json / merges.txt) from Hugging Face tokenizer files")
    code = (
        "import os, shutil, sys, tempfile; "
        "from pathlib import Path; "
        "ctrl = Path(sys.argv[1]); raw = Path(sys.argv[2]); out_parent = Path(sys.argv[3]); pre = sys.argv[4]; "
        "sys.path.insert(0, str(ctrl / 'tools')); sys.path.insert(0, str(ctrl)); "
        "import strata_tokenizer; "
        "dst = out_parent / 'tokenizer'; dst.mkdir(parents=True, exist_ok=True); "
        "tmp_root = Path(tempfile.mkdtemp(dir=str(out_parent), prefix='.tok-stage-'));\n"
        "try:\n"
        "  strata_tokenizer.extract_hf(raw, tmp_root, pre=pre)\n"
        "  staged = tmp_root / 'tokenizer'\n"
        "  for extra in ('tokenizer_config.json', 'generation_config.json'):\n"
        "    if (raw / extra).is_file() and not (staged / extra).is_file():\n"
        "      shutil.copy2(raw / extra, staged / extra)\n"
        "  names = [p.name for p in staged.iterdir() if p.is_file() and p.name != 'vocab.json']\n"
        "  for n in names:\n"
        "    os.replace(staged / n, dst / n)\n"
        "  if (staged / 'vocab.json').is_file():\n"
        "    os.replace(staged / 'vocab.json', dst / 'vocab.json')\n"
        "finally:\n"
        "  shutil.rmtree(tmp_root, ignore_errors=True)\n"
    )
    proc = _run_helper(
        [str(py), "-I", "-B", "-c", code, str(control_root.resolve()), str(raw_tokenizer_dir.resolve()), str(out_parent.resolve()), TOKENIZER_PRE],
        timeout=120, cancelled=cancelled,
    )
    if proc.returncode != 0 or not is_compiled_tokenizer_dir(target):
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        raise RuntimeError(f"Failed to compile Strata tokenizer: {err[:300]}")
    return target


def main_disk_need_bytes(build_name: str, *, mtp: bool = True, vision: bool = False) -> int:
    """Local disk bytes needed to convert a `.strata` tier for the main `strata` engine (excluding 5 GB headroom)."""
    dense = MAIN_DENSE_BYTES.get(build_name, MAIN_DENSE_BYTES["Compact"])
    return int(dense + MAIN_PACK_OVERHEAD_BYTES + (MAIN_MTP_RT_BYTES if mtp else 0) + (MAIN_VISION_MMPROJ_BYTES if vision else 0))


def gguf_disk_need_bytes(build: dict, *, mtp: bool = True) -> int:
    trunk = int(build.get("trunk_view_bytes") or build["bytes"])
    pack = int(build.get("pack_bytes") or 1_800_000_000)
    return trunk + pack + (GGUF_MTP_BYTES if mtp else 0)


def main_tier_paths(base_dir: Path, build_name: str) -> dict[str, Path]:
    """Layout matching `qwen4_family.main_paths(base_dir, build_name)` (`<base>/main/<tier>/...`)."""
    d = base_dir / MAIN_SUBDIR / build_name.lower()
    return {
        "dir": d,
        "hf": d / "hf",
        "gguf": d / f"{build_name}.gguf",
        "pack": d / "pack",
        "profile": d / MAIN_PROFILE_FILE,
        "mtp_dir": d / "mtp",
        "mtp_rt": d / "mtp" / "rt",
        "vision_dir": d / "vision",
        "mmproj": d / "vision" / MAIN_VISION_GGUF,
    }


def is_main_tier_prepared(paths: dict[str, Path], *, need_mtp: bool = False, need_vision: bool = False) -> bool:
    try:
        if not (
            paths["gguf"].is_file()
            and (paths["pack"] / "native_experts.txt").is_file()
            and (paths["pack"] / ".strata-q4s-pack-fixed").is_file()
            and (paths["pack"] / "tokenizer" / "vocab.json").is_file()
            and paths["profile"].is_file()
        ):
            return False
        if need_mtp and not all((paths["mtp_rt"] / f).is_file() for f in ("dense.bin", "dense.txt", "experts.txt")):
            return False
        if need_vision and not paths["mmproj"].is_file():
            return False
        return True
    except OSError:
        return False


def find_main_tier_paths(
    own_models_dir: Path,
    model_path: Path | None,
    build_name: str,
    *,
    need_mtp: bool = False,
    need_vision: bool = False,
) -> dict[str, Path] | None:
    """Locate an already-converted main-route tier (reusing sibling Strata conversions when present)."""
    bases: list[Path] = []
    if model_path is not None:
        bases.append(model_path.parent)
    bases.append(own_models_dir / MODEL_DIR)
    bases.append(data_dir() / "strata-packs" / MODEL_DIR)
    bases.extend(candidate_model_dirs(own_models_dir))
    seen: set[str] = set()
    for base in bases:
        k = str(base).lower()
        if k in seen:
            continue
        seen.add(k)
        cand = main_tier_paths(base, build_name)
        if is_main_tier_prepared(cand, need_mtp=need_mtp, need_vision=need_vision):
            return cand
    return None


def gguf_prep_paths(base_dir: Path, build: dict) -> dict[str, Path]:
    """Prepared trunk view, native pack, STRP profile, and blk.40 MTP runtime for a GSQ-RCO GGUF build."""
    slug = str(build.get("prep_slug") or build["build"].lower())
    d = base_dir / GGUF_PREP_SUBDIR / slug
    trunk_name = f"trunk40-{build['build']}.gguf"
    return {
        "dir": d,
        "gguf": d / trunk_name,
        "pack": d / "pack",
        "profile": d / GGUF_PROFILE_FILE,
        "mtp_rt": d / GGUF_MTP_RT_DIR,
    }


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _has_gguf_magic(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 4:
        return False
    with path.open("rb") as fh:
        return fh.read(4) == b"GGUF"


def is_gguf_prepared(paths: dict[str, Path], *, need_mtp: bool = False) -> bool:
    try:
        if not (
            _has_gguf_magic(paths["gguf"])
            and _nonempty_file(paths["pack"] / "native_experts.txt")
            and is_compiled_tokenizer_dir(paths["pack"] / "tokenizer")
            and _nonempty_file(paths["profile"])
        ):
            return False
        if need_mtp and not all(_nonempty_file(paths["mtp_rt"] / f) for f in ("dense.bin", "dense.txt", "experts.txt")):
            return False
        return True
    except OSError:
        return False


def find_gguf_prep_paths(models: Path, build: dict, *, need_mtp: bool) -> dict[str, Path] | None:
    for base in (models / MODEL_DIR, data_dir() / "strata-packs" / MODEL_DIR):
        paths = gguf_prep_paths(base, build)
        if is_gguf_prepared(paths, need_mtp=need_mtp):
            return paths
    return None


def _run_control_script(
    control_root: Path,
    code: str,
    args: list[str],
    *,
    data_root: Path | None = None,
    timeout: int = 3600,
    log: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    py = control_python(control_root.resolve())
    if not py.is_file():
        raise RuntimeError(f"Strata Control Python missing: {py}")
    env = dict(os.environ)
    if data_root is not None:
        env["STRATA_DATA_DIR"] = str(data_root.resolve())
    env.setdefault("PYTHONIOENCODING", "utf-8")
    prelude = "import sys\nif sys.platform == 'win32': sys.modules['_wmi'] = None\n"
    proc = _run_helper(
        [str(py), "-I", "-B", "-u", "-c", prelude + code, str(control_root.resolve()), *args],
        cwd=str(control_root.resolve()),
        env=env,
        timeout=timeout,
        cancelled=cancelled,
    )
    payload: dict | None = None
    for raw in (proc.stdout or "").splitlines():
        if raw.startswith("AI_STATION_JSON:"):
            try:
                payload = json.loads(raw[len("AI_STATION_JSON:"):])
            except ValueError:
                pass
        elif log and raw.strip():
            log(f"[strata] {raw.strip()}")
    if proc.returncode != 0 or payload is None:
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()[-8:]
        raise RuntimeError(f"Strata helper failed (exit {proc.returncode}): {' | '.join(tail)}")
    return payload


def _writable_prep_base(preferred: Path) -> Path:
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=preferred, prefix=".ai-station-write-test-"):
            pass
        return preferred
    except OSError:
        fallback = data_dir() / "strata-packs" / MODEL_DIR
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def ensure_main_tier_prepared(
    control_root: Path,
    model_path: Path,
    ple_path: Path,
    raw_tokenizer_dir: Path,
    build_name: str,
    *,
    mtp_path: Path | None = None,
    vision_path: Path | None = None,
    out_base: Path,
    data_root: Path | None = None,
    log: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Run Strata Control's one-time `setup.qwen4_main_prepare` (local conversion, 0 GB download)."""
    base = _writable_prep_base(out_base)
    paths = main_tier_paths(base, build_name)
    if is_main_tier_prepared(paths, need_mtp=mtp_path is not None, need_vision=vision_path is not None):
        return {"ok": True, "reason": None, "paths": paths, "mtp_ok": mtp_path is not None, "vision_ok": vision_path is not None}
    if log:
        need_gb = main_disk_need_bytes(build_name, mtp=mtp_path is not None, vision=vision_path is not None) / 1e9
        log(f"Preparing Strata {build_name} for the main engine (~{need_gb:.1f} GB local conversion, 0 GB download)...")
    code = """
import json, sys
from pathlib import Path
ctrl = Path(sys.argv[1])
base, strata_p, ple_p, tok_p = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
build_name = sys.argv[6]
mtp_p = Path(sys.argv[7]) if sys.argv[7] else None
vis_p = Path(sys.argv[8]) if sys.argv[8] else None
sys.path.insert(0, str(ctrl / 'tools'))
sys.path.insert(0, str(ctrl))
from strata_control import qwen4_family as qf
import setup
tok = {name: tok_p / name for name in qf.TOKENIZER_FILES if (tok_p / name).is_file()}
if len(tok) != len(qf.TOKENIZER_FILES):
    raise RuntimeError(f"Missing raw HF tokenizer files in {tok_p}")
mp = qf.main_paths(base, build_name)
res = setup.qwen4_main_prepare(mp, strata_p, ple_p, tok, mtp_p, vis_p, build=build_name)
print("AI_STATION_JSON:" + json.dumps({
    "ok": bool(res.get("ok")),
    "reason": res.get("reason"),
    "message": res.get("message"),
    "mtp_ok": bool(res.get("mtp_ok")),
    "vision_ok": bool(res.get("vision_ok")),
}))
"""
    res = _run_control_script(
        control_root,
        code,
        [
            str(base.resolve()),
            str(model_path.resolve()),
            str(ple_path.resolve()),
            str(raw_tokenizer_dir.resolve()),
            build_name,
            str(mtp_path.resolve()) if mtp_path is not None else "",
            str(vision_path.resolve()) if vision_path is not None else "",
        ],
        data_root=data_root,
        log=log,
        cancelled=cancelled,
    )
    res["paths"] = paths
    return res


def ensure_gguf_prepared(
    control_root: Path,
    shard1_path: Path,
    build: dict,
    *,
    backend: str = "hip",
    prepare_mtp: bool = True,
    out_base: Path,
    data_root: Path | None = None,
    log: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Run Strata Control's one-time GGUF trunk split, native pack, profile, and blk.40 MTP extraction."""
    base = _writable_prep_base(out_base)
    paths = gguf_prep_paths(base, build)
    if is_gguf_prepared(paths, need_mtp=prepare_mtp):
        return {"ok": True, "paths": paths, "mtp_ok": prepare_mtp}
    if log:
        need_gb = gguf_disk_need_bytes(build, mtp=prepare_mtp) / 1e9
        log(f"Preparing {build['build']} for Strata main engine (~{need_gb:.1f} GB local conversion, 0 GB download)...")
    code = """
import json, sys
from pathlib import Path
ctrl = Path(sys.argv[1])
prep_dir, shard1, build_name, backend, want_mtp = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6] == '1'
sys.path.insert(0, str(ctrl / 'tools'))
sys.path.insert(0, str(ctrl))
from strata_control import qwen4_family as qf
import setup
def _nonempty(p):
    return p.is_file() and p.stat().st_size > 0
def _has_gguf(p):
    if not p.is_file() or p.stat().st_size < 4:
        return False
    with p.open('rb') as fh:
        return fh.read(4) == b'GGUF'
def _tok_ok(d):
    return d.is_dir() and all(_nonempty(d / f) for f in ('vocab.json', 'merges.txt', 'token_type.json', 'chat_template.jinja'))
prep_dir.mkdir(parents=True, exist_ok=True)
pack = prep_dir / 'pack'
trunk = setup.qwen4_gguf_prepare(prep_dir, shard1, pack, build_name)
tokdir = pack / 'tokenizer'
if not _tok_ok(tokdir):
    setup.qwen4_tokenizer_dir(trunk, tokdir, None, shard1.parent)
profile = prep_dir / qf.GGUF_PROFILE_FILE
qf.ensure_gguf_profile(profile, backend=backend)
mtp_rt = setup.qwen4_gguf_file_mtp_rt(prep_dir, build_name, shard1) if want_mtp else None
mtp_ok = bool(mtp_rt and all(_nonempty(Path(mtp_rt) / f) for f in ('dense.bin', 'dense.txt', 'experts.txt')))
print("AI_STATION_JSON:" + json.dumps({
    "ok": bool(trunk and _has_gguf(Path(trunk)) and _nonempty(pack / 'native_experts.txt') and _tok_ok(tokdir) and _nonempty(profile)),
    "trunk": str(trunk),
    "mtp_ok": mtp_ok,
}))
"""
    res = _run_control_script(
        control_root,
        code,
        [
            str(paths["dir"].resolve()),
            str(shard1_path.resolve()),
            str(build["build"]),
            backend,
            "1" if prepare_mtp else "0",
        ],
        data_root=data_root,
        log=log,
        cancelled=cancelled,
    )
    if res.get("trunk"):
        paths["gguf"] = Path(str(res["trunk"]))
    res["paths"] = paths
    if not res.get("ok") or (prepare_mtp and not res.get("mtp_ok")):
        raise RuntimeError(f"Failed to prepare {build['build']} for Strata main engine")
    if not is_gguf_prepared(paths, need_mtp=prepare_mtp):
        raise RuntimeError(f"Prepared {build['build']} artifacts for Strata main engine are incomplete")
    return res


def ensure_dflash2_pack(
    control_root: Path,
    data_root: Path,
    engine_exe: Path | None = None,
    *,
    log: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Download, verify, and pack `RadixArk/Qwen4-35B-A3B-Dflash2` using Strata Control's `drafting_fetch`."""
    existing = find_dflash2_pack(data_root)
    if existing is not None:
        return existing
    data_root.mkdir(parents=True, exist_ok=True)
    if log:
        log("Downloading and packing Qwen4 DFlash-2 drafter (~0.79 GB download) via Strata Control...")
    code = """
import json, sys
from pathlib import Path
ctrl, data_dir = Path(sys.argv[1]), Path(sys.argv[2])
eng = sys.argv[3] or None
sys.path.insert(0, str(ctrl / 'tools'))
sys.path.insert(0, str(ctrl))
from strata_control import drafting_fetch
pack = drafting_fetch.ensure_qwen4(data_dir, engine=eng, progress=lambda msg, d, t: print(f"{msg} ({d}/{t})" if t else msg, flush=True))
print("AI_STATION_JSON:" + json.dumps({"ok": bool(pack and Path(pack).is_file()), "pack": str(pack)}))
"""
    res = _run_control_script(
        control_root,
        code,
        [str(data_root.resolve()), str(engine_exe.resolve()) if engine_exe is not None else ""],
        data_root=data_root,
        log=log,
        cancelled=cancelled,
    )
    pack = Path(str(res["pack"]))
    if not pack.is_file():
        raise RuntimeError("Strata DFlash-2 drafter pack was not created")
    return pack


def kv_gib(context: int, slots: int = 1, kv: str = "int8") -> float:
    bpt = KV_BYTES_PER_TOKEN.get(kv, KV_BYTES_PER_TOKEN["int8"])
    return (max(MIN_CONTEXT, int(context)) * (bpt + INDEXER_BYTES_PER_TOKEN) + GDN_STATE_BYTES) * max(1, int(slots)) / GIB


def weights_gib(model_id: str, *, mtp: bool = True, dflash2: bool = False, loop: bool = False, vision: bool = False) -> float:
    b = BUILDS[model_id]
    n = int(b["bytes"])
    if dflash2 and not loop:
        n += 755_000_000  # ~0.72 GiB DFlash-2 Q4_0-selq4 runtime + scratch
    elif mtp and not loop:
        n += GGUF_MTP_BYTES if is_gguf_build(model_id) else FILES[MTP_FILE][1]
    if loop:
        n += FILES[LOOP_FILE][1]
    return n / GIB + (VISION_GPU_GIB if vision else 0.0)


def effective_ple(
    config,
    model_id: str,
    host_ram_gib: float,
    free_vram_gib: float,
    own_models_dir: Path | None = None,
) -> tuple[str, str | None]:
    """Choose PLE table (`'q8'` or `'q4'`) — reuses existing table on disk; otherwise prefers Q8_0 on >= 28 GiB RAM.

    Unsloth benchmarks show Q8_0 PLE drifts ~6% less than 4-bit PLE (while BF16 adds no gain over Q8_0),
    and the table uses 0 GiB VRAM (read 1 row/token from OS page cache / SSD mmap).
    """
    if is_gguf_build(model_id):
        return "q8", None
    del free_vram_gib
    asked = str(getattr(config, "strata_ple", "auto") or "auto").strip().lower()
    if asked in ("q4", "q8"):
        return asked, None
    # Auto: reuse existing table on disk so switching or updating never triggers a surprise 21.8 GB download
    if own_models_dir is not None:
        if find_model_file(own_models_dir, PLE_FILES["q8"]) is not None:
            return "q8", "Reusing Q8_0 PLE table already present on disk"
        if find_model_file(own_models_dir, PLE_FILES["q4"]) is not None:
            return "q4", "Reusing Q4 PLE table already present on disk (set PLE to Q8_0 for ~6% less drift)"
    if host_ram_gib <= 0 or host_ram_gib >= PLE_Q8_MIN_RAM_GIB:
        return "q8", None
    return "q4", None


def rx9070_vram_reserve_mib(*, is_windows: bool, mtp_on: bool = True) -> int:
    """Return the calibrated Strata `--vram-reserve` (MiB) for 16 GB RX 9070 / RX 9070 XT."""
    if is_windows:
        return RX9070_WIN_VRAM_RESERVE_MIB
    return RX9070_LINUX_MTP_VRAM_RESERVE_MIB if mtp_on else RX9070_LINUX_VRAM_RESERVE_MIB


def _extra_env_map(extra_env: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in str(extra_env or "").strip().split():
        if "=" in pair:
            k, v = pair.split("=", 1)
            k = k.strip()
            if k:
                out[k] = v.strip()
    return out


def _extra_env_keys(extra_env: str | None) -> set[str]:
    return set(_extra_env_map(extra_env))


def _extra_arg_flags(extra_tokens: list[str]) -> set[str]:
    return {tok.split("=", 1)[0] for tok in extra_tokens if tok.startswith("--")}


def effective_loop_recovery(extra_env: str | None = None) -> str | bool:
    """Resolve Qwen4 Strata `reasoning_loop_recovery` mode (default `'wrap'`, override via `AI_STATION_STRATA_LOOP_RECOVERY`)."""
    env_map = _extra_env_map(extra_env)
    raw = env_map.get(STRATA_LOOP_RECOVERY_ENV)
    if raw is None:
        raw = os.environ.get(STRATA_LOOP_RECOVERY_ENV)
    if raw is None or not str(raw).strip():
        return "wrap"
    low = str(raw).strip().lower()
    if low in ("0", "false", "off", "no", "none"):
        return False
    if low in ("wrap", "stop", "recover"):
        return low
    return "wrap"


def select_route(model_id: str, backend: str, engine_dir: Path | None = None) -> tuple[str, str | None]:
    """Choose `'main'` (`strata` binary) or `'q4_lite'` (`strata-q4-lite`), returning `(route, reason)`.

    Only an old NVIDIA engine that has not been updated yet still lacks the main engine.
    """
    if engine_dir is not None and not has_main_engine(engine_dir):
        if is_gguf_build(model_id):
            return "main", "Strata GGUF builds require the main `strata` engine binary (0.1.83+)."
        if backend == "cuda" and has_q4lite_engine(engine_dir):
            return "q4_lite", "Installed CUDA engine only bundles `strata-q4-lite`; update Strata for the main engine."
    return "main", None


def effective_ple_io(
    config,
    *,
    backend: str,
    variant: str,
    route: str,
    host_ram_gib: float,
    avail_ram_gib: float,
    ple_gib: float,
    spill_gib: float,
) -> tuple[str, str | None]:
    """Choose `--ple-io` mode.

    On RDNA 4 (`rx9070`) with ample host RAM (e.g. 64 GB), `mmap` keeps the 20.3 GiB PLE table in
    the OS page cache instead of reading it directly from the SSD, the default of the main engine.
    """
    asked = str(getattr(config, "strata_ple_io", "auto") or "auto").strip().lower()
    if asked in ("mmap", "ram", "direct"):
        return asked, None
    need_total = ple_gib + spill_gib
    room_ok = (
        host_ram_gib >= need_total + 12.0
        and (avail_ram_gib <= 0.0 or avail_ram_gib >= need_total + 6.0)
    )
    if backend == "hip" and variant == "rx9070" and room_ok:
        return (
            "mmap",
            "PLE I/O set to mmap (OS page cache in RAM) on RDNA 4 instead of direct SSD reads.",
        )
    if route == "main":
        return "direct", None
    return "auto", None


def effective_vram_reserve_mib(
    config,
    free_mib: float | None,
    *,
    is_windows: bool | None = None,
    desktop_used_mib: float | None = None,
    card: dict | None = None,
    mtp_on: bool = True,
) -> int:
    """Compute the video memory in MiB that Strata leaves free on top of current desktop usage."""
    explicit = int(getattr(config, "strata_vram_reserve_mib", -1))
    if explicit >= 0:
        return explicit
    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    if is_rx9070_16gb(card):
        return rx9070_vram_reserve_mib(is_windows=win, mtp_on=mtp_on)
    at_mode = str(getattr(config, "autotune_mode", "balanced") or "balanced").strip().lower()
    if at_mode == "max_speed":
        return 512 if win else 384
    if win:
        if free_mib is not None and free_mib < 11_000:
            return 512
        if desktop_used_mib is not None and desktop_used_mib >= 2_500 and free_mib is not None and free_mib >= 13_500:
            return 1024
        if free_mib is not None and free_mib < 15_000:
            return 768
        return 1024
    if free_mib is not None and free_mib < 11_000:
        return 384
    return 512


def effective_ram_reserve_mib(host_ram_gib: float, *, autotune_mode: str = "balanced") -> int:
    if host_ram_gib <= 0:
        return 0
    if autotune_mode == "max_speed":
        return 2048
    return max(2048, min(12288, int(round(host_ram_gib * 1024.0 * 0.20))))


def auto_target_context(
    model_id: str,
    usable_vram_gib: float,
    host_ram_gib: float,
    slots: int,
    *,
    autotune_mode: str = "balanced",
    card: dict | None = None,
) -> int:
    """Choose hardware-ideal Strata context ceiling when `context_size == 0` (Auto)."""
    mode = str(autotune_mode or "balanced").strip().lower()
    if mode == "max_context":
        if usable_vram_gib >= 20.0:
            return NATIVE_CONTEXT
        if usable_vram_gib >= 11.5:
            if slots == 1 and host_ram_gib >= 48.0:
                return NATIVE_CONTEXT
            return 524_288
        if usable_vram_gib >= 8.5:
            return 262_144
        return 131_072
    if mode == "max_speed":
        if usable_vram_gib >= 20.0:
            return 262_144
        if usable_vram_gib >= 13.2:
            return 131_072
        return 65_536
    # On 16 GB RX 9070 / 9070 XT, cap multi-slot auto context so total KV stays around 256K instead of
    # allocating 256K per slot and pushing routed experts out of VRAM.
    if is_rx9070_16gb(card) and slots >= 2 and usable_vram_gib < 18.0:
        return 65_536 if slots >= 3 else 131_072
    # balanced / custom default: 256K sweet spot on 16-24 GB cards (like RX 6800 XT), 512K on 32 GB Compact
    if usable_vram_gib >= 24.0 and model_id == "qwen4-strata-compact" and slots <= 2:
        return 524_288
    if usable_vram_gib >= 11.5:
        return DEFAULT_CONTEXT  # 262,144 (256K)
    return 131_072


def map_effort(reasoning_effort: str) -> str:
    low = str(reasoning_effort or "high").strip().lower()
    if low in ("none", "off"):
        return "off"
    if low in ("minimal", "low"):
        return "low"
    if low in ("xhigh", "max"):
        return "xhigh"
    return "high"


def plan_strata(
    config,
    model_id: str,
    card: dict | None,
    *,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    own_models_dir: Path | None = None,
    plat: str | None = None,
    engine_dir: Path | None = None,
) -> dict:
    """Compute exact Strata launch plan, KV step-down, residency mode, and desktop-VRAM headroom."""
    p = plat or current_platform()
    is_win = p == "windows"
    build = BUILDS[model_id]
    pkg = select_engine_package(card, p)
    free_mib = float(card.get("mem_free") or 0.0) if card else 0.0
    free_gib = free_mib / 1024.0
    notes: list[str] = []
    warnings: list[str] = []

    if pkg is None:
        reason = unsupported_card_reason(card)
        return {
            "ok": False,
            "model_id": model_id,
            "family": "qwen4",
            "engine": "strata",
            "context": 0,
            "slots": 1,
            "kv_k": "int8",
            "kv_v": "int8",
            "kv_label": "INT8",
            "kv_downgraded": False,
            "fixed_gib": round(build["bytes"] / GIB, 1),
            "kv_gib": 0.0,
            "needed_gib": round(build["bytes"] / GIB + WORK_GIB, 1),
            "free_gib": round(free_gib, 2),
            "spec_type": "none",
            "split": False,
            "notes": notes,
            "warnings": [reason],
            "error": reason,
        }

    backend = pkg["backend"]
    variant = pkg["variant"]
    is_gguf = is_gguf_build(model_id)
    loop_mode = str(getattr(config, "strata_loop", "off") or "off").strip().lower()
    loop_on = loop_mode == "t2"
    if loop_on and is_gguf and backend == "hip":
        loop_on = False
        notes.append("Strata Loop (T=2) is disabled for GGUF builds on AMD HIP; use Strata Compact for Loop.")
    slots = 1 if loop_on else max(1, min(4, int(config.slots)))
    if loop_on and int(config.slots) > 1:
        notes.append("Slots capped to 1 while Strata Loop (T=2) is active")
    if is_gguf and backend == "hip" and slots > 1:
        slots = 1
        notes.append("Slots capped to 1 for Strata GGUF builds on AMD HIP; use Strata Compact for multi-slot.")

    route, route_note = select_route(model_id, backend, engine_dir)
    if route_note:
        notes.append(route_note)

    req_draft = str(getattr(config, "strata_drafting", "auto") or "auto").strip().lower()
    if loop_on or not config.spec_enabled or req_draft == "off":
        draft_mode = "off"
        if loop_on and config.spec_enabled and req_draft != "off":
            notes.append("Speculative drafting automatically off while Strata Loop (T=2) is active")
    elif req_draft == "dflash2":
        if route == "main" and slots == 1:
            draft_mode = "dflash2"
        else:
            draft_mode = "mtp"
            notes.append("DFlash-2 requires the single-slot Strata main engine; falling back to MTP.")
    else:
        draft_mode = "mtp"
    dflash2_on = draft_mode == "dflash2"
    mtp_on = draft_mode == "mtp"
    draft_on = mtp_on or dflash2_on

    vram_reserve_mib = effective_vram_reserve_mib(
        config, free_mib, is_windows=is_win,
        desktop_used_mib=float(card.get("mem_used")) if (card and card.get("mem_used") is not None) else None,
        card=card,
        mtp_on=draft_on,
    )
    vram_reserve_gib = vram_reserve_mib / 1024.0
    usable_vram_gib = max(0.0, free_gib - vram_reserve_gib)
    at_mode = str(getattr(config, "autotune_mode", "balanced") or "balanced").strip().lower()

    # Hard minimum: Strata needs trunk (2.6 GiB) + work (1.2 GiB) + minimal KV + small expert cache (~5.5 GiB usable)
    min_usable_gib = 5.0
    if free_gib < min_usable_gib:
        err = f"Only {free_gib:.1f} GiB free VRAM; Strata Qwen4 needs at least ~6 GiB free VRAM."
        return {
            "ok": False,
            "model_id": model_id,
            "family": "qwen4",
            "engine": "strata",
            "context": 0,
            "slots": slots,
            "kv_k": "int8",
            "kv_v": "int8",
            "kv_label": "INT8",
            "kv_downgraded": False,
            "fixed_gib": round(TRUNK_GIB + WORK_GIB, 1),
            "kv_gib": 0.0,
            "needed_gib": 6.0,
            "free_gib": round(free_gib, 2),
            "spec_type": "none",
            "split": False,
            "notes": notes,
            "warnings": [err],
            "error": err,
        }

    # Resolve target context: hardware-tuned when auto (0), user can explicitly ask up to 1M
    explicit_ctx = int(config.context_size or 0) > 0
    if explicit_ctx:
        wanted_ctx = max(MIN_CONTEXT, min(NATIVE_CONTEXT, int(config.context_size)))
    else:
        wanted_ctx = auto_target_context(
            model_id, usable_vram_gib, host_ram_gib, slots, autotune_mode=at_mode, card=card,
        )

    vision_gpu = bool(config.vision) and not (route == "main" and backend == "hip")
    draft_bytes = (
        755_000_000 if dflash2_on
        else ((GGUF_MTP_BYTES if is_gguf else FILES[MTP_FILE][1]) if mtp_on else 0)
    )
    trunk_overhead = (
        TRUNK_GIB + WORK_GIB
        + (draft_bytes / GIB)
        + (FILES[LOOP_FILE][1] / GIB if loop_on else 0.0)
        + (VISION_GPU_GIB if vision_gpu else 0.0)
    )
    expert_total_gib = float(build["expert_gib"])
    w_full_gib = weights_gib(model_id, mtp=mtp_on, dflash2=dflash2_on, loop=loop_on, vision=vision_gpu)

    # Resolve KV cache format (auto steps int8 -> k8v4 -> q4_0 to protect GPU expert cache; fp8 is CUDA-only)
    req_kv = str(getattr(config, "strata_kv", "auto") or "auto").strip().lower()
    kv_downgraded = False
    if req_kv == "fp8" and backend != "cuda":
        warnings.append("FP8 KV is CUDA-only in Strata; using INT8 KV on AMD HIP.")
        kv_mode = "int8"
        kv_downgraded = True
    elif req_kv in KV_BYTES_PER_TOKEN:
        kv_mode = req_kv
    else:
        kv_mode = "q4_0"
        if at_mode == "max_speed":
            min_exp_ratio = 0.90
        elif at_mode == "max_context":
            min_exp_ratio = 0.50
        elif model_id == "qwen4-strata-compact" and 13.0 <= usable_vram_gib < 16.0:
            # 16 GB cards (e.g. RX 6800 XT, ~14 GiB free): prefer K8V4 at 256K to hold ~85–90% GPU experts
            min_exp_ratio = 0.80
        else:
            min_exp_ratio = 0.70
        max_kv_share = 0.58 if at_mode == "max_context" else 0.28
        # 1) Prefer highest-precision KV that keeps the entire build 100% VRAM resident
        chosen_kv = None
        for cand in KV_STEP_ORDER:
            cand_kv = kv_gib(wanted_ctx, slots, cand)
            if w_full_gib + cand_kv + WORK_GIB <= usable_vram_gib:
                chosen_kv = cand
                break
        # 2) Otherwise in hybrid mode, pick highest-precision KV that preserves target GPU expert residency
        if chosen_kv is None:
            for cand in KV_STEP_ORDER:
                cand_kv = kv_gib(wanted_ctx, slots, cand)
                rem_exp = max(0.0, usable_vram_gib - trunk_overhead - cand_kv)
                exp_ratio = (rem_exp / expert_total_gib) if expert_total_gib > 0 else 1.0
                if (
                    trunk_overhead + cand_kv <= usable_vram_gib - 1.0
                    and cand_kv <= usable_vram_gib * max_kv_share
                    and exp_ratio >= min_exp_ratio
                ):
                    chosen_kv = cand
                    break
        kv_mode = chosen_kv or "q4_0"
        kv_downgraded = kv_mode != "int8"

    ctx = wanted_ctx
    cur_kv_gib = kv_gib(ctx, slots, kv_mode)
    if not explicit_ctx:
        # Auto mode: step context down only if KV would squeeze GPU expert cache below safe floor
        min_exp_headroom = 1.0 if at_mode == "max_context" else (4.0 if at_mode == "max_speed" else 3.2)
        while ctx > 32_768 and (trunk_overhead + cur_kv_gib > usable_vram_gib - min_exp_headroom):
            ctx //= 2
            cur_kv_gib = kv_gib(ctx, slots, kv_mode)
    if trunk_overhead + cur_kv_gib > usable_vram_gib - 0.5:
        # Even the smallest automatic context must fit alongside the fixed allocations.
        need_min = trunk_overhead + cur_kv_gib
        q4_need = trunk_overhead + kv_gib(ctx, slots, "q4_0")
        ctx_lbl = "1M" if ctx >= 1_000_000 else f"{ctx // 1024}K"
        if kv_mode != "q4_0" and q4_need <= usable_vram_gib - 0.5:
            advice = f"Switch Strata KV to Auto or Q4_0 (~{q4_need:.1f} GiB), or lower Context Size."
        else:
            advice = "Free VRAM, reduce context or slots, or lower Desktop VRAM Reserve."
        err = (
            f"{ctx_lbl} context with {kv_mode.upper()} KV needs ~{need_min:.1f} GiB VRAM for trunk + KV alone "
            f"(only {usable_vram_gib:.1f} GiB usable after {vram_reserve_mib} MiB desktop reserve). {advice}"
        )
        return {
            "ok": False,
            "model_id": model_id,
            "family": "qwen4",
            "engine": "strata",
            "context": ctx,
            "slots": slots,
            "kv_k": kv_mode,
            "kv_v": kv_mode,
            "kv_label": f"{kv_mode.upper()} elastic",
            "kv_downgraded": kv_downgraded,
            "fixed_gib": round(trunk_overhead, 2),
            "kv_gib": round(cur_kv_gib, 2),
            "needed_gib": round(need_min + vram_reserve_gib, 1),
            "free_gib": round(free_gib, 2),
            "spec_type": "mtp" if mtp_on else "none",
            "split": False,
            "notes": notes,
            "warnings": [err],
            "error": err,
        }

    full_need_gib = w_full_gib + cur_kv_gib + WORK_GIB
    spill_gib = max(0.0, full_need_gib - usable_vram_gib)
    expert_budget_gib = max(0.0, usable_vram_gib - trunk_overhead - cur_kv_gib)
    expert_gpu_pct = min(100, int(round(100.0 * expert_budget_gib / expert_total_gib))) if expert_total_gib > 0 else 100

    ple_kind, ple_note = effective_ple(config, model_id, host_ram_gib, usable_vram_gib, own_models_dir=own_models_dir)
    ple_gib = (GGUF_FILES[ISTA_PLE_Q8_FILE][3] if is_gguf else FILES[PLE_FILES[ple_kind]][1]) / GIB
    ram_reserve_mib = effective_ram_reserve_mib(host_ram_gib, autotune_mode=at_mode)
    ram_need_gib = round(ple_gib + spill_gib + OS_RAM_RESERVE_GIB, 1)
    ple_io, ple_io_note = effective_ple_io(
        config,
        backend=backend,
        variant=variant,
        route=route,
        host_ram_gib=host_ram_gib,
        avail_ram_gib=avail_ram_gib,
        ple_gib=ple_gib,
        spill_gib=spill_gib,
    )

    if spill_gib <= 0.05:
        placement = "resident"
        placement_label = "100% VRAM resident"
    elif host_ram_gib <= 0 or (host_ram_gib - OS_RAM_RESERVE_GIB) >= (ple_gib + spill_gib):
        placement = "hybrid"
        placement_label = f"Hybrid (~{expert_gpu_pct}% experts in VRAM, {spill_gib:.1f} GiB in RAM)"
    else:
        placement = "drive"
        placement_label = f"GPU + RAM + SSD (~{expert_gpu_pct}% experts in VRAM)"
        warnings.append(
            f"{build['build']} + PLE-{ple_kind.upper()} needs ~{ram_need_gib:.0f} GiB host RAM "
            f"(detected {host_ram_gib:.0f} GiB); cold experts will stream from SSD."
        )

    if avail_ram_gib > 0 and placement == "hybrid" and avail_ram_gib < (ple_gib + spill_gib) * 0.70:
        warnings.append(
            f"Only {avail_ram_gib:.0f} GiB host RAM currently free vs ~{ple_gib + spill_gib:.0f} GiB for PLE + spilled experts."
        )
    if backend == "hip" and ctx > 262_144 and expert_gpu_pct < 70:
        ctx_lbl = "1M" if ctx >= 1_000_000 else f"{ctx // 1024}K"
        warnings.append(
            f"{ctx_lbl} context on AMD HIP leaves ~{expert_gpu_pct}% of experts in VRAM at full context."
        )
    if backend == "hip" and config.vision and vision_gpu:
        warnings.append(
            "Vision encoder on AMD HIP takes ~1.2 GiB VRAM from the expert cache (Strata recommends keeping Vision off on AMD unless needed)."
        )

    if route == "main":
        notes.append("Strata main engine" + (" · elastic --kv-grow" if backend == "cuda" else ""))
    notes.append(f"{pkg['label']} · {placement_label} · PLE-{ple_kind.upper()} ({ple_io}, 0 GiB VRAM)")
    notes.append(f"Desktop VRAM reserve: {vram_reserve_mib} MiB (usable ~{usable_vram_gib:.1f} GiB of {free_gib:.1f} GiB free)")
    if kv_downgraded:
        notes.append(f"KV stepped down to {kv_mode.upper()} (~{cur_kv_gib:.2f} GiB) to maximize GPU expert cache")
    if ple_note:
        notes.append(ple_note)
    if ple_io_note:
        notes.append(ple_io_note)
    if dflash2_on:
        notes.append("DFlash-2 parallel drafter active (opt-in on Strata main engine; window 6 on RDNA 4)")
    if loop_on:
        notes.append("Strata Looped-Qwen4 active: 2 recurrent passes (bypasses loop when effort=off)")
    if backend == "hip" and slots > 1:
        notes.append("Multi-slot on AMD HIP shares expert cache; 1 slot gives fastest solo decode")

    needed_vram_gib = round(min(usable_vram_gib + vram_reserve_gib, full_need_gib + vram_reserve_gib), 1)
    # On AMD, Strata Control decides by platform and card whether the K/V grows on demand.
    kv_lbl = f"{kv_mode.upper()} elastic" if backend == "cuda" else kv_mode.upper()
    return {
        "ok": True,
        "model_id": model_id,
        "family": "qwen4",
        "engine": "strata",
        "context": ctx,
        "slots": slots,
        "kv_k": kv_mode,
        "kv_v": kv_mode,
        "kv_label": kv_lbl,
        "kv_downgraded": kv_downgraded,
        "fixed_gib": round(min(usable_vram_gib, w_full_gib + WORK_GIB), 2),
        "kv_gib": round(cur_kv_gib, 2),
        "needed_gib": needed_vram_gib,
        "free_gib": round(free_gib, 2),
        "spec_type": draft_mode if draft_mode in ("mtp", "dflash2") else "none",
        "strata_build": build["build"],
        "strata_source": "gguf" if is_gguf else "strata",
        "strata_route": route,
        "strata_backend": backend,
        "strata_variant": variant,
        "strata_pkg": pkg,
        "strata_ple": ple_kind,
        "strata_ple_io": ple_io,
        "strata_drafting": draft_mode,
        "strata_loop": "t2" if loop_on else "off",
        "strata_placement": placement,
        "strata_expert_gpu_pct": expert_gpu_pct,
        "strata_vram_reserve_mib": vram_reserve_mib,
        "strata_ram_reserve_mib": ram_reserve_mib,
        "strata_ram_need_gib": ram_need_gib,
        "split": False,
        "notes": notes,
        "warnings": warnings,
        "error": "",
    }


def _flatten_single_subdir(stage: Path) -> Path:
    entries = [p for p in stage.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return stage


def install_control(
    prefix: Path,
    progress: Callable[[int, int], None] | None,
    cancelled: Callable[[], bool] | None,
    log: Callable[[str], None] | None,
    pkg: dict | None = None,
) -> Path:
    existing = find_control(prefix, pkg)
    if existing is not None:
        return existing
    plat = current_platform()
    version = control_version(pkg)
    asset, _size, sha = CONTROL_ASSETS[version][plat]
    target = prefix / "engine" / f"strata-control-{version}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        work = Path(temp)
        archive = work / asset
        if log:
            log(f"Downloading Strata Control {version} ({asset})")
        download_verified(f"{CONTROL_RELEASES[version]}/{asset}", archive, sha, progress, cancelled)
        if log:
            log("Extracting verified Strata Control runtime")
        stage = work / "extract"
        extract_archive(archive, stage)
        inner = _flatten_single_subdir(stage)
        if not _control_complete(inner, pkg):
            raise RuntimeError("Strata Control archive is incomplete (missing serve/server.py or bundled Python).")
        if os.name != "nt":
            py = control_python(inner)
            py.chmod(py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        if cancelled and cancelled():
            raise DownloadCancelled("Cancelled")
        replace_dir_with_retry(inner, target, is_complete=lambda path: _control_complete(path, pkg))
    return target


def install_engine(
    prefix: Path,
    pkg: dict,
    progress: Callable[[int, int], None] | None,
    cancelled: Callable[[], bool] | None,
    log: Callable[[str], None] | None,
) -> tuple[Path, Path]:
    existing, comp = find_engine(prefix, pkg)
    if existing is not None and comp is not None:
        return existing, comp
    target = engine_install_dir(prefix, pkg)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        work = Path(temp)
        archive = work / pkg["asset"]
        if log:
            log(f"Downloading {pkg['label']} ({pkg['asset']})")
        download_verified(pkg["url"], archive, pkg["sha256"], progress, cancelled)
        if log:
            log(f"Extracting verified {pkg['label']}")
        stage = work / "extract"
        extract_archive(archive, stage)
        inner = _locate_engine_root(stage, pkg)
        if inner is None:
            raise RuntimeError(f"Strata engine archive {pkg['asset']} is incomplete or incompatible.")
        if os.name != "nt":
            for cand_name in ("strata-glimmer", "strata-q4-lite", "strata", "strata-vision", "strata-vision-hip", "strata-device"):
                p = inner / cand_name
                if p.is_file():
                    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        if cancelled and cancelled():
            raise DownloadCancelled("Cancelled")
        replace_dir_with_retry(inner, target, is_complete=lambda path: _engine_usable(path, pkg))
    return target, components_root(prefix)


def hf_url(remote_path: str) -> str:
    return f"https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/{remote_path}?download=true"


def verify_model_file(path: Path, filename: str, cancel_event=None) -> bool:
    meta = FILES.get(filename)
    if not meta:
        return path.is_file()
    _, size, sha = meta
    try:
        if not path.is_file() or path.stat().st_size != size:
            return False
    except OSError:
        return False
    actual = file_sha256(path, cancel_event=cancel_event).lower()
    if actual == sha.lower():
        return True
    return filename == MTP_FILE and actual in MTP_EARLIER_SHAS


def build_run_config(
    config,
    *,
    model_id: str,
    api_model_id: str,
    subagent_model_id: str,
    control_root: Path,
    engine_dir: Path,
    model_path: Path,
    ple_path: Path,
    tokenizer_dir: Path | None,
    plan: dict,
    mtp_path: Path | None = None,
    loop_path: Path | None = None,
    vision_path: Path | None = None,
    gpu_index: int | None = None,
    prep_paths: dict[str, Path] | None = None,
    dflash2_path: Path | None = None,
) -> dict:
    """Build the Strata `serve/server.py` JSON configuration dict (main `strata` or `strata-q4-lite`)."""
    build = BUILDS[model_id]
    is_gguf = is_gguf_build(model_id)
    backend = str(plan.get("strata_backend") or "hip")
    ctx = int(plan.get("context") or DEFAULT_CONTEXT)
    kv = str(plan.get("kv_k") or "int8")
    slots = max(1, min(4, int(plan.get("slots") or 1)))
    planned_reserve = plan.get("strata_vram_reserve_mib")
    vram_reserve_mib = 512 if planned_reserve is None else int(planned_reserve)
    ram_reserve_mib = int(plan.get("strata_ram_reserve_mib") or 0)
    ple_io = str(plan.get("strata_ple_io") or "auto").strip().lower()
    loop_on = plan.get("strata_loop") == "t2" and loop_path is not None and not (is_gguf and backend == "hip")
    draft_mode = str(plan.get("strata_drafting") or ("mtp" if plan.get("spec_type") == "mtp" else "off")).strip().lower()
    if loop_on:
        draft_mode = "off"

    route = str(plan.get("strata_route") or "main")
    if route == "main" and not is_gguf and (not has_main_engine(engine_dir) or not prep_paths):
        if has_q4lite_engine(engine_dir):
            route = "q4_lite"
    if route == "q4_lite" and not has_q4lite_engine(engine_dir) and has_main_engine(engine_dir) and prep_paths:
        route = "main"
    use_main = route == "main"

    extra_tokens = shlex.split(config.extra_args.strip(), posix=os.name != "nt") if config.extra_args.strip() else []
    extra_flags = _extra_arg_flags(extra_tokens)
    user_env_keys = _extra_env_keys(getattr(config, "extra_env", ""))
    child_env: dict[str, str] = {}

    if use_main:
        if not prep_paths:
            raise RuntimeError(f"Strata main engine requires prepared pack/GGUF files for {model_id}.")
        native_gguf = Path(prep_paths["gguf"]).resolve()
        pack_dir = Path(prep_paths["pack"]).resolve()
        profile_path = Path(prep_paths["profile"]).resolve()
        engine_args: list[str] = [
            "--pack", str(pack_dir),
            "--native", str(native_gguf),
            "--native-dense-gguf", str(native_gguf),
            "--ple-gguf", str(ple_path.resolve()),
            "--expert-profile", str(profile_path),
            "--expert-cache", "auto",
            "--max-context", str(ctx),
            "--kv", kv,
        ]
        if "--ple-io" not in extra_flags:
            engine_args += ["--ple-io", ple_io if ple_io in ("mmap", "ram", "direct") else "direct"]
        if backend == "cuda":
            # The GPU is chosen through CUDA_VISIBLE_DEVICES. Newer engines reject --device.
            engine_args.append("--kv-grow")
        # On AMD, Strata Control adds --kv-grow, the Loop flags and the safe HIP settings for the card itself.
        if "--prefill" not in extra_flags:
            engine_args += ["--prefill", "4096"]
        if "--vram-reserve-mib" not in extra_flags and "--vram-reserve" not in extra_flags:
            engine_args += ["--vram-reserve-mib", str(vram_reserve_mib)]

        reader = find_vision_exe(engine_dir) if config.vision else None
        vis_mmproj: Path | None = None
        if config.vision and reader is not None:
            if is_gguf and vision_path is not None:
                vis_mmproj = Path(vision_path).resolve()
            elif prep_paths.get("mmproj") and Path(prep_paths["mmproj"]).is_file():
                vis_mmproj = Path(prep_paths["mmproj"]).resolve()
        vision_ok = bool(reader is not None and vis_mmproj is not None)
        if vision_ok:
            engine_args.append("--vision")
        if extra_tokens:
            engine_args += extra_tokens

        for env_key, env_val in MAIN_ENV:
            if env_key not in user_env_keys and env_key not in os.environ:
                child_env[env_key] = env_val
        for env_key, env_val in (build.get("run_env") or {}).items():
            if env_key not in user_env_keys and env_key not in os.environ:
                child_env[str(env_key)] = str(env_val)

        pack_tok = pack_dir / "tokenizer"
        tok_out = pack_tok if is_compiled_tokenizer_dir(pack_tok) else (
            _launch_tokenizer_dir(config, tokenizer_dir) if tokenizer_dir is not None else pack_tok
        )
        exe_path = (engine_dir / main_engine_exe_name()).resolve()
        eff_mtp = Path(prep_paths["mtp_rt"]).resolve() if (prep_paths.get("mtp_rt") and Path(prep_paths["mtp_rt"]).is_dir()) else None
    else:
        engine_args = [
            "--model", str(model_path.resolve()),
            "--ple-gguf", str(ple_path.resolve()),
            "--max-ctx", str(ctx),
            "--kv", kv,
            "--vram-reserve", str(vram_reserve_mib),
        ]
        if backend == "cuda":
            engine_args += ["--device", "0"]
        if ram_reserve_mib > 0:
            engine_args += ["--ram-reserve-mib", str(ram_reserve_mib)]
        asked_ple_io = str(getattr(config, "strata_ple_io", "auto") or "auto").strip().lower()
        if ple_io in ("mmap", "ram") or (ple_io == "direct" and asked_ple_io == "direct"):
            if "--ple-io" not in extra_flags:
                engine_args += ["--ple-io", ple_io]
        if slots > 1 and not loop_on:
            engine_args += ["--parallel", str(slots)]
        if config.vision and vision_path is not None:
            engine_args += ["--vision", str(vision_path.resolve())]
        if extra_tokens:
            engine_args += extra_tokens

        assert tokenizer_dir is not None
        tok_out = _launch_tokenizer_dir(config, tokenizer_dir)
        exe_path = (engine_dir / engine_exe_name()).resolve()
        eff_mtp = mtp_path.resolve() if mtp_path is not None else None
        reader = None
        vis_mmproj = None
        vision_ok = False
        native_gguf = None

    effort = map_effort(getattr(config, "reasoning_effort", "high"))
    loop_recovery = effective_loop_recovery(getattr(config, "extra_env", ""))
    aliases: list[str] = []
    if config.main_first and slots > 1 and subagent_model_id and subagent_model_id != api_model_id:
        aliases.append(subagent_model_id)

    cfg: dict = {
        "exe": str(exe_path),
        "args": engine_args,
        "cwd": str(control_root.resolve()),
        "tokenizer": str(tok_out),
        "model_name": api_model_id,
        "arch": ARCH,
        "backend": backend,
        "lib_dirs": [str(engine_dir.resolve())],
        "host": config.bind_host,
        "port": int(config.api_port),
        "drafting": "off",
        "open_browser": False,
        "effort": effort,
        "thinking": "off" if effort == "off" else "on",
        "ui_thinking_written": "off" if effort == "off" else "on",
        "reasoning_close_retry": True,
        "reasoning_loop_recovery": loop_recovery,
        "env": child_env,
    }
    if use_main and slots > 1 and not loop_on:
        cfg["parallel"] = slots
    if aliases:
        cfg["aliases"] = aliases

    if use_main and draft_mode == "dflash2" and dflash2_path is not None and not loop_on:
        # Leave `draft_model` unset so Strata Control runs its native Qwen4 DFlash-2 path
        # (pinned pack check, `--draft-tap block-input`, and arch-capped `--spec` / `--draft-conf`).
        cfg["drafting"] = "dflash2"
        if eff_mtp is not None:
            cfg["qwen4_mtp"] = str(eff_mtp)
            cfg["qwen4_mtp_mode"] = "auto"
    elif draft_mode in ("mtp", "dflash2") and eff_mtp is not None and not loop_on:
        cfg["qwen4_mtp"] = str(eff_mtp)
        cfg["qwen4_mtp_mode"] = "on"
    else:
        cfg["mtp"] = False

    if loop_on and loop_path is not None:
        cfg["qwen4_loop"] = str(loop_path.resolve())
        cfg["loop_direct_t1"] = True
    if use_main and vision_ok and reader is not None and vis_mmproj is not None and native_gguf is not None:
        use_gpu_vision = backend == "cuda"
        cfg["vision"] = {
            "exe": str(reader.resolve()),
            "mmproj": str(vis_mmproj),
            "model": str(native_gguf),
            "gpu": use_gpu_vision,
            "max_tokens": 2048 if use_gpu_vision else 1024,
            "threads": max(1, min(8, os.cpu_count() or 4)),
        }
    if config.idle_unload_minutes > 0:
        cfg["idle_unload_s"] = int(config.idle_unload_minutes) * 60
    return cfg


def write_run_config(cfg: dict, model_id: str, path: Path | None = None) -> Path:
    dest = path or (data_dir() / f"strata-run-{model_id}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(cfg, ensure_ascii=False, indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return dest


def build_command(
    config,
    *,
    model_id: str,
    api_model_id: str,
    subagent_model_id: str,
    control_root: Path,
    engine_dir: Path,
    comp_dir: Path,
    bootstrap: Path,
    model_path: Path,
    ple_path: Path,
    tokenizer_dir: Path | None,
    plan: dict,
    mtp_path: Path | None = None,
    loop_path: Path | None = None,
    vision_path: Path | None = None,
    gpu_index: int | None = None,
    run_config_path: Path | None = None,
    prep_paths: dict[str, Path] | None = None,
    dflash2_path: Path | None = None,
    strata_data_root: Path | None = None,
) -> tuple[list[str], dict[str, str], dict]:
    """Build `(cmd, env, run_cfg)` to launch Strata `serve.server` via `strata_runner.py`."""
    run_cfg = build_run_config(
        config,
        model_id=model_id,
        api_model_id=api_model_id,
        subagent_model_id=subagent_model_id,
        control_root=control_root,
        engine_dir=engine_dir,
        model_path=model_path,
        ple_path=ple_path,
        tokenizer_dir=tokenizer_dir,
        plan=plan,
        mtp_path=mtp_path,
        loop_path=loop_path,
        vision_path=vision_path,
        gpu_index=gpu_index,
        prep_paths=prep_paths,
        dflash2_path=dflash2_path,
    )
    return server_command(
        config, model_id, run_cfg, control_root, engine_dir, comp_dir, bootstrap, plan, gpu_index,
        run_config_path, strata_data_root, tokenizer_dir=tokenizer_dir, dflash2_path=dflash2_path,
    )


def server_command(
    config, model_id: str, run_cfg: dict, control_root: Path, engine_dir: Path, comp_dir: Path,
    bootstrap: Path, plan: dict, gpu_index: int | None, run_config_path: Path | None, strata_data_root: Path | None,
    *, tokenizer_dir: Path | None = None, dflash2_path: Path | None = None,
) -> tuple[list[str], dict[str, str], dict]:
    """Start the shape-specific run profile with Control's isolated Python and AI Station's API settings."""
    cfg_file = write_run_config(run_cfg, model_id, path=run_config_path)
    py = control_python(control_root.resolve())
    args = [
        str(py), "-I", "-B", "-u", str(bootstrap.resolve()),
        str(control_root.resolve()),
        str(cfg_file.resolve()),
        "--host", config.bind_host,
        "--port", str(int(config.api_port)),
    ]
    if config.idle_unload_minutes > 0:
        args += ["--idle-unload", str(int(config.idle_unload_minutes) * 60)]

    backend = str(plan.get("strata_backend") or "hip")
    env = dict(os.environ)
    env["STRATA_COMPONENTS_DIR"] = str(comp_dir.resolve())
    if strata_data_root is not None:
        env["STRATA_DATA_DIR"] = str(strata_data_root.resolve())
    if run_cfg.get("drafting") == "dflash2" and dflash2_path is not None:
        df2_resolved = Path(dflash2_path).resolve()
        df2_root = df2_resolved.parent.parent if df2_resolved.parent.name.lower() == "dflash2" else df2_resolved.parent
        env["AI_STATION_STRATA_DFLASH2_DATA_DIR"] = str(df2_root)
    else:
        env.pop("AI_STATION_STRATA_DFLASH2_DATA_DIR", None)
    if backend == "cuda":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    for env_key, env_val in (run_cfg.get("env") or {}).items():
        env.setdefault(str(env_key), str(env_val))

    if os.name == "nt":
        env["PATH"] = os.pathsep.join(filter(None, (str(engine_dir.resolve()), env.get("PATH"))))
    else:
        env["LD_LIBRARY_PATH"] = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), engine_dir.resolve())

    if tokenizer_dir is not None and not is_compiled_tokenizer_dir(Path(run_cfg["tokenizer"])) and not is_compiled_tokenizer_dir(tokenizer_dir):
        env["AI_STATION_STRATA_HF_TOKENIZER"] = str(tokenizer_dir.resolve())
    else:
        env.pop("AI_STATION_STRATA_HF_TOKENIZER", None)

    if config.api_key:
        env["AI_STATION_STRATA_API_KEY"] = config.api_key
    else:
        env.pop("AI_STATION_STRATA_API_KEY", None)
        env.pop("STRATA_API_KEY", None)

    if config.extra_env.strip():
        for pair in config.extra_env.strip().split():
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k:
                    env[k] = v
    return args, env, run_cfg
