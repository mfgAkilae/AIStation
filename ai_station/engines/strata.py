"""Station-managed Strata runtime (`strata-control` + `strata-q4-lite` HIP/CUDA) and Qwen4-35B-A3B packs.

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
import sys
import tempfile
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

ENGINE_LABEL = "Strata 0.2.33 (q4_lite)"
SHAPE = "q4_lite"
ARCH = "qwen4exp_q4_lite"
NATIVE_CONTEXT = 1_048_576
DEFAULT_CONTEXT = 262_144
MIN_CONTEXT = 8_192

STRATA_KV_MODES: tuple[str, ...] = ("auto", "int8", "k8v4", "q4_0", "fp16", "fp8")
STRATA_PLE_MODES: tuple[str, ...] = ("auto", "q4", "q8")
STRATA_LOOP_MODES: tuple[str, ...] = ("off", "t2")

# ---- Pinned Strata Control packages (Niko1221/Strata v0.2.33, MIT license) ----
CONTROL_VERSION = "0.1.83"
CONTROL_RELEASE = "https://github.com/Niko1221/Strata/releases/download/v0.2.33"
CONTROL_ASSETS: dict[str, tuple[str, int, str]] = {
    "windows": (
        "strata-control-0.1.83-windows-x86_64.zip",
        63_808_642,
        "1fc43802429150967a2bcbe511162e4c9ae7ba058a46c331e453eddb69ba6382",
    ),
    "linux": (
        "strata-control-0.1.83-linux-x86_64.tar.gz",
        96_812_207,
        "128fef84f3cf8ea335133f93b7aaf44882514ae5e1cd0e4db8dc14459ba8c2dd",
    ),
}

# ---- Pinned strata-q4-lite shape engine packages (from Niko1221/Strata v0.2.33 strata-feed.json) ----
# Key: (platform, backend, variant) -> package metadata with exact URL, byte size & SHA-256.
# AMD HIP bundles both `strata` and `strata-q4-lite` through 0.1.83. Starting in 0.1.81 (v0.2.32),
# CUDA q4_lite archives dropped the standalone `strata-q4-lite` binary (main-route only), so CUDA
# stays on the latest feed-listed package that still carries `strata-q4-lite` (0.1.79 from v0.2.30).
ENGINE_PACKAGES: dict[tuple[str, str, str], dict] = {
    ("windows", "hip", "rdna2"): {
        "version": "0.1.83",
        "platform_tag": "windows-x86_64",
        "backend": "hip",
        "variant": "rdna2",
        "archs": ("gfx1030", "gfx1031", "gfx1032"),
        "label": "Strata q4_lite 0.1.83 (HIP RDNA2)",
        "asset": "strata-q4-lite-0.1.83-windows-x86_64-hip-rdna2.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-q4-lite-0.1.83-windows-x86_64-hip-rdna2.tar.gz",
        "size": 202_209_885,
        "sha256": "da1692077c50b7b15550bd30501e95316091f29de830c3cfbc773eaa8231fbb3",
    },
    ("windows", "hip", "rdna3"): {
        "version": "0.1.83",
        "platform_tag": "windows-x86_64",
        "backend": "hip",
        "variant": "rdna3",
        "archs": ("gfx1100", "gfx1101", "gfx1102", "gfx1151"),
        "label": "Strata q4_lite 0.1.83 (HIP RDNA3)",
        "asset": "strata-q4-lite-0.1.83-windows-x86_64-hip-rdna3.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-q4-lite-0.1.83-windows-x86_64-hip-rdna3.tar.gz",
        "size": 277_446_072,
        "sha256": "234447c11aa8bace266602812cce9e5a74333c3dad81c35b6394ba81e930a71c",
    },
    ("windows", "hip", "rx9070"): {
        "version": "0.1.83",
        "platform_tag": "windows-x86_64",
        "backend": "hip",
        "variant": "rx9070",
        "archs": ("gfx1200", "gfx1201"),
        "label": "Strata q4_lite 0.1.83 (HIP RDNA4)",
        "asset": "strata-q4-lite-0.1.83-windows-x86_64-hip-rx9070.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-q4-lite-0.1.83-windows-x86_64-hip-rx9070.tar.gz",
        "size": 570_424_652,
        "sha256": "25ae68848d7094797143963ef72a229cb675daf1acb54344fb260cf3ece37743",
    },
    ("windows", "cuda", "cuda13"): {
        "version": "0.1.79",
        "platform_tag": "windows-x86_64",
        "backend": "cuda",
        "variant": "cuda13",
        "archs": ("sm_75", "sm_86", "sm_89", "sm_120", "compute_120"),
        "label": "Strata q4_lite 0.1.79 (CUDA 13)",
        "asset": "strata-q4-lite-0.1.79-windows-x86_64-cuda-cuda13.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-q4-lite-0.1.79-windows-x86_64-cuda-cuda13.tar.gz",
        "size": 756_392_366,
        "sha256": "b0c3e95ac45bc3dd25aa7139e426fb53cc9fbbe9b3ca7d05f73c95d927d90425",
    },
    ("windows", "cuda", "cuda12"): {
        "version": "0.1.79",
        "platform_tag": "windows-x86_64",
        "backend": "cuda",
        "variant": "cuda12",
        "archs": ("sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_120"),
        "label": "Strata q4_lite 0.1.79 (CUDA 12)",
        "asset": "strata-q4-lite-0.1.79-windows-x86_64-cuda-cuda12.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-q4-lite-0.1.79-windows-x86_64-cuda-cuda12.tar.gz",
        "size": 1_292_520_881,
        "sha256": "54c7c99d548f90021e8a748838bc98f1cebdd483348ece4e32679f1a0b9915d5",
    },
    ("linux", "hip", "rx6000"): {
        "version": "0.1.83",
        "platform_tag": "linux-x86_64",
        "backend": "hip",
        "variant": "rx6000",
        "archs": ("gfx1030", "gfx1031", "gfx1032"),
        "label": "Strata q4_lite 0.1.83 (HIP RDNA2)",
        "asset": "strata-q4-lite-0.1.83-linux-x86_64-hip-rx6000.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-q4-lite-0.1.83-linux-x86_64-hip-rx6000.tar.gz",
        "size": 227_637_313,
        "sha256": "4107575af83679e7dce47bdbb289f8821a4ff37d5423f4813728e95d78986b9d",
    },
    ("linux", "hip", "rx7900"): {
        "version": "0.1.83",
        "platform_tag": "linux-x86_64",
        "backend": "hip",
        "variant": "rx7900",
        "archs": ("gfx1100", "gfx1101", "gfx1102"),
        "label": "Strata q4_lite 0.1.83 (HIP RDNA3)",
        "asset": "strata-q4-lite-0.1.83-linux-x86_64-hip-rx7900.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-q4-lite-0.1.83-linux-x86_64-hip-rx7900.tar.gz",
        "size": 245_501_146,
        "sha256": "c0c493981d724d48d5f3ff12bbb7f0030cb76ce91354fdffadf3536e63008d01",
    },
    ("linux", "hip", "halo"): {
        "version": "0.1.83",
        "platform_tag": "linux-x86_64",
        "backend": "hip",
        "variant": "halo",
        "archs": ("gfx1151",),
        "label": "Strata q4_lite 0.1.83 (HIP Strix Halo)",
        "asset": "strata-q4-lite-0.1.83-linux-x86_64-hip-halo.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-q4-lite-0.1.83-linux-x86_64-hip-halo.tar.gz",
        "size": 211_122_380,
        "sha256": "8367ab0f85f520cb2cdf7a5fe25c6350623b392a77425903fd470ca055b8507b",
    },
    ("linux", "hip", "rx9070"): {
        "version": "0.1.83",
        "platform_tag": "linux-x86_64",
        "backend": "hip",
        "variant": "rx9070",
        "archs": ("gfx1200", "gfx1201"),
        "label": "Strata q4_lite 0.1.83 (HIP RDNA4)",
        "asset": "strata-q4-lite-0.1.83-linux-x86_64-hip-rx9070.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-q4-lite-0.1.83-linux-x86_64-hip-rx9070.tar.gz",
        "size": 409_102_277,
        "sha256": "73a21b0370a492dc0c0014efb7b0f2f45fd0a512030629056b5c1eee3bee113d",
    },
    ("linux", "cuda", "cuda13"): {
        "version": "0.1.79",
        "platform_tag": "linux-x86_64",
        "backend": "cuda",
        "variant": "cuda13",
        "archs": ("sm_75", "sm_86", "sm_89", "sm_120", "compute_120"),
        "label": "Strata q4_lite 0.1.79 (CUDA 13)",
        "asset": "strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda13.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda13.tar.gz",
        "size": 779_599_156,
        "sha256": "86058b4f6d539ec4996482e623a42451b4be27dc43c04ed0eeecd0d0033b90a6",
    },
    ("linux", "cuda", "cuda12"): {
        "version": "0.1.79",
        "platform_tag": "linux-x86_64",
        "backend": "cuda",
        "variant": "cuda12",
        "archs": ("sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_120"),
        "label": "Strata q4_lite 0.1.79 (CUDA 12)",
        "asset": "strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda12.tar.gz",
        "url": "https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda12.tar.gz",
        "size": 1_319_751_105,
        "sha256": "20ccd6096ab17da3182ec3f11cdf57eeecf38ecaada5b8a672a61bd06f6da1ed",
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
# below it WDDM pages to RAM, while 1536 MiB was too tight with CPU prompt share). Independently,
# strata-q4-lite raises --vram-reserve below 1000 MiB up to 1000 MiB whenever MTP is loaded.
RX9070_WIN_VRAM_RESERVE_MIB = 1280
RX9070_LINUX_MTP_VRAM_RESERVE_MIB = 1024
RX9070_LINUX_VRAM_RESERVE_MIB = 512

# RDNA 4 (gfx120x) q4_lite WMMA prompt defaults: ON by default in 0.1.83 (upstream b5d5ea9) and still
# passed unless overridden via extra_env/env when reusing an older sibling 0.1.76 install.
# STRATA_HIP_PROMPT_F16 stays off (slower on gfx1201).
RDNA4_Q4_DEFAULT_ENV: tuple[tuple[str, str], ...] = (
    ("STRATA_Q4_PF_I8", "1"),
    ("STRATA_Q4_PF_GDN_TC", "1"),
)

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
}

_RDNA4_RE = re.compile(r"\b(?:rx\s*90[67]0(?:\s*(?:xt|gre))?|r9700|ai\s*pro\s*r9|gfx120[01])\b", re.I)
_STRIX_HALO_RE = re.compile(r"\b(?:8060s|strix\s*halo|ryzen\s*ai\s*max|gfx1151)\b", re.I)
_RDNA3_RE = re.compile(r"\b(?:rx\s*7[6789]\d0|pro\s*w7[6789]\d0|w7[6789]\d0|gfx110[012])\b", re.I)
_RDNA2_RE = re.compile(r"\b(?:rx\s*6[6789]\d0|pro\s*w6[68]\d0|w6[68]\d0|gfx103[012])\b", re.I)
_AMD_UNSUPPORTED_RE = re.compile(r"\b(?:780m|760m|890m|880m|8050s|8040s|rx\s*5[567]\d0|vega|gfx1103|gfx115[02]|gfx101\d|gfx90\d)\b", re.I)
_CUDA12_RE = re.compile(r"\b(?:gtx\s*10\d0|p100|p40|v100|titan\s*(?:xp|v)|quadro\s*p\d000)\b", re.I)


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
        if _AMD_UNSUPPORTED_RE.search(name):
            return None
        if _RDNA4_RE.search(name):
            variant = "rx9070"
        elif _STRIX_HALO_RE.search(name):
            variant = "rdna3" if p == "windows" else "halo"
        elif _RDNA3_RE.search(name):
            variant = "rdna3" if p == "windows" else "rx7900"
        elif _RDNA2_RE.search(name):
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
        return f"Strata Qwen4 .strata packs require an AMD Radeon (RX 6000/7000/9000, Strix Halo) or NVIDIA CUDA GPU (no Intel SYCL .strata host yet)."
    if vendor == "amd" or "radeon" in name.lower():
        return f"{name} is not supported by Strata Qwen4 HIP packages (requires RX 6000 RDNA2, RX 7000 RDNA3, Strix Halo 8060S, or RX 9000 RDNA4)."
    return f"{name} is not supported by Strata Qwen4 prebuilt packages."


def components_root(own_prefix: Path) -> Path:
    """STRATA_COMPONENTS_DIR managed by AI Station."""
    return own_prefix / "engine" / "strata-components"


def control_python(control_root: Path) -> Path:
    if os.name == "nt":
        return control_root / "python" / "python.exe"
    return control_root / "python" / "bin" / "python3"


def _control_complete(root: Path) -> bool:
    return (
        (root / "serve" / "server.py").is_file()
        and (root / "strata_control" / "qwen4_family.py").is_file()
        and control_python(root).is_file()
    )


def _locate_control_root(folder: Path) -> Path | None:
    if _control_complete(folder):
        return folder
    if not folder.is_dir():
        return None
    for child in sorted(folder.iterdir()):
        if child.is_dir() and _control_complete(child):
            return child
    return None


def engine_exe_name() -> str:
    return "strata-q4-lite.exe" if os.name == "nt" else "strata-q4-lite"


def _engine_complete(folder: Path) -> bool:
    return (folder / engine_exe_name()).is_file() and (folder / "engine-component.json").is_file()


def _locate_engine_root(folder: Path) -> Path | None:
    if _engine_complete(folder):
        return folder
    if not folder.is_dir():
        return None
    for child in sorted(folder.iterdir()):
        if child.is_dir() and _engine_complete(child):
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


def find_control(own_prefix: Path) -> Path | None:
    """Locate Strata Control (serve/server.py + bundled Python 3.12) in AI Station or a sibling Strata install."""
    own = own_prefix / "engine" / f"strata-control-{CONTROL_VERSION}"
    found = _locate_control_root(own)
    if found is not None:
        return found
    for sib in _sibling_strata_roots():
        term = sib / "terminal"
        if not term.is_dir():
            continue
        for cand in sorted(term.iterdir(), reverse=True):
            found = _locate_control_root(cand)
            if found is not None:
                return found
    return None


def engine_install_dir(own_prefix: Path, pkg: dict) -> Path:
    tag = f"{pkg['version']}-{pkg['platform_tag']}-{pkg['backend']}-{pkg['variant']}"
    return components_root(own_prefix) / "shapes" / SHAPE / "engine" / tag


def find_engine(own_prefix: Path, pkg: dict | None) -> tuple[Path | None, Path | None]:
    """Return `(engine_dir, components_dir)` for `pkg` in AI Station or a sibling Strata install."""
    if pkg is None:
        return None, None
    own_comp = components_root(own_prefix)
    own_dir = engine_install_dir(own_prefix, pkg)
    found = _locate_engine_root(own_dir)
    if found is not None:
        return found, own_comp

    # Check sibling Strata components directory (zero-copy reuse)
    tag_suffix = f"-{pkg['platform_tag']}-{pkg['backend']}-{pkg['variant']}"
    for sib in _sibling_strata_roots():
        comp = sib / "components"
        shape_eng = comp / "shapes" / SHAPE / "engine"
        if not shape_eng.is_dir():
            continue
        for cand in sorted(shape_eng.iterdir(), reverse=True):
            if cand.is_dir() and cand.name.endswith(tag_suffix):
                found = _locate_engine_root(cand)
                if found is not None:
                    return found, comp
    return None, None


def update_key(pkg: dict) -> str:
    return f"strata-{pkg['backend']}-{pkg['variant']}"


def resolve_runtime(prefix: Path, pkg: dict | None):
    """Select Control and q4_lite together, including during an atomic update."""
    if pkg:
        root = runtime_store.selected(prefix, update_key(pkg))
        if root and _control_complete(root / "control") and _engine_complete(root / "shape"):
            control, version = runtime_store.version(root).split("-")
            label = f"Strata q4_lite {version} ({pkg['variant']}) / Control {control}"
            return root / "control", root / "shape", root, dict(pkg, version=version, label=label)
    engine, comp = find_engine(prefix, pkg)
    return find_control(prefix), engine, comp, pkg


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


def ensure_compiled_tokenizer(
    control_root: Path,
    raw_tokenizer_dir: Path,
    compiled_dir: Path | None = None,
    log: Callable[[str], None] | None = None,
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
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.run(
        [str(py), "-I", "-B", "-c", code, str(control_root.resolve()), str(raw_tokenizer_dir.resolve()), str(out_parent.resolve()), TOKENIZER_PRE],
        capture_output=True,
        text=True,
        timeout=120,
        creationflags=creationflags,
    )
    if proc.returncode != 0 or not is_compiled_tokenizer_dir(target):
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        raise RuntimeError(f"Failed to compile Strata tokenizer: {err[:300]}")
    return target


def kv_gib(context: int, slots: int = 1, kv: str = "int8") -> float:
    bpt = KV_BYTES_PER_TOKEN.get(kv, KV_BYTES_PER_TOKEN["int8"])
    return (max(MIN_CONTEXT, int(context)) * (bpt + INDEXER_BYTES_PER_TOKEN) + GDN_STATE_BYTES) * max(1, int(slots)) / GIB


def weights_gib(model_id: str, *, mtp: bool = True, loop: bool = False, vision: bool = False) -> float:
    b = BUILDS[model_id]
    n = int(b["bytes"])
    if mtp and not loop:
        n += FILES[MTP_FILE][1]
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
    del model_id, free_vram_gib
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


def _extra_env_keys(extra_env: str | None) -> set[str]:
    keys: set[str] = set()
    for pair in str(extra_env or "").strip().split():
        if "=" in pair:
            k = pair.split("=", 1)[0].strip()
            if k:
                keys.add(k)
    return keys


def effective_vram_reserve_mib(
    config,
    free_mib: float | None,
    *,
    is_windows: bool | None = None,
    desktop_used_mib: float | None = None,
    card: dict | None = None,
    mtp_on: bool = True,
) -> int:
    """Compute `--vram-reserve <MiB>` for `strata-q4-lite` (headroom left free on top of current desktop usage)."""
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
) -> dict:
    """Compute exact Strata launch plan, KV step-down, residency mode, and desktop-VRAM headroom."""
    p = plat or current_platform()
    is_win = p == "windows"
    build = BUILDS[model_id]
    pkg = select_engine_package(card, p)
    free_mib = float(card.get("mem_free") or 0.0) if card else 0.0
    total_mib = float(card.get("mem_total") or 0.0) if card else 0.0
    free_gib = free_mib / 1024.0
    total_gib = total_mib / 1024.0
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
    loop_mode = str(getattr(config, "strata_loop", "off") or "off").strip().lower()
    loop_on = loop_mode == "t2"
    # Loop on forces 1 slot and disables MTP in strata-q4-lite (matching qwen4_family.loop_drops_mtp)
    mtp_on = bool(config.spec_enabled) and not loop_on
    if loop_on and config.spec_enabled:
        notes.append("MTP drafting automatically off while Strata Loop (T=2) is active")
    slots = 1 if loop_on else max(1, min(4, int(config.slots)))
    if loop_on and int(config.slots) > 1:
        notes.append("Slots capped to 1 while Strata Loop (T=2) is active")

    vram_reserve_mib = effective_vram_reserve_mib(
        config, free_mib, is_windows=is_win,
        desktop_used_mib=float(card.get("mem_used")) if (card and card.get("mem_used") is not None) else None,
        card=card,
        mtp_on=mtp_on,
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

    trunk_overhead = (
        TRUNK_GIB + WORK_GIB
        + (FILES[MTP_FILE][1] / GIB if mtp_on else 0.0)
        + (FILES[LOOP_FILE][1] / GIB if loop_on else 0.0)
        + (VISION_GPU_GIB if config.vision else 0.0)
    )
    expert_total_gib = float(build["expert_gib"])
    w_full_gib = weights_gib(model_id, mtp=mtp_on, loop=loop_on, vision=bool(config.vision))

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
    elif trunk_overhead + cur_kv_gib > usable_vram_gib - 0.5:
        # Hard VRAM guard for explicit 512K/1M + wide KV (e.g. FP16/INT8) that cannot physically fit
        need_min = trunk_overhead + cur_kv_gib
        q4_need = trunk_overhead + kv_gib(ctx, slots, "q4_0")
        ctx_lbl = "1M" if ctx >= 1_000_000 else f"{ctx // 1024}K"
        if kv_mode != "q4_0" and q4_need <= usable_vram_gib - 0.5:
            advice = f"Switch Strata KV to Auto or Q4_0 (~{q4_need:.1f} GiB), or lower Context Size."
        else:
            advice = "Lower Context Size (e.g. 256K or 512K), reduce Slots to 1, or lower Desktop VRAM Reserve."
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
    ple_gib = FILES[PLE_FILES[ple_kind]][1] / GIB
    ram_reserve_mib = effective_ram_reserve_mib(host_ram_gib, autotune_mode=at_mode)
    ram_need_gib = round(ple_gib + spill_gib + OS_RAM_RESERVE_GIB, 1)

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
            f"{ctx_lbl} context on AMD HIP grows KV elastically as prompts lengthen; at full context ~{expert_gpu_pct}% of experts remain in VRAM."
        )
    if backend == "hip" and config.vision:
        warnings.append(
            "Vision encoder on AMD HIP takes ~1.2 GiB VRAM from the expert cache (Strata recommends keeping Vision off on AMD unless needed)."
        )

    if backend == "hip" and variant in ("rdna2", "rx6000"):
        notes.append("AMD RDNA 2 (gfx103x) HIP path · STRATA_HIP_PROMPT_F16=1 for fast FP16 prompt prefill")
    elif backend == "hip" and variant == "rx9070":
        notes.append("AMD RDNA 4 (gfx120x) HIP path · WMMA INT8/GDN prompt kernels (STRATA_Q4_PF_I8=1, STRATA_Q4_PF_GDN_TC=1)")
    notes.append(f"{pkg['label']} · {placement_label} · PLE-{ple_kind.upper()} (0 GiB VRAM)")
    notes.append(f"Desktop VRAM reserve: {vram_reserve_mib} MiB (usable ~{usable_vram_gib:.1f} GiB of {free_gib:.1f} GiB free)")
    if kv_downgraded:
        notes.append(f"KV stepped down to {kv_mode.upper()} (~{cur_kv_gib:.2f} GiB) to maximize GPU expert cache")
    if ple_note:
        notes.append(ple_note)
    if loop_on:
        notes.append("Strata Looped-Qwen4 active: 2 recurrent passes (bypasses loop when effort=off)")
    if backend == "hip" and slots > 1:
        notes.append("Multi-slot on AMD HIP shares expert cache; 1 slot gives fastest solo decode")

    needed_vram_gib = round(min(usable_vram_gib + vram_reserve_gib, full_need_gib + vram_reserve_gib), 1)
    return {
        "ok": True,
        "model_id": model_id,
        "family": "qwen4",
        "engine": "strata",
        "context": ctx,
        "slots": slots,
        "kv_k": kv_mode,
        "kv_v": kv_mode,
        "kv_label": f"{kv_mode.upper()} elastic",
        "kv_downgraded": kv_downgraded,
        "fixed_gib": round(min(usable_vram_gib, w_full_gib + WORK_GIB), 2),
        "kv_gib": round(cur_kv_gib, 2),
        "needed_gib": needed_vram_gib,
        "free_gib": round(free_gib, 2),
        "spec_type": "mtp" if mtp_on else "none",
        "strata_build": build["build"],
        "strata_backend": backend,
        "strata_variant": variant,
        "strata_pkg": pkg,
        "strata_ple": ple_kind,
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
) -> Path:
    existing = find_control(prefix)
    if existing is not None:
        return existing
    plat = current_platform()
    asset, _size, sha = CONTROL_ASSETS[plat]
    target = prefix / "engine" / f"strata-control-{CONTROL_VERSION}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        work = Path(temp)
        archive = work / asset
        if log:
            log(f"Downloading Strata Control {CONTROL_VERSION} ({asset})")
        download_verified(f"{CONTROL_RELEASE}/{asset}", archive, sha, progress, cancelled)
        if log:
            log("Extracting verified Strata Control runtime")
        stage = work / "extract"
        extract_archive(archive, stage)
        inner = _flatten_single_subdir(stage)
        if not _control_complete(inner):
            raise RuntimeError("Strata Control archive is incomplete (missing serve/server.py or bundled Python).")
        if os.name != "nt":
            py = control_python(inner)
            py.chmod(py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        if cancelled and cancelled():
            raise DownloadCancelled("Cancelled")
        replace_dir_with_retry(inner, target, is_complete=_control_complete)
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
        inner = _locate_engine_root(stage) or _flatten_single_subdir(stage)
        if not _engine_complete(inner):
            raise RuntimeError(f"Strata engine archive {pkg['asset']} is incomplete (missing {engine_exe_name()}).")
        if os.name != "nt":
            for cand_name in ("strata-q4-lite", "strata", "strata-vision", "strata-vision-hip", "strata-device"):
                p = inner / cand_name
                if p.is_file():
                    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        if cancelled and cancelled():
            raise DownloadCancelled("Cancelled")
        replace_dir_with_retry(inner, target, is_complete=_engine_complete)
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
    tokenizer_dir: Path,
    plan: dict,
    mtp_path: Path | None = None,
    loop_path: Path | None = None,
    vision_path: Path | None = None,
    gpu_index: int | None = None,
) -> dict:
    """Build the Strata `serve/server.py` JSON configuration dict."""
    backend = str(plan.get("strata_backend") or "hip")
    variant = str(plan.get("strata_variant") or "")
    ctx = int(plan.get("context") or DEFAULT_CONTEXT)
    kv = str(plan.get("kv_k") or "int8")
    slots = max(1, min(4, int(plan.get("slots") or 1)))
    vram_reserve_mib = int(plan.get("strata_vram_reserve_mib") or 512)
    ram_reserve_mib = int(plan.get("strata_ram_reserve_mib") or 0)
    loop_on = plan.get("strata_loop") == "t2" and loop_path is not None
    mtp_on = plan.get("spec_type") == "mtp" and mtp_path is not None and not loop_on

    engine_args: list[str] = [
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
    if slots > 1 and not loop_on:
        engine_args += ["--parallel", str(slots)]
    if config.vision and vision_path is not None:
        engine_args += ["--vision", str(vision_path.resolve())]
    if config.extra_args.strip():
        engine_args += shlex.split(config.extra_args.strip(), posix=os.name != "nt")

    effort = map_effort(getattr(config, "reasoning_effort", "high"))
    aliases: list[str] = []
    if config.main_first and slots > 1 and subagent_model_id and subagent_model_id != api_model_id:
        aliases.append(subagent_model_id)

    child_env: dict[str, str] = {}
    user_env_keys = _extra_env_keys(getattr(config, "extra_env", ""))
    if backend == "hip" and variant in ("rdna2", "rx6000"):
        child_env["STRATA_HIP_PROMPT_F16"] = "1"
    elif backend == "hip" and variant == "rx9070":
        for env_key, env_val in RDNA4_Q4_DEFAULT_ENV:
            if env_key not in user_env_keys and env_key not in os.environ:
                child_env[env_key] = env_val

    cfg: dict = {
        "exe": str((engine_dir / engine_exe_name()).resolve()),
        "args": engine_args,
        "cwd": str(control_root.resolve()),
        "tokenizer": str(compiled_tokenizer_dir(tokenizer_dir).resolve()),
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
        "env": child_env,
    }
    if aliases:
        cfg["aliases"] = aliases
    if mtp_on and mtp_path is not None:
        cfg["qwen4_mtp"] = str(mtp_path.resolve())
        cfg["qwen4_mtp_mode"] = "on"
    else:
        cfg["mtp"] = False
    if loop_on and loop_path is not None:
        cfg["qwen4_loop"] = str(loop_path.resolve())
        cfg["loop_direct_t1"] = True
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
    tokenizer_dir: Path,
    plan: dict,
    mtp_path: Path | None = None,
    loop_path: Path | None = None,
    vision_path: Path | None = None,
    gpu_index: int | None = None,
    run_config_path: Path | None = None,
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
    )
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
    variant = str(plan.get("strata_variant") or "")
    env = dict(os.environ)
    env["STRATA_COMPONENTS_DIR"] = str(comp_dir.resolve())
    if backend == "cuda":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    elif backend == "hip":
        # Let Strata's own `strata-device` skip integrated GPUs and select the discrete Radeon card
        # automatically (Windows WDDM adapter indices don't always match HIP ordinals when an iGPU exists).
        if variant in ("rdna2", "rx6000"):
            env.setdefault("STRATA_HIP_PROMPT_F16", "1")
        elif variant == "rx9070":
            for env_key, env_val in RDNA4_Q4_DEFAULT_ENV:
                env.setdefault(env_key, env_val)

    if os.name == "nt":
        env["PATH"] = os.pathsep.join(filter(None, (str(engine_dir.resolve()), env.get("PATH"))))
    else:
        env["LD_LIBRARY_PATH"] = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), engine_dir.resolve())

    if not is_compiled_tokenizer_dir(tokenizer_dir):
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
