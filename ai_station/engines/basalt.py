"""Station-managed Basalt runtime (Qwen4 NVFP4/MXFP8/ISTA, Mistral 5 Nano, Muse Glimmer 1.5, GLM5-Next, and Looped-Qwen4)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import zipfile
from contextlib import nullcontext
from pathlib import Path
from typing import Callable

from . import runtime_store

from .. import converted
from ..config import discover_sibling_assets, linux_ld_library_path
from . import basalt_ista
from .runtime_download import _safe_tar_members, download_verified, replace_dir_with_retry

KEY = "qwen4-basalt"
KEY_NVIDIA_NVFP4 = "qwen4-basalt-nvidia-nvfp4"
KEY_MXFP8 = "qwen4-basalt-mxfp8"
KEY_ISTA_IQ3 = "qwen4-basalt-ista-iq3xxs"
KEY_ISTA_IQ2 = "qwen4-basalt-ista-iq2s"
KEY_CYBER_REZRAF = "qwen4-basalt-cyber-rezraf"
KEY_CYBER_SERGIOGMN = "qwen4-basalt-cyber-sergiogmn"
KEY_CYBER_RUMIII = "qwen4-basalt-cyber-rumiii"
KEY_ISTA_CYBER_REZRAF = "qwen4-basalt-ista-cyber-rezraf"
KEY_ISTA_CYBER_SERGIOGMN = "qwen4-basalt-ista-cyber-sergiogmn"
KEY_ISTA_CYBER_RUMIII = "qwen4-basalt-ista-cyber-rumiii"
KEY_GLM_FLASH_NVFP4 = "glm-5.3-flash-nvfp4"
KEY_GLM_STEAM_NVFP4 = "glm-steam-320b-nvfp4"
KEY_GLM_STEAM_EXL3 = "glm-steam-320b-exl3"
KEY_GLM_STEAM_EXL3_HYBRID = "glm-steam-320b-exl3-hybrid"
KEY_MUSE_AMUSE_GLUMMER = "amuse-glummer-30b-v1-basalt"
KEY_MUSE_OFFICIAL = "muse-glimmer-basalt"
KEY_MUSE_UNCENSORED = "muse-glimmer-basalt-uncensored"
KEY_MUSE_OPENUNCENSORED = "muse-glimmer-basalt-openuncensored"
KEY_MUSE_ABLITERATED = "muse-glimmer-basalt-abliterated"
KEY_MUSE_ATOMIC = "muse-glimmer-basalt-atomic"
KEY_MISTRAL5_OFFICIAL = "mistral5-nano-basalt"
KEY_MISTRAL5_UNCENSORED = "mistral5-nano-basalt-uncensored"
KEY_MISTRAL5_HERETIC = "mistral5-nano-basalt-heretic"
KEY_MISTRAL5_DERISKED = "mistral5-nano-basalt-derisked"
ISTA_KEYS = (
    KEY_ISTA_IQ3,
    KEY_ISTA_IQ2,
    KEY_ISTA_CYBER_REZRAF,
    KEY_ISTA_CYBER_SERGIOGMN,
    KEY_ISTA_CYBER_RUMIII,
)
LOCAL_SPLICE_NVFP4_KEYS = (KEY_CYBER_RUMIII,)
CYBER_KEYS = (
    KEY_CYBER_REZRAF,
    KEY_CYBER_SERGIOGMN,
    KEY_CYBER_RUMIII,
    KEY_ISTA_CYBER_REZRAF,
    KEY_ISTA_CYBER_SERGIOGMN,
    KEY_ISTA_CYBER_RUMIII,
)
GLM5_KEYS = (KEY_GLM_FLASH_NVFP4, KEY_GLM_STEAM_NVFP4, KEY_GLM_STEAM_EXL3, KEY_GLM_STEAM_EXL3_HYBRID)
GLM5_EXL3_KEYS = (KEY_GLM_STEAM_EXL3, KEY_GLM_STEAM_EXL3_HYBRID)
GLM5_EXL3_HYBRID_KEYS = (KEY_GLM_STEAM_EXL3_HYBRID,)
MUSE_KEYS = (
    KEY_MUSE_AMUSE_GLUMMER,
    KEY_MUSE_OFFICIAL,
    KEY_MUSE_UNCENSORED,
    KEY_MUSE_OPENUNCENSORED,
    KEY_MUSE_ABLITERATED,
    KEY_MUSE_ATOMIC,
)
MISTRAL5_KEYS = (
    KEY_MISTRAL5_OFFICIAL,
    KEY_MISTRAL5_UNCENSORED,
    KEY_MISTRAL5_HERETIC,
    KEY_MISTRAL5_DERISKED,
)
KEYS = (
    KEY,
    KEY_NVIDIA_NVFP4,
    KEY_MXFP8,
    KEY_ISTA_IQ3,
    KEY_ISTA_IQ2,
    *CYBER_KEYS,
    *GLM5_KEYS,
    *MUSE_KEYS,
    *MISTRAL5_KEYS,
)

# Upstream runs every model except Looped-Qwen4 and GLM-5, which use our patched build. Upstream cannot load EXL3 packs.
ENGINE = "Basalt 0.12.0"
BUILD = "basalt-0.12.0"
RELEASE = "https://github.com/jesdga95/basalt/releases/download/v0.12.0"
ARCHIVE_NAMES = {
    "windows": "basalt-v0.12.0-windows-x64.zip",
    "linux": "basalt-v0.12.0-linux-x64.tar.gz",
}
ARCHIVE_HASHES = {
    "windows": "80cb6ca543be672c2c8e9bbd63cfaf6680dfaf6cd9686bf8a2d43c2adaf626a8",
    "linux": "c8366c300cf896b3bf5221b9a15a52dae27735c1429af51ae7b4712e5f948244",
}
LOOP_ENGINE = "Basalt 0.10.0-loop2"
LOOP_BUILD = "basalt-0.10.0-loop2"
LOOP_RELEASE = f"https://github.com/mfgAkilae/AIStation/releases/download/runtime-{LOOP_BUILD}"
LOOP_ARCHIVE_NAMES = {
    "windows": f"{LOOP_BUILD}-windows-x64.zip",
    "linux": f"{LOOP_BUILD}-linux-x64.tar.gz",
}
LOOP_ARCHIVE_HASHES = {
    "windows": "0fa193474e89b946cf936c4e4c14aabd427775acd29002d58a72c8e8670361e3",
    "linux": "57cd11f6564247fcc56dda169bcd459a5ddc10f78ddeecfe21154de9f8086514",
}
# Upstream Basalt release archives (`tools/package_release.py`) ship only `tools/model_file.py`,
# `tools/tokenizer.py`, and `tools/migrations/config_v1_to_v2.py` — never `tools/convert/`.
# The pack format has not changed since 0.10.0. Pin that release tag commit and verify the extracted converter tree by SHA-256
# so local checkpoint conversions work even when Basalt came from upstream releases or Engine Updates.
V0100_ENGINE = "Basalt 0.10.0"
V0100_CONVERTER_BUILD = "basalt-convert-0.10.0"
V0100_SOURCE_REV = "a4cfc94f798402d9895a55a68fdd3fafcc6ec429"
V0100_SOURCE_URL = f"https://github.com/jesdga95/basalt/archive/{V0100_SOURCE_REV}.zip"
V0100_CONVERTER_TREE_SHA256 = "8545679d85ebed289ea6bdd173315f59b38eadad10e05f667f40d64ca7f27bf4"
LOCAL_PREFERRED_BUILDS: tuple[str, ...] = (
    BUILD,
    LOOP_BUILD,
    "basalt-0.10.0-loop1",
    "basalt-0.10.0",
    "basalt-0.9.0-loop2",
    "basalt-0.9.0-loop1",
)

# Pinned Basalt 0.6.2 sidecar: supplies the self-contained Windows Python 3.14 + pinned vendor/ dependencies
# shared zero-copy by the default build (Basalt 0.12.0 starts with the same versions).
PY_ENV_BUILD = "basalt-0.6.2-21e0661f-station3"
PY_ENV_RELEASE = "https://github.com/mfgAkilae/QwenStation/releases/download/runtime-basalt-0.6.2-station3"
PY_ENV_ARCHIVE_HASHES = {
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

# NVIDIA Model Optimizer Qwen4-35B-A3B-NVFP4 single-file Basalt pack (ncls-p/Qwen4-35B-NVIDIA-NVFP4-Basalt):
# original NVIDIA NVFP4 routed experts (exact codes + E4M3 block scales + FP32 matrix scales), BF16 PLE
# converted directly from NVIDIA's FP8 E4M3 table (0.154% L2 error), INT8 dense/head, FP8 HC, RadixArk DFlash-2,
# checkpoint MTP, and vision projector.
NVIDIA_PACK_REPO = "ncls-p/Qwen4-35B-NVIDIA-NVFP4-Basalt"
NVIDIA_PACK_REV = "895fe24895893b92182c6b278e61447a542bf610"
NVIDIA_PACK_DIR = "Qwen4-35B-NVIDIA-NVFP4-Basalt"
NVIDIA_PACK = "Qwen4-35B-NVIDIA-NVFP4-OneCopy-BF16PLE-DFlash2.basalt"
NVIDIA_PACK_SIZE = 63_826_178_085
NVIDIA_PACK_SHA256 = "8e0a871c79012857e8c45cff258691f4e40417f4aabde3c1f4dfffe4127211c9"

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

# Qwen4 35B A3B Cybersecurity fine-tunes on Basalt 0.7.3 (NVFP4 + ISTA GSQ-RCO IQ3_XXS):
# 1. rezraf/Qwen4-35B-A3B-Cyber (v3: AppSec, Blue Team YARA/Sigma/SOC, Fable-5 coding, calibrated NVFP4 + RCO IQ3_XXS)
CYBER_REZRAF_REPO = "rezraf/Qwen4-35B-A3B-Cyber"
CYBER_REZRAF_REV = "2f68b9800c462f226437e2ca91512c8e5e80dba5"
CYBER_REZRAF_DIR = "rezraf-Cyber"
CYBER_REZRAF_PACK = "Qwen4-35B-A3B-Cyber-NVFP4.basalt"
CYBER_REZRAF_REMOTE = "basalt/Qwen4-35B-A3B-Cyber-NVFP4.basalt"
CYBER_REZRAF_SIZE = 34_384_266_732
CYBER_REZRAF_SHA256 = "ea939dc13216d80dd5ad320974417e7bca7043c6edf315778f8ef740b0115837"
CYBER_REZRAF_ISTA_PACK = "Qwen4-35B-A3B-Cyber-ISTA-IQ3_XXS.basalt"
CYBER_REZRAF_RCO_REPO = "aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF"
CYBER_REZRAF_RCO_REV = "cdb999318340e062dc621e0af0575cdd2805a199"
CYBER_REZRAF_RCO_FILE = "Qwen4-35B-A3B-Uncensored-1.8-IQ3_XXS-RCO-layout-control.gguf"
CYBER_REZRAF_RCO_SIZE = 27_058_172_448
CYBER_REZRAF_RCO_SHA256 = "4029e79c3ec9ace541e47a7715026fe19921bfe17d5191fc2a0c1b48422efd49"
CYBER_REZRAF_LORA_FILES: dict[str, tuple[str, int, str]] = {
    "adapter_config.json": ("lora/adapter_config.json", 1_226, ""),
    "adapter_model.safetensors": (
        "lora/adapter_model.safetensors",
        66_896_904,
        "6559a6a4c06d5f3c064980e68ba029f5627b21bc8eb937fb026368f1baeb161e",
    ),
}

# 2. sergiogmn/Qwen4-35B-A3B-Cyber (Red-Teaming, Vuln Analysis, CTI):
#    NVFP4 uses johnlockejrr's calibrated GPTQ build (+ Multilingual Fix v3.2 + Cyber-Frost DFlash-2 + Dec-7 MTP);
#    ISTA uses sergiogmn's official GSQ-RCO IQ3_XXS GGUF + shared local Q8_0 PLE.
CYBER_SERGIOGMN_REPO = "johnlockejrr/Qwen4-35B-A3B-Cyber-Basalt"
CYBER_SERGIOGMN_REV = "82dee931b0558a5afbc6bbc174cb1a92188f5314"
CYBER_SERGIOGMN_DIR = "sergiogmn-Cyber"
CYBER_SERGIOGMN_PACK = "Qwen4-35B-A3B-Cyber.basalt"
CYBER_SERGIOGMN_SIZE = 34_384_266_550
CYBER_SERGIOGMN_SHA256 = "e78d840e3e3775e1b1b0ba2b68ca42b0e8fb5a298fd383906d6fccce89b86479"
CYBER_SERGIOGMN_ISTA_PACK = "Qwen4-35B-A3B-Cyber-ISTA-IQ3_XXS.basalt"

# 3. Rumiii/Qwen4-35B-A3B-CyberDefence (Defensive Blue Team, MITRE ATT&CK, NIST, SOC/IR/DFIR):
#    16-bit attention-only LoRA merged to BF16: 27/33 shards & all 10,240 routed experts + MTP + PLE are
#    bit-identical to stock Qwen4-35B-A3B; only the 6 modified BF16 shards (19.5 GB) are needed to splice
#    onto calibrated Basalt NVFP4 AND onto ISTA GSQ-RCO IQ3_XXS!
CYBER_RUMIII_REPO = "Rumiii/Qwen4-35B-A3B-CyberDefence"
CYBER_RUMIII_REV = "01a48294820527782a0bc2cea58e46670f84ca83"
CYBER_RUMIII_DIR = "Rumiii-CyberDefence"
CYBER_RUMIII_PACK = "Qwen4-35B-A3B-CyberDefence-NVFP4.basalt"
CYBER_RUMIII_ISTA_PACK = "Qwen4-35B-A3B-CyberDefence-ISTA-IQ3_XXS.basalt"
CYBER_RUMIII_BF16_FILES: dict[str, tuple[str, int, str]] = {
    "config.json": ("config.json", 4_077, ""),
    "model.safetensors.index.json": ("model.safetensors.index.json", 150_088, ""),
    "model-00019-of-00033.safetensors": (
        "model-00019-of-00033.safetensors",
        3_238_003_400,
        "4de93e1b88e788439211c3505ddd347a84ecdea709e3f70448b07a2cfb00797c",
    ),
    "model-00021-of-00033.safetensors": (
        "model-00021-of-00033.safetensors",
        3_225_420_512,
        "4df2cc9606b2adfb5bc0cd17eaa3bfeb22f63d3aba9342d73c534f626764e268",
    ),
    "model-00027-of-00033.safetensors": (
        "model-00027-of-00033.safetensors",
        3_292_529_656,
        "880720bdd47827f68cf8f219a83bbeeb89834242870f069d40acfce8eb8d0f18",
    ),
    "model-00031-of-00033.safetensors": (
        "model-00031-of-00033.safetensors",
        3_990_681_344,
        "88628dcc4231e533ecf3b3e13a804c905417e30c6ae93cb7078408fca6f5d066",
    ),
    "model-00032-of-00033.safetensors": (
        "model-00032-of-00033.safetensors",
        3_983_571_640,
        "ee7a778e6b3fc0a9e4a0a5f789c32be3966454da4de43cb386281099eeefc912",
    ),
    "model-00033-of-00033.safetensors": (
        "model-00033-of-00033.safetensors",
        1_775_812_056,
        "221d676c97224a7864c24180c2d879332482432e66672888302f904eba7ee35d",
    ),
}

# Original GLM-5.3-Flash: NVIDIA ModelOpt NVFP4 routed experts (159.5 GiB) + Q8_0/F32 dense and MTP drafter.
# Basalt's own GLM-5.3-Flash guide measures this build (top-1 91.49% against BF16).
GLM_FLASH_PACK = "GLM-5.3-Flash-NVFP4.basalt"
GLM_FLASH_SIZE = 182_628_126_866
GLM_FLASH_SHA256 = "5f0935a73cf6064a1b73963f6637012efac6beeaff0fdda47d82d4dff99194c3"
GLM_FLASH_REPO = "jabbatheduck/GLM-5.3-Flash-NVFP4-Basalt"
GLM_FLASH_REV = "e917cafd66da39a5e306e38c6dea4c5efde6ff97"
# Locally converted GLM-Steam-320B-A18B-v2 NVFP4 native Basalt 0.7.3 pack:
# Q5_K/Q6_K dense (~6.0 GiB VRAM) + calibrated NVFP4 routed experts (159.5 GiB in RAM + copies-only VRAM cache) + NVFP4 MTP.
GLM_STEAM_PACK = "GLM-Steam-320B-A18B-v2-NVFP4.basalt"
GLM_STEAM_DIR = "TheDrummer"
GLM_STEAM_EST_SIZE = 182_439_000_000
GLM_STEAM_EXL3_PACK = "GLM-Steam-320B-A18B-v2-EXL3-3.14bpw.basalt"
GLM_STEAM_EXL3_EST_SIZE = 126_722_253_595
GLM_STEAM_EXL3_HYBRID_PACK = "GLM-Steam-320B-A18B-v2-EXL3-hybrid-3.14-2.0.basalt"
GLM_STEAM_EXL3_HYBRID_SIZE = 99_127_928_019

# Muse Glimmer 1.5 30B NVFP4 + Meta DFlash-2 (Basalt 0.10.0+ `museglimmer`):
# Dense 52-layer (39 SWA + 13 global), 14.6 GiB text + 1.74 GiB DFlash-2 on GPU, 1.7 GiB vision in host RAM.
# Official release pack (~17.98 GiB) or 1-click lossless local conversion via Basalt's tools/convert/convert.py
# from Meta / community ModelOpt NVFP4 checkpoints + shared Meta DFlash-2 assistant checkpoint.
MUSE_DIR = "Muse-Glimmer-1.5-Basalt"
MUSE_PACK_EST_SIZE = 19_305_000_000
MUSE_OFFICIAL_PACK = "Muse-Glimmer-1.5-30B-NVFP4.basalt"
MUSE_UNCENSORED_PACK = "Muse-Glimmer-1.5-30B-NVFP4-Uncensored.basalt"
MUSE_OPENUNCENSORED_PACK = "Muse-Glimmer-1.5-30B-OpenUncensored-NVFP4.basalt"
MUSE_ABLITERATED_PACK = "Muse-Glimmer-1.5-30B-NVFP4-Abliterated.basalt"
MUSE_AMUSE_GLUMMER_PACK = "Amuse-Glummer-30B-v1-NVFP4.basalt"
MUSE_AMUSE_GLUMMER_REPO = "waldie/Amuse-Glummer-30B-v1-NVFP4-Basalt"
MUSE_AMUSE_GLUMMER_REV = "9863be8c8c0ec2479a13b2c50e15925928e20731"
MUSE_AMUSE_GLUMMER_SIZE = 19_307_681_259
MUSE_AMUSE_GLUMMER_SHA256 = "24cf16dfae40ff193d71a28d8d006e1279def3103f1c0268c0ae4c892743a186"

MUSE_OFFICIAL_REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
MUSE_OFFICIAL_REV = "10be8b0abc62ea899ac715f7d9ad29517b203604"
MUSE_UNCENSORED_REPO = "Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored"
MUSE_UNCENSORED_REV = "68330ef0ef16e86511b56b780a9f02885960f5d3"
MUSE_OPENUNCENSORED_REPO = "melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4"
MUSE_OPENUNCENSORED_REV = "c72f88fd96f82f6735390f3e859ca3ade585d831"
MUSE_ABLITERATED_REPO = "satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated"
MUSE_ABLITERATED_REV = "8b14cc34a47ec632c454b84cdced3fc8ffe300b9"

MUSE_DRAFTER_REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
MUSE_DRAFTER_REV = "29586efd3008f8df8f0c6fd573ec283e3cd85e43"
MUSE_DRAFTER_SUBDIR = "assistant-dflash2"
MUSE_DRAFTER_FILES: dict[str, tuple[str, int, str]] = {
    "config.json": ("config.json", 1_473, ""),
    "hf_quant_config.json": ("hf_quant_config.json", 333, ""),
    "model.safetensors.index.json": ("model.safetensors.index.json", 9_831, ""),
    "model.safetensors": (
        "model.safetensors",
        1_870_223_840,
        "afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe",
    ),
}

_MUSE_COMMON_META_FILES: dict[str, tuple[str, int, str]] = {
    "LICENSE": ("LICENSE", 11_358, ""),
    "chat_template.jinja": ("chat_template.jinja", 17_034, ""),
    "config.json": ("config.json", 93_229, ""),
    "generation_config.json": ("generation_config.json", 178, ""),
    "hf_quant_config.json": ("hf_quant_config.json", 88_082, ""),
    "model.safetensors.index.json": ("model.safetensors.index.json", 269_062, ""),
    "processor_config.json": ("processor_config.json", 1_119, ""),
    "tokenizer.json": (
        "tokenizer.json",
        28_129_897,
        "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    ),
    "tokenizer_config.json": ("tokenizer_config.json", 79_967, ""),
}

MUSE_OFFICIAL_FILES: dict[str, tuple[str, int, str]] = {
    **_MUSE_COMMON_META_FILES,
    "README.md": ("README.md", 17_607, ""),
    "model-00001-of-00005.safetensors": (
        "model-00001-of-00005.safetensors",
        4_453_729_620,
        "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc",
    ),
    "model-00002-of-00005.safetensors": (
        "model-00002-of-00005.safetensors",
        4_486_716_256,
        "902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d",
    ),
    "model-00003-of-00005.safetensors": (
        "model-00003-of-00005.safetensors",
        4_486_716_240,
        "e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd",
    ),
    "model-00004-of-00005.safetensors": (
        "model-00004-of-00005.safetensors",
        2_243_357_852,
        "8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b",
    ),
    "model-00005-of-00005.safetensors": (
        "model-00005-of-00005.safetensors",
        1_730_909_928,
        "331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b",
    ),
}

MUSE_UNCENSORED_FILES: dict[str, tuple[str, int, str]] = {
    **_MUSE_COMMON_META_FILES,
    "README.md": ("README.md", 3_375, ""),
    "model-00001-of-00005.safetensors": (
        "model-00001-of-00005.safetensors",
        4_453_729_652,
        "7296df0745980fa19f50040b17549a0059c993b38ff17763688c73852bae5364",
    ),
    "model-00002-of-00005.safetensors": (
        "model-00002-of-00005.safetensors",
        4_486_716_288,
        "742fc5838d78c98d8c611a01953d7ba59f50a9ab4d40d1677eca1591446fdc96",
    ),
    "model-00003-of-00005.safetensors": (
        "model-00003-of-00005.safetensors",
        4_486_716_272,
        "0620f68482b7a86b2f658cf169696093b9e4ece6fe8d0aed25ecb4cbc609bf87",
    ),
    "model-00004-of-00005.safetensors": (
        "model-00004-of-00005.safetensors",
        2_243_357_884,
        "053c0ee3bed0668fe8c9d5af0eafebfef4bcfb016bcd6fb3752c0c0868553e8e",
    ),
    "model-00005-of-00005.safetensors": MUSE_OFFICIAL_FILES["model-00005-of-00005.safetensors"],
}

MUSE_OPENUNCENSORED_FILES: dict[str, tuple[str, int, str]] = {
    **_MUSE_COMMON_META_FILES,
    "README.md": ("README.md", 4_589, ""),
    "model-00001-of-00005.safetensors": (
        "model-00001-of-00005.safetensors",
        4_453_729_620,
        "8586de507be26a3e60ffe41cb2767a1307ce52f28b2b6f0bded75605c4397e28",
    ),
    "model-00002-of-00005.safetensors": (
        "model-00002-of-00005.safetensors",
        4_486_716_256,
        "389c4f660ae0510fbe6c9da4ee45263810fbf8611aa9bd96e144b17fe6b85ab7",
    ),
    "model-00003-of-00005.safetensors": (
        "model-00003-of-00005.safetensors",
        4_486_716_240,
        "d7978380cddbb85239bf7fa9424d19fe4a76f4e7904e4ae87bf29456abdf7068",
    ),
    "model-00004-of-00005.safetensors": (
        "model-00004-of-00005.safetensors",
        2_243_357_852,
        "3aa0307046eb5e8e23628d906aaec5ef036c666f46efd98c22d12ead0b9def68",
    ),
    "model-00005-of-00005.safetensors": (
        "model-00005-of-00005.safetensors",
        1_730_909_872,
        "7be693217ad7f5be46252e234bde9eb4c9e2b75e7452a1af546b4ed15a9f0c38",
    ),
}

MUSE_ABLITERATED_FILES: dict[str, tuple[str, int, str]] = {
    **_MUSE_COMMON_META_FILES,
    "README.md": ("README.md", 17_607, ""),
    "model-00001-of-00005.safetensors": (
        "model-00001-of-00005.safetensors",
        4_453_729_652,
        "4c3636b9be74aef62a149f85f0cc03a4e33f67b24187a513b9a7c1e66a2fcc45",
    ),
    "model-00002-of-00005.safetensors": MUSE_OFFICIAL_FILES["model-00002-of-00005.safetensors"],
    "model-00003-of-00005.safetensors": MUSE_OFFICIAL_FILES["model-00003-of-00005.safetensors"],
    "model-00004-of-00005.safetensors": MUSE_OFFICIAL_FILES["model-00004-of-00005.safetensors"],
    "model-00005-of-00005.safetensors": MUSE_OFFICIAL_FILES["model-00005-of-00005.safetensors"],
}

# Mistral 5 Nano Preview (NemoChonk-Nano-95B-A7B, Basalt 0.9.0 / 0.10.0+ `mistral5`):
# 95.2B total / 6.7B active hybrid MoE (72 sublayers: 32 DeltaProduct + 8 sparse attn + 28 MoE + 4 dense MLP,
# 512 routed experts/layer top-10 in MXFP4 + MXFP8 projections + built-in MTP depth-3 + Pixtral vision tower).
# Pre-built 55.15 GiB single-file packs (Official, Uncensored, Heretic) + 1-click conversion for Blackfrost Derisked.
MISTRAL5_DIR = "Mistral-5-Nano-Basalt"
MISTRAL5_OFFICIAL_REPO = "jesdga/Mistral-5-Nano-Basalt"
MISTRAL5_OFFICIAL_REV = "3a5683425369909fd2b9cb48fb8793567c6e156b"
MISTRAL5_OFFICIAL_PACK = "Mistral-5-Nano-Preview-MXFP4.basalt"
MISTRAL5_OFFICIAL_SIZE = 59_214_119_810
MISTRAL5_OFFICIAL_SHA256 = "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200"

MISTRAL5_UNCENSORED_REPO = "samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt"
MISTRAL5_UNCENSORED_REV = "9befad292a51a0562b28bf83c6941bfd4b4dc04d"
MISTRAL5_UNCENSORED_PACK = "NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt"
MISTRAL5_UNCENSORED_SIZE = 59_214_119_861
MISTRAL5_UNCENSORED_SHA256 = "730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed"

MISTRAL5_HERETIC_REPO = "L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt"
MISTRAL5_HERETIC_REV = "5bf787e6c028b69666dab5816a3e702393366de3"
MISTRAL5_HERETIC_PACK = "NemoChonk-Nano-95B-A7B-Heretic-MXFP4.basalt"
MISTRAL5_HERETIC_SIZE = 59_214_119_852
MISTRAL5_HERETIC_SHA256 = "0db48769d2a3e3c9fe044bca52d565d01890fab4025a6038349cfd82ca057409"

MISTRAL5_DERISKED_REPO = "Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked"
MISTRAL5_DERISKED_REV = "1871c11f1f0132a62c12be506f7b08cff56868df"
MISTRAL5_DERISKED_PACK = "NemoChonk-Nano-95B-A7B-Derisked-MXFP4.basalt"
MISTRAL5_DERISKED_EST_SIZE = MISTRAL5_OFFICIAL_SIZE
MISTRAL5_DERISKED_FILES: dict[str, tuple[str, int, str]] = {
    "LICENSE.md": ("LICENSE.md", 3_010, ""),
    "params.json": ("params.json", 3_908, ""),
    "consolidated.safetensors.index.json": ("consolidated.safetensors.index.json", 5_169_469, ""),
    "tekken.json": (
        "tekken.json",
        33_528_416,
        "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
    ),
    "consolidated-00001-of-00004.safetensors": (
        "consolidated-00001-of-00004.safetensors",
        19_998_636_866,
        "2cdd02a14459a1b427e886fc635aec8c9e69fcd55b5ee6d911cd4db37ec35c06",
    ),
    "consolidated-00002-of-00004.safetensors": (
        "consolidated-00002-of-00004.safetensors",
        19_978_548_994,
        "188702b2526cc519b4fde186a3670981a93ac819475f285de4adf925faf52cc4",
    ),
    "consolidated-00003-of-00004.safetensors": (
        "consolidated-00003-of-00004.safetensors",
        19_998_712_212,
        "e5730c437df733ee15e025b5a0f4edfa4c066044b5dcb37469dc212f9aa38c34",
    ),
    "consolidated-00004-of-00004.safetensors": (
        "consolidated-00004-of-00004.safetensors",
        3_314_684_526,
        "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
    ),
}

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
    KEY_NVIDIA_NVFP4: {
        "file": NVIDIA_PACK,
        "size": NVIDIA_PACK_SIZE,
        "sha256": NVIDIA_PACK_SHA256,
        "repo": NVIDIA_PACK_REPO,
        "rev": NVIDIA_PACK_REV,
        "dir": NVIDIA_PACK_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (PACK_DIR, LEGACY_PACK_DIR),
        "ram_min_gib": 56.0,
        "legacy_ram_min_gib": 56.0,
        "placement_ram_gib": {"ram": 58.0, "ssd": 6.0},
        "vram_reserve_mib": 700,
        "default_kv": "nvfp4",
        "min_total_mib": 28_000,
        "min_free_mib": 10_000,
        "est_vram_gib": 26.5,
        "ram_thresh_gib": 64.0,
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
    KEY_CYBER_REZRAF: {
        "file": CYBER_REZRAF_PACK,
        "remote": CYBER_REZRAF_REMOTE,
        "size": CYBER_REZRAF_SIZE,
        "sha256": CYBER_REZRAF_SHA256,
        "repo": CYBER_REZRAF_REPO,
        "rev": CYBER_REZRAF_REV,
        "dir": CYBER_REZRAF_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (),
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
    KEY_CYBER_SERGIOGMN: {
        "file": CYBER_SERGIOGMN_PACK,
        "size": CYBER_SERGIOGMN_SIZE,
        "sha256": CYBER_SERGIOGMN_SHA256,
        "repo": CYBER_SERGIOGMN_REPO,
        "rev": CYBER_SERGIOGMN_REV,
        "dir": CYBER_SERGIOGMN_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (),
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
    KEY_CYBER_RUMIII: {
        "file": CYBER_RUMIII_PACK,
        "size": PACK_SIZE,
        "sha256": "",
        "repo": CYBER_RUMIII_REPO,
        "rev": CYBER_RUMIII_REV,
        "dir": CYBER_RUMIII_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (),
        "build_mode": "bf16_splice_nvfp4",
        "base_pack_key": KEY,
        "bf16_repo": CYBER_RUMIII_REPO,
        "bf16_rev": CYBER_RUMIII_REV,
        "bf16_subdir": "bf16",
        "bf16_files": CYBER_RUMIII_BF16_FILES,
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
    KEY_ISTA_CYBER_SERGIOGMN: {
        "file": CYBER_SERGIOGMN_ISTA_PACK,
        "size": ISTA_IQ3_EST_SIZE,
        "sha256": "",
        "repo": "",
        "rev": "",
        "dir": CYBER_SERGIOGMN_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (),
        "source_ista_key": "qwen4-ista-cyber-sergiogmn",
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
    KEY_ISTA_CYBER_RUMIII: {
        "file": CYBER_RUMIII_ISTA_PACK,
        "size": ISTA_IQ3_EST_SIZE,
        "sha256": "",
        "repo": "",
        "rev": "",
        "dir": CYBER_RUMIII_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (),
        "source_ista_key": "qwen4-ista-iq3xxs",
        "bf16_repo": CYBER_RUMIII_REPO,
        "bf16_rev": CYBER_RUMIII_REV,
        "bf16_subdir": "bf16",
        "bf16_files": CYBER_RUMIII_BF16_FILES,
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
    KEY_ISTA_CYBER_REZRAF: {
        "file": CYBER_REZRAF_ISTA_PACK,
        "size": ISTA_IQ3_EST_SIZE,
        "sha256": "",
        "repo": "",
        "rev": "",
        "dir": CYBER_REZRAF_DIR,
        "legacy_sizes": (),
        "legacy_dirs": (),
        "build_mode": "rezraf_ista_rco",
        "source_ista_key": "qwen4-ista-iq3xxs",
        "rco_base_repo": CYBER_REZRAF_RCO_REPO,
        "rco_base_rev": CYBER_REZRAF_RCO_REV,
        "rco_base_file": CYBER_REZRAF_RCO_FILE,
        "rco_base_subdir": "ista-base",
        "rco_base_size": CYBER_REZRAF_RCO_SIZE,
        "rco_base_sha256": CYBER_REZRAF_RCO_SHA256,
        "dense_i8_pack_key": KEY_CYBER_REZRAF,
        "lora_repo": CYBER_REZRAF_REPO,
        "lora_rev": CYBER_REZRAF_REV,
        "lora_subdir": "lora",
        "lora_files": CYBER_REZRAF_LORA_FILES,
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
    KEY_GLM_FLASH_NVFP4: {
        "file": GLM_FLASH_PACK,
        "size": GLM_FLASH_SIZE,
        "sha256": GLM_FLASH_SHA256,
        "repo": GLM_FLASH_REPO,
        "rev": GLM_FLASH_REV,
        "dir": "GLM-5.3-Flash-Basalt",
        "legacy_sizes": (),
        "legacy_dirs": ("GLM-5.3-Flash-NVFP4-Basalt", "GLM-5.3-Flash"),
        "ram_min_gib": 168.0,
        "legacy_ram_min_gib": 168.0,
        "placement_ram_gib": {"ram": 168.0, "ssd": 168.0},
        "vram_reserve_mib": 1920,
        "default_kv": "fp16",
        "default_context": 65_536,
        "default_drafter": "mtp",
        "min_total_mib": 28_000,
        "min_free_mib": 12_000,
        "est_vram_gib": 28.0,
        "ram_thresh_gib": 192.0,
    },
    KEY_GLM_STEAM_NVFP4: {
        "file": GLM_STEAM_PACK,
        "size": GLM_STEAM_EST_SIZE,
        "sha256": "",
        "repo": "cgg507/GLM-Steam-320B-A18B-v2a-NVFP4",
        "rev": "",
        "dir": GLM_STEAM_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("GLM-Steam-320B-A18B-v2",),
        "ram_min_gib": 168.0,
        "legacy_ram_min_gib": 168.0,
        "placement_ram_gib": {"ram": 168.0, "ssd": 168.0},
        "vram_reserve_mib": 1920,
        "default_kv": "fp16",
        "default_context": 65_536,
        "default_drafter": "mtp",
        "min_total_mib": 28_000,
        "min_free_mib": 12_000,
        "est_vram_gib": 28.0,
        "ram_thresh_gib": 192.0,
    },
    KEY_GLM_STEAM_EXL3: {
        "file": GLM_STEAM_EXL3_PACK,
        "size": GLM_STEAM_EXL3_EST_SIZE,
        "sha256": "",
        "repo": "MikeRoz/GLM-Steam-320B-A18B-v2-3.14bpw-h6-sc-exl3",
        "rev": "",
        "dir": GLM_STEAM_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("GLM-Steam-320B-A18B-v2",),
        "ram_min_gib": 116.0,
        "legacy_ram_min_gib": 116.0,
        "placement_ram_gib": {"ram": 116.0, "ssd": 116.0},
        "vram_reserve_mib": 1920,
        "default_kv": "fp16",
        "default_context": 65_536,
        "default_drafter": "mtp",
        "min_total_mib": 28_000,
        "min_free_mib": 12_000,
        "est_vram_gib": 28.0,
        "ram_thresh_gib": 128.0,
    },
    KEY_GLM_STEAM_EXL3_HYBRID: {
        "file": GLM_STEAM_EXL3_HYBRID_PACK,
        "size": GLM_STEAM_EXL3_HYBRID_SIZE,
        "sha256": "",
        "repo": "VRAMPoor/GLM-Steam-320B-A18B-v2-exl3",
        "rev": "",
        "dir": GLM_STEAM_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("GLM-Steam-320B-A18B-v2",),
        "ram_min_gib": 96.0,
        "legacy_ram_min_gib": 96.0,
        "placement_ram_gib": {"ram": 96.0, "ssd": 96.0},
        "vram_reserve_mib": 512,
        "default_kv": "fp16",
        "default_context": 65_536,
        "default_drafter": "mtp",
        "min_total_mib": 28_000,
        "min_free_mib": 12_000,
        "est_vram_gib": 28.0,
        "ram_thresh_gib": 104.0,
        "local_build_hint": "Splice locally with Basalt's tools/convert/splice_glm5_exl3_v8.py (requires Basalt 0.9.0-loop2+).",
    },
    KEY_MUSE_OFFICIAL: {
        "file": MUSE_OFFICIAL_PACK,
        "size": MUSE_PACK_EST_SIZE,
        "sha256": "",
        "repo": MUSE_OFFICIAL_REPO,
        "rev": MUSE_OFFICIAL_REV,
        "dir": MUSE_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("Muse-Glimmer-1.5-30B-NVFP4", "Muse-Glimmer-1.5"),
        "build_mode": "museglimmer_checkpoint",
        "checkpoint_subdir": "checkpoint-official",
        "checkpoint_files": MUSE_OFFICIAL_FILES,
        "drafter_repo": MUSE_DRAFTER_REPO,
        "drafter_rev": MUSE_DRAFTER_REV,
        "drafter_subdir": MUSE_DRAFTER_SUBDIR,
        "drafter_files": MUSE_DRAFTER_FILES,
        "ram_min_gib": 8.0,
        "legacy_ram_min_gib": 8.0,
        "placement_ram_gib": {"ram": 4.0, "ssd": 4.0},
        "vram_reserve_mib": 1024,
        "default_kv": "int8",
        "default_context": 1_048_576,
        "default_drafter": "dflash2",
        "min_total_mib": 15_000,
        "min_free_mib": 11_000,
        "est_vram_gib": 18.0,
        "ram_thresh_gib": 16.0,
        "local_build_hint": "Converts automatically via Basalt's tools/convert/convert.py --checkpoint DIR --drafter DIR.",
    },
    KEY_MUSE_UNCENSORED: {
        "file": MUSE_UNCENSORED_PACK,
        "size": MUSE_PACK_EST_SIZE,
        "sha256": "",
        "repo": MUSE_UNCENSORED_REPO,
        "rev": MUSE_UNCENSORED_REV,
        "dir": MUSE_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("Muse-Glimmer-1.5-30B-NVFP4-Uncensored", "Muse-Glimmer-1.5"),
        "build_mode": "museglimmer_checkpoint",
        "checkpoint_subdir": "checkpoint-bzzimmy-uncensored",
        "checkpoint_files": MUSE_UNCENSORED_FILES,
        "drafter_repo": MUSE_DRAFTER_REPO,
        "drafter_rev": MUSE_DRAFTER_REV,
        "drafter_subdir": MUSE_DRAFTER_SUBDIR,
        "drafter_files": MUSE_DRAFTER_FILES,
        "ram_min_gib": 8.0,
        "legacy_ram_min_gib": 8.0,
        "placement_ram_gib": {"ram": 4.0, "ssd": 4.0},
        "vram_reserve_mib": 1024,
        "default_kv": "int8",
        "default_context": 1_048_576,
        "default_drafter": "dflash2",
        "min_total_mib": 15_000,
        "min_free_mib": 11_000,
        "est_vram_gib": 18.0,
        "ram_thresh_gib": 16.0,
        "local_build_hint": "Converts automatically via Basalt's tools/convert/convert.py --checkpoint DIR --drafter DIR.",
    },
    KEY_MUSE_OPENUNCENSORED: {
        "file": MUSE_OPENUNCENSORED_PACK,
        "size": MUSE_PACK_EST_SIZE,
        "sha256": "",
        "repo": MUSE_OPENUNCENSORED_REPO,
        "rev": MUSE_OPENUNCENSORED_REV,
        "dir": MUSE_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("Muse-Glimmer-1.5-30B-Uncensored-NVFP4", "Muse-Glimmer-1.5"),
        "build_mode": "museglimmer_checkpoint",
        "checkpoint_subdir": "checkpoint-melkorvp-openuncensored",
        "checkpoint_files": MUSE_OPENUNCENSORED_FILES,
        "drafter_repo": MUSE_DRAFTER_REPO,
        "drafter_rev": MUSE_DRAFTER_REV,
        "drafter_subdir": MUSE_DRAFTER_SUBDIR,
        "drafter_files": MUSE_DRAFTER_FILES,
        "ram_min_gib": 8.0,
        "legacy_ram_min_gib": 8.0,
        "placement_ram_gib": {"ram": 4.0, "ssd": 4.0},
        "vram_reserve_mib": 1024,
        "default_kv": "int8",
        "default_context": 1_048_576,
        "default_drafter": "dflash2",
        "min_total_mib": 15_000,
        "min_free_mib": 11_000,
        "est_vram_gib": 18.0,
        "ram_thresh_gib": 16.0,
        "local_build_hint": "Converts automatically via Basalt's tools/convert/convert.py --checkpoint DIR --drafter DIR.",
    },
    KEY_MUSE_ABLITERATED: {
        "file": MUSE_ABLITERATED_PACK,
        "size": MUSE_PACK_EST_SIZE,
        "sha256": "",
        "repo": MUSE_ABLITERATED_REPO,
        "rev": MUSE_ABLITERATED_REV,
        "dir": MUSE_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("Muse-Glimmer-1.5-30B-NVFP4-Abliterated", "Muse-Glimmer-1.5"),
        "build_mode": "museglimmer_checkpoint",
        "checkpoint_subdir": "checkpoint-satellitedown-abliterated",
        "checkpoint_files": MUSE_ABLITERATED_FILES,
        "drafter_repo": MUSE_DRAFTER_REPO,
        "drafter_rev": MUSE_DRAFTER_REV,
        "drafter_subdir": MUSE_DRAFTER_SUBDIR,
        "drafter_files": MUSE_DRAFTER_FILES,
        "ram_min_gib": 8.0,
        "legacy_ram_min_gib": 8.0,
        "placement_ram_gib": {"ram": 4.0, "ssd": 4.0},
        "vram_reserve_mib": 1024,
        "default_kv": "int8",
        "default_context": 1_048_576,
        "default_drafter": "dflash2",
        "min_total_mib": 15_000,
        "min_free_mib": 11_000,
        "est_vram_gib": 18.0,
        "ram_thresh_gib": 16.0,
        "local_build_hint": "Converts automatically via Basalt's tools/convert/convert.py (shares 4/5 shards with Official NVFP4).",
    },
    KEY_MISTRAL5_OFFICIAL: {
        "file": MISTRAL5_OFFICIAL_PACK,
        "size": MISTRAL5_OFFICIAL_SIZE,
        "sha256": MISTRAL5_OFFICIAL_SHA256,
        "repo": MISTRAL5_OFFICIAL_REPO,
        "rev": MISTRAL5_OFFICIAL_REV,
        "dir": MISTRAL5_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("Mistral-5-Nano", "NemoChonk-Nano-95B-A7B-Basalt", "NemoChonk-Nano-95B-A7B"),
        "ram_min_gib": 48.0,
        "legacy_ram_min_gib": 48.0,
        "placement_ram_gib": {"ram": 48.0, "ssd": 10.0},
        "vram_reserve_mib": 512,
        "default_kv": "int8",
        "default_context": 1_048_576,
        "default_drafter": "mtp",
        "min_total_mib": 11_500,
        "min_free_mib": 8_500,
        "est_vram_gib": 28.0,
        "ram_thresh_gib": 56.0,
    },
    KEY_MISTRAL5_UNCENSORED: {
        "file": MISTRAL5_UNCENSORED_PACK,
        "size": MISTRAL5_UNCENSORED_SIZE,
        "sha256": MISTRAL5_UNCENSORED_SHA256,
        "repo": MISTRAL5_UNCENSORED_REPO,
        "rev": MISTRAL5_UNCENSORED_REV,
        "dir": MISTRAL5_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("NemoChonk-Nano-95B-A7B-Uncensored-Basalt", "Mistral-5-Nano"),
        "ram_min_gib": 48.0,
        "legacy_ram_min_gib": 48.0,
        "placement_ram_gib": {"ram": 48.0, "ssd": 10.0},
        "vram_reserve_mib": 512,
        "default_kv": "int8",
        "default_context": 1_048_576,
        "default_drafter": "mtp",
        "min_total_mib": 11_500,
        "min_free_mib": 8_500,
        "est_vram_gib": 28.0,
        "ram_thresh_gib": 56.0,
    },
    KEY_MISTRAL5_HERETIC: {
        "file": MISTRAL5_HERETIC_PACK,
        "size": MISTRAL5_HERETIC_SIZE,
        "sha256": MISTRAL5_HERETIC_SHA256,
        "repo": MISTRAL5_HERETIC_REPO,
        "rev": MISTRAL5_HERETIC_REV,
        "dir": MISTRAL5_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("NemoChonk-Nano-95B-A7B-Heretic-Basalt", "Mistral-5-Nano"),
        "ram_min_gib": 48.0,
        "legacy_ram_min_gib": 48.0,
        "placement_ram_gib": {"ram": 48.0, "ssd": 10.0},
        "vram_reserve_mib": 512,
        "default_kv": "int8",
        "default_context": 1_048_576,
        "default_drafter": "mtp",
        "min_total_mib": 11_500,
        "min_free_mib": 8_500,
        "est_vram_gib": 28.0,
        "ram_thresh_gib": 56.0,
    },
    KEY_MISTRAL5_DERISKED: {
        "file": MISTRAL5_DERISKED_PACK,
        "size": MISTRAL5_DERISKED_EST_SIZE,
        "sha256": "",
        "repo": MISTRAL5_DERISKED_REPO,
        "rev": MISTRAL5_DERISKED_REV,
        "dir": MISTRAL5_DIR,
        "legacy_sizes": (),
        "legacy_dirs": ("NemoChonk-Nano-95B-A7B-Preview-Derisked", "Mistral-5-Nano"),
        "build_mode": "mistral5_checkpoint",
        "checkpoint_subdir": "checkpoint-blackfrost-derisked",
        "checkpoint_files": MISTRAL5_DERISKED_FILES,
        "ram_min_gib": 48.0,
        "legacy_ram_min_gib": 48.0,
        "placement_ram_gib": {"ram": 48.0, "ssd": 10.0},
        "vram_reserve_mib": 512,
        "default_kv": "int8",
        "default_context": 1_048_576,
        "default_drafter": "mtp",
        "min_total_mib": 11_500,
        "min_free_mib": 8_500,
        "est_vram_gib": 28.0,
        "ram_thresh_gib": 56.0,
        "local_build_hint": "Converts automatically via Basalt's tools/convert/convert.py --checkpoint DIR --out PACK.",
    },
}

PACKS[KEY_MUSE_AMUSE_GLUMMER] = {
    "file": MUSE_AMUSE_GLUMMER_PACK,
    "size": MUSE_AMUSE_GLUMMER_SIZE,
    "sha256": MUSE_AMUSE_GLUMMER_SHA256,
    "repo": MUSE_AMUSE_GLUMMER_REPO,
    "rev": MUSE_AMUSE_GLUMMER_REV,
    "dir": MUSE_DIR,
    "legacy_sizes": (),
    "legacy_dirs": ("Amuse-Glummer-30B-v1-NVFP4-Basalt", "Amuse-Glummer-30B-v1", "Muse-Glimmer-1.5"),
    "ram_min_gib": 8.0,
    "legacy_ram_min_gib": 8.0,
    "placement_ram_gib": {"ram": 4.0, "ssd": 4.0},
    "vram_reserve_mib": 1024,
    "default_kv": "int8",
    "default_context": 1_048_576,
    "default_drafter": "dflash2",
    "min_total_mib": 15_000,
    "min_free_mib": 11_000,
    "est_vram_gib": 18.0,
    "ram_thresh_gib": 16.0,
}
MUSE_ATOMIC_GGUF = "Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf"
PACKS[KEY_MUSE_ATOMIC] = {
    **PACKS[KEY_MUSE_OFFICIAL],
    "file": "Muse-Glimmer-1.5-30B-Uncensored-Atomic-NVFP4.basalt",
    "repo": "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
    "rev": "e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2",
    "build_mode": "muse_gguf",
    "gguf_source": MUSE_ATOMIC_GGUF,
    "checkpoint_subdir": "checkpoint-atomic-uncensored",
    "checkpoint_files": {
        MUSE_ATOMIC_GGUF: (
            MUSE_ATOMIC_GGUF, 29_612_982_752, "804a11de4dda3d941ff43a3e3fb279288d0d5cf27a92a1e0624ec807b3dd20d7"),
    },
    "local_build_hint": "Replaces the 105 edited matrices of the official Muse Glimmer pack with AtomicChat's Q8_0 weights.",
}

MEMORY_MODES = ("auto", "ram", "ssd")
LOOP_MODES = ("off", "t2", "t3", "t3_cd")
KV_MODES = ("auto", "int8", "nvfp4", "fp8", "fp16")
MUSE_KV_MODES = ("fp16", "int8", "fp8", "nvfp4")
MISTRAL5_KV_MODES = ("fp8", "int8")
DRAFTER_MODES = ("auto", "dmtp", "dflash2", "mtp")
MAX_SLOTS = 8
LOOP_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
LOOP_REV = "1574631bdf25566d969a65292cc41234da4228c8"
LOOP_DIR = "Looped-Qwen4-35B-A3B"
LOOP_ADAPTER_FILES = {
    "t2": {
        "loop_adapter_mlx.safetensors": (
            "mlx/default_t2/loop_adapter_mlx.safetensors",
            23_891_136,
            "29ad0883ac13cae577831a80fd68779f416fac9efb453212aef7c17526b42833",
        ),
        "loop_adapter_mlx.json": (
            "mlx/default_t2/loop_adapter_mlx.json",
            799,
            "614a2011c0f32c84901ca74021c77368bb0f91f8db8b3e1a16b40e28a60b1cc3",
        ),
    },
    "t3": {
        "loop_adapter_mlx.safetensors": (
            "mlx/default_t3/loop_adapter_mlx.safetensors",
            24_515_568,
            "48a982575a45f3da3a5afb3845418cf8ba154d68e696b377ee6262486d498d66",
        ),
        "loop_adapter_mlx.json": (
            "mlx/default_t3/loop_adapter_mlx.json",
            799,
            "b7ad4f04d3fd4265a3a7a4ad7a08de13ef24db60d0053e0c539336e63c0cc0f8",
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


def is_nvidia_nvfp4(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() == KEY_NVIDIA_NVFP4


def is_ista_basalt(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in ISTA_KEYS


def is_local_nvfp4_splice(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in LOCAL_SPLICE_NVFP4_KEYS


def is_glm5(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in GLM5_KEYS


def glm5_name(model_id: str | None) -> str:
    """The original model and TheDrummer's fine-tune share one architecture, but not one name."""
    return "GLM-5.3 Flash" if str(model_id or "").strip().lower() == KEY_GLM_FLASH_NVFP4 else "GLM-Steam 320B"


def is_glm5_exl3(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in GLM5_EXL3_KEYS


def is_glm5_exl3_hybrid(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in GLM5_EXL3_HYBRID_KEYS


def muse_gguf_source(model_id: str | None) -> str:
    """GGUF that is requantized on top of the official Muse pack, or an empty string."""
    return str((PACKS.get(str(model_id or "").strip().lower()) or {}).get("gguf_source") or "")


def is_museglimmer(model_id: str | None) -> bool:
    mid = str(model_id or "").strip().lower()
    return mid in MUSE_KEYS or converted.is_basalt(mid)


def is_muse_checkpoint_build(model_id: str | None) -> bool:
    mid = str(model_id or "").strip().lower()
    return mid in MUSE_KEYS and bool(PACKS.get(mid, {}).get("build_mode"))


def is_mistral5(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in MISTRAL5_KEYS


def is_mistral5_checkpoint_build(model_id: str | None) -> bool:
    mid = str(model_id or "").strip().lower()
    return mid in MISTRAL5_KEYS and PACKS.get(mid, {}).get("build_mode") == "mistral5_checkpoint"


def supports_museglimmer(root: Path | None) -> bool:
    """True for Basalt 0.10.0+ (or any runtime whose `data/flags.toml` declares `museglimmer`)."""
    if root is None:
        return False
    declared = runtime_flag_models(root)
    if declared:
        kv_models = declared.get("kv")
        if kv_models is not None and "museglimmer" in kv_models:
            return True
    ver = _runtime_version(root)
    return ver[:3] >= (0, 10, 0)


def supports_mistral5(root: Path | None) -> bool:
    """True for Basalt 0.9.0 / 0.10.0+ (or any runtime whose `data/flags.toml` declares `mistral5`)."""
    if root is None:
        return False
    declared = runtime_flag_models(root)
    if declared:
        kv_models = declared.get("kv")
        if kv_models is not None and "mistral5" in kv_models:
            return True
    ver = _runtime_version(root)
    return ver[:3] >= (0, 9, 0)


def ista_source_key(model_id: str | None) -> str:
    mid = str(model_id or "").strip().lower()
    return str(PACKS.get(mid, {}).get("source_ista_key") or "")


def pack_spec(model_id: str | None = None) -> dict:
    mid = str(model_id or "").strip().lower()
    if converted.is_basalt(mid):
        return dict(PACKS[KEY_MUSE_OFFICIAL], dir=f"converted/{mid}", file="model.basalt", build_mode="local_gguf")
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


def is_loop_v073_runtime(root: Path | None) -> bool:
    if root is None:
        return False
    name = root.name.lower()
    return not name.startswith("basalt-0.6") and "loop" in name


def is_loop2_v073_runtime(root: Path | None) -> bool:
    """True for Basalt 0.7.3-loop2+ and 0.8.0+ (Ampere peer, Windows commit-aware sizing, glm5next tail-skip & telemetry)."""
    if root is None:
        return False
    name = root.name.lower()
    ver = re.match(r"^(?:basalt-)?(\d+)\.(\d+)(?:\.(\d+))?", name)
    if ver is not None and (int(ver[1]), int(ver[2]), int(ver[3] or 0)) >= (0, 8, 0):
        return True
    match = re.search(r"-loop(\d+)", name)
    return not name.startswith("basalt-0.6") and match is not None and int(match[1]) >= 2


def supports_glm5(root: Path | None) -> bool:
    """Basalt 0.8.0 rejects --spec for GLM-5 packs, so none of them load there."""
    return root is not None and _runtime_version(root)[:3] >= (0, 9, 0)


def supports_glm5_exl3(root: Path | None) -> bool:
    """EXL3 experts need our loop2 patches. Upstream Basalt, including 0.12.0, cannot load these packs."""
    return root is not None and _runtime_version(root)[:3] >= (0, 9, 0) and _runtime_version(root)[3] >= 2


_FLAGS_TOML_SECTION_RE = re.compile(r"^\[([a-z0-9_.-]+)\]\s*$")
_FLAGS_TOML_ENTRY_RE = re.compile(r"^([a-z0-9][a-z0-9-]*)\.(flag|help)\b")
_FLAGS_TOML_MODELS_RE = re.compile(r"\bmodels\s*=\s*\[([^\]]*)\]")
_FLAGS_TOML_FORWARD_RE = re.compile(r"\bforward\s*=\s*true\b")
_FLAGS_TOML_STR_RE = re.compile(r"""['"]([^'"]+)['"]""")


def runtime_flag_models(root: Path | None) -> dict[str, frozenset[str] | None]:
    """Return `{flag: frozenset(models) | None}` declared in `data/flags.toml`.

    `None` means the flag applies to all models; a `frozenset` restricts it to the listed
    Basalt model architecture keys (e.g. `"glm5next"`). Server forwarding entries
    (`forward = true`) never overwrite the engine table's model restriction.
    """
    if root is None:
        return {}
    ftoml = root / "data" / "flags.toml"
    try:
        if not ftoml.is_file():
            return {}
        text = ftoml.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}
    result: dict[str, frozenset[str] | None] = {}
    section_kind = ""
    legacy_flag = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        sec = _FLAGS_TOML_SECTION_RE.match(line)
        if sec:
            name = sec.group(1)
            legacy_flag = ""
            if name.startswith(("engine.", "server.")):
                section_kind, flag = name.split(".", 1)
                if re.fullmatch(r"[a-z0-9][a-z0-9-]*", flag):
                    legacy_flag = flag
                    if section_kind == "engine" or flag not in result:
                        result.setdefault(flag, None)
            elif name in ("engine", "server"):
                section_kind = name
            else:
                section_kind = ""
            continue
        if legacy_flag:
            mm = _FLAGS_TOML_MODELS_RE.search(line)
            if mm and (section_kind == "engine" or result.get(legacy_flag) is None):
                result[legacy_flag] = frozenset(_FLAGS_TOML_STR_RE.findall(mm.group(1)))
            continue
        if section_kind in ("engine", "server"):
            ent = _FLAGS_TOML_ENTRY_RE.match(line)
            if not ent:
                continue
            flag, kind = ent.group(1), ent.group(2)
            if kind == "flag":
                if section_kind == "server" and _FLAGS_TOML_FORWARD_RE.search(line) and flag in result:
                    continue
                mm = _FLAGS_TOML_MODELS_RE.search(line)
                models = frozenset(_FLAGS_TOML_STR_RE.findall(mm.group(1))) if mm else None
                if section_kind == "engine" or flag not in result or models is not None:
                    result[flag] = models
            else:
                result.setdefault(flag, None)
    return result


def runtime_flags(root: Path | None) -> frozenset[str]:
    """Return engine/server CLI flag names declared in `data/flags.toml` (empty set when absent).

    Supports both legacy `[engine.<flag>]` / `[server.<flag>]` tables and Basalt 0.8.0+'s
    flat `[engine]` / `[server]` tables with `<flag>.flag = ...` / `<flag>.help = ...` entries.
    """
    return frozenset(runtime_flag_models(root))


def runtime_supports_flag(root: Path | None, flag: str) -> bool:
    """True when `root` supports `--<flag>` (checked via `data/flags.toml`, else loop2+ heuristic)."""
    key = flag.lstrip("-")
    declared = runtime_flags(root)
    if declared:
        return key in declared
    return is_loop2_v073_runtime(root)


def runtime_supports_flag_for_model(root: Path | None, flag: str, model: str) -> bool:
    """True when `root` supports `--<flag>` for Basalt architecture `model` (e.g. `"glm5next"`)."""
    key = flag.lstrip("-")
    declared = runtime_flag_models(root)
    if declared:
        if key not in declared:
            return False
        models = declared[key]
        return models is None or model in models
    return is_loop2_v073_runtime(root)


def find_expert_profile(pack_path: Path, runtime_root: Path | None = None) -> Path | None:
    """Locate a calibrated `.prof` expert placement profile beside the pack or in Basalt's profiles dir."""
    candidates = [
        pack_path.with_suffix(".prof"),
        pack_path.parent / (pack_path.stem.removesuffix("-opt") + ".prof"),
        pack_path.parent / "GLM-Steam-320B-A18B-v2.prof",
        pack_path.parent / "GLM-Steam-320B-A18B-v2-EXL3-3.14bpw.prof",
        pack_path.parent / "GLM-Steam-320B-A18B-v2-NVFP4.prof",
    ]
    if runtime_root is not None:
        candidates.append(runtime_root / "data" / "profiles" / "glm-steam-320b-45x288.prof")
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size >= 24:
                return cand.resolve()
        except OSError:
            continue
    return None


def effective_drafter(
    config,
    *,
    model_id: str | None = None,
    is_v073: bool | None = None,
) -> str:
    """Resolve effective Basalt 0.7.3 speculative drafter ('dflash2', 'mtp', or 'none').

    - On NVFP4 at T=1 (100% experts in 32 GB VRAM): DFlash-2 delivers peak decode (up to 1,177 tok/s struct).
    - On Looped-Qwen4 (T=2 / T=3 / LoopCD): Dec-7 MTP beats DFlash-2 across conv/struct/prose/pp16k
      (DFlash-2 intermediate taps are trained on unlooped states) and saves ~500 MiB VRAM.
    - On MXFP8 (8-bit experts spill partially to RAM on 32 GB): Dec-7 MTP saves ~500 MiB VRAM over
      DFlash-2, keeping ~200 more 8-bit experts GPU-resident (+18-20% conv/prose decode on RTX 5090).
    - On ISTA GSQ-RCO (IQ3_XXS / IQ2_S): Dec-7 MTP beats DFlash-2 across conv/struct/prose AND works
      out-of-the-box in standalone conversions without needing a grafted base pack.
    """
    mid = model_id or getattr(config, "model", KEY)
    if not getattr(config, "spec_enabled", True):
        return "none"
    if is_museglimmer(mid):
        return "dflash2"
    if is_mistral5(mid):
        return "mtp"
    if is_glm5(mid) and not is_glm5_exl3(mid):
        # The drafter pins about 4 GiB beside 160 GiB of NVFP4 experts and takes VRAM from their cache.
        # On a 256 GB Windows host starts or later requests then ran out of memory, at no measurable gain.
        # Basalt's guide leaves drafting off for GLM as well. Opt in with "mtp".
        return "mtp" if str(getattr(config, "basalt_drafter", "auto") or "auto").strip().lower() == "mtp" else "none"
    if is_glm5(mid):
        return "mtp"
    v073 = True if is_v073 is None else bool(is_v073)
    if not v073:
        return "mtp"
    raw = str(getattr(config, "basalt_drafter", "auto") or "auto").strip().lower()
    if raw in ("dmtp", "dflash2", "mtp"):
        return raw
    loop_on = getattr(config, "basalt_loop", "off") != "off"
    return "mtp" if (loop_on or is_mxfp8(mid) or is_ista_basalt(mid)) else "dflash2"


def effective_context(config, *, model_id: str | None = None) -> int:
    """Resolve effective Basalt --max-context.

    Auto (`context_size == 0`) uses 1M on NVFP4 (100% VRAM resident), 256K on MXFP8 INT8,
    and 64K on GLM5-Next 320B (pre-allocates KDA/MLA caches upfront, leaving max VRAM for hot experts).
    """
    req = int(getattr(config, "context_size", 0) or 0)
    if req > 0:
        return max(8192, min(1_048_576, req))
    mid = model_id or getattr(config, "model", KEY)
    if is_museglimmer(mid):
        return int(pack_spec(mid).get("default_context", 1_048_576))
    if is_mistral5(mid):
        mode = str(getattr(config, "autotune_mode", "balanced") or "balanced").lower()
        if mode == "max_speed":
            return 65_536
        return int(pack_spec(mid).get("default_context", 1_048_576))
    if is_glm5(mid):
        mode = str(getattr(config, "autotune_mode", "balanced") or "balanced").lower()
        if mode == "max_speed":
            return 32_768
        if mode == "max_context":
            return 262_144
        return int(pack_spec(mid).get("default_context", 65_536))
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
    For GLM5-Next (KDA + sparse MLA), Basalt uses its own FP16 caches.
    Legacy Basalt 0.6.2 (used for Looped-Qwen4) requires INT8 for batched multi-slot runs.
    """
    mid = model_id or getattr(config, "model", KEY)
    if is_glm5(mid):
        return "fp16"
    mode = str(getattr(config, "basalt_kv", "auto") or "auto").strip().lower()
    if is_museglimmer(mid):
        # Basalt 0.10.0 `museglimmer` supports `fp16` (13 KiB/pos), `int8` (6.9 KiB/pos, KLD 0.0493),
        # `fp8` (6.5 KiB/pos), and `nvfp4` (3.7 KiB/pos, Meta's hybrid global-NVFP4 + FP16-SWA recipe).
        if mode in MUSE_KV_MODES:
            return mode
        at_mode = str(getattr(config, "autotune_mode", "balanced") or "balanced").strip().lower()
        if at_mode == "max_context":
            return "nvfp4"
        return "fp8" if at_mode == "max_speed" else "int8"
    if is_mistral5(mid):
        # Basalt 0.10.0 `mistral5` supports `fp8` and `int8` (both 6.4 KiB/pos: 528B attn + 132B indexer).
        # Map `nvfp4` -> `fp8` and `fp16` -> `int8`.
        if mode in MISTRAL5_KV_MODES:
            return mode
        if mode == "nvfp4":
            return "fp8"
        if mode == "fp16":
            return "int8"
        at_mode = str(getattr(config, "autotune_mode", "balanced") or "balanced").strip().lower()
        return "fp8" if at_mode == "max_speed" else "int8"
    if mode in ("int8", "nvfp4"):
        return mode
    if is_mxfp8(mid):
        return "int8"
    v073 = True if is_v073 is None else bool(is_v073)
    if v073:
        return "nvfp4"
    n_slots = max(1, min(MAX_SLOTS, int(config.slots if slots is None else slots)))
    return "int8" if n_slots > 1 else "nvfp4"


# Host RAM Basalt holds besides parked conversations (default NVFP4 profile; MXFP8 uses PACKS[KEY_MXFP8]).
PLACEMENT_RAM_GIB = {"ram": 42.0, "ssd": 6.0}
OS_HEADROOM_GIB = 16.0
CONVERSATION_CACHE_AUTO_MAX_GIB = 96
CONVERSATION_CACHE_MIN_GIB = 2
CONVERSATION_CACHE_MAX_SLOTS = 64
CONVERSATION_CACHE_MIN_TOKENS = 8192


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
    """Parked conversations the budget holds; scales with budget up to 64 slots."""
    return max(4, min(CONVERSATION_CACHE_MAX_SLOTS, gib // 2))


def needs_loop_build(config, model_id: str | None = None) -> bool:
    """Return True when our loop-capable Basalt build is required."""
    mid = model_id or getattr(config, "model", "")
    if is_glm5(mid) or is_museglimmer(mid) or is_mistral5(mid):
        return False
    return getattr(config, "basalt_loop", "off") != "off"


def needs_pinned_build(config, model_id: str | None = None) -> bool:
    """Alias for `needs_loop_build` (v0.7.3 handles multi-slot natively without station3)."""
    return needs_loop_build(config, model_id=model_id)


def engine_label_for(*, need_loop: bool = False, model_id: str | None = None) -> str:
    return LOOP_ENGINE if need_loop or is_glm5(model_id) else ENGINE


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
        cand = root / "engine" / PY_ENV_BUILD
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


def _runtime_version(root: Path) -> tuple[int, int, int, int]:
    name = root.name.lower()
    ver = re.match(r"^(?:basalt-)?(\d+)\.(\d+)(?:\.(\d+))?", name)
    if ver is None:
        return (0, 0, 0, 0)
    loop_m = re.search(r"-loop(\d+)", name)
    return (int(ver[1]), int(ver[2]), int(ver[3] or 0), int(loop_m[1]) if loop_m else 0)


def find_runtime(own_prefix: Path, *, need_loop: bool = False, model_id: str | None = None) -> Path | None:
    """Locate the Basalt 0.8.0+ (or compatible 0.7.3) runtime in AI Station's own prefix or sibling QwenStation prefixes.

    Prefers newer local builds (e.g. `basalt-0.9.0-loop1`) over older managed store entries; for GLM-5
    models, also prefers a same-version local loop/patched build over stock upstream `basalt`. When
    `need_loop` is False, also reuses stock `basalt-0.8.0`/`0.7.3` zero-copy; when `need_loop` is
    True, requires a loop build.
    """
    roots = [own_prefix, *discover_sibling_assets()["qwen_prefixes"]]
    managed_list: list[Path] = []
    for key in (("basalt-loop",) if need_loop else ("basalt", "basalt-loop")):
        cand = runtime_store.selected(own_prefix, key)
        if cand and _has_core(cand) and find_py_env(own_prefix, cand):
            managed_list.append(cand)
    managed: Path | None = managed_list[0] if managed_list else None

    local: Path | None = None
    for build_name in (*LOCAL_PREFERRED_BUILDS, "basalt-0.7.3-loop2"):
        if need_loop and "loop" not in build_name:
            continue
        for root in roots:
            cand = root / "engine" / build_name
            if _has_core(cand) and find_py_env(own_prefix, cand) is not None:
                local = cand
                break
        if local is not None:
            break
    if local is None:
        loop_cands: list[Path] = []
        for root in roots:
            eng = root / "engine"
            if not eng.is_dir():
                continue
            for cand in eng.glob("basalt-*"):
                if is_loop_v073_runtime(cand) and _has_core(cand) and find_py_env(own_prefix, cand) is not None:
                    loop_cands.append(cand)
        if loop_cands:
            local = max(loop_cands, key=_runtime_version)
    if local is None and not need_loop:
        stock_cands: list[Path] = []
        for root in roots:
            eng = root / "engine"
            if not eng.is_dir():
                continue
            for cand in eng.glob("basalt-*"):
                if is_v073_runtime(cand) and _has_core(cand) and find_py_env(own_prefix, cand) is not None:
                    stock_cands.append(cand)
        if stock_cands:
            local = max(stock_cands, key=_runtime_version)

    if is_glm5(model_id):
        usable = supports_glm5_exl3 if is_glm5_exl3(model_id) else supports_glm5
        cands = [*managed_list, *([local] if local is not None else [])]
        for root in roots:
            if (root / "engine").is_dir():
                cands.extend(c for c in (root / "engine").glob("basalt-*")
                             if _has_core(c) and find_py_env(own_prefix, c) is not None)
        # Only our builds have the route flags, CUDA decode graphs and small VRAM reserve for GLM-5.
        return max((c for c in cands if usable(c)), key=lambda c: (supports_glm5_exl3(c), _runtime_version(c)), default=None)

    if is_museglimmer(model_id):
        # Prefer a Basalt 0.10.0+ runtime with native `museglimmer` support whenever installed.
        muse_cands: list[Path] = []
        for cand in (*managed_list, local):
            if cand is not None and supports_museglimmer(cand):
                muse_cands.append(cand)
        for root in roots:
            eng = root / "engine"
            if not eng.is_dir():
                continue
            for cand in eng.glob("basalt-*"):
                if supports_museglimmer(cand) and _has_core(cand) and find_py_env(own_prefix, cand) is not None:
                    muse_cands.append(cand)
        if muse_cands:
            return max(muse_cands, key=_runtime_version)

    if is_mistral5(model_id):
        # Prefer a Basalt 0.10.0+ (or 0.9.0+) runtime with native `mistral5` support whenever installed.
        m5_cands: list[Path] = []
        for cand in (*managed_list, local):
            if cand is not None and supports_mistral5(cand):
                m5_cands.append(cand)
        for root in roots:
            eng = root / "engine"
            if not eng.is_dir():
                continue
            for cand in eng.glob("basalt-*"):
                if supports_mistral5(cand) and _has_core(cand) and find_py_env(own_prefix, cand) is not None:
                    m5_cands.append(cand)
        if m5_cands:
            return max(m5_cands, key=_runtime_version)

    if managed is None:
        return local
    if local is None:
        return managed
    m_ver = _runtime_version(managed)
    l_ver = _runtime_version(local)
    if l_ver[:3] > m_ver[:3]:
        return local
    return managed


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
    if converted.is_basalt(model_id):
        path = converted.pack_path(own_models_dir, model_id)
        return path if converted.valid_pack(path) else None
    spec = pack_spec(model_id)
    pack_name = spec["file"]
    dirs = _pack_search_dirs(own_models_dir, model_id)
    if is_ista_basalt(model_id):
        for folder in dirs:
            pack = folder / pack_name
            if basalt_ista.verify_pack_header(pack):
                return pack
        return None
    if is_local_nvfp4_splice(model_id):
        for folder in dirs:
            pack = folder / pack_name
            if basalt_ista.verify_pack_header(pack, required_sections=basalt_ista.REQUIRED_NVFP4_SECTIONS):
                return pack
        return None
    if is_glm5(model_id):
        glm5_req = frozenset({"meta", "gguf", "experts", "experts.layout", "tokenizer/vocab.json"})
        for folder in dirs:
            pack = folder / pack_name
            if basalt_ista.verify_pack_header(pack, min_bytes=60 * (1024 ** 3), required_sections=glm5_req):
                return pack
        return None
    if is_museglimmer(model_id):
        if not is_muse_checkpoint_build(model_id):
            preferred_sizes = (spec["size"], *spec["legacy_sizes"])
            for expected_size in preferred_sizes:
                for folder in dirs:
                    pack = folder / pack_name
                    try:
                        if pack.is_file() and pack.stat().st_size == expected_size:
                            return pack
                    except OSError:
                        continue
        for folder in dirs:
            pack = folder / pack_name
            if basalt_ista.verify_pack_header(pack, min_bytes=MUSE_MIN_PACK_BYTES, required_sections=MUSE_REQUIRED_SECTIONS):
                return pack
        return None
    if is_mistral5(model_id):
        if is_mistral5_checkpoint_build(model_id):
            for folder in dirs:
                pack = folder / pack_name
                if basalt_ista.verify_pack_header(pack, min_bytes=MISTRAL5_MIN_PACK_BYTES, required_sections=MISTRAL5_REQUIRED_SECTIONS):
                    return pack
            return None
        preferred_sizes = (spec["size"], *spec["legacy_sizes"])
        for expected_size in preferred_sizes:
            for folder in dirs:
                pack = folder / pack_name
                try:
                    if pack.is_file() and pack.stat().st_size == expected_size:
                        return pack
                except OSError:
                    continue
        for folder in dirs:
            pack = folder / pack_name
            if basalt_ista.verify_pack_header(pack, min_bytes=MISTRAL5_MIN_PACK_BYTES, required_sections=MISTRAL5_REQUIRED_SECTIONS):
                return pack
        return None
    preferred_sizes = (spec["size"], *spec["legacy_sizes"])
    for expected_size in preferred_sizes:
        for folder in dirs:
            pack = folder / pack_name
            try:
                if pack.is_file() and pack.stat().st_size == expected_size:
                    return pack
            except OSError:
                continue
    return None


def find_bf16_override_file(own_models_dir: Path, model_id: str, fname: str) -> Path | None:
    """Locate one BF16 diff shard for a locally spliced Basalt model."""
    spec = pack_spec(model_id)
    bf16_files = spec.get("bf16_files") or {}
    if fname not in bf16_files:
        return None
    expected_size = int(bf16_files[fname][1])
    sub = spec.get("bf16_subdir", "bf16")
    for folder in _pack_search_dirs(own_models_dir, model_id):
        for cand in (folder / sub / fname, folder / fname):
            try:
                if cand.is_file() and cand.stat().st_size == expected_size:
                    return cand
            except OSError:
                continue
    return None


def find_rco_base_file(own_models_dir: Path, model_id: str) -> Path | None:
    """Locate the ISTA RCO base GGUF for a LoRA/dense_i8-merged ISTA Basalt model (e.g. rezraf)."""
    spec = pack_spec(model_id)
    fname = spec.get("rco_base_file")
    if not fname:
        return None
    expected_size = int(spec.get("rco_base_size") or 0)
    sub = spec.get("rco_base_subdir", "ista-base")
    for folder in _pack_search_dirs(own_models_dir, model_id):
        for cand in (folder / sub / fname, folder / fname):
            try:
                if cand.is_file() and cand.stat().st_size == expected_size:
                    return cand
            except OSError:
                continue
    return None


def find_lora_file(own_models_dir: Path, model_id: str, fname: str) -> Path | None:
    """Locate a PEFT LoRA file for a Basalt ISTA LoRA-merge model (e.g. rezraf fallback)."""
    spec = pack_spec(model_id)
    lora_files = spec.get("lora_files") or {}
    if fname not in lora_files:
        return None
    expected_size = int(lora_files[fname][1])
    sub = spec.get("lora_subdir", "lora")
    for folder in _pack_search_dirs(own_models_dir, model_id):
        for cand in (folder / sub / fname, folder / fname):
            try:
                if cand.is_file() and cand.stat().st_size == expected_size:
                    return cand
            except OSError:
                continue
    return None


def find_muse_checkpoint_file(own_models_dir: Path, model_id: str, fname: str) -> Path | None:
    """Locate a ModelOpt NVFP4 checkpoint file for a Muse Glimmer 1.5 Basalt variant.

    Searches the variant's own checkpoint directory first, then reuses byte-identical shards
    (matching exact size AND verified identical SHA-256 across variants, e.g. `tokenizer.json`
    or Official shards 2-5 reused by Satellitedown/Bzzimmy) without ever mixing distinct weights.
    """
    spec = pack_spec(model_id)
    files = spec.get("checkpoint_files") or {}
    if fname not in files:
        return None
    _rem, expected_size, expected_sha = files[fname]
    expected_size = int(expected_size)
    sub = spec.get("checkpoint_subdir", "checkpoint")
    for folder in _pack_search_dirs(own_models_dir, model_id):
        cand = folder / sub / fname
        try:
            if cand.is_file() and cand.stat().st_size == expected_size:
                return cand
        except OSError:
            continue
    # Cross-variant zero-copy reuse ONLY when both variants pin the exact same non-empty SHA-256.
    if expected_sha:
        for other_key in MUSE_KEYS:
            if other_key == model_id:
                continue
            ospec = PACKS.get(other_key) or {}
            ofiles = ospec.get("checkpoint_files") or {}
            if fname in ofiles and ofiles[fname][2] == expected_sha and int(ofiles[fname][1]) == expected_size:
                osub = ospec.get("checkpoint_subdir", "checkpoint")
                for folder in _pack_search_dirs(own_models_dir, other_key):
                    cand = folder / osub / fname
                    try:
                        if cand.is_file() and cand.stat().st_size == expected_size:
                            return cand
                    except OSError:
                        continue
    return None


def find_muse_drafter_file(own_models_dir: Path, model_id: str, fname: str) -> Path | None:
    """Locate a shared Meta Muse Glimmer 1.5 DFlash-2 assistant checkpoint file."""
    spec = pack_spec(model_id)
    files = spec.get("drafter_files") or {}
    if fname not in files:
        return None
    expected_size = int(files[fname][1])
    sub = spec.get("drafter_subdir", MUSE_DRAFTER_SUBDIR)
    for folder in _pack_search_dirs(own_models_dir, model_id):
        for cand in (folder / sub / fname, folder / "Muse-Glimmer-1.5-30B-NVFP4-assistant" / fname):
            try:
                if cand.is_file() and cand.stat().st_size == expected_size:
                    return cand
            except OSError:
                continue
    return None


_CONVERTER_REQUIRED_FILES = (
    "tools/convert/convert.py",
    "tools/convert/checkpoint_museglimmer.py",
    "tools/convert/checkpoint_mistral5.py",
    "tools/model_file.py",
    "tools/gguf_writer.py",
)

# Windows embeddable Python (`python314._pth`) and isolated mode (`-I`) both ignore `PYTHONPATH`.
# Bootstrapping via `runpy.run_path` prepends `tool_root` and `vendor_dir` directly onto `sys.path`
# (which `multiprocessing.spawn` also propagates to worker processes on Windows).
_CONVERTER_BOOTSTRAP = (
    "import json, runpy, sys; "
    "sys.path[:0] = json.loads(sys.argv[1]); "
    "script = sys.argv[2]; "
    "sys.argv = sys.argv[2:]; "
    "runpy.run_path(script, run_name='__main__')"
)


def _has_converter(root: Path | None) -> bool:
    if root is None:
        return False
    return all((root / rel).is_file() for rel in _CONVERTER_REQUIRED_FILES)


def _want_converter_member(rel: str) -> bool:
    if not rel or rel.endswith("/"):
        return False
    parts = rel.split("/")
    if any(p in ("", ".", "..", "__pycache__", "testdata") for p in parts):
        return False
    name = parts[-1]
    if name.startswith("test_") or name.endswith(".pyc"):
        return False
    if parts[0] == "tools" and len(parts) == 2 and name.endswith(".py"):
        return True
    if parts[:2] == ["tools", "convert"]:
        return True
    if parts[:2] == ["data", "draft-vocab"]:
        return True
    return False


def _converter_tree_sha256(entries: list[tuple[str, bytes]]) -> str:
    digest = hashlib.sha256()
    for rel, data in sorted(entries, key=lambda item: item[0]):
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def find_converter_root(own_prefix: Path, runtime_root: Path | None = None) -> Path | None:
    """Locate a Basalt 0.10.0+ tree containing `tools/convert/convert.py` and its helper modules."""
    if _has_converter(runtime_root):
        return runtime_root
    roots = [own_prefix, *discover_sibling_assets()["qwen_prefixes"]]
    for root in roots:
        cand = root / "engine" / V0100_CONVERTER_BUILD
        if _has_converter(cand):
            return cand
    if runtime_root is not None:
        for base in (runtime_root.parent, runtime_root.parent.parent.parent):
            cand = base / V0100_CONVERTER_BUILD
            if _has_converter(cand):
                return cand
    return None


def _extract_converter_archive(
    archive: Path,
    stage: Path,
    expected_tree_sha256: str,
    cancelled,
) -> None:
    """Extract only the verified Basalt converter subset from a GitHub source archive."""
    entries: list[tuple[str, bytes]] = []
    stage_resolved = stage.resolve()
    with zipfile.ZipFile(archive) as packed:
        infos = packed.infolist()
        if not infos:
            raise RuntimeError("The Basalt converter source archive is empty.")
        top_names = {info.filename.split("/", 1)[0] for info in infos if info.filename}
        if len(top_names) != 1:
            raise RuntimeError("Unexpected top-level layout in Basalt converter source archive.")
        prefix = next(iter(top_names)) + "/"
        for info in infos:
            if cancelled and cancelled():
                raise InterruptedError("Cancelled")
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode and stat.S_ISLNK(mode):
                continue
            rel = info.filename[len(prefix):]
            if not _want_converter_member(rel):
                continue
            dest = (stage / rel).resolve()
            if not dest.is_relative_to(stage_resolved):
                raise RuntimeError(f"Unsafe path in Basalt converter archive: {rel}")
            data = packed.read(info.filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            entries.append((rel, data))
    if not entries or not _has_converter(stage):
        raise RuntimeError("The Basalt converter source archive is missing required converter modules.")
    actual_sha = _converter_tree_sha256(entries)
    if expected_tree_sha256 and actual_sha != expected_tree_sha256.lower():
        raise ValueError(
            f"SHA-256 tree mismatch for {V0100_CONVERTER_BUILD}: expected {expected_tree_sha256}, got {actual_sha}"
        )


def install_v0100_converter(
    prefix: Path,
    progress,
    cancelled,
    log,
    *,
    runtime_root: Path | None = None,
) -> Path:
    """Install SHA-256 tree-verified Basalt 0.10.0 converter scripts (`tools/convert/`)."""
    found = find_converter_root(prefix, runtime_root)
    if found is not None:
        return found
    target = prefix / "engine" / V0100_CONVERTER_BUILD
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "converter"
        stage.mkdir()
        archive = Path(temp) / f"{V0100_CONVERTER_BUILD}.zip"
        log(f"Downloading {V0100_ENGINE} converter tools (jesdga95/basalt@{V0100_SOURCE_REV[:12]})")
        download_verified(V0100_SOURCE_URL, archive, "", progress, cancelled)
        log(f"Verifying and installing {V0100_ENGINE} converter tools")
        _extract_converter_archive(archive, stage, V0100_CONVERTER_TREE_SHA256, cancelled)
        if cancelled and cancelled():
            raise InterruptedError("Cancelled")
        replace_dir_with_retry(stage, target, is_complete=_has_converter)
    return target


def _resolve_converter_root(runtime_root: Path, converter_root: Path | None = None) -> Path:
    if converter_root is not None and (converter_root / "tools" / "convert" / "convert.py").is_file():
        return converter_root
    if (runtime_root / "tools" / "convert" / "convert.py").is_file():
        return runtime_root
    for base in (runtime_root.parent, runtime_root.parent.parent.parent):
        cand = base / V0100_CONVERTER_BUILD
        if (cand / "tools" / "convert" / "convert.py").is_file():
            return cand
    return converter_root if converter_root is not None else runtime_root


def _converter_subprocess_spec(
    py_exe: Path,
    vendor_dir: Path | None,
    tool_root: Path,
    conv: Path,
    script_args: list[str],
) -> tuple[list[str], dict[str, str]]:
    extra_paths = [str(tool_root.resolve())]
    if vendor_dir is not None and vendor_dir.is_dir():
        extra_paths.append(str(vendor_dir.resolve()))
    cmd = [
        str(py_exe), "-I", "-B", "-u", "-c", _CONVERTER_BOOTSTRAP,
        json.dumps(extra_paths),
        str(conv.resolve()),
        *script_args,
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    return cmd, env


MUSE_REQUIRED_SECTIONS = frozenset({"meta", "gguf", "tokenizer/vocab.json"})
MUSE_MIN_PACK_BYTES = 14 * (1024 ** 3)
MISTRAL5_REQUIRED_SECTIONS = frozenset({"meta", "gguf", "experts"})
MISTRAL5_MIN_PACK_BYTES = 50 * (1024 ** 3)


def _cleanup_tmp_pack(tmp_out: Path) -> None:
    for cand in (tmp_out, tmp_out.with_name(tmp_out.name + ".part"), tmp_out.with_name(tmp_out.name + ".partial")):
        try:
            cand.unlink(missing_ok=True)
        except OSError:
            pass


def convert_museglimmer_via_basalt_python(
    py_exe: Path,
    vendor_dir: Path | None,
    runtime_root: Path,
    checkpoint_dir: Path,
    drafter_dir: Path | None,
    out_pack: Path,
    *,
    name: str,
    gguf_base: Path | None = None,
    gguf_source: str = "",
    local_gguf: bool = False,
    converter_root: Path | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Build a Muse pack from a checkpoint, or from a GGUF and the official pack, using the Basalt sidecar."""
    tool_root = _resolve_converter_root(runtime_root, converter_root)
    conv = tool_root / "tools" / "convert" / "convert.py"
    if not conv.is_file():
        raise RuntimeError(
            f"Basalt Muse Glimmer 1.5 converter not found at {conv}. "
            "Run Setup/Load to install the Basalt 0.10.0 converter tools automatically."
        )
    stage = (nullcontext(out_pack.parent) if basalt_ista.managed_stage_for(out_pack) is not None
             else basalt_ista.owned_build_stage(out_pack.parent))
    with stage as output:
        tmp_out = output / "model.basalt.tmp"
        script_args = [
            "--checkpoint", str(checkpoint_dir.resolve()),
            "--out", str(tmp_out.resolve()),
            "--name", name,
            "--force",
        ]
        if drafter_dir is not None and drafter_dir.is_dir():
            script_args.extend(["--drafter", str(drafter_dir.resolve())])
        if gguf_base is not None:
            from ..config import resource_path
            conv = resource_path("engines/betta.py")
            script_args = [str(tool_root.resolve()), str((checkpoint_dir / gguf_source).resolve()),
                           str(gguf_base.resolve()), str(tmp_out.resolve()), name]
            if local_gguf:
                script_args.append("--local")

        # PyInstaller stores the import as bytecode. The vendor interpreter needs
        # the source bundled alongside it, even when its Python version differs.
        guard = Path(basalt_ista.__file__).with_suffix(".py").resolve()
        args = ["--stage-worker", str(output.parent.resolve()), str(conv.resolve()), *script_args]
        cmd, env = _converter_subprocess_spec(py_exe, vendor_dir, tool_root, guard, args)
        proc = subprocess.Popen(
            cmd,
            cwd=str(tool_root.resolve()),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        tail: list[str] = []
        pct = 5
        with basalt_ista.watch_conversion(proc, cancel_event):
            if progress_cb:
                progress_cb(pct, 100)
            assert proc.stdout is not None
            for line in proc.stdout:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Muse Glimmer Basalt conversion cancelled")
                msg = line.strip()
                if not msg:
                    continue
                tail.append(msg)
                if len(tail) > 25:
                    tail.pop(0)
                if log_cb:
                    log_cb(msg)
                if msg.startswith("Repacking blk."):
                    pct = 10 + int(msg.split(".")[1]) * 85 // 52
                elif msg.startswith("Verifying "):
                    pct = 96
                elif "writing sections" in msg.lower():
                    pct = max(pct, 25)
                elif "gguf" in msg.lower():
                    pct = max(pct, 75)
                elif "done:" in msg.lower():
                    pct = 98
                if progress_cb:
                    progress_cb(pct, 100)
            rc = proc.wait()
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Muse Glimmer Basalt conversion cancelled")
        if rc != 0:
            detail = tail[-1] if tail else f"exit code {rc}"
            raise RuntimeError(f"Basalt Muse Glimmer conversion failed: {detail}")
        if not tmp_out.is_file():
            raise RuntimeError("Basalt Muse Glimmer conversion finished without producing output pack.")
        if not basalt_ista.verify_pack_header(
            tmp_out, min_bytes=MUSE_MIN_PACK_BYTES, required_sections=MUSE_REQUIRED_SECTIONS,
        ):
            raise RuntimeError("Basalt Muse Glimmer conversion produced an incomplete or invalid output pack.")
        basalt_ista.move_no_replace(tmp_out, out_pack)
    if progress_cb:
        progress_cb(100, 100)
    return out_pack


def find_mistral5_checkpoint_file(own_models_dir: Path, model_id: str, fname: str) -> Path | None:
    """Locate a consolidated safetensors / metadata file for a Mistral 5 Nano Basalt conversion variant."""
    spec = pack_spec(model_id)
    files = spec.get("checkpoint_files") or {}
    if fname not in files:
        return None
    expected_size = int(files[fname][1])
    sub = spec.get("checkpoint_subdir", "checkpoint")
    for folder in _pack_search_dirs(own_models_dir, model_id):
        for cand in (folder / sub / fname, folder / fname):
            try:
                if cand.is_file() and cand.stat().st_size == expected_size:
                    return cand
            except OSError:
                continue
    return None


def convert_mistral5_via_basalt_python(
    py_exe: Path,
    vendor_dir: Path | None,
    runtime_root: Path,
    checkpoint_dir: Path,
    out_pack: Path,
    *,
    name: str,
    workers: int = 0,
    converter_root: Path | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Run Basalt 0.10.0's `tools/convert/convert.py --checkpoint DIR --out PACK` for Mistral 5 Nano."""
    tool_root = _resolve_converter_root(runtime_root, converter_root)
    conv = tool_root / "tools" / "convert" / "convert.py"
    if not conv.is_file():
        raise RuntimeError(
            f"Basalt Mistral 5 converter not found at {conv}. "
            "Run Setup/Load to install the Basalt 0.10.0 converter tools automatically."
        )
    stage = (nullcontext(out_pack.parent) if basalt_ista.managed_stage_for(out_pack) is not None
             else basalt_ista.owned_build_stage(out_pack.parent))
    with stage as output:
        tmp_out = output / "model.basalt.tmp"
        eff_workers = workers if workers > 0 else max(4, min(16, os.cpu_count() or 8))
        script_args = [
            "--checkpoint", str(checkpoint_dir.resolve()),
            "--out", str(tmp_out.resolve()),
            "--name", name,
            "--workers", str(eff_workers),
            "--force",
        ]
        guard = Path(basalt_ista.__file__).with_suffix(".py").resolve()
        args = ["--stage-worker", str(output.parent.resolve()), str(conv.resolve()), *script_args]
        cmd, env = _converter_subprocess_spec(py_exe, vendor_dir, tool_root, guard, args)

        proc = subprocess.Popen(
            cmd,
            cwd=str(tool_root.resolve()),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        tail: list[str] = []
        pct = 5
        with basalt_ista.watch_conversion(proc, cancel_event):
            if progress_cb:
                progress_cb(pct, 100)
            assert proc.stdout is not None
            for line in proc.stdout:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Mistral 5 Nano Basalt conversion cancelled")
                msg = line.strip()
                if msg:
                    tail.append(msg)
                    if len(tail) > 25:
                        tail.pop(0)
                    if log_cb:
                        log_cb(msg)
                    low = msg.lower()
                    if "experts" in low:
                        pct = max(pct, 35)
                    elif "gguf" in low or "vision" in low:
                        pct = max(pct, 75)
                    elif "done:" in low or "wrote" in low:
                        pct = 98
                    if progress_cb:
                        progress_cb(pct, 100)
            rc = proc.wait()
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Mistral 5 Nano Basalt conversion cancelled")
        if rc != 0:
            detail = tail[-1] if tail else f"exit code {rc}"
            raise RuntimeError(f"Basalt Mistral 5 conversion failed: {detail}")
        if not tmp_out.is_file():
            raise RuntimeError("Basalt Mistral 5 conversion finished without producing output pack.")
        if not basalt_ista.verify_pack_header(
            tmp_out, min_bytes=MISTRAL5_MIN_PACK_BYTES, required_sections=MISTRAL5_REQUIRED_SECTIONS,
        ):
            raise RuntimeError("Basalt Mistral 5 conversion produced an incomplete or invalid output pack.")
        basalt_ista.move_no_replace(tmp_out, out_pack)
    if progress_cb:
        progress_cb(100, 100)
    return out_pack


CYBER_GRAFT_SIBLING: dict[str, str] = {
    KEY_ISTA_CYBER_SERGIOGMN: KEY_CYBER_SERGIOGMN,
    KEY_ISTA_CYBER_REZRAF: KEY_CYBER_REZRAF,
    KEY_ISTA_CYBER_RUMIII: KEY_CYBER_RUMIII,
}


def find_base_pack_for_graft(own_models_dir: Path, model_id: str | None = None) -> Path | None:
    """Locate an existing Basalt Qwen4 pack for DFlash-2 & vision grafting.

    For Cyber ISTA conversions, prefers the matching sibling Cyber NVFP4 pack first so
    domain-tuned drafters (e.g. Cyber-Frost DFlash-2 on sergiogmn) are preserved instead
    of falling back to stock Qwen4 DFlash-2.
    """
    candidates: list[str] = []
    sibling = CYBER_GRAFT_SIBLING.get(str(model_id or "").strip().lower())
    if sibling:
        candidates.append(sibling)
    candidates.extend((KEY_MXFP8, KEY_ISTA_IQ3, KEY_ISTA_IQ2, KEY, KEY_NVIDIA_NVFP4))
    for cand_key in candidates:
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
    stage.mkdir(parents=True, exist_ok=True)
    root = stage.resolve()
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as packed:
            infos = packed.infolist()
            for entry in infos:
                name = entry.filename
                parts = name.replace("\\", "/").split("/")
                mode = (entry.external_attr >> 16) & 0o170000
                if (
                    name.startswith(("/", "\\"))
                    or re.match(r"^[A-Za-z]:", name)
                    or ".." in parts
                    or (mode and stat.S_ISLNK(mode))
                ):
                    raise ValueError(f"Unsafe path in archive: {name}")
                out = (stage / name).resolve()
                if not out.is_relative_to(root):
                    raise ValueError(f"Unsafe path in archive: {name}")
            for entry in infos:
                if cancelled and cancelled():
                    raise InterruptedError("Cancelled")
                packed.extract(entry, stage)
    else:
        with tarfile.open(archive, "r:*") as packed:
            for member in packed.getmembers():
                mname = member.name
                parts = mname.replace("\\", "/").split("/")
                if mname.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", mname) or ".." in parts:
                    raise ValueError(f"Unsafe path in archive: {mname}")
            members = _safe_tar_members(packed, stage)
            use_filter = hasattr(tarfile, "data_filter")
            for member in members:
                if cancelled and cancelled():
                    raise InterruptedError("Cancelled")
                if use_filter:
                    packed.extract(member, stage, filter="data")
                else:
                    packed.extract(member, stage)
    children = [p for p in stage.iterdir() if not p.name.startswith(".")]
    if len(children) == 1 and children[0].is_dir() and _has_core(children[0]):
        return children[0]
    return stage


def _install_py_env_runtime(prefix: Path, progress, cancelled, log) -> Path:
    found = find_py_env(prefix)
    if found is not None:
        return found
    target = prefix / "engine" / PY_ENV_BUILD
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir()
        plat = "windows" if os.name == "nt" else "linux"
        archive = Path(temp) / f"{PY_ENV_BUILD}-{plat}-x64.zip"
        log(f"Downloading Basalt Python/vendor environment for {plat}")
        download_verified(f"{PY_ENV_RELEASE}/{archive.name}", archive, PY_ENV_ARCHIVE_HASHES[plat], progress, cancelled)
        log("Installing verified Basalt Python/vendor environment")
        inner = _extract_archive(archive, stage, cancelled)
        if not _complete(inner):
            raise RuntimeError("The Basalt Python/vendor archive is incomplete.")
        if os.name != "nt":
            for tool in (inner / "bin").iterdir():
                if tool.is_file():
                    tool.chmod(0o755)
        if cancelled():
            raise InterruptedError("Cancelled")
        replace_dir_with_retry(inner, target, is_complete=_complete)
    return target


def install(prefix: Path, progress, cancelled, log, *, need_loop: bool = False, model_id: str | None = None) -> Path:
    found = find_runtime(prefix, need_loop=need_loop, model_id=model_id)
    # An older Basalt can be installed that does not know the Mistral 5 or Muse Glimmer architecture yet.
    usable = supports_museglimmer if is_museglimmer(model_id) else supports_mistral5 if is_mistral5(model_id) else None
    if found is not None and (usable is None or usable(found)):
        return found

    # Ensure bundled Python + pinned vendor/ deps exist (zero-copy reused if already present).
    if find_py_env(prefix) is None:
        _install_py_env_runtime(prefix, progress, cancelled, log)
        if cancelled():
            raise InterruptedError("Cancelled")

    patched = need_loop or is_glm5(model_id)
    build, release = (LOOP_BUILD, LOOP_RELEASE) if patched else (BUILD, RELEASE)
    names, hashes = (LOOP_ARCHIVE_NAMES, LOOP_ARCHIVE_HASHES) if patched else (ARCHIVE_NAMES, ARCHIVE_HASHES)
    target = prefix / "engine" / build
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir()
        plat = "windows" if os.name == "nt" else "linux"
        archive = Path(temp) / names[plat]
        label = engine_label_for(need_loop=need_loop, model_id=model_id)
        log(f"Downloading Basalt runtime for {plat} ({label})")
        download_verified(f"{release}/{names[plat]}", archive, hashes[plat], progress, cancelled)
        log(f"Installing verified {label} runtime")
        inner = _extract_archive(archive, stage, cancelled)
        if not _has_core(inner):
            raise RuntimeError(f"The {label} runtime archive is incomplete.")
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
    second_gpu_index: int | None = None,
    cuda_lib_dir: Path | None = None,
    conversation_cache_gib: int = 0,
    vram_reserve_mib: int | None = None,
    context: int | None = None,
    kv_mode: str | None = None,
    host_ram_gib: float = 0.0,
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
    glm5_pack = is_glm5(model_key)
    glm5_exl3 = is_glm5_exl3(model_key)
    muse_pack = is_museglimmer(model_key)
    mistral5_pack = is_mistral5(model_key)
    loop_mode = "off" if (glm5_pack or muse_pack or mistral5_pack) else getattr(config, "basalt_loop", "off")
    loop_profile = LOOP_PROFILES.get(loop_mode) or LOOP_PROFILES["off"]
    adapter = find_loop_adapter_path(config.resolved_models_dir(), loop_mode) if loop_mode != "off" else None
    v073 = is_v073_runtime(root)
    v073_loop2 = is_loop2_v073_runtime(root)
    glm5_loop2 = supports_glm5_exl3(root)
    use_multi_gpu = (
        v073
        and (not glm5_exl3 or glm5_loop2)
        and second_gpu_index is not None
        and gpu_index is not None
        and second_gpu_index != gpu_index
    )
    use_split = use_multi_gpu and muse_pack
    use_peer = use_multi_gpu and not muse_pack

    max_slots = MAX_SLOTS if v073 else 4
    slots = 1 if glm5_pack else max(1, min(max_slots, int(config.slots)))
    req_kv = str(kv_mode or "").strip().lower()
    if req_kv and v073:
        eff_kv = req_kv
    else:
        eff_kv = effective_kv(config, slots, model_id=model_key, is_v073=v073)
    kv_mode = eff_kv
    max_ctx = (
        max(8192, min(1_048_576, int(context)))
        if (context is not None and int(context) > 0)
        else effective_context(config, model_id=model_key)
    )
    # Loop2 fits its windows into 512 MiB, but the larger caches above 64K context need more room.
    small_reserve = glm5_pack and glm5_loop2 and max_ctx <= 65_536
    default_reserve = 512 if small_reserve else (spec["vram_reserve_mib"] if v073 else 1024)
    reserve_arg = int(vram_reserve_mib) if vram_reserve_mib is not None else default_reserve
    pack_secs = basalt_ista.pack_sections(resolved_pack) if (ista_pack and resolved_pack.is_file()) else set()

    extra_raw = str(getattr(config, "extra_args", "") or "").strip()
    extra_tokens = shlex.split(extra_raw, posix=os.name != "nt") if extra_raw else []
    extra_flags = {tok.split("=", 1)[0] for tok in extra_tokens if tok.startswith("--")}

    args = [
        str(python), "-I", "-B", "-u", str(bootstrap), str(root), config.basalt_memory,
        "--engine-bin", str(binary(root)), "--model", str(resolved_pack),
        "--alias", model_id, "--host", config.bind_host, "--port", str(config.api_port),
    ]
    if use_split:
        args.extend(["--gpu", "0,1", "--gpu-mode", "split"])
    elif use_peer:
        args.extend(["--gpu", "0,1", "--gpu-mode", "peer", "--peer-reserve-mib", "768"])
    else:
        args.extend(["--gpu", "0"])
    if not glm5_pack:
        args.extend(["--max-running", str(slots)])
    args.extend(["--max-context", str(max_ctx)])

    if muse_pack:
        # Basalt 0.10.0 `museglimmer`: dense 30B NVFP4 + Meta DFlash-2 (--spec 16 default, 0 off),
        # --kv in {fp16, int8, fp8, nvfp4}, host-staged vision & video (--vision dynamic), 1 GiB reserve.
        if "--spec" not in extra_flags:
            draft_n = int(getattr(config, "draft_tokens", 0) or 0)
            spec_n = max(2, min(16, draft_n)) if draft_n > 0 else 16
            args.extend(["--spec", str(spec_n) if getattr(config, "spec_enabled", True) else "0"])
        args.extend([
            "--kv", kv_mode,
            "--vision", "dynamic" if bool(config.vision) else "off",
            "--vram-reserve-mib", str(reserve_arg),
        ])
    elif mistral5_pack:
        # Basalt 0.10.0 `mistral5`: 95B-A7B MXFP4 MoE + built-in MTP drafter (--spec 4 default, 0 off),
        # --kv in {fp8, int8} (6.4 KiB/pos), host-staged Pixtral vision (--vision dynamic), 512 MiB reserve.
        if "--spec" not in extra_flags:
            draft_n = int(getattr(config, "draft_tokens", 0) or 0)
            spec_n = max(2, min(4, draft_n)) if draft_n > 0 else 4
            args.extend(["--spec", str(spec_n) if getattr(config, "spec_enabled", True) else "0"])
        args.extend([
            "--kv", kv_mode,
            "--vision", "dynamic" if bool(config.vision) else "off",
            "--vram-reserve-mib", str(reserve_arg),
        ])
        tail_skip = int(getattr(config, "basalt_route_tail_skip", 0) or 0)
        if (
            tail_skip in (6, 7)
            and "--route-tail-skip" not in extra_flags
            and runtime_supports_flag_for_model(root, "route-tail-skip", "mistral5")
        ):
            args.extend(["--route-tail-skip", str(tail_skip)])
        route_prior = float(getattr(config, "basalt_route_prior", 0.0) or 0.0)
        if (
            route_prior > 0.0
            and "--route-prior" not in extra_flags
            and runtime_supports_flag_for_model(root, "route-prior", "mistral5")
        ):
            args.extend(["--route-prior", f"{route_prior:g}"])
    elif glm5_pack:
        # Basalt 0.7.3-loop2+ runs the CUDA-pinned blk.45 MTP drafter with copies-only VRAM caching,
        # mtp_cache_latents, and 0.80 cumulative confidence cutoff (--spec 3: 19.2 conv / 20.6 prose tok/s exact Top-8).
        can_spec = v073_loop2 and runtime_supports_flag_for_model(root, "spec", "glm5next")
        glm5_spec = "3" if can_spec and effective_drafter(config, model_id=model_key) == "mtp" else "0"
        if "--spec" not in extra_flags:
            args.extend(["--spec", glm5_spec])
        args.extend(["--vision", "off", "--vram-reserve-mib", str(reserve_arg)])
        prof = find_expert_profile(resolved_pack, root)
        if prof is not None and "--expert-profile" not in extra_flags:
            args.extend(["--expert-profile", str(prof)])
        tail_skip = int(getattr(config, "basalt_route_tail_skip", 0) or 0)
        if (
            tail_skip in (6, 7)
            and v073_loop2
            and "--route-tail-skip" not in extra_flags
            and runtime_supports_flag_for_model(root, "route-tail-skip", "glm5next")
        ):
            args.extend(["--route-tail-skip", str(tail_skip)])
        route_prior = float(getattr(config, "basalt_route_prior", 0.0) or 0.0)
        if (
            route_prior > 0.0
            and v073_loop2
            and "--route-prior" not in extra_flags
            and runtime_supports_flag_for_model(root, "route-prior", "glm5next")
        ):
            args.extend(["--route-prior", f"{route_prior:g}"])
    else:
        if not config.spec_enabled:
            args.extend(["--spec", "0"])
        elif not v073:
            args.extend(["--spec", "8"])
        else:
            raw_drafter = str(getattr(config, "basalt_drafter", "auto") or "auto").strip().lower()
            eff_drafter = effective_drafter(config, model_id=model_key, is_v073=v073)
            if eff_drafter == "dmtp" and not runtime_supports_flag(root, "dmtp-weights"):
                eff_drafter = "mtp" if (adapter is not None or is_mxfp8(model_key) or ista_pack) else "dflash2"
            if ista_pack and eff_drafter in ("dflash2", "dmtp") and pack_secs and "dflash2" not in pack_secs:
                eff_drafter = "mtp"
            # Pass explicit --drafter when overridden OR on MXFP8 / ISTA / Looped-Qwen4 auto (Dec-7 MTP beats DFlash-2);
            # leave omitted for NVFP4 T=1 auto so Basalt 0.7.3 picks DFlash-2/dmtp on calibrated packs and MTP on legacy packs.
            if raw_drafter in ("dmtp", "dflash2", "mtp") or (
                (adapter is not None or is_mxfp8(model_key) or ista_pack) and eff_drafter == "mtp"
            ):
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
        if v073_loop2:
            if "--conversation-cache-eviction" not in extra_flags and runtime_supports_flag(root, "conversation-cache-eviction"):
                args.extend(["--conversation-cache-eviction", "value"])
            if "--conversation-cache-min-tokens" not in extra_flags and runtime_supports_flag(root, "conversation-cache-min-tokens"):
                args.extend(["--conversation-cache-min-tokens", str(CONVERSATION_CACHE_MIN_TOKENS)])

    # Basalt 0.7.3-loop2+ Qwen4 optimizations:
    # 1. Pre-allocate a safe KV pool floor on roomy VRAM cards to eliminate per-request CUDA VMM resize churn.
    # 2. Keep deeper GDN checkpoints on high-RAM hosts so mid-context edits/prunes do not fall back to the root prompt.
    # 3. Skip per-window adaptive expert-swap checks when 100% of ISTA experts sit comfortably in VRAM.
    if v073_loop2 and not glm5_pack and not muse_pack and not mistral5_pack:
        if (
            "--kv-pool" not in extra_flags
            and kv_mode == "nvfp4"
            and not is_mxfp8(model_key)
            and free_mib is not None
            and runtime_supports_flag(root, "kv-pool")
        ):
            kv_floor = ""
            if ista_pack:
                if free_mib >= 28_000:
                    kv_floor = "1M"
                elif free_mib >= 22_000:
                    kv_floor = "512k"
            elif free_mib >= 29_500:
                kv_floor = "512k"
            if kv_floor:
                args.extend(["--kv-pool", kv_floor])

        high_ram = host_ram_gib >= 96.0 or conversation_cache_gib >= 32
        if high_ram:
            if "--prompt-cache" not in extra_flags and runtime_supports_flag(root, "prompt-cache"):
                args.extend(["--prompt-cache", "16"])
            if "--checkpoint-pool-mib" not in extra_flags and runtime_supports_flag(root, "checkpoint-pool-mib"):
                ckpt_mib = 16384 if (host_ram_gib >= 160.0 or conversation_cache_gib >= 48) else 8192
                args.extend(["--checkpoint-pool-mib", str(ckpt_mib)])

        if (
            ista_pack
            and free_mib is not None
            and free_mib >= 24_000
            and "--adapt-every" not in extra_flags
            and runtime_supports_flag(root, "adapt-every")
        ):
            args.extend(["--adapt-every", "0"])

    # Legacy 0.6.2 required an explicit --expert-cache + --diag-fixed-experts cap to avoid WDDM
    # spillover. Basalt 0.7.3 queries NVML free VRAM natively on WDDM and relies on adaptive expert
    # swapping (especially critical for MXFP8's ~86% GPU / 14% RAM split).
    if not v073 and free_mib is not None:
        reserve_mib = 6656 if adapter is not None else 6144
        cache_slots = max(1, (int(free_mib) - reserve_mib) * 16 // 27)
        if cache_slots < 10240:
            args.extend(["--expert-cache", str(cache_slots), "--diag-fixed-experts"])

    if extra_tokens:
        args.extend(extra_tokens)

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if use_multi_gpu:
        env["CUDA_VISIBLE_DEVICES"] = f"{gpu_index},{second_gpu_index}"
    elif gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if os.name == "nt":
        if cuda_lib_dir is not None and cuda_lib_dir.is_dir():
            env["PATH"] = os.pathsep.join(filter(None, (str(cuda_lib_dir.resolve()), env.get("PATH"))))
    else:
        extra_libs = [str(cuda_lib_dir.resolve())] if (cuda_lib_dir is not None and cuda_lib_dir.is_dir()) else []
        ld_val = linux_ld_library_path(env.get("LD_LIBRARY_PATH"), *extra_libs)
        if ld_val:
            env["LD_LIBRARY_PATH"] = ld_val
    if py_root != root and (py_root / "vendor").is_dir():
        env["AI_STATION_BASALT_VENDOR"] = str((py_root / "vendor").resolve())
    else:
        env.pop("AI_STATION_BASALT_VENDOR", None)
    ram_min = spec["legacy_ram_min_gib"] if is_legacy_nvfp4_pack(resolved_pack) else spec["ram_min_gib"]
    env["AI_STATION_BASALT_RAM_MIN_GIB"] = f"{ram_min:.0f}"
    if muse_pack:
        env["AI_STATION_BASALT_SKIP_PLE"] = "1"
        env["AI_STATION_BASALT_DENSE"] = "1"
    elif glm5_pack or mistral5_pack:
        env["AI_STATION_BASALT_SKIP_PLE"] = "1"
        env.pop("AI_STATION_BASALT_DENSE", None)
    else:
        env.pop("AI_STATION_BASALT_SKIP_PLE", None)
        env.pop("AI_STATION_BASALT_DENSE", None)
    if glm5_pack:
        env["AI_STATION_BASALT_FREE_TOOLS"] = "1"
    else:
        env.pop("AI_STATION_BASALT_FREE_TOOLS", None)
    if v073_loop2:
        env["AI_STATION_BASALT_COMMIT_AWARE"] = "1"
    else:
        env.pop("AI_STATION_BASALT_COMMIT_AWARE", None)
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
