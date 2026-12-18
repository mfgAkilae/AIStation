"""Station-managed Basalt 0.8.0 runtime (NVFP4, MXFP8, ISTA GSQ-RCO, GLM5-Next, and unified Looped-Qwen4 v2.2)."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from . import runtime_store

from ..config import discover_sibling_assets, linux_ld_library_path
from . import basalt_ista
from .runtime_download import download_verified, replace_dir_with_retry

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
KEY_GLM_STEAM_NVFP4 = "glm-steam-320b-nvfp4"
KEY_GLM_STEAM_EXL3 = "glm-steam-320b-exl3"
KEY_GLM_STEAM_EXL3_HYBRID = "glm-steam-320b-exl3-hybrid"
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
GLM5_KEYS = (KEY_GLM_STEAM_NVFP4, KEY_GLM_STEAM_EXL3, KEY_GLM_STEAM_EXL3_HYBRID)
GLM5_EXL3_KEYS = (KEY_GLM_STEAM_EXL3, KEY_GLM_STEAM_EXL3_HYBRID)
GLM5_EXL3_HYBRID_KEYS = (KEY_GLM_STEAM_EXL3_HYBRID,)
KEYS = (
    KEY,
    KEY_NVIDIA_NVFP4,
    KEY_MXFP8,
    KEY_ISTA_IQ3,
    KEY_ISTA_IQ2,
    *CYBER_KEYS,
    *GLM5_KEYS,
)

ENGINE = "Basalt 0.8.0"
BUILD = "basalt-0.8.0-loop1"
LOCAL_PREFERRED_BUILDS: tuple[str, ...] = ("basalt-0.9.0-loop2", "basalt-0.9.0-loop1")
RELEASE = "https://github.com/mfgAkilae/AIStation/releases/download/runtime-basalt-0.8.0-loop1"
ARCHIVE_NAMES = {
    "windows": "basalt-0.8.0-loop1-windows-x64.zip",
    "linux": "basalt-0.8.0-loop1-linux-x64.tar.gz",
}
ARCHIVE_HASHES = {
    "windows": "e4a1523579d00bac456a80ead9355c69e5df0923fbd36357bcced7d4951b673e",
    "linux": "eb2a74bbaed5267229d269a0691a1981402d645e62364f3e717ae367dc127315",
}

# Pinned Basalt 0.6.2 sidecar: supplies the self-contained Windows Python 3.14 + pinned vendor/ dependencies
# shared zero-copy by Basalt 0.8.0-loop1 (identical pinned versions to Basalt 0.8.0 pyproject.toml).
LOOP_ENGINE = "Basalt 0.8.0 (Looped-Qwen4)"
LOOP_BUILD = BUILD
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

# Locally converted GLM-5.3-Flash / GLM-Steam-320B-A18B-v2 NVFP4 native Basalt 0.7.3 pack:
# Q5_K/Q6_K dense (~6.0 GiB VRAM) + calibrated NVFP4 routed experts (159.5 GiB in RAM + copies-only VRAM cache) + NVFP4 MTP.
GLM_STEAM_PACK = "GLM-Steam-320B-A18B-v2-NVFP4.basalt"
GLM_STEAM_DIR = "TheDrummer"
GLM_STEAM_EST_SIZE = 182_439_000_000
GLM_STEAM_EXL3_PACK = "GLM-Steam-320B-A18B-v2-EXL3-3.14bpw.basalt"
GLM_STEAM_EXL3_EST_SIZE = 126_722_253_595
GLM_STEAM_EXL3_HYBRID_PACK = "GLM-Steam-320B-A18B-v2-EXL3-hybrid-3.14-2.0.basalt"
GLM_STEAM_EXL3_HYBRID_SIZE = 99_127_928_019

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
}

MEMORY_MODES = ("auto", "ram", "ssd")
LOOP_MODES = ("off", "t2", "t3", "t3_cd")
KV_MODES = ("auto", "int8", "nvfp4")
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


def is_glm5_exl3(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in GLM5_EXL3_KEYS


def is_glm5_exl3_hybrid(model_id: str | None) -> bool:
    return str(model_id or "").strip().lower() in GLM5_EXL3_HYBRID_KEYS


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


def supports_glm5_exl3_peer(root: Path | None) -> bool:
    """True for Basalt 0.9.0-loop2+ (and 0.9.1+): EXL3 peer GPU offload and fixed GLM5 VRAM reserve."""
    if root is None:
        return False
    ver = _runtime_version(root)
    return ver[:3] > (0, 9, 0) or (ver[:3] == (0, 9, 0) and ver[3] >= 2)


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
    """Return True when the loop-capable Basalt 0.8.0-loop1 runtime is required."""
    mid = model_id or getattr(config, "model", "")
    if is_glm5(mid):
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
    managed: Path | None = None
    for key in (("basalt-loop",) if need_loop else ("basalt", "basalt-loop")):
        cand = runtime_store.selected(own_prefix, key)
        if cand and _has_core(cand) and find_py_env(own_prefix, cand):
            managed = cand
            break

    local: Path | None = None
    for build_name in (*LOCAL_PREFERRED_BUILDS, BUILD, "basalt-0.7.3-loop2"):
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

    if managed is None:
        return local
    if local is None:
        return managed
    m_ver = _runtime_version(managed)
    l_ver = _runtime_version(local)
    if l_ver[:3] > m_ver[:3]:
        return local
    if is_glm5(model_id) and l_ver[:3] == m_ver[:3] and l_ver[3] > m_ver[3]:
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


def install(prefix: Path, progress, cancelled, log, *, need_loop: bool = False) -> Path:
    found = find_runtime(prefix, need_loop=need_loop)
    if found is not None:
        return found

    # Ensure bundled Python + pinned vendor/ deps exist (zero-copy reused if already present).
    if find_py_env(prefix) is None:
        _install_py_env_runtime(prefix, progress, cancelled, log)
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
        label = engine_label_for(need_loop=need_loop)
        log(f"Downloading Basalt runtime for {plat} ({label})")
        download_verified(f"{RELEASE}/{archive_name}", archive, ARCHIVE_HASHES[plat], progress, cancelled)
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
    loop_mode = "off" if glm5_pack else getattr(config, "basalt_loop", "off")
    loop_profile = LOOP_PROFILES.get(loop_mode) or LOOP_PROFILES["off"]
    adapter = find_loop_adapter_path(config.resolved_models_dir(), loop_mode) if loop_mode != "off" else None
    v073 = is_v073_runtime(root)
    v073_loop2 = is_loop2_v073_runtime(root)
    glm5_loop2 = supports_glm5_exl3_peer(root)
    use_peer = (
        v073
        and (not glm5_exl3 or glm5_loop2)
        and second_gpu_index is not None
        and gpu_index is not None
        and second_gpu_index != gpu_index
    )

    max_slots = MAX_SLOTS if v073 else 4
    slots = 1 if glm5_pack else max(1, min(max_slots, int(config.slots)))
    kv_mode = effective_kv(config, slots, model_id=model_key, is_v073=v073)
    max_ctx = effective_context(config, model_id=model_key)
    default_reserve = 512 if (glm5_pack and glm5_loop2) else (spec["vram_reserve_mib"] if v073 else 1024)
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
    if use_peer:
        args.extend(["--gpu", "0,1", "--gpu-mode", "peer", "--peer-reserve-mib", "768"])
    else:
        args.extend(["--gpu", "0"])
    if not glm5_pack:
        args.extend(["--max-running", str(slots)])
    args.extend(["--max-context", str(max_ctx)])

    if glm5_pack:
        # Basalt 0.7.3-loop2+ runs the CUDA-pinned blk.45 MTP drafter with copies-only VRAM caching,
        # mtp_cache_latents, and 0.80 cumulative confidence cutoff (--spec 3: 19.2 conv / 20.6 prose tok/s exact Top-8).
        can_spec = v073_loop2 and runtime_supports_flag_for_model(root, "spec", "glm5next")
        glm5_spec = "3" if (can_spec and getattr(config, "spec_enabled", True)) else "0"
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
    if v073_loop2 and not glm5_pack:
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
    if use_peer:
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
    if glm5_pack:
        env["AI_STATION_BASALT_SKIP_PLE"] = "1"
    else:
        env.pop("AI_STATION_BASALT_SKIP_PLE", None)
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
