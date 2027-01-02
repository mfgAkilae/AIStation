"""Hardware discovery (NVIDIA, AMD/Intel WDDM, Linux sysfs, Host RAM) and ideal-model recommender."""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from . import catalog, cooling, vram, wddm
from .config import is_blackwell, is_rx9070_16gb, resolve_backend
from .engines import strata as strata_engine
from .gguf_meta import LocalLibrary

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MIN_SUPPORTED_GPU_MIB = 7_500

_VIRTUAL_RE = re.compile(
    r"basic display|virtual|parsec|remote display|citrix|vmware|iddsample|spacedesk|usb\s+display|luminon",
    re.I,
)
_INTEGRATED_RE = re.compile(
    r"radeon\(tm\)\s+graphics|amd\s+radeon\s+graphics$|vega\s+[3689]\b|vega\s+1[01]\b|"
    r"uhd\s+graphics|hd\s+graphics|iris\s+(xe|plus|pro)|intel\(r\)\s+graphics|microsoft\s+basic",
    re.I,
)
_DISCRETE_RE = re.compile(
    r"nvidia|geforce|rtx|gtx|quadro|tesla|titan|a100|h100|h200|l40|b200|"
    r"radeon\s+(rx|pro|vii|instinct|vega\s+(56|64)|fury|r9|hd\s+[789])|"
    r"intel\(r\)\s+arc\s+[ab]\d|arc\s+[ab]\d",
    re.I,
)
_AMD_PCI_IDS = {
    "0x73a5": "AMD Radeon RX 6950 XT",
    "0x73af": "AMD Radeon RX 6900 XT",
    "0x73bf": "AMD Radeon RX 6800 XT",
    "0x73df": "AMD Radeon RX 6700 XT",
    "0x73ef": "AMD Radeon RX 6650 XT",
    "0x73ff": "AMD Radeon RX 6600 XT",
    "0x7448": "AMD Radeon PRO W7900",
    "0x744c": "AMD Radeon RX 7900 XT/XTX",
    "0x747e": "AMD Radeon RX 7800 XT",
    "0x7480": "AMD Radeon RX 7600",
    "0x7550": "AMD Radeon RX 9070 XT",
    "0x7551": "AMD Radeon AI PRO R9700",
    "0x7590": "AMD Radeon RX 9060 XT",
    "0x1586": "AMD Radeon 8060S (Strix Halo)",
}

_WIN_GPU_QUERY = r"""
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);
$ErrorActionPreference = 'SilentlyContinue'
$adapters = @()
$regBase = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$regItems = Get-ChildItem -Path $regBase | Where-Object { $_.PSChildName -match '^\d{4}$' }
$regByDesc = @{}
foreach ($item in $regItems) {
  $p = Get-ItemProperty -Path $item.PSPath
  $desc = $p.DriverDesc
  $qw = $p.'HardwareInformation.qwMemorySize'
  if ($desc -and $qw) {
    $bytes = if ($qw -is [byte[]]) { [BitConverter]::ToUInt64($qw, 0) } else { [uint64]$qw }
    if ($bytes -gt 0) { $regByDesc[$desc] = [math]::Round($bytes / 1MB) }
  }
}

$memCounters = @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory)
$engCounters = @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine)

$memByLuid = @{}
foreach ($m in $memCounters) {
  if ($m.Name -match '(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)') {
    $luid = $Matches[1].ToLower()
    $used = [math]::Round(($m.DedicatedUsage) / 1MB)
    $shared = [math]::Round(($m.SharedUsage) / 1MB)
    if (-not $memByLuid.ContainsKey($luid) -or $used -gt $memByLuid[$luid].used) {
      $memByLuid[$luid] = @{ used = $used; shared = $shared }
    }
  }
}

$utilByLuid = @{}
foreach ($e in $engCounters) {
  if ($e.Name -match '(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)' -and $e.Name -match 'engtype_(3D|Compute|Copy)') {
    $luid = $Matches[1].ToLower()
    $v = [double]$e.UtilizationPercentage
    if (-not $utilByLuid.ContainsKey($luid) -or $v -gt $utilByLuid[$luid]) {
      $utilByLuid[$luid] = $v
    }
  }
}

$controllers = @(Get-CimInstance -ClassName Win32_VideoController | Where-Object { $_.Name -notmatch 'Virtual|Basic Display|Parsec|Remote Display|Citrix|VMware|IddSample' })
$luids = @($memByLuid.Keys | Sort-Object { -$memByLuid[$_].used })
$idx = 0
foreach ($vc in $controllers) {
  $total = if ($regByDesc.ContainsKey($vc.Name)) { $regByDesc[$vc.Name] } elseif ($vc.AdapterRAM) { [math]::Round([uint64]$vc.AdapterRAM / 1MB) } else { 0 }
  $adapters += [pscustomobject]@{
    index = $idx
    name = $vc.Name
    mem_total = $total
    driver = $vc.DriverVersion
  }
  $idx++
}

$counterRows = foreach ($k in $luids) {
  [pscustomobject]@{
    luid = $k
    mem_used = $memByLuid[$k].used
    mem_shared = $memByLuid[$k].shared
    util = if ($utilByLuid.ContainsKey($k)) { [math]::Round($utilByLuid[$k], 1) } else { 0.0 }
  }
}

[pscustomobject]@{
  adapters = @($adapters)
  counters = @($counterRows)
} | ConvertTo-Json -Depth 4 -Compress
"""

_PROCESS_QUERY = r"""
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);
$ErrorActionPreference = 'SilentlyContinue'
$rows = Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
  Where-Object { $_.DedicatedUsage -gt 150MB } | Sort-Object DedicatedUsage -Descending | Select-Object -First 8
$out = foreach ($row in $rows) {
  $id = if ($row.Name -match 'pid_(\d+)_') { [int]$Matches[1] } else { 0 }
  $proc = if ($id) { Get-Process -Id $id -ErrorAction SilentlyContinue } else { $null }
  [pscustomobject]@{ pid = $id; name = $(if ($proc) { $proc.ProcessName } else { 'unknown' }); mib = [math]::Round($row.DedicatedUsage / 1MB) }
}
ConvertTo-Json -Compress -InputObject @($out)
"""

_NV_FIELDS = (
    "index", "name", "utilization.gpu", "memory.used", "memory.total",
    "memory.free", "power.draw", "power.limit", "temperature.gpu", "fan.speed",
    "clocks.gr", "clocks.mem", "pcie.link.gen.current", "pcie.link.width.current",
    "pci.sub_device_id",
)

# nvidia-smi reports the subsystem device followed by the subsystem vendor.
_RTX_5090_BOARDS = {
    "176119DA": "ZOTAC GAMING SOLID OC",
    "89EE1043": "ASUS TUF Gaming OC",
    "89EF1043": "ASUS TUF Gaming",
    "89E31043": "ASUS ROG Astral OC",
    "89E41043": "ASUS ROG Astral",
}


# =============================================================================
# HOST MEMORY & CPU DETECTION (stdlib-only)
# =============================================================================

def host_memory_gib() -> tuple[float, float]:
    """Return (total_ram_gib, available_ram_gib) on Windows or Linux using only stdlib."""
    if os.name == "nt":
        class _MemStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        try:
            st = _MemStatusEx()
            st.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                gib = float(1024 ** 3)
                return round(st.ullTotalPhys / gib, 1), round(st.ullAvailPhys / gib, 1)
        except Exception:
            return 0.0, 0.0
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1])  # KiB
        total_kib = info.get("MemTotal", 0)
        avail_kib = info.get("MemAvailable", info.get("MemFree", 0))
        if total_kib > 0:
            return round(total_kib / (1024.0 * 1024.0), 1), round(avail_kib / (1024.0 * 1024.0), 1)
    except OSError:
        pass
    return 0.0, 0.0


def host_profile() -> dict:
    total_ram, avail_ram = host_memory_gib()
    return {
        "ram_total_gib": total_ram,
        "ram_avail_gib": avail_ram,
        "cpu_cores": os.cpu_count() or 1,
        "platform": "windows" if os.name == "nt" else "linux",
    }


# =============================================================================
# HARDWARE-IDEAL MODEL RECOMMENDER
# =============================================================================

def recommend_for_hardware(
    card: dict | None,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    library: LocalLibrary | None = None,
) -> dict:
    """Choose the single ideal default model + per-family best picks for this exact machine."""
    mem_total = float(card.get("mem_total") or 0.0) if card else 0.0
    blackwell = is_blackwell(card)
    nvidia = bool(card and (card.get("vendor") == "nvidia" or "nvidia" in (card.get("name") or "").lower()))
    strata_ok = strata_engine.select_engine_package(card) is not None
    tier = vram.gpu_vram_tier(mem_total if mem_total > 0 else None)
    gpu_name = short_name(card) if card else "Unknown GPU"
    ram_text = f"{host_ram_gib:.0f} GiB RAM" if host_ram_gib > 0 else "RAM unknown"
    vram_text = f"{mem_total / 1024.0:.0f} GiB VRAM" if mem_total > 0 else "VRAM unknown"

    # Prefer Artemis v1.2 for Gemma 4 32 GB pick if already present locally
    gemma_32g_pick = "gemma4-31b-q4xl-32g"
    if library is not None:
        art_t = catalog.GEMMA_ARTIFACTS["target_artemis_v12_q5_k_s"]
        art_d = catalog.GEMMA_ARTIFACTS["mtp_artemis_v12_q8"]
        if (
            library.find_file_match(art_t["local"], art_t["bytes"]) is not None
            and library.find_file_match(art_d["local"], art_d["bytes"]) is not None
        ):
            gemma_32g_pick = "artemis-v1.2-q5ks-32g"

    recommended_preset = "qwen4_balanced"

    if mem_total >= 28_000 and blackwell:
        if host_ram_gib <= 0 or host_ram_gib >= 32.0:
            model_id = "qwen4-basalt"
            recommended_preset = "qwen4_fast"
            placement = "RAM-cached" if (host_ram_gib <= 0 or host_ram_gib >= 48.0) else "SSD-streamed"
            headline = f"Ideal for {gpu_name} ({vram_text}, {ram_text})"
            reason = (
                f"32 GB Blackwell GPU + {ram_text}: Qwen4 35B A3B on native Basalt NVFP4 ({placement}) "
                "delivers peak tensor-core NVFP4 speed with DFlash-2, full 1M elastic context, and batched multi-slot serving. "
                "Basalt 8-bit MXFP8 (Max Precision), Qwen3.8 27B (500+ tok/s), and Inkling 2 Mini NVFP4 are 1 click away."
            )
        else:
            model_id = "qwen38-gittensor"
            recommended_preset = "qwen4_precision"
            headline = f"Ideal for {gpu_name} ({vram_text}, {ram_text})"
            reason = (
                f"32 GB Blackwell GPU with {ram_text} (< 32 GiB): Qwen3.8 27B on native q27 NVFP4 + DSpine "
                "fits 100% in VRAM at 500+ tok/s with full 262K context, alongside Qwen4 ISTA IQ3_XXS (100% VRAM 1M)."
            )
        family_picks = {
            "qwen4": "qwen4-basalt" if (host_ram_gib <= 0 or host_ram_gib >= 32.0) else "qwen4-ista-iq3xxs",
            "mistral5": "mistral5-nano-basalt" if (host_ram_gib <= 0 or host_ram_gib >= 56.0) else "mistral5-nano-fast-iq2",
            "muse": "muse-glimmer-basalt",
            "glm5": (
                "glm-5.3-flash-nvfp4"
                if (host_ram_gib <= 0 or host_ram_gib >= 180.0)
                else (
                    "glm-steam-320b-exl3"
                    if host_ram_gib >= 120.0
                    else ("glm-steam-320b-exl3-hybrid" if host_ram_gib >= 96.0 else None)
                )
            ),
            "qwen38": "qwen38-gittensor",
            "inkling": "nvfp4-dflash2-32g",
            "gemma4": gemma_32g_pick,
        }
    elif mem_total >= 28_000:
        if not nvidia and strata_ok and (host_ram_gib <= 0 or host_ram_gib >= 48.0):
            model_id = "qwen4-strata-ultra"
            recommended_preset = "qwen4_precision"
            reason = (
                f"32 GB AMD GPU ({ram_text}): Qwen4 35B A3B Strata Ultra (97.6% BF16 match) runs via native AMD HIP "
                "with MTP drafting and optional Loop T=2. Qwen4 ISTA IQ3_XXS (100% VRAM 1M) and Inkling 2 Mini are also 1 click away."
            )
        else:
            model_id = "qwen4-ista-iq3xxs"
            recommended_preset = "qwen4_precision"
            reason = (
                "32 GB GPU: Qwen4 35B A3B ISTA GSQ-RCO IQ3_XXS fits 40/40 layers 100% in VRAM with near-BF16 accuracy, "
                "1M context, Q8_0 KV, and embedded MTP. Inkling 2 Mini Q4_K_XL is 1 click away; Gemma 4 31B for chat & prose."
            )
        headline = f"Ideal for {gpu_name} ({vram_text}, {ram_text})"
        family_picks = {
            "qwen4": model_id,
            "mistral5": "mistral5-nano-fast-gsq-iq3" if (host_ram_gib <= 0 or host_ram_gib >= 48.0) else "mistral5-nano-fast-iq2",
            "muse": "muse-glimmer-official-q4",
            "qwen38": None,
            "inkling": "q4xl-dflash2-32g",
            "gemma4": gemma_32g_pick,
        }
    elif mem_total >= 22_000:
        if not nvidia and strata_ok and (host_ram_gib <= 0 or host_ram_gib >= 48.0):
            model_id = "qwen4-strata-balanced"
            recommended_preset = "qwen4_balanced"
            reason = (
                f"24 GB AMD GPU ({ram_text}): Qwen4 35B A3B Strata Balanced (96.8% BF16 match) via native AMD HIP + MTP "
                "and optional Loop T=2. Qwen4 ISTA IQ3_XXS (near-BF16) and Inkling 2 Mini IQ4_XS are also 1 click away."
            )
        else:
            model_id = "qwen4-ista-iq3xxs"
            recommended_preset = "qwen4_balanced"
            reason = (
                "24 GB GPU: Qwen4 35B A3B ISTA GSQ-RCO IQ3_XXS (14.0 GB GPU, near-BF16) fits ~95–100% in VRAM with "
                "Q8_0 PLE (0 GiB VRAM) and embedded MTP. Inkling 2 Mini IQ4_XS (262K) is 1 click away; Gemma 4 26B for chat & prose."
            )
        headline = f"Ideal for {gpu_name} ({vram_text}, {ram_text})"
        family_picks = {
            "qwen4": model_id,
            "mistral5": (
                "mistral5-nano-basalt"
                if (blackwell and (host_ram_gib <= 0 or host_ram_gib >= 56.0))
                else ("mistral5-nano-fast-gsq-iq3" if (host_ram_gib <= 0 or host_ram_gib >= 48.0) else "mistral5-nano-fast-iq2")
            ),
            "muse": "muse-glimmer-official-q4",
            "qwen38": None,
            "inkling": "iq4xs-dflash2-24g",
            "gemma4": "gemma4-26b-a4b-q4xl-24g",
        }
    elif mem_total >= 14_500:
        headline = f"Ideal for {gpu_name} ({vram_text}, {ram_text})"
        if not nvidia and strata_ok and is_rx9070_16gb(card):
            model_id = "qwen4-strata-compact"
            recommended_preset = "qwen4_fast"
            reason = (
                f"16 GB RDNA 4 GPU ({gpu_name}): Qwen4 35B A3B via native AMD HIP Strata Compact with WMMA INT8/GDN "
                "prompt kernels and RX 9070-calibrated VRAM headroom (1280 MiB Windows WDDM / 1024 MiB Linux MTP floor). "
                "Switch to ISTA GSQ-RCO IQ2_S/IQ3_XXS (Vulkan + DFlash-2) for higher Qwen4 accuracy, "
                "Inkling 2 Mini (100% VRAM coding), or Gemma 4 12B Q8_0 for chat & prose."
            )
        elif not nvidia and strata_ok:
            model_id = "qwen4-strata-compact"
            recommended_preset = "qwen4_fast"
            reason = (
                f"16 GB AMD GPU ({gpu_name}): Qwen4 35B A3B via native AMD HIP Strata Compact fits 100% in VRAM "
                "(128K Speed / 256K Balanced + MTP + optional Loop T=2). Switch to ISTA GSQ-RCO IQ2_S/IQ3_XXS for peak Qwen4 accuracy "
                "or Inkling 2 Mini UD-IQ3_XXS (100% VRAM coding); Gemma 4 12B Q8_0 for chat & prose."
            )
        elif nvidia:
            model_id = "qwen4-ista-iq3xxs"
            recommended_preset = "qwen4_balanced"
            reason = (
                "16 GB NVIDIA GPU: Qwen4 35B A3B ISTA GSQ-RCO IQ3_XXS (14.0 GB GPU, near-BF16) on CUDA 13.5 + Dec 7 MTP "
                "and Q8_0 PLE (0 GiB VRAM). Qwen4 Strata Compact (100% VRAM + Loop) and Inkling 2 Mini UD-IQ3_XXS are 1 click away."
            )
        else:
            model_id = "qwen4-ista-iq2s"
            recommended_preset = "qwen4_balanced"
            reason = (
                "16 GB GPU: Qwen4 35B A3B ISTA GSQ-RCO IQ2_S (11.9 GB GPU) via Vulkan + Q8_0 PLE and embedded MTP. "
                "Inkling 2 Mini UD-IQ3_XXS (100% VRAM coding) is also 1 click away."
            )
        family_picks = {
            "qwen4": model_id,
            "mistral5": "mistral5-nano-basalt" if (blackwell and (host_ram_gib <= 0 or host_ram_gib >= 56.0)) else "mistral5-nano-fast-iq2",
            "muse": "muse-glimmer-basalt" if blackwell else "muse-glimmer-fast-iq3",
            "qwen38": None,
            "inkling": "iq3-dflash2",
            "gemma4": "gemma4-12b-q8-16g",
        }
    elif mem_total >= 10_500:
        headline = f"Ideal for {gpu_name} ({vram_text}, {ram_text})"
        if not nvidia and strata_ok and (host_ram_gib <= 0 or host_ram_gib >= 24.0):
            model_id = "qwen4-strata-compact"
            recommended_preset = "qwen4_fast"
            reason = (
                "12 GB AMD GPU: Qwen4 35B A3B Strata Compact via native AMD HIP + dynamic GPU expert cache + MTP. "
                "Qwen4 ISTA IQ2_S (Vulkan) and Inkling 2 Mini UD-Q2_K_XL are 1 click away; Gemma 4 12B for chat & prose."
            )
        else:
            model_id = "qwen4-ista-iq2s"
            recommended_preset = "qwen4_balanced"
            if nvidia:
                reason = (
                    f"12 GB NVIDIA GPU ({gpu_name}): Qwen4 35B A3B ISTA GSQ-RCO IQ2_S on calibrated CUDA 13.5 keeps "
                    "~60–72% of experts in VRAM with 128K context, Q8_0 PLE (0 GiB VRAM), and zero-VRAM n-gram "
                    "(faster than MTP on 12 GB). Strata Compact (Loop T=2) and Inkling 2 Mini 12 GB profiles "
                    "(100% Loop Core on GPU) are 1 click away."
                )
            else:
                reason = (
                    "12 GB GPU: Qwen4 35B A3B ISTA GSQ-RCO IQ2_S (11.9 GB GPU) keeps ~70–80% of experts on-GPU with dynamic CPU MoE, "
                    "Q8_0 PLE (0 GiB VRAM), and fast drafting. Inkling 2 Mini UD-Q2_K_XL is 1 click away; Gemma 4 12B for chat & prose."
                )
        family_picks = {
            "qwen4": model_id,
            "mistral5": "mistral5-nano-fast-iq2" if (host_ram_gib <= 0 or host_ram_gib >= 32.0) else None,
            "muse": "muse-glimmer-fast-iq2",
            "qwen38": None,
            "inkling": "q2xl-dflash2-12g",
            "gemma4": "gemma4-12b-q4xl-12g",
        }
    else:
        headline = f"Ideal for {gpu_name} ({vram_text}, {ram_text})"
        if host_ram_gib <= 0 or host_ram_gib >= 24.0:
            model_id = "qwen4-ista-iq2s"
            recommended_preset = "qwen4_balanced"
            reason = (
                "8–10 GB GPU: Qwen4 35B A3B ISTA GSQ-RCO IQ2_S runs 256K context via dynamic --n-cpu-moe with "
                "0-VRAM Q8_0 PLE and embedded MTP. Gemma 4 E4B Q8_0 (~4.8 GiB VRAM) is available for lightweight chat & prose."
            )
        else:
            model_id = "gemma4-e4b-q8-12g"
            recommended_preset = "qwen4_balanced"
            reason = (
                "8–10 GB GPU (< 24 GiB RAM): Gemma 4 E4B Q8_0 + MTP Q8 uses only ~4.8 GiB VRAM for lightweight chat & prose. "
                "Qwen4 ISTA GSQ-RCO IQ2_S is also available via dynamic CPU MoE."
            )
        family_picks = {
            "qwen4": "qwen4-ista-iq2s",
            "mistral5": None,
            "muse": None,
            "qwen38": None,
            "inkling": None,
            "gemma4": "gemma4-e4b-q8-12g",
        }

    spec = catalog.get_model(model_id, library) or {}
    return {
        "model_id": model_id,
        "model_title": spec.get("title", model_id),
        "model_short": spec.get("short", model_id),
        "family": spec.get("family", ""),
        "tier": tier,
        "blackwell": blackwell,
        "headline": headline,
        "reason": reason,
        "family_picks": family_picks,
        "recommended_preset": recommended_preset,
        "gpu_summary": f"{gpu_name} · {vram_text}",
        "ram_summary": ram_text,
        "avail_ram_gib": avail_ram_gib,
    }


# =============================================================================
# GPU DISCOVERY & LIVE MONITOR
# =============================================================================

def _number(text) -> float | None:
    try:
        return float(text)
    except (ValueError, TypeError):
        return None


def parse_nvidia_line(line: str) -> dict | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 10:
        return None
    index = _number(parts[0])
    if index is None:
        return None
    row: dict = {
        "index": int(index),
        "name": parts[1],
        "vendor": "nvidia",
        "util": _number(parts[2]),
        "mem_used": _number(parts[3]),
        "mem_total": _number(parts[4]),
        "mem_free": _number(parts[5]),
        "power": _number(parts[6]),
        "power_limit": _number(parts[7]),
        "temp": _number(parts[8]),
        "fan": _number(parts[9]),
        "source": "nvidia-smi",
    }
    if len(parts) >= 12:
        sm = _number(parts[10])
        mc = _number(parts[11])
        if sm is not None:
            row["sm_clock"] = int(round(sm))
        if mc is not None:
            row["mem_clock"] = int(round(mc))
    if len(parts) >= 14:
        pg = _number(parts[12])
        pw = _number(parts[13])
        if pg is not None:
            row["pcie_gen"] = int(round(pg))
        if pw is not None:
            row["pcie_width"] = int(round(pw))
    if len(parts) >= 15 and re.search(r"\bRTX\s*5090\b", row["name"], re.I):
        board = _RTX_5090_BOARDS.get(parts[14].upper().removeprefix("0X"))
        if board:
            row["board"] = board
    return row


def _nvidia_smi_exe() -> str:
    if os.name == "nt":
        return "nvidia-smi"
    import shutil
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for cand in ("/run/current-system/sw/bin/nvidia-smi", "/run/opengl-driver/bin/nvidia-smi", "/usr/bin/nvidia-smi"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return "nvidia-smi"


def _query_nvidia(timeout: float = 5.0, *, with_uuid: bool = False) -> list[dict]:
    fields = (*_NV_FIELDS, "display_active")
    if with_uuid:
        fields = (*fields, "uuid")
    while True:
        try:
            result = subprocess.run(
                [_nvidia_smi_exe(), f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        if result.returncode == 0:
            rows = []
            for line in result.stdout.splitlines():
                data, _, uuid = line.rpartition(",") if with_uuid else (line, "", "")
                display = None
                if "display_active" in fields:
                    sample, sep, status = data.rpartition(",")
                    if sep and data.count(",") >= len(fields) - int(with_uuid) - 1:
                        data = sample
                        display = {"enabled": True, "disabled": False}.get(status.strip().lower())
                row = parse_nvidia_line(data)
                if row:
                    row["display_active"] = display
                    if with_uuid:
                        row["uuid"] = uuid.strip()
                    rows.append(row)
            return rows
        # Driver support for optional telemetry varies. Keep UUID last for pool queries.
        error = result.stdout + result.stderr
        rejected = next((f for f in ("pci.sub_device_id", "display_active") if f in fields and f in error), None)
        if not rejected:
            return []
        fields = tuple(f for f in fields if f != rejected)


def _guess_vendor(name: str) -> str:
    low = name.lower()
    if any(t in low for t in ("nvidia", "geforce", "rtx", "gtx", "quadro")):
        return "nvidia"
    if "amd" in low or "radeon" in low:
        return "amd"
    if "intel" in low or "arc" in low:
        return "intel"
    return "unknown"


def is_virtual(row: dict) -> bool:
    return bool(_VIRTUAL_RE.search(row.get("name") or ""))


def is_discrete(row: dict) -> bool:
    name = (row.get("name") or "").strip()
    if not name or is_virtual(row):
        return False
    if _INTEGRATED_RE.search(name):
        return False
    if row.get("vendor") == "nvidia":
        return True
    if _DISCRETE_RE.search(name):
        return True
    return (row.get("mem_total") or 0) >= MIN_SUPPORTED_GPU_MIB and row.get("vendor") != "unknown"


def second_card(rows: list[dict], primary: dict | None, min_free_mib: float = vram.MIN_SECOND_GPU_FREE_MIB) -> dict | None:
    if not primary or primary.get("vendor") != "nvidia":
        return None
    others = [
        row for row in rows
        if row.get("vendor") == "nvidia"
        and row.get("index") != primary.get("index")
        and (row.get("mem_free") or 0) >= min_free_mib
    ]
    return max(others, key=lambda row: row.get("mem_free") or 0, default=None)


def gpu_key(row: dict) -> str:
    return f"{row.get('index')}|{row.get('name')}"


def free_without_model(rows: list[dict], free_before: dict[str, float]) -> list[dict]:
    return [
        dict(row, mem_free=max(float(row.get("mem_free") or 0.0), free_before.get(gpu_key(row), 0.0)))
        if row.get("mem_free") is not None else row
        for row in rows
    ]


def short_name(card: dict | None) -> str:
    if not card or not card.get("name"):
        return "GPU"
    return (
        card["name"]
        .replace("NVIDIA GeForce ", "")
        .replace("AMD Radeon ", "Radeon ")
        .strip()
    )


def parse_windows_payload(payload: dict) -> list[dict]:
    adapters = payload.get("adapters") or []
    counters = payload.get("counters") or []
    if isinstance(adapters, dict):
        adapters = [adapters]
    if isinstance(counters, dict):
        counters = [counters]
    used_counters = list(counters)
    rows: list[dict] = []
    for idx, adapter in enumerate(adapters):
        if not isinstance(adapter, dict) or not adapter.get("name"):
            continue
        name = str(adapter["name"])
        if _VIRTUAL_RE.search(name):
            continue
        mem_total = _number(adapter.get("mem_total")) or 0.0
        chosen = None
        for c in used_counters:
            used = _number(c.get("mem_used")) or 0.0
            if mem_total <= 0 or used <= mem_total * 1.05:
                chosen = c
                break
        if chosen is not None:
            used_counters.remove(chosen)
        mem_used = _number(chosen.get("mem_used")) if chosen else None
        mem_free = max(0.0, mem_total - mem_used) if (mem_total > 0 and mem_used is not None) else None
        rows.append({
            "index": int(adapter.get("index", idx)),
            "name": name,
            "vendor": _guess_vendor(name),
            "util": _number(chosen.get("util")) if chosen else None,
            "mem_used": mem_used,
            "mem_total": mem_total if mem_total > 0 else None,
            "mem_free": mem_free,
            "mem_shared": _number(chosen.get("mem_shared")) if chosen else None,
            "power": None, "power_limit": None, "temp": None, "fan": None,
            "driver": adapter.get("driver"),
            "source": "windows-wddm",
        })
    return rows


def _query_wddm() -> list[dict]:
    """In-process sample (DXGI + PDH + D3DKMT + AMD ADL): milliseconds, no child process."""
    rows = [row for row in wddm.sample() if not _VIRTUAL_RE.search(row.get("name") or "")]
    for row in rows:
        # On an APU the ASIC sensor is the whole SoC package; the graphics rail is the GPU's own draw.
        gfx_power = row.pop("power_gfx", None)
        gfx_limit = row.pop("power_limit_gfx", None)
        if gfx_power is not None and (row.get("power") is None or _INTEGRATED_RE.search(row["name"])):
            row["power"] = gfx_power
            row["power_limit"] = gfx_limit
    return rows


def _query_windows(timeout: float = 12.0) -> list[dict]:
    try:
        rows = _query_wddm()
        # The planner sizes the model from mem_total/mem_free: fall back to PowerShell only if PDH
        # returned no dedicated-usage reading for *any* sized adapter. An idle secondary/integrated GPU
        # (e.g. an AM5 Ryzen iGPU with no monitor attached) often has no PDH instance while the discrete
        # Radeon/NVIDIA card has full telemetry; treat that idle adapter as 0 MiB used instead of
        # discarding the discrete card's DXGI budget, ADL power/temp/clocks, and utilization.
        sized = [row for row in rows if row.get("mem_total")]
        if sized and any(row.get("mem_free") is not None for row in sized):
            for row in sized:
                if row.get("mem_free") is None:
                    row["memory_estimated"] = True
                    row["mem_used"] = 0.0
                    row["mem_free"] = float(row["mem_total"])
            return rows
    except Exception:
        pass  # counters or DXGI unavailable (Server Core, RDP session, old driver): fall back to PowerShell/WMI
    return _query_windows_powershell(timeout)


def _query_windows_powershell(timeout: float = 12.0) -> list[dict]:
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _WIN_GPU_QUERY],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, creationflags=NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"powershell exit {result.returncode}")
    text = result.stdout.strip()
    return parse_windows_payload(json.loads(text)) if text else []


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def query_linux_sysfs(drm_root: Path = Path("/sys/class/drm")) -> list[dict]:
    if not drm_root.is_dir():
        return []
    rows: list[dict] = []
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        vram_total = _number(_read_text(dev / "mem_info_vram_total"))
        vram_used = _number(_read_text(dev / "mem_info_vram_used"))
        if vram_total is None or vram_used is None:
            continue
        vendor_id = (_read_text(dev / "vendor") or "").lower()
        device_id = (_read_text(dev / "device") or "").lower()
        pci_bus = ""
        uevent = _read_text(dev / "uevent") or ""
        for uline in uevent.splitlines():
            if uline.startswith("PCI_SLOT_NAME="):
                pci_bus = uline.split("=", 1)[1].strip()
            elif not device_id and uline.startswith("PCI_ID=") and ":" in uline:
                _, _, dev_hex = uline.split("=", 1)[1].partition(":")
                dev_hex = dev_hex.strip().lower()
                if dev_hex:
                    device_id = f"0x{dev_hex}"
        product = _read_text(dev / "product_name")
        if not product:
            product = _AMD_PCI_IDS.get(device_id) or f"AMD GPU ({device_id or card.name})"
            if vendor_id != "0x1002":
                product = f"GPU {card.name} ({vendor_id}:{device_id})"
        mem_total = round(vram_total / (1024 * 1024), 1)
        mem_used = round(vram_used / (1024 * 1024), 1)
        util = _number(_read_text(dev / "gpu_busy_percent"))
        temp = power = power_limit = fan_rpm = coolant = None
        hwmon_dir = dev / "hwmon"
        if hwmon_dir.is_dir():
            for hm in sorted(hwmon_dir.glob("hwmon*")):
                water = cooling.hwmon_water(hm)
                if water:
                    coolant = water[0][1]
                speeds = [_number(_read_text(path)) for path in hm.glob("fan*_input")]
                fan_rpm = max((v for v in speeds if v is not None and 0 <= v < 20_000), default=fan_rpm)
                t_val = _number(_read_text(hm / "temp1_input"))
                if t_val is not None and temp is None:
                    temp = round(t_val / 1000.0, 1)
                p_val = _number(_read_text(hm / "power1_average"))
                if p_val is None:
                    p_val = _number(_read_text(hm / "power1_input"))
                if p_val is not None and power is None:
                    power = round(p_val / 1_000_000.0, 1)
                pl_val = _number(_read_text(hm / "power1_cap"))
                if pl_val is not None and power_limit is None:
                    power_limit = round(pl_val / 1_000_000.0, 1)
        idx = int(card.name.replace("card", "")) if card.name.replace("card", "").isdigit() else len(rows)
        connectors = [_read_text(path) for path in drm_root.glob(f"{card.name}-*/enabled")]
        rows.append({
            "index": idx,
            "name": product,
            "display_active": any(state == "enabled" for state in connectors) if any(connectors) else None,
            "vendor": "amd" if vendor_id == "0x1002" else _guess_vendor(product),
            "pci_bus": pci_bus,
            "pci_device_id": device_id,
            "util": util,
            "mem_used": mem_used,
            "mem_total": mem_total,
            "mem_free": round(max(0.0, mem_total - mem_used), 1),
            "power": power, "power_limit": power_limit, "temp": temp, "fan": None,
            "fan_rpm": fan_rpm, "device_coolant": coolant,
            "source": "amdgpu-sysfs",
        })
    return rows


def _merge_gpu_rows(nv_rows: list[dict], win_rows: list[dict]) -> list[dict]:
    merged: list[dict] = [dict(row) for row in nv_rows]
    nv_names = {r["name"].lower() for r in nv_rows}
    # The driver can report an inactive display while Windows still owns a
    # desktop output. Match by name because DXGI and CUDA indices can differ.
    for gpu in merged:
        matches = [r for r in win_rows if r["name"].lower() == gpu["name"].lower()]
        if matches:
            attached = any(r.get("display_active") for r in matches)
            gpu["desktop_attached"] = attached
            if attached or (gpu.get("display_active") is None and
                            all(r.get("display_active") is False for r in matches)):
                gpu["display_active"] = attached
            budgets = [row["mem_budget"] for row in matches if (row.get("mem_budget") or 0) > 0]
            if budgets:
                # Identically named adapters can have different budgets and no shared index.
                gpu["mem_budget"] = min(budgets)
    next_idx = max((r["index"] for r in nv_rows), default=-1) + 1
    for row in win_rows:
        if row["name"].lower() in nv_names or (row.get("vendor") == "nvidia" and nv_rows):
            continue
        item = dict(row)
        item["index"] = next_idx
        next_idx += 1
        merged.append(item)
    return merged


def query_once(match: str = "", timeout: float = 12.0, include_all: bool = False) -> list[dict]:
    if os.name == "nt":
        nv_rows = _query_nvidia(timeout=min(timeout, 5.0))
        if not include_all and match and any(match.lower() in r["name"].lower() for r in nv_rows):
            return nv_rows
        if not include_all and nv_rows and not match:
            return nv_rows
        try:
            win_rows = _query_windows(timeout=timeout)
        except Exception:
            win_rows = []
        return _merge_gpu_rows(nv_rows, win_rows)
    return _merge_gpu_rows(_query_nvidia(timeout=min(timeout, 5.0)), query_linux_sysfs())


POOL_VENDORS = ("nvidia", "amd", "intel")


def pool_gpus() -> list[dict]:
    """Use dashboard indices, including on mixed hosts where DRM and CUDA both start at zero."""
    nv = _query_nvidia(with_uuid=True)
    try:
        other = _query_windows() if os.name == "nt" else query_linux_sysfs()
    except (OSError, ValueError, subprocess.TimeoutExpired):
        other = []
    rows = _merge_gpu_rows(nv, other)
    return [r for r in rows if r.get("vendor") in POOL_VENDORS
            and (r.get("vendor") != "nvidia" or r.get("uuid"))]


def annotate_gpus(
    rows: list[dict],
    requested_backend: str = "auto",
    *,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    library: LocalLibrary | None = None,
) -> list[dict]:
    out: list[dict] = []
    for raw in rows:
        if is_virtual(raw):
            continue
        row = dict(raw)
        mem_total = float(row.get("mem_total") or 0.0)
        mem_free = row.get("mem_free")
        disc = is_discrete(row)
        supported = mem_total >= MIN_SUPPORTED_GPU_MIB
        backend = resolve_backend(requested_backend, row)
        rec = recommend_for_hardware(row, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library)
        rec_model = rec["model_id"]
        fits_now = False
        if supported:
            if mem_free is None:
                fits_now = True
            else:
                fit = vram.model_fits_card(rec_model, row, host_ram_gib=host_ram_gib, use_free=True, library=library)
                fits_now = bool(fit.get("ok")) or float(mem_free) >= 6500.0
        if not disc:
            role = "integrated"
        elif not supported:
            role = "too_small"
        elif fits_now:
            role = "eligible"
        else:
            role = "busy"
        row.update({
            "short_name": short_name(row),
            "discrete": disc,
            "supported": supported,
            "blackwell": is_blackwell(row),
            "backend": backend,
            "recommended_model": rec_model,
            "recommendation": rec,
            "fits_now": fits_now,
            "role": role,
            "selected": False,
        })
        out.append(row)
    return out


def select_relevant_gpu(
    rows: list[dict],
    match: str = "",
    requested_backend: str = "auto",
    *,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    library: LocalLibrary | None = None,
) -> dict:
    annotated = annotate_gpus(
        rows, requested_backend=requested_backend,
        host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library,
    )
    if not annotated:
        fallback_backend = "vulkan" if requested_backend == "auto" else requested_backend
        rec = recommend_for_hardware(None, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library)
        return {
            "card": None,
            "all_gpus": [],
            "auto": not bool(match),
            "backend": fallback_backend,
            "recommended_model": rec["model_id"],
            "recommendation": rec,
            "alternate_free_gpu": None,
            "reason": f"No GPU detected (filter: '{match}')" if match else "No GPU detected",
        }

    chosen: dict | None = None
    auto = True
    reason = ""
    alt_free: dict | None = None

    if match:
        low = match.lower()
        chosen = next((row for row in annotated if low == str(row["index"])), None)
        if chosen is None:
            chosen = next((row for row in annotated if low == row["name"].lower()), None)
        if chosen is None:
            chosen = next((row for row in annotated if low in row["name"].lower()), None)
        if chosen is not None:
            auto = False
            gib = (chosen.get("mem_total") or 0) / 1024.0
            reason = f"Selected GPU: {chosen['short_name']} ({gib:.1f} GiB, {chosen['backend']})"

    if chosen is None:
        capable_free = [r for r in annotated if r["discrete"] and r["supported"] and r["fits_now"]]
        capable_all = [r for r in annotated if r["discrete"] and r["supported"]]
        discrete_all = [r for r in annotated if r["discrete"]]

        def rank_key(r: dict) -> tuple:
            return (1 if r.get("blackwell") else 0, r.get("mem_total") or 0.0, r.get("mem_free") or 0.0)

        if capable_all:
            chosen = max(capable_all, key=rank_key)
            total_gib = (chosen.get("mem_total") or 0) / 1024.0
            free_gib = (chosen.get("mem_free") or 0) / 1024.0
            other_free = [r for r in capable_free if r is not chosen]
            alt_free = max(other_free, key=rank_key) if other_free else None
            if chosen["fits_now"]:
                reason = (
                    f"Auto-selected {chosen['short_name']} ({total_gib:.1f} GiB, {chosen['backend']}, "
                    f"{free_gib:.1f} GiB free -> {chosen['recommended_model']})"
                )
            elif alt_free is not None:
                reason = (
                    f"Primary GPU {chosen['short_name']} has {free_gib:.1f} GiB free; "
                    f"{alt_free['short_name']} is free ({(alt_free.get('mem_free') or 0) / 1024.0:.1f} GiB)"
                )
            else:
                reason = f"Selected {chosen['short_name']} ({total_gib:.1f} GiB, {free_gib:.1f} GiB free)"
        else:
            pool = discrete_all or annotated
            chosen = max(pool, key=rank_key)
            total_gib = (chosen.get("mem_total") or 0) / 1024.0
            reason = f"Detected {chosen['short_name']} ({total_gib:.1f} GiB) — below 7.5 GiB VRAM recommendation"

    chosen["selected"] = True
    chosen["role"] = "primary"
    return {
        "card": chosen,
        "all_gpus": annotated,
        "auto": auto,
        "backend": chosen["backend"],
        "recommended_model": chosen["recommended_model"],
        "recommendation": chosen["recommendation"],
        "alternate_free_gpu": (
            {"name": alt_free["name"], "short_name": alt_free["short_name"], "mem_free": alt_free.get("mem_free")}
            if alt_free is not None else None
        ),
        "reason": reason,
    }


def gpu_processes(timeout: float = 15.0, max_mib: float = 0.0) -> list[dict]:
    if os.name != "nt":
        return []
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _PROCESS_QUERY],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, creationflags=NO_WINDOW,
        )
        rows = json.loads(result.stdout.strip() or "[]")
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return []
    if isinstance(rows, dict):
        rows = [rows]
    best: dict[int, dict] = {}
    for row in rows:
        if not isinstance(row, dict) or not row.get("mib") or row.get("name") in ("dwm", "csrss"):
            continue
        if max_mib and row["mib"] > max_mib:
            continue
        if row["pid"] not in best or row["mib"] > best[row["pid"]]["mib"]:
            best[row["pid"]] = row
    return sorted(best.values(), key=lambda r: -r["mib"])


class GpuMonitor:
    """Startup GPU + Host RAM discovery plus lightweight background poller."""

    def __init__(
        self,
        match: str = "",
        interval: float = 1.5,
        requested_backend: str = "auto",
        library_provider=None,
    ) -> None:
        self.match = match
        self.interval = interval
        self.requested_backend = requested_backend
        self._library_provider = library_provider
        self.latest: dict | None = None
        self.all_gpus: list[dict] = []
        self.selection: dict | None = None
        self.host: dict = host_profile()
        self.error: str | None = None
        self._active_name: str = ""
        self._poll_count = 0
        self._miss_streak = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)
        self._cooling: dict[str, cooling.CoolingState] = {}

    def _update_cooling(self, cards: list[dict], *, nvidia_only: bool = False) -> None:
        sensors = cooling.read_sensors()
        now = time.monotonic()
        single = sum(bool(g.get("discrete")) for g in cards) == 1
        for card in cards:
            if nvidia_only and card.get("vendor") != "nvidia":
                continue  # Carried over from the previous full scan.
            key = gpu_key(card)
            state = self._cooling.setdefault(key, cooling.CoolingState())
            state.update(card, sensors, now, single=single)

    def _lib(self) -> LocalLibrary | None:
        return self._library_provider() if self._library_provider else None

    def discover_now(self, timeout: float = 8.0) -> dict:
        self.host = host_profile()
        try:
            wddm.invalidate_adapters()
            rows = query_once(self.match, timeout=timeout, include_all=True)
            sel = select_relevant_gpu(
                rows, match=self.match, requested_backend=self.requested_backend,
                host_ram_gib=self.host["ram_total_gib"], avail_ram_gib=self.host["ram_avail_gib"],
                library=self._lib(),
            )
            card = sel["card"]
            if card is not None:
                card["t"] = round(time.time(), 3)
            with self._lock:
                self._miss_streak = 0
                self._update_cooling(sel["all_gpus"])
                self.all_gpus = sel["all_gpus"]
                self.selection = sel
                self.latest = card
                self._active_name = card["name"] if card else ""
                self.error = None if card is not None else sel["reason"]
            return sel
        except Exception as exc:
            with self._lock:
                self.error = f"GPU query failed: {exc}"
            return select_relevant_gpu(
                [], match=self.match, requested_backend=self.requested_backend,
                host_ram_gib=self.host["ram_total_gib"], avail_ram_gib=self.host["ram_avail_gib"],
                library=self._lib(),
            )

    def set_match(self, match: str) -> dict:
        with self._lock:
            self.match = match
            self._active_name = ""
            self._miss_streak = 0
        return self.discover_now()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _poll_once(self) -> None:
        if self._poll_count % 10 == 0:
            self.host = host_profile()
        with self._lock:
            cur = self.latest
            match = self.match
            active_name = self._active_name
            prev_all = list(self.all_gpus)
        if not active_name:
            self.discover_now(timeout=8.0)
            self._poll_count += 1
            return

        full_scan = (self._poll_count % 20 == 0) or (cur is None) or (cur.get("vendor") != "nvidia")
        rows = query_once(match or active_name, timeout=8.0, include_all=full_scan)

        # Merge fast NVIDIA-only polls without ever colliding raw indices across sources
        # (Windows DXGI/WDDM puts monitor-attached GPUs at index 0, while nvidia-smi uses CUDA indices).
        nvidia_only = False
        if not full_scan and prev_all:
            nv_rows = [r for r in rows if r.get("vendor") == "nvidia"]
            if nv_rows:
                non_nv = [dict(g) for g in prev_all if g.get("vendor") != "nvidia"]
                previous = {gpu_key(g): g for g in prev_all}
                for gpu in nv_rows:
                    prior = previous.get(gpu_key(gpu), {})
                    if prior.get("desktop_attached"):
                        gpu.update(desktop_attached=True, display_active=True)
                    if prior.get("mem_budget") is not None:
                        gpu.setdefault("mem_budget", prior["mem_budget"])
                rows = _merge_gpu_rows(nv_rows, non_nv)
                nvidia_only = True
            elif any(g.get("vendor") == "nvidia" for g in prev_all):
                rows = []

        # If nvidia-smi previously worked and a full_scan transiently fell back to WDDM-only rows
        # (e.g. nvidia-smi timed out during heavy VRAM allocation), keep last known good state
        # rather than corrupting CUDA indices or dropping power/temp/fan telemetry.
        if (
            full_scan
            and cur is not None
            and cur.get("source") == "nvidia-smi"
            and rows
            and not any(r.get("source") == "nvidia-smi" for r in rows)
        ):
            rows = []

        if not rows:
            with self._lock:
                self._miss_streak += 1
                if self._miss_streak >= 3:
                    self.error = f"GPU '{match or active_name}' temporarily unavailable"
            self._poll_count += 1
            return

        sel = select_relevant_gpu(
            rows, match=match, requested_backend=self.requested_backend,
            host_ram_gib=self.host["ram_total_gib"], avail_ram_gib=self.host["ram_avail_gib"],
            library=self._lib(),
        )
        annotated = sel["all_gpus"]
        card = sel["card"]

        # Never latch onto a fallback GPU (e.g. RTX 3080 Ti) when the configured or primary GPU
        # (e.g. RTX 5090) transiently drops out for a poll:
        # - With an explicit match, keep the last matched GPU instead of replacing it with an auto fallback.
        # - In auto mode, wait for 3 consecutive misses before downgrading, and always snap back
        #   immediately on the first poll where the higher-ranked GPU reappears.
        if match and sel["auto"]:
            with self._lock:
                self._miss_streak += 1
                if cur is not None:
                    if self._miss_streak >= 3:
                        self.error = f"Selected GPU '{match}' not found"
                    self._poll_count += 1
                    return
        elif (
            not match
            and cur is not None
            and card is not None
            and card["name"].lower() != cur["name"].lower()
            and not any(r["name"].lower() == cur["name"].lower() for r in annotated)
        ):
            with self._lock:
                self._miss_streak += 1
                if self._miss_streak < 3:
                    self._poll_count += 1
                    return

        if card is not None:
            card["selected"] = True
            card["role"] = "primary"
            card["t"] = round(time.time(), 3)
            with self._lock:
                self._miss_streak = 0
                self._update_cooling(annotated, nvidia_only=nvidia_only)
                self.all_gpus = annotated
                self.latest = card
                self.selection = sel
                self._active_name = card["name"]
                self.error = None
        else:
            with self._lock:
                self._miss_streak += 1
                self.error = f"GPU '{match or active_name}' not found"
        self._poll_count += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.time()
            try:
                self._poll_once()
            except Exception as exc:
                with self._lock:
                    self.error = f"GPU query failed: {exc}"
                self._poll_count += 1
            wait = max(0.2, self.interval - (time.time() - started))
            self._stop.wait(wait)
