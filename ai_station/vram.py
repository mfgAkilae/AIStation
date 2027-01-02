"""Single source of truth for VRAM, KV-cache, context fitting, and launch planning across all 4 families."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import catalog
from .config import (
    KV_BYTES_PER_ELEMENT,
    MIN_FIT_CONTEXT,
    MIN_SUBAGENT_CONTEXT,
    NATIVE_MAX_CONTEXT,
    Config,
    is_blackwell,
)
from .engines import basalt as basalt_engine
from .engines import llamacpp as llamacpp_engine
from .engines import q27 as q27_engine
from .engines import qwen4 as qwen4_engine
from .engines import glimmer, strata as strata_engine
from .gguf_meta import LocalLibrary, ModelGeometry

# ---- Calibrated Gemma 4 VRAM constants (llama.cpp b12910) ----
GEMMA_NATIVE_MAX_CONTEXT = 262_144
GEMMA_RUNTIME_BASE_GIB = 0.21
GEMMA_RUNTIME_CARD_FRACTION = 0.0141
GEMMA_RUNTIME_CARD_DEFAULT_GIB = 32.0
GEMMA_RUNTIME_UBATCH_GIB = 0.035
GEMMA_DRAFTER_MTP_GIB = 0.07
GEMMA_DRAFTER_DFLASH_GIB = 1.33
GEMMA_DFLASH_BYTES_PER_TOKEN = 5120
GEMMA_EXTRA_SLOT_GIB = 0.07
MIN_COMFORT_CONTEXT = 32_768
SPLIT_FIT_TARGET_MIB = 768
SPLIT_BASE_GIB = 0.37
SPLIT_BYTES_PER_TOKEN = 6144
SPLIT_LAYER_MARGIN_GIB = 0.5
MIN_SECOND_GPU_FREE_MIB = 4096
MIN_BASALT_PEER_FREE_MIB = 2560
GEMMA_VISION_RUNTIME_GIB = 0.16
MASK_BYTES_PER_UBATCH_ROW = 2
LINEAR_SAFETY = 1.02
OS_HEADROOM_WIN_GIB = 0.60
OS_HEADROOM_LINUX_GIB = 0.35
FIT_STEP = 8192
SMALL_KV_F16_BYTES = 40_000

# Auto KV ladder for Gemma 4 — NEVER includes FP8 (breaks MTP drafter on Blackwell).
GEMMA_KV_STEPS_FP4: tuple[tuple[str, str], ...] = (
    ("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "nvfp4"), ("nvfp4", "nvfp4"),
)
GEMMA_KV_STEPS_STOCK: tuple[tuple[str, str], ...] = (
    ("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0"),
)
AUTO_MTP_SPEC = "ngram-mod,draft-mtp"
DEFAULT_MTP_DRAFT_TOKENS = 4
DEFAULT_DFLASH_DRAFT_TOKENS = 7
DEFAULT_NGRAM_DRAFT_TOKENS = 12

# ---- Calibrated Inkling 2 Mini VRAM constants (llama.cpp b12910) ----
INK_KV_BYTES_PER_TOKEN: dict[tuple[str, str], int] = {
    ("f16", "f16"): 32_768,
    ("q8_0", "q8_0"): 17_600,
    ("f8_e4m3", "f8_e4m3"): 16_384,
    ("q8_0", "q4_0"): 13_600,
    ("q8_0", "nvfp4"): 13_600,
    ("f8_e4m3", "nvfp4"): 13_000,
    ("q4_0", "q4_0"): 9_600,
    ("nvfp4", "nvfp4"): 9_600,
    ("iq4_nl", "iq4_nl"): 9_216,
}
# Target-side DFlash2 + FlashAttention MMA compute-scratch scaling per token (NOT the ~14-27 MiB
# local DFlash2 draft KV cache, which stays pinned at F16/F16). Calibrated on RTX 5090 with fused
# NVFP4/FP8 Blackwell MMA kernels (where nvfp4/nvfp4 @ 262K = 23.1 GiB, @ 524K = 26.7 GiB).
INK_DFLASH2_KV_BYTES_PER_TOKEN: dict[tuple[str, str], int] = {
    ("f16", "f16"): 8_200,
    ("q8_0", "q8_0"): 6_800,
    ("f8_e4m3", "f8_e4m3"): 1_400,
    ("q8_0", "q4_0"): 5_400,
    ("q8_0", "nvfp4"): 5_400,
    ("f8_e4m3", "nvfp4"): 1_200,
    ("q4_0", "q4_0"): 3_300,
    ("nvfp4", "nvfp4"): 1_000,
    ("iq4_nl", "iq4_nl"): 400,
}
INK_TOTAL_BLOCKS = 24
# Looped-aware offload order: 6 Prelude blocks (blk.0..5, 1x/tok) then 6 Coda blocks (blk.18..23, 1x/tok).
# Auto offload NEVER touches the 12 Loop Core blocks (blk.6..17, executed 3x/tok = 75% of decode compute).
# Measured on llama-b12910-cuda (Q6_K): Prelude+Coda `-ot` frees 10.05 GiB and runs +49% faster than `--n-cpu-moe 12`
# (36.4 vs 24.4 tok/s, while `--n-cpu-moe 12` only freed 5.18 GiB).
INK_MOE_OFFLOAD_ORDER: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23)
INK_MAX_AUTO_CPU_BLOCKS = len(INK_MOE_OFFLOAD_ORDER)
INK_NON_MOE_GIB = 1.45
INK_SPLIT_OVERHEAD_GIB = 0.15
INK_RUNTIME_SHORT_CTX_GIB = 1.00
INK_RUNTIME_BASE_GIB = 1.25
INK_DRAFTER_RUNTIME_GIB = 0.25
INK_EXTRA_SLOT_GIB = 0.35
INK_VISION_RUNTIME_GIB = 0.72
INK_OS_HEADROOM_WIN_GIB = 0.70
INK_OS_HEADROOM_LINUX_GIB = 0.40
INK_BUDGET_MARGIN_MIB = 384

# ---- Calibrated Qwen3.8 q27 0.8.1 VRAM constants ----
Q27_KV_CALIBRATION: dict[str, tuple[float, int]] = {
    "nvfp4": (0.8, 58_000),
    "fp8": (0.8, 33_000),
}
Q27_KV_MARGIN = 1.04
Q27_MIN_FIT_CONTEXT = 32_768
Q27_FIT_STEP = 32_768
Q27_PARK_GIB = 0.2
Q27_KV_RESERVE_TOKENS = 4096
Q27_WDDM_MARGIN_GIB = 0.6
Q27_AUTO_BUDGET_CAP_GIB = 30.3


def has_fp4(card: dict | None) -> bool:
    """True when NVFP4 KV is natively supported on this card + engine."""
    return is_blackwell(card) and bool(card.get("nvfp4", True))


def gpu_vram_tier(mem_total_mib: float | None) -> str:
    if not mem_total_mib:
        return "unknown"
    if mem_total_mib >= 28_000:
        return "32gb"
    if mem_total_mib >= 22_000:
        return "24gb"
    if mem_total_mib >= 14_500:
        return "16gb"
    if mem_total_mib >= 10_500:
        return "12gb"
    return "8gb"


def kv_for_card(kv_k: str, kv_v: str, card: dict | None) -> tuple[str, str]:
    """Downgrade NVFP4 KV to Q4_0 on cards/engines without Blackwell FP4 KV support."""
    if card is None or has_fp4(card):
        return kv_k, kv_v
    return ("q4_0" if kv_k == "nvfp4" else kv_k), ("q4_0" if kv_v == "nvfp4" else kv_v)


def parse_kv_cache(kv_cache: str, default_k: str, default_v: str) -> tuple[str, str]:
    if kv_cache and kv_cache != "auto" and "/" in kv_cache:
        k, v = kv_cache.split("/", 1)
        if k in KV_BYTES_PER_ELEMENT and v in KV_BYTES_PER_ELEMENT:
            return k, v
    return default_k, default_v


def auto_gemma_spec_for(drafter_spec: str) -> str:
    return AUTO_MTP_SPEC if drafter_spec == "draft-mtp" else drafter_spec


def breaks_mtp_drafter(kv_k: str, kv_v: str, card: dict | None) -> bool:
    """FP8 KV on RTX 50-series breaks the Gemma 4 MTP drafter (acceptance drops from 30-100% to 5-48%)."""
    return "f8_e4m3" in (kv_k, kv_v) and is_blackwell(card)


def compute_subagent_context(pool_context: int, slots: int, main_first: bool, custom: int = 0) -> tuple[int, bool]:
    if not main_first or slots <= 1 or pool_context <= 0:
        return 0, False
    if custom > 0:
        chosen = min(pool_context, custom)
        return chosen, pool_context >= chosen * 2
    half = (pool_context // 2 // FIT_STEP) * FIT_STEP
    sub_ctx = min(pool_context, max(MIN_SUBAGENT_CONTEXT, half))
    return sub_ctx, pool_context >= MIN_SUBAGENT_CONTEXT * 2


# =============================================================================
# GEMMA 4 & GENERIC LOCAL GGUF MATH
# =============================================================================

def gemma_kv_bytes_per_token(
    geom: ModelGeometry,
    kv_k: str,
    kv_v: str,
    *,
    include_f16_extra: bool = True,
    ubatch_size: int = 512,
) -> int:
    bpe_k = KV_BYTES_PER_ELEMENT.get(kv_k, 1.0625)
    bpe_v = KV_BYTES_PER_ELEMENT.get(kv_v, 0.5625)
    elems_per_side = geom.n_full_kv_layers * geom.full_kv_heads * geom.head_dim_full
    linear_kv = int(round(elems_per_side * (bpe_k + bpe_v)))
    extra = 0
    if include_f16_extra:
        if geom.head_dim_full > 256:
            one_layer_f16 = geom.full_kv_heads * geom.head_dim_full * 2
            if kv_k != "f16":
                extra += one_layer_f16
            if kv_v != "f16":
                extra += one_layer_f16
        extra += MASK_BYTES_PER_UBATCH_ROW * max(256, int(ubatch_size))
    return linear_kv + extra


def gemma_swa_fixed_gib(
    geom: ModelGeometry,
    kv_k: str,
    kv_v: str,
    slots: int = 1,
    ubatch_size: int = 512,
) -> float:
    if geom.n_swa_kv_layers <= 0 or geom.sliding_window <= 0:
        return 0.0
    bpe_k = KV_BYTES_PER_ELEMENT.get(kv_k, 1.0625)
    bpe_v = KV_BYTES_PER_ELEMENT.get(kv_v, 0.5625)
    cells = geom.sliding_window * max(1, int(slots)) + max(256, int(ubatch_size))
    per_cell = geom.n_swa_kv_layers * geom.swa_kv_heads * geom.head_dim_swa * (bpe_k + bpe_v)
    return cells * per_cell / (1024 ** 3)


def gemma_estimate_kv_gib(
    geom: ModelGeometry,
    context: int,
    kv_k: str,
    kv_v: str,
    *,
    slots: int = 1,
    unified: bool = True,
    ubatch_size: int = 512,
) -> float:
    bpt = gemma_kv_bytes_per_token(geom, kv_k, kv_v, ubatch_size=ubatch_size)
    mult = 1 if unified else max(1, slots)
    linear_gib = (context * mult * bpt) / (1024 ** 3)
    return linear_gib + gemma_swa_fixed_gib(geom, kv_k, kv_v, slots=slots, ubatch_size=ubatch_size)


def gemma_kv_steps(kv_k: str, kv_v: str, fp4: bool | None = None) -> list[tuple[str, str]]:
    def size(pair: tuple[str, str]) -> float:
        return KV_BYTES_PER_ELEMENT.get(pair[0], 2.0) + KV_BYTES_PER_ELEMENT.get(pair[1], 2.0)

    if fp4 is None:
        fp4 = "nvfp4" in (kv_k, kv_v)
    steps = GEMMA_KV_STEPS_FP4 if fp4 else GEMMA_KV_STEPS_STOCK
    return [pair for pair in steps if size(pair) < size((kv_k, kv_v))]


def gemma_has_small_kv(geom: ModelGeometry) -> bool:
    return gemma_kv_bytes_per_token(geom, "f16", "f16") < SMALL_KV_F16_BYTES


def recommend_kv_for_local(weight_bytes: int, geom: ModelGeometry, card: dict | None = None) -> tuple[str, str]:
    del weight_bytes
    if gemma_has_small_kv(geom):
        return ("f16", "f16")
    return ("q8_0", "nvfp4") if has_fp4(card) else ("q8_0", "q4_0")


def gemma_default_batch_sizes(spec: dict | None, geom: ModelGeometry) -> tuple[int, int]:
    if spec and spec.get("batch_size"):
        return int(spec.get("batch_size", 2048)), int(spec.get("ubatch_size", 512))
    return (4096, 1024) if geom.is_moe else (2048, 512)


def gemma_effective_batch_sizes(
    weight_bytes: int,
    geom: ModelGeometry,
    free_mib: float | None = None,
    preset_b: int = 2048,
    preset_ub: int = 512,
) -> tuple[int, int]:
    del geom
    b = max(512, int(preset_b or 2048))
    ub = max(256, int(preset_ub or 512))
    if free_mib is not None and ub > 512:
        spare_gib = free_mib / 1024.0 - weight_bytes / (1024 ** 3)
        if spare_gib < 7.5:
            return min(b, 2048), 512
    return b, ub


def gemma_runtime_gib(geom: ModelGeometry, ubatch_size: int = 512, card_total_mib: float | None = None) -> float:
    card_gib = (float(card_total_mib) / 1024.0) if card_total_mib else GEMMA_RUNTIME_CARD_DEFAULT_GIB
    extra_ubatch = max(0.0, max(256, int(ubatch_size)) / 512.0 - 1.0)
    width = geom.embedding_length / 1024.0
    return GEMMA_RUNTIME_BASE_GIB + GEMMA_RUNTIME_CARD_FRACTION * card_gib + GEMMA_RUNTIME_UBATCH_GIB * width * extra_ubatch


def gemma_fixed_vram_gib(
    weight_bytes: int,
    geom: ModelGeometry,
    *,
    drafter_bytes: int = 0,
    drafter_type: str = "",
    mmproj_bytes: int = 0,
    vision: bool = False,
    slots: int = 1,
    ubatch_size: int = 512,
    card_total_mib: float | None = None,
) -> float:
    runtime = gemma_runtime_gib(geom, ubatch_size, card_total_mib)
    total_bytes = max(0, int(weight_bytes) - int(geom.cpu_only_bytes))
    if drafter_bytes > 0:
        total_bytes += drafter_bytes
        runtime += GEMMA_DRAFTER_DFLASH_GIB if "dflash" in drafter_type else GEMMA_DRAFTER_MTP_GIB
    if vision:
        runtime += (mmproj_bytes / (1024 ** 3) + GEMMA_VISION_RUNTIME_GIB) if mmproj_bytes > 0 else 1.25
    runtime += max(0, int(slots) - 1) * GEMMA_EXTRA_SLOT_GIB
    return total_bytes / (1024 ** 3) + runtime


def gemma_drafter_bytes_per_token(
    geom: ModelGeometry, kv_k: str, kv_v: str, drafter_type: str = "", ubatch_size: int = 512,
) -> int:
    kind = (drafter_type or "").lower()
    if "dflash" in kind:
        return GEMMA_DFLASH_BYTES_PER_TOKEN
    if "mtp" not in kind:
        return 0
    cost = MASK_BYTES_PER_UBATCH_ROW * max(256, int(ubatch_size))
    if geom.head_dim_full > 256:
        cost += geom.full_kv_heads * geom.head_dim_full * 2 * (int(kv_k != "f16") + int(kv_v != "f16"))
    return cost


def gemma_split_extra(
    geom: ModelGeometry, kv_k: str, kv_v: str, drafter_type: str, ubatch_size: int, second_card_total_mib: float,
) -> tuple[float, int]:
    buffers = gemma_kv_bytes_per_token(geom, kv_k, kv_v, ubatch_size=ubatch_size) - gemma_kv_bytes_per_token(
        geom, kv_k, kv_v, include_f16_extra=False, ubatch_size=ubatch_size
    )
    fixed = SPLIT_BASE_GIB + GEMMA_RUNTIME_CARD_FRACTION * float(second_card_total_mib) / 1024.0
    per_token = buffers + SPLIT_BYTES_PER_TOKEN
    if "draft-" in (drafter_type or "").lower():
        fixed += 0.03
        per_token += gemma_drafter_bytes_per_token(geom, kv_k, kv_v, "draft-mtp", ubatch_size) + SPLIT_BYTES_PER_TOKEN
    return fixed, per_token


def second_gpu_reason(fit_one: dict | None, fit_both: dict | None, target_ctx: int, context_explicit: bool) -> str:
    if fit_both is None:
        return ""
    if fit_one is None:
        return "Model does not fit on the primary GPU"
    one_ctx, both_ctx = int(fit_one["context"]), int(fit_both["context"])
    if both_ctx <= one_ctx:
        return ""
    if context_explicit and one_ctx < target_ctx:
        return f"Requested context ({target_ctx:,}) exceeds primary GPU ({one_ctx:,} fit)"
    if not context_explicit and one_ctx < MIN_COMFORT_CONTEXT:
        return f"Only {one_ctx:,} tokens fit on the primary GPU"
    return ""


def drafter_tradeoff(fit_with: dict | None, fit_without: dict | None, target_ctx: int, context_explicit: bool) -> str:
    if fit_without is None:
        return ""
    if fit_with is None:
        return "Not enough free VRAM for the speculative drafter"
    with_ctx, without_ctx = int(fit_with["context"]), int(fit_without["context"])
    if without_ctx <= with_ctx:
        return ""
    if context_explicit and with_ctx < target_ctx <= without_ctx:
        return f"Requested context ({target_ctx:,}) only fits without drafter ({with_ctx:,} with it)"
    if not context_explicit and with_ctx < MIN_COMFORT_CONTEXT:
        return f"With drafter only {with_ctx:,} tokens fit"
    return ""


def fit_gemma_for_model(
    free_mib: float,
    weight_bytes: int,
    geom: ModelGeometry,
    *,
    target_ctx: int | None = None,
    kv_k: str = "q8_0",
    kv_v: str = "nvfp4",
    kv_explicit: bool = False,
    drafter_bytes: int = 0,
    drafter_type: str = "",
    mmproj_bytes: int = 0,
    vision: bool = False,
    slots: int = 1,
    batch_size: int = 2048,
    ubatch_size: int = 512,
    os_headroom_gib: float | None = None,
    card_total_mib: float | None = None,
    second_card_total_mib: float | None = None,
    fp4_kv: bool | None = None,
) -> dict | None:
    max_native = min(NATIVE_MAX_CONTEXT, geom.context_length or GEMMA_NATIVE_MAX_CONTEXT)
    wanted_ctx = min(max_native, target_ctx or max_native)
    headroom = os_headroom_gib
    if headroom is None:
        if second_card_total_mib:
            headroom = 2 * SPLIT_FIT_TARGET_MIB / 1024.0 + SPLIT_LAYER_MARGIN_GIB
        elif os.name == "nt" and card_total_mib and float(card_total_mib) >= 24_000:
            # Extra Windows WDDM margin on 24-32 GB cards prevents silent PCIe Sysmem Fallback during chat
            headroom = 1.10
        else:
            headroom = OS_HEADROOM_WIN_GIB if os.name == "nt" else OS_HEADROOM_LINUX_GIB

    b, ub = gemma_effective_batch_sizes(weight_bytes, geom, free_mib=free_mib, preset_b=batch_size, preset_ub=ubatch_size)
    fixed_gib = gemma_fixed_vram_gib(
        weight_bytes, geom,
        drafter_bytes=drafter_bytes, drafter_type=drafter_type,
        mmproj_bytes=mmproj_bytes, vision=vision,
        slots=slots, ubatch_size=ub, card_total_mib=card_total_mib,
    )
    active_drafter = drafter_type if drafter_bytes > 0 else ""

    def try_kv(k_type: str, v_type: str) -> dict | None:
        swa_gib = gemma_swa_fixed_gib(geom, k_type, v_type, slots=slots, ubatch_size=ub)
        split_fixed, split_bpt = (
            gemma_split_extra(geom, k_type, v_type, active_drafter, ub, second_card_total_mib)
            if second_card_total_mib else (0.0, 0)
        )
        avail_linear_gib = free_mib / 1024.0 - fixed_gib - split_fixed - swa_gib - headroom
        if avail_linear_gib <= 0:
            return None
        extra_bpt = gemma_drafter_bytes_per_token(geom, k_type, v_type, active_drafter, ub) + split_bpt
        bpt = gemma_kv_bytes_per_token(geom, k_type, v_type, ubatch_size=ub) + extra_bpt
        if bpt <= 0:
            return None
        raw_tokens = int((avail_linear_gib * (1024 ** 3)) / (bpt * LINEAR_SAFETY))
        fitted = wanted_ctx if raw_tokens >= wanted_ctx else (raw_tokens // FIT_STEP) * FIT_STEP
        if fitted < MIN_FIT_CONTEXT:
            return None
        kv_gib = gemma_estimate_kv_gib(geom, fitted, k_type, v_type, slots=slots, ubatch_size=ub) + fitted * extra_bpt / (1024 ** 3)
        return {
            "context": fitted,
            "kv_gib": round(kv_gib, 2),
            "fixed_gib": round(fixed_gib + split_fixed, 2),
            "needed_gib": round(fixed_gib + split_fixed + kv_gib + headroom, 2),
            "kv_k": k_type,
            "kv_v": v_type,
            "kv_downgraded": False,
            "batch_size": b,
            "ubatch_size": ub,
            "split": bool(second_card_total_mib),
        }

    attempt = try_kv(kv_k, kv_v)
    if kv_explicit or (attempt is not None and attempt["context"] >= wanted_ctx):
        return attempt

    best = attempt
    for step_k, step_v in gemma_kv_steps(kv_k, kv_v, fp4_kv):
        smaller = try_kv(step_k, step_v)
        if smaller is None or (best is not None and smaller["context"] <= best["context"]):
            continue
        smaller["kv_downgraded"] = True
        best = smaller
        if best["context"] >= wanted_ctx:
            break
    return best


# =============================================================================
# INKLING 2 MINI MATH
# =============================================================================

def inkling_effective_batch_sizes(spec: dict | None, context: int) -> tuple[int, int]:
    b = int((spec or {}).get("batch_size") or 2048)
    ub = int((spec or {}).get("ubatch_size") or 512)
    if context > 524_288 and ub > 512:
        return min(b, 2048), 512
    return b, ub


def inkling_kv_bytes_per_token(kv_k: str, kv_v: str, *, dflash2: bool = False) -> int:
    base = INK_KV_BYTES_PER_TOKEN.get((kv_k, kv_v), 17_600)
    if dflash2:
        base += INK_DFLASH2_KV_BYTES_PER_TOKEN.get((kv_k, kv_v), 6_800)
    return base


def inkling_draft_kv_types(kv_k: str, kv_v: str, spec_type: str = "") -> tuple[str, str]:
    """DFlash2 draft KV ALWAYS stays F16/F16 (+26.8% acceptance vs quantized draft KV, ~14-27 MiB cost)."""
    if "dflash" in (spec_type or "").lower():
        return "f16", "f16"
    return kv_k, kv_v


def inkling_moe_block_gib(weight_bytes: int) -> float:
    """Average VRAM footprint (GiB) of one Inkling 2 Mini MoE expert block (24 physical blocks total)."""
    moe_gib = max(0.0, weight_bytes / (1024 ** 3) - INK_NON_MOE_GIB)
    return moe_gib / INK_TOTAL_BLOCKS


def inkling_cpu_moe_blocks(cpu_layers: int) -> tuple[int, ...]:
    """Return Prelude+Coda block indices to offload to RAM (never auto-offloads Loop Core blk.6..17)."""
    n = max(0, min(INK_MAX_AUTO_CPU_BLOCKS, int(cpu_layers)))
    return INK_MOE_OFFLOAD_ORDER[:n]


def fit_inkling_context(
    free_mib: float,
    spec: dict,
    *,
    target_ctx: int | None = None,
    kv_override: tuple[str, str] | None = None,
    kv_explicit: bool = False,
    vision: bool = False,
    slots: int = 1,
    spec_enabled: bool = True,
    card: dict | None = None,
    os_headroom_gib: float | None = None,
    cpu_layers: int = 0,
) -> dict | None:
    wanted_ctx = min(NATIVE_MAX_CONTEXT, target_ctx or int(spec.get("context", 262_144)))
    if os_headroom_gib is not None:
        headroom = os_headroom_gib
    elif os.name == "nt" and card and float(card.get("mem_total") or 0.0) >= 24_000:
        headroom = 1.15
    else:
        headroom = INK_OS_HEADROOM_WIN_GIB if os.name == "nt" else INK_OS_HEADROOM_LINUX_GIB

    usable_gib = free_mib / 1024.0 - headroom
    if os.name == "nt" and card and os_headroom_gib is None:
        total_mib = float(card.get("mem_total") or 0.0)
        budget_mib = float(card.get("mem_budget") or 0.0)
        if 0.0 < budget_mib <= total_mib:
            budget_cap = max(0.0, budget_mib - INK_BUDGET_MARGIN_MIB) / 1024.0
            if str(card.get("vendor") or "").lower() != "nvidia":
                # On Windows Vulkan, DXGI Budget usually excludes other processes' desktop VRAM
                # (other_used = total_mib - free_mib); account for WDDM's OS cut too.
                wddm_cut_mib = min(max(0.0, total_mib - budget_mib), 1280.0)
                adapter_cap = max(0.0, free_mib - wddm_cut_mib - INK_BUDGET_MARGIN_MIB) / 1024.0
                budget_cap = min(budget_cap, adapter_cap)
            if budget_cap < usable_gib:
                usable_gib = budget_cap
                headroom = max(0.0, free_mib / 1024.0 - usable_gib)

    b, ub = inkling_effective_batch_sizes(spec, wanted_ctx)

    weight_bytes = int(spec.get("bytes") or 0)
    if spec.get("target") in catalog.ALL_ARTIFACTS:
        weight_bytes = catalog.ALL_ARTIFACTS[spec["target"]]["bytes"]
    offload_blocks = inkling_cpu_moe_blocks(cpu_layers)
    n_cpu = len(offload_blocks)
    offload_gib = n_cpu * inkling_moe_block_gib(weight_bytes)

    extra_runtime = 0.0
    if ub > 512:
        extra_runtime += 1.75 * ((ub - 512) / 512.0)
    if n_cpu > 0:
        extra_runtime += INK_SPLIT_OVERHEAD_GIB

    drafter_key = spec.get("drafter") if spec_enabled else None
    drafter_bytes = catalog.ALL_ARTIFACTS[drafter_key]["bytes"] if drafter_key in catalog.ALL_ARTIFACTS else 0
    if drafter_bytes:
        extra_runtime += INK_DRAFTER_RUNTIME_GIB
    if vision:
        extra_runtime += INK_VISION_RUNTIME_GIB
    extra_runtime += max(0, int(slots) - 1) * INK_EXTRA_SLOT_GIB

    gpu_weights_gib = max(0.0, (weight_bytes + drafter_bytes) / (1024 ** 3) - offload_gib)
    fixed_short_gib = gpu_weights_gib + INK_RUNTIME_SHORT_CTX_GIB + extra_runtime
    fixed_long_gib = gpu_weights_gib + INK_RUNTIME_BASE_GIB + extra_runtime

    if usable_gib - fixed_short_gib <= 0:
        return None

    default_k, default_v = kv_for_card(spec.get("kv_k", "q8_0"), spec.get("kv_v", "q4_0"), card)
    kv_k, kv_v = kv_override if kv_override else (default_k, default_v)
    dflash2 = spec_enabled and ("dflash" in str(spec.get("spec_type") or "").lower())
    gpu_pct = int(round(100.0 * (INK_TOTAL_BLOCKS - n_cpu) / INK_TOTAL_BLOCKS))

    def try_pair(k_t: str, v_t: str, downgraded: bool = False) -> dict | None:
        bpt = inkling_kv_bytes_per_token(k_t, v_t, dflash2=dflash2)
        fitted = 0
        fixed_used = fixed_long_gib
        if wanted_ctx > 65_536 and usable_gib > fixed_long_gib:
            avail_long = usable_gib - fixed_long_gib
            raw_long = int((avail_long * (1024 ** 3)) / (bpt * 1.05))
            cand_long = wanted_ctx if raw_long >= wanted_ctx else (raw_long // FIT_STEP) * FIT_STEP
            if cand_long > 65_536:
                fitted = cand_long
                fixed_used = fixed_long_gib
        if fitted == 0:
            avail_short = usable_gib - fixed_short_gib
            if avail_short <= 0:
                return None
            raw_short = int((avail_short * (1024 ** 3)) / (bpt * 1.05))
            cap_short = min(wanted_ctx, 65_536)
            fitted = cap_short if raw_short >= cap_short else (raw_short // FIT_STEP) * FIT_STEP
            fixed_used = fixed_short_gib
        if fitted < MIN_FIT_CONTEXT:
            return None
        kv_gib = (fitted * bpt) / (1024 ** 3)
        return {
            "context": fitted,
            "kv_gib": round(kv_gib, 2),
            "fixed_gib": round(fixed_used, 2),
            "needed_gib": round(fixed_used + kv_gib + headroom, 2),
            "kv_k": k_t,
            "kv_v": v_t,
            "kv_downgraded": downgraded,
            "batch_size": b,
            "ubatch_size": ub,
            "cpu_layers": n_cpu,
            "cpu_moe_blocks": offload_blocks,
            "gpu_expert_pct": gpu_pct,
            "offload_gib": round(offload_gib, 2),
            "split": False,
        }

    attempt = try_pair(kv_k, kv_v, downgraded=False)
    if kv_explicit or (attempt is not None and attempt["context"] >= wanted_ctx):
        return attempt

    fallback_pairs = [("nvfp4", "nvfp4"), ("q4_0", "q4_0")] if has_fp4(card) else [("q4_0", "q4_0")]
    best = attempt
    for fk, fv in fallback_pairs:
        if (fk, fv) == (kv_k, kv_v):
            continue
        cand = try_pair(fk, fv, downgraded=True)
        if cand is not None and (best is None or cand["context"] > best["context"]):
            best = cand
            if best["context"] >= wanted_ctx:
                break
    return best


# =============================================================================
# QWEN 3.8 (q27) MATH
# =============================================================================

def q27_kv_pool_bytes(context: int, kv_type: str = "nvfp4") -> int:
    fixed, per_gib = Q27_KV_CALIBRATION.get(kv_type, Q27_KV_CALIBRATION["nvfp4"])
    return int((fixed + context / per_gib) * Q27_KV_MARGIN * (2 ** 30))


def q27_estimated_kv_pool_bytes(free_mib: float, total_mib: float, reserve_gib: float) -> int:
    free_gib = free_mib / 1024.0
    used_gib = max(0.0, (total_mib - free_mib) / 1024.0)
    budget_gib = max(0.0, min(free_gib - Q27_WDDM_MARGIN_GIB, Q27_AUTO_BUDGET_CAP_GIB - used_gib))
    return max(0, int((budget_gib - reserve_gib) * (2 ** 30)))


def q27_subagent_context(
    kv_bytes: int, context: int, kv_type: str = "nvfp4", custom: int = 0,
) -> tuple[int, bool]:
    per_gib = Q27_KV_CALIBRATION.get(kv_type, Q27_KV_CALIBRATION["nvfp4"])[1]
    pool_tokens = (kv_bytes / (2 ** 30)) * per_gib
    left = pool_tokens - context - Q27_PARK_GIB * per_gib - Q27_KV_RESERVE_TOKENS
    available = max(0, int(left)) // 1024 * 1024
    if custom > 0:
        chosen = min(context, custom)
        return chosen, available >= chosen
    return min(context, max(65_536, available)), available >= 65_536


def fit_q27_context(
    free_mib: float,
    model_id: str,
    *,
    max_context: int = q27_engine.NATIVE_CONTEXT,
    kv_type: str = "nvfp4",
    card: dict | None = None,
) -> dict | None:
    if card is not None and not is_blackwell(card):
        return None
    wp = q27_engine.WEIGHT_PROFILES.get(model_id) or q27_engine.WEIGHT_PROFILES["qwen38-gittensor"]
    reserve_gib = float(wp.get("reserve_gib", 17.5))
    free_gib = free_mib / 1024.0
    if card and card.get("mem_total"):
        used_gib = max(0.0, (float(card["mem_total"]) - free_mib) / 1024.0)
        budget_gib = max(0.0, min(free_gib - Q27_WDDM_MARGIN_GIB, Q27_AUTO_BUDGET_CAP_GIB - used_gib))
    else:
        budget_gib = max(0.0, free_gib - Q27_WDDM_MARGIN_GIB)
    room = budget_gib - reserve_gib
    if room <= 0:
        return None
    fixed, per_gib = Q27_KV_CALIBRATION.get(kv_type, Q27_KV_CALIBRATION["nvfp4"])
    tokens = (room / Q27_KV_MARGIN - fixed) * per_gib
    context = min(max_context, int(tokens) // Q27_FIT_STEP * Q27_FIT_STEP)
    if context < Q27_MIN_FIT_CONTEXT:
        return None
    kv_gib = q27_kv_pool_bytes(context, kv_type) / (2 ** 30)
    return {
        "context": context,
        "kv_gib": round(kv_gib, 2),
        "fixed_gib": round(reserve_gib, 2),
        "needed_gib": round(reserve_gib + kv_gib + Q27_WDDM_MARGIN_GIB, 2),
        "kv_k": kv_type,
        "kv_v": kv_type,
        "kv_downgraded": False,
        "split": False,
    }


# =============================================================================
# UNIFIED PLANNER (Single Source of Truth across Start, Settings, --check, --dry-run)
# =============================================================================

def _resolve_gemma_drafter(
    config: Config,
    model_id: str,
    spec: dict,
    geom: ModelGeometry,
    library: LocalLibrary | None,
) -> tuple[dict | None, str]:
    """Return (drafter_meta, spec_type) for a Gemma 4 curated or local model."""
    if not config.spec_enabled or config.gemma_spec_mode == "none":
        return None, "none"

    is_local = bool(spec.get("is_local"))
    local_meta = spec.get("local_meta")

    if config.drafter_override:
        if config.drafter_override == "none":
            return None, "ngram-mod" if config.gemma_spec_mode == "ngram-mod" else "none"
        if config.drafter_override in catalog.GEMMA_ARTIFACTS:
            art = catalog.GEMMA_ARTIFACTS[config.drafter_override]
            d_meta = {"key": config.drafter_override, "bytes": art["bytes"], "spec_type": art.get("spec_type", "draft-mtp"), "label": art["local"]}
            mode = auto_gemma_spec_for(d_meta["spec_type"]) if config.gemma_spec_mode == "auto" else config.gemma_spec_mode
            return d_meta, mode
        if library is not None:
            for d in library.drafters:
                if d["path"] == config.drafter_override or d["filename"] == config.drafter_override:
                    mode = auto_gemma_spec_for(d["spec_type"]) if config.gemma_spec_mode == "auto" else config.gemma_spec_mode
                    return d, mode

    if config.gemma_spec_mode == "ngram-mod":
        return None, "ngram-mod"

    if not is_local:
        dkey = spec.get("drafter")
        if dkey and dkey in catalog.ALL_ARTIFACTS:
            art = catalog.ALL_ARTIFACTS[dkey]
            d_meta = {"key": dkey, "bytes": art["bytes"], "spec_type": art.get("spec_type", "draft-mtp"), "label": spec.get("drafter_label") or art["local"]}
            if spec.get("family") == "gemma4" and config.gemma_spec_mode == "draft-dflash" and geom.embedding_length == 5376:
                df = catalog.GEMMA_ARTIFACTS["dflash_31b_q8"]
                d_meta = {"key": "dflash_31b_q8", "bytes": df["bytes"], "spec_type": "draft-dflash", "label": "Gemma 4 31B DFlash (Q8_0)"}
            mode = spec.get("spec_type") or auto_gemma_spec_for(d_meta["spec_type"])
            if config.gemma_spec_mode != "auto":
                mode = config.gemma_spec_mode
            return d_meta, mode
        return None, "ngram-mod" if config.gemma_spec_mode == "auto" else config.gemma_spec_mode

    # Local Gemma 4 / Muse Glimmer / Mistral 5 Nano GGUF: auto-pair compatible local drafter if present
    if local_meta and local_meta.get("architecture") in ("gemma4", "muse_glimmer", "museglimmer", "muse-glimmer", "nemochonk") and library is not None:
        matched = library.best_drafter_for(local_meta)
        if matched:
            mode = auto_gemma_spec_for(matched["spec_type"]) if config.gemma_spec_mode == "auto" else config.gemma_spec_mode
            return matched, mode
    return None, "ngram-mod" if config.gemma_spec_mode == "auto" else config.gemma_spec_mode


BASALT_NVFP4_EXPERTS_MIB = 10240 * 27 // 16


def basalt_headroom_mib(loop_mode: str) -> int:
    return 6656 if loop_mode != "off" else 6144


def minimum_second_gpu_free_mib(model_id: str) -> int:
    mid = catalog.resolve_model_id(model_id)
    if basalt_engine.is_glm5(mid) or basalt_engine.is_mxfp8(mid) or basalt_engine.is_mistral5(mid):
        return MIN_BASALT_PEER_FREE_MIB
    return MIN_SECOND_GPU_FREE_MIB


@dataclass(frozen=True)
class _FitRequest:
    """Inputs every engine planner shares. `notes` and `warnings` collect messages for the returned plan."""

    config: Config
    mid: str
    spec: dict
    family: str
    engine: str
    card: dict
    free_mib: float
    total_mib: float
    host_ram_gib: float
    avail_ram_gib: float
    second_card: dict | None
    library: LocalLibrary | None
    extra_vram_reserve_mib: int
    require_split: bool
    llama_kv_fallbacks: dict[str, str]
    notes: list[str]
    warnings: list[str]


def _llama_kv_pair(req: _FitRequest, kv_k: str, kv_v: str) -> tuple[str, str]:
    pair = req.llama_kv_fallbacks.get(kv_k, kv_k), req.llama_kv_fallbacks.get(kv_v, kv_v)
    if pair != (kv_k, kv_v):
        req.notes.append(f"llama.cpp runtime uses {pair[0]}/{pair[1]} KV instead of {kv_k}/{kv_v}")
    supported = kv_for_card(*pair, req.card)
    if supported != pair:
        req.notes.append("NVFP4 KV swapped to Q4_0 on non-Blackwell GPU/backend")
    return supported


def _plan_basalt_muse(req: _FitRequest) -> dict:
    """Basalt Muse Glimmer 1.5 (NVFP4)."""
    config = req.config
    mid = req.mid
    family = req.family
    engine = req.engine
    card = req.card
    free_mib = req.free_mib
    total_mib = req.total_mib
    host_ram_gib = req.host_ram_gib
    second_card = req.second_card
    extra_vram_reserve_mib = req.extra_vram_reserve_mib
    notes = req.notes
    warnings = req.warnings
    spec_pack = basalt_engine.pack_spec(mid)
    blackwell = is_blackwell(card)
    if card and not blackwell:
        warnings.append("Basalt Muse Glimmer 1.5 NVFP4 requires an RTX 50-series Blackwell GPU (sm_120).")
    slots = max(1, min(basalt_engine.MAX_SLOTS, int(config.slots)))
    raw_kv = str(config.basalt_kv or "auto").strip().lower()
    kv_mode = basalt_engine.effective_kv(config, slots, model_id=mid, is_v073=True)
    kv_downgraded = False
    use_split = bool(
        config.second_gpu
        and second_card
        and is_blackwell(second_card)
        and (second_card.get("mem_free") or 0) >= MIN_SECOND_GPU_FREE_MIB
        and (not card or second_card.get("index") != card.get("index"))
    )
    if config.second_gpu and second_card and not is_blackwell(second_card):
        warnings.append(
            f"2nd GPU {second_card.get('name', 'GPU 1')} skipped for Basalt Muse split "
            "(--gpu-mode split requires a Blackwell sm_120 2nd GPU)."
        )
    eff_free_mib = free_mib + (
        float(second_card.get("mem_free") or 0.0) if use_split and second_card else 0.0
    )
    eff_free_gib = eff_free_mib / 1024.0
    single_16g_offload = (not use_split) and total_mib >= 15_000 and total_mib < 22_000

    # Measured from Basalt 0.10.0 `basalt --gpu-plan` on Muse-Glimmer-1.5-30B-NVFP4.basalt:
    # - weights on GPU: 17,162 MiB text/embed/head + 1,826 MiB DFlash-2 = 18,988 MiB (18.54 GiB)
    # - workspace (prompt + batch window scratch): 854 (1 slot), 1,018 (2), 1,082 (3), ~1,146.5 + 0.9*(slots-4)
    # - reserve: --vram-reserve-mib (1024 MiB) + 230 MiB when --vision dynamic is enabled (+1024 MiB per split peer)
    # - kv.full(ctx): kv_base_mib (39 SWA rings + drafter ring) + ctx * bytes_per_tok
    weights_mib = 17_162.0 + (1_826.0 if config.spec_enabled else 0.0)
    if slots <= 1:
        workspace_mib = 854.0
    elif slots == 2:
        workspace_mib = 1_018.0
    elif slots == 3:
        workspace_mib = 1_082.0
    else:
        workspace_mib = 1_146.5 + (slots - 4) * 0.9
    fixed_mib = weights_mib + workspace_mib
    base_reserve_mib = float(spec_pack.get("vram_reserve_mib", 1024))
    vision_reserve_mib = 230.0 if config.vision else 0.0
    split_reserve_mib = base_reserve_mib if use_split else 0.0
    reserve_mib = base_reserve_mib + vision_reserve_mib + split_reserve_mib + float(extra_vram_reserve_mib)
    fit_margin_mib = 256.0  # WDDM / cudaMemGetInfo vs nvidia-smi drift headroom
    # 16 GB Blackwell uses PR #3363 host-RAM layer offload (~12.84 GiB base GPU footprint + 0.5 GiB reserve).
    eff_fixed_mib = (12.84 * 1024.0) if single_16g_offload else fixed_mib
    eff_reserve_mib = (
        (512.0 + vision_reserve_mib + float(extra_vram_reserve_mib))
        if single_16g_offload
        else reserve_mib
    )

    kv_bytes_table = {"nvfp4": 3744, "fp8": 6656, "int8": 7072, "fp16": 13312}
    kv_base_table = {"nvfp4": 227.0, "fp8": 148.5, "int8": 153.5, "fp16": 227.0}
    drafter_ring_delta = 0.0 if config.spec_enabled else 41.2

    def _muse_kv_mib(ctx_tok: int, mode_name: str) -> float:
        bpt = kv_bytes_table.get(mode_name, 7072)
        base = kv_base_table.get(mode_name, 153.5) - drafter_ring_delta
        return base + (ctx_tok * bpt) / (1024.0 ** 2)

    def _muse_total_mib(ctx_tok: int, mode_name: str) -> float:
        return eff_fixed_mib + eff_reserve_mib + _muse_kv_mib(ctx_tok, mode_name)

    def _muse_max_ctx_for(mode_name: str, budget_mib: float, cap_tok: int) -> int:
        bpt = kv_bytes_table.get(mode_name, 7072)
        base = kv_base_table.get(mode_name, 153.5) - drafter_ring_delta
        avail_kv_mib = budget_mib - eff_fixed_mib - eff_reserve_mib - fit_margin_mib - base
        if avail_kv_mib <= 0:
            return 0
        raw_tok = int((avail_kv_mib * (1024.0 ** 2)) / bpt)
        if raw_tok >= cap_tok:
            return cap_tok
        for step_ctx in (
            1_048_576, 786_432, 655_360, 524_288, 393_216,
            262_144, 196_608, 131_072, 98_304, 65_536, 32_768, 16_384, 8_192,
        ):
            if step_ctx <= cap_tok and raw_tok >= step_ctx:
                return step_ctx
        return 0

    req_ctx = int(config.context_size or 0)
    at_mode = str(config.autotune_mode or "balanced").strip().lower()
    default_ctx = 65_536 if (single_16g_offload and at_mode != "max_context") else 1_048_576
    target_ctx = max(8192, min(1_048_576, req_ctx)) if req_ctx > 0 else default_ctx
    vram_insufficient = False
    min_needed_mib = _muse_total_mib(8_192, "nvfp4" if raw_kv == "auto" else kv_mode)

    need_target_mib = _muse_total_mib(target_ctx, kv_mode)
    # When KV is Auto and the preferred mode (int8/fp8) does not fit target_ctx in VRAM,
    # step down to Basalt 0.10.0's native hybrid NVFP4 KV (3.7 KiB/pos) to keep full context.
    if (
        raw_kv == "auto"
        and kv_mode != "nvfp4"
        and (config.fit_context or req_ctx == 0)
        and (need_target_mib + fit_margin_mib) > eff_free_mib
    ):
        orig_kv = kv_mode
        kv_mode = "nvfp4"
        kv_downgraded = True
        notes.append(
            f"Auto-switched Muse KV from {orig_kv.upper()} to NVFP4 (3.7 KiB/pos) "
            f"to fit {target_ctx:,} context in {eff_free_gib:.1f} GiB free VRAM"
        )
        need_target_mib = _muse_total_mib(target_ctx, kv_mode)

    if (need_target_mib + fit_margin_mib) <= eff_free_mib:
        basalt_ctx = target_ctx
    elif config.fit_context or req_ctx == 0:
        fitted_ctx = _muse_max_ctx_for(kv_mode, eff_free_mib, target_ctx)
        if fitted_ctx >= 8_192:
            basalt_ctx = fitted_ctx
            kv_hint = (
                " (select NVFP4 KV for full 1M context)"
                if kv_mode != "nvfp4"
                else ""
            )
            warnings.append(
                f"Fitted Muse context {target_ctx:,} → {fitted_ctx:,} for {kv_mode.upper()} KV "
                f"in {eff_free_gib:.1f} GiB free VRAM{kv_hint}."
            )
        else:
            basalt_ctx = 8_192
            vram_insufficient = True
    else:
        basalt_ctx = target_ctx
        warnings.append(
            f"Auto-fit context is off; requesting {target_ctx:,} tokens with {kv_mode.upper()} KV "
            f"(~{need_target_mib / 1024.0:.1f} GiB needed vs {eff_free_gib:.1f} GiB free)."
        )
        if eff_free_mib < _muse_total_mib(8_192, kv_mode):
            vram_insufficient = True

    kv_gib = round(_muse_kv_mib(basalt_ctx, kv_mode) / 1024.0, 2)
    fixed_gib = round(eff_fixed_mib / 1024.0, 2)
    needed_gib = round(_muse_total_mib(basalt_ctx, kv_mode) / 1024.0, 1)
    min_total_req = float(spec_pack.get("min_total_mib", 15_000))
    min_free_req = float(spec_pack.get("min_free_mib", 11_000))
    ok = (not card) or (
        blackwell
        and total_mib >= min_total_req
        and (free_mib >= min_free_req or use_split)
        and not vram_insufficient
    )
    if single_16g_offload:
        notes.append(
            "16 GB Blackwell single-card host-RAM layer offload (~12.8 GiB VRAM + ~3.5 GiB pinned RAM; requires Basalt 0.10.0 + PR #3363)"
        )
    elif use_split and second_card:
        notes.append(
            f"2-GPU layer split active (--gpu-mode split): {second_card.get('name', 'GPU 1')} "
            f"(~{float(second_card.get('mem_free') or 0) / 1024.0:.1f} GiB free)"
        )
    if config.vision:
        notes.append("Vision & video tower (1.7 GiB) streams from host RAM via --vision dynamic (0 GiB VRAM idle)")
    basalt_spec = basalt_engine.effective_drafter(config, model_id=mid, is_v073=True)
    kv_note = f"{kv_mode.upper()} elastic" + (" batched" if slots > 1 else "")
    notes.insert(
        0,
        f"Basalt Muse Glimmer 1.5 NVFP4 · 30B dense · {slots} slot(s) · {kv_note} KV"
        + (" · DFlash-2 (--spec 16)" if basalt_spec == "dflash2" else " · plain decode"),
    )
    conv_gib = basalt_engine.conversation_cache_gib(config, host_ram_gib, "ram", model_id=mid)
    if conv_gib:
        notes.append(
            f"Conversation cache: {conv_gib} GiB RAM, up to "
            f"{basalt_engine.conversation_cache_slots(conv_gib)} parked conversations"
        )
    return {
        "ok": ok,
        "model_id": mid,
        "family": family,
        "engine": engine,
        "context": basalt_ctx,
        "slots": slots,
        "kv_k": kv_mode,
        "kv_v": kv_mode,
        "kv_label": kv_note,
        "kv_downgraded": kv_downgraded,
        "fixed_gib": round(12.84 if single_16g_offload else fixed_gib, 1),
        "kv_gib": kv_gib,
        "needed_gib": needed_gib,
        "free_gib": round(free_mib / 1024.0, 2),
        "spec_type": basalt_spec,
        "basalt_memory_effective": "ram",
        "basalt_cache_slots": 0,
        "basalt_loop": "off",
        "basalt_kv_effective": kv_mode,
        "basalt_conversation_cache_gib": conv_gib,
        "basalt_v073": True,
        "muse_offload": single_16g_offload,
        "split": use_split,
        "second_gpu": second_card if use_split else None,
        "notes": notes,
        "warnings": warnings,
        "error": "" if ok else (
            "Requires 16 GB+ RTX 50-series Blackwell GPU (sm_120)"
            if not blackwell or total_mib < min_total_req
            else (
                f"Only {eff_free_gib:.1f} GiB VRAM free (Muse Glimmer 1.5 needs >= {min_needed_mib / 1024.0:.1f} GiB for weights + workspace + reserve)"
                if vram_insufficient
                else f"Only {free_mib / 1024:.1f} GiB VRAM free"
            )
        ),
    }


def _plan_basalt_mistral5(req: _FitRequest) -> dict:
    """Basalt Mistral 5 Nano (MXFP4)."""
    config = req.config
    mid = req.mid
    family = req.family
    engine = req.engine
    card = req.card
    free_mib = req.free_mib
    total_mib = req.total_mib
    host_ram_gib = req.host_ram_gib
    avail_ram_gib = req.avail_ram_gib
    second_card = req.second_card
    notes = req.notes
    warnings = req.warnings
    spec_pack = basalt_engine.pack_spec(mid)
    blackwell = is_blackwell(card)
    if card and not blackwell:
        warnings.append("Basalt Mistral 5 Nano MXFP4 requires an RTX 50-series Blackwell GPU (sm_120).")
    slots = max(1, min(basalt_engine.MAX_SLOTS, int(config.slots)))
    kv_mode = basalt_engine.effective_kv(config, slots, model_id=mid, is_v073=True)
    raw_kv = str(config.basalt_kv or "").strip().lower()
    if raw_kv in ("nvfp4", "fp16"):
        notes.append(f"Mistral 5 Nano uses FP8/INT8 KV on Basalt (mapped {raw_kv} -> {kv_mode})")
    use_peer = bool(
        config.second_gpu
        and second_card
        and (second_card.get("mem_free") or 0) >= minimum_second_gpu_free_mib(mid)
        and (not card or second_card.get("index") != card.get("index"))
    )
    mem_mode = config.basalt_memory
    ram_thresh = float(spec_pack.get("ram_thresh_gib", 56.0))
    if mem_mode == "auto":
        effective_mem = "ram" if (host_ram_gib <= 0 or host_ram_gib >= ram_thresh) else "ssd"
    else:
        effective_mem = mem_mode
    if host_ram_gib > 0 and host_ram_gib < ram_thresh:
        warnings.append(
            f"Mistral 5 Nano MXFP4 holds ~46.2 GiB of routed experts in host RAM (detected {host_ram_gib:.0f} GiB); "
            "below 64 GiB RAM, cold experts spill to SSD and slow decode."
        )
    elif avail_ram_gib > 0 and avail_ram_gib < 46.0:
        warnings.append(
            f"Only {avail_ram_gib:.0f} GiB host RAM currently free (~48 GiB ideal for all 46.2 GiB routed experts in RAM)."
        )
    # Basalt mistral5: ~5.9 GiB projections/head + 0.3 GiB MTP non-expert + 0.201 GiB DeltaProduct state/slot.
    proj_gib = 5.9 + (0.3 if config.spec_enabled else 0.0)
    state_gib = 0.201 * slots
    fixed_gib = proj_gib + state_gib
    reserve_gib = float(spec_pack.get("vram_reserve_mib", 512)) / 1024.0
    kv_kib_per_pos = 6.4  # 528 B attn + 132 B indexer per position (both fp8 & int8)
    req_ctx = int(config.context_size or 0)
    at_mode = str(config.autotune_mode or "balanced").strip().lower()
    if req_ctx > 0:
        basalt_ctx = max(8192, min(1_048_576, req_ctx))
    elif at_mode == "max_speed":
        basalt_ctx = 65_536
    elif total_mib >= 27_500:
        basalt_ctx = 1_048_576
    elif total_mib >= 14_500:
        basalt_ctx = 262_144
    else:
        basalt_ctx = 65_536
    kv_gib = (basalt_ctx * kv_kib_per_pos) / (1024.0 ** 2)
    free_gib = free_mib / 1024.0
    primary_gib = fixed_gib + kv_gib + reserve_gib
    avail_experts_gib = max(0.0, free_gib - primary_gib)
    experts_per_layer = min(512, int((avail_experts_gib / 44.6) * 512)) if avail_experts_gib > 0 else 0
    cache_slots = experts_per_layer * 28
    min_total_req = float(spec_pack.get("min_total_mib", 11_500))
    min_free_req = float(spec_pack.get("min_free_mib", 8_500))
    # Peer VRAM can hold hot experts. Projections, KV and reserve still live on the primary.
    min_fit_gib = primary_gib if use_peer else max(primary_gib + 1.5, min_free_req / 1024.0)
    ok = blackwell and total_mib >= min_total_req and free_gib >= min_fit_gib
    needed_gib = round(max(min_fit_gib, primary_gib + min(44.6, avail_experts_gib)), 1)
    if ok and use_peer and second_card:
        notes.append(
            f"2-GPU peer offload active (--gpu-mode peer): {second_card.get('name', 'GPU 1')} "
            f"(~{float(second_card.get('mem_free') or 0) / 1024.0:.1f} GiB free)"
        )
    if config.vision:
        notes.append("Pixtral vision encoder (3.1 GiB) streams from host RAM via --vision dynamic (0 GiB VRAM idle)")
    basalt_spec = basalt_engine.effective_drafter(config, model_id=mid, is_v073=True)
    kv_note = f"{kv_mode.upper()} elastic" + (" batched" if slots > 1 else "")
    notes.insert(
        0,
        f"Basalt Mistral 5 Nano MXFP4 · 95B-A7B MoE · ~{experts_per_layer}/512 hot experts/layer in VRAM · "
        f"{slots} slot(s) · {kv_note} KV"
        + (" · MTP (--spec 4)" if basalt_spec == "mtp" else " · plain decode"),
    )
    conv_gib = basalt_engine.conversation_cache_gib(config, host_ram_gib, effective_mem, model_id=mid)
    if conv_gib:
        notes.append(
            f"Conversation cache: {conv_gib} GiB RAM, up to "
            f"{basalt_engine.conversation_cache_slots(conv_gib)} parked conversations"
        )
    return {
        "ok": ok,
        "model_id": mid,
        "family": family,
        "engine": engine,
        "context": basalt_ctx,
        "slots": slots,
        "kv_k": kv_mode,
        "kv_v": kv_mode,
        "kv_label": kv_note,
        "kv_downgraded": False,
        "fixed_gib": round(fixed_gib, 1),
        "kv_gib": round(kv_gib, 2),
        "needed_gib": needed_gib,
        "free_gib": round(free_gib, 2),
        "spec_type": basalt_spec,
        "basalt_memory_effective": effective_mem,
        "basalt_cache_slots": cache_slots,
        "basalt_experts_per_layer": experts_per_layer,
        "basalt_loop": "off",
        "basalt_kv_effective": kv_mode,
        "basalt_conversation_cache_gib": conv_gib,
        "basalt_v073": True,
        "peer": use_peer,
        "split": use_peer,
        "second_gpu": second_card if use_peer else None,
        "notes": notes,
        "warnings": warnings,
        "error": "" if ok else (
            "Requires 12 GB+ RTX 50-series Blackwell GPU (sm_120)"
            if not blackwell or total_mib < min_total_req
            else f"Only {free_gib:.1f} GiB VRAM free on the primary GPU (need >= {min_fit_gib:.1f} GiB)"
        ),
    }


def _plan_basalt(req: _FitRequest) -> dict:
    """Basalt Qwen4 (NVFP4 / MXFP8 / ISTA) and GLM-5.3 Flash & Steam 320B."""
    config = req.config
    mid = req.mid
    family = req.family
    engine = req.engine
    card = req.card
    free_mib = req.free_mib
    total_mib = req.total_mib
    host_ram_gib = req.host_ram_gib
    avail_ram_gib = req.avail_ram_gib
    second_card = req.second_card
    notes = req.notes
    warnings = req.warnings
    is_mxfp8 = basalt_engine.is_mxfp8(mid)
    is_ista = basalt_engine.is_ista_basalt(mid)
    is_glm5 = basalt_engine.is_glm5(mid)
    is_glm5_exl3 = basalt_engine.is_glm5_exl3(mid)
    is_glm5_hybrid = basalt_engine.is_glm5_exl3_hybrid(mid)
    spec_pack = basalt_engine.pack_spec(mid)
    blackwell = is_blackwell(card)
    if card and not blackwell:
        warnings.append("Basalt requires an RTX 50-series Blackwell GPU (sm_120).")
    mem_mode = config.basalt_memory
    ram_thresh = float(spec_pack.get("ram_thresh_gib", 56.0 if is_mxfp8 else 48.0))
    if is_glm5:
        effective_mem = "ram"
        if is_glm5_hybrid:
            need_total, need_free, need_lbl, variant_lbl = 96.0, 92.0, "96", "EXL3 Hybrid 3.14/2.0"
        elif is_glm5_exl3:
            need_total, need_free, need_lbl, variant_lbl = 120.0, 112.0, "116", "EXL3 3.14bpw"
        else:
            need_total, need_free, need_lbl, variant_lbl = 180.0, 165.0, "168", "NVFP4"
        if host_ram_gib > 0 and host_ram_gib < need_total:
            warnings.append(
                f"{basalt_engine.glm5_name(mid)} {variant_lbl} needs ~{need_lbl} GiB host RAM for routed experts (detected {host_ram_gib:.0f} GiB total)."
            )
        elif avail_ram_gib > 0 and avail_ram_gib < need_free:
            warnings.append(
                f"Only {avail_ram_gib:.0f} GiB host RAM currently free (~{need_lbl} GiB needed for 100% RAM-resident routed experts; close heavy apps/WSL if loading spills)."
            )
    elif mem_mode == "auto":
        effective_mem = "ram" if host_ram_gib >= ram_thresh else "ssd"
    else:
        effective_mem = mem_mode
    if not is_glm5 and effective_mem == "ram" and host_ram_gib > 0 and host_ram_gib < (ram_thresh - 4.0):
        warnings.append(
            f"RAM placement selected with {host_ram_gib:.0f} GiB RAM; >= {ram_thresh:.0f} GiB recommended (use SSD mode if tight)."
        )
    loop_mode = "off" if is_glm5 else config.basalt_loop
    is_v073 = True
    reserve_mib = basalt_headroom_mib(loop_mode)
    cache_slots = (
        max(1, min(10240, (int(free_mib) - reserve_mib) * 16 // 27))
        if (not is_mxfp8 and not is_ista and not is_glm5 and free_mib > reserve_mib)
        else 0
    )
    min_total_req = float(spec_pack.get("min_total_mib", 28_000))
    min_free_req = float(spec_pack.get("min_free_mib", 12_000 if (is_mxfp8 or is_glm5) else 10_000))
    ok = (not card) or (blackwell and free_mib >= min_free_req and total_mib >= min_total_req)
    slots = 1 if is_glm5 else max(1, min(basalt_engine.MAX_SLOTS, int(config.slots)))
    kv_mode = basalt_engine.effective_kv(config, slots, model_id=mid, is_v073=is_v073)
    batched = (not is_glm5) and slots > 1
    kv_note = ("FP16 KDA/MLA" if is_glm5 else f"{kv_mode.upper()} elastic" + (" batched" if batched else ""))
    if is_glm5:
        if is_glm5_hybrid:
            pack_label = "GLM5-Next EXL3 Hybrid (2.30 bpw)"
        elif is_glm5_exl3:
            pack_label = "GLM5-Next EXL3 3.14bpw"
        else:
            pack_label = "GLM5-Next NVFP4"
    elif is_mxfp8:
        pack_label = "MXFP8 8-bit"
    elif basalt_engine.is_nvidia_nvfp4(mid):
        pack_label = "NVIDIA NVFP4 (BF16 PLE)"
    elif mid == basalt_engine.KEY_ISTA_IQ2:
        pack_label = "ISTA IQ2_S"
    elif is_ista:
        pack_label = "ISTA IQ3_XXS"
    else:
        pack_label = "NVFP4"
    eng_ver = "Basalt Loop" if loop_mode != "off" else "Basalt"
    notes.append(f"{eng_ver} {pack_label} · placement: {effective_mem.upper()} · {slots} slot(s) · {kv_note} KV")
    if is_glm5:
        if is_glm5_hybrid:
            notes.append("320B A18B MoE: ~6.6 GiB Q5_K/Q6_K dense + hot EXL3 experts cached in VRAM, 81.9 GiB routed experts in host RAM (EXL3 v8: top 84/288 at 3–4 bpw, cold 2.0 bpw; AVX2 CPU path; requires Basalt 0.9.0-loop2+)")
        elif is_glm5_exl3:
            notes.append("320B A18B MoE: ~6.6 GiB Q5_K/Q6_K dense + hot EXL3 experts cached in VRAM, 107.6 GiB routed experts in host RAM (fits under Windows 50% pin cap on 256 GB RAM; AVX2 CPU path)")
        elif mid == basalt_engine.KEY_GLM_FLASH_NVFP4:
            notes.append("320B A18B MoE: Q8_0 dense layers + hot NVFP4 experts cached in VRAM, 159.5 GiB routed experts in host RAM")
        else:
            notes.append("320B A18B MoE: ~6.0 GiB Q5_K/Q6_K dense + hot NVFP4 experts cached in VRAM, 159.5 GiB routed experts in host RAM")
        notes.append("GLM5-Next allocates internal KDA/MLA caches in FP32; keep --max-context at 32K–64K on 32 GB GPUs to maximize VRAM expert residency.")
        ts = int(getattr(config, "basalt_route_tail_skip", 0) or 0)
        if ts in (6, 7):
            notes.append(f"MoE speed boost active: --route-tail-skip {ts} (opt-in; skips cold tail misses)")
        rp = float(getattr(config, "basalt_route_prior", 0.0) or 0.0)
        if rp > 0.0:
            notes.append(f"MoE routing prior active: --route-prior {rp:g} (opt-in; biases router toward GPU-held experts)")
    elif is_mxfp8:
        notes.append("8-bit MXFP8 experts (~86% GPU + adaptive RAM cache) + Q8_0 dense/PLE (KLD 0.039 · 95.4% Top-1)")
    elif basalt_engine.is_nvidia_nvfp4(mid):
        notes.append(
            "NVIDIA ModelOpt NVFP4 routed experts + BF16 PLE (direct NVMe or >= 64 GiB RAM) + INT8 dense/head + RadixArk DFlash-2"
        )
    elif is_ista:
        notes.append(
            f"Native ISTA GSQ-RCO ({pack_label.replace('ISTA ', '')}) bit-identical routed experts + Q8_0 PLE + Dec-7 MTP"
        )
    if loop_mode != "off":
        lp = basalt_engine.LOOP_PROFILES.get(loop_mode, {})
        notes.append(f"Looped-Qwen4 v2.2 active on Basalt: {lp.get('label', loop_mode)}")
    conv_gib = basalt_engine.conversation_cache_gib(config, host_ram_gib, effective_mem, model_id=mid)
    if conv_gib:
        notes.append(f"Conversation cache: {conv_gib} GiB RAM, up to "
                     f"{basalt_engine.conversation_cache_slots(conv_gib)} parked conversations")
        conv_room = basalt_engine.ram_beside_model_gib(host_ram_gib, effective_mem, model_id=mid)
        if config.basalt_conversation_cache_gib > 0 and host_ram_gib > 0 and conv_gib > conv_room:
            warnings.append(
                f"Conversation cache {conv_gib} GiB is more than the {max(0.0, conv_room):.0f} GiB RAM left beside "
                "the model and a 16 GiB OS headroom; it can crowd out other programs "
                "(Basalt parks only while 2.5 GiB RAM stay free)."
            )
    elif config.basalt_conversation_cache_gib < 0:
        notes.append("Conversation cache: off (host RAM unknown)" if host_ram_gib <= 0
                     else "Conversation cache: off (not enough RAM beside the model)")
    basalt_ctx = basalt_engine.effective_context(config, model_id=mid)
    if is_glm5 and basalt_ctx > 65_536:
        warnings.append(
            f"GLM5-Next --max-context {basalt_ctx:,} exceeds 64K: larger FP32 KDA/MLA cache & indexer scratch reduce VRAM expert cache and prefill speed (64K recommended on 32 GB GPUs)."
        )
    basalt_spec = basalt_engine.effective_drafter(config, model_id=mid, is_v073=is_v073)
    use_peer = bool(
        (is_glm5 or is_mxfp8)
        and config.second_gpu
        and second_card
        and (second_card.get("mem_free") or 0) >= minimum_second_gpu_free_mib(mid)
        and (not card or second_card.get("index") != card.get("index"))
    )
    if use_peer:
        notes.append(
            f"2nd GPU peer active: {second_card.get('name', 'GPU 1')} "
            f"(~{float(second_card.get('mem_free') or 0) / 1024.0:.1f} GiB free VRAM for hot experts + dual PCIe bus)"
        )
        if is_glm5_exl3:
            notes.append("EXL3 peer mode requires Basalt 0.9.0-loop2+ (older runtimes fall back to solo GPU 0).")
    est_need = float(spec_pack.get("est_vram_gib", 29.0 if is_mxfp8 else 26.5))
    min_gib_lbl = "12 GB" if min_total_req <= 11_000 else ("16 GB" if min_total_req <= 15_000 else "32 GB")
    if ok and free_mib > 0:
        needed_gib = round(min(est_need, max(min_free_req, free_mib) / 1024.0), 2)
    elif not ok and blackwell and total_mib >= min_total_req:
        needed_gib = round(min(est_need, min_free_req / 1024.0), 2)
    else:
        needed_gib = est_need
    fixed_gib = (
        round(min(needed_gib, max(6.0, free_mib / 1024.0 - 0.7)), 1)
        if (ok and free_mib)
        else (round(min(est_need, max(8.0, free_mib / 1024.0 - 0.7)), 1) if free_mib else est_need)
    )
    return {
        "ok": ok,
        "model_id": mid,
        "family": family,
        "engine": engine,
        "context": basalt_ctx,
        "slots": slots,
        "kv_k": kv_mode,
        "kv_v": kv_mode,
        "kv_label": kv_note,
        "kv_downgraded": False,
        "fixed_gib": fixed_gib,
        "kv_gib": 0.0,
        "needed_gib": needed_gib,
        "free_gib": round(free_mib / 1024.0, 2),
        "spec_type": basalt_spec,
        "basalt_memory_effective": effective_mem,
        "basalt_cache_slots": cache_slots,
        "basalt_loop": loop_mode,
        "basalt_kv_effective": kv_mode,
        "basalt_conversation_cache_gib": conv_gib,
        "basalt_v073": is_v073,
        "split": use_peer,
        "second_gpu": second_card if use_peer else None,
        "notes": notes,
        "warnings": warnings,
        "error": "" if ok else (f"Requires {min_gib_lbl}+ RTX 50-series Blackwell GPU" if not blackwell or total_mib < min_total_req else f"Only {free_mib / 1024:.1f} GiB VRAM free"),
    }


def _plan_strata(req: _FitRequest) -> dict:
    """Strata on AMD HIP or NVIDIA CUDA."""
    if req.family == "muse":
        return glimmer.plan(req.config, req.mid, req.spec, req.card, host_ram_gib=req.avail_ram_gib or req.host_ram_gib,
                            reserve_mib=req.extra_vram_reserve_mib)
    config = req.config
    mid = req.mid
    card = req.card
    host_ram_gib = req.host_ram_gib
    avail_ram_gib = req.avail_ram_gib
    return strata_engine.plan_strata(
        config,
        mid,
        card,
        host_ram_gib=host_ram_gib,
        avail_ram_gib=avail_ram_gib,
        own_models_dir=config.resolved_models_dir(),
    )


def _plan_llama_qwen4(req: _FitRequest) -> dict:
    """Qwen4 on llama.cpp."""
    config = req.config
    mid = req.mid
    spec = req.spec
    family = req.family
    engine = req.engine
    card = req.card
    free_mib = req.free_mib
    host_ram_gib = req.host_ram_gib
    avail_ram_gib = req.avail_ram_gib
    extra_vram_reserve_mib = req.extra_vram_reserve_mib
    notes = req.notes
    warnings = req.warnings
    if qwen4_engine.is_ista_profile(mid):
        return qwen4_engine.plan_ista(
            config, mid, card,
            host_ram_gib=host_ram_gib,
            avail_ram_gib=avail_ram_gib,
            extra_vram_reserve_mib=extra_vram_reserve_mib,
        )
    prof = qwen4_engine.GGUF_PROFILES[mid]
    q4_mode = config.qwen4_profile
    tuning = prof["modes"][q4_mode]
    slots = max(1, min(tuning.max_slots, int(config.slots)))
    ctx = tuning.slot_context(slots)
    if config.context_size > 0:
        ctx = min(ctx, config.context_size)
    cpu_layers, min_free_mib = qwen4_engine.expert_placement(mid, q4_mode, free_mib if card else None)
    is_nvidia = (card is None) or (card.get("vendor") == "nvidia")
    blackwell_ok = (not spec.get("blackwell_required")) or (card is None) or is_blackwell(card)
    ok = is_nvidia and blackwell_ok and ((not card) or free_mib >= min_free_mib)
    if not is_nvidia:
        warnings.append("Qwen4 llama.cpp b13895-nvfp4kv requires an NVIDIA CUDA GPU.")
    if not blackwell_ok:
        warnings.append("Qwen4 NVFP4 GGUF requires an RTX 50-series Blackwell GPU; use Qwen4 Q4_K_M on non-Blackwell CUDA.")
    if host_ram_gib > 0 and cpu_layers > 0:
        est_ram = round(cpu_layers * prof["expert_layer_mib"] / 1024.0 + 12.0, 1)
        notes.append(f"Dynamic MoE split: {40 - cpu_layers}/40 expert layers on GPU, {cpu_layers}/40 in RAM (~{est_ram:.0f} GiB host RAM)")
        if avail_ram_gib > 0 and avail_ram_gib < est_ram * 0.75:
            warnings.append(f"Low available host RAM ({avail_ram_gib:.0f} GiB free vs ~{est_ram:.0f} GiB needed for CPU experts).")
    notes.append(f"Profile: {q4_mode} · {ctx:,} ctx · {slots} slot(s) · {tuning.kv_label} KV")
    return {
        "ok": ok,
        "model_id": mid,
        "family": family,
        "engine": engine,
        "context": ctx,
        "pool_context": ctx if tuning.shared_pool else ctx * slots,
        "slots": slots,
        "kv_k": tuning.cache_k,
        "kv_v": tuning.cache_v,
        "kv_label": tuning.kv_label,
        "kv_downgraded": False,
        "fixed_gib": round(min_free_mib / 1024.0, 1),
        "kv_gib": 0.0,
        "needed_gib": round(min_free_mib / 1024.0, 1),
        "free_gib": round(free_mib / 1024.0, 2),
        "cpu_layers": cpu_layers,
        "spec_type": "draft-mtp" if (config.spec_enabled and tuning.draft_tokens) else "none",
        "split": False,
        "notes": notes,
        "warnings": warnings,
        "error": "" if ok else (warnings[0] if warnings else f"Needs >= {min_free_mib / 1024:.1f} GiB free VRAM ({free_mib / 1024:.1f} GiB free)"),
    }


def _plan_q27(req: _FitRequest) -> dict:
    """Qwen3.8 on q27."""
    config = req.config
    mid = req.mid
    spec = req.spec
    family = req.family
    engine = req.engine
    card = req.card
    free_mib = req.free_mib
    total_mib = req.total_mib
    notes = req.notes
    warnings = req.warnings
    blackwell = (card is None) or is_blackwell(card)
    target_ctx = min(q27_engine.NATIVE_CONTEXT, config.context_size or q27_engine.NATIVE_CONTEXT)
    kv_type = config.q27_kv
    wp = q27_engine.WEIGHT_PROFILES.get(mid) or q27_engine.WEIGHT_PROFILES["qwen38-gittensor"]
    fit = fit_q27_context(free_mib if card else 31_000.0, mid, max_context=target_ctx, kv_type=kv_type, card=card)
    if not config.fit_context and blackwell and (fit is None or fit["context"] < target_ctx):
        kv_gib = round(q27_kv_pool_bytes(target_ctx, kv_type) / (2 ** 30), 2)
        reserve_gib = float(wp.get("reserve_gib", 17.5))
        fit = {
            "context": target_ctx,
            "kv_gib": kv_gib,
            "fixed_gib": round(reserve_gib, 2),
            "needed_gib": round(reserve_gib + kv_gib + Q27_WDDM_MARGIN_GIB, 2),
            "kv_k": kv_type,
            "kv_v": kv_type,
            "kv_downgraded": False,
            "split": False,
        }
        warnings.append(
            f"Auto-fit context is off; requesting full {target_ctx:,} tokens (~{fit['needed_gib']:.1f} GiB needed vs {free_mib / 1024:.1f} GiB free)."
        )
    if not blackwell:
        warnings.append("q27 0.18.1 native NVFP4 requires an RTX 50-series Blackwell GPU (sm_120, 32 GB).")
    slots = max(1, min(8, int(config.slots)))
    if fit is None:
        return {
            "ok": False,
            "model_id": mid,
            "family": family,
            "engine": engine,
            "context": 0,
            "slots": slots,
            "kv_k": kv_type,
            "kv_v": kv_type,
            "kv_label": kv_type.upper(),
            "fixed_gib": float(wp.get("reserve_gib", 17.5)),
            "kv_gib": 0.0,
            "needed_gib": round(float(wp.get("reserve_gib", 17.5)) + 3.0, 1),
            "free_gib": round(free_mib / 1024.0, 2),
            "spec_type": config.q27_spec if config.spec_enabled else "none",
            "split": False,
            "notes": notes,
            "warnings": warnings,
            "error": warnings[0] if warnings else f"Not enough free VRAM for {spec['short']} ({free_mib / 1024:.1f} GiB free)",
        }
    kv_bytes = q27_estimated_kv_pool_bytes(free_mib if card else 31_000.0, total_mib if card else 32_607.0, float(wp["reserve_gib"]))
    sub_ctx, sub_fits = (
        q27_subagent_context(kv_bytes, fit["context"], kv_type, config.subagent_context)
        if (config.main_first and slots > 1) else (0, False)
    )
    notes.append(f"q27 {q27_engine.Q27_VERSION} · {fit['context']:,} ctx · {kv_type.upper()} KV · {config.q27_spec if config.spec_enabled else 'no spec'}")
    if config.vision:
        notes.append("Vision tower streams from pinned host RAM (0 GiB VRAM)")
    return {
        "ok": True,
        "model_id": mid,
        "family": family,
        "engine": engine,
        "context": fit["context"],
        "slots": slots,
        "subagent_context": sub_ctx,
        "subagent_fits": sub_fits,
        "kv_k": kv_type,
        "kv_v": kv_type,
        "kv_label": kv_type.upper(),
        "kv_downgraded": False,
        "fixed_gib": fit["fixed_gib"],
        "kv_gib": fit["kv_gib"],
        "needed_gib": fit["needed_gib"],
        "free_gib": round(free_mib / 1024.0, 2),
        "spec_type": config.q27_spec if config.spec_enabled else "none",
        "split": False,
        "notes": notes,
        "warnings": warnings,
        "error": "",
    }


def _plan_llama_inkling(req: _FitRequest) -> dict:
    """Inkling 2 Mini on llama.cpp."""
    config = req.config
    mid = req.mid
    spec = req.spec
    family = req.family
    engine = req.engine
    card = req.card
    free_mib = req.free_mib
    total_mib = req.total_mib
    avail_ram_gib = req.avail_ram_gib
    notes = req.notes
    warnings = req.warnings
    slots = max(1, min(4, int(config.slots)))
    kv_explicit = config.kv_cache != "auto" and "/" in config.kv_cache
    default_k, default_v = kv_for_card(spec.get("kv_k", "q8_0"), spec.get("kv_v", "q4_0"), card)
    kv_pair = parse_kv_cache(config.kv_cache, default_k, default_v)
    explicit_ctx = config.context_size > 0
    at_mode = str(config.autotune_mode or "balanced").strip().lower()
    total_gib = total_mib / 1024.0
    tight_vram = (total_gib > 0.0 and total_gib < 14.5) or (free_mib / 1024.0 < 12.2)

    if explicit_ctx:
        target_ctx = min(NATIVE_MAX_CONTEXT, int(config.context_size))
    elif at_mode == "max_context":
        target_ctx = 262_144 if tight_vram else NATIVE_MAX_CONTEXT
        if not kv_explicit:
            kv_pair = kv_for_card("nvfp4", "nvfp4", card)
    elif tight_vram:
        target_ctx = min(65_536, int(spec.get("context", 65_536)))
        if not kv_explicit:
            kv_pair = kv_for_card("nvfp4", "nvfp4", card)
    else:
        target_ctx = int(spec.get("context", 262_144))

    kv_pair = _llama_kv_pair(req, *kv_pair)
    eff_free = free_mib if card else 16_000.0
    has_neural_drafter = bool(config.spec_enabled and spec.get("drafter"))

    def _fit_ink(cpu_n: int, *, use_spec: bool) -> dict | None:
        return fit_inkling_context(
            eff_free, spec,
            target_ctx=target_ctx,
            kv_override=kv_pair,
            kv_explicit=kv_explicit,
            vision=config.vision,
            slots=slots,
            spec_enabled=use_spec,
            card=card,
            cpu_layers=cpu_n,
        )

    def _search_prelude_coda(goal_ctx: int, *, use_spec: bool) -> dict | None:
        best_c: dict | None = None
        for n_cpu in range(0, INK_MAX_AUTO_CPU_BLOCKS + 1):
            cand = _fit_ink(n_cpu, use_spec=use_spec)
            if cand is None:
                continue
            if cand["context"] >= goal_ctx:
                return cand
            if best_c is None or cand["context"] > best_c["context"]:
                best_c = cand
        return best_c

    fit = _fit_ink(0, use_spec=config.spec_enabled)
    drafter_dropped = False

    if config.fit_context:
        goal_ctx = (
            target_ctx if (explicit_ctx or at_mode == "max_context")
            else min(target_ctx, 65_536)
        )
        need_offload = (
            fit is None
            or fit["context"] < goal_ctx
        )
        if need_offload:
            offloaded = _search_prelude_coda(goal_ctx, use_spec=config.spec_enabled)
            if offloaded is not None and (fit is None or offloaded["context"] > fit["context"]):
                fit = offloaded

        # Automatic drafter fallback (DFlash2 -> zero-VRAM ngram-mod) when tight VRAM still fails
        # or prevents reaching the requested / max_context goal even after Prelude+Coda offload.
        if has_neural_drafter and (
            fit is None
            or ((at_mode == "max_context" or explicit_ctx) and fit["context"] < goal_ctx)
            or (fit["context"] < MIN_COMFORT_CONTEXT)
        ):
            no_draft = _search_prelude_coda(goal_ctx, use_spec=False)
            if no_draft is not None and (
                fit is None
                or (fit["context"] < goal_ctx and no_draft["context"] >= goal_ctx)
                or (fit["context"] < MIN_COMFORT_CONTEXT and no_draft["context"] > fit["context"])
            ):
                fit = no_draft
                drafter_dropped = True

    if not config.fit_context and (fit is None or fit["context"] < target_ctx):
        b, ub = inkling_effective_batch_sizes(spec, target_ctx)
        weight_bytes = catalog.ALL_ARTIFACTS[spec["target"]]["bytes"] if spec.get("target") in catalog.ALL_ARTIFACTS else int(spec.get("bytes") or 0)
        drafter_key = spec.get("drafter") if config.spec_enabled else None
        drafter_bytes = catalog.ALL_ARTIFACTS[drafter_key]["bytes"] if drafter_key in catalog.ALL_ARTIFACTS else 0
        runtime = (INK_RUNTIME_SHORT_CTX_GIB if target_ctx <= 65_536 else INK_RUNTIME_BASE_GIB) + (1.75 * ((ub - 512) / 512.0) if ub > 512 else 0.0)
        if drafter_bytes:
            runtime += INK_DRAFTER_RUNTIME_GIB
        if config.vision:
            runtime += INK_VISION_RUNTIME_GIB
        runtime += max(0, slots - 1) * INK_EXTRA_SLOT_GIB
        fixed_gib = (weight_bytes + drafter_bytes) / (1024 ** 3) + runtime
        dflash2 = config.spec_enabled and ("dflash" in str(spec.get("spec_type") or "").lower())
        kv_gib = (target_ctx * inkling_kv_bytes_per_token(kv_pair[0], kv_pair[1], dflash2=dflash2)) / (1024 ** 3)
        headroom = INK_OS_HEADROOM_WIN_GIB if os.name == "nt" else INK_OS_HEADROOM_LINUX_GIB
        fit = {
            "context": target_ctx,
            "kv_gib": round(kv_gib, 2),
            "fixed_gib": round(fixed_gib, 2),
            "needed_gib": round(fixed_gib + kv_gib + headroom, 2),
            "kv_k": kv_pair[0],
            "kv_v": kv_pair[1],
            "kv_downgraded": False,
            "batch_size": b,
            "ubatch_size": ub,
            "cpu_layers": 0,
            "cpu_moe_blocks": (),
            "gpu_expert_pct": 100,
            "offload_gib": 0.0,
            "split": False,
        }
        warnings.append(
            f"Auto-fit context is off; forcing {target_ctx:,} tokens (~{fit['needed_gib']:.1f} GiB needed vs {free_mib / 1024:.1f} GiB free)."
        )
    if fit is None:
        return {
            "ok": False,
            "model_id": mid,
            "family": family,
            "engine": engine,
            "context": 0,
            "slots": slots,
            "kv_k": kv_pair[0],
            "kv_v": kv_pair[1],
            "kv_label": f"{kv_pair[0]}/{kv_pair[1]}",
            "fixed_gib": round(spec.get("bytes", 0) / (1024 ** 3) + INK_RUNTIME_BASE_GIB, 2),
            "kv_gib": 0.0,
            "needed_gib": round(spec.get("bytes", 0) / (1024 ** 3) + INK_RUNTIME_BASE_GIB + 1.5, 2),
            "free_gib": round(free_mib / 1024.0, 2),
            "cpu_layers": 0,
            "cpu_moe_blocks": (),
            "gpu_expert_pct": 0,
            "spec_type": spec.get("spec_type", "none") if config.spec_enabled else "none",
            "drafter_dropped": False,
            "split": False,
            "notes": notes,
            "warnings": warnings,
            "error": f"Not enough free VRAM for {spec['short']} ({free_mib / 1024:.1f} GiB free)",
        }
    if not config.spec_enabled:
        spec_type = "none"
    elif drafter_dropped:
        spec_type = "ngram-mod"
        notes.append("DFlash2 drafter skipped to preserve context/VRAM; using zero-VRAM ngram-mod")
    else:
        spec_type = str(spec.get("spec_type") or "none")
    cpu_layers = int(fit.get("cpu_layers") or 0)
    cpu_moe_blocks = tuple(fit.get("cpu_moe_blocks") or ())
    gpu_pct = int(fit.get("gpu_expert_pct") if fit.get("gpu_expert_pct") is not None else 100)
    if cpu_layers > 0:
        pre_n = sum(1 for b_idx in cpu_moe_blocks if b_idx < 6)
        coda_n = sum(1 for b_idx in cpu_moe_blocks if b_idx >= 18)
        where = f"{pre_n} Prelude" + (f" + {coda_n} Coda" if coda_n else "")
        notes.append(
            f"Looped-aware MoE offload: {where} block(s) in RAM ({gpu_pct}% GPU); "
            "all 12 Loop Core blocks (blk.6..17, 3× compute) stay 100% on GPU"
        )
        offload_gib = float(fit.get("offload_gib") or 0.0)
        if avail_ram_gib > 0 and avail_ram_gib < offload_gib + 2.0:
            warnings.append(
                f"Low available host RAM ({avail_ram_gib:.1f} GiB free vs ~{offload_gib:.1f} GiB offloaded MoE blocks)."
            )
    if fit.get("kv_downgraded"):
        notes.append(f"KV cache stepped down to {fit['kv_k']}/{fit['kv_v']} to fit {fit['context']:,} tokens")
    if "dflash" in spec_type.lower():
        notes.append("DFlash2 draft KV pinned to F16/F16 (+26.8% draft acceptance)")
    sub_ctx, sub_fits = compute_subagent_context(fit["context"], slots, config.main_first, config.subagent_context)
    default_draft_n = DEFAULT_NGRAM_DRAFT_TOKENS if drafter_dropped else int(spec.get("draft_n_max", 7))
    return {
        "ok": True,
        "model_id": mid,
        "family": family,
        "engine": engine,
        "context": fit["context"],
        "slots": slots,
        "subagent_context": sub_ctx,
        "subagent_fits": sub_fits,
        "kv_k": fit["kv_k"],
        "kv_v": fit["kv_v"],
        "kv_label": f"{fit['kv_k']}/{fit['kv_v']}",
        "kv_downgraded": fit["kv_downgraded"],
        "batch_size": fit["batch_size"],
        "ubatch_size": fit["ubatch_size"],
        "fixed_gib": fit["fixed_gib"],
        "kv_gib": fit["kv_gib"],
        "needed_gib": fit["needed_gib"],
        "free_gib": round(free_mib / 1024.0, 2),
        "cpu_layers": cpu_layers,
        "cpu_moe_blocks": cpu_moe_blocks,
        "gpu_expert_pct": gpu_pct,
        "spec_type": spec_type,
        "drafter_dropped": drafter_dropped,
        "draft_max": config.draft_tokens or default_draft_n,
        "split": False,
        "notes": notes,
        "warnings": warnings,
        "error": "",
    }


def _plan_llama_mistral5(req: _FitRequest) -> dict:
    """Mistral 5 Nano GGUFs: 40 blocks / 28 MoE layers with dynamic CPU MoE offload."""
    config = req.config
    mid = req.mid
    spec = req.spec
    family = req.family
    engine = req.engine
    card = req.card
    free_mib = req.free_mib
    host_ram_gib = req.host_ram_gib
    avail_ram_gib = req.avail_ram_gib
    second_card = req.second_card
    library = req.library
    notes = req.notes
    warnings = req.warnings
    slots = max(1, min(4, int(config.slots)))
    local_meta = spec.get("local_meta")
    geom = catalog.geometry_for_model(mid, local_meta)
    weight_bytes = int(local_meta["bytes"]) if local_meta else int(catalog.ALL_ARTIFACTS[spec["target"]]["bytes"])
    weight_gib = weight_bytes / (1024.0 ** 3)
    trunk_gib = min(weight_gib, float(spec.get("trunk_gib") or 5.3))
    n_moe_layers = len(llamacpp_engine.NEMOCHONK_MOE_BLOCKS)
    moe_total_gib = max(0.0, weight_gib - trunk_gib)
    moe_layer_gib = moe_total_gib / n_moe_layers if n_moe_layers else 0.0

    drafter_meta, spec_type = _resolve_gemma_drafter(config, mid, spec, geom, library)
    drafter_bytes = int(drafter_meta["bytes"]) if drafter_meta else 0
    drafter_gib = (drafter_bytes / (1024.0 ** 3) + 0.35) if (config.spec_enabled and drafter_bytes > 0) else 0.0

    mmproj_bytes = 0
    if spec.get("mmproj") and spec["mmproj"] in catalog.ALL_ARTIFACTS:
        mmproj_bytes = int(catalog.ALL_ARTIFACTS[spec["mmproj"]]["bytes"])
    elif local_meta and library is not None:
        mm = library.best_mmproj_for(local_meta)
        if mm:
            mmproj_bytes = int(mm["bytes"])
    vision_gib = ((mmproj_bytes / (1024.0 ** 3)) + 0.35) if (config.vision and mmproj_bytes > 0) else 0.0

    kv_explicit = config.kv_cache != "auto" and "/" in config.kv_cache
    default_k, default_v = kv_for_card(spec.get("kv_k", "q8_0"), spec.get("kv_v", "q8_0"), card)
    kv_k, kv_v = parse_kv_cache(config.kv_cache, default_k, default_v)

    use_split = bool(
        config.second_gpu
        and second_card
        and (second_card.get("mem_free") or 0) >= MIN_SECOND_GPU_FREE_MIB
        and (not card or second_card.get("index") != card.get("index"))
    )
    eff_free_gib = (free_mib / 1024.0 if card else 30.0) + (
        float(second_card.get("mem_free") or 0.0) / 1024.0 if (use_split and second_card) else 0.0
    )
    if use_split and second_card:
        sec_total_gib = float(second_card.get("mem_total") or second_card.get("mem_free") or 0.0) / 1024.0
        headroom_gib = 2 * SPLIT_FIT_TARGET_MIB / 1024.0 + SPLIT_LAYER_MARGIN_GIB
        split_overhead_gib = SPLIT_BASE_GIB + GEMMA_RUNTIME_CARD_FRACTION * sec_total_gib
    else:
        headroom_gib = 1.15 if os.name == "nt" else 0.45
        split_overhead_gib = 0.0
    runtime_gib = 1.25 + 0.21 * slots + 0.25 * max(0, slots - 1) + split_overhead_gib

    at_mode = str(config.autotune_mode or "balanced").strip().lower()
    explicit_ctx = int(config.context_size or 0) > 0
    if explicit_ctx:
        target_ctx = max(8192, min(1_048_576, int(config.context_size)))
    elif at_mode == "max_context":
        target_ctx = 1_048_576 if eff_free_gib >= 20.0 else 524_288
        if not kv_explicit:
            kv_k, kv_v = kv_for_card("q4_0", "q4_0", card)
    elif at_mode == "max_speed":
        target_ctx = 65_536
    else:
        target_ctx = int(spec.get("context") or 262_144)

    kv_k, kv_v = _llama_kv_pair(req, kv_k, kv_v)
    if use_split:
        kv_k, kv_v = kv_for_card(kv_k, kv_v, second_card)

    def _m5_kv_bpt(ck: str, cv: str) -> float:
        bpt_map = {"f16": 10_240.0, "bf16": 10_240.0, "q8_0": 6_554.0, "f8_e4m3": 6_554.0, "q4_0": 4_096.0, "nvfp4": 4_096.0}
        return 0.5 * (bpt_map.get(ck, 6_554.0) + bpt_map.get(cv, 6_554.0))

    def _cpu_layers_for(ctx_val: int, ck: str, cv: str, d_gib: float) -> tuple[int, float, float]:
        kv_g = (ctx_val * _m5_kv_bpt(ck, cv)) / (1024.0 ** 3)
        base_gpu = trunk_gib + runtime_gib + vision_gib + d_gib
        avail_for_moe = eff_free_gib - base_gpu - kv_g - headroom_gib
        if avail_for_moe < 0.0:
            return n_moe_layers + 1, base_gpu, kv_g
        if moe_layer_gib <= 0.0 or avail_for_moe >= moe_total_gib:
            return 0, base_gpu + moe_total_gib, kv_g
        fit_layers = min(n_moe_layers, int(avail_for_moe / moe_layer_gib))
        cpu_n = max(0, n_moe_layers - fit_layers)
        return cpu_n, base_gpu + fit_layers * moe_layer_gib, kv_g

    # Decide whether standalone 3.53 GB MTP drafter stays active or yields VRAM for MoE layers.
    drafter_dropped = False
    eff_drafter_gib = drafter_gib
    cpu_n_with, fixed_with, kv_with = _cpu_layers_for(target_ctx, kv_k, kv_v, drafter_gib)
    cpu_n_no, fixed_no, kv_no = _cpu_layers_for(target_ctx, kv_k, kv_v, 0.0)
    if drafter_gib > 0.0 and (
        cpu_n_with > n_moe_layers
        or (cpu_n_no == 0 and cpu_n_with > 0)
        or (cpu_n_with - cpu_n_no >= 3)
    ):
        drafter_dropped = True
        eff_drafter_gib = 0.0
        cpu_layers, fixed_gib, kv_gib = cpu_n_no, fixed_no, kv_no
    else:
        cpu_layers, fixed_gib, kv_gib = cpu_n_with, fixed_with, kv_with

    # If tight VRAM still exceeds all 28 MoE layers offloaded, step context down if fit_context is on.
    kv_downgraded = False
    if cpu_layers > n_moe_layers and config.fit_context:
        if not kv_explicit and (kv_k != "q4_0" or kv_v != "q4_0"):
            kv_k, kv_v = "q4_0", "q4_0"
            kv_downgraded = True
        step_candidates = (target_ctx,) + tuple(
            s for s in (1_048_576, 524_288, 262_144, 131_072, 65_536, 32_768, 16_384, 8_192)
            if s < target_ctx
        )
        for step_ctx in step_candidates:
            c_n, f_g, k_g = _cpu_layers_for(step_ctx, kv_k, kv_v, eff_drafter_gib)
            if c_n <= n_moe_layers:
                target_ctx, cpu_layers, fixed_gib, kv_gib = step_ctx, c_n, f_g, k_g
                break

    ok = cpu_layers <= n_moe_layers
    if not ok:
        min_trunk_req = round(trunk_gib + runtime_gib + vision_gib + headroom_gib + 0.5, 1)
        return {
            "ok": False,
            "model_id": mid,
            "family": family,
            "engine": engine,
            "context": 0,
            "slots": slots,
            "kv_k": kv_k,
            "kv_v": kv_v,
            "kv_label": f"{kv_k}/{kv_v}",
            "fixed_gib": round(trunk_gib + runtime_gib, 1),
            "kv_gib": 0.0,
            "needed_gib": min_trunk_req,
            "free_gib": round(free_mib / 1024.0, 2),
            "cpu_layers": n_moe_layers,
            "gpu_expert_pct": 0,
            "spec_type": "none",
            "drafter_dropped": drafter_dropped,
            "split": use_split,
            "notes": notes,
            "warnings": warnings,
            "error": f"Not enough free VRAM for Mistral 5 Nano trunk ({eff_free_gib:.1f} GiB free, need >= {min_trunk_req:.1f} GiB)",
        }

    gpu_pct = round(100 * (n_moe_layers - cpu_layers) / n_moe_layers) if n_moe_layers else 100
    offload_gib = round(cpu_layers * moe_layer_gib, 1)
    if not config.spec_enabled:
        eff_spec = "none"
    elif drafter_dropped:
        eff_spec = "ngram-mod"
        notes.append("Standalone L40 MTP (3.53 GB) skipped to keep more MoE layers in VRAM; using zero-VRAM ngram-mod")
    else:
        eff_spec = str(spec_type or "ngram-mod")

    if use_split and second_card:
        notes.append(
            f"2-GPU layer split active (--split-mode layer --fit on): {second_card.get('name', 'GPU 1')} "
            f"(~{float(second_card.get('mem_free') or 0) / 1024.0:.1f} GiB free)"
        )
    if cpu_layers > 0:
        if use_split:
            notes.append(
                f"2-GPU --fit on overflow: ~{cpu_layers}/{n_moe_layers} MoE blocks in host RAM (~{offload_gib:.1f} GiB), "
                f"~{n_moe_layers - cpu_layers}/{n_moe_layers} ({gpu_pct}%) + trunk across both GPUs"
            )
        else:
            notes.append(
                f"Dynamic MoE offload: {cpu_layers}/{n_moe_layers} MoE blocks in host RAM (~{offload_gib:.1f} GiB), "
                f"{n_moe_layers - cpu_layers}/{n_moe_layers} ({gpu_pct}%) + all dense/attn/GDP layers on GPU"
            )
        if host_ram_gib > 0 and host_ram_gib < offload_gib + 6.0:
            warnings.append(
                f"Host RAM ({host_ram_gib:.0f} GiB) is tight for ~{offload_gib:.1f} GiB offloaded MoE layers; "
                "close heavy apps or choose a smaller 2-bit quant."
            )
        elif avail_ram_gib > 0 and avail_ram_gib < offload_gib + 2.0:
            warnings.append(
                f"Low available host RAM ({avail_ram_gib:.1f} GiB free vs ~{offload_gib:.1f} GiB offloaded MoE blocks)."
            )
    elif not use_split:
        notes.append("100% VRAM resident (all 28/28 MoE layers + dense/attn/GDP layers on GPU, 0 CPU offload)")

    if kv_downgraded:
        notes.append(f"KV stepped down to {kv_k}/{kv_v} to fit {target_ctx:,} tokens")
    if config.vision and mmproj_bytes > 0:
        notes.append(f"Pixtral vision projector loaded (~{mmproj_bytes / (1024.0 ** 3):.1f} GiB)")

    needed_gib = round(fixed_gib + kv_gib + headroom_gib, 1)
    sub_ctx, sub_fits = compute_subagent_context(target_ctx, slots, config.main_first, config.subagent_context)
    default_draft_n = DEFAULT_NGRAM_DRAFT_TOKENS if eff_spec == "ngram-mod" else int(spec.get("draft_n_max") or 3)
    return {
        "ok": True,
        "model_id": mid,
        "family": family,
        "engine": engine,
        "context": target_ctx,
        "slots": slots,
        "subagent_context": sub_ctx,
        "subagent_fits": sub_fits,
        "kv_k": kv_k,
        "kv_v": kv_v,
        "kv_label": f"{kv_k}/{kv_v}",
        "kv_downgraded": kv_downgraded,
        "batch_size": int(spec.get("batch_size") or 2048),
        "ubatch_size": int(spec.get("ubatch_size") or 512),
        "fixed_gib": round(fixed_gib, 1),
        "kv_gib": round(kv_gib, 2),
        "needed_gib": needed_gib,
        "free_gib": round(free_mib / 1024.0, 2),
        "cpu_layers": cpu_layers,
        "gpu_expert_pct": gpu_pct,
        "offload_gib": offload_gib,
        "spec_type": eff_spec,
        "drafter": None if (drafter_dropped or not config.spec_enabled) else drafter_meta,
        "drafter_dropped": drafter_dropped,
        "draft_max": config.draft_tokens or default_draft_n,
        "split": use_split,
        "second_gpu": second_card if use_split else None,
        "notes": notes,
        "warnings": warnings,
        "error": "",
    }


def _plan_llama_gguf(req: _FitRequest) -> dict:
    """Gemma 4, Muse Glimmer 1.5 GGUFs and generic local GGUFs on llama.cpp."""
    config = req.config
    mid = req.mid
    spec = req.spec
    family = req.family
    engine = req.engine
    card = req.card
    free_mib = req.free_mib
    total_mib = req.total_mib
    second_card = req.second_card
    library = req.library
    require_split = req.require_split
    notes = req.notes
    warnings = req.warnings
    slots = max(1, min(4, int(config.slots)))
    local_meta = spec.get("local_meta")
    geom = catalog.geometry_for_model(mid, local_meta)
    weight_bytes = int(local_meta["bytes"]) if local_meta else int(catalog.ALL_ARTIFACTS[spec["target"]]["bytes"])
    if spec.get("lora") and spec["lora"] in catalog.ALL_ARTIFACTS:
        weight_bytes += int(catalog.ALL_ARTIFACTS[spec["lora"]]["bytes"])
    drafter_meta, spec_type = _resolve_gemma_drafter(config, mid, spec, geom, library)
    drafter_bytes = int(drafter_meta["bytes"]) if drafter_meta else 0
    drafter_type = str(drafter_meta.get("spec_type") or "") if drafter_meta else ""

    mmproj_bytes = 0
    if spec.get("mmproj") and spec["mmproj"] in catalog.ALL_ARTIFACTS:
        mmproj_bytes = int(catalog.ALL_ARTIFACTS[spec["mmproj"]]["bytes"])
    elif local_meta and library is not None:
        mm = library.best_mmproj_for(local_meta)
        if mm:
            mmproj_bytes = int(mm["bytes"])

    kv_explicit = config.kv_cache != "auto" and "/" in config.kv_cache
    if spec.get("kv_k") and spec.get("kv_v"):
        default_k, default_v = kv_for_card(spec["kv_k"], spec["kv_v"], card)
    else:
        default_k, default_v = recommend_kv_for_local(weight_bytes, geom, card)
    kv_k, kv_v = parse_kv_cache(config.kv_cache, default_k, default_v)

    b, ub = gemma_default_batch_sizes(spec if not spec.get("is_local") else None, geom)
    target_ctx = config.context_size if config.context_size > 0 else int(spec.get("context", geom.context_length or GEMMA_NATIVE_MAX_CONTEXT))
    if config.context_size == 0 and config.autotune_mode == "max_context":
        target_ctx = max(target_ctx, int(geom.context_length or GEMMA_NATIVE_MAX_CONTEXT))
        if not kv_explicit:
            kv_k, kv_v = kv_for_card("nvfp4", "nvfp4", card)
    kv_k, kv_v = _llama_kv_pair(req, kv_k, kv_v)
    if family == "gemma4" and drafter_bytes > 0 and "mtp" in spec_type and breaks_mtp_drafter(kv_k, kv_v, card):
        warnings.append("FP8 KV breaks Gemma 4 MTP drafter acceptance on RTX 50-series; switch KV to Auto, Q8_0/NVFP4, or F16.")

    context_explicit = config.context_size > 0
    eff_free = free_mib if card else 31_000.0
    card_total = total_mib if card else 32_607.0
    fp4 = has_fp4(card) if card else True

    def _run_fit(d_bytes: int, d_type: str, peer: dict | None = None) -> dict | None:
        peer_free = float(peer["mem_free"]) if peer else 0.0
        peer_total = float(peer.get("mem_total") or peer_free) if peer else None
        fit_k, fit_v = kv_for_card(kv_k, kv_v, peer)
        return fit_gemma_for_model(
            eff_free + peer_free, weight_bytes, geom,
            target_ctx=target_ctx,
            kv_k=fit_k, kv_v=fit_v, kv_explicit=kv_explicit,
            drafter_bytes=d_bytes, drafter_type=d_type,
            mmproj_bytes=mmproj_bytes, vision=config.vision,
            slots=slots, batch_size=b, ubatch_size=ub,
            card_total_mib=card_total, second_card_total_mib=peer_total,
            fp4_kv=fp4 and (peer is None or has_fp4(peer)),
        )

    fit = _run_fit(drafter_bytes, drafter_type)
    dropped_drafter = False
    used_second_gpu = False
    split_reason = ""

    # Check if optional 2nd GPU split helps when enabled
    if config.second_gpu and second_card and (second_card.get("mem_free") or 0) >= MIN_SECOND_GPU_FREE_MIB:
        fit_both = _run_fit(drafter_bytes, drafter_type, peer=second_card)
        split_reason = second_gpu_reason(fit, fit_both, target_ctx, context_explicit)
        if require_split:
            split_reason = "explicit placement"
        if split_reason and fit_both is not None:
            fit = fit_both
            used_second_gpu = True
            notes.append(f"2-GPU layer split active ({split_reason})")
            kv_k, kv_v = kv_for_card(kv_k, kv_v, second_card)

    # Check drafter tradeoff if single-GPU fit is tight or impossible
    if drafter_bytes > 0 and not used_second_gpu and config.gemma_spec_mode == "auto":
        fit_no_draft = _run_fit(0, "")
        tradeoff = drafter_tradeoff(fit, fit_no_draft, target_ctx, context_explicit)
        if tradeoff and fit_no_draft is not None:
            fit = fit_no_draft
            dropped_drafter = True
            spec_type = "ngram-mod"
            drafter_meta = None
            drafter_bytes, drafter_type = 0, ""
            notes.append(f"Drafter skipped: {tradeoff}; using zero-VRAM ngram-mod")

    if not config.fit_context and (fit is None or fit["context"] < target_ctx):
        fixed_gib = gemma_fixed_vram_gib(
            weight_bytes, geom, drafter_bytes=drafter_bytes, drafter_type=drafter_type,
            mmproj_bytes=mmproj_bytes, vision=config.vision, slots=slots, ubatch_size=ub,
            card_total_mib=card_total,
        )
        extra_bpt = gemma_drafter_bytes_per_token(geom, kv_k, kv_v, drafter_type, ub)
        kv_gib = gemma_estimate_kv_gib(geom, target_ctx, kv_k, kv_v, slots=slots, ubatch_size=ub) + target_ctx * extra_bpt / (1024 ** 3)
        headroom = OS_HEADROOM_WIN_GIB if os.name == "nt" else OS_HEADROOM_LINUX_GIB
        fit = {
            "context": target_ctx,
            "kv_gib": round(kv_gib, 2),
            "fixed_gib": round(fixed_gib, 2),
            "needed_gib": round(fixed_gib + kv_gib + headroom, 2),
            "kv_k": kv_k,
            "kv_v": kv_v,
            "kv_downgraded": False,
            "batch_size": b,
            "ubatch_size": ub,
            "split": used_second_gpu,
        }
        warnings.append(
            f"Auto-fit context is off; forcing {target_ctx:,} tokens (~{fit['needed_gib']:.1f} GiB needed vs {free_mib / 1024:.1f} GiB free)."
        )

    if fit is None:
        return {
            "ok": False,
            "model_id": mid,
            "family": family,
            "engine": engine,
            "context": 0,
            "slots": slots,
            "kv_k": kv_k,
            "kv_v": kv_v,
            "kv_label": f"{kv_k}/{kv_v}",
            "fixed_gib": round(gemma_fixed_vram_gib(weight_bytes, geom, drafter_bytes=drafter_bytes, drafter_type=drafter_type, mmproj_bytes=mmproj_bytes, vision=config.vision, slots=slots, card_total_mib=card_total), 2),
            "kv_gib": 0.0,
            "needed_gib": round(gemma_fixed_vram_gib(weight_bytes, geom, drafter_bytes=drafter_bytes, drafter_type=drafter_type, mmproj_bytes=mmproj_bytes, vision=config.vision, slots=slots, card_total_mib=card_total) + 1.2, 2),
            "free_gib": round(free_mib / 1024.0, 2),
            "spec_type": spec_type,
            "split": False,
            "notes": notes,
            "warnings": warnings,
            "error": f"Not enough free VRAM for {spec['short']} ({free_mib / 1024:.1f} GiB free)",
        }

    if fit.get("kv_downgraded"):
        notes.append(f"KV stepped down to {fit['kv_k']}/{fit['kv_v']} to fit {fit['context']:,} tokens")
    if family == "muse":
        tuning = {}
        default_draft_max = (
            int(spec.get("draft_n_max") or 16)
            if "dflash" in spec_type
            else DEFAULT_NGRAM_DRAFT_TOKENS
        )
        if "dflash" in spec_type.lower():
            notes.append("Meta DFlash-2 draft KV pinned to F16/F16 (up to 16 draft tokens/round)")
        if spec.get("lora"):
            notes.append("LoRA adapter active: Fable 5.1 Coder Distill (~210 MB)")
    else:
        tuning = config.resolve_gemma_tuning(spec.get("default_profile", "gemma4-balanced"), local_meta=local_meta)
        default_draft_max = 6 if tuning.get("profile") == "gemma4-coding" else (
            DEFAULT_DFLASH_DRAFT_TOKENS if "dflash" in spec_type else (
                DEFAULT_MTP_DRAFT_TOKENS if "mtp" in spec_type else DEFAULT_NGRAM_DRAFT_TOKENS
            )
        )
    sub_ctx, sub_fits = compute_subagent_context(fit["context"], slots, config.main_first, config.subagent_context)
    return {
        "ok": True,
        "model_id": mid,
        "family": family,
        "engine": engine,
        "context": fit["context"],
        "slots": slots,
        "subagent_context": sub_ctx,
        "subagent_fits": sub_fits,
        "kv_k": fit["kv_k"],
        "kv_v": fit["kv_v"],
        "kv_label": f"{fit['kv_k']}/{fit['kv_v']}",
        "kv_downgraded": fit["kv_downgraded"],
        "batch_size": fit["batch_size"],
        "ubatch_size": fit["ubatch_size"],
        "fixed_gib": fit["fixed_gib"],
        "kv_gib": fit["kv_gib"],
        "needed_gib": fit["needed_gib"],
        "free_gib": round(free_mib / 1024.0, 2),
        "spec_type": spec_type,
        "drafter": drafter_meta,
        "drafter_dropped": dropped_drafter,
        "draft_max": config.draft_tokens or default_draft_max,
        "tuning": tuning,
        "split": used_second_gpu,
        "second_gpu": second_card if used_second_gpu else None,
        "notes": notes,
        "warnings": warnings,
        "error": "",
    }


_ENGINE_PLANNERS = {
    "basalt": _plan_basalt,
    "strata": _plan_strata,
    "llama_qwen4": _plan_llama_qwen4,
    "q27": _plan_q27,
    "llama_inkling": _plan_llama_inkling,
    "llama_mistral5": _plan_llama_mistral5,
}


def plan_fit(
    config: Config,
    model_id: str,
    card: dict | None,
    *,
    host_ram_gib: float = 0.0,
    avail_ram_gib: float = 0.0,
    second_card: dict | None = None,
    library: LocalLibrary | None = None,
    extra_vram_reserve_mib: int = 0,
    require_split: bool = False,
    backend: str | None = None,
    server_bin: Path | None = None,
) -> dict:
    """Compute the launch plan and VRAM budget. Supply the backend for runtime-aware KV sizing."""
    mid = catalog.resolve_model_id(model_id)
    spec = catalog.get_model(mid, library)
    if spec is None:
        return {"ok": False, "model_id": mid, "error": f"Unknown model: {model_id}"}
    config = config.for_model(mid)

    family = spec["family"]
    engine = spec["engine"]
    if card is None:
        return {
            "ok": False,
            "model_id": mid,
            "family": family,
            "engine": engine,
            "context": 0,
            "slots": max(1, int(config.slots)),
            "kv_k": "",
            "kv_v": "",
            "kv_label": "auto",
            "kv_downgraded": False,
            "fixed_gib": round(float(spec.get("vram_gib") or 0.0), 1),
            "kv_gib": 0.0,
            "needed_gib": round(float(spec.get("vram_gib") or 0.0), 1),
            "free_gib": 0.0,
            "spec_type": "none",
            "split": False,
            "notes": [],
            "warnings": ["No GPU detected — cannot verify VRAM or hardware compatibility."],
            "error": "No GPU detected — check GPU drivers or GPU selection.",
        }
    free_mib = float(card.get("mem_free") or 0.0)
    total_mib = float(card.get("mem_total") or 0.0)

    planner = _ENGINE_PLANNERS.get(engine, _plan_llama_gguf)
    if engine == "basalt" and basalt_engine.is_museglimmer(mid):
        planner = _plan_basalt_muse
    elif engine == "basalt" and basalt_engine.is_mistral5(mid):
        planner = _plan_basalt_mistral5
    llama_kv_fallbacks = {}
    if backend is not None and engine in ("llama_gemma", "llama_inkling", "llama_local", "llama_mistral5", "llama_muse"):
        kv_types = ("nvfp4",) if has_fp4(card) else ()
        if "f8_e4m3" in (spec.get("kv_k"), spec.get("kv_v"), *config.kv_cache.split("/")):
            kv_types += ("f8_e4m3",)
        llama_kv_fallbacks = llamacpp_engine.resolve_kv_fallbacks(
            config, backend, family=family, nemochonk=engine == "llama_mistral5", server_bin=server_bin,
            kv_types=kv_types,
        )
        if "nvfp4" in llama_kv_fallbacks:
            card = dict(card, nvfp4=False)
    return planner(_FitRequest(
        config=config,
        mid=mid,
        spec=spec,
        family=family,
        engine=engine,
        card=card,
        free_mib=free_mib,
        total_mib=total_mib,
        host_ram_gib=host_ram_gib,
        avail_ram_gib=avail_ram_gib,
        second_card=second_card,
        library=library,
        extra_vram_reserve_mib=extra_vram_reserve_mib,
        require_split=require_split,
        llama_kv_fallbacks=llama_kv_fallbacks,
        notes=[],
        warnings=[],
    ))


def describe_plan(plan: dict) -> str:
    """One-line human summary of a plan_fit result for CLI & Settings preview."""
    if not plan.get("ok"):
        return plan.get("error") or "Does not fit in current VRAM"
    ctx = int(plan.get("context") or 0)
    ctx_k = f"{ctx // 1024}K" if ctx < 1_000_000 else "1M"
    parts = [
        f"{ctx_k} ctx",
        f"{plan.get('kv_label', 'auto')} KV",
        f"~{plan.get('needed_gib', 0):.1f} GiB VRAM",
    ]
    if plan.get("slots", 1) > 1:
        parts.append(f"{plan['slots']} slots")
    if plan.get("spec_type") and plan["spec_type"] != "none":
        parts.append(f"spec: {plan['spec_type']}")
    if "basalt_conversation_cache_gib" in plan:
        conv_gib = int(plan.get("basalt_conversation_cache_gib") or 0)
        parts.append(f"conv cache {conv_gib} GiB" if conv_gib else "conv cache off")
    if plan.get("strata_route") == "glimmer" and plan.get("offload_gib"):
        parts.append(f"~{plan['offload_gib']:.1f} GiB RAM offload")
    elif plan.get("strata_placement"):
        pct = plan.get("strata_expert_gpu_pct")
        if plan["strata_placement"] == "resident":
            parts.append("100% VRAM")
        elif pct is not None:
            parts.append(f"{plan['strata_placement']} (~{pct}% GPU experts)")
        else:
            parts.append(str(plan["strata_placement"]))
    elif plan.get("engine") == "llama_inkling" and int(plan.get("cpu_layers") or 0) > 0:
        pct = int(plan.get("gpu_expert_pct") or 100)
        parts.append(f"{pct}% GPU (Core 100%)")
    if plan.get("split"):
        parts.append("2-GPU split")
    return " · ".join(parts)


def model_fits_card(
    model_id: str,
    card: dict | None,
    *,
    host_ram_gib: float = 0.0,
    use_free: bool = False,
    library: LocalLibrary | None = None,
    config: Config | None = None,
) -> dict:
    """Fast fit probe used by hardware selection and catalog annotation."""
    probe_card = None
    if card:
        probe_card = dict(card)
        if not use_free and card.get("mem_total"):
            # Capacity check uses total VRAM minus ~1 GiB desktop overhead
            probe_card["mem_free"] = max(0.0, float(card["mem_total"]) - 1024.0)
    mid = catalog.resolve_model_id(model_id)
    cfg = config.for_model(mid) if config is not None else Config(model=mid)
    return plan_fit(cfg, mid, probe_card, host_ram_gib=host_ram_gib, avail_ram_gib=host_ram_gib, library=library)
