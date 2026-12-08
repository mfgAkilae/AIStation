"""Hardware-aware Auto-Tuning engine for AI Station.

Inspects the target machine's GPU architecture, live free VRAM, desktop VRAM usage,
host RAM, available RAM, secondary GPUs, OS, and active model engine to produce
tailored settings patches and clear human-readable tuning rationales.
"""

from __future__ import annotations

import copy
import os

from . import catalog, hardware, vram
from .config import AUTOTUNE_MODES, Config, is_blackwell, resolve_backend
from .engines import qwen4 as qwen4_engine, strata as strata_engine
from .gguf_meta import LocalLibrary

AUTOTUNE_PROFILES: dict[str, dict[str, str]] = {
    "balanced": {
        "label": "Balanced (Auto)",
        "short": "Balanced",
        "description": "Best everyday balance of speed, 256K+ long context, quality, and safe desktop VRAM headroom.",
    },
    "max_context": {
        "label": "Max Context (256K–1M)",
        "short": "Max Context",
        "description": "Prioritizes maximum stable context window (512K–1M on 16–32 GB GPUs) using compact KV cache.",
    },
    "max_speed": {
        "label": "Max Speed",
        "short": "Max Speed",
        "description": "Maximizes decode tok/s and GPU expert residency (1 slot, tighter context/reserve, speculative decoding on).",
    },
    "custom": {
        "label": "Manual",
        "short": "Manual",
        "description": "Keeps all manual settings untouched while still enforcing hardware VRAM safety guards.",
    },
}


def compute_autotune(
    config: Config,
    model_id: str,
    card: dict | None,
    *,
    host: dict | None = None,
    all_gpus: list[dict] | None = None,
    mode: str | None = None,
    library: LocalLibrary | None = None,
    plat: str | None = None,
) -> dict:
    """Compute a hardware-adapted settings patch, rationale bullets, and live plan preview."""
    mid = catalog.resolve_model_id(model_id or config.model)
    spec = catalog.get_model(mid, library)
    if spec is None:
        return {"ok": False, "error": f"Unknown model: {model_id}"}

    eff_mode = str(mode or config.autotune_mode or "balanced").strip().lower()
    if eff_mode not in AUTOTUNE_MODES:
        raise ValueError(f"autotune_mode must be one of {AUTOTUNE_MODES}")

    p = plat or ("windows" if os.name == "nt" else "linux")
    is_win = p == "windows"
    h = host or {}
    host_ram_gib = float(h.get("ram_total_gib") or 0.0)
    avail_ram_gib = float(h.get("ram_avail_gib") or 0.0)
    cpu_cores = int(h.get("cpu_cores") or os.cpu_count() or 1)

    mem_total_mib = float(card.get("mem_total") or 0.0) if card else 0.0
    mem_free_mib = float(card.get("mem_free") or mem_total_mib) if card else 0.0
    mem_used_mib = float(card.get("mem_used") or max(0.0, mem_total_mib - mem_free_mib)) if card else 0.0
    total_gib = mem_total_mib / 1024.0
    free_gib = mem_free_mib / 1024.0
    desktop_gib = mem_used_mib / 1024.0
    vendor = str((card or {}).get("vendor") or "").lower()
    blackwell = is_blackwell(card)
    rows = all_gpus or ([card] if card else [])
    sec = hardware.second_card(rows, card)
    engine = spec["engine"]

    machine_summary = {
        "gpu": hardware.short_name(card) if card else "No GPU",
        "vendor": vendor or "unknown",
        "vram_total_gib": round(total_gib, 1),
        "vram_free_gib": round(free_gib, 1),
        "desktop_vram_gib": round(desktop_gib, 1),
        "ram_total_gib": round(host_ram_gib, 1),
        "ram_avail_gib": round(avail_ram_gib, 1),
        "cpu_cores": cpu_cores,
        "second_gpu": hardware.short_name(sec) if sec else "",
        "platform": p,
    }

    patch: dict = {"autotune_mode": eff_mode}
    reasons: list[str] = []

    if eff_mode == "custom":
        reasons.append("Manual mode: keeps all your custom settings untouched while preserving OOM safety guards.")
    elif engine == "strata":
        target = strata_engine.detect_engine_target(card, p)
        s_backend = target[0] if target else ("hip" if vendor == "amd" else "cuda")
        s_variant = target[1] if target else ""

        patch["backend"] = "auto"
        patch["spec_enabled"] = True
        patch["strata_loop"] = "off"
        patch["strata_ple"] = "auto"
        patch["context_size"] = 0  # Let plan_strata dynamically fit exact free VRAM under eff_mode

        if s_backend == "hip":
            patch["vision"] = False
            patch["slots"] = 1
            patch["main_first"] = False
            reasons.append("AMD HIP: 1 slot + Vision off keeps maximum VRAM free for routed MoE experts and fast solo decode.")
            if s_variant in ("rdna2", "rx6000"):
                reasons.append("AMD RDNA 2 detected: enables STRATA_HIP_PROMPT_F16=1 for ~6× faster FP16 prompt prefill.")
        else:
            patch["slots"] = 2 if (eff_mode == "balanced" and total_gib >= 23.0) else 1
            patch["main_first"] = patch["slots"] > 1
            if total_gib < 18.0:
                patch["vision"] = False

        # Desktop-VRAM-aware WDDM/OS reserve
        if eff_mode == "max_speed":
            reserve = 512 if is_win else 384
            patch["strata_vram_reserve_mib"] = reserve
            patch["strata_kv"] = "auto"
            reasons.append(f"Max Speed: tight {reserve} MiB reserve + compact auto context to keep ~95–100% of experts in VRAM.")
        elif eff_mode == "max_context":
            reserve = 768 if (is_win and free_gib < 13.5) else (1024 if is_win else 512)
            patch["strata_vram_reserve_mib"] = reserve
            patch["strata_kv"] = "q4_0" if free_gib < 20.0 else "auto"
            ctx_goal = "1M" if (free_gib >= 20.0 or (free_gib >= 12.0 and host_ram_gib >= 48.0)) else "512K"
            reasons.append(
                f"Max Context: targets {ctx_goal} with {'Q4_0' if patch['strata_kv'] == 'q4_0' else 'auto'} elastic KV "
                f"and {reserve} MiB desktop reserve ({desktop_gib:.1f} GiB desktop VRAM currently in use)."
            )
        else:
            patch["strata_vram_reserve_mib"] = -1
            patch["strata_kv"] = "auto"
            reasons.append(
                f"Balanced: targets 256K context on 16–24 GB cards (auto KV INT8→K8V4→Q4_0 to preserve >=70% GPU experts) "
                f"with automatic desktop VRAM reserve ({desktop_gib:.1f} GiB desktop currently used)."
            )

        if host_ram_gib > 0:
            ple_pick = "Q8_0 (21.8 GB, ~6% less drift, 0 GiB VRAM)" if host_ram_gib >= strata_engine.PLE_Q8_MIN_RAM_GIB else "Q4 (11.5 GB, tight RAM)"
            reasons.append(f"Host RAM {host_ram_gib:.0f} GiB: auto PLE selects {ple_pick} (or reuses existing on-disk PLE).")

    elif engine == "basalt":
        patch["context_size"] = 1_048_576
        patch["spec_enabled"] = True
        patch["basalt_memory"] = "auto"
        patch["basalt_conversation_cache_gib"] = -1
        patch["basalt_loop"] = "off"
        if eff_mode == "max_speed":
            patch["slots"] = 1
            patch["basalt_kv"] = "nvfp4"
            patch["main_first"] = False
            reasons.append("Max Speed on Blackwell Basalt: 1 slot + NVFP4 KV + T=1 for maximum single-stream tok/s.")
        elif eff_mode == "max_context":
            patch["slots"] = 1
            patch["basalt_kv"] = "nvfp4"
            patch["main_first"] = False
            reasons.append("Max Context on Basalt: full 1M context with NVFP4 KV and auto RAM conversation cache.")
        else:
            slots = 4 if (host_ram_gib <= 0 or host_ram_gib >= 48.0) else (2 if host_ram_gib >= 32.0 else 1)
            patch["slots"] = slots
            patch["basalt_kv"] = "auto"
            patch["main_first"] = slots > 1
            reasons.append(
                f"Balanced on Blackwell Basalt: 1M context, {slots} slot(s) with auto INT8 batched / NVFP4 solo KV "
                f"and auto conversation cache ({host_ram_gib:.0f} GiB RAM)."
            )

    elif engine == "llama_qwen4":
        patch["spec_enabled"] = True
        if qwen4_engine.is_ista_profile(mid):
            patch["backend"] = "auto"
            patch["kv_cache"] = "auto"
            patch["context_size"] = 0
            if total_gib < 18.0:
                patch["vision"] = False
            rt_be = qwen4_engine.effective_runtime_backend(mid, "auto", card)
            be_lbl = "CUDA 13.5" if rt_be == "cuda" else "Vulkan"
            if eff_mode == "max_speed":
                patch["qwen4_profile"] = "throughput"
                patch["slots"] = 1
                patch["main_first"] = False
                reasons.append(
                    f"Max Speed on ISTA GSQ-RCO ({be_lbl}): 1 slot, compact auto context & embedded Dec 7 MTP for peak decode tok/s."
                )
            elif eff_mode == "max_context":
                patch["qwen4_profile"] = "coding"
                patch["slots"] = 1
                patch["main_first"] = False
                reasons.append(
                    f"Max Context on ISTA GSQ-RCO ({be_lbl}): targets up to 1M context with dynamic --n-cpu-moe & SSD-mmap Q8_0 n-gram table (0 GiB VRAM)."
                )
            else:
                if total_gib >= 28.0:
                    patch["qwen4_profile"] = "coding-agents"
                    patch["slots"] = 4
                    patch["main_first"] = True
                    reasons.append(
                        f"Balanced on {total_gib:.0f} GiB GPU ({be_lbl}): ISTA GSQ-RCO fits 40/40 layers 100% in VRAM at 1M context with 4 slots & embedded MTP."
                    )
                elif total_gib >= 22.0:
                    patch["qwen4_profile"] = "coding-agents"
                    patch["slots"] = 2
                    patch["main_first"] = True
                    reasons.append(
                        f"Balanced on 24 GiB GPU ({be_lbl}): ISTA GSQ-RCO keeps ~95–100% experts in VRAM with 2 slots & SSD-mmap Q8_0 n-gram table."
                    )
                else:
                    patch["qwen4_profile"] = "coding"
                    patch["slots"] = 1
                    patch["main_first"] = False
                    reasons.append(
                        f"Balanced on {total_gib:.0f} GiB GPU ({be_lbl}): 256K context, 1 slot, dynamic --n-cpu-moe & Q8_0 n-gram table via SSD mmap (0 GiB VRAM)."
                    )
        elif eff_mode == "max_speed":
            patch["qwen4_profile"] = "throughput"
            patch["slots"] = 1
            patch["context_size"] = 131_072
            patch["main_first"] = False
            reasons.append("Max Speed: Qwen4 llama.cpp throughput profile (131K, 1 slot, fastest prompt & decode).")
        elif eff_mode == "max_context":
            patch["qwen4_profile"] = "coding-ram" if host_ram_gib >= 64.0 else "coding"
            patch["slots"] = 1
            patch["context_size"] = 1_048_576
            patch["main_first"] = False
            reasons.append(f"Max Context: 1M context with '{patch['qwen4_profile']}' profile and dynamic --n-cpu-moe.")
        else:
            patch["qwen4_profile"] = "coding-ram" if host_ram_gib >= 64.0 else "coding"
            patch["slots"] = 2 if total_gib >= 28.0 else 1
            patch["context_size"] = 0
            patch["main_first"] = patch["slots"] > 1
            reasons.append(f"Balanced: '{patch['qwen4_profile']}' profile tailored to {total_gib:.0f} GiB VRAM + {host_ram_gib:.0f} GiB RAM.")

    elif engine == "q27":
        patch["spec_enabled"] = True
        patch["q27_spec"] = "dspine"
        patch["q27_kv"] = "nvfp4"
        patch["context_size"] = 0
        if eff_mode == "balanced" and total_gib >= 28.0:
            patch["slots"] = 4
            patch["main_first"] = True
            reasons.append("Balanced on q27: 262K NVFP4 KV + DSpine Block 16 + 4 slots with main-first subagent alias.")
        else:
            patch["slots"] = 1
            patch["main_first"] = False
            reasons.append(f"{AUTOTUNE_PROFILES[eff_mode]['short']} on q27: 1 slot, 262K NVFP4 KV, DSpine Block 16 (500+ tok/s).")

    else:
        # Gemma 4, Inkling 2 Mini, and Local GGUFs (llama.cpp b12910)
        patch["backend"] = "auto"
        patch["context_size"] = 0
        patch["fit_context"] = True
        patch["spec_enabled"] = True
        patch["ram_cache_gib"] = 8 if host_ram_gib >= 64.0 else (4 if host_ram_gib >= 28.0 else 0)

        use_second = bool(sec is not None and float(sec.get("mem_free") or 0.0) >= 6144.0 and (total_gib <= 24.5 or spec.get("vram_gib", 0) >= 20))
        patch["second_gpu"] = use_second
        if use_second and sec is not None:
            reasons.append(f"Detected second GPU ({hardware.short_name(sec)}): enables 2-GPU split for expanded context.")

        if eff_mode == "max_context":
            patch["slots"] = 1
            patch["main_first"] = False
            patch["kv_cache"] = "nvfp4/nvfp4" if (blackwell and resolve_backend("auto", card) == "cuda" and is_win) else "q4_0/q4_0"
            if total_gib <= 16.5:
                patch["vision"] = False
            reasons.append(f"Max Context: {patch['kv_cache']} quantized KV (never FP8 on Gemma 4) + 1 slot to stretch context window.")
        elif eff_mode == "max_speed":
            patch["slots"] = 1
            patch["main_first"] = False
            patch["kv_cache"] = "auto"
            if total_gib <= 16.5:
                patch["vision"] = False
            reasons.append("Max Speed: 1 slot, auto high-speed KV + full speculative drafter enabled.")
        else:
            patch["slots"] = 2 if (total_gib >= 23.0 and free_gib >= 18.0) else 1
            patch["main_first"] = patch["slots"] > 1
            patch["kv_cache"] = "auto"
            reasons.append(
                f"Balanced: auto-fit context into {free_gib:.1f} GiB free VRAM ({patch['slots']} slot(s), "
                f"{patch['ram_cache_gib']} GiB RAM prompt cache)."
            )

    # Preview resulting launch plan cleanly without mutating caller's config
    cand = copy.deepcopy(config)
    for k, v in patch.items():
        setattr(cand, k, v)
    cand.validate()

    plan_sec = sec if cand.second_gpu else None
    plan = vram.plan_fit(
        cand, mid, card,
        host_ram_gib=host_ram_gib,
        avail_ram_gib=avail_ram_gib,
        second_card=plan_sec,
        library=library,
    )

    return {
        "ok": True,
        "mode": eff_mode,
        "mode_label": AUTOTUNE_PROFILES[eff_mode]["label"],
        "model_id": mid,
        "engine": engine,
        "machine": machine_summary,
        "patch": patch,
        "reasons": reasons,
        "plan": plan,
        "summary": vram.describe_plan(plan),
    }
