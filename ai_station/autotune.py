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
from .engines import basalt as basalt_engine, qwen4 as qwen4_engine, strata as strata_engine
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
    base_cfg = config.for_model(mid)

    eff_mode = str(mode or base_cfg.autotune_mode or "balanced").strip().lower()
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
            patch["vision"] = False
            patch["slots"] = 1
            patch["main_first"] = False
            reasons.append("CUDA Strata: 1 slot + Vision off maximizes GPU expert residency and single-stream decode tok/s.")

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
        is_mxfp8 = mid == "qwen4-basalt-mxfp8"
        is_ista_b = mid in ("qwen4-basalt-ista-iq3xxs", "qwen4-basalt-ista-iq2s")
        is_glm5_b = basalt_engine.is_glm5(mid)
        patch["context_size"] = 0
        patch["spec_enabled"] = True
        patch["vision"] = False
        patch["basalt_memory"] = "auto"
        patch["basalt_conversation_cache_gib"] = -1
        patch["basalt_loop"] = "off"
        patch["basalt_drafter"] = "auto"
        patch["slots"] = 1
        patch["main_first"] = False
        if is_glm5_b:
            patch["basalt_kv"] = "auto"
            patch["basalt_route_tail_skip"] = 0
            patch["second_gpu"] = False
            if sec is not None and str(sec.get("vendor") or "").lower() == "nvidia":
                reasons.append(
                    f"Keeping GLM-Steam 320B on Solo {hardware.short_name(card)} (2nd GPU {hardware.short_name(sec)} left opt-in): "
                    "on Windows/WDDM, multi-GPU shared mapping halves CUDA host-VMM pinning (185 → 90 GiB) and slows decode."
                )
            if eff_mode == "max_speed":
                patch["context_size"] = 32_768
                reasons.append(
                    "Max Speed on Basalt 0.7.3 GLM-Steam 320B NVFP4: 32K FP16 KDA/MLA context + Q5_K/Q6_K dense (~6.0 GiB) + "
                    "pinned blk.45 MTP (--spec 2) for ~18.5–19.4+ tok/s exact Top-8 NVFP4 decode (opt-in --route-tail-skip 7 in GLM-5 settings)."
                )
            elif eff_mode == "max_context":
                patch["context_size"] = 262_144
                reasons.append(
                    "Max Context on Basalt 0.7.3 GLM-Steam 320B NVFP4: 256K FP16 KDA/MLA context with ~6.0 GiB Q5_K/Q6_K dense + "
                    "pinned blk.45 MTP (--spec 2) in VRAM and 159.5 GiB routed experts in host RAM."
                )
            else:
                patch["context_size"] = 65_536
                reasons.append(
                    f"Balanced on Basalt 0.7.3 GLM-Steam 320B NVFP4: 64K FP16 KDA/MLA context, ~6.0 GiB Q5_K/Q6_K dense + "
                    f"copies-only NVFP4 VRAM cache + pinned blk.45 MTP (--spec 2), 159.5 GiB routed experts in host RAM ({host_ram_gib:.0f} GiB RAM), 1 slot."
                )
        elif is_mxfp8:
            if eff_mode == "max_speed":
                patch["basalt_kv"] = "nvfp4"
                reasons.append(
                    "Max Speed on Basalt 0.7.3 MXFP8: 8-bit experts + Q8_0 dense/PLE, NVFP4 tensor-core KV & Dec-7 MTP "
                    "(saves ~500 MiB VRAM vs DFlash-2 for higher GPU expert residency -> 460+ conv / 850+ struct tok/s on 5090)."
                )
            elif eff_mode == "max_context":
                patch["context_size"] = 1_048_576
                patch["basalt_kv"] = "nvfp4"
                reasons.append(
                    "Max Context on Basalt 0.7.3 MXFP8: full 1M elastic context with NVFP4 tensor-core KV, Dec-7 MTP "
                    "(456 conv / 851 struct / 391 prose tok/s on 5090), and auto RAM conversation cache."
                )
            else:
                patch["basalt_kv"] = "auto"
                reasons.append(
                    f"Balanced Max Precision on Basalt 0.7.3 MXFP8: 8-bit MXFP8 experts (KLD 0.039 / 95.4% Top-1) + "
                    f"near-lossless INT8 KV + Dec-7 MTP at 256K ctx (454 conv / 848 struct / 23K pp on 5090; choose Max Context for 1M) "
                    f"and auto conversation cache ({host_ram_gib:.0f} GiB RAM)."
                )
        elif is_ista_b:
            q_lbl = "IQ3_XXS (3.25-bit)" if mid == "qwen4-basalt-ista-iq3xxs" else "IQ2_S (2.75-bit)"
            if eff_mode == "max_speed":
                patch["basalt_kv"] = "nvfp4"
                reasons.append(
                    f"Max Speed on Basalt 0.7.3 ISTA {q_lbl}: bit-identical ISTA GSQ-RCO experts + Q8_0 PLE, "
                    "1M elastic NVFP4 tensor-core KV & Dec-7 MTP for >2× llama.cpp decode speed."
                )
            elif eff_mode == "max_context":
                patch["context_size"] = 1_048_576
                patch["basalt_kv"] = "nvfp4"
                reasons.append(
                    f"Max Context on Basalt 0.7.3 ISTA {q_lbl}: full 1M elastic context with NVFP4 KV, Dec-7 MTP, "
                    "and auto RAM conversation cache."
                )
            else:
                patch["basalt_kv"] = "auto"
                reasons.append(
                    f"Balanced on Basalt 0.7.3 ISTA {q_lbl}: bit-identical ISTA experts + Q8_0 PLE, "
                    f"1M elastic NVFP4 KV + Dec-7 MTP, and auto conversation cache ({host_ram_gib:.0f} GiB RAM)."
                )
        elif eff_mode == "max_speed":
            patch["basalt_kv"] = "nvfp4"
            reasons.append(
                "Max Speed on Blackwell Basalt 0.7.3: 1 slot + tensor-core NVFP4 KV + DFlash-2 for peak single-stream tok/s (1M elastic context)."
            )
        elif eff_mode == "max_context":
            patch["context_size"] = 1_048_576
            patch["basalt_kv"] = "nvfp4"
            reasons.append(
                "Max Context on Basalt 0.7.3: full 1M elastic context with tensor-core NVFP4 KV, cluster top-k, and auto RAM conversation cache."
            )
        else:
            patch["basalt_kv"] = "auto"
            reasons.append(
                f"Balanced on Blackwell Basalt 0.7.3: 1M elastic context, 1 slot + tensor-core NVFP4 KV + DFlash-2 "
                f"(raise Slots to 2–4 for batched NVFP4 multi-agent serving) and auto conversation cache ({host_ram_gib:.0f} GiB RAM)."
            )

    elif engine == "llama_qwen4":
        patch["spec_enabled"] = True
        if qwen4_engine.is_ista_profile(mid):
            patch["backend"] = "auto"
            patch["kv_cache"] = "auto"
            patch["context_size"] = 0
            patch["slots"] = 1
            patch["main_first"] = False
            patch["vision"] = False
            rt_be = qwen4_engine.effective_runtime_backend(mid, "auto", card)
            be_lbl = "CUDA 13.5" if rt_be == "cuda" else "Vulkan"
            if eff_mode == "max_speed":
                patch["qwen4_profile"] = "throughput"
                reasons.append(
                    f"Max Speed on ISTA GSQ-RCO ({be_lbl}): 1 slot, 128K auto context & embedded Dec 7 MTP for peak decode tok/s."
                )
            elif eff_mode == "max_context":
                patch["qwen4_profile"] = "coding"
                reasons.append(
                    f"Max Context on ISTA GSQ-RCO ({be_lbl}): stretches to 1M context with safe Q4_0 KV (zero WDDM spill on 32 GB) & SSD-mmap Q8_0 PLE."
                )
            else:
                patch["qwen4_profile"] = "coding"
                if total_gib >= 28.0:
                    reasons.append(
                        f"Balanced on {total_gib:.0f} GiB GPU ({be_lbl}): 256K Q8_0 KV, 1 slot, 40/40 layers 100% in VRAM & embedded MTP (8+ GiB WDDM headroom for full 5090 speed)."
                    )
                elif total_gib >= 22.0:
                    reasons.append(
                        f"Balanced on 24 GiB GPU ({be_lbl}): 256K context, 1 slot, ~95–100% experts in VRAM & SSD-mmap Q8_0 PLE."
                    )
                else:
                    reasons.append(
                        f"Balanced on {total_gib:.0f} GiB GPU ({be_lbl}): 256K context, 1 slot, dynamic --n-cpu-moe & Q8_0 n-gram table via SSD mmap (0 GiB VRAM)."
                    )
        elif eff_mode == "max_speed":
            patch["qwen4_profile"] = "throughput"
            patch["slots"] = 1
            patch["context_size"] = 131_072
            patch["main_first"] = False
            patch["vision"] = False
            reasons.append("Max Speed: Qwen4 llama.cpp throughput profile (131K, 1 slot, 0 CPU layers + MTP on 32 GB).")
        elif eff_mode == "max_context":
            patch["qwen4_profile"] = "coding-ram" if host_ram_gib >= 64.0 else "coding"
            patch["slots"] = 1
            patch["context_size"] = 1_048_576
            patch["main_first"] = False
            reasons.append(f"Max Context: 1M context with '{patch['qwen4_profile']}' profile and dynamic --n-cpu-moe.")
        else:
            if total_gib >= 27.5 and mid in ("qwen4-nvfp4", "qwen4-q4"):
                patch["qwen4_profile"] = "throughput"
                patch["slots"] = 1
                patch["context_size"] = 131_072
                patch["main_first"] = False
                patch["vision"] = False
                reasons.append(
                    f"Balanced on {total_gib:.0f} GiB GPU: uses 'throughput' (40/40 layers 100% on GPU + MTP) instead of CPU expert offload; choose Max Context for 1M."
                )
            else:
                patch["qwen4_profile"] = "coding-ram" if host_ram_gib >= 64.0 else "coding"
                patch["slots"] = 1
                patch["context_size"] = 0
                patch["main_first"] = False
                reasons.append(f"Balanced: '{patch['qwen4_profile']}' profile tailored to {total_gib:.0f} GiB VRAM + {host_ram_gib:.0f} GiB RAM.")

    elif engine == "q27":
        patch["spec_enabled"] = True
        patch["q27_spec"] = "dspine"
        patch["q27_kv"] = "nvfp4"
        patch["context_size"] = 0
        patch["slots"] = 1
        patch["main_first"] = False
        reasons.append(
            f"{AUTOTUNE_PROFILES[eff_mode]['short']} on q27: 1 slot, 262K NVFP4 KV, DSpine Block 16 (500+ tok/s solo peak; raise Slots to 2–4 for subagents)."
        )

    else:
        # Gemma 4, Inkling 2 Mini, and Local GGUFs (llama.cpp b12910)
        patch["backend"] = "auto"
        patch["context_size"] = 0
        patch["fit_context"] = True
        patch["spec_enabled"] = True
        patch["slots"] = 1
        patch["main_first"] = False
        patch["ram_cache_gib"] = 8 if host_ram_gib >= 64.0 else (4 if host_ram_gib >= 28.0 else 0)

        # Only enable 2-GPU PCIe layer split when the model does NOT comfortably fit on GPU 0 alone
        # (never split a model that already fits 100% on a 32 GB RTX 5090!).
        use_second = False
        if sec is not None and float(sec.get("mem_free") or 0.0) >= 6144.0:
            if total_gib <= 24.5 and spec.get("vram_gib", 0) >= 16:
                use_second = True
            else:
                probe_single = copy.deepcopy(base_cfg)
                probe_single.context_size = 0
                probe_single.slots = 1
                probe_single.second_gpu = False
                single_plan = vram.plan_fit(
                    probe_single, mid, card,
                    host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, second_card=None, library=library,
                )
                if not single_plan.get("ok") or int(single_plan.get("context") or 0) < 32_768:
                    use_second = True
        patch["second_gpu"] = use_second
        if use_second and sec is not None:
            reasons.append(f"Detected second GPU ({hardware.short_name(sec)}): enables 2-GPU split for expanded context.")

        if eff_mode == "max_context":
            patch["kv_cache"] = "nvfp4/nvfp4" if (blackwell and resolve_backend("auto", card) == "cuda" and is_win) else "q4_0/q4_0"
            if total_gib <= 16.5:
                patch["vision"] = False
            reasons.append(f"Max Context: {patch['kv_cache']} quantized KV (never FP8 on Gemma 4) + 1 slot to stretch context window.")
        elif eff_mode == "max_speed":
            patch["kv_cache"] = "auto"
            patch["vision"] = False
            reasons.append("Max Speed: 1 slot, auto high-speed KV + full speculative drafter enabled.")
        else:
            patch["kv_cache"] = "auto"
            reasons.append(
                f"Balanced: 1 slot, auto-fit context into {free_gib:.1f} GiB free VRAM with safe WDDM headroom "
                f"({patch['ram_cache_gib']} GiB RAM prompt cache)."
            )

    # Preview resulting launch plan cleanly without mutating caller's config
    cand = copy.deepcopy(base_cfg)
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


QWEN4_DEFAULT_PROFILE_IDS: tuple[str, ...] = (
    "qwen4_fast",
    "qwen4_balanced",
    "qwen4_precision",
    "qwen4_deep",
)


def _fmt_ctx_short(ctx: int) -> str:
    if not ctx:
        return "Auto"
    if ctx >= 1_000_000:
        return "1M"
    return f"{int(round(ctx / 1024))}K"


def _profile_engine_short(engine: str, plan: dict) -> str:
    if engine == "basalt":
        mid = plan.get("model_id")
        if basalt_engine.is_glm5(mid):
            return "Basalt 0.7.3 GLM5-Next"
        loop_sfx = " Loop" if str(plan.get("basalt_loop") or "off") != "off" else ""
        if mid == "qwen4-basalt-mxfp8":
            return f"Basalt 0.7.3 MXFP8{loop_sfx}"
        if mid == "qwen4-basalt-ista-iq3xxs":
            return f"Basalt 0.7.3 ISTA IQ3{loop_sfx}"
        if mid == "qwen4-basalt-ista-iq2s":
            return f"Basalt 0.7.3 ISTA IQ2{loop_sfx}"
        return f"Basalt 0.7.3 NVFP4{loop_sfx}"
    if engine == "strata":
        be = str(plan.get("strata_backend") or "hip").upper()
        var = str(plan.get("strata_variant") or "").upper()
        return f"Strata {be}" + (f" {var}" if var in ("RDNA2", "RDNA3") else "")
    if engine == "llama_qwen4":
        rt = str(plan.get("runtime_backend") or "cuda")
        return f"Vulkan {qwen4_engine.ISTA_BUILD}" if rt == "vulkan" else f"CUDA {qwen4_engine.ISTA_BUILD}"
    return engine


def _profile_plan_line(engine: str, plan: dict) -> str:
    if not plan.get("ok"):
        return str(plan.get("error") or "Does not fit")
    bits = [_fmt_ctx_short(int(plan.get("context") or 0))]
    kv = str(plan.get("kv_k") or "").upper()
    if kv:
        bits.append(kv)
    if engine == "strata":
        if plan.get("strata_loop") == "t2":
            bits.append("Loop T=2")
        elif plan.get("spec_type") == "mtp":
            bits.append("MTP")
        pct = int(plan.get("strata_expert_gpu_pct") or 100)
        bits.append("100% VRAM" if pct >= 99 else f"{pct}% GPU")
    elif engine == "basalt":
        loop_m = str(plan.get("basalt_loop") or "off")
        if loop_m != "off":
            bits.append(f"Loop {loop_m.upper()}")
        else:
            spec = str(plan.get("spec_type") or "")
            if spec == "dflash2":
                bits.append("DFlash-2")
            elif spec == "mtp":
                bits.append("MTP")
            if int(plan.get("slots") or 1) > 1:
                bits.append(f"{plan['slots']} slots")
            elif basalt_engine.is_glm5(plan.get("model_id")):
                bits.append("320B NVFP4")
            elif plan.get("model_id") == "qwen4-basalt-mxfp8":
                bits.append("8-Bit")
            elif plan.get("model_id") in ("qwen4-basalt-ista-iq3xxs", "qwen4-basalt-ista-iq2s"):
                bits.append("ISTA GSQ-RCO")
            else:
                bits.append("Solo Peak")
    elif engine == "llama_qwen4":
        spec = str(plan.get("spec_type") or "")
        if spec and spec != "none":
            if "dflash2" in spec:
                bits.append("DFlash-2")
            elif "mtp" in spec:
                bits.append("MTP")
            else:
                bits.append("n-gram")
        pct = int(plan.get("gpu_expert_pct") if plan.get("gpu_expert_pct") is not None else 100)
        bits.append("100% VRAM" if pct >= 99 else f"{pct}% GPU")
    return " · ".join(bits)


def _profile_matches_config(config: Config, active_model_id: str, model_id: str, patch: dict) -> bool:
    if catalog.resolve_model_id(active_model_id or config.model) != model_id:
        return False
    cfg = config.for_model(model_id)
    for key in ("autotune_mode", "strata_loop", "basalt_loop"):
        if key in patch and getattr(cfg, key, None) != patch[key]:
            return False
    if "slots" in patch and model_id == "qwen4-basalt" and cfg.slots != patch["slots"]:
        return False
    return True


def build_qwen4_profiles(
    config: Config,
    card: dict | None,
    *,
    active_model_id: str = "",
    host: dict | None = None,
    all_gpus: list[dict] | None = None,
    catalog_items: list[dict] | None = None,
    library: LocalLibrary | None = None,
    plat: str | None = None,
) -> list[dict]:
    """Build 4 clear, hardware-adapted 1-click Qwen4 default profiles (Speed, Allrounder, Max Precision, Deep Loop)."""
    p = plat or ("windows" if os.name == "nt" else "linux")
    is_win = p == "windows"
    h = host or {}
    host_ram_gib = float(h.get("ram_total_gib") or 0.0)
    avail_ram_gib = float(h.get("ram_avail_gib") or 0.0)
    mem_total_mib = float(card.get("mem_total") or 0.0) if card else 0.0
    total_gib = mem_total_mib / 1024.0
    vendor = str((card or {}).get("vendor") or "").lower()
    nvidia = vendor == "nvidia" or bool(card and any(t in str(card.get("name") or "").lower() for t in ("nvidia", "geforce", "rtx", "gtx", "quadro")))
    blackwell = is_blackwell(card)
    strata_ok = strata_engine.select_engine_package(card, p) is not None
    rec = hardware.recommend_for_hardware(card, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library)
    rec_preset = str(rec.get("recommended_preset") or "qwen4_balanced")
    rows = all_gpus or ([card] if card else [])
    sec = hardware.second_card(rows, card)
    tight_reserve = 512 if is_win else 384
    ram_ge_64 = host_ram_gib <= 0 or host_ram_gib >= 64.0
    ram_ge_48 = host_ram_gib <= 0 or host_ram_gib >= 48.0
    ram_ge_32 = host_ram_gib <= 0 or host_ram_gib >= 32.0

    # 1. Speed (100% VRAM / peak decode tok/s)
    if blackwell and total_gib >= 27.5 and ram_ge_32:
        fast_def = {
            "id": "qwen4_fast",
            "name": "Speed",
            "badge": "Solo Peak",
            "model_id": "qwen4-basalt",
            "detail": "Peak RTX 5090 decode & prefill: Basalt 0.7.3 NVFP4, tensor-core NVFP4 KV & DFlash-2 (1M ctx).",
            "patch": {
                "autotune_mode": "max_speed",
                "context_size": 0,
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
                "basalt_kv": "nvfp4",
                "basalt_drafter": "auto",
                "basalt_loop": "off",
                "basalt_memory": "auto",
                "basalt_conversation_cache_gib": -1,
            },
        }
    elif strata_ok and (not nvidia or total_gib >= 11.5):
        fast_def = {
            "id": "qwen4_fast",
            "name": "Speed",
            "badge": "100% VRAM",
            "model_id": "qwen4-strata-compact",
            "detail": "Fastest Qwen4 decode on GPU: native HIP/CUDA + MTP, 0 CPU layers on 16 GB+.",
            "patch": {
                "autotune_mode": "max_speed",
                "backend": "auto",
                "context_size": 0,
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
                "strata_kv": "auto",
                "strata_ple": "auto",
                "strata_loop": "off",
                "strata_vram_reserve_mib": tight_reserve,
            },
        }
    else:
        fast_def = {
            "id": "qwen4_fast",
            "name": "Speed",
            "badge": "Fastest",
            "model_id": "qwen4-ista-iq2s",
            "detail": "Compact 2.75-bit GSQ-RCO + Q8_0 PLE + embedded MTP for highest tok/s.",
            "patch": {
                "autotune_mode": "max_speed",
                "backend": "auto",
                "context_size": 0,
                "kv_cache": "auto",
                "qwen4_profile": "throughput",
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
            },
        }

    # 2. Allrounder (best balance of speed, accuracy & 256K–1M context)
    if blackwell and total_gib >= 27.5 and ram_ge_32:
        bal_def = {
            "id": "qwen4_balanced",
            "name": "Allrounder",
            "badge": "1M · 2 Slots",
            "model_id": "qwen4-basalt",
            "detail": "Multi-agent RTX 5090 setup: Basalt 0.7.3 batched NVFP4 KV, 1M context, 2 slots & DFlash-2.",
            "patch": {
                "autotune_mode": "balanced",
                "context_size": 0,
                "slots": 2,
                "main_first": True,
                "vision": False,
                "spec_enabled": True,
                "basalt_kv": "auto",
                "basalt_drafter": "auto",
                "basalt_loop": "off",
                "basalt_memory": "auto",
                "basalt_conversation_cache_gib": -1,
            },
        }
    elif not nvidia and strata_ok and total_gib >= 22.0 and ram_ge_48:
        bal_mid = "qwen4-strata-ultra" if total_gib >= 27.5 else "qwen4-strata-balanced"
        bal_def = {
            "id": "qwen4_balanced",
            "name": "Allrounder",
            "badge": "97.6% Match" if total_gib >= 27.5 else "96.8% Match",
            "model_id": bal_mid,
            "detail": "High-accuracy native AMD HIP + MTP without SSD spill on >= 48 GB RAM.",
            "patch": {
                "autotune_mode": "balanced",
                "backend": "auto",
                "context_size": 0,
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
                "strata_kv": "auto",
                "strata_ple": "auto",
                "strata_loop": "off",
                "strata_vram_reserve_mib": -1,
            },
        }
    elif nvidia and total_gib >= 14.5:
        bal_def = {
            "id": "qwen4_balanced",
            "name": "Allrounder",
            "badge": "Fast + Precise",
            "model_id": "qwen4-ista-iq3xxs",
            "detail": "GSQ-RCO 3.25-bit (near-BF16) on CUDA 13.5 + Q8_0 PLE + embedded Dec 7 MTP.",
            "patch": {
                "autotune_mode": "balanced",
                "backend": "auto",
                "context_size": 0,
                "kv_cache": "auto",
                "qwen4_profile": "coding",
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
            },
        }
    else:
        # RX 6800 XT (16 GB AMD / 32 GB RAM), 8–12 GB GPUs, Intel Vulkan: ISTA IQ2_S sweet spot
        bal_def = {
            "id": "qwen4_balanced",
            "name": "Allrounder",
            "badge": "Fast + Precise",
            "model_id": "qwen4-ista-iq2s",
            "detail": "GSQ-RCO 2.75-bit + Q8_0 PLE + DFlash-2 parallel drafter: 100% GPU on 16 GB cards.",
            "patch": {
                "autotune_mode": "balanced",
                "backend": "auto",
                "context_size": 0,
                "kv_cache": "auto",
                "qwen4_profile": "coding",
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
            },
        }

    # 3. Max Precision (highest Qwen4 accuracy cleanly fitting VRAM + RAM)
    if blackwell and total_gib >= 27.5 and ram_ge_64:
        prec_def = {
            "id": "qwen4_precision",
            "name": "Max Precision",
            "badge": "8-Bit MXFP8",
            "model_id": "qwen4-basalt-mxfp8",
            "detail": "Basalt 0.7.3 8-bit MXFP8 + Q8_0 dense/PLE + INT8 KV + MTP (KLD 0.039 · 454 conv / 848 struct / 23K pp on 5090).",
            "patch": {
                "autotune_mode": "balanced",
                "context_size": 0,
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
                "basalt_kv": "auto",
                "basalt_drafter": "auto",
                "basalt_loop": "off",
                "basalt_memory": "auto",
                "basalt_conversation_cache_gib": -1,
            },
        }
    elif not nvidia and strata_ok and total_gib >= 27.5 and ram_ge_48:
        prec_def = {
            "id": "qwen4_precision",
            "name": "Max Precision",
            "badge": "97.6% BF16",
            "model_id": "qwen4-strata-ultra",
            "detail": "Highest Strata accuracy (KL 0.013) + Q8_0 PLE on 32 GB AMD HIP.",
            "patch": {
                "autotune_mode": "balanced",
                "backend": "auto",
                "context_size": 0,
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
                "strata_kv": "auto",
                "strata_ple": "q8",
                "strata_loop": "off",
                "strata_vram_reserve_mib": -1,
            },
        }
    else:
        prec_def = {
            "id": "qwen4_precision",
            "name": "Max Precision",
            "badge": "Near-BF16",
            "model_id": "qwen4-ista-iq3xxs",
            "detail": (
                "GSQ-RCO 3.25-bit + Q8_0 PLE + MTP: beats standard Q4 quants without SSD spill."
                if nvidia
                else "GSQ-RCO 3.25-bit + Q8_0 PLE + DFlash-2 parallel drafter: beats standard Q4 quants without SSD spill."
            ),
            "patch": {
                "autotune_mode": "balanced",
                "backend": "auto",
                "context_size": 0,
                "kv_cache": "q8_0/q8_0" if total_gib >= 27.5 else "auto",
                "qwen4_profile": "coding",
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
            },
        }

    # 4. Deep Reasoning (Looped-Qwen4 v2.2 on Basalt 0.7.3 across 12–32 GB Blackwell, else Strata / Max Context)
    if blackwell and total_gib >= 11.0 and ram_ge_32:
        if total_gib >= 27.5:
            deep_b_mid = "qwen4-basalt"
            deep_b_detail = "Looped-Qwen4 v2.2 T=2 on Basalt 0.7.3 NVFP4: 2 recurrent passes + MTP & 1M NVFP4 KV."
        elif total_gib >= 15.0:
            deep_b_mid = "qwen4-basalt-ista-iq3xxs"
            deep_b_detail = "Looped-Qwen4 v2.2 T=2 on Basalt 0.7.3 ISTA IQ3_XXS: 2 recurrent passes + MTP & 1M NVFP4 KV."
        else:
            deep_b_mid = "qwen4-basalt-ista-iq2s"
            deep_b_detail = "Looped-Qwen4 v2.2 T=2 on Basalt 0.7.3 ISTA IQ2_S: 2 recurrent passes + MTP & 1M NVFP4 KV."
        deep_def = {
            "id": "qwen4_deep",
            "name": "Deep Loop",
            "badge": "Loop T=2",
            "model_id": deep_b_mid,
            "detail": deep_b_detail,
            "patch": {
                "autotune_mode": "balanced",
                "context_size": 1_048_576,
                "slots": 1,
                "main_first": False,
                "spec_enabled": True,
                "basalt_kv": "nvfp4",
                "basalt_loop": "t2",
                "basalt_memory": "auto",
                "basalt_conversation_cache_gib": -1,
            },
        }
    elif strata_ok:
        if total_gib >= 27.5 and ram_ge_48:
            deep_mid = "qwen4-strata-ultra"
        elif total_gib >= 22.0 and ram_ge_48:
            deep_mid = "qwen4-strata-balanced"
        else:
            deep_mid = "qwen4-strata-compact"
        tight_gpu = total_gib < 18.0
        deep_def = {
            "id": "qwen4_deep",
            "name": "Deep Loop",
            "badge": "Loop T=2",
            "model_id": deep_mid,
            "detail": "2-pass Looped-Qwen4 (~½ tok/s, MTP off, auto-bypasses when Effort=Off).",
            "patch": {
                "autotune_mode": "max_speed" if tight_gpu else "balanced",
                "backend": "auto",
                "context_size": 0,
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": False,
                "strata_kv": "auto",
                "strata_ple": "auto",
                "strata_loop": "t2",
                "strata_vram_reserve_mib": tight_reserve if tight_gpu else -1,
            },
        }
    else:
        deep_def = {
            "id": "qwen4_deep",
            "name": "Long Context",
            "badge": "Max Context",
            "model_id": "qwen4-ista-iq3xxs",
            "detail": "Stretches GSQ-RCO IQ3_XXS up to 1M context via dynamic CPU MoE.",
            "patch": {
                "autotune_mode": "max_context",
                "backend": "auto",
                "context_size": 0,
                "kv_cache": "auto",
                "qwen4_profile": "coding",
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": True,
            },
        }

    cat_by_id = {item["id"]: item for item in (catalog_items or []) if isinstance(item, dict) and item.get("id")}
    profiles: list[dict] = []
    for raw in (fast_def, bal_def, prec_def, deep_def):
        mid = raw["model_id"]
        spec = catalog.get_model(mid, library) or {}
        engine = str(spec.get("engine") or "")
        cand = config.for_model(mid)
        for k, v in raw["patch"].items():
            setattr(cand, k, v)
        cand.model = mid
        cand.validate()
        plan_sec = sec if cand.second_gpu else None
        plan = vram.plan_fit(
            cand, mid, card,
            host_ram_gib=host_ram_gib,
            avail_ram_gib=avail_ram_gib,
            second_card=plan_sec,
            library=library,
        )
        cat_item = cat_by_id.get(mid)
        badge = raw["badge"]
        if raw["id"] == "qwen4_fast" and engine == "strata" and plan.get("ok"):
            pct = int(plan.get("strata_expert_gpu_pct") or 100)
            badge = "100% VRAM" if pct >= 99 else f"{pct}% GPU"
        profiles.append({
            "id": raw["id"],
            "name": raw["name"],
            "badge": badge,
            "recommended": raw["id"] == rec_preset,
            "active": _profile_matches_config(config, active_model_id, mid, raw["patch"]),
            "model_id": mid,
            "model_short": spec.get("short", mid),
            "model_title": spec.get("title", mid),
            "engine": engine,
            "engine_short": _profile_engine_short(engine, plan),
            "summary": _profile_plan_line(engine, plan),
            "detail": raw["detail"],
            "ok": bool(plan.get("ok")),
            "ready": bool(cat_item.get("ready")) if cat_item else None,
            "missing_gb": float(cat_item.get("missing_gb") or 0.0) if cat_item else None,
            "patch": dict(raw["patch"]),
            "plan": plan,
        })
    return profiles


def get_qwen4_profile(
    preset_id: str,
    config: Config,
    card: dict | None,
    *,
    active_model_id: str = "",
    host: dict | None = None,
    all_gpus: list[dict] | None = None,
    catalog_items: list[dict] | None = None,
    library: LocalLibrary | None = None,
    plat: str | None = None,
) -> dict | None:
    key = str(preset_id or "").strip().lower()
    for prof in build_qwen4_profiles(
        config, card,
        active_model_id=active_model_id,
        host=host,
        all_gpus=all_gpus,
        catalog_items=catalog_items,
        library=library,
        plat=plat,
    ):
        if prof["id"] == key:
            return prof
    return None
