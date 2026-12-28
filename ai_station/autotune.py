"""Hardware-aware Auto-Tuning engine for AI Station.

Inspects the target machine's GPU architecture, live free VRAM, desktop VRAM usage,
host RAM, available RAM, secondary GPUs, OS, and active model engine to produce
tailored settings patches and clear human-readable tuning rationales.
"""

from __future__ import annotations

import os

from . import catalog, hardware, vram
from .config import AUTOTUNE_MODES, Config, is_blackwell, is_rx9070_16gb, resolve_backend
from .engines import basalt as basalt_engine, llamacpp as llamacpp_engine, qwen4 as qwen4_engine, strata as strata_engine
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


def _preview_config(config: Config, mid: str, patch: dict) -> Config:
    candidate = config.for_model(mid)
    # plan_fit resolves the model again. Keep the resolved values without replaying saved overrides.
    candidate.model_settings.pop(mid, None)
    for key, value in patch.items():
        setattr(candidate, key, value)
    candidate.validate()
    return candidate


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

    eff_mode = str(mode or config.for_model(mid).autotune_mode or "balanced").strip().lower()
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
    elif engine == "strata" and spec["family"] == "muse":
        patch.update(backend="auto", slots=1, second_gpu=False, glimmer_kv="auto", spec_enabled=True,
                     strata_drafting="auto", context_size={"max_speed": 32_768, "max_context": 1_048_576}.get(eff_mode, 131_072))
        reasons.append("Strata Glimmer uses one GPU, adaptive KV placement and DFlash-2 when it fits.")
    elif engine == "strata":
        target = strata_engine.detect_engine_target(card, p)
        s_backend = target[0] if target else ("hip" if vendor == "amd" else "cuda")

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
        else:
            patch["vision"] = False
            patch["slots"] = 1
            patch["main_first"] = False
            reasons.append("CUDA Strata: 1 slot + Vision off maximizes GPU expert residency and single-stream decode tok/s.")

        # Desktop-VRAM-aware WDDM/OS reserve
        rx9070 = is_rx9070_16gb(card)
        rx9070_reserve = strata_engine.rx9070_vram_reserve_mib(is_windows=is_win, mtp_on=True)
        if eff_mode == "max_speed":
            reserve = rx9070_reserve if rx9070 else (512 if is_win else 384)
            patch["strata_vram_reserve_mib"] = reserve
            patch["strata_kv"] = "auto"
            if rx9070:
                reasons.append(
                    f"Max Speed on {hardware.short_name(card)}: {reserve} MiB {'Windows WDDM' if is_win else 'MTP'} floor + "
                    "compact auto context (128K idle, 64K under desktop load) to keep experts resident without paging."
                )
            else:
                reasons.append(f"Max Speed: tight {reserve} MiB reserve + compact auto context to keep ~95–100% of experts in VRAM.")
        elif eff_mode == "max_context":
            reserve = rx9070_reserve if rx9070 else (768 if (is_win and free_gib < 13.5) else (1024 if is_win else 512))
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
            reserve_note = (
                f"{rx9070_reserve} MiB auto {'WDDM' if is_win else 'MTP'} floor"
                if rx9070
                else "automatic desktop VRAM reserve"
            )
            reasons.append(
                f"Balanced: targets 256K context on 16–24 GB cards (auto KV INT8→K8V4→Q4_0 to preserve >=70% GPU experts) "
                f"with {reserve_note} ({desktop_gib:.1f} GiB desktop currently used)."
            )

        if host_ram_gib > 0:
            ple_pick = "Q8_0 (21.8 GB, ~6% less drift, 0 GiB VRAM)" if host_ram_gib >= strata_engine.PLE_Q8_MIN_RAM_GIB else "Q4 (11.5 GB, tight RAM)"
            reasons.append(f"Host RAM {host_ram_gib:.0f} GiB: auto PLE selects {ple_pick} (or reuses existing on-disk PLE).")

    elif engine == "basalt":
        is_mxfp8 = basalt_engine.is_mxfp8(mid)
        is_ista_b = basalt_engine.is_ista_basalt(mid)
        is_glm5_b = basalt_engine.is_glm5(mid)
        is_muse_b = basalt_engine.is_museglimmer(mid)
        is_m5_b = basalt_engine.is_mistral5(mid)
        patch["context_size"] = 0
        patch["spec_enabled"] = True
        patch["vision"] = False
        patch["basalt_memory"] = "auto"
        patch["basalt_conversation_cache_gib"] = -1
        patch["basalt_loop"] = "off"
        patch["basalt_drafter"] = "auto"
        patch["slots"] = 1
        patch["main_first"] = False
        if is_m5_b:
            patch["second_gpu"] = False
            if eff_mode == "max_speed":
                patch["context_size"] = 65_536
                patch["basalt_kv"] = "fp8"
                patch["vision"] = False
                patch["slots"] = 1
                reasons.append(
                    "Max Speed on Basalt 0.10.0 Mistral 5 Nano MXFP4: 64K FP8 KV (maximizes VRAM hot experts), "
                    "built-in MTP (--spec 4), 1 slot & Vision off (~283 conv / 447 struct tok/s on RTX 5090)."
                )
            elif eff_mode == "max_context":
                patch["context_size"] = 1_048_576
                patch["basalt_kv"] = "fp8"
                patch["vision"] = False
                patch["slots"] = 1
                reasons.append(
                    "Max Context on Basalt 0.10.0 Mistral 5 Nano MXFP4: full 1M context in 6.4 GiB FP8 KV "
                    "(32 DeltaProduct layers hold fixed state) + built-in MTP (--spec 4)."
                )
            else:
                patch["basalt_kv"] = "int8"
                patch["vision"] = True
                patch["slots"] = 2 if total_gib >= 27.5 else 1
                reasons.append(
                    "Balanced on Basalt 0.10.0 Mistral 5 Nano MXFP4: INT8 KV (6.4 KiB/pos), built-in MTP (--spec 4), "
                    "host-staged dynamic Pixtral Vision (0 GiB VRAM idle) & up to 1M context."
                )
        elif is_muse_b:
            patch["second_gpu"] = False
            if eff_mode == "max_speed":
                patch["basalt_kv"] = "fp8"
                patch["vision"] = False
                patch["slots"] = 1
                reasons.append(
                    "Max Speed on Basalt 0.10.0 Muse Glimmer 1.5 NVFP4: FP8 KV (6.5 KiB/pos), DFlash-2 (--spec 16), "
                    "1 slot & Vision off for peak decode throughput (~267 conv / 918 struct tok/s on RTX 5090)."
                )
            elif eff_mode == "max_context":
                patch["context_size"] = 1_048_576
                patch["basalt_kv"] = "nvfp4"
                patch["vision"] = False
                patch["slots"] = 1
                reasons.append(
                    "Max Context on Basalt 0.10.0 Muse Glimmer 1.5 NVFP4: full 1M context with Meta's hybrid NVFP4 KV "
                    "(~3.9 GiB at 1M, 3.7 KiB/pos) + DFlash-2 (--spec 16)."
                )
            else:
                patch["basalt_kv"] = "int8"
                patch["vision"] = True
                patch["slots"] = 2 if total_gib >= 27.5 else 1
                reasons.append(
                    "Balanced on Basalt 0.10.0 Muse Glimmer 1.5 NVFP4: near-lossless INT8 KV (6.9 KiB/pos, KLD 0.0098), "
                    "DFlash-2 (--spec 16), host-staged dynamic Vision + Video (0 GiB VRAM idle) & up to 1M context."
                )
        elif is_glm5_b:
            is_glm5_exl3_b = basalt_engine.is_glm5_exl3(mid)
            is_glm5_hybrid_b = basalt_engine.is_glm5_exl3_hybrid(mid)
            q_lbl = "EXL3 Hybrid 3.14/2.0" if is_glm5_hybrid_b else ("EXL3 3.14bpw" if is_glm5_exl3_b else "NVFP4")
            exp_gib = "81.9" if is_glm5_hybrid_b else ("107.6" if is_glm5_exl3_b else "159.5")
            glm_name = basalt_engine.glm5_name(mid)
            dense = "Q8_0 dense layers" if mid == basalt_engine.KEY_GLM_FLASH_NVFP4 else "~6.0 GiB Q5_K/Q6_K dense"
            drafting = "pinned blk.45 MTP (--spec 3)" if is_glm5_exl3_b else "MTP drafter off by default"
            patch["basalt_kv"] = "auto"
            patch["basalt_route_tail_skip"] = 0
            patch["basalt_route_prior"] = 0.0
            patch["second_gpu"] = False
            if sec is not None and str(sec.get("vendor") or "").lower() == "nvidia":
                if is_glm5_exl3_b:
                    reasons.append(
                        f"Keeping GLM-Steam 320B EXL3 on Solo {hardware.short_name(card)} (2nd GPU {hardware.short_name(sec)} left opt-in; "
                        "EXL3 peer mode requires Basalt 0.9.0-loop2+ and enough free VRAM on the peer GPU)."
                    )
                else:
                    reasons.append(
                        f"Keeping {glm_name} on Solo {hardware.short_name(card)} (2nd GPU {hardware.short_name(sec)} left opt-in): "
                        "on Windows/WDDM, multi-GPU shared mapping halves CUDA host-VMM pinning (185 → 90 GiB) and slows decode."
                    )
            if eff_mode == "max_speed":
                patch["context_size"] = 32_768
                reasons.append(
                    f"Max Speed on Basalt {glm_name} {q_lbl}: 32K KDA/MLA context (FP32 internal) + {dense} + "
                    f"{drafting} for exact Top-8 {q_lbl} decode (opt-in --route-tail-skip 7 / --route-prior in GLM-5 settings)."
                )
            elif eff_mode == "max_context":
                patch["context_size"] = 262_144
                reasons.append(
                    f"Max Context on Basalt {glm_name} {q_lbl}: 256K KDA/MLA context with {dense} + "
                    f"{drafting}, {exp_gib} GiB routed experts in host RAM."
                )
            else:
                patch["context_size"] = 65_536
                reasons.append(
                    f"Balanced on Basalt {glm_name} {q_lbl}: 64K KDA/MLA context, {dense} + "
                    f"copies-only {q_lbl} VRAM cache + {drafting}, {exp_gib} GiB routed experts in host RAM ({host_ram_gib:.0f} GiB RAM), 1 slot."
                )
        elif is_mxfp8:
            if eff_mode == "max_speed":
                patch["basalt_kv"] = "nvfp4"
                reasons.append(
                    "Max Speed on Basalt MXFP8: 8-bit experts + Q8_0 dense/PLE, NVFP4 tensor-core KV & Dec-7 MTP "
                    "(saves ~500 MiB VRAM vs DFlash-2 for higher GPU expert residency -> 460+ conv / 850+ struct tok/s on 5090)."
                )
            elif eff_mode == "max_context":
                patch["context_size"] = 1_048_576
                patch["basalt_kv"] = "nvfp4"
                reasons.append(
                    "Max Context on Basalt MXFP8: full 1M elastic context with NVFP4 tensor-core KV, Dec-7 MTP "
                    "(456 conv / 851 struct / 391 prose tok/s on 5090), and auto RAM conversation cache."
                )
            else:
                patch["basalt_kv"] = "auto"
                reasons.append(
                    f"Balanced Max Precision on Basalt MXFP8: 8-bit MXFP8 experts (KLD 0.039 / 95.4% Top-1) + "
                    f"near-lossless INT8 KV + Dec-7 MTP at 256K ctx (454 conv / 848 struct / 23K pp on 5090; choose Max Context for 1M) "
                    f"and auto conversation cache ({host_ram_gib:.0f} GiB RAM)."
                )
        elif is_ista_b:
            q_lbl = "IQ2_S (2.75-bit)" if mid == basalt_engine.KEY_ISTA_IQ2 else "IQ3_XXS (3.25-bit)"
            if eff_mode == "max_speed":
                patch["basalt_kv"] = "nvfp4"
                reasons.append(
                    f"Max Speed on Basalt ISTA {q_lbl}: bit-identical ISTA GSQ-RCO experts + Q8_0 PLE, "
                    "1M elastic NVFP4 tensor-core KV & Dec-7 MTP for >2× llama.cpp decode speed."
                )
            elif eff_mode == "max_context":
                patch["context_size"] = 1_048_576
                patch["basalt_kv"] = "nvfp4"
                reasons.append(
                    f"Max Context on Basalt ISTA {q_lbl}: full 1M elastic context with NVFP4 KV, Dec-7 MTP, "
                    "and auto RAM conversation cache."
                )
            else:
                patch["basalt_kv"] = "auto"
                reasons.append(
                    f"Balanced on Basalt ISTA {q_lbl}: bit-identical ISTA experts + Q8_0 PLE, "
                    f"1M elastic NVFP4 KV + Dec-7 MTP, and auto conversation cache ({host_ram_gib:.0f} GiB RAM)."
                )
        elif eff_mode == "max_speed":
            patch["basalt_kv"] = "nvfp4"
            reasons.append(
                "Max Speed on Blackwell Basalt: 1 slot + tensor-core NVFP4 KV + DFlash-2 for peak single-stream tok/s (1M elastic context)."
            )
        elif eff_mode == "max_context":
            patch["context_size"] = 1_048_576
            patch["basalt_kv"] = "nvfp4"
            reasons.append(
                "Max Context on Basalt: full 1M elastic context with tensor-core NVFP4 KV, cluster top-k, and auto RAM conversation cache."
            )
        else:
            patch["basalt_kv"] = "auto"
            reasons.append(
                f"Balanced on Blackwell Basalt: 1M elastic context, 1 slot + tensor-core NVFP4 KV + DFlash-2 "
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
            tight_cuda = rt_be == "cuda" and total_gib > 0.0 and total_gib < 14.5
            if eff_mode == "max_speed":
                patch["qwen4_profile"] = "throughput"
                if tight_cuda:
                    reasons.append(
                        f"Max Speed on {total_gib:.0f} GiB CUDA ISTA GSQ-RCO: 1 slot, 64K context & zero-VRAM n-gram "
                        "(frees ~1.1 GiB vs MTP for higher GPU expert residency & +19% faster decode on 12 GB)."
                    )
                else:
                    reasons.append(
                        f"Max Speed on ISTA GSQ-RCO ({be_lbl}): 1 slot, 128K auto context & embedded Dec 7 MTP for peak decode tok/s."
                    )
            elif eff_mode == "max_context":
                patch["qwen4_profile"] = "coding"
                reasons.append(
                    f"Max Context on ISTA GSQ-RCO ({be_lbl}): stretches to {'512K' if tight_cuda else '1M'} context with safe Q4_0 KV & SSD-mmap Q8_0 PLE."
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
                elif tight_cuda:
                    reasons.append(
                        f"Balanced on {total_gib:.0f} GiB CUDA ({be_lbl}): 128K Q4_0 KV, 1 slot, calibrated dynamic --n-cpu-moe, "
                        "SSD-mmap Q8_0 PLE (0 GiB VRAM) & zero-VRAM n-gram for peak 12 GB speed."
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
        # Gemma 4, Inkling 2 Mini, and Local GGUFs (llama.cpp b13588)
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
                probe_single = _preview_config(config, mid, {**patch, "second_gpu": False})
                single_plan = vram.plan_fit(
                    probe_single, mid, card,
                    backend=resolve_backend(probe_single.backend, card) if plat is None else None,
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
            if engine == "llama_inkling":
                reasons.append(
                    f"Max Context on Inkling 2 Mini: {patch['kv_cache']} KV + 1 slot + looped-aware Prelude/Coda offload "
                    "(all 12 Loop Core blocks stay 100% on GPU)."
                )
            elif engine == "llama_muse":
                reasons.append(
                    f"Max Context on Muse Glimmer 1.5 GGUF: {patch['kv_cache']} KV + 1 slot + DFlash-2 to maximize context."
                )
            elif engine == "llama_mistral5":
                patch["kv_cache"] = "q4_0/q4_0"
                reasons.append(
                    "Max Context on Mistral 5 Nano GGUF: Q4_0 KV (4.0 KiB/pos across 8 sparse attn layers) + 1 slot "
                    "+ dynamic 28-layer MoE offload up to 1M context."
                )
            else:
                reasons.append(f"Max Context: {patch['kv_cache']} quantized KV (never FP8 on Gemma 4) + 1 slot to stretch context window.")
        elif eff_mode == "max_speed":
            if engine == "llama_inkling" and total_gib > 0.0 and total_gib < 14.5:
                patch["kv_cache"] = "nvfp4/nvfp4" if (blackwell and resolve_backend("auto", card) == "cuda" and is_win) else "q4_0/q4_0"
                patch["context_size"] = 65_536
                patch["vision"] = False
                reasons.append("Max Speed on 12 GB Inkling: 64K Q4_0 KV + DFlash-2 keeps up to 100% of blocks in VRAM (Loop Core always 100% on GPU).")
            elif engine == "llama_muse":
                patch["kv_cache"] = "q8_0/q8_0" if total_gib >= 22.0 else "q4_0/q4_0"
                patch["vision"] = False
                reasons.append(
                    f"Max Speed on Muse Glimmer 1.5 GGUF: 1 slot, {patch['kv_cache']} KV, Vision off & DFlash-2 drafting (--spec-draft-n-max 16)."
                )
            elif engine == "llama_mistral5":
                patch["kv_cache"] = "q8_0/q8_0" if total_gib >= 22.0 else "q4_0/q4_0"
                patch["context_size"] = 65_536
                patch["vision"] = False
                reasons.append(
                    f"Max Speed on Mistral 5 Nano GGUF: 64K {patch['kv_cache']} KV, 1 slot, Vision off & calibrated "
                    "T=1.0 / min_p=0.005 sampling to maximize GPU-resident MoE layers."
                )
            else:
                patch["kv_cache"] = "auto"
                patch["vision"] = False
                reasons.append("Max Speed: 1 slot, auto high-speed KV + full speculative drafter enabled.")
        else:
            if engine == "llama_inkling" and total_gib > 0.0 and total_gib < 14.5:
                patch["kv_cache"] = "nvfp4/nvfp4" if (blackwell and resolve_backend("auto", card) == "cuda" and is_win) else "q4_0/q4_0"
                patch["vision"] = False
                reasons.append(
                    f"Balanced on {total_gib:.0f} GiB Inkling: 64K Q4_0 KV + DFlash-2 with looped-aware Prelude/Coda offload "
                    f"(all 12 Loop Core blocks stay 100% on GPU; {patch['ram_cache_gib']} GiB RAM prompt cache)."
                )
            elif engine == "llama_muse":
                patch["kv_cache"] = "auto"
                patch["vision"] = bool(spec.get("mmproj")) and total_gib >= 22.0
                reasons.append(
                    f"Balanced on Muse Glimmer 1.5 GGUF: 1 slot, auto-fit context into {free_gib:.1f} GiB free VRAM, "
                    f"DFlash-2 drafting ({patch['ram_cache_gib']} GiB RAM prompt cache)."
                )
            elif engine == "llama_mistral5":
                patch["kv_cache"] = "auto"
                patch["vision"] = bool(spec.get("mmproj")) and total_gib >= 27.5
                reasons.append(
                    f"Balanced on Mistral 5 Nano GGUF: 1 slot, auto-sized MoE offload into {free_gib:.1f} GiB free VRAM "
                    f"with Q8_0 sparse-attention KV ({patch['ram_cache_gib']} GiB RAM prompt cache)."
                )
            else:
                patch["kv_cache"] = "auto"
                reasons.append(
                    f"Balanced: 1 slot, auto-fit context into {free_gib:.1f} GiB free VRAM with safe WDDM headroom "
                    f"({patch['ram_cache_gib']} GiB RAM prompt cache)."
                )

    cand = _preview_config(config, mid, patch)
    plan_sec = sec if cand.second_gpu else None
    plan = vram.plan_fit(
        cand, mid, card,
        backend=resolve_backend(cand.backend, card) if plat is None else None,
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

INKLING_DEFAULT_PROFILE_IDS: tuple[str, ...] = (
    "inkling_fast",
    "inkling_balanced",
    "inkling_precision",
    "inkling_long",
)

GLM5_DEFAULT_PROFILE_IDS: tuple[str, ...] = (
    "glm5_flash",
    "glm5_speed",
    "glm5_peer",
    "glm5_balanced",
    "glm5_precision",
)

MUSE_DEFAULT_PROFILE_IDS: tuple[str, ...] = (
    "muse_fast",
    "muse_official",
    "muse_uncensored",
    "muse_cyber",
)

MISTRAL5_DEFAULT_PROFILE_IDS: tuple[str, ...] = (
    "mistral5_fast",
    "mistral5_official",
    "mistral5_uncensored",
    "mistral5_cyber",
)


def _fmt_ctx_short(ctx: int) -> str:
    if not ctx:
        return "Auto"
    if ctx >= 1_000_000:
        return "1M"
    return f"{int(round(ctx / 1024))}K"


def _profile_engine_short(engine: str, plan: dict, card: dict | None = None) -> str:
    if engine == "basalt":
        mid = plan.get("model_id")
        if basalt_engine.is_mistral5(mid):
            return "Basalt 0.10.0 Mistral 5"
        if basalt_engine.is_museglimmer(mid):
            return "Basalt 0.10.0 Muse"
        if basalt_engine.is_glm5_exl3_hybrid(mid):
            return "Basalt 0.9.0-loop2+ GLM5"
        if basalt_engine.is_glm5_exl3(mid):
            return "Basalt 0.9.0+ GLM5"
        if basalt_engine.is_glm5(mid):
            return "Basalt GLM5-Next"
        loop_sfx = " Loop" if str(plan.get("basalt_loop") or "off") != "off" else ""
        if basalt_engine.is_mxfp8(mid):
            return f"Basalt MXFP8{loop_sfx}"
        if basalt_engine.is_nvidia_nvfp4(mid):
            return f"Basalt NVIDIA NVFP4{loop_sfx}"
        if mid == basalt_engine.KEY_ISTA_IQ2:
            return f"Basalt ISTA IQ2{loop_sfx}"
        if basalt_engine.is_ista_basalt(mid):
            return f"Basalt ISTA IQ3{loop_sfx}"
        return f"Basalt NVFP4{loop_sfx}"
    if engine == "strata":
        be = str(plan.get("strata_backend") or "hip").upper()
        var = str(plan.get("strata_variant") or "").lower()
        tag = {
            "rdna2": "RDNA2",
            "rx6000": "RDNA2",
            "rdna3": "RDNA3",
            "rx7900": "RDNA3",
            "rx9070": "RDNA4",
            "halo": "Strix Halo",
        }.get(var, "")
        return f"Strata {be}" + (f" {tag}" if tag else "")
    if engine == "llama_qwen4":
        rt = str(plan.get("runtime_backend") or "cuda")
        lbl = {"cuda": "CUDA", "rocm": "ROCm", "vulkan": "Vulkan"}.get(rt, "Vulkan")
        return f"{lbl} {qwen4_engine.ISTA_BUILD}"
    if engine in ("llama_inkling", "llama_muse"):
        be = resolve_backend("auto", card) if card is not None else "cuda"
        be_lbl = {"cuda": "CUDA", "rocm": "ROCm", "vulkan": "Vulkan"}.get(be, be.upper())
        return f"{be_lbl} {llamacpp_engine.LLAMA_CPP_TAG}"
    if engine == "llama_mistral5":
        be = resolve_backend("auto", card) if card is not None else "cuda"
        be_lbl = {"cuda": "CUDA", "rocm": "ROCm", "vulkan": "Vulkan"}.get(be, be.upper())
        return f"{be_lbl} {llamacpp_engine.NEMOCHONK_LLAMA_TAG}"
    return engine


def _profile_plan_line(engine: str, plan: dict) -> str:
    if not plan.get("ok"):
        return str(plan.get("error") or "Does not fit")
    bits = [_fmt_ctx_short(int(plan.get("context") or 0))]
    kv_k = str(plan.get("kv_k") or "").upper()
    kv_v = str(plan.get("kv_v") or "").upper()
    if kv_k and not (engine == "basalt" and basalt_engine.is_glm5(plan.get("model_id"))):
        bits.append(kv_k if (not kv_v or kv_k == kv_v) else f"{kv_k}/{kv_v}")
    if engine == "strata":
        if plan.get("strata_loop") == "t2":
            bits.append("Loop T=2")
        elif plan.get("spec_type") == "dflash2":
            bits.append("DFlash-2")
        elif plan.get("spec_type") == "mtp":
            bits.append("MTP")
        if plan.get("strata_route") == "glimmer":
            if plan.get("offload_gib"):
                bits.append("RAM offload likely")
        else:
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
            elif basalt_engine.is_mistral5(plan.get("model_id")):
                if spec == "mtp":
                    bits.append("MTP")
                elif spec == "none":
                    bits.append("1-tok")
                epl = int(plan.get("basalt_experts_per_layer") or 0)
                if epl > 0:
                    bits.append(f"~{epl}/512 GPU")
                if int(plan.get("slots") or 1) > 1:
                    bits.append(f"{plan['slots']} slots")
                if plan.get("split") or plan.get("peer"):
                    bits.append("+ Peer")
            elif basalt_engine.is_museglimmer(plan.get("model_id")):
                if spec == "none":
                    bits.append("1-tok")
                bits.append("30B NVFP4")
                if plan.get("muse_offload"):
                    bits.append("16 GB Offload")
                elif plan.get("split"):
                    bits.append("+ Split")
            elif basalt_engine.is_glm5(plan.get("model_id")):
                if spec == "none":
                    bits.append("1-tok")
                if basalt_engine.is_glm5_exl3_hybrid(plan.get("model_id")):
                    bits.append("320B Hybrid")
                elif basalt_engine.is_glm5_exl3(plan.get("model_id")):
                    bits.append("320B EXL3")
                else:
                    bits.append("320B NVFP4")
                if plan.get("split"):
                    bits.append("+ Peer")
            elif basalt_engine.is_mxfp8(plan.get("model_id")):
                bits.append("8-Bit")
            elif basalt_engine.is_nvidia_nvfp4(plan.get("model_id")):
                bits.append("NVIDIA NVFP4")
            elif basalt_engine.is_ista_basalt(plan.get("model_id")):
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
    elif engine == "llama_inkling":
        spec = str(plan.get("spec_type") or "")
        if spec and spec != "none":
            if "dflash" in spec:
                bits.append("DFlash-2")
            elif "dspark" in spec:
                bits.append("DSpark")
            else:
                bits.append("n-gram")
        if int(plan.get("slots") or 1) > 1:
            bits.append(f"{plan['slots']} slots")
        cpu_l = int(plan.get("cpu_layers") or 0)
        pct = int(plan.get("gpu_expert_pct") if plan.get("gpu_expert_pct") is not None else 100)
        bits.append("100% VRAM" if cpu_l <= 0 else f"{pct}% GPU · Core 100%")
    elif engine == "llama_muse":
        spec = str(plan.get("spec_type") or "")
        if spec and spec != "none":
            if "dflash" in spec:
                bits.append("DFlash-2")
            else:
                bits.append("n-gram")
        m_spec = catalog.get_model(str(plan.get("model_id") or "")) or {}
        if m_spec.get("lora"):
            bits.append("LoRA")
        if int(plan.get("slots") or 1) > 1:
            bits.append(f"{plan['slots']} slots")
        bits.append("2-GPU Split" if plan.get("split") else "100% VRAM")
    elif engine == "llama_mistral5":
        spec = str(plan.get("spec_type") or "")
        if spec and spec != "none":
            if "mtp" in spec:
                bits.append("MTP")
            else:
                bits.append("n-gram")
        if int(plan.get("slots") or 1) > 1:
            bits.append(f"{plan['slots']} slots")
        cpu_l = int(plan.get("cpu_layers") or 0)
        pct = int(plan.get("gpu_expert_pct") if plan.get("gpu_expert_pct") is not None else 100)
        if plan.get("split"):
            bits.append("2-GPU Split")
        elif cpu_l <= 0:
            bits.append("100% VRAM")
        else:
            bits.append(f"{pct}% GPU")
    return " · ".join(bits)


def _profile_matches_config(config: Config, active_model_id: str, model_id: str, patch: dict) -> bool:
    if catalog.resolve_model_id(active_model_id or config.model) != model_id:
        return False
    cfg = config.for_model(model_id)
    for key in ("autotune_mode", "strata_loop", "basalt_loop"):
        if key in patch and getattr(cfg, key, None) != patch[key]:
            return False
    if "slots" in patch and model_id in ("qwen4-basalt", "nvfp4-dflash2-32g") and cfg.slots != patch["slots"]:
        return False
    if basalt_engine.is_museglimmer(model_id):
        for key in ("basalt_kv", "vision", "slots", "spec_enabled"):
            if key in patch and getattr(cfg, key, None) != patch[key]:
                return False
    if basalt_engine.is_mistral5(model_id):
        for key in ("basalt_kv", "vision", "slots", "spec_enabled", "context_size"):
            if key in patch and getattr(cfg, key, None) != patch[key]:
                return False
    if basalt_engine.is_glm5(model_id):
        for key in ("spec_enabled", "second_gpu", "basalt_route_tail_skip", "basalt_route_prior"):
            if key in patch and getattr(cfg, key, None) != patch[key]:
                return False
        if "context_size" in patch and int(patch["context_size"] or 0) > 0:
            eff_ctx = basalt_engine.effective_context(cfg, model_id=model_id)
            if eff_ctx != int(patch["context_size"]):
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
    rx9070 = is_rx9070_16gb(card)
    gpu_lbl = hardware.short_name(card) if card else "GPU"
    strata_ok = strata_engine.select_engine_package(card, p) is not None
    rec = hardware.recommend_for_hardware(card, host_ram_gib=host_ram_gib, avail_ram_gib=avail_ram_gib, library=library)
    rec_preset = str(rec.get("recommended_preset") or "qwen4_balanced")
    rows = all_gpus or ([card] if card else [])
    sec = hardware.second_card(rows, card)
    tight_reserve = 512 if is_win else 384
    rx9070_mtp_reserve = strata_engine.rx9070_vram_reserve_mib(is_windows=is_win, mtp_on=True)
    rx9070_loop_reserve = strata_engine.rx9070_vram_reserve_mib(is_windows=is_win, mtp_on=False)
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
            "detail": "Peak RTX 5090 decode & prefill: Basalt NVFP4, tensor-core NVFP4 KV & DFlash-2 (1M ctx).",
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
    elif rx9070 and strata_ok:
        fast_def = {
            "id": "qwen4_fast",
            "name": "Speed",
            "badge": "100% VRAM",
            "model_id": "qwen4-strata-compact",
            "detail": (
                f"Tuned for {gpu_lbl}: Strata main engine (HIP RDNA 4) + MTP with "
                f"{rx9070_mtp_reserve} MiB {'WDDM' if is_win else 'MTP'} reserve "
                "(128K idle, 64K desktop; auto mmap PLE when RAM fits)."
            ),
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
                "strata_vram_reserve_mib": rx9070_mtp_reserve,
            },
        }
    elif strata_ok and (not nvidia or total_gib >= 11.5):
        fast_detail = (
            "Fastest Qwen4 decode on 12 GB GPU: native CUDA/HIP Strata Compact + MTP with dynamic GPU expert cache (~70–80% GPU)."
            if total_gib < 14.5
            else "Fastest Qwen4 decode on GPU: native HIP/CUDA + MTP, 0 CPU layers on 16 GB+."
        )
        fast_def = {
            "id": "qwen4_fast",
            "name": "Speed",
            "badge": "100% VRAM",
            "model_id": "qwen4-strata-compact",
            "detail": fast_detail,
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
            "detail": "Multi-agent RTX 5090 setup: Basalt batched NVFP4 KV, 1M context, 2 slots & DFlash-2.",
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
    elif rx9070 and strata_ok:
        bal_def = {
            "id": "qwen4_balanced",
            "name": "Allrounder",
            "badge": "Fast + Precise",
            "model_id": "qwen4-strata-iq2s",
            "detail": (
                f"Tuned for {gpu_lbl}: GSQ-RCO 2.75-bit natively on Strata HIP main engine + "
                "STRATA_SPEC_COST=1 + embedded MTP + Q8_0 PLE (reuses ISTA IQ2_S GGUF)."
            ),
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
        # RX 6800 XT (16 GB AMD / 32 GB RAM), 8–12 GB GPUs (RTX 4070 Ti / 3080 Ti / 4070), Intel Vulkan: ISTA IQ2_S sweet spot
        bal_detail = (
            "GSQ-RCO 2.75-bit on CUDA 13.5 + Q8_0 PLE (0 GiB VRAM) + zero-VRAM n-gram: calibrated 128K sweet spot on 12 GB."
            if nvidia
            else (
                f"Tuned for {gpu_lbl}: GSQ-RCO 2.75-bit on Vulkan + Q8_0 PLE (0 GiB VRAM) + DFlash-2 "
                "(100% VRAM resident when idle, dynamic CPU MoE under desktop load)."
                if rx9070
                else "GSQ-RCO 2.75-bit + Q8_0 PLE + DFlash-2 parallel drafter: 100% GPU on 16 GB cards."
            )
        )
        bal_def = {
            "id": "qwen4_balanced",
            "name": "Allrounder",
            "badge": "Fast + Precise",
            "model_id": "qwen4-ista-iq2s",
            "detail": bal_detail,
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
            "detail": "Basalt 8-bit MXFP8 + Q8_0 dense/PLE + INT8 KV + MTP (KLD 0.039 · 454 conv / 848 struct / 23K pp on 5090).",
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
    elif rx9070 and strata_ok:
        prec_def = {
            "id": "qwen4_precision",
            "name": "Max Precision",
            "badge": "Near-BF16",
            "model_id": "qwen4-strata-iq3xxs",
            "detail": (
                f"Tuned for {gpu_lbl}: GSQ-RCO 3.25-bit (near-BF16) natively on Strata HIP main engine + "
                "embedded MTP + Q8_0 PLE (dynamic RAM expert cache, reuses ISTA IQ3_XXS GGUF)."
            ),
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
        if nvidia and total_gib < 14.5:
            prec_detail = "GSQ-RCO 3.25-bit (near-BF16) on CUDA 13.5 + Q8_0 PLE + zero-VRAM n-gram: 128K max accuracy on 12 GB."
        elif nvidia:
            prec_detail = "GSQ-RCO 3.25-bit + Q8_0 PLE + MTP: beats standard Q4 quants without SSD spill."
        elif rx9070:
            prec_detail = (
                f"Tuned for {gpu_lbl}: GSQ-RCO 3.25-bit on Vulkan + Q8_0 PLE (0 GiB VRAM) + DFlash-2 — "
                "highest Qwen4 accuracy without SSD spill."
            )
        else:
            prec_detail = "GSQ-RCO 3.25-bit + Q8_0 PLE + DFlash-2 parallel drafter: beats standard Q4 quants without SSD spill."
        prec_def = {
            "id": "qwen4_precision",
            "name": "Max Precision",
            "badge": "Near-BF16",
            "model_id": "qwen4-ista-iq3xxs",
            "detail": prec_detail,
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

    # 4. Deep Reasoning (Looped-Qwen4 v2.2 on Basalt across 12–32 GB Blackwell, else Strata / Max Context)
    if blackwell and total_gib >= 11.0 and ram_ge_32:
        if total_gib >= 27.5:
            deep_b_mid = "qwen4-basalt"
            deep_b_detail = "Looped-Qwen4 v2.2 T=2 on Basalt NVFP4: 2 recurrent passes + MTP & 1M NVFP4 KV."
        elif total_gib >= 15.0:
            deep_b_mid = "qwen4-basalt-ista-iq3xxs"
            deep_b_detail = "Looped-Qwen4 v2.2 T=2 on Basalt ISTA IQ3_XXS: 2 recurrent passes + MTP & 1M NVFP4 KV."
        else:
            deep_b_mid = "qwen4-basalt-ista-iq2s"
            deep_b_detail = "Looped-Qwen4 v2.2 T=2 on Basalt ISTA IQ2_S: 2 recurrent passes + MTP & 1M NVFP4 KV."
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
    elif rx9070 and strata_ok:
        deep_def = {
            "id": "qwen4_deep",
            "name": "Deep Loop",
            "badge": "Loop T=2",
            "model_id": "qwen4-strata-compact",
            "detail": (
                f"Tuned for {gpu_lbl}: 2-pass Looped-Qwen4 on RDNA 4 HIP + WMMA prefill "
                f"(MTP off, {rx9070_loop_reserve} MiB reserve, auto-bypasses when Effort=Off)."
            ),
            "patch": {
                "autotune_mode": "max_speed",
                "backend": "auto",
                "context_size": 0,
                "slots": 1,
                "main_first": False,
                "vision": False,
                "spec_enabled": False,
                "strata_kv": "auto",
                "strata_ple": "auto",
                "strata_loop": "t2",
                "strata_vram_reserve_mib": rx9070_loop_reserve,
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
        cand = _preview_config(config, mid, raw["patch"])
        plan_sec = sec if cand.second_gpu else None
        plan = vram.plan_fit(
            cand, mid, card,
            backend=resolve_backend(cand.backend, card) if plat is None else None,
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
            "engine_short": _profile_engine_short(engine, plan, card),
            "summary": _profile_plan_line(engine, plan),
            "detail": raw["detail"],
            "ok": bool(plan.get("ok")),
            "ready": bool(cat_item.get("ready")) if cat_item else None,
            "missing_gb": float(cat_item.get("missing_gb") or 0.0) if cat_item else None,
            "patch": dict(raw["patch"]),
            "plan": plan,
        })
    return profiles


def rx9070_multi_agent_patch(*, plat: str | None = None) -> dict:
    """Return the 2-slot Multi Agent Strata Compact patch tuned for 16 GB RX 9070 / RX 9070 XT."""
    is_win = (plat or ("windows" if os.name == "nt" else "linux")) == "windows"
    return {
        "autotune_mode": "balanced",
        "backend": "auto",
        "context_size": 0,  # auto_target_context caps to 128K (2 slots) or 64K (3-4 slots) on 16 GB RX 9070
        "slots": 2,
        "main_first": True,
        "vision": False,
        "spec_enabled": True,
        "strata_kv": "q4_0",
        "strata_ple": "auto",
        "strata_loop": "off",
        "strata_vram_reserve_mib": strata_engine.rx9070_vram_reserve_mib(is_windows=is_win, mtp_on=True),
    }


def build_inkling_profiles(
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
    """Build 4 hardware-adapted 1-click Inkling 2 Mini default profiles (Speed, Allrounder, Max Precision, Long Context)."""
    p = plat or ("windows" if os.name == "nt" else "linux")
    is_win = p == "windows"
    h = host or {}
    host_ram_gib = float(h.get("ram_total_gib") or 0.0)
    avail_ram_gib = float(h.get("ram_avail_gib") or 0.0)
    mem_total_mib = float(card.get("mem_total") or 0.0) if card else 0.0
    total_gib = mem_total_mib / 1024.0
    blackwell = is_blackwell(card)
    rx9070 = is_rx9070_16gb(card)
    gpu_lbl = hardware.short_name(card) if card else "GPU"
    fp4_kv = blackwell and resolve_backend("auto", card) == "cuda" and is_win
    compact_kv = "nvfp4/nvfp4" if fp4_kv else "q4_0/q4_0"
    ram_cache = 8 if host_ram_gib >= 64.0 else (4 if host_ram_gib >= 28.0 else 0)
    rows = all_gpus or ([card] if card else [])
    sec = hardware.second_card(rows, card)

    def _base_patch(mode: str, *, ctx: int = 0, kv: str = "auto", slots: int = 1, main_first: bool = False) -> dict:
        return {
            "autotune_mode": mode,
            "backend": "auto",
            "context_size": ctx,
            "kv_cache": kv,
            "fit_context": True,
            "slots": slots,
            "main_first": main_first,
            "vision": False,
            "spec_enabled": True,
            "second_gpu": False,
            "ram_cache_gib": ram_cache,
        }

    if blackwell and total_gib >= 27.5:
        rec_id = "inkling_fast"
        defs = [
            {
                "id": "inkling_fast",
                "name": "Speed",
                "badge": "Solo Peak",
                "model_id": "nvfp4-dflash2-32g",
                "detail": "Official NVFP4 + DFlash-2 Q8 + tensor-core NVFP4 KV: 270+ tok/s solo peak on RTX 5090.",
                "patch": _base_patch("max_speed", kv="nvfp4/nvfp4"),
            },
            {
                "id": "inkling_balanced",
                "name": "Allrounder",
                "badge": "262K · 2 Slots",
                "model_id": "nvfp4-dflash2-32g",
                "detail": "Official NVFP4 + DFlash-2 Q8 with 2 unified slots for parallel agent & subagent coding.",
                "patch": _base_patch("balanced", kv="nvfp4/nvfp4", slots=2, main_first=True),
            },
            {
                "id": "inkling_precision",
                "name": "Max Precision",
                "badge": "8-Bit Ref",
                "model_id": "q8xl-dflash2-32g",
                "detail": "Full 8-bit dynamic weights + unquantized BF16 DFlash-2 reference drafter (262K).",
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_long",
                "name": "Long Context",
                "badge": "512K–1M",
                "model_id": "nvfp4-dflash2-32g",
                "detail": "Stretches Inkling NVFP4 + DFlash-2 Q8 to 512K–1M repo context via NVFP4 KV.",
                "patch": _base_patch("max_context", kv="nvfp4/nvfp4"),
            },
        ]
    elif total_gib >= 27.5:
        rec_id = "inkling_balanced"
        defs = [
            {
                "id": "inkling_fast",
                "name": "Speed",
                "badge": "Compact 4-Bit",
                "model_id": "iq4xs-dflash2-24g",
                "detail": "Compact 4-bit UD-IQ4_XS + DFlash-2 Q8 + Q4_0 KV for peak decode throughput on 32 GB.",
                "patch": _base_patch("max_speed", kv="q4_0/q4_0"),
            },
            {
                "id": "inkling_balanced",
                "name": "Allrounder",
                "badge": "Universal 4-Bit",
                "model_id": "q4xl-dflash2-32g",
                "detail": "Unsloth Dynamic 4-bit XL + DFlash-2 Q8 + ngram-mod: 262K coding sweet spot on 32 GB.",
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_precision",
                "name": "Max Precision",
                "badge": "8-Bit Ref",
                "model_id": "q8xl-dflash2-32g",
                "detail": "Full 8-bit dynamic weights + unquantized BF16 DFlash-2 reference drafter.",
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_long",
                "name": "Long Context",
                "badge": "Max Context",
                "model_id": "q4xl-dflash2-32g",
                "detail": "Stretches UD-Q4_K_XL + DFlash-2 Q8 to maximum repo context with compact Q4_0 KV.",
                "patch": _base_patch("max_context", kv="q4_0/q4_0"),
            },
        ]
    elif total_gib >= 22.0:
        rec_id = "inkling_balanced"
        defs = [
            {
                "id": "inkling_fast",
                "name": "Speed",
                "badge": "Fast 4-Bit",
                "model_id": "iq4xs-dflash2-24g",
                "detail": "UD-IQ4_XS + DFlash-2 Q8 + 128K compact KV for peak 24 GB decode with wide VRAM headroom.",
                "patch": _base_patch("max_speed", ctx=131_072, kv=compact_kv),
            },
            {
                "id": "inkling_balanced",
                "name": "Allrounder",
                "badge": "24 GB Best",
                "model_id": "iq4xs-dflash2-24g",
                "detail": "UD-IQ4_XS + DFlash-2 Q8 + ngram-mod: 100% VRAM with full 262K repo context on 24 GB.",
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_precision",
                "name": "Max Precision",
                "badge": "Official IQ4",
                "model_id": "iq4nl-dflash2-24g",
                "detail": "Official ggml-org imatrix IQ4_NL (KLD 0.0095) + Q8_0 attention + DFlash-2 Q8.",
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_long",
                "name": "Long Context",
                "badge": "Max Context",
                "model_id": "iq4xs-dflash2-24g",
                "detail": "Stretches UD-IQ4_XS beyond 262K on 24 GB with compact quantized KV.",
                "patch": _base_patch("max_context", kv=compact_kv),
            },
        ]
    elif rx9070:
        rec_id = "inkling_balanced"
        defs = [
            {
                "id": "inkling_fast",
                "name": "Speed",
                "badge": "100% VRAM",
                "model_id": "q2xl-dflash2-12g",
                "detail": (
                    f"Tuned for {gpu_lbl}: UD-Q2_K_XL + DFlash-2 Q4 + 128K Q4_0 KV on Vulkan — "
                    "stays 100% in VRAM even with ~2.5 GiB desktop load."
                ),
                "patch": _base_patch("max_speed", ctx=131_072, kv="q4_0/q4_0"),
            },
            {
                "id": "inkling_balanced",
                "name": "Allrounder",
                "badge": "100% VRAM",
                "model_id": "iq3-dflash2",
                "detail": (
                    f"Tuned for {gpu_lbl}: 3-bit UD-IQ3_XXS + DFlash-2 Q4 + ngram-mod on Vulkan — "
                    "64K coding sweet spot (100% VRAM down to ~14.5 GiB free, Loop Core always GPU)."
                ),
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_precision",
                "name": "Max Precision",
                "badge": "3-Bit XL",
                "model_id": "q3xl-ngram",
                "detail": (
                    f"Tuned for {gpu_lbl}: highest 3-bit XL precision (13.6 GB) + zero-VRAM ngram-mod on Vulkan "
                    "(32K, 100% VRAM when idle, Loop Core always GPU)."
                ),
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_long",
                "name": "Long Context",
                "badge": "256K VRAM",
                "model_id": "q2xl-dflash2-12g",
                "detail": (
                    f"Tuned for {gpu_lbl}: UD-Q2_K_XL + DFlash-2 Q4 capped at 256K Q4_0 KV on Vulkan — "
                    "fits 100% in VRAM when idle instead of offloading half the blocks."
                ),
                "patch": _base_patch("max_context", ctx=262_144, kv="q4_0/q4_0"),
            },
        ]
    elif total_gib >= 14.5:
        rec_id = "inkling_balanced"
        defs = [
            {
                "id": "inkling_fast",
                "name": "Speed",
                "badge": "100% VRAM",
                "model_id": "q2xl-dflash2-12g",
                "detail": "UD-Q2_K_XL + DFlash-2 Q4: 100% VRAM with huge headroom & 128K context on 16 GB.",
                "patch": _base_patch("max_speed", kv=compact_kv),
            },
            {
                "id": "inkling_balanced",
                "name": "Allrounder",
                "badge": "16 GB Best",
                "model_id": "iq3-dflash2",
                "detail": "3-bit UD-IQ3_XXS + DFlash-2 Q4 + ngram-mod: 100% VRAM coding sweet spot on 16 GB.",
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_precision",
                "name": "Max Precision",
                "badge": "3-Bit XL",
                "model_id": "q3xl-ngram",
                "detail": "Highest 3-bit XL precision (13.6 GB) + zero-VRAM ngram-mod for hard refactors on 16 GB.",
                "patch": _base_patch("balanced", kv="auto"),
            },
            {
                "id": "inkling_long",
                "name": "Long Context",
                "badge": "256K+",
                "model_id": "q2xl-dflash2-12g",
                "detail": "Stretches UD-Q2_K_XL to 256K+ repo context in 16 GB VRAM.",
                "patch": _base_patch("max_context", kv=compact_kv),
            },
        ]
    else:
        # 12 GB class (RTX 4070 Ti 12 GB, RTX 3080 Ti, RTX 4070, RTX 5070, RX 6700 XT) & tight GPUs:
        # Uses looped-aware Prelude+Coda MoE offload so all 12 Loop Core blocks (75% compute) stay 100% on GPU!
        rec_id = "inkling_balanced"
        defs = [
            {
                "id": "inkling_fast",
                "name": "Speed",
                "badge": "100% VRAM",
                "model_id": "iq2-128k-dflash2",
                "detail": "Smallest 8.5 GB UD-IQ2_XXS + DFlash-2 Q8: 64K at up to 100% VRAM on 12 GB (Loop Core always 100% GPU).",
                "patch": _base_patch("max_speed", ctx=65_536, kv=compact_kv),
            },
            {
                "id": "inkling_balanced",
                "name": "Allrounder",
                "badge": "12 GB Best",
                "model_id": "q2xl-dflash2-12g",
                "detail": "UD-Q2_K_XL (attention above 2-bit) + DFlash-2 Q4: ~83–92% GPU with 100% Loop Core on GPU (64K).",
                "patch": _base_patch("balanced", kv=compact_kv),
            },
            {
                "id": "inkling_precision",
                "name": "Max Precision",
                "badge": "3-Bit · Core GPU",
                "model_id": "iq3-dflash2",
                "detail": "3-bit UD-IQ3_XXS + DFlash-2 Q4 on 12 GB via Prelude/Coda offload: all 12 Loop Core blocks stay 100% GPU.",
                "patch": _base_patch("balanced", kv=compact_kv),
            },
            {
                "id": "inkling_long",
                "name": "Long Context",
                "badge": "256K Context",
                "model_id": "iq2-128k-dflash2",
                "detail": "Stretches UD-IQ2_XXS to 256K repo context on 12 GB via Prelude/Coda offload + auto drafter fallback.",
                "patch": _base_patch("max_context", kv=compact_kv),
            },
        ]

    cat_by_id = {item["id"]: item for item in (catalog_items or []) if isinstance(item, dict) and item.get("id")}
    profiles: list[dict] = []
    for raw in defs:
        mid = raw["model_id"]
        spec = catalog.get_model(mid, library) or {}
        engine = str(spec.get("engine") or "llama_inkling")
        cand = _preview_config(config, mid, raw["patch"])
        plan_sec = sec if cand.second_gpu else None
        plan = vram.plan_fit(
            cand, mid, card,
            backend=resolve_backend(cand.backend, card) if plat is None else None,
            host_ram_gib=host_ram_gib,
            avail_ram_gib=avail_ram_gib,
            second_card=plan_sec,
            library=library,
        )
        cat_item = cat_by_id.get(mid)
        badge = raw["badge"]
        if raw["id"] == "inkling_fast" and total_gib < 14.5 and plan.get("ok"):
            cpu_l = int(plan.get("cpu_layers") or 0)
            pct = int(plan.get("gpu_expert_pct") or 100)
            badge = "100% VRAM" if cpu_l <= 0 else f"{pct}% GPU"
        elif rx9070 and plan.get("ok"):
            cpu_l = int(plan.get("cpu_layers") or 0)
            pct = int(plan.get("gpu_expert_pct") or 100)
            ctx_lbl = _fmt_ctx_short(int(plan.get("context") or 0))
            if raw["id"] == "inkling_long":
                badge = f"{ctx_lbl} VRAM" if cpu_l <= 0 else f"{ctx_lbl} · {pct}% GPU"
            elif raw["id"] in ("inkling_fast", "inkling_balanced"):
                badge = "100% VRAM" if cpu_l <= 0 else f"{pct}% GPU"
        profiles.append({
            "id": raw["id"],
            "name": raw["name"],
            "badge": badge,
            "recommended": raw["id"] == rec_id,
            "active": _profile_matches_config(config, active_model_id, mid, raw["patch"]),
            "model_id": mid,
            "model_short": spec.get("short", mid),
            "model_title": spec.get("title", mid),
            "engine": engine,
            "engine_short": _profile_engine_short(engine, plan, card),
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


def get_inkling_profile(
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
    for prof in build_inkling_profiles(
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


def build_glm5_profiles(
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
    """Build 5 hardware-adapted 1-click GLM-5.3 Flash / Steam 320B default profiles for 32 GB Blackwell + 96+ GB RAM hosts."""
    h = host or {}
    host_ram_gib = float(h.get("ram_total_gib") or 0.0)
    avail_ram_gib = float(h.get("ram_avail_gib") or 0.0)
    mem_total_mib = float(card.get("mem_total") or 0.0) if card else 0.0
    total_gib = mem_total_mib / 1024.0
    if card is None or not is_blackwell(card) or total_gib < 27.5:
        return []
    if host_ram_gib > 0.0 and host_ram_gib < 92.0:
        return []

    rows = all_gpus or [card]
    ampere_rows = [
        r for r in rows
        if r.get("index") == card.get("index")
        or r.get("compute_major") is None
        or int(r.get("compute_major") or 0) == 0
        or int(r["compute_major"]) >= 8
    ]
    sec_nvidia = hardware.second_card(ampere_rows, card, min_free_mib=0.0)
    sec_free_mib = float(sec_nvidia.get("mem_free") or 0.0) if sec_nvidia is not None else 0.0
    peer_ready = sec_nvidia is not None and sec_free_mib >= vram.MIN_BASALT_PEER_FREE_MIB
    peer_name = hardware.short_name(sec_nvidia) if sec_nvidia is not None else "2nd GPU"

    def _glm_patch(mode: str, *, ctx: int, spec: bool, second_gpu: bool = False) -> dict:
        return {
            "autotune_mode": mode,
            "backend": "auto",
            "context_size": ctx,
            "slots": 1,
            "main_first": False,
            "vision": False,
            "spec_enabled": spec,
            "second_gpu": second_gpu,
            "basalt_memory": "auto",
            "basalt_conversation_cache_gib": -1,
            "basalt_loop": "off",
            "basalt_kv": "auto",
            "basalt_drafter": "auto",
            "basalt_route_tail_skip": 0,
            "basalt_route_prior": 0.0,
        }

    rec_id = "glm5_speed" if 0.0 < host_ram_gib < 120.0 else "glm5_balanced" if 0.0 < host_ram_gib < 180.0 else "glm5_flash"
    peer_badge = "2× GPU · 32K" if peer_ready else ("Free GPU 1 · 32K" if sec_nvidia is not None else "Needs 2nd GPU")
    peer_detail = (
        f"EXL3 Hybrid 3.14/2.0 split across {hardware.short_name(card)} + {peer_name} (--gpu 0,1 --gpu-mode peer, "
        "32K ctx, --spec 3, 512 MiB reserve). Requires Basalt 0.9.0-loop2+."
        if sec_nvidia is not None
        else "Offloads extra EXL3 Hybrid experts onto a 2nd Ampere/Ada NVIDIA GPU (--gpu 0,1 --gpu-mode peer, 32K ctx). Requires Basalt 0.9.0-loop2+."
    )
    defs = [
        {
            "id": "glm5_flash",
            "name": "GLM-5.3 Flash",
            "badge": "Official · 64K",
            "model_id": basalt_engine.KEY_GLM_FLASH_NVFP4,
            "detail": (
                "Z.ai's original model with NVIDIA's NVFP4 experts (182.6 GB download). "
                "64K context, exact Top-8 routing, about 168 GiB of free RAM."
            ),
            "patch": _glm_patch("balanced", ctx=65_536, spec=False, second_gpu=False),
        },
        {
            "id": "glm5_speed",
            "name": "Hybrid Speed",
            "badge": "2.30 bpw · 32K",
            "model_id": basalt_engine.KEY_GLM_STEAM_EXL3_HYBRID,
            "detail": (
                "Fastest solo-GPU preset: EXL3 v8 hybrid (top 84/288 hot experts at 3–4 bpw, cold 2.0 bpw; 92.3 GiB), "
                "32K ctx, exact Top-8 routing, --spec 3, CUDA graphs & 512 MiB reserve (Basalt 0.9.0-loop2+)."
            ),
            "patch": _glm_patch("max_speed", ctx=32_768, spec=True, second_gpu=False),
        },
        {
            "id": "glm5_peer",
            "name": "Dual-GPU Peer",
            "badge": peer_badge,
            "model_id": basalt_engine.KEY_GLM_STEAM_EXL3_HYBRID,
            "detail": peer_detail,
            "patch": _glm_patch("max_speed", ctx=32_768, spec=True, second_gpu=True),
        },
        {
            "id": "glm5_balanced",
            "name": "EXL3 Balanced",
            "badge": "3.14 bpw · 64K",
            "model_id": basalt_engine.KEY_GLM_STEAM_EXL3,
            "detail": (
                "Everyday sweet spot: EXL3 3.14bpw (118.0 GiB, fits under Windows 50% pin cap on 256 GB RAM), "
                "64K ctx, exact Top-8 routing & pinned blk.45 MTP (--spec 3)."
            ),
            "patch": _glm_patch("balanced", ctx=65_536, spec=True, second_gpu=False),
        },
        {
            "id": "glm5_precision",
            "name": "Max Precision",
            "badge": "NVFP4 · Exact",
            "model_id": basalt_engine.KEY_GLM_STEAM_NVFP4,
            "detail": (
                "Highest local fidelity: calibrated NVFP4 (170.1 GiB, KLD 0.107 [20c] / 0.124 [100c]), "
                "strict 1-token decode (--spec 0), exact Top-8 routing, FP32 KDA/MLA caches & 64K ctx."
            ),
            "patch": _glm_patch("balanced", ctx=65_536, spec=False, second_gpu=False),
        },
    ]

    cat_by_id = {item["id"]: item for item in (catalog_items or []) if isinstance(item, dict) and item.get("id")}
    profiles: list[dict] = []
    for raw in defs:
        mid = raw["model_id"]
        spec = catalog.get_model(mid, library) or {}
        engine = str(spec.get("engine") or "basalt")
        cand = _preview_config(config, mid, raw["patch"])
        plan_sec = sec_nvidia if cand.second_gpu else None
        plan = vram.plan_fit(
            cand, mid, card,
            backend=resolve_backend(cand.backend, card) if plat is None else None,
            host_ram_gib=host_ram_gib,
            avail_ram_gib=avail_ram_gib,
            second_card=plan_sec,
            library=library,
        )
        ok = bool(plan.get("ok"))
        summary = _profile_plan_line(engine, plan)
        if raw["id"] == "glm5_peer":
            if sec_nvidia is None:
                ok = False
                summary = "Requires 2nd NVIDIA GPU (Ampere+, >=2.5 GiB free)"
            elif not peer_ready:
                summary = f"{summary} · free >=2.5 GiB on {peer_name}"
        cat_item = cat_by_id.get(mid)
        profiles.append({
            "id": raw["id"],
            "name": raw["name"],
            "badge": raw["badge"],
            "recommended": raw["id"] == rec_id,
            "active": _profile_matches_config(config, active_model_id, mid, raw["patch"]),
            "model_id": mid,
            "model_short": spec.get("short", mid),
            "model_title": spec.get("title", mid),
            "engine": engine,
            "engine_short": _profile_engine_short(engine, plan, card),
            "summary": summary,
            "detail": raw["detail"],
            "ok": ok,
            "ready": bool(cat_item.get("ready")) if cat_item else None,
            "missing_gb": float(cat_item.get("missing_gb") or 0.0) if cat_item else None,
            "patch": dict(raw["patch"]),
            "plan": plan,
        })
    return profiles


def get_glm5_profile(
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
    for prof in build_glm5_profiles(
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


def build_muse_profiles(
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
    """Build 4 hardware-adapted 1-click Muse Glimmer 1.5 presets (Speed, Official, Uncensored, Security / Red-Team)."""
    h = host or {}
    host_ram_gib = float(h.get("ram_total_gib") or 0.0)
    avail_ram_gib = float(h.get("ram_avail_gib") or 0.0)
    mem_total_mib = float(card.get("mem_total") or 0.0) if card else 0.0
    total_gib = mem_total_mib / 1024.0
    blackwell = is_blackwell(card)
    rows = all_gpus or ([card] if card else [])
    sec = hardware.second_card(rows, card)
    use_basalt = bool(blackwell and total_gib >= 14.5)

    def _basalt_patch(mode: str, *, kv: str, vision: bool, slots: int) -> dict:
        return {
            "autotune_mode": mode,
            "backend": "auto",
            "context_size": 0,
            "slots": slots,
            "main_first": False,
            "vision": vision,
            "spec_enabled": True,
            "second_gpu": False,
            "basalt_memory": "auto",
            "basalt_conversation_cache_gib": -1,
            "basalt_loop": "off",
            "basalt_kv": kv,
            "basalt_drafter": "auto",
        }

    def _gguf_patch(mode: str, *, kv: str, vision: bool, second_gpu: bool = False) -> dict:
        return {
            "autotune_mode": mode,
            "backend": "auto",
            "context_size": 0,
            "fit_context": True,
            "slots": 1,
            "main_first": False,
            "vision": vision,
            "spec_enabled": True,
            "kv_cache": kv,
            "second_gpu": second_gpu,
        }

    if use_basalt:
        offload_note = (
            " (16 GB Blackwell host-RAM offload via Basalt 0.10.0 + PR #3363)"
            if total_gib < 27.5
            else " (100% VRAM on 32 GB Blackwell)"
        )
        defs = [
            {
                "id": "muse_fast",
                "name": "Speed",
                "badge": "Basalt · FP8 KV",
                "model_id": basalt_engine.KEY_MUSE_OFFICIAL,
                "detail": (
                    f"Peak Muse Glimmer 1.5 NVFP4 speed on Basalt 0.10.0{offload_note}: "
                    "FP8 KV (6.5 KiB/pos), DFlash-2 (--spec 16), 1 slot & Vision off (~267 conv / 918 struct tok/s on RTX 5090)."
                ),
                "patch": _basalt_patch("max_speed", kv="fp8", vision=False, slots=1),
            },
            {
                "id": "muse_official",
                "name": "Official · 1M",
                "badge": "Basalt · INT8 KV",
                "model_id": basalt_engine.KEY_MUSE_OFFICIAL,
                "detail": (
                    f"Meta Official Muse Glimmer 1.5 30B NVFP4 on Basalt 0.10.0{offload_note}: "
                    "near-lossless INT8 KV (6.9 KiB/pos, KLD 0.0098), DFlash-2 (--spec 16), dynamic Vision + Video (0 GiB VRAM idle) & up to 1M context."
                ),
                "patch": _basalt_patch("balanced", kv="int8", vision=True, slots=2 if total_gib >= 27.5 else 1),
            },
            {
                "id": "muse_uncensored",
                "name": "Uncensored",
                "badge": "Surgical NVFP4",
                "model_id": basalt_engine.KEY_MUSE_UNCENSORED,
                "detail": (
                    "Bzzimmy Surgical Uncensored NVFP4 on Basalt 0.10.0 + DFlash-2: minimal refusal-direction edit "
                    "(shares shard 5 & tokenizer zero-copy with Official NVFP4), INT8 KV & dynamic Vision + Video."
                ),
                "patch": _basalt_patch("balanced", kv="int8", vision=True, slots=1),
            },
            {
                "id": "muse_cyber",
                "name": "Security / Red-Team",
                "badge": "OpenUncensored",
                "model_id": basalt_engine.KEY_MUSE_OPENUNCENSORED,
                "detail": (
                    "Muse Glimmer 1.5 OpenUncensored NVFP4 on Basalt 0.10.0 + DFlash-2 (INT8 KV): removes false-positive security/red-team refusals "
                    "while keeping full 1.5 coding & Terminal-Bench strength. No dedicated 1.5 Cyber SFT exists on HF yet — "
                    "pick muse-glimmer-cyberdefend-q4 for the 1.0 CyberDefend GGUF."
                ),
                "patch": _basalt_patch("balanced", kv="int8", vision=False, slots=1),
            },
        ]
    elif total_gib >= 22.0:
        defs = [
            {
                "id": "muse_fast",
                "name": "Speed",
                "badge": "KLDQ IQ3 · Fast",
                "model_id": "muse-glimmer-fast-iq3",
                "detail": "Fastest 24–32 GB GGUF: Akahsizrr KLDQ-v4 MCKP IQ3_XXS (11.2 GB) + DFlash-2 Q4_0 (--spec-draft-n-max 16) + Q8_0 KV, Vision off.",
                "patch": _gguf_patch("max_speed", kv="q8_0/q8_0", vision=False),
            },
            {
                "id": "muse_official",
                "name": "Official · Q4",
                "badge": "Meta INT4-Q4_K",
                "model_id": "muse-glimmer-official-q4",
                "detail": "Official Meta Muse Glimmer 1.5 INT4-Q4_K (15.7 GB) + Meta DFlash-2 + INT4 Vision/Video mmproj.",
                "patch": _gguf_patch("balanced", kv="auto", vision=True),
            },
            {
                "id": "muse_uncensored",
                "name": "Uncensored",
                "badge": "AtomicChat Q4",
                "model_id": "muse-glimmer-uncensored-q4",
                "detail": "AtomicChat Uncensored Q4_K_M (16.9 GB) + Meta DFlash-2 + Vision/Video mmproj on llama.cpp.",
                "patch": _gguf_patch("balanced", kv="auto", vision=True),
            },
            {
                "id": "muse_cyber",
                "name": "Security / Red-Team",
                "badge": "CyberDefend 1.0",
                "model_id": "muse-glimmer-cyberdefend-q4",
                "detail": (
                    "Dedicated CyberDefend abliterated fine-tune (Muse Glimmer 1.0 · 34L pruned, Q4_K_M, 16.9 GB). "
                    "Switch to muse-glimmer-uncensored-q4 if you need Muse 1.5's newer coding & reasoning."
                ),
                "patch": _gguf_patch("balanced", kv="auto", vision=False),
            },
        ]
    elif total_gib >= 14.5:
        defs = [
            {
                "id": "muse_fast",
                "name": "Speed",
                "badge": "IQ2_XXS · Fast",
                "model_id": "muse-glimmer-fast-iq2",
                "detail": "Ultra-fast 16 GB GGUF: Unsloth UD-IQ2_XXS (10.7 GB) + DFlash-2 Q4_0 + Q4_0 KV with huge context headroom.",
                "patch": _gguf_patch("max_speed", kv="q4_0/q4_0", vision=False),
            },
            {
                "id": "muse_official",
                "name": "Official · IQ3",
                "badge": "KLDQ IQ3_XXS",
                "model_id": "muse-glimmer-fast-iq3",
                "detail": "Fast Hessian MCKP KLDQ-v4 IQ3_XXS (11.2 GB) + DFlash-2 Q4_0, tuned for 16 GB VRAM with Q4_0 KV.",
                "patch": _gguf_patch("balanced", kv="q4_0/q4_0", vision=False),
            },
            {
                "id": "muse_uncensored",
                "name": "Uncensored",
                "badge": "RCO IQ3",
                "model_id": "muse-glimmer-uncensored-iq3",
                "detail": "AtomicChat Uncensored RCO IQ3 (10.6 GB) + DFlash-2 Q4_0 — fits 16 GB VRAM cleanly with Q4_0 KV.",
                "patch": _gguf_patch("balanced", kv="q4_0/q4_0", vision=False),
            },
            {
                "id": "muse_cyber",
                "name": "Security / Red-Team",
                "badge": "Uncensored 1.5",
                "model_id": "muse-glimmer-uncensored-iq3",
                "detail": (
                    "AtomicChat Uncensored 1.5 RCO IQ3 (10.6 GB) tuned for 16 GB security/red-team workflows without refusals "
                    "(CyberDefend 1.0 Q4_K_M is 16.9 GB and requires 24 GB+ VRAM)."
                ),
                "patch": _gguf_patch("max_speed", kv="q4_0/q4_0", vision=False),
            },
        ]
    else:
        has_sec = sec is not None and float(sec.get("mem_free") or 0.0) >= vram.MIN_SECOND_GPU_FREE_MIB
        target = strata_engine.detect_engine_target(card, plat)
        use_glimmer = total_gib >= 11.5 and target is not None and target[0] == "cuda"
        uncensored = {
            "badge": "Strata IQ3",
            "model_id": "muse-glimmer-strata-atomic-iq3",
            "detail": "AtomicChat RCO IQ3 (10.65 GB) on Strata Glimmer with 128K context on a single 12 GB GPU.",
            "patch": {"autotune_mode": "balanced", "backend": "auto", "context_size": 131_072,
                      "slots": 1, "main_first": False, "vision": False, "second_gpu": False,
                      "spec_enabled": True, "strata_drafting": "auto", "glimmer_kv": "auto"},
        } if use_glimmer else {
            "badge": "RCO IQ2",
            "model_id": "muse-glimmer-uncensored-iq2",
            "detail": "AtomicChat Uncensored RCO IQ2 (9.8 GB) with zero-VRAM n-gram.",
            "patch": _gguf_patch("balanced", kv="q4_0/q4_0", vision=False, second_gpu=has_sec),
        }
        defs = [
            {
                "id": "muse_fast",
                "name": "Speed",
                "badge": "IQ2_XXS · 12 GB",
                "model_id": "muse-glimmer-fast-iq2",
                "detail": "Fastest 12 GB Muse Glimmer 1.5: Unsloth UD-IQ2_XXS (10.7 GB) with Q4_0 KV and zero-VRAM n-gram.",
                "patch": _gguf_patch("max_speed", kv="q4_0/q4_0", vision=False, second_gpu=False),
            },
            {
                "id": "muse_official",
                "name": "Official · 12 GB",
                "badge": "UD-IQ2_XXS",
                "model_id": "muse-glimmer-fast-iq2",
                "detail": "Muse Glimmer 1.5 Unsloth UD-IQ2_XXS (10.7 GB) auto-fitted for 12 GB VRAM.",
                "patch": _gguf_patch("balanced", kv="q4_0/q4_0", vision=False, second_gpu=False),
            },
            {
                "id": "muse_uncensored",
                "name": "Uncensored",
                **uncensored,
            },
            {
                "id": "muse_cyber",
                "name": "Security / Red-Team",
                "badge": "2-GPU Split" if has_sec else "24 GB+",
                "model_id": "muse-glimmer-cyberdefend-q4",
                "detail": (
                    "Dedicated CyberDefend abliterated fine-tune (Muse Glimmer 1.0 · 34L pruned, 16.9 GB) — "
                    "requires 2-GPU split or 24 GB+ VRAM."
                ),
                "patch": _gguf_patch("balanced", kv="q4_0/q4_0", vision=False, second_gpu=has_sec),
            },
        ]

    cat_by_id = {item["id"]: item for item in (catalog_items or []) if isinstance(item, dict) and item.get("id")}
    profiles: list[dict] = []
    for raw in defs:
        mid = raw["model_id"]
        spec = catalog.get_model(mid, library) or {}
        engine = str(spec.get("engine") or "basalt")
        cand = _preview_config(config, mid, raw["patch"])
        plan_sec = sec if cand.second_gpu else None
        plan = vram.plan_fit(
            cand, mid, card,
            backend=resolve_backend(cand.backend, card) if plat is None else None,
            host_ram_gib=host_ram_gib,
            avail_ram_gib=avail_ram_gib,
            second_card=plan_sec,
            library=library,
        )
        cat_item = cat_by_id.get(mid)
        profiles.append({
            "id": raw["id"],
            "name": raw["name"],
            "badge": raw["badge"],
            "recommended": raw["id"] == "muse_official",
            "active": _profile_matches_config(config, active_model_id, mid, raw["patch"]),
            "model_id": mid,
            "model_short": spec.get("short", mid),
            "model_title": spec.get("title", mid),
            "engine": engine,
            "engine_short": _profile_engine_short(engine, plan, card),
            "summary": _profile_plan_line(engine, plan),
            "detail": raw["detail"],
            "ok": bool(plan.get("ok")),
            "ready": bool(cat_item.get("ready")) if cat_item else None,
            "missing_gb": float(cat_item.get("missing_gb") or 0.0) if cat_item else None,
            "patch": dict(raw["patch"]),
            "plan": plan,
        })
    return profiles


def get_muse_profile(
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
    for prof in build_muse_profiles(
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


def build_mistral5_profiles(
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
    """Build 4 hardware-adapted 1-click Mistral 5 Nano presets (Speed, Official · 1M, Uncensored, Cybersecurity)."""
    h = host or {}
    host_ram_gib = float(h.get("ram_total_gib") or 0.0)
    avail_ram_gib = float(h.get("ram_avail_gib") or 0.0)
    mem_total_mib = float(card.get("mem_total") or 0.0) if card else 0.0
    total_gib = mem_total_mib / 1024.0
    blackwell = is_blackwell(card)
    rows = all_gpus or ([card] if card else [])
    sec = hardware.second_card(rows, card)
    ram_ge_56 = host_ram_gib <= 0.0 or host_ram_gib >= 56.0
    ram_ge_44 = host_ram_gib <= 0.0 or host_ram_gib >= 44.0
    use_basalt = bool(blackwell and total_gib >= 14.5 and ram_ge_56)

    def _basalt_patch(mode: str, *, kv: str, vision: bool, slots: int, ctx: int = 0) -> dict:
        return {
            "autotune_mode": mode,
            "backend": "auto",
            "context_size": ctx,
            "slots": slots,
            "main_first": False,
            "vision": vision,
            "spec_enabled": True,
            "second_gpu": False,
            "basalt_memory": "auto",
            "basalt_conversation_cache_gib": -1,
            "basalt_loop": "off",
            "basalt_kv": kv,
            "basalt_drafter": "auto",
        }

    def _gguf_patch(mode: str, *, kv: str, vision: bool, ctx: int = 0, second_gpu: bool = False) -> dict:
        return {
            "autotune_mode": mode,
            "backend": "auto",
            "context_size": ctx,
            "fit_context": True,
            "slots": 1,
            "main_first": False,
            "vision": vision,
            "spec_enabled": True,
            "kv_cache": kv,
            "second_gpu": second_gpu,
        }

    if use_basalt:
        vram_note = (
            "~270/512 hot experts cached on 32 GB Blackwell"
            if total_gib >= 27.5
            else f"hot experts cached on {total_gib:.0f} GB Blackwell + RAM expert tier"
        )
        defs = [
            {
                "id": "mistral5_fast",
                "name": "Speed",
                "badge": "Basalt · FP8 KV",
                "model_id": basalt_engine.KEY_MISTRAL5_OFFICIAL,
                "detail": (
                    f"Peak Mistral 5 Nano MXFP4 speed on Basalt 0.10.0 ({vram_note}): "
                    "64K FP8 KV (maximizes VRAM experts), built-in MTP (--spec 4), 1 slot & Vision off (~283 conv / 447 struct tok/s on RTX 5090)."
                ),
                "patch": _basalt_patch("max_speed", kv="fp8", vision=False, slots=1, ctx=65_536),
            },
            {
                "id": "mistral5_official",
                "name": "Official · 1M",
                "badge": "Basalt · INT8 KV",
                "model_id": basalt_engine.KEY_MISTRAL5_OFFICIAL,
                "detail": (
                    f"Official Mistral 5 Nano 95B-A7B MXFP4 on Basalt 0.10.0 ({vram_note}): "
                    "INT8 KV (6.4 KiB/pos), built-in MTP (--spec 4), dynamic Pixtral Vision (0 GiB VRAM idle) & up to 1M context."
                ),
                "patch": _basalt_patch("balanced", kv="int8", vision=True, slots=2 if total_gib >= 27.5 else 1, ctx=0),
            },
            {
                "id": "mistral5_uncensored",
                "name": "Uncensored",
                "badge": "Heretic · GPQA 90.4%",
                "model_id": basalt_engine.KEY_MISTRAL5_HERETIC,
                "detail": (
                    "synthetic0x / L3Digital Heretic MXFP4 pre-built Basalt 0.10.0 pack (90.4% GPQA Diamond): "
                    "refusal-ablated Mistral 5 Nano with built-in MTP (--spec 4), INT8 KV & dynamic Pixtral Vision."
                ),
                "patch": _basalt_patch("balanced", kv="int8", vision=True, slots=1, ctx=0),
            },
            {
                "id": "mistral5_cyber",
                "name": "Cybersecurity",
                "badge": "Cyber-10 10/10",
                "model_id": basalt_engine.KEY_MISTRAL5_DERISKED,
                "detail": (
                    "Blackfrost DWM Cyber Derisked on Basalt 0.10.0 (Cyber-10 10/10, 0 refusals, SecEval-150 94.67%, STEM-922 93.30%): "
                    "edits only 68 weights, keeps all MXFP4 experts + MTP + Vision intact. Converts locally (~4 min) or pick Cyber IQ3/IQ2 GGUF."
                ),
                "patch": _basalt_patch("balanced", kv="int8", vision=False, slots=1, ctx=0),
            },
        ]
    elif total_gib >= 22.0 and ram_ge_44:
        use_mxfp4_off = ram_ge_56 and total_gib >= 27.5
        defs = [
            {
                "id": "mistral5_fast",
                "name": "Speed",
                "badge": "26.8 GB · 100% VRAM" if total_gib >= 27.5 else "26.8 GB · Fast IQ2",
                "model_id": "mistral5-nano-fast-iq2",
                "detail": (
                    "Fastest Mistral 5 Nano GGUF: Unsloth Dynamic v3.1 UD-IQ2_XXS (26.8 GB) — fits 100% in 32 GB VRAM "
                    "(0 CPU offload) or minimal RAM spill on 24 GB, 64K Q8_0 KV, Vision off."
                ),
                "patch": _gguf_patch("max_speed", kv="q8_0/q8_0", vision=False, ctx=65_536),
            },
            {
                "id": "mistral5_official",
                "name": "Official" if use_mxfp4_off else "Balanced · GSQ IQ3",
                "badge": "ggml-org MXFP4" if use_mxfp4_off else "92.1% Top-1",
                "model_id": "mistral5-nano-official-mxfp4" if use_mxfp4_off else "mistral5-nano-fast-gsq-iq3",
                "detail": (
                    "Official ggml-org native MXFP4 experts + Q8_0 trunk (53.4 GB) with dynamic 28-layer MoE offload & Q8_0 Pixtral Vision."
                    if use_mxfp4_off
                    else "Xylolabs GSQ-RCO IQ3_XXS (40.6 GB, 3.41 bpw, 92.06% Top-1) with dynamic MoE offload & Q8_0 sparse-attention KV."
                ),
                "patch": _gguf_patch("balanced", kv="q8_0/q8_0", vision=total_gib >= 27.5),
            },
            {
                "id": "mistral5_uncensored",
                "name": "Uncensored",
                "badge": "AtomicChat Q3" if ram_ge_56 else "Heretic IQ3",
                "model_id": "mistral5-nano-uncensored-q3km" if ram_ge_56 else "mistral5-nano-heretic-iq3",
                "detail": (
                    "AtomicChat #1 Uncensored Q3_K_M (47.6 GB) with baked-in refusal ablation & dynamic MoE offload on llama.cpp b13525+."
                    if ram_ge_56
                    else "synthetic0x Heretic imatrix IQ3_XXS (38.8 GB) with refusal ablation & dynamic MoE offload on llama.cpp b13525+."
                ),
                "patch": _gguf_patch("balanced", kv="q8_0/q8_0", vision=False),
            },
            {
                "id": "mistral5_cyber",
                "name": "Cybersecurity",
                "badge": "Cyber-10 10/10",
                "model_id": "mistral5-nano-cyber-derisked-iq3",
                "detail": (
                    "Zapdev / Blackfrost Cyber Derisked UD-IQ3_XXS (40.0 GB, 68/68 DWM trunk pinned Q8_0): "
                    "0 refusals on Cyber-10, 94.67% SecEval-150 & +1.08 pp STEM-922 on any CUDA/Vulkan/ROCm GPU."
                ),
                "patch": _gguf_patch("balanced", kv="q8_0/q8_0", vision=False),
            },
        ]
    else:
        has_sec = sec is not None and float(sec.get("mem_free") or 0.0) >= vram.MIN_SECOND_GPU_FREE_MIB
        use_gsq = ram_ge_44 and total_gib >= 14.5
        defs = [
            {
                "id": "mistral5_fast",
                "name": "Speed",
                "badge": "26.8 GB · 100% VRAM" if total_gib >= 27.5 else "26.8 GB · IQ2_XXS",
                "model_id": "mistral5-nano-fast-iq2",
                "detail": (
                    "Compact Unsloth Dynamic v3.1 UD-IQ2_XXS (26.8 GB): 100% VRAM on 32 GB GPUs or fast dynamic MoE offload "
                    "on 12–24 GB GPUs + 32 GB RAM, 64K compact KV, Vision off."
                ),
                "patch": _gguf_patch("max_speed", kv="q8_0/q4_0", vision=False, ctx=65_536),
            },
            {
                "id": "mistral5_official",
                "name": "Official · Compact",
                "badge": "GSQ IQ2_XS" if use_gsq else "UD-IQ2_XXS",
                "model_id": "mistral5-nano-gsq-iq2xs" if use_gsq else "mistral5-nano-fast-iq2",
                "detail": (
                    "Xylolabs GSQ-RCO IQ2_XS (32.4 GB, 2.73 bpw) tuned for 16 GB GPUs + 48 GB RAM with dynamic MoE offload."
                    if use_gsq
                    else "Unsloth Dynamic v3.1 UD-IQ2_XXS (26.8 GB) — fits 32 GB RAM hosts cleanly with dynamic 28-layer MoE offload."
                ),
                "patch": _gguf_patch("balanced", kv="q8_0/q4_0", vision=False, second_gpu=has_sec and total_gib < 14.5),
            },
            {
                "id": "mistral5_uncensored",
                "name": "Uncensored",
                "badge": "28.9 GB · IQ2_XXS",
                "model_id": "mistral5-nano-uncensored-iq2",
                "detail": (
                    "AtomicChat Uncensored IQ2_XXS (28.9 GB): compact refusal-ablated Mistral 5 Nano sized for 32 GB VRAM "
                    "or 12–24 GB GPUs + 32 GB RAM."
                ),
                "patch": _gguf_patch("balanced", kv="q8_0/q4_0", vision=False),
            },
            {
                "id": "mistral5_cyber",
                "name": "Cybersecurity",
                "badge": "28.3 GB · 0 REF",
                "model_id": "mistral5-nano-cyber-derisked-iq2",
                "detail": (
                    "Zapdev / Blackfrost Cyber Derisked UD-IQ2_XXS (28.3 GB, 68/68 DWM trunk pinned Q8_0): "
                    "verified 0 refusals on Cyber-10, 100% VRAM on 32 GB or dynamic MoE offload on 12–24 GB + 32 GB RAM."
                ),
                "patch": _gguf_patch("balanced", kv="q8_0/q4_0", vision=False),
            },
        ]

    cat_by_id = {item["id"]: item for item in (catalog_items or []) if isinstance(item, dict) and item.get("id")}
    profiles: list[dict] = []
    for raw in defs:
        mid = raw["model_id"]
        spec = catalog.get_model(mid, library) or {}
        engine = str(spec.get("engine") or "basalt")
        cand = _preview_config(config, mid, raw["patch"])
        plan_sec = sec if cand.second_gpu else None
        plan = vram.plan_fit(
            cand, mid, card,
            backend=resolve_backend(cand.backend, card) if plat is None else None,
            host_ram_gib=host_ram_gib,
            avail_ram_gib=avail_ram_gib,
            second_card=plan_sec,
            library=library,
        )
        cat_item = cat_by_id.get(mid)
        profiles.append({
            "id": raw["id"],
            "name": raw["name"],
            "badge": raw["badge"],
            "recommended": raw["id"] == "mistral5_official",
            "active": _profile_matches_config(config, active_model_id, mid, raw["patch"]),
            "model_id": mid,
            "model_short": spec.get("short", mid),
            "model_title": spec.get("title", mid),
            "engine": engine,
            "engine_short": _profile_engine_short(engine, plan, card),
            "summary": _profile_plan_line(engine, plan),
            "detail": raw["detail"],
            "ok": bool(plan.get("ok")),
            "ready": bool(cat_item.get("ready")) if cat_item else None,
            "missing_gb": float(cat_item.get("missing_gb") or 0.0) if cat_item else None,
            "patch": dict(raw["patch"]),
            "plan": plan,
        })
    return profiles


def get_mistral5_profile(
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
    for prof in build_mistral5_profiles(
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


def get_profile(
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
    """Resolve any 1-click default profile (`qwen4_*`, `mistral5_*`, `muse_*`, `glm5_*`, or `inkling_*`)."""
    key = str(preset_id or "").strip().lower()
    if key.startswith("mistral5_"):
        return get_mistral5_profile(
            key, config, card,
            active_model_id=active_model_id,
            host=host,
            all_gpus=all_gpus,
            catalog_items=catalog_items,
            library=library,
            plat=plat,
        )
    if key.startswith("muse_"):
        return get_muse_profile(
            key, config, card,
            active_model_id=active_model_id,
            host=host,
            all_gpus=all_gpus,
            catalog_items=catalog_items,
            library=library,
            plat=plat,
        )
    if key.startswith("glm5_"):
        return get_glm5_profile(
            key, config, card,
            active_model_id=active_model_id,
            host=host,
            all_gpus=all_gpus,
            catalog_items=catalog_items,
            library=library,
            plat=plat,
        )
    if key.startswith("inkling_"):
        return get_inkling_profile(
            key, config, card,
            active_model_id=active_model_id,
            host=host,
            all_gpus=all_gpus,
            catalog_items=catalog_items,
            library=library,
            plat=plat,
        )
    return get_qwen4_profile(
        key, config, card,
        active_model_id=active_model_id,
        host=host,
        all_gpus=all_gpus,
        catalog_items=catalog_items,
        library=library,
        plat=plat,
    )
