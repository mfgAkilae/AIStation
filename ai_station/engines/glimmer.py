"""Native Strata Muse Glimmer GGUF profiles. No Qwen4 pack, PLE or MTP preparation."""

from __future__ import annotations

import os
from pathlib import Path
import shlex

from . import strata

VERSION = "0.1.101"
CONTROL = strata.CONTROL_VERSION
RELEASE = "https://github.com/Niko1221/Strata/releases/download/v0.2.49"
_PACKAGES = {
    "windows-x86_64-cuda-cuda13": (648_273_109, "dc920db05803e8511ba0e936731b478694a0149286489c371d462bdc8c1a635a"),
    "windows-x86_64-cuda-cuda12": (853_245_014, "6829a9acbbbc211a2af62501447bfea7511d8f81cc9699a2e266d281c8931128"),
    "windows-x86_64-hip": (76_677_318, "ac68a158cf0f683012b8bc58b855b7cf7cfcf78f3dd474660e7a9e9748bf9896"),
    "linux-x86_64-cuda-cuda13": (670_010_458, "c0adc73a61fcff44122205486459819dc7151f10af0e4d66a8f89b093689b3aa"),
    "linux-x86_64-cuda-cuda12": (879_731_288, "d6e47c47588494709a41b99213b773cc242e06546ef4f04bb084cc15390d05d9"),
    "linux-x86_64-hip-halo": (98_716_349, "5aae72428d9300dc14b898ace56ea7b27be653acf146f3a1a1d77616825c5daf"),
    "linux-x86_64-hip-rx6000": (100_735_086, "0daa367695e6a4e16e237f183e2793495b987748194b3e834b886beee9b5b85f"),
    "linux-x86_64-hip-rx7900": (111_185_140, "0158939e28d04698816b0aadcb954ec1f1ed6762a84e4b679293968f1237a195"),
    "linux-x86_64-hip-rx9070": (101_813_530, "97af9cc2f42a0c65cfca61c9ba9679bbb1ba49634c80d7d19fefacae87b39b41"),
}


def package(base: dict) -> dict:
    platform, backend, variant = base["platform_tag"], base["backend"], base["variant"]
    tag = f"{platform}-{backend}"
    if tag != "windows-x86_64-hip":
        tag += f"-{variant}"
    size, digest = _PACKAGES[tag]
    asset = f"strata-glimmer-{VERSION}-{tag}.tar.gz"
    return {
        "backend": backend, "variant": variant, "archs": base["archs"], "platform_tag": platform,
        "shape": "glimmer", "version": VERSION, "control_version": CONTROL,
        "label": f"Strata Glimmer {VERSION} ({variant})", "url": f"{RELEASE}/{asset}",
        "asset": asset, "size": size, "sha256": digest,
        "exe": "strata-glimmer.exe" if platform.startswith("windows") else "strata-glimmer",
    }


def plan(config, mid: str, spec: dict, card: dict, *, host_ram_gib: float = 0, reserve_mib: int = 0) -> dict:
    """Budget one device. The native engine can move KV and then dense FFN layers into RAM."""
    base = strata.select_engine_package(card)
    total = float(card.get("mem_total") or 0) / 1024
    free = max(0.0, (float(card.get("mem_free") or 0) - reserve_mib) / 1024)
    slots = max(1, min(int(config.slots), spec["max_slots"]))
    ctx = max(4096, min(int(config.context_size or spec["context"]), 1_048_576))
    kv = config.glimmer_kv
    notes, warnings = [], []
    error = ""
    if not base:
        error = "Strata Glimmer requires a supported NVIDIA CUDA or AMD HIP GPU."
    elif free < 6:
        error = f"Only {free:.1f} GiB of VRAM is free. AI Station needs at least 6 GiB for Strata Glimmer."
    if config.second_gpu:
        notes.append("Strata Glimmer uses only the selected GPU.")
    if config.strata_drafting == "mtp":
        notes.append("Muse uses DFlash-2 instead of Qwen4 MTP.")
    # Larger quants lose throughput if the drafter evicts FFN layers.
    wants_draft = config.spec_enabled and config.strata_drafting != "off"
    weights = spec["bytes"] / (1024 ** 3)
    auto_draft = (free >= 11 and spec["target"] == "glimmer_iq2xs") or (
        total >= 15 and free >= weights + 1.5
    )
    draft = wants_draft and (auto_draft or config.strata_drafting == "dflash2")
    if wants_draft and not draft:
        notes.append("DFlash-2 disabled to keep dense layers on the GPU.")
    vision = "gpu" if free >= 23.5 and free >= weights + 5 else "cpu"
    if config.vision:
        notes.append(f"Vision on {vision.upper()}.")
    # 13 global layers, 2 KV heads, 128 values/head. SWA uses bounded rings.
    estimate = kv if kv != "auto" else ("fp16" if free >= 23 and ctx <= 65536 else
                                         "q8_0" if free >= 21 else "q4_1")
    per_token = {"fp16": 13312, "q8_0": 7072, "q5_0": 4576, "q4_1": 4160, "q4_0": 3744}
    kv_gib = slots * (0.15 + ctx * per_token[estimate] / (1024 ** 3))
    # The mapped input embedding stays on the host (0.41–0.70 GiB on the AtomicChat GGUFs).
    # Budget 0.75 GiB for compute scratch, dequantization buffers and the CUDA/HIP context.
    fixed = weights - 0.41 + 0.75 + (1.53 if draft else 0) + (1.91 if config.vision and vision == "gpu" else 0)
    need = fixed + kv_gib
    spill = max(0, need - free)
    if spill:
        if fixed > free:
            warnings.append("Dense layers may spill to RAM. This can severely slow generation on a 12 GB GPU.")
        else:
            warnings.append("Some KV cache may move to RAM as the context fills.")
        if host_ram_gib and host_ram_gib < spill + 6:
            error = "Insufficient system RAM for Strata Glimmer offload."
    return {
        "ok": not error, "error": error, "model_id": mid, "family": "muse", "engine": "strata",
        "strata_pkg": package(base) if base else None, "strata_route": "glimmer",
        "strata_backend": base["backend"] if base else "", "strata_variant": base["variant"] if base else "",
        "context": ctx, "slots": slots, "kv_k": kv, "kv_v": kv, "kv_label": kv.upper(), "kv_downgraded": False,
        "spec_type": "dflash2" if draft else "none", "drafter_dropped": not draft,
        "vision_mode": vision if config.vision else "off", "split": False, "notes": notes, "warnings": warnings,
        "needed_mib": min(free, need) * 1024, "needed_gib": round(min(free, need), 2), "free_gib": round(free, 2),
        "kv_gib": round(kv_gib, 2), "fixed_gib": round(fixed, 2), "offload_gib": round(spill, 2),
    }


def build_command(config, mid, api_id, sub_id, assets, plan, card, bootstrap):
    """Use the native Glimmer server protocol, including its own tokenizer export from GGUF."""
    engine = Path(assets["engine_path"]).resolve()
    control = Path(assets["control_path"]).resolve()
    data = Path(assets["strata_data_root"]).resolve()
    args = ["--model", str(Path(assets["target_path"]).resolve()), "--ctx", str(plan["context"]),
            "--parallel", str(plan["slots"]), "--kv", plan["kv_k"]]
    effort = {"minimal": "low", "max": "xhigh"}.get(config.reasoning_effort, config.reasoning_effort)
    profile = {
        "arch": "muse-glimmer", "family": "glimmer", "model_name": api_id,
        "exe": str(engine / plan["strata_pkg"]["exe"]), "cwd": str(control),
        "args": args, "lib_dirs": [str(engine)], "backend": plan["strata_backend"],
        "tokenizer": str(data / "packs" / mid / "tokenizer"),
        "port": config.api_port, "host": config.bind_host, "open_browser": False,
        "drafting": "off", "reasoning_effort": effort,
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    }
    if config.main_first and plan["slots"] > 1 and sub_id != api_id:
        profile["aliases"] = [sub_id]
    if plan["strata_backend"] == "cuda" and card.get("index") is not None:
        # Control's NVML monitor only understands numeric GPU indices. Its child environment
        # is applied after that selection, so CUDA can still be pinned to the physical UUID.
        profile["gpu"] = int(card["index"])
        profile["gpus_asked"] = True
        if card.get("uuid"):
            profile["env"] = {"CUDA_VISIBLE_DEVICES": card["uuid"]}
    if assets["dflash2_path"]:
        profile["glimmer_draft"] = str(Path(assets["dflash2_path"]).resolve())
        args += ["--draft", profile["glimmer_draft"]]
    if not config.spec_enabled:
        args += ["--suffix", "0"]
    if assets["vision_path"]:
        profile["glimmer_mmproj"] = str(Path(assets["vision_path"]).resolve())
        profile["glimmer_vision_device"] = plan["vision_mode"]
        args += ["--mmproj", profile["glimmer_mmproj"], "--vision-mode", plan["vision_mode"]]
    args.extend(shlex.split(config.extra_args, posix=os.name != "nt"))
    cmd, env, run_cfg = strata.server_command(
        config, mid, profile, control, engine, Path(assets["comp_dir"]), bootstrap, plan, card.get("index"),
        getattr(config, "_pool_run_config_path", None), data,
    )
    if plan["strata_backend"] == "cuda" and card.get("uuid"):
        env["CUDA_VISIBLE_DEVICES"] = card["uuid"]
    return cmd, env, run_cfg
