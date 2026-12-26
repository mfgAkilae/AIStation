"""Native Strata Muse Glimmer GGUF profiles. No Qwen4 pack, PLE or MTP preparation."""

from __future__ import annotations

import os
from pathlib import Path
import shlex

from . import strata

# Strata v0.2.44 feed ships Control 0.1.96 and the v0.2.42 Glimmer components.
VERSION = "0.1.94"
CONTROL = "0.1.96"
RELEASE = "https://github.com/Niko1221/Strata/releases/download/v0.2.42"
_PACKAGES = {
    "windows-x86_64-cuda-cuda13": (581_056_851, "7bb2a564c2ba1fd1b2973d1aca43bb03900064c67617abf02049cd5e2d24eee8"),
    "windows-x86_64-cuda-cuda12": (865_263_628, "31316cba35ed0306d9c26973ff0fc4bd1b0f90db1446fd1f77cd113a937e1064"),
    "windows-x86_64-hip": (64_627_815, "70edc1e603be8eede268ea4cdde8146020715fd44a65885fb50d0e560ab3c734"),
    "linux-x86_64-cuda-cuda13": (602_076_391, "41023c4b2d3c42754aca0045a655e713c31c0c87e67986784aae734c0d41f5d7"),
    "linux-x86_64-cuda-cuda12": (891_926_777, "a4577134a884df8b040ed27551c4c41796b5ee134f753e821339914281977834"),
    "linux-x86_64-hip-halo": (94_997_856, "aa3e3240d42325e0e4cbbc35544315f7f30b22144c56408e15b948466e01de6e"),
    "linux-x86_64-hip-rx6000": (95_713_618, "ae7a13551869f1f0f8dcd7aee94f9f47f962fe3b96cda4c1a0ee2d48f9164df8"),
    "linux-x86_64-hip-rx7900": (85_072_205, "d31c04f693f222f96bb8ffd1c9c93442fcb4e81884a1b28445029aafa100dcbf"),
    "linux-x86_64-hip-rx9070": (83_511_624, "7856fff700c8604ba2a95369643527e32c5a47b3e78fce163362b80089918ddd"),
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
