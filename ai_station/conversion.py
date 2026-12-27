"""Resolve GGUF engine choices from installed files. The client never supplies filesystem paths."""

from __future__ import annotations

import shutil
import struct
from dataclasses import dataclass, replace
from pathlib import Path

from . import catalog, converted, gguf_meta, provision
from .config import Config
from .engines import basalt, basalt_ista, betta, qwen4, strata


_ISTA = {
    "qwen4-ista-iq2s": (basalt.KEY_ISTA_IQ2, "qwen4-strata-iq2s"),
    "qwen4-ista-iq3xxs": (basalt.KEY_ISTA_IQ3, "qwen4-strata-iq3xxs"),
    "qwen4-ista-cyber-sergiogmn": (basalt.KEY_ISTA_CYBER_SERGIOGMN,),
    "qwen4-strata-iq2s": (basalt.KEY_ISTA_IQ2,),
    "qwen4-strata-iq3xxs": (basalt.KEY_ISTA_IQ3,),
}


@dataclass
class Choice:
    target: str
    library: gguf_meta.LocalLibrary
    preview: dict


def _existing_parent(folder: Path) -> Path:
    while not folder.exists() and folder.parent != folder:
        folder = folder.parent
    return folder


def _free_gb(folder: Path) -> float:
    return round(shutil.disk_usage(_existing_parent(folder)).free / 1e9, 1)


def _same_volume(source: Path, folder: Path) -> bool:
    try:
        return source.stat().st_dev == _existing_parent(folder).stat().st_dev
    except OSError:
        return False


def _checkpoint_copy_bytes(models: Path, files: list[dict]) -> int:
    """Setup can hardlink local shards only on the destination volume."""
    spec = basalt.pack_spec(basalt.KEY_MUSE_OFFICIAL)
    base = models / spec["dir"]
    drafter = [f for f in files if f["key"].startswith("muse_draft_")]
    # A complete drafter in one directory stays in place, even on a different drive.
    reuse_drafter = all(f["present"] for f in drafter) and len({Path(f["path"]).parent for f in drafter}) == 1
    copied = 0
    for row in files:
        if not row["present"]:
            continue
        if row["key"].startswith("muse_ckpt_"):
            folder = base / spec["checkpoint_subdir"]
        elif not reuse_drafter and row["key"].startswith("muse_draft_"):
            folder = base / spec["drafter_subdir"]
        else:
            continue
        if not _same_volume(Path(row["path"]), folder):
            copied += row["bytes"]
    return copied


def choices(config: Config, mid: str, library: gguf_meta.LocalLibrary, card: dict | None) -> list[Choice]:
    mid = catalog.resolve_model_id(mid)
    spec = catalog.get_model(mid, library)
    muse = spec and spec["family"] == "muse" and spec["engine"] in ("llama_muse", "strata")
    if not spec or (mid not in _ISTA and not muse):
        raise ValueError("Supported sources are single-file Muse Glimmer 1.5 30B GGUFs and curated Qwen4 ISTA profiles.")
    if spec.get("lora"):
        raise ValueError("Merge the LoRA into a standalone GGUF first. Converting only the base would lose the adapter.")
    assets = provision.resolve_model_assets(config, mid, library, card=card)
    path = Path(assets["target_path"])
    if not path.is_file() or path.suffix.lower() != ".gguf" or provision.known_bad(path):
        raise ValueError("Install a valid GGUF first, then rescan the library.")
    models = config.resolved_models_dir()
    targets = []
    if mid in _ISTA:
        targets = [(key, library) for key in _ISTA[mid]]
    else:
        source = gguf_meta.inspect_gguf(path)
        if not source or source["role"] != "target" or source["version"] != 3:
            raise ValueError("Expected a complete, single-file Muse Glimmer 1.5 30B GGUF v3.")
        try:
            betta.validate_source(basalt_ista.GgufShard(path))
        except (OverflowError, struct.error, IndexError, TypeError) as exc:
            raise ValueError("Invalid GGUF header") from exc
        for engine in ("basalt", "strata"):
            if engine == "strata" and (spec["engine"] == "strata" or not library.find_model(source["id"])):
                continue
            item = converted.profile(models, engine, source)
            target = item["id"]
            if library.find_model(target):
                targets.append((target, library))
            else:
                # Only this setup job can see the new profile until it publishes successfully.
                pending = replace(library, targets=[*library.targets, dict(item, pending=True)])
                targets.append((target, pending))

    free = _free_gb(models)
    result = []
    for target, lib in targets:
        engine = catalog.engine_of(target, lib)
        status = provision.check_installation(config, target, "cuda", lib, card=card)
        present = status["weights_ready"] if mid in _ISTA else lib is library
        extra = 0
        if mid in _ISTA:
            # Only offer profiles that actually reuse this GGUF, including a sibling installation.
            if not present and not any(
                f["role"] == "target" and f["path"] and Path(f["path"]).resolve() == path.resolve()
                for f in status["assets"]["files"]
            ):
                continue
            if engine == "basalt":
                extra = basalt.pack_spec(target)["size"]
                detail = "Repack native ISTA weights with the shared Q8_0 PLE."
            else:
                extra = strata.gguf_disk_need_bytes(strata.BUILDS[target])
                detail = "Prepare the native Strata trunk and expert pack."
        elif engine == "basalt":
            extra = basalt.MUSE_PACK_EST_SIZE
            detail = "Requantize to NVFP4 using official Muse scales, vision and DFlash-2. Quality can drop. Loading requires Blackwell."
            if not present and not basalt.find_model_file(models, basalt.KEY_MUSE_OFFICIAL):
                extra += basalt.MUSE_PACK_EST_SIZE
                detail += " Includes building the official base pack first."
                copied = _checkpoint_copy_bytes(models, status["assets"]["files"])
                if copied:
                    extra += copied
                    detail += f" Includes copying {copied / 1e9:.2f} GB from another volume."
            work = config.resolved_work_dir()
            if not present and not basalt.find_converter_root(work, basalt.find_runtime(work, model_id=target)):
                detail += " The converter tools will also be downloaded."
        else:
            detail = "Read the original GGUF in place on CUDA or HIP. Keep the file in your library."
        if present:
            detail = "Already in your library. Open its model details."
        download = 0 if present else status["missing_bytes"]
        if not present and engine == "basalt" and status["engine_ready"] and qwen4.cublas_missing(config.resolved_work_dir()):
            download += qwen4.RUNTIME_BYTES
        disk = 0 if present else extra + download
        result.append(Choice(target, lib, {
            "target": target, "engine": engine, "present": present, "detail": detail,
            "download_gb": round(download / 1e9, 2), "disk_gb": round(disk / 1e9, 2),
            "free_gb": free, "enough_space": present or free >= disk / 1e9 + 1,
        }))
    if not result:
        raise ValueError("No matching engine profile can reuse this GGUF.")
    return result
