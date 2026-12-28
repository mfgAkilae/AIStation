"""Local Muse engine profiles. Publish the profile and its optional pack together."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

from . import gguf_meta
from .engines import basalt_ista

_ID = re.compile(r"(basalt|strata)-muse-[0-9a-f]{16}")


def is_basalt(mid: str) -> bool:
    return mid.startswith("basalt-") and bool(_ID.fullmatch(mid))


def profile_id(engine: str, path: Path) -> str:
    stat = path.stat()
    identity = f"{path.resolve()}\n{stat.st_size}\n{stat.st_mtime_ns}"
    return f"{engine}-muse-" + hashlib.sha256(identity.encode()).hexdigest()[:16]


def pack_path(models: Path, mid: str) -> Path:
    return models / "converted" / mid / "model.basalt"


def valid_pack(path: Path) -> bool:
    return basalt_ista.verify_pack_header(
        path, min_bytes=14 * 1024 ** 3, required_sections=frozenset({"gguf", "meta", "tokenizer/vocab.json"}),
    )


def profile(models: Path, engine: str, source: dict) -> dict:
    path = Path(source["path"])
    mid = profile_id(engine, path)
    target = pack_path(models, mid) if engine == "basalt" else path
    return {
        "id": mid, "engine": engine, "architecture": "museglimmer", "path": str(target),
        "name": source["name"], "quant": source["quant"], "source": source,
    }


@contextmanager
def publish(models: Path, item: dict):
    """Keep incomplete builds out of scans. Never overwrite another conversion or the input."""
    root = models / "converted"
    if not _ID.fullmatch(item["id"]):
        raise ValueError(f"Invalid conversion profile ID: {item['id']}")
    dest = root / item["id"]
    if os.path.lexists(dest):
        if is_basalt(item["id"]) and not valid_pack(dest / "model.basalt"):
            raise FileExistsError(
                f"Conversion folder is incomplete: {dest}. Move it to a backup location and retry conversion."
            )
        raise FileExistsError(f"Conversion folder already exists: {dest}. Rescan the library.")
    with basalt_ista.owned_build_stage(root) as stage:
        yield stage / "model.basalt"
        source = item["source"]
        if profile_id(item["engine"], Path(source["path"])) != item["id"]:
            raise ValueError("GGUF changed during conversion. Rescan the library.")
        if item["engine"] == "basalt" and not valid_pack(stage / "model.basalt"):
            raise ValueError("Incomplete converted Basalt pack")
        record = {"name": item["name"], "quant": item["quant"], "source_id": source["id"]}
        (stage / "profile.json").write_text(json.dumps(record), encoding="utf-8")
        basalt_ista.move_no_replace(stage, dest)


def scan(models: Path, library: gguf_meta.LocalLibrary) -> None:
    """A Basalt pack is standalone. A Strata profile only references a scanned, unchanged GGUF."""
    for record in sorted((models / "converted").glob("*/profile.json")):
        mid = record.parent.name
        match = _ID.fullmatch(mid)
        if not match:
            continue
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if is_basalt(mid):
                path = pack_path(models, mid)
                if not valid_pack(path):
                    continue
                item = {"id": mid, "engine": "basalt", "architecture": "museglimmer", "path": str(path),
                        "name": str(data["name"]), "quant": str(data["quant"])}
            else:
                source = library.find_model(data["source_id"])
                if not source or not source["id"].startswith("local:"):
                    continue
                item = profile(models, "strata", source)
                if item["id"] != mid:
                    continue
                path = Path(item["path"])
            size = path.stat().st_size
            library.targets.append(dict(item, bytes=size, gb=round(size / 1e9, 2)))
        except (OSError, ValueError, KeyError):
            continue
