"""Test stand-in for Basalt's tools/tokenizer.py: writes the GGUF tokenizer metadata as plain files."""

from __future__ import annotations

import json
from pathlib import Path


def extract_metadata(md: dict, out_dir) -> None:
    out = Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_bytes(json.dumps(md["tokenizer.ggml.tokens"]).encode("utf-8"))
    (out / "merges.txt").write_bytes("\n".join(md["tokenizer.ggml.merges"]).encode("utf-8"))
