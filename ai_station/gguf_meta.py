"""Pure-Python GGUF v3 header inspector and multi-family local model library scanner.

Reads only the GGUF metadata header (no tensor data) and caches results by
(resolved_path, size, mtime_ns). Supports:
- Gemma 4 targets (`gemma4`), exact full-attention / SWA / shared-KV geometry, QAT detection,
  MTP (`gemma4-assistant`) & DFlash (`dflash`) drafters, and vision projectors (`clip`)
- Inkling 2 Mini targets (`inkling2_loop`) and companion DFlash2/DSpark drafters
- Qwen4 GGUFs (`qwen4*`) and any generic local GGUF model the user adds
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import struct
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

_GGUF_MAGIC = b"GGUF"
_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

_WANTED_EXACT: frozenset[str] = frozenset({
    "split.no",
    "general.architecture",
    "general.type",
    "general.name",
    "general.basename",
    "general.version",
    "general.finetune",
    "general.size_label",
    "general.file_type",
    "general.source.url",
    "general.url",
    "general.sampling.temp",
    "general.sampling.top_p",
    "general.sampling.top_k",
    "gemma4-assistant.block_count",
    "gemma4-assistant.embedding_length",
    "gemma4-assistant.embedding_length_out",
    "gemma4-assistant.nextn_predict_layers",
    "gemma4-assistant.attention.shared_kv_layers",
    "dflash.block_count",
    "dflash.embedding_length",
    "dflash.embedding_length_out",
    "dflash.target_layer_ids",
    "dflash.mask_token_id",
    "clip.projector_type",
    "clip.has_vision_encoder",
    "clip.has_audio_encoder",
    "tokenizer.chat_template",
})

_WANTED_SUFFIXES: tuple[str, ...] = (
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".embedding_length_out",
    ".feed_forward_length",
    ".expert_count",
    ".expert_used_count",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.key_length_swa",
    ".attention.value_length_swa",
    ".attention.sliding_window",
    ".attention.sliding_window_pattern",
    ".attention.shared_kv_layers",
    ".embedding_length_per_layer_input",
)

_FILE_TYPE_MAP: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4",
}

_QUANT_RE = re.compile(
    r"(?:^|[._-])((?:UD-|i1-|AD-|QAT[-_])?(?:NVFP4|MXFP4|BF16|F16|F32|Q[2-8]_[01K](?:_[SML]|_XL)?|IQ[1-4]_(?:XXS|XS|NL|S|M)))(?:$|[._-])",
    re.I,
)

_SKIP_DIR_NAMES = frozenset({
    ".cache", ".hf-cache", "hub", ".git", ".locks", "xet", "__pycache__", "node_modules", ".venv",
})

_CACHE_LOCK = threading.Lock()
_META_CACHE: dict[tuple[str, int, int], dict | None] = {}


@dataclass(frozen=True)
class ModelGeometry:
    """Attention and KV geometry of a GGUF checkpoint (exact for Gemma 4, generalized for any GGUF)."""

    family: str
    embedding_length: int
    block_count: int
    context_length: int
    n_full_kv_layers: int
    n_swa_kv_layers: int
    full_kv_heads: int
    swa_kv_heads: int
    head_dim_full: int
    head_dim_swa: int
    sliding_window: int
    shared_kv_layers: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    cpu_only_bytes: int = 0

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0

    @property
    def has_per_layer_embeddings(self) -> bool:
        return self.family.startswith("E")

    def to_dict(self) -> dict:
        return {
            "family": self.family,
            "embedding_length": self.embedding_length,
            "block_count": self.block_count,
            "context_length": self.context_length,
            "n_full_kv_layers": self.n_full_kv_layers,
            "n_swa_kv_layers": self.n_swa_kv_layers,
            "full_kv_heads": self.full_kv_heads,
            "swa_kv_heads": self.swa_kv_heads,
            "head_dim_full": self.head_dim_full,
            "head_dim_swa": self.head_dim_swa,
            "sliding_window": self.sliding_window,
            "shared_kv_layers": self.shared_kv_layers,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "cpu_only_bytes": self.cpu_only_bytes,
            "is_moe": self.is_moe,
        }


# Backwards-compatible alias
Gemma4Geometry = ModelGeometry

GEMMA4_VOCAB = 262_144
PER_LAYER_EMBEDDING_DIM = 256


def per_layer_embedding_bytes(block_count: int, bits_per_weight: float) -> int:
    return int(GEMMA4_VOCAB * PER_LAYER_EMBEDDING_DIM * block_count * bits_per_weight / 8)


KNOWN_GEOMETRIES: dict[str, ModelGeometry] = {
    "31b": ModelGeometry(
        family="31B Dense", embedding_length=5376, block_count=60, context_length=262_144,
        n_full_kv_layers=10, n_swa_kv_layers=50, full_kv_heads=4, swa_kv_heads=16,
        head_dim_full=512, head_dim_swa=256, sliding_window=1024,
    ),
    "37b": ModelGeometry(
        family="37B Dense", embedding_length=5376, block_count=72, context_length=262_144,
        n_full_kv_layers=12, n_swa_kv_layers=60, full_kv_heads=4, swa_kv_heads=16,
        head_dim_full=512, head_dim_swa=256, sliding_window=1024,
    ),
    "26b-a4b": ModelGeometry(
        family="26B-A4B MoE", embedding_length=2816, block_count=30, context_length=262_144,
        n_full_kv_layers=5, n_swa_kv_layers=25, full_kv_heads=2, swa_kv_heads=8,
        head_dim_full=512, head_dim_swa=256, sliding_window=1024,
        expert_count=128, expert_used_count=8,
    ),
    "12b": ModelGeometry(
        family="12B Dense", embedding_length=3840, block_count=48, context_length=262_144,
        n_full_kv_layers=8, n_swa_kv_layers=40, full_kv_heads=1, swa_kv_heads=8,
        head_dim_full=512, head_dim_swa=256, sliding_window=1024,
    ),
    "e4b": ModelGeometry(
        family="E4B (7.5B)", embedding_length=2560, block_count=42, context_length=131_072,
        n_full_kv_layers=4, n_swa_kv_layers=20, full_kv_heads=2, swa_kv_heads=2,
        head_dim_full=512, head_dim_swa=256, sliding_window=512, shared_kv_layers=18,
        cpu_only_bytes=per_layer_embedding_bytes(42, 8.5),
    ),
    "e2b": ModelGeometry(
        family="E2B (4.6B)", embedding_length=1536, block_count=35, context_length=131_072,
        n_full_kv_layers=3, n_swa_kv_layers=12, full_kv_heads=1, swa_kv_heads=1,
        head_dim_full=512, head_dim_swa=256, sliding_window=512, shared_kv_layers=20,
        cpu_only_bytes=per_layer_embedding_bytes(35, 8.5),
    ),
    "inkling2-mini": ModelGeometry(
        family="26.4B Looped MoE", embedding_length=2048, block_count=48, context_length=1_048_576,
        n_full_kv_layers=8, n_swa_kv_layers=40, full_kv_heads=8, swa_kv_heads=8,
        head_dim_full=128, head_dim_swa=128, sliding_window=1024,
        expert_count=128, expert_used_count=8,
    ),
    "muse-glimmer-1.5": ModelGeometry(
        family="30B Dense", embedding_length=6656, block_count=52, context_length=1_048_576,
        n_full_kv_layers=13, n_swa_kv_layers=39, full_kv_heads=2, swa_kv_heads=2,
        head_dim_full=128, head_dim_swa=128, sliding_window=2048,
    ),
    "muse-glimmer-1.0-cyberdefend": ModelGeometry(
        family="30B Pruned Dense", embedding_length=6656, block_count=34, context_length=1_048_576,
        n_full_kv_layers=9, n_swa_kv_layers=25, full_kv_heads=2, swa_kv_heads=2,
        head_dim_full=128, head_dim_swa=128, sliding_window=2048,
    ),
    "mistral-5-nano": ModelGeometry(
        family="95B-A7B Hybrid MoE", embedding_length=3072, block_count=40, context_length=1_048_576,
        n_full_kv_layers=8, n_swa_kv_layers=0, full_kv_heads=1, swa_kv_heads=0,
        head_dim_full=256, head_dim_swa=0, sliding_window=0,
        expert_count=512, expert_used_count=10,
    ),
}


def detect_quant_from_name(filename: str, file_type: int | None = None) -> str:
    stem = Path(filename).stem
    m = _QUANT_RE.search(stem)
    if m:
        return m.group(1).upper().replace("_Q", "-Q")
    if isinstance(file_type, int) and not isinstance(file_type, bool) and file_type in _FILE_TYPE_MAP:
        return _FILE_TYPE_MAP[file_type]
    return "GGUF"


def _as_int(val, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) else default
    if isinstance(val, str):
        try:
            return int(val)
        except ValueError:
            return default
    return default


def _as_pos_int(val, default: int) -> int:
    n = _as_int(val, 0)
    return n if n > 0 else default


def _read_exact(handle, n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Negative GGUF read length: {n}")
    buf = handle.read(n)
    if len(buf) != n:
        raise EOFError("Truncated GGUF header")
    return buf


def _seek_forward(handle, delta: int, file_size: int) -> None:
    if delta < 0:
        raise ValueError(f"Negative GGUF seek offset: {delta}")
    cur = handle.tell()
    target = cur + delta
    if target < cur or target > file_size:
        raise ValueError(f"GGUF seek past EOF: {target} > {file_size}")
    handle.seek(target, os.SEEK_SET)


def _read_gguf_string(handle, file_size: int | None = None) -> str:
    (length,) = struct.unpack("<Q", _read_exact(handle, 8))
    if length > 4 * 1024 * 1024:
        raise ValueError(f"Suspicious GGUF string length: {length}")
    if file_size is not None and handle.tell() + length > file_size:
        raise ValueError(f"GGUF string exceeds file size: {length}")
    return _read_exact(handle, length).decode("utf-8", "replace")


def _skip_gguf_value(handle, vtype: int, file_size: int) -> None:
    if vtype in _SCALAR_FMT:
        _seek_forward(handle, _SCALAR_FMT[vtype][1], file_size)
    elif vtype == 8:
        (length,) = struct.unpack("<Q", _read_exact(handle, 8))
        _seek_forward(handle, length, file_size)
    elif vtype == 9:
        et, n = struct.unpack("<IQ", _read_exact(handle, 12))
        if et in _SCALAR_FMT:
            _seek_forward(handle, _SCALAR_FMT[et][1] * n, file_size)
        elif et == 8:
            if n * 8 > file_size - handle.tell():
                raise ValueError(f"GGUF string array exceeds file size: {n}")
            for _ in range(n):
                (length,) = struct.unpack("<Q", _read_exact(handle, 8))
                _seek_forward(handle, length, file_size)
        elif et == 9:
            raise ValueError("Nested GGUF arrays are not supported")
        else:
            raise ValueError(f"Unknown GGUF array element type: {et}")
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def _read_gguf_value(handle, vtype: int, file_size: int):
    if vtype in _SCALAR_FMT:
        fmt, size = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(handle, size))[0]
    if vtype == 8:
        return _read_gguf_string(handle, file_size)
    if vtype == 9:
        et, n = struct.unpack("<IQ", _read_exact(handle, 12))
        if et == 9:
            raise ValueError("Nested GGUF arrays are not supported")
        if et not in _SCALAR_FMT and et != 8:
            raise ValueError(f"Unknown GGUF array element type: {et}")
        min_elem = _SCALAR_FMT[et][1] if et in _SCALAR_FMT else 8
        if n * min_elem > file_size - handle.tell():
            raise ValueError(f"GGUF array exceeds file size: {n}")
        if n > 2048:
            if et in _SCALAR_FMT:
                _seek_forward(handle, _SCALAR_FMT[et][1] * n, file_size)
            else:
                for _ in range(n):
                    (length,) = struct.unpack("<Q", _read_exact(handle, 8))
                    _seek_forward(handle, length, file_size)
            return None
        return [_read_gguf_value(handle, et, file_size) for _ in range(n)]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def _classify_gemma4_family(block_count: int, embedding_length: int, expert_count: int, size_label: str) -> str:
    if expert_count and expert_count > 0:
        return "26B-A4B MoE" if block_count == 30 else f"{size_label or 'MoE'} MoE"
    if block_count == 60:
        return "31B Dense"
    if block_count == 72:
        return "37B Dense"
    if block_count == 48:
        return "12B Dense"
    if block_count == 42:
        return "E4B (7.5B)"
    if block_count == 35:
        return "E2B (4.6B)"
    if size_label:
        return f"{size_label} Dense"
    if embedding_length >= 5000:
        return "31B+ Dense"
    return "Gemma 4"


def geometry_from_meta(meta: dict) -> ModelGeometry:
    """Build ModelGeometry from parsed GGUF metadata (supports Gemma 4, Inkling 2 Mini, and generic GGUFs)."""
    arch = str(meta.get("general.architecture") or "gemma4")
    if arch == "inkling2_loop":
        return KNOWN_GEOMETRIES["inkling2-mini"]
    if arch in ("muse_glimmer", "museglimmer", "muse-glimmer"):
        block_count = _as_pos_int(meta.get(f"{arch}.block_count"), 52)
        embd = _as_pos_int(meta.get(f"{arch}.embedding_length"), 6656)
        ctx_len = _as_pos_int(meta.get(f"{arch}.context_length"), 1_048_576)
        swa_window = _as_pos_int(meta.get(f"{arch}.attention.sliding_window"), 2048)
        head_dim = _as_pos_int(meta.get(f"{arch}.attention.key_length"), 128)
        kvh = meta.get(f"{arch}.attention.head_count_kv")
        if isinstance(kvh, list) and kvh:
            nonzero = [_as_int(x, 0) for x in kvh[:block_count] if _as_int(x, 0) > 0]
            kv_heads = max(nonzero) if nonzero else 2
        else:
            kv_heads = _as_pos_int(kvh, 2)
        swp = meta.get(f"{arch}.attention.sliding_window_pattern")
        if isinstance(swp, list) and len(swp) >= block_count:
            n_swa = sum(1 for flag in swp[:block_count] if flag)
            n_full = max(1, block_count - n_swa)
        else:
            n_full = max(1, (block_count + 3) // 4)
            n_swa = max(0, block_count - n_full)
        return ModelGeometry(
            family="30B Dense", embedding_length=embd, block_count=block_count, context_length=ctx_len,
            n_full_kv_layers=n_full, n_swa_kv_layers=n_swa, full_kv_heads=kv_heads, swa_kv_heads=kv_heads,
            head_dim_full=head_dim, head_dim_swa=head_dim, sliding_window=swa_window,
        )
    if arch == "nemochonk":
        block_count = _as_pos_int(meta.get("nemochonk.block_count"), 40)
        embd = _as_pos_int(meta.get("nemochonk.embedding_length"), 3072)
        ctx_len = _as_pos_int(meta.get("nemochonk.context_length"), 1_048_576)
        head_dim = _as_pos_int(meta.get("nemochonk.attention.key_length"), 256)
        kvh = meta.get("nemochonk.attention.head_count_kv")
        if isinstance(kvh, list) and kvh:
            nonzero = [_as_int(x, 0) for x in kvh[:block_count] if _as_int(x, 0) > 0]
            n_full = max(1, len(nonzero))
            kv_heads = max(nonzero) if nonzero else 1
        else:
            n_full = 8
            kv_heads = _as_pos_int(kvh, 1)
        exp_count = max(0, _as_int(meta.get("nemochonk.expert_count"), 512))
        exp_used = max(0, _as_int(meta.get("nemochonk.expert_used_count"), 10))
        return ModelGeometry(
            family="95B-A7B Hybrid MoE", embedding_length=embd, block_count=block_count, context_length=ctx_len,
            n_full_kv_layers=n_full, n_swa_kv_layers=0, full_kv_heads=kv_heads, swa_kv_heads=0,
            head_dim_full=head_dim, head_dim_swa=0, sliding_window=0,
            expert_count=exp_count, expert_used_count=exp_used,
        )

    def g(suffix: str, default=None):
        val = meta.get(f"{arch}.{suffix}")
        if val is None and arch != "gemma4":
            val = meta.get(f"gemma4.{suffix}")
        return default if val is None else val

    if arch == "gemma4":
        block_count = _as_pos_int(g("block_count"), 60)
        embd = _as_pos_int(g("embedding_length"), 5376)
        ctx_len = _as_pos_int(g("context_length"), 262_144)
        shared = max(0, _as_int(g("attention.shared_kv_layers"), 0))
        kv_from_start = max(2, block_count - shared)
        expert_count = max(0, _as_int(g("expert_count"), 0))
        expert_used = max(0, _as_int(g("expert_used_count"), 0))
        swa_window = _as_pos_int(g("attention.sliding_window"), 1024)
        head_dim_full = _as_pos_int(g("attention.key_length"), 512)
        head_dim_swa = _as_pos_int(g("attention.key_length_swa"), 256)
        swp = g("attention.sliding_window_pattern")
        kvh = g("attention.head_count_kv")

        if isinstance(swp, list) and len(swp) >= kv_from_start:
            active_swp = swp[:kv_from_start]
            n_swa = sum(1 for flag in active_swp if flag)
            n_full = sum(1 for flag in active_swp if not flag)
        else:
            n_full = max(1, kv_from_start // 6)
            n_swa = max(0, kv_from_start - n_full)

        if isinstance(kvh, list) and isinstance(swp, list) and len(kvh) == len(swp):
            full_vals = [
                _as_int(kvh[i], 0) for i in range(min(kv_from_start, len(swp)))
                if not swp[i] and _as_int(kvh[i], 0) > 0
            ]
            swa_vals = [
                _as_int(kvh[i], 0) for i in range(min(kv_from_start, len(swp)))
                if swp[i] and _as_int(kvh[i], 0) > 0
            ]
            full_kv_heads = max(full_vals) if full_vals else 4
            swa_kv_heads = max(swa_vals) if swa_vals else 16
        else:
            scalar_kvh = _as_pos_int(kvh, 0)
            if scalar_kvh > 0:
                full_kv_heads = scalar_kvh
                swa_kv_heads = scalar_kvh
            else:
                full_kv_heads = 4
                swa_kv_heads = 16

        family = _classify_gemma4_family(block_count, embd, expert_count, str(meta.get("general.size_label") or ""))
        return ModelGeometry(
            family=family, embedding_length=embd, block_count=block_count, context_length=ctx_len,
            n_full_kv_layers=n_full, n_swa_kv_layers=n_swa, full_kv_heads=full_kv_heads,
            swa_kv_heads=swa_kv_heads, head_dim_full=head_dim_full, head_dim_swa=head_dim_swa,
            sliding_window=swa_window, shared_kv_layers=shared, expert_count=expert_count,
            expert_used_count=expert_used,
        )

    # Generic transformer GGUF (Llama, Qwen, DeepSeek, Mistral, Seed, hybrid Mamba/GDN, etc.)
    block_count = _as_pos_int(g("block_count"), 32)
    embd = _as_pos_int(g("embedding_length"), 4096)
    ctx_len = _as_pos_int(g("context_length"), 131_072)
    expert_count = max(0, _as_int(g("expert_count"), 0))
    expert_used = max(0, _as_int(g("expert_used_count"), 0))
    head_count = _as_pos_int(g("attention.head_count"), 32)
    kvh = g("attention.head_count_kv", 8)
    if isinstance(kvh, list) and kvh:
        vals = [_as_int(x, 0) for x in kvh[:block_count]]
        nonzero = [v for v in vals if v > 0]
        n_full_kv_layers = (
            max(1, len(nonzero))
            if (any(v <= 0 for v in vals) or len(vals) >= block_count)
            else block_count
        )
        kv_heads = max(nonzero) if nonzero else 8
    else:
        n_full_kv_layers = block_count
        kv_heads = _as_pos_int(kvh, 8)
    head_dim = _as_pos_int(g("attention.key_length"), 0) or max(64, embd // head_count)
    size_label = str(meta.get("general.size_label") or "")
    family = f"{size_label} {arch}".strip() if size_label else arch
    return ModelGeometry(
        family=family, embedding_length=embd, block_count=block_count, context_length=min(ctx_len, 262_144),
        n_full_kv_layers=n_full_kv_layers, n_swa_kv_layers=0, full_kv_heads=kv_heads, swa_kv_heads=0,
        head_dim_full=head_dim, head_dim_swa=0, sliding_window=0,
        expert_count=expert_count, expert_used_count=expert_used,
    )


_SIG_CHAT_TEMPLATE = struct.pack("<Q", len(b"tokenizer.chat_template")) + b"tokenizer.chat_template" + struct.pack("<I", 8)
_SIG_FILE_TYPE = struct.pack("<Q", len(b"general.file_type")) + b"general.file_type" + struct.pack("<I", 4)


def _scan_post_vocab_keys(handle, kv: dict, max_bytes: int = 28 * 1024 * 1024) -> None:
    need_tpl = "tokenizer.chat_template" not in kv
    need_ft = "general.file_type" not in kv
    if not (need_tpl or need_ft):
        return
    chunk_size = 4 * 1024 * 1024
    overlap = 64
    read_total = 0
    tail = b""
    while read_total < max_bytes and (need_tpl or need_ft):
        data = handle.read(min(chunk_size, max_bytes - read_total))
        if not data:
            break
        read_total += len(data)
        buf = tail + data
        if need_tpl:
            idx = buf.find(_SIG_CHAT_TEMPLATE)
            if idx != -1:
                pos = idx + len(_SIG_CHAT_TEMPLATE)
                if pos + 8 > len(buf):
                    extra = handle.read(64 * 1024)
                    read_total += len(extra)
                    buf += extra
                if pos + 8 <= len(buf):
                    (slen,) = struct.unpack_from("<Q", buf, pos)
                    if slen < 1_000_000:
                        missing = (pos + 8 + slen) - len(buf)
                        if missing > 0:
                            extra = handle.read(missing + 4096)
                            read_total += len(extra)
                            buf += extra
                        if pos + 8 + slen <= len(buf):
                            kv["tokenizer.chat_template"] = buf[pos + 8 : pos + 8 + slen].decode("utf-8", "replace")
                            need_tpl = False
        if need_ft:
            fidx = buf.find(_SIG_FILE_TYPE)
            if fidx != -1:
                pos = fidx + len(_SIG_FILE_TYPE)
                if pos + 4 > len(buf):
                    extra = handle.read(4096)
                    read_total += len(extra)
                    buf += extra
                if pos + 4 <= len(buf):
                    (ft,) = struct.unpack_from("<I", buf, pos)
                    if ft < 100:
                        kv["general.file_type"] = ft
                        need_ft = False
        tail = buf[-overlap:] if len(buf) > overlap else buf


_CPU_ONLY_TENSOR_PREFIXES = ("per_layer_token_embd",)


def cpu_only_tensor_bytes(path: Path | str) -> int:
    p = Path(path)
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            if f.read(4) != _GGUF_MAGIC:
                return 0
            _version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
            if n_kv > 100_000 or n_tensors > 1_000_000:
                return 0
            if n_kv * 12 > size - f.tell():
                return 0
            alignment = 32
            for _ in range(n_kv):
                key = _read_gguf_string(f, size)
                (vtype,) = struct.unpack("<I", _read_exact(f, 4))
                if key == "general.alignment":
                    raw_align = _read_gguf_value(f, vtype, size)
                    alignment = _as_int(raw_align, 0) if raw_align is not None else 32
                    if alignment <= 0:
                        raise ValueError(f"Invalid GGUF alignment: {raw_align!r}")
                else:
                    _skip_gguf_value(f, vtype, size)
            if n_tensors * 24 > size - f.tell():
                return 0
            tensors: list[tuple[int, str]] = []
            for _ in range(n_tensors):
                name = _read_gguf_string(f, size)
                (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
                _seek_forward(f, 8 * n_dims, size)
                _ttype, offset = struct.unpack("<IQ", _read_exact(f, 12))
                tensors.append((offset, name))
            data_start = (f.tell() + alignment - 1) // alignment * alignment
    except (OSError, EOFError, ValueError, struct.error, OverflowError, RecursionError, TypeError):
        return 0
    tensors.sort()
    data_len = max(0, size - data_start)
    total = 0
    for i, (offset, name) in enumerate(tensors):
        if name.startswith(_CPU_ONLY_TENSOR_PREFIXES):
            end = tensors[i + 1][0] if i + 1 < len(tensors) else data_len
            total += max(0, end - offset)
    return total


_QAT_DRAFTER_BYTES: frozenset[int] = frozenset({
    514_705_920, 954_862_080, 279_955_968,
    461_785_600, 465_127_936, 98_671_936,
})
_QAT_RE = re.compile(r"(?<![a-z])qat(?![a-z])", re.I)


def looks_qat(path: Path, kv: dict, size: int) -> bool:
    meta_text = " ".join(str(kv.get(k) or "") for k in ("general.name", "general.finetune", "general.basename"))
    path_text = " ".join(path.parts[-3:])
    return bool(_QAT_RE.search(meta_text) or _QAT_RE.search(path_text) or size in _QAT_DRAFTER_BYTES)


def _is_wanted_key(key: str) -> bool:
    return key in _WANTED_EXACT or key.endswith(_WANTED_SUFFIXES)


def inspect_gguf(path: Path | str, *, include_generic: bool = True) -> dict | None:
    """Inspect a GGUF v3 file header without reading weights. Returns metadata dict or None."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    if not p.is_file() or st.st_size < 32:
        return None
    resolved = str(p.resolve())
    cache_key = (resolved, st.st_size, st.st_mtime_ns)
    with _CACHE_LOCK:
        if cache_key in _META_CACHE:
            cached = _META_CACHE[cache_key]
            if cached is None:
                return None
            if not include_generic and cached.get("model_family") == "local":
                return None
            return _with_split_size(cached)

    file_size = st.st_size
    result: dict | None = None
    try:
        with p.open("rb") as f:
            if f.read(4) != _GGUF_MAGIC:
                return None
            version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
            if version < 2 or version > 4 or n_kv > 100_000:
                return None
            if n_kv * 12 > file_size - f.tell():
                return None
            kv: dict = {}
            hit_huge_str_array = False
            for _ in range(n_kv):
                key = _read_gguf_string(f, file_size)
                (vtype,) = struct.unpack("<I", _read_exact(f, 4))
                if _is_wanted_key(key):
                    kv[key] = _read_gguf_value(f, vtype, file_size)
                elif vtype == 9:
                    et, n = struct.unpack("<IQ", _read_exact(f, 12))
                    if et in _SCALAR_FMT:
                        _seek_forward(f, _SCALAR_FMT[et][1] * n, file_size)
                    elif et == 8 and n >= 4096:
                        if n * 8 > file_size - f.tell():
                            raise ValueError(f"GGUF string array exceeds file size: {n}")
                        hit_huge_str_array = True
                        break
                    elif et == 8:
                        if n * 8 > file_size - f.tell():
                            raise ValueError(f"GGUF string array exceeds file size: {n}")
                        for _ in range(n):
                            (length,) = struct.unpack("<Q", _read_exact(f, 8))
                            _seek_forward(f, length, file_size)
                    elif et == 9:
                        raise ValueError("Nested GGUF arrays are not supported")
                    else:
                        raise ValueError(f"Unknown GGUF array element type: {et}")
                else:
                    _skip_gguf_value(f, vtype, file_size)
            if hit_huge_str_array:
                _scan_post_vocab_keys(f, kv)
        arch = str(kv.get("general.architecture") or "")
        tmpl = str(kv.get("tokenizer.chat_template") or "")
        quant = detect_quant_from_name(p.name, kv.get("general.file_type"))
        low_name = p.name.lower()

        role = "target"
        model_family = "local"
        if arch == "gemma4":
            role = "target"
            model_family = "gemma4"
        elif arch == "gemma4-assistant":
            role = "drafter_mtp"
            model_family = "gemma4"
        elif arch == "inkling2_loop":
            role = "target"
            model_family = "inkling"
        elif arch in ("muse_glimmer", "museglimmer", "muse-glimmer"):
            role = "target"
            model_family = "muse"
        elif arch == "nemochonk":
            blk_n = _as_int(kv.get("nemochonk.block_count"), 0)
            if low_name.startswith("mtp-") or (0 < blk_n <= 2):
                role = "drafter_mtp"
            else:
                role = "target"
            model_family = "mistral5"
        elif arch == "dflash":
            role = "drafter_dflash"
            model_family = (
                "muse" if ("glimmer" in low_name or "muse" in low_name)
                else ("inkling" if "inkling" in low_name else "gemma4")
            )
        elif "dspark" in low_name and "inkling" in low_name:
            role = "drafter_dspark"
            model_family = "inkling"
        elif arch == "clip" or kv.get("clip.projector_type") or low_name.startswith("mmproj"):
            role = "mmproj"
            model_family = (
                "mistral5" if ("nemochonk" in low_name or "mistral-5" in low_name or "mistral5" in low_name or "nano-95b" in low_name)
                else ("muse" if ("glimmer" in low_name or "muse" in low_name)
                else ("gemma4" if "gemma" in low_name else ("inkling" if "inkling" in low_name else "local")))
            )
        elif low_name.startswith(("mtp-", "ple-")) or kv.get("general.type") in ("adapter", "projector"):
            role = "aux"
            model_family = (
                "mistral5" if ("nemochonk" in low_name or "mistral-5" in low_name or "nano-95b" in low_name)
                else ("qwen4" if "qwen4" in low_name else "local")
            )
        elif "qwen4" in arch.lower() or "qwen4" in low_name:
            role = "target"
            model_family = "qwen4"
        elif not arch:
            role = "other"

        info: dict = {
            "id": local_model_id(p),
            "path": resolved,
            "filename": p.name,
            "folder": str(Path(resolved).parent),
            "bytes": st.st_size,
            "shard_bytes": st.st_size,
            "gb": round(st.st_size / 1e9, 2),
            "mtime": st.st_mtime,
            "version": version,
            "n_tensors": n_tensors,
            "split_no": max(0, _as_int(kv.get("split.no"), 0)),
            "architecture": arch,
            "model_family": model_family,
            "role": role,
            "name": str(kv.get("general.name") or p.stem),
            "basename": str(kv.get("general.basename") or ""),
            "size_label": str(kv.get("general.size_label") or ""),
            "quant": quant,
            "qat": looks_qat(p, kv, st.st_size),
            "source_url": str(kv.get("general.source.url") or kv.get("general.url") or ""),
            "sampling": {
                "temp": kv.get("general.sampling.temp"),
                "top_p": kv.get("general.sampling.top_p"),
                "top_k": kv.get("general.sampling.top_k"),
            },
            "has_enable_thinking": "enable_thinking" in tmpl,
            "has_reasoning_effort": "reasoning_effort" in tmpl,
            "has_developer_role": "developer" in tmpl,
            "has_canonical_tool_fix": (
                "Published: 2026-07-09" in tmpl
                or "prev_message_type == 'tool_response' and enable_thinking" in tmpl
            ),
            "chat_template_len": len(tmpl),
        }

        if role == "target":
            geom = geometry_from_meta(kv)
            if arch == "gemma4" and geom.has_per_layer_embeddings:
                geom = replace(geom, cpu_only_bytes=cpu_only_tensor_bytes(p))
            info["geometry"] = geom.to_dict()
            info["family"] = geom.family
            info["embedding_length"] = geom.embedding_length
            info["context_length"] = geom.context_length
        elif role == "drafter_mtp":
            if arch == "nemochonk":
                emb = _as_pos_int(kv.get("nemochonk.embedding_length"), 3072)
                info["embedding_length_out"] = emb
                info["embedding_length"] = emb
                info["nextn_predict_layers"] = _as_pos_int(kv.get("nemochonk.nextn_predict_layers"), 1)
                info["shared_kv_layers"] = 1
                info["spec_type"] = "draft-mtp"
            else:
                emb = max(0, _as_int(kv.get("gemma4-assistant.embedding_length"), 0))
                info["embedding_length_out"] = max(0, _as_int(kv.get("gemma4-assistant.embedding_length_out"), emb)) or emb
                info["embedding_length"] = emb
                info["nextn_predict_layers"] = _as_pos_int(kv.get("gemma4-assistant.nextn_predict_layers"), 4)
                info["shared_kv_layers"] = _as_pos_int(kv.get("gemma4-assistant.attention.shared_kv_layers"), 4)
                info["spec_type"] = "draft-mtp"
        elif role == "drafter_dflash":
            info["embedding_length_out"] = (
                _as_pos_int(kv.get("dflash.embedding_length_out"), 0)
                or _as_pos_int(kv.get("dflash.embedding_length"), 0)
            )
            info["spec_type"] = "draft-dflash2" if ("inkling" in low_name or "glimmer" in low_name or "muse" in low_name) else "draft-dflash"
        elif role == "drafter_dspark":
            info["embedding_length_out"] = 0
            info["spec_type"] = "draft-dspark"
        elif role == "mmproj":
            info["projector_type"] = str(kv.get("clip.projector_type") or "")
            info["has_vision"] = bool(kv.get("clip.has_vision_encoder", True))
            info["has_audio"] = bool(kv.get("clip.has_audio_encoder", False))

        result = info
    except (OSError, EOFError, ValueError, struct.error, OverflowError, RecursionError, TypeError):
        result = None

    with _CACHE_LOCK:
        _META_CACHE[cache_key] = dict(result) if result is not None else None
    if result is not None and not include_generic and result.get("model_family") == "local":
        return None
    return _with_split_size(result) if result is not None else None


def local_model_id(path: Path | str) -> str:
    resolved = str(Path(path).resolve())
    slug = re.sub(r"[^a-z0-9]+", "-", Path(resolved).stem.lower()).strip("-")[:42]
    digest = hashlib.sha1(resolved.lower().encode("utf-8")).hexdigest()[:6]
    return f"local:{slug}-{digest}"


_SHARD_RE = re.compile(r"(.+)-(\d{5})-of-(\d{5})(\.gguf)", re.I)


def _with_split_size(meta: dict) -> dict:
    """Sum shard sizes across 1..N for complete split Shard 1 GGUFs, preserving shard_bytes."""
    out = dict(meta)
    shard_bytes = int(out.get("shard_bytes", out["bytes"]))
    out["shard_bytes"] = shard_bytes
    if out.get("split_no"):
        return out
    shard = _SHARD_RE.fullmatch(out["filename"])
    if not shard:
        return out
    stem, number, count, ext = shard.groups()
    n_count = int(count)
    if int(number) != 1 or n_count < 2:
        return out
    folder = Path(out["folder"])
    total = shard_bytes
    for n in range(2, n_count + 1):
        sib = folder / f"{stem}-{n:05d}-of-{count}{ext}"
        try:
            sib_st = sib.stat()
        except OSError:
            return out
        if not stat.S_ISREG(sib_st.st_mode):
            return out
        total += sib_st.st_size
    out["bytes"] = total
    out["gb"] = round(total / 1e9, 2)
    return out


def standalone(meta: dict) -> bool:
    """A split model loads from its first part and needs every other part beside it.

    Curated models may combine single parts themselves. They still find them by file name.
    """
    if meta.get("split_no"):
        return False
    shard = _SHARD_RE.fullmatch(meta["filename"])
    if not shard:
        return True
    stem, number, count, ext = shard.groups()
    n_count = int(count)
    folder = Path(meta["folder"])
    return int(number) == 1 and n_count >= 1 and all(
        (folder / f"{stem}-{n:05d}-of-{count}{ext}").is_file() for n in range(2, n_count + 1))


def _walk_gguf_files(root: Path, max_depth: int = 4) -> list[Path]:
    if not root.is_dir():
        return []
    found: list[Path] = []
    root_parts = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        depth = len(cur.parts) - root_parts
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_DIR_NAMES and not d.startswith(".") and depth < max_depth
        )
        for fn in sorted(filenames):
            if fn.lower().endswith(".gguf"):
                found.append(cur / fn)
    return found


_GENERIC_NAME_TOKENS: frozenset[str] = frozenset({
    "gemma", "gguf", "imatrix", "bf16", "dflash", "inkling", "qwen",
})

rejected_file: Callable[[str], bool] = lambda _path: False


@dataclass
class LocalLibrary:
    """Scanned index of local GGUF targets (Gemma 4, Inkling, generic), drafters, and mmproj files."""

    targets: list[dict] = field(default_factory=list)
    drafters: list[dict] = field(default_factory=list)
    mmprojs: list[dict] = field(default_factory=list)
    by_filename: dict[str, list[dict]] = field(default_factory=dict)
    scanned_dirs: list[str] = field(default_factory=list)

    @property
    def models(self) -> list[dict]:
        return self.targets

    def find_model(self, model_id: str) -> dict | None:
        for m in self.targets:
            if m.get("id") == model_id:
                return m
        return None

    def best_drafter_for(self, target_meta: dict) -> dict | None:
        emb = int(target_meta.get("embedding_length") or 0)
        name = str(target_meta.get("name") or target_meta.get("filename") or "")
        qat = target_meta.get("qat")
        matches = self.compatible_drafters(emb, target_name=name, qat=qat)
        return matches[0] if matches else None

    def best_mmproj_for(self, target_meta: dict) -> dict | None:
        tpath = target_meta.get("path")
        if not tpath:
            return None
        return self.find_mmproj_for(tpath)

    def find_file_match(self, local_name: str, expected_bytes: int | None = None) -> Path | None:
        candidates = self.by_filename.get(local_name.lower(), [])
        if expected_bytes is not None:
            for item in candidates:
                if item.get("shard_bytes", item["bytes"]) == expected_bytes:
                    return Path(item["path"])
        if candidates and expected_bytes is None:
            return Path(candidates[0]["path"])
        return None

    def find_mmproj_for(self, target_path: Path | str, include_rejected: bool = False) -> dict | None:
        folder = str(Path(target_path).resolve().parent).lower()
        same_dir = [
            m for m in self.mmprojs
            if m["folder"].lower() == folder and (include_rejected or not rejected_file(m["path"]))
        ]
        if not same_dir:
            return None

        def rank(m: dict) -> tuple[int, int]:
            low = m["filename"].lower()
            if "bf16" in low or "f16" in low:
                return (0, m["bytes"])
            if "q8" in low:
                return (1, m["bytes"])
            return (2, m["bytes"])

        same_dir.sort(key=rank)
        return same_dir[0]

    def compatible_drafters(
        self, embedding_length: int, target_name: str = "", qat: bool | None = None, include_rejected: bool = False,
    ) -> list[dict]:
        if not embedding_length:
            return []
        matches = [
            d for d in self.drafters
            if d.get("embedding_length_out") == embedding_length
            and (include_rejected or not rejected_file(d["path"]))
        ]
        target_tokens = {
            t for t in re.findall(r"[a-z0-9]+", target_name.lower())
            if len(t) >= 4 and not t.isdigit() and t not in _GENERIC_NAME_TOKENS
        }

        def score(d: dict) -> tuple[int, int, int, int]:
            fn_low = d["filename"].lower()
            overlap = len(target_tokens & set(re.findall(r"[a-z0-9]+", fn_low)))
            qat_mismatch = 0 if qat is None else int(bool(d.get("qat")) != bool(qat))
            q_rank = 0 if "q8" in fn_low else 1 if ("bf16" in fn_low or "f16" in fn_low) else 2
            mtp_rank = 0 if d["role"] == "drafter_mtp" else 1
            return (-overlap, qat_mismatch, mtp_rank, q_rank)

        matches.sort(key=score)
        return matches


def scan_local_library(
    scan_dirs: list[Path | str],
    extra_files: list[Path | str] | None = None,
) -> LocalLibrary:
    """Scan directories and explicit local GGUF files to build the local library index."""
    lib = LocalLibrary()
    seen_paths: set[str] = set()
    files: list[Path] = []

    for raw_dir in scan_dirs:
        if not raw_dir:
            continue
        d = Path(raw_dir)
        if d.is_dir():
            lib.scanned_dirs.append(str(d.resolve()))
            for f in _walk_gguf_files(d):
                key = str(f.resolve()).lower()
                if key not in seen_paths:
                    seen_paths.add(key)
                    files.append(f)

    for raw_file in extra_files or []:
        if not raw_file:
            continue
        f = Path(raw_file)
        if f.is_file():
            key = str(f.resolve()).lower()
            if key not in seen_paths:
                seen_paths.add(key)
                files.append(f)

    for f in files:
        meta = inspect_gguf(f, include_generic=True)
        if not meta:
            continue
        lib.by_filename.setdefault(meta["filename"].lower(), []).append(meta)
        role = meta.get("role")
        if role == "target":
            if standalone(meta):
                lib.targets.append(meta)
        elif role in ("drafter_mtp", "drafter_dflash", "drafter_dspark"):
            lib.drafters.append(meta)
        elif role == "mmproj":
            lib.mmprojs.append(meta)

    return lib
