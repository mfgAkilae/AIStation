"""Muse Glimmer GGUFs to Basalt NVFP4. Numeric work runs in the Basalt Python environment.

Betta retrained every text weight, so all of them are requantized. AtomicChat edited 105 matrices. Only those are
replaced and the rest of the official pack stays bit-identical. Its Q8_0 matches Meta's pack row for row: they differ
by 9.5 percent, which is the rounding error of NVFP4 alone.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Checksum of the source GGUF: (label, note for the pack, tensors to replace or None for all text weights)
SOURCES = {
    "f71956bc63be7bbb97ba5d3d3b1084e7b795be6482540f416cfe05381d35279b": (
        "betta", "Betta v1e Q8_0 text requantized with Muse Glimmer tensor and activation scales", None,
    ),
    "804a11de4dda3d941ff43a3e3fb279288d0d5cf27a92a1e0624ec807b3dd20d7": (
        "atomic", "Meta NVFP4 with the 105 matrices of the AtomicChat refusal ablation requantized from Q8_0",
        re.compile(r"token_embd\.weight|blk\.\d+\.(attn_output|ffn_down)\.weight"),
    ),
}


def validate_source(source):
    """Check the exact text layout before downloading a base or opening an output file."""
    kv = source.metadata
    arch = kv.get("general.architecture")
    if arch not in ("muse-glimmer", "museglimmer", "muse_glimmer"):
        raise ValueError("Expected a Muse Glimmer 1.5 30B GGUF")
    if kv.get("split.count", 1) != 1 or kv.get("split.no", 0):
        raise ValueError("Use a single-file Muse Glimmer GGUF")
    for key, value in {
        "block_count": 52, "embedding_length": 6656, "feed_forward_length": 19968,
        "attention.head_count": 32, "attention.head_count_kv": 2, "attention.key_length": 128,
        "attention.value_length": 128, "attention.sliding_window": 2048,
        "attention.sliding_window_pattern": [True, True, True, False] * 13,
        "rope.freq_base": 500000,
    }.items():
        if kv.get(f"{arch}.{key}") != value:
            raise ValueError(f"Incompatible Muse Glimmer 1.5 layout: {key}")
    tokens = kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or len(tokens) != 202048 or not kv.get("tokenizer.ggml.merges"):
        raise ValueError("Expected the complete Muse Glimmer 1.5 vocabulary and merge table")
    if not isinstance(kv.get("tokenizer.chat_template", ""), str):
        raise ValueError("Expected a text chat template")
    expected = {"token_embd": (6656, 202048), "output": (6656, 202048), "output_norm": (6656,)}
    for i in range(52):
        for key, shape in {
            "attn_q": (6656, 4096), "attn_gate": (6656, 4096), "attn_k": (6656, 256),
            "attn_v": (6656, 256), "attn_output": (4096, 6656), "ffn_gate": (6656, 19968),
            "ffn_up": (6656, 19968), "ffn_down": (19968, 6656), "attn_q_norm": (128,),
            "attn_k_norm": (128,), "attn_norm": (6656,), "ffn_norm": (6656,),
            "post_attention_norm": (6656,), "post_ffw_norm": (6656,),
        }.items():
            expected[f"blk.{i}.{key}"] = shape
    size = source.path.stat().st_size
    end = 0
    with source.path.open("rb") as f:
        for t in sorted(source.tensors, key=lambda t: t.offset):
            dims = expected.pop(t.name.removesuffix(".weight"), None)
            if not dims or not t.name.endswith(".weight") or tuple(t.shape) != dims + (1,) * (len(t.shape) - len(dims)):
                raise ValueError(f"Unexpected tensor or dimensions: {t.name}")
            if (len(dims) == 1 and t.type_id != 0) or t.type_id in (9, 15):
                raise ValueError(f"Unsupported tensor type for {t.name}: {t.type_name}")
            if t.offset < end or source.data_start + t.offset + t.expected_bytes() > size:
                raise ValueError(f"Overlapping or truncated GGUF tensor: {t.name}")
            end = t.offset + t.expected_bytes()
            # Basalt has scalar Q/K normalization. Per-channel edits would otherwise be silently dropped.
            if dims == (128,):
                f.seek(source.data_start + t.offset)
                value = 3.87 if ".attn_q_norm." in t.name else 1.0
                if f.read(512) != struct.pack("<f", value) * 128:
                    raise ValueError(f"Custom Q/K normalization is unsupported: {t.name}")
    if expected:
        raise ValueError(f"Missing Muse Glimmer tensor: {next(iter(expected))}")


def quantize(blocks, scale):
    """Split Q8_0 blocks into groups of 16, round group scales to UE4M3, then pack E2M1 pairs."""
    import numpy as np

    q = blocks["q"].reshape(-1, 16)
    d = np.repeat(blocks["d"].astype(np.float32), 2) / np.float32(scale)
    peak = np.maximum(q.max(axis=1).astype(np.int16), -q.min(axis=1).astype(np.int16))
    return _pack_groups(q, d, peak)


def _pack_groups(q, d, peak):
    import numpy as np

    if not np.isfinite(peak).all() or not np.isfinite(d).all():
        raise ValueError("Non-finite GGUF weights or scale")
    # Positive E4M3 codes 0..126, including subnormals. 127 is NaN.
    code = np.arange(127, dtype=np.int32)
    values = np.ldexp((code % 8 + 8 * (code >= 8)).astype(np.float32), np.maximum(code // 8, 1) - 10)
    sc = np.searchsorted((values[1:] + values[:-1]) * 0.5, np.abs(d) * peak / 6).astype(np.uint8)
    ratio = d / values[np.maximum(sc, 1)]
    # Fixed point lookup avoids seven comparisons per weight. The low nibble comes first.
    lut = np.searchsorted([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], np.abs(np.arange(-2048, 2048)) / 256)
    lut[:2048] |= 8
    idx = np.rint(q * (ratio * 256)[:, None]).clip(-2048, 2047).astype(np.int16)
    fp4 = lut.astype(np.uint8)[idx + 2048]
    return (fp4[:, ::2] | (fp4[:, 1::2] << 4)).tobytes(), sc


def matrix_chunks(source, tensors, shape, scale, executor):
    import numpy as np

    width, rows = shape
    dtype = np.dtype([("d", "<f2"), ("q", "i1", 32)])
    scales = np.zeros((rows, width // 16), dtype=np.uint8)
    pos = 0
    for tensor in tensors:
        k, r, *tail = tensor.shape
        if k != width or any(n != 1 for n in tail) or r % 128 and r != 202048:
            raise ValueError(f"Unexpected {tensor.type_name} projection: {tensor.name}")
        row_bytes = tensor.expected_bytes() // r
        blocks = np.memmap(source.path, mode="r", offset=source.data_start + tensor.offset,
                           dtype=np.uint8, shape=(r, row_bytes))
        # GGUF interleaves the rotary halves of each 128-wide Q/K head. Basalt reads split halves.
        def batch(start, blocks=blocks, tensor=tensor, row_bytes=row_bytes):
            part = blocks[start:start + 256]
            if tensor.name.endswith((".attn_q.weight", ".attn_k.weight")):
                part = part.reshape(-1, 64, 2, row_bytes).transpose(0, 2, 1, 3).reshape(-1, row_bytes)
            if tensor.type_id == 8:
                return quantize(part.view(dtype), scale)
            import ggufq

            # Decode each batch directly to float. Avoid an intermediate Q8 rounding and a full model in RAM.
            weights = ggufq.dequantize(part, ggufq.GGMLQuantizationType(tensor.type_id)).reshape(-1, 16)
            return _pack_groups(weights, np.float32(1 / scale), np.abs(weights).max(axis=1))

        for first in range(0, r, 2048):
            for packed, sc in executor.map(batch, range(first, min(first + 2048, r), 256)):
                n = len(packed) * 2 // k
                scales[pos:pos+n] = sc.reshape(n, -1)
                pos += n
                yield packed
    if pos != rows:
        if (pos, rows) != (202048, 202112):
            raise ValueError("Unexpected projection height")
        yield bytes((rows - pos) * width // 2)
    # NVFP4_PLANES uses 128-row by 4-group scale tiles.
    yield scales.reshape(rows // 128, 4, 32, -1, 4).transpose(0, 3, 2, 1, 4).tobytes()


def build(src, base, out, name, *, local=False):
    import numpy as np
    from basalt_ista import GgufShard
    from model_file import ModelFile, ModelWriter, Stream

    source = GgufShard(src)
    if local:
        validate_source(source)
        print("Checking source checksum", flush=True)
    digest = hashlib.sha256()
    with src.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    if local:
        label, note, only = "local", "GGUF text requantized with Muse Glimmer tensor and activation scales", None
    elif digest.hexdigest() not in SOURCES:
        raise ValueError("Q8_0 checksum mismatch")
    else:
        label, note, only = SOURCES[digest.hexdigest()]
    tensors = {t.name: t for t in source.tensors}
    pack = ModelFile(str(base), one_file=True)
    with base.open("rb") as f, src.open("rb") as gg, ThreadPoolExecutor(max_workers=6) as executor:
        off, size = pack.section("meta")
        f.seek(off)
        meta = json.loads(f.read(size))
        if meta["arch"] != "museglimmer" or "drafter" not in meta:
            raise ValueError("Expected the official Muse Glimmer 1.5 pack with DFlash-2")
        if local:
            for key in ("tokens", "merges", "bos_token_id", "eos_token_id", "padding_token_id"):
                field = "tokenizer.ggml." + key
                if field not in source.metadata or source.metadata[field] != meta["gguf_kv"].get(field):
                    raise ValueError(f"Tokenizer mismatch with the official Muse Glimmer pack: {field}")
        template = source.metadata.get("tokenizer.chat_template") if local else None
        if template:
            meta["gguf_kv"]["tokenizer.chat_template"] = template
        table = meta["tensors"]
        start = pack.section("gguf")[0]

        def parts():
            for key, t in table.items():
                if (key.startswith(("v.", "dflash.")) or not key.endswith(".weight")
                        or only and not only.fullmatch(key)):
                    yield str(base), start + t["offset"], t["bytes"]
                elif t["type"] == "BF16":
                    item = tensors[key]
                    gg.seek(source.data_start + item.offset)
                    norm = np.frombuffer(gg.read(item.expected_bytes()), dtype="<f4")
                    # GGUF folds the centered RMSNorm offset into the four per-layer norms only.
                    if key.startswith("blk."):
                        norm = norm - 1
                    if norm.size != t["shape"][0]:
                        raise ValueError(f"Invalid norm: {key}")
                    t["how"] = label + "_bf16"
                    yield (norm.view("<u4") >> 16).astype("<u2").tobytes()
                else:
                    if t["type"] != "NVFP4_PLANES":
                        raise ValueError(f"Unexpected text tensor: {key}")
                    keys = [key.replace("attn_qgkv", "attn_" + x) for x in ("q", "gate", "k", "v")] if "attn_qgkv" in key else [key]
                    f.seek(start + table[key[:-7] + ".scale"]["offset"])
                    scale = struct.unpack("<f", f.read(4))[0]
                    if not np.isfinite(scale) or scale <= 0:
                        raise ValueError(f"Invalid base scale: {key}")
                    t["how"] = "local_gguf_to_nvfp4" if local else label + "_q8_to_nvfp4"
                    print("Repacking", key, flush=True)
                    yield Stream(t["bytes"], matrix_chunks(source, [tensors[k] for k in keys], t["shape"], scale, executor))

        writer = ModelWriter(str(out))
        try:
            for section in pack.names():
                if template and section == "tokenizer/chat_template.jinja":
                    writer.add_bytes(section, template.encode("utf-8"))
                elif section.startswith("tokenizer/"):
                    writer.add_file(section, *pack.at(section))
            offsets = writer.add_parts("gguf", parts())
            for t, offset in zip(table.values(), offsets):
                t["offset"] = offset
            meta["name"] = meta["gguf_kv"]["general.name"] = name
            meta["sources"].append({"path": src.name, "size": src.stat().st_size, "sha256": digest.hexdigest()})
            meta["checkpoint"]["nvfp4"] = note
            meta["converter"] = {"tool": "AI Station " + label}
            if only is None:
                meta.pop("license", None)
                meta["gguf_kv"].pop("general.license", None)
            writer.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
            writer.close()
        finally:
            writer.f.close()
    if local:
        result = ModelFile(str(out), one_file=True)
        for section in result.names():
            print("Verifying", section, flush=True)
            if not result.verify(section):
                raise ValueError(f"Basalt section checksum mismatch: {section}")


if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).parent), str(Path(sys.argv[1]) / "tools")]
    build(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5], local=sys.argv[6:] == ["--local"])
