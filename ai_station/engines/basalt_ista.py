"""Self-contained pure-Python + NumPy converter: ISTA GSQ-RCO Qwen4 GGUF -> native Basalt 0.7.3 `.basalt` pack.

Preserves 100% of ISTA GSQ-RCO routed experts (IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, Q4_K),
quantized dense projections (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0), output head, and Q8_0 PLE
table bit-for-bit. Converts only the 20 small BF16 attn_k/attn_v projections (20 MiB) to
Q8_0 so Basalt's native CUDA kernels serve every projection natively.

Drafters & Vision:
  - If an existing Basalt Qwen4 pack (MXFP8 or NVFP4) is passed via --base-pack, its
    dflash2, vision/*, and compatible mtp/* sections are grafted byte-for-byte.
  - Otherwise (100% standalone, zero base pack required), Dec-7 MTP (mtp/dense, mtp/experts)
    is extracted directly from blk.40 of the ISTA GGUF, draft_vocab is read from Basalt's
    bundled data/draft-vocab/qwen4-mtp.txt, vision comes from mmproj-Qwen4-35B-A3B-BF16.gguf,
    and optional DFlash-2 can be attached from a local RadixArk safetensors folder.

Licensed under MIT; container format and hc8/dflash2 layouts follow jesdga95/basalt v0.7.3.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

GGUF_MAGIC = b"GGUF"
BASALT_MAGIC = b"BASALTMF"
BASALT_VERSION = 2
TENSOR_ALIGN = 4096
DENSE_ALIGN = 64
GGUF_ALIGN = 32

# GGML quantization type id -> (name, block_elements, block_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}
FLOAT_TYPES = frozenset({"F32", "F16", "BF16"})
DENSE_KIND = {"BF16": "4", "F16": "5", "F32": "2"}

# Target float forms required in Basalt's `dense` arena for Qwen4-Exp
QWEN4_FORM: dict[str, str] = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32",
    "ssm_dt.bias": "F32", "ssm_norm.weight": "F32",
}

NATIVE_PROJECTION_RE = re.compile(
    r"^blk\.\d+\.(attn_qkv|attn_gate|ssm_out|attn_q|attn_k|attn_v|attn_output|"
    r"ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp)\.weight$"
)
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
MERGED_RE = re.compile(r"^(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight$")

REQUIRED_SECTIONS = frozenset({"meta", "dense", "dense.index", "experts", "experts.layout", "gguf", "hc8"})

# Minimum expected size for a valid converted ISTA Qwen4 pack (weights + Q8_0 PLE >= 30 GiB)
MIN_ISTA_PACK_BYTES = 30 * (1024 ** 3)


def verify_pack_header(
    path: Path | str,
    *,
    min_bytes: int = MIN_ISTA_PACK_BYTES,
    required_sections: frozenset[str] = REQUIRED_SECTIONS,
) -> bool:
    """Fast (< 1 ms) structural check of a `.basalt` v2 container header and required sections."""
    try:
        path = Path(path)
        st = path.stat()
        if not path.is_file() or st.st_size < max(65536, min_bytes):
            return False
        with path.open("rb") as fh:
            hdr = fh.read(65536)
        if len(hdr) < 65536:
            return False
        magic, ver, n_sec, fbytes = struct.unpack_from("<8sIIQ", hdr, 0)
        if magic != BASALT_MAGIC or ver != BASALT_VERSION or fbytes != st.st_size:
            return False
        if n_sec < len(required_sections) or n_sec > 511:
            return False
        names: set[str] = set()
        for i in range(n_sec):
            pos = 64 + i * 128
            sname = hdr[pos:pos + 64].split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
            off, sz = struct.unpack_from("<QQ", hdr, pos + 64)
            if off + sz > st.st_size:
                return False
            names.add(sname)
        return required_sections.issubset(names)
    except OSError:
        return False


def pack_sections(path: Path | str) -> set[str]:
    """Return the set of section names in a `.basalt` v2 file (empty on error)."""
    try:
        path = Path(path)
        with path.open("rb") as fh:
            hdr = fh.read(65536)
        if len(hdr) < 65536:
            return set()
        magic, ver, n_sec, _ = struct.unpack_from("<8sIIQ", hdr, 0)
        if magic != BASALT_MAGIC or ver != BASALT_VERSION or n_sec > 511:
            return set()
        out: set[str] = set()
        for i in range(n_sec):
            pos = 64 + i * 128
            out.add(hdr[pos:pos + 64].split(b"\x00", 1)[0].decode("utf-8", errors="ignore"))
        return out
    except OSError:
        return set()


# =============================================================================
# MINIMAL GGUF v3 READER (stdlib-only)
# =============================================================================

_GGUF_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
_GGUF_FIXED_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


@dataclasses.dataclass
class GgufTensor:
    name: str
    shape: list[int]
    type_id: int
    type_name: str
    offset: int

    def expected_bytes(self) -> int:
        info = GGML_TYPES.get(self.type_id)
        if info is None:
            raise ValueError(f"{self.name}: unsupported GGML type id {self.type_id}")
        _, blk_elems, blk_bytes = info
        elems = math.prod(int(d) for d in self.shape)
        if elems % blk_elems != 0:
            raise ValueError(f"{self.name}: {elems} elements not divisible by block size {blk_elems}")
        return (elems // blk_elems) * blk_bytes


class GgufShard:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.metadata: dict = {}
        self.tensors: list[GgufTensor] = []
        self.data_start: int = 0
        self._parse()

    def _parse(self) -> None:
        with self.path.open("rb") as fh:
            if fh.read(4) != GGUF_MAGIC:
                raise ValueError(f"{self.path}: not a GGUF file")
            ver, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
            if ver != 3:
                raise ValueError(f"{self.path}: unsupported GGUF v{ver}")

            def _str() -> str:
                n = struct.unpack("<Q", fh.read(8))[0]
                return fh.read(n).decode("utf-8", errors="replace")

            def _val(vt: int):
                if vt == 7:
                    return bool(struct.unpack("<B", fh.read(1))[0])
                if vt in _GGUF_FIXED:
                    return struct.unpack(_GGUF_FIXED[vt], fh.read(_GGUF_FIXED_SZ[vt]))[0]
                if vt == 8:
                    return _str()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", fh.read(12))
                    if et in _GGUF_FIXED and et != 7:
                        raw = fh.read(_GGUF_FIXED_SZ[et] * cnt)
                        return list(struct.unpack(f"<{cnt}{_GGUF_FIXED[et][1]}", raw))
                    return [_val(et) for _ in range(cnt)]
                raise ValueError(f"unknown GGUF value type {vt}")

            for _ in range(n_kv):
                k = _str()
                vt = struct.unpack("<I", fh.read(4))[0]
                self.metadata[k] = _val(vt)
            for _ in range(n_tensors):
                name = _str()
                nd = struct.unpack("<I", fh.read(4))[0]
                dims = list(struct.unpack(f"<{nd}Q", fh.read(8 * nd)))
                tid, off = struct.unpack("<IQ", fh.read(12))
                tname = GGML_TYPES.get(tid, (f"TYPE_{tid}", 1, 1))[0]
                self.tensors.append(GgufTensor(name, dims, tid, tname, off))
            align = int(self.metadata.get("general.alignment") or GGUF_ALIGN)
            pos = fh.tell()
            self.data_start = ((pos + align - 1) // align) * align


def _vocab_only_gguf(path: Path) -> bytes:
    """Build a vocab-only GGUF (metadata without tensors or split.* keys) for Basalt's vision sidecar."""
    def _skip(buf: bytes, pos: int, vt: int) -> int:
        if vt in _GGUF_FIXED_SZ:
            end = pos + _GGUF_FIXED_SZ[vt]
            if end > len(buf):
                raise struct.error("truncated")
            return end
        if vt == 8:
            if pos + 8 > len(buf):
                raise struct.error("truncated")
            n = struct.unpack_from("<Q", buf, pos)[0]
            end = pos + 8 + n
            if end > len(buf):
                raise struct.error("truncated")
            return end
        if vt == 9:
            if pos + 12 > len(buf):
                raise struct.error("truncated")
            et, cnt = struct.unpack_from("<IQ", buf, pos)
            pos += 12
            if et in _GGUF_FIXED_SZ:
                end = pos + _GGUF_FIXED_SZ[et] * cnt
                if end > len(buf):
                    raise struct.error("truncated")
                return end
            for _ in range(cnt):
                pos = _skip(buf, pos, et)
            return pos
        raise ValueError(f"unknown GGUF type {vt}")

    size = 8 << 20
    entries: list[tuple[str, bytes]] = []
    with path.open("rb") as fh:
        while True:
            fh.seek(0)
            buf = fh.read(size)
            try:
                if buf[:4] != GGUF_MAGIC:
                    raise ValueError(f"{path}: not a GGUF")
                ver, _, n_kv = struct.unpack_from("<IQQ", buf, 4)
                if ver != 3:
                    raise ValueError(f"GGUF v{ver}")
                pos = 24
                entries = []
                for _ in range(n_kv):
                    start = pos
                    klen = struct.unpack_from("<Q", buf, pos)[0]
                    kend = pos + 8 + klen
                    if kend + 4 > len(buf):
                        raise struct.error("truncated")
                    key = buf[pos + 8:kend].decode("utf-8", "replace")
                    vt = struct.unpack_from("<I", buf, kend)[0]
                    pos = _skip(buf, kend + 4, vt)
                    entries.append((key, buf[start:pos]))
                break
            except struct.error:
                if len(buf) < size:
                    raise
                size *= 4
    kept = [raw for k, raw in entries if not k.startswith("split.")]
    body = GGUF_MAGIC + struct.pack("<IQQ", 3, 0, len(kept)) + b"".join(kept)
    return body + b"\x00" * (-len(body) % GGUF_ALIGN)


# =============================================================================
# NUMPY QUANTIZATION & HC8 / MTP / DFLASH2 CODECS (imported lazily inside convert)
# =============================================================================

def _json_safe(v):
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, list):
        return [_json_safe(x) for x in v]
    return v


def _form_of(name: str) -> str | None:
    suf = name.split(".", 2)[2] if name.startswith("blk.") and name.count(".") >= 2 else name
    return QWEN4_FORM.get(suf)


def convert_ista_to_basalt(
    shard1: Path,
    shard2: Path,
    out_path: Path,
    *,
    name: str,
    basalt_root: Path,
    base_pack: Path | None = None,
    mmproj_path: Path | None = None,
    dflash2_dir: Path | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Convert an ISTA GSQ-RCO Qwen4 GGUF pair into a verified Basalt 0.7.3 `.basalt` pack."""
    import numpy as np

    tools_dir = basalt_root / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    from model_file import ModelFile, ModelWriter
    import tokenizer as basalt_tok

    def _emit(done: int, total: int, stage: str) -> None:
        if progress_cb:
            progress_cb(done, total, stage)

    def _check_cancel() -> None:
        if cancel_check and cancel_check():
            raise InterruptedError("Conversion cancelled")

    # ---- Numeric helpers ----
    def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
        return (u16.astype(np.uint32) << 16).view(np.float32)

    def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
        u = np.asarray(x, dtype=np.float32).view(np.uint32)
        # Round to nearest even (IEEE 754)
        lsb = (u >> 16) & np.uint32(1)
        return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype("<u2")

    def dequant_q8_0(raw: np.ndarray) -> np.ndarray:
        blocks = raw.reshape(-1, 34)
        d = blocks[:, :2].view(np.float16).astype(np.float32)
        qs = blocks[:, 2:].view(np.int8).astype(np.float32)
        return (d * qs).reshape(-1)

    def dequant_q4_k(raw: np.ndarray) -> np.ndarray:
        blocks = raw.reshape(-1, 144)
        nb = blocks.shape[0]
        d = blocks[:, :2].view(np.float16).astype(np.float32)
        dmin = blocks[:, 2:4].view(np.float16).astype(np.float32)
        sc_raw = blocks[:, 4:16].reshape(nb, 3, 4)
        d_s, m_s, md_s = np.split(sc_raw, 3, axis=-2)
        sc = np.concatenate([d_s & 0x3F, (md_s & 0x0F) | ((d_s >> 2) & 0x30)], axis=-1).reshape(nb, 8)
        mn = np.concatenate([m_s & 0x3F, (md_s >> 4) | ((m_s >> 2) & 0x30)], axis=-1).reshape(nb, 8)
        d_eff = (d * sc.astype(np.float32)).reshape(nb, 8, 1)
        dm_eff = (dmin * mn.astype(np.float32)).reshape(nb, 8, 1)
        qs = blocks[:, 16:].reshape(nb, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
        qs = (qs & np.uint8(0x0F)).reshape(nb, 8, 32).astype(np.float32)
        return (d_eff * qs - dm_eff).reshape(-1)

    def quant_q8_0(x: np.ndarray) -> bytes:
        b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
        nb = b.shape[0]
        if nb == 0:
            return b""
        out = np.empty((nb, 34), dtype=np.uint8)
        step = min(nb, 4096)
        zero, one, half, c127 = np.float32(0.0), np.float32(1.0), np.float32(0.5), np.float32(127.0)
        for i in range(0, nb, step):
            j = min(i + step, nb)
            bc = b[i:j]
            vc = np.abs(bc)
            d = vc.max(axis=1) / c127
            inv = np.where(d > zero, one / np.where(d > zero, d, one), zero).astype(np.float32)
            scaled = bc * inv[:, None]
            mag = np.floor(np.abs(scaled) + half)
            q = np.sign(scaled) * mag
            out[i:j, :2] = d.astype(np.float16).view(np.uint8).reshape(j - i, 2)
            out[i:j, 2:] = np.clip(q, -127.0, 127.0).astype(np.int8).view(np.uint8)
        return out.tobytes()

    q2_factors = np.linspace(0.5, 1.0, 17, dtype=np.float32)

    def quant_q2_0_blocks(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32).reshape(-1, 64)
        nb = arr.shape[0]
        if nb == 0:
            return np.empty((0, 18), dtype=np.uint8)
        out = np.empty((nb, 18), dtype=np.uint8)
        step = min(nb, 2048)
        zero, one, lo, hi = np.float32(0.0), np.float32(1.0), np.float32(-1.0), np.float32(2.0)
        for i in range(0, nb, step):
            j = min(i + step, nb)
            xc = arr[i:j]
            amax = np.abs(xc).max(axis=1, keepdims=True)
            best_err = np.full((j - i, 1), np.inf, dtype=np.float32)
            best_d = np.zeros_like(amax)
            for f in q2_factors:
                dc = amax * f
                inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
                bc = np.clip(np.rint(xc * inv), lo, hi)
                ec = np.square(bc * dc - xc).sum(axis=1, keepdims=True)
                better = ec < best_err
                np.copyto(best_err, ec, where=better)
                np.copyto(best_d, dc, where=better)
            d16 = best_d.astype(np.float16)
            dc = d16.astype(np.float32)
            inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
            bc = np.clip(np.rint(xc * inv), lo, hi) + one
            c = bc.astype(np.uint8).reshape(j - i, 16, 4)
            out[i:j, :2] = d16.view(np.uint8).reshape(j - i, 2)
            out[i:j, 2:] = c[:, :, 0] | (c[:, :, 1] << np.uint8(2)) | (c[:, :, 2] << np.uint8(4)) | (c[:, :, 3] << np.uint8(6))
        return out

    def mtp_q2_0_blob(gate_f: np.ndarray, up_f: np.ndarray, down_f: np.ndarray, h_dim: int, ff_dim: int) -> bytes:
        """Pack one MTP expert into Basalt's planar Q2_0 blob: interleaved gate/up + down codes, then fp16 scales."""
        g_b = quant_q2_0_blocks(gate_f).reshape(ff_dim, h_dim // 64, 18)
        u_b = quant_q2_0_blocks(up_f).reshape(ff_dim, h_dim // 64, 18)
        d_b = quant_q2_0_blocks(down_f).reshape(h_dim, ff_dim // 64, 18)
        inter = np.empty((2 * ff_dim, h_dim // 64, 18), dtype=np.uint8)
        inter[0::2] = g_b
        inter[1::2] = u_b
        return b"".join((
            inter[:, :, 2:].tobytes(),
            d_b[:, :, 2:].tobytes(),
            inter[:, :, :2].tobytes(),
            d_b[:, :, :2].tobytes(),
        ))

    def dequant_tensor(raw: np.ndarray, tname: str) -> np.ndarray:
        if tname == "F32":
            return raw.view("<f4")
        if tname == "F16":
            return raw.view("<f2").astype(np.float32)
        if tname == "BF16":
            return bf16_to_f32(raw.view("<u2"))
        if tname == "Q8_0":
            return dequant_q8_0(raw)
        if tname == "Q4_K":
            return dequant_q4_k(raw)
        raise ValueError(f"Unsupported dequant type in converter: {tname}")

    def hc8_quantize(w_u16: np.ndarray) -> bytes:
        rows, cols = w_u16.shape
        x = (w_u16.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols // 32, 32)
        amax = np.abs(x).max(axis=2)
        with np.errstate(over="ignore"):
            h = (amax / np.float32(127.0)).astype(np.float16)
        s = h.astype(np.float32)[:, :, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.clip(np.rint(x / s), np.float32(-127.0), np.float32(127.0))
        q = np.where(s > 0, v, np.float32(0.0)).astype(np.int8)
        srow = ((cols // 32) + 7) & ~7
        scales = np.zeros((rows, srow), dtype=np.uint16)
        scales[:, : cols // 32] = h.view(np.uint16)
        return q.tobytes() + scales.astype("<u2").tobytes()

    def hc8_table(copies: list[tuple[str, int, int, bytes]]) -> bytes:
        hdr_s = struct.Struct("<8sII")
        ent_s = struct.Struct("<128sIIIIQQ")
        at = ((hdr_s.size + len(copies) * ent_s.size + 255) // 256) * 256
        entries: list[bytes] = []
        blobs: list[tuple[int, bytes]] = []
        for cname, rows, cols, blob in copies:
            srow = ((cols // 32) + 7) & ~7
            entries.append(ent_s.pack(cname.encode("utf-8"), rows, cols, srow, 0, at, len(blob)))
            blobs.append((at, blob))
            at = ((at + len(blob) + 255) // 256) * 256
        out = bytearray(hdr_s.pack(b"BASALTH8", 1, len(copies)) + b"".join(entries))
        for off, blob in blobs:
            out += b"\x00" * (off - len(out))
            out += blob
        return bytes(out)

    # ---- Step 1: Parse GGUF shards ----
    _emit(0, 100, "Reading ISTA GGUF headers")
    s1 = GgufShard(shard1)
    s2 = GgufShard(shard2)
    shards = [s1, s2]
    mmaps: dict[Path, np.ndarray] = {}

    def raw_bytes(shard: GgufShard, t: GgufTensor) -> np.ndarray:
        if shard.path not in mmaps:
            mmaps[shard.path] = np.memmap(shard.path, dtype=np.uint8, mode="r")
        a = shard.data_start + t.offset
        return mmaps[shard.path][a:a + t.expected_bytes()]

    kv: dict = {}
    for sh in shards:
        for k, v in sh.metadata.items():
            kv.setdefault(k, _json_safe(v))
    if kv.get("general.architecture") != "qwen4exp":
        raise ValueError(f"{shard1.name}: expected qwen4exp architecture, got {kv.get('general.architecture')!r}")

    # Collect raw tensor table, separating blk.40 (nextn MTP) from main layers
    where_all: dict[str, tuple[GgufShard, GgufTensor]] = {}
    for sh in shards:
        for t in sh.tensors:
            where_all[t.name] = (sh, t)

    nextn_k = int(kv.get("qwen4exp.nextn_predict_layers") or 0)
    n_blocks_raw = int(kv.get("qwen4exp.block_count") or 0)
    mtp_block_ids = set(range(n_blocks_raw - nextn_k, n_blocks_raw)) if nextn_k > 0 else set()
    mtp_tensors: dict[str, tuple[GgufShard, GgufTensor]] = {}
    where: dict[str, tuple[GgufShard, GgufTensor]] = {}
    for tname, pair in where_all.items():
        m = re.match(r"^blk\.(\d+)\.", tname)
        if m and int(m.group(1)) in mtp_block_ids:
            mtp_tensors[tname] = pair
        else:
            where[tname] = pair

    # Trim per-layer metadata from 41 -> 40 blocks
    if nextn_k > 0:
        kv.pop("qwen4exp.nextn_predict_layers", None)
        kv["qwen4exp.block_count"] = n_blocks_raw - nextn_k
        for k in list(kv.keys()):
            if k.startswith("qwen4exp.") and isinstance(kv[k], list) and len(kv[k]) == n_blocks_raw:
                kv[k] = kv[k][: n_blocks_raw - nextn_k]

    # Split llama.cpp merged projections into separate views
    S_sz = int(kv.get("qwen4exp.ssm.state_size", 128))
    k_heads = int(kv.get("qwen4exp.ssm.group_count", 16))
    v_heads = int(kv.get("qwen4exp.ssm.time_step_rank", 32))
    lowrank = int(kv.get("qwen4exp.hyper_connection.low_rank", 256))
    hc_cnt = int(kv.get("qwen4exp.hyper_connection.count", 4))
    halves = {
        "attn_qkv_gate": (("attn_qkv", 2 * k_heads * S_sz + v_heads * S_sz), ("attn_gate", v_heads * S_sz)),
        "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
        "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc_cnt)),
        "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc_cnt)),
    }
    split_where: dict[str, tuple[GgufShard, GgufTensor]] = {}
    for tname, (sh, t) in where.items():
        mm = MERGED_RE.match(tname)
        if not mm:
            split_where[tname] = (sh, t)
            continue
        parts = halves[mm.group(2)]
        rows = int(t.shape[1])
        row_bytes = t.expected_bytes() // rows
        at = 0
        for part, cnt in parts:
            pname = f"{mm.group(1)}{part}.weight"
            split_where[pname] = (
                sh,
                dataclasses.replace(t, name=pname, shape=[t.shape[0], cnt], offset=t.offset + at * row_bytes),
            )
            at += cnt
    where = split_where

    # Inspect optional base_pack (for grafting dflash2 / mtp / vision byte-for-byte)
    base_mf: ModelFile | None = None
    base_meta: dict = {}
    base_has_mtp = False
    base_has_dflash2 = False
    base_has_vision = False
    if base_pack is not None and base_pack.is_file():
        base_mf = ModelFile(str(base_pack))
        base_meta = json.loads(base_mf.read("meta"))
        bsecs = set(base_mf.names())
        # Only graft MTP from base if base is NOT a --one-copy hc_fp8-only pack lacking mtp hc matrices
        base_has_dflash2 = "dflash2" in bsecs and bool(base_meta.get("dflash2"))
        base_has_vision = "vision/mmproj" in bsecs
        if {"mtp/dense", "mtp/dense.index", "mtp/experts"}.issubset(bsecs):
            mtp_idx_txt = base_mf.read("mtp/dense.index").decode("utf-8", errors="ignore")
            base_has_mtp = "attn_hyper_connection.input_mix_weight_down.weight" in mtp_idx_txt

    # Compute total estimated output bytes for smooth progress reporting
    total_est = shard1.stat().st_size + shard2.stat().st_size
    if mmproj_path and mmproj_path.is_file() and not base_has_vision:
        total_est += mmproj_path.stat().st_size
    if base_has_dflash2:
        total_est += 550 * 1024 * 1024
    done_bytes = 0

    def _adv(n: int, stage: str) -> None:
        nonlocal done_bytes
        done_bytes += n
        _emit(min(done_bytes, total_est), total_est, stage)

    # ---- Step 2: Prepare output staged `.part` file ----
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_name(out_path.name + ".part")
    part_path.unlink(missing_ok=True)
    w = ModelWriter(str(part_path))
    ok = False
    try:
        # 2a. Tokenizer sections (extracted directly from already-parsed shard1 metadata!)
        _check_cancel()
        with tempfile.TemporaryDirectory() as ttmp:
            basalt_tok.extract_metadata(s1.metadata, Path(ttmp))
            for tp in sorted((Path(ttmp) / "tokenizer").iterdir()):
                if tp.is_file():
                    w.add_file(f"tokenizer/{tp.name}", str(tp))
        _emit(min(done_bytes, total_est), total_est, "Packing dense weights")

        # 2b. Convert the 20 BF16 attn_k / attn_v projections to Q8_0 (native_mmvq_supported)
        q8_overrides: dict[str, bytes] = {}
        for tname, (sh, t) in where.items():
            if NATIVE_PROJECTION_RE.match(tname) and t.type_name in FLOAT_TYPES:
                arr = dequant_tensor(raw_bytes(sh, t), t.type_name)
                q8_overrides[tname] = quant_q8_0(arr)

        # 2c. Write `dense` pool & `dense.index` (and capture BF16 hyper-connection matrices for hc8)
        dense_rows: list[list[str]] = []
        hc_main_u16: dict[str, tuple[int, int, np.ndarray]] = {}
        conv_records: list[dict] = []

        def _dense_chunks():
            at = 0
            for tname, (sh, t) in where.items():
                if EXPERT_RE.match(tname) or tname == "per_layer_token_embd.weight":
                    continue
                ne0 = int(t.shape[0])
                ne1 = math.prod(int(d) for d in t.shape[1:]) if len(t.shape) > 1 else 0
                form = _form_of(tname)
                # Quantized projections (and our 20 Q8_0-converted attn_k/v) are served natively from `gguf`
                is_native = (tname in q8_overrides) or (t.type_name not in FLOAT_TYPES and form is None)
                if is_native:
                    dense_rows.append([tname, "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)
                    continue
                raw = raw_bytes(sh, t)
                if form is None or form == t.type_name:
                    kind = DENSE_KIND[t.type_name]
                    data = raw.tobytes()
                elif form == "BF16":
                    vals = dequant_tensor(raw, t.type_name)
                    u16 = f32_to_bf16_u16(vals)
                    data = u16.tobytes()
                    kind = "4"
                    conv_records.append({"name": tname, "src_type": t.type_name, "dst_type": "BF16"})
                elif form == "F16":
                    vals = dequant_tensor(raw, t.type_name)
                    data = vals.astype("<f2").tobytes()
                    kind = "5"
                    conv_records.append({"name": tname, "src_type": t.type_name, "dst_type": "F16"})
                else:  # F32
                    vals = dequant_tensor(raw, t.type_name)
                    data = vals.astype("<f4").tobytes()
                    kind = "2"
                    conv_records.append({"name": tname, "src_type": t.type_name, "dst_type": "F32"})

                # Capture BF16 hyper-connection matrices in memory for `hc8`
                if kind == "4" and (".hc_" in tname or tname in ("output_hc_down.weight", "output_hc_up.weight")):
                    hc_main_u16[tname] = (ne1, ne0, np.frombuffer(data, dtype="<u2").reshape(ne1, ne0).copy())

                dense_rows.append([tname, "0", kind, str(at), str(len(data)), "0", str(len(data)), str(ne0), str(ne1),
                                   "0", "0", "1"] + ["0"] * 7)
                pad = -len(data) % DENSE_ALIGN
                yield data + (b"\x00" * pad if pad else b"")
                at += len(data) + pad
                _adv(len(data), "Packing dense weights")

        _check_cancel()
        w.add_chunks("dense", _dense_chunks())
        dst_at = 0
        for row in dense_rows:
            row[5] = str(dst_at)
            dst_at += ((int(row[6]) + DENSE_ALIGN - 1) // DENSE_ALIGN) * DENSE_ALIGN
        idx_lines = ["# dense index v3\n", f"# align {DENSE_ALIGN} pool {dst_at} tensors {len(dense_rows)}\n"]
        idx_lines.extend(" ".join(r) + "\n" for r in dense_rows)
        w.add_bytes("dense.index", "".join(idx_lines).encode("utf-8"))

        # 2d. Write `experts` + `experts.layout` (100% bit-identical ISTA GSQ-RCO blobs!)
        _check_cancel()
        n_layers = int(kv["qwen4exp.block_count"])
        n_expert = int(kv["qwen4exp.expert_count"])
        exp_layout: list[tuple[int, int, int, int, int, list[str], int]] = []
        exp_off = 0
        for layer in range(n_layers):
            names = [f"blk.{layer}.ffn_{r}_exps.weight" for r in ("gate", "up", "down")]
            ts = [where[n][1] for n in names]
            per = [t.expected_bytes() // n_expert for t in ts]
            blob = sum(per)
            exp_layout.append((layer, ts[0].type_id, ts[2].type_id, exp_off, blob, names, ts[1].type_id))
            exp_off += blob * n_expert

        def _expert_chunks():
            group = 32
            for layer, _, _, _, _, names, _ in exp_layout:
                _check_cancel()
                arrays = [raw_bytes(*where[n]).reshape(n_expert, -1) for n in names]
                for s in range(0, n_expert, group):
                    chunk = np.concatenate([a[s:s + group] for a in arrays], axis=1).tobytes()
                    _adv(len(chunk), f"Packing ISTA experts (layer {layer + 1}/{n_layers})")
                    yield chunk

        w.add_chunks("experts", _expert_chunks())
        mixed = any(gt != ut for _, gt, _, _, _, _, ut in exp_layout)
        if not mixed:
            el_txt = f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {exp_off})\n" + "".join(
                f"{l} {gt} {dt} {off} {blob}\n" for l, gt, dt, off, blob, _, _ in exp_layout
            )
        else:
            el_txt = f"# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert {n_expert}, total {exp_off})\n" + "".join(
                f"{l} {gt} {dt} {off} {blob} {ut}\n" for l, gt, dt, off, blob, _, ut in exp_layout
            )
        w.add_bytes("experts.layout", el_txt.encode("utf-8"))

        # 2e. Write `gguf` section (all non-expert tensors including Q8_0 PLE & our 20 Q8_0 attn_k/v)
        _check_cancel()
        shard_order = {shard1: 0, shard2: 1}
        gguf_list: list[tuple[str, GgufShard, GgufTensor]] = [
            (tname, sh, t) for tname, (sh, t) in where.items() if not EXPERT_RE.match(tname)
        ]
        gguf_list.sort(key=lambda item: (shard_order[item[1].path], item[2].offset))
        parts = []
        for tname, sh, t in gguf_list:
            if tname in q8_overrides:
                parts.append(q8_overrides[tname])
            else:
                parts.append((str(sh.path), sh.data_start + t.offset, t.expected_bytes()))
        _emit(min(done_bytes, total_est), total_est, "Copying Q8_0 PLE & dense tensors")
        offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
        tensor_meta: dict[str, dict] = {}
        for (tname, sh, t), off in zip(gguf_list, offs):
            if tname in q8_overrides:
                nb = len(q8_overrides[tname])
                tensor_meta[tname] = {"type": "Q8_0", "type_id": 8, "shape": [int(d) for d in t.shape], "bytes": nb, "offset": off}
                conv_records.append({"name": tname, "src_type": t.type_name, "dst_type": "Q8_0"})
            else:
                nb = t.expected_bytes()
                tensor_meta[tname] = {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape], "bytes": nb, "offset": off}
            _adv(nb, "Copying Q8_0 PLE & dense tensors")

        # 2f. Vision, DFlash-2, and Dec-7 MTP sections
        _check_cancel()
        hc_mtp_u16: list[tuple[str, int, int, np.ndarray]] = []
        meta_mtp: dict | None = None
        meta_dflash2: dict | None = None
        meta_vision: dict | None = None
        copied_sections: list[str] = []

        if base_mf is not None:
            _emit(min(done_bytes, total_est), total_est, "Grafting drafters & vision from base Basalt pack")
            for sec in base_mf.names():
                if sec == "vision/text_vocab":
                    continue
                take = (
                    (sec == "dflash2" and base_has_dflash2)
                    or (sec.startswith("vision/") and base_has_vision)
                    or (sec.startswith("mtp/") and (base_has_mtp or sec == "mtp/draft_vocab"))
                )
                if take:
                    soff, ssz = base_mf.section(sec)
                    w.add_file(sec, str(base_pack), soff, ssz)
                    copied_sections.append(sec)
            if base_has_vision:
                w.add_bytes("vision/text_vocab", _vocab_only_gguf(shard1))
                meta_vision = base_meta.get("vision")
            if base_has_dflash2:
                meta_dflash2 = base_meta.get("dflash2")
            if base_has_mtp:
                meta_mtp = base_meta.get("mtp")
                # Read MTP hyper-connection matrices from base_mf for `hc8`
                mtp_idx_text = base_mf.read("mtp/dense.index").decode("utf-8")
                mtp_off, _ = base_mf.section("mtp/dense")
                with base_pack.open("rb") as bfh:
                    for line in mtp_idx_text.splitlines():
                        f = line.split()
                        if len(f) == 6 and f[1] == "bf16" and "hyper_connection" in f[0]:
                            bfh.seek(mtp_off + int(f[4]))
                            rows, cols = int(f[2]), int(f[3])
                            u16 = np.frombuffer(bfh.read(int(f[5])), dtype="<u2").reshape(rows, cols).copy()
                            hc_mtp_u16.append((f"mtp.{f[0]}", rows, cols, u16))

        # Standalone Vision from mmproj GGUF if not grafted from base
        if not base_has_vision and mmproj_path is not None and mmproj_path.is_file():
            _emit(min(done_bytes, total_est), total_est, "Packing vision projector")
            w.add_file("vision/mmproj", str(mmproj_path))
            w.add_bytes("vision/text_vocab", _vocab_only_gguf(shard1))
            meta_vision = {
                "mmproj": "vision/mmproj",
                "mmproj_bytes": mmproj_path.stat().st_size,
                "extra": ["vision/text_vocab"],
                "from": mmproj_path.name,
            }

        # Standalone Dec-7 MTP extracted directly from blk.40 of the ISTA GGUF when not grafted!
        if not base_has_mtp and mtp_tensors:
            _check_cancel()
            _emit(min(done_bytes, total_est), total_est, "Extracting Dec-7 MTP drafter from blk.40")
            mtp_blk = min(mtp_block_ids)

            def _m_arr(suffix: str) -> np.ndarray:
                sh, t = mtp_tensors[f"blk.{mtp_blk}.{suffix}"]
                vals = dequant_tensor(raw_bytes(sh, t), t.type_name)
                if len(t.shape) == 2:
                    return vals.reshape(int(t.shape[1]), int(t.shape[0]))
                return vals.reshape(-1)

            eh = _m_arr("nextn.eh_proj.weight")  # (2048, 4096)
            hc_a_di = _m_arr("hc_attn_down_inject.weight")  # (260, 8192)
            hc_f_di = _m_arr("hc_ffn_down_inject.weight")   # (260, 8192)
            idx_qk = np.vstack([_m_arr("indexer.q_proj.weight"), _m_arr("indexer.k_proj.weight")])  # (640, 2048)

            mtp_spec: list[tuple[str, str, np.ndarray]] = [
                ("fc_embedding.weight", "q8_0", eh[:, :2048]),
                ("fc_hidden.weight", "q8_0", eh[:, 2048:]),
                ("hyper_connection_mixer.hc_norm.weight", "f32", _m_arr("nextn.hc_head_norm.weight")),
                ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", _m_arr("nextn.hc_head_down.weight")),
                ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", _m_arr("nextn.hc_head_up.weight")),
                ("attn_hyper_connection.block_inject_weight.weight", "bf16", hc_a_di[256:260]),
                ("attn_hyper_connection.hc_norm.weight", "f32", _m_arr("hc_attn_norm.weight")),
                ("attn_hyper_connection.input_mix_weight_down.weight", "bf16", hc_a_di[:256]),
                ("attn_hyper_connection.input_mix_weight_up.weight", "bf16", _m_arr("hc_attn_up.weight")),
                ("mlp.gate.weight", "bf16", _m_arr("ffn_gate_inp.weight")),
                ("mlp.shared_expert.down_proj.weight", "q8_0", _m_arr("ffn_down_shexp.weight")),
                ("mlp.shared_expert.gate_proj.weight", "q8_0", _m_arr("ffn_gate_shexp.weight")),
                ("mlp.shared_expert.up_proj.weight", "q8_0", _m_arr("ffn_up_shexp.weight")),
                ("mlp.shared_expert_gate.weight", "bf16", _m_arr("ffn_gate_inp_shexp.weight").reshape(1, -1)),
                ("mlp_hyper_connection.block_inject_weight.weight", "bf16", hc_f_di[256:260]),
                ("mlp_hyper_connection.hc_norm.weight", "f32", _m_arr("hc_ffn_norm.weight")),
                ("mlp_hyper_connection.input_mix_weight_down.weight", "bf16", hc_f_di[:256]),
                ("mlp_hyper_connection.input_mix_weight_up.weight", "bf16", _m_arr("hc_ffn_up.weight")),
                ("self_attn.indexer.index_qk_proj.weight", "q8_0", idx_qk),
                ("self_attn.indexer.k_layernorm.weight", "f32", _m_arr("indexer.k_norm.weight")),
                ("self_attn.indexer.q_layernorm.weight", "f32", _m_arr("indexer.q_norm.weight")),
                ("self_attn.k_norm.weight", "f32", _m_arr("attn_k_norm.weight")),
                ("self_attn.k_proj.weight", "q8_0", _m_arr("attn_k.weight")),
                ("self_attn.o_proj.weight", "q8_0", _m_arr("attn_output.weight")),
                ("self_attn.q_norm.weight", "f32", _m_arr("attn_q_norm.weight")),
                ("self_attn.q_proj.weight", "q8_0", _m_arr("attn_q.weight")),
                ("self_attn.v_proj.weight", "q8_0", _m_arr("attn_v.weight")),
                ("pre_fc_norm_embedding.weight", "f32", _m_arr("nextn.enorm.weight")),
                ("pre_fc_norm_hidden.weight", "f32", _m_arr("nextn.hnorm.weight")),
            ]
            mtp_buf = bytearray()
            mtp_idx_lines: list[str] = []
            for mname, mkind, marr in mtp_spec:
                if marr.ndim == 1:
                    rows, cols = 1, int(marr.size)
                else:
                    rows, cols = int(marr.shape[0]), int(marr.shape[1])
                if mkind == "q8_0":
                    blob = quant_q8_0(marr)
                elif mkind == "bf16":
                    u16 = f32_to_bf16_u16(marr).reshape(rows, cols)
                    blob = u16.tobytes()
                    if "hyper_connection" in mname:
                        hc_mtp_u16.append((f"mtp.{mname}", rows, cols, u16))
                else:
                    blob = np.asarray(marr, dtype="<f4").tobytes()
                off = len(mtp_buf)
                mtp_idx_lines.append(f"{mname} {mkind} {rows} {cols} {off} {len(blob)}\n")
                mtp_buf += blob
                pad = -len(blob) % 256
                if pad:
                    mtp_buf += b"\x00" * pad
            w.add_bytes("mtp/dense", bytes(mtp_buf))
            w.add_bytes("mtp/dense.index", "".join(mtp_idx_lines).encode("utf-8"))

            # Quantize the 256 blk.40 MTP experts (Q4_K -> Basalt planar Q2_0 blobs)
            def _mtp_exp_chunks():
                sh_g, tg = mtp_tensors[f"blk.{mtp_blk}.ffn_gate_exps.weight"]
                sh_u, tu = mtp_tensors[f"blk.{mtp_blk}.ffn_up_exps.weight"]
                sh_d, td = mtp_tensors[f"blk.{mtp_blk}.ffn_down_exps.weight"]
                h_dim, ff_dim = int(tg.shape[0]), int(tg.shape[1])
                g_all = raw_bytes(sh_g, tg).reshape(n_expert, -1)
                u_all = raw_bytes(sh_u, tu).reshape(n_expert, -1)
                d_all = raw_bytes(sh_d, td).reshape(n_expert, -1)
                for e in range(n_expert):
                    _check_cancel()
                    g_f = dequant_tensor(g_all[e], tg.type_name)
                    u_f = dequant_tensor(u_all[e], tu.type_name)
                    d_f = dequant_tensor(d_all[e], td.type_name)
                    yield mtp_q2_0_blob(g_f, u_f, d_f, h_dim, ff_dim)
                    if (e + 1) % 32 == 0:
                        _emit(min(done_bytes, total_est), total_est, f"Quantizing Dec-7 MTP experts ({e + 1}/{n_expert})")

            w.add_chunks("mtp/experts", _mtp_exp_chunks())
            dv_file = basalt_root / "data/draft-vocab/qwen4-mtp.txt"
            has_dv = "mtp/draft_vocab" in copied_sections
            if not has_dv and dv_file.is_file():
                ids = [int(tok) for ln in dv_file.read_text(encoding="utf-8").splitlines()
                       if ln.strip() and not ln.lstrip().startswith("#") for tok in ln.split()]
                w.add_bytes("mtp/draft_vocab", np.array(ids, dtype="<i4").tobytes())
                has_dv = True
            meta_mtp = {"expert_format": "q2_0", "draft_vocab": has_dv, "dense": {"tuning": None}, "from": f"{shard1.name} blk.{mtp_blk}"}

        # Standalone DFlash-2 attachment if dflash2_dir is provided and not grafted from base
        if not base_has_dflash2 and dflash2_dir is not None and (dflash2_dir / "model.safetensors").is_file():
            _check_cancel()
            _emit(min(done_bytes, total_est), total_est, "Packing DFlash-2 drafter")
            df_cfg = json.loads((dflash2_dir / "config.json").read_text(encoding="utf-8"))
            st_path = dflash2_dir / "model.safetensors"
            with st_path.open("rb") as sfh:
                hlen = struct.unpack("<Q", sfh.read(8))[0]
                st_hdr = json.loads(sfh.read(hlen).decode("utf-8"))
                st_data_off = 8 + hlen
            dc = df_cfg.get("dflash_config") or {}
            q8_sufs = ("fc.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                       "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")
            df_buf = bytearray()
            df_tensors: dict[str, dict] = {}
            st_mm = np.memmap(st_path, dtype=np.uint8, mode="r")
            for k in sorted(st_hdr):
                if k == "__metadata__":
                    continue
                info = st_hdr[k]
                a, b = info["data_offsets"]
                shape = list(info["shape"])
                raw_u16 = np.asarray(st_mm[st_data_off + a: st_data_off + b]).view("<u2")
                if len(shape) == 2 and k.endswith(q8_sufs) and shape[1] % 32 == 0:
                    blob = quant_q8_0(bf16_to_f32(raw_u16).reshape(shape))
                    kind = "Q8_0"
                else:
                    blob = raw_u16.tobytes()
                    kind = "BF16"
                pad = -len(df_buf) % 256
                if pad:
                    df_buf += b"\x00" * pad
                off = len(df_buf)
                df_buf += blob
                df_tensors[k] = {"type": kind, "shape": shape, "offset": off, "bytes": len(blob)}
            w.add_bytes("dflash2", bytes(df_buf))
            if "mtp/draft_vocab" not in copied_sections and not (not base_has_mtp and mtp_tensors):
                dv_file = basalt_root / "data/draft-vocab/qwen4-mtp.txt"
                if dv_file.is_file():
                    ids = [int(tok) for ln in dv_file.read_text(encoding="utf-8").splitlines()
                           if ln.strip() and not ln.lstrip().startswith("#") for tok in ln.split()]
                    w.add_bytes("mtp/draft_vocab", np.array(ids, dtype="<i4").tobytes())
            rope = df_cfg.get("rope_scaling") or df_cfg.get("rope_parameters") or {}
            meta_dflash2 = {
                "format": 1, "section": "dflash2", "bytes": len(df_buf),
                "layers": int(df_cfg["num_hidden_layers"]),
                "heads": int(df_cfg["num_attention_heads"]),
                "kv_heads": int(df_cfg["num_key_value_heads"]),
                "head_dim": int(df_cfg["head_dim"]),
                "ff": int(df_cfg["intermediate_size"]),
                "eps": float(df_cfg["rms_norm_eps"]),
                "rope_theta": float(df_cfg.get("rope_theta") or rope.get("rope_theta") or 1e7),
                "block": int(df_cfg.get("block_size") or dc.get("block_size") or 8),
                "mask_token_id": int(dc["mask_token_id"]),
                "target_layers": list(dc["target_layer_ids"]),
                "window": int(dc.get("sliding_window") or df_cfg.get("sliding_window") or 0),
                "causal": bool(dc.get("is_causal", True)),
                "conv_group": int(dc.get("conv_group_size") or 1),
                "rank": int(dc.get("candidate_selector_rank") or 128),
                "top_k": int(dc.get("candidate_selector_top_k") or 16),
                "tensors": df_tensors,
            }

        # 2g. Write `hc8` (8-bit hyper-connection copies for all main layers + MTP!)
        _check_cancel()
        _emit(min(done_bytes, total_est), total_est, "Quantizing hyper-connections (hc8)")
        hc_copies: list[tuple[str, int, int, bytes]] = []
        main_hc_names = [
            f"blk.{l}.hc_{p}_{k}.weight"
            for l in range(n_layers) for p in ("attn", "ffn") for k in ("down", "up", "inject")
        ] + ["output_hc_down.weight", "output_hc_up.weight"]
        for cname in main_hc_names:
            if cname in hc_main_u16:
                rows, cols, u16 = hc_main_u16[cname]
                hc_copies.append((cname, rows, cols, hc8_quantize(u16)))
        for cname, rows, cols, u16 in hc_mtp_u16:
            hc_copies.append((cname, rows, cols, hc8_quantize(u16)))
        w.add_bytes("hc8", hc8_table(hc_copies))

        # 2h. Write `meta` JSON and close container
        meta: dict = {
            "format": "basalt",
            "version": BASALT_VERSION,
            "name": name,
            "converter": "ai-station-basalt-ista",
            "gguf_kv": kv,
            "tensors": tensor_meta,
            "conversions": {"tensors": conv_records},
            "sources": [{"file": shard1.name, "bytes": shard1.stat().st_size},
                        {"file": shard2.name, "bytes": shard2.stat().st_size}],
            "license": {"name": "Apache License 2.0", "text": "Apache-2.0 (Qwen/Qwen4-35B-A3B)"},
        }
        if meta_mtp is not None:
            meta["mtp"] = meta_mtp
        if meta_dflash2 is not None:
            meta["dflash2"] = meta_dflash2
        if meta_vision is not None:
            meta["vision"] = meta_vision
        if base_pack is not None and copied_sections:
            meta["sections_from"] = {"file": base_pack.name, "sections": copied_sections}

        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        # Release memmaps before rename / cleanup on Windows
        mmaps.clear()
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            part_path.unlink(missing_ok=True)

    os.replace(part_path, out_path)
    _emit(total_est, total_est, "Ready")
    return out_path


def convert_via_basalt_python(
    py_exe: Path,
    vendor_dir: Path | None,
    basalt_root: Path,
    shard1: Path,
    shard2: Path,
    out_path: Path,
    *,
    name: str,
    script_path: Path | None = None,
    base_pack: Path | None = None,
    mmproj_path: Path | None = None,
    dflash2_dir: Path | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Invoke this module under Basalt's Python 3.14 + vendor/ numpy with streaming progress & cancel support."""
    script = (script_path or Path(__file__)).resolve()
    cmd = [
        str(py_exe), "-I", "-B", "-u", str(script),
        "--shard1", str(shard1),
        "--shard2", str(shard2),
        "--out", str(out_path),
        "--name", name,
        "--basalt-root", str(basalt_root),
    ]
    if vendor_dir is not None and vendor_dir.is_dir():
        cmd.extend(["--vendor-dir", str(vendor_dir)])
    if base_pack is not None and base_pack.is_file():
        cmd.extend(["--base-pack", str(base_pack)])
    if mmproj_path is not None and mmproj_path.is_file():
        cmd.extend(["--mmproj", str(mmproj_path)])
    if dflash2_dir is not None and dflash2_dir.is_dir():
        cmd.extend(["--dflash2-dir", str(dflash2_dir)])

    creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creation,
    )
    last_lines: list[str] = []
    last_stage = ""
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                raise InterruptedError("Conversion cancelled")
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("{") and line.endswith("}"):
                try:
                    ev = json.loads(line)
                    if "done" in ev and "total" in ev:
                        if progress_cb:
                            progress_cb(int(ev["done"]), max(1, int(ev["total"])))
                        st = str(ev.get("stage") or "")
                        if st and st != last_stage:
                            last_stage = st
                            if log_cb:
                                log_cb(f"[basalt-convert] {st}")
                        continue
                except ValueError:
                    pass
            last_lines.append(line)
            if len(last_lines) > 20:
                last_lines.pop(0)
            if log_cb:
                log_cb(f"[basalt-convert] {line}")
        rc = proc.wait()
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Conversion cancelled")
        if rc != 0 or not verify_pack_header(out_path):
            tail = " | ".join(last_lines[-5:]) if last_lines else f"exit code {rc}"
            raise RuntimeError(f"ISTA -> Basalt pack conversion failed: {tail}")
        return out_path
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert ISTA GSQ-RCO Qwen4 GGUF to native Basalt 0.7.3 pack")
    ap.add_argument("--shard1", required=True)
    ap.add_argument("--shard2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--basalt-root", required=True)
    ap.add_argument("--vendor-dir", default="")
    ap.add_argument("--base-pack", default="")
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--dflash2-dir", default="")
    args = ap.parse_args(argv)

    if args.vendor_dir and os.path.isdir(args.vendor_dir):
        sys.path.insert(0, args.vendor_dir)

    last_emit = [0.0]

    def _prog(done: int, total: int, stage: str) -> None:
        now = time.monotonic()
        if done >= total or now - last_emit[0] >= 0.25:
            last_emit[0] = now
            print(json.dumps({"done": done, "total": total, "stage": stage}), flush=True)

    convert_ista_to_basalt(
        Path(args.shard1),
        Path(args.shard2),
        Path(args.out),
        name=args.name,
        basalt_root=Path(args.basalt_root),
        base_pack=Path(args.base_pack) if args.base_pack else None,
        mmproj_path=Path(args.mmproj) if args.mmproj else None,
        dflash2_dir=Path(args.dflash2_dir) if args.dflash2_dir else None,
        progress_cb=_prog,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
