"""Convert a compressed-tensors NVFP4 GLM-5.3-Flash / GLM-Steam-320B-A18B checkpoint
(e.g. cgg507/GLM-Steam-320B-A18B-v2a-NVFP4) directly into a standalone `.basalt` v2 pack.

Every weight — dense projections, norms, KDA/MLA/mHC parameters, embeddings, routed NVFP4
experts, MTP layer 45, and tokenizer/chat template — comes 100% from the target checkpoint
(no stock GLM-5.3-Flash base pack needed).

Usage:
    python convert_glm5next_nvfp4.py \\
        --checkpoint E:\\AI\\llm\\TheDrummer\\GLM-Steam-320B-A18B-v2-NVFP4-src \\
        --out E:\\AI\\llm\\TheDrummer\\GLM-Steam-320B-A18B-v2-NVFP4.basalt \\
        [--name "GLM-Steam-320B-A18B-v2 NVFP4"] [--workers 16] [--force]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import struct
import sys
import tempfile
import time
from typing import Iterator

import numpy as np

# ------------------------------------------------------------------ locate Basalt helper modules
def _bootstrap_basalt_paths() -> None:
    """Ensure Basalt's model_file.py and tokenizer.py are importable."""
    candidates = [
        pathlib.Path(r"E:\AIStation\engine\basalt-0.7.3\tools"),
        pathlib.Path(__file__).resolve().parent,
    ]
    for p in candidates:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


_bootstrap_basalt_paths()
from model_file import ModelFile, ModelWriter, SECTION_ALIGN, Stream  # noqa: E402

ALIGN = 32
GGML_F32 = 0
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_NVFP4 = 40

TYPE_NAME = {
    GGML_F32: "F32",
    GGML_Q8_0: "Q8_0",
    GGML_Q4_K: "Q4_K",
    GGML_Q5_K: "Q5_K",
    GGML_Q6_K: "Q6_K",
    GGML_NVFP4: "NVFP4",
}
TYPE_BLOCK_ELEMS = {
    GGML_F32: 1,
    GGML_Q8_0: 32,
    GGML_Q4_K: 256,
    GGML_Q5_K: 256,
    GGML_Q6_K: 256,
}
ROLES = ("gate_proj", "up_proj", "down_proj")
EXPERTS_PER_JOB = 16

UNUSED, NORMAL, CONTROL, USER_DEFINED = 5, 1, 3, 4

MIT_LICENSE = """MIT License

Copyright (c) 2026 Z.AI Co., Ltd

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


# ------------------------------------------------------------------ numeric codecs (standalone, bit-exact to Basalt)
def _build_fp8_e4m3_table() -> np.ndarray:
    b = np.arange(256, dtype=np.int32)
    sign = np.where(b >> 7, -1.0, 1.0)
    e = (b >> 3) & 15
    m = b & 7
    v = np.where(e == 0, sign * (m / 8.0) * (2.0 ** -6), sign * (1.0 + m / 8.0) * (2.0 ** (e - 7)))
    v[0x7F] = np.nan
    v[0xFF] = np.nan
    return v.astype(np.float32)


E4M3_LUT = _build_fp8_e4m3_table()
E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def f16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)


def f32_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()


def q8_0_quantize(x: np.ndarray) -> bytes:
    """GGML reference Q8_0 rounding: blocks of 32 along innermost axis, fp16 d = amax / 127."""
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 34), dtype=np.uint8)
    step = min(nb, 8192)
    v = np.empty((step, 32), dtype=np.float32)
    a = np.empty((step, 32), dtype=np.float32)
    zero, one, half, c127 = np.float32(0.0), np.float32(1.0), np.float32(0.5), np.float32(127.0)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        bc, vc, ac = b[i:j], v[:n], a[:n]
        np.abs(bc, out=vc)
        d = vc.max(axis=1) / c127
        inv = np.where(d > zero, one / np.where(d > zero, d, one), zero).astype(np.float32)
        np.multiply(bc, inv[:, None], out=vc)
        np.abs(vc, out=ac)
        np.add(ac, half, out=ac)
        np.floor(ac, out=ac)
        np.sign(vc, out=vc)
        np.multiply(vc, ac, out=vc)
        out[i:j, :2] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
        out[i:j, 2:] = vc.astype(np.int8).view(np.uint8)
    return out.tobytes()


def _pack_scales_k4(sc: np.ndarray, mn: np.ndarray) -> np.ndarray:
    """Pack eight 6-bit scales and eight 6-bit mins into 12 bytes (inverse of get_scale_min_k4)."""
    nb = sc.shape[0]
    out = np.empty((nb, 12), dtype=np.uint8)
    out[:, 0:4] = (sc[:, 0:4] & 63) | ((sc[:, 4:8] >> 4) << 6)
    out[:, 4:8] = (mn[:, 0:4] & 63) | ((mn[:, 4:8] >> 4) << 6)
    out[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    return out


def _quantize_k4_k5_subblocks(sub: np.ndarray, nmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize (n, 8, 32) float32 sub-blocks into (d_f16, dmin_f16, sc_u8, mn_u8, u_u8[n, 8, 32])."""
    n = sub.shape[0]
    xmin = np.minimum(sub.min(axis=2), np.float32(0.0))
    xmax = np.maximum(sub.max(axis=2), np.float32(0.0))
    bmin = -xmin
    scale = (xmax - xmin) / np.float32(nmax)

    # Compute initial minmax error, then 2 vectorized least-squares refinement steps (matching ggml make_qkx2_quants)
    inv0 = np.where(scale > 0.0, np.float32(1.0) / np.where(scale > 0.0, scale, np.float32(1.0)), np.float32(0.0))
    q_cur = np.clip(np.rint((sub + bmin[:, :, None]) * inv0[:, :, None]), 0.0, float(nmax))
    best_err = np.sum((sub - (scale[:, :, None] * q_cur - bmin[:, :, None])) ** 2, axis=2)
    best_scale = scale.copy()
    best_bmin = bmin.copy()

    sum_x = np.sum(sub, axis=2)
    for _ in range(2):
        sum_q = np.sum(q_cur, axis=2)
        sum_qq = np.sum(q_cur * q_cur, axis=2)
        sum_qx = np.sum(q_cur * sub, axis=2)
        det = np.float32(32.0) * sum_qq - sum_q * sum_q
        valid = det > np.float32(1e-12)
        safe_det = np.where(valid, det, np.float32(1.0))
        s_new = np.where(valid, (np.float32(32.0) * sum_qx - sum_q * sum_x) / safe_det, best_scale)
        m_new = np.where(valid, (s_new * sum_q - sum_x) / np.float32(32.0), best_bmin)
        neg_m = m_new < np.float32(0.0)
        if np.any(neg_m):
            m_new = np.where(neg_m, np.float32(0.0), m_new)
            safe_qq = np.where(sum_qq > np.float32(1e-12), sum_qq, np.float32(1.0))
            s_zero = np.where(sum_qq > np.float32(1e-12), sum_qx / safe_qq, np.float32(0.0))
            s_new = np.where(neg_m, s_zero, s_new)
        s_new = np.maximum(s_new, np.float32(0.0))
        inv_n = np.where(s_new > 0.0, np.float32(1.0) / np.where(s_new > 0.0, s_new, np.float32(1.0)), np.float32(0.0))
        q_new = np.clip(np.rint((sub + m_new[:, :, None]) * inv_n[:, :, None]), 0.0, float(nmax))
        err_new = np.sum((sub - (s_new[:, :, None] * q_new - m_new[:, :, None])) ** 2, axis=2)
        better = err_new < best_err
        best_err = np.where(better, err_new, best_err)
        best_scale = np.where(better, s_new, best_scale)
        best_bmin = np.where(better, m_new, best_bmin)
        q_cur = np.where(better[:, :, None], q_new, q_cur)

    max_sc = best_scale.max(axis=1)
    max_mn = best_bmin.max(axis=1)
    d_f16 = np.clip(max_sc / np.float32(63.0), np.float32(0.0), np.float32(65504.0)).astype(np.float16)
    dmin_f16 = np.clip(max_mn / np.float32(63.0), np.float32(0.0), np.float32(65504.0)).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    dmin_f32 = dmin_f16.astype(np.float32)

    inv_d = np.where(d_f32 > 0.0, np.float32(1.0) / np.where(d_f32 > 0.0, d_f32, np.float32(1.0)), np.float32(0.0))
    inv_dm = np.where(dmin_f32 > 0.0, np.float32(1.0) / np.where(dmin_f32 > 0.0, dmin_f32, np.float32(1.0)), np.float32(0.0))
    sc = np.clip(np.rint(best_scale * inv_d[:, None]), 0.0, 63.0).astype(np.uint8)
    mn = np.clip(np.rint(best_bmin * inv_dm[:, None]), 0.0, 63.0).astype(np.uint8)

    eff_d = d_f32[:, None] * sc.astype(np.float32)
    eff_m = dmin_f32[:, None] * mn.astype(np.float32)
    inv_eff = np.where(eff_d > 0.0, np.float32(1.0) / np.where(eff_d > 0.0, eff_d, np.float32(1.0)), np.float32(0.0))
    u = np.clip(np.rint((sub + eff_m[:, :, None]) * inv_eff[:, :, None]), 0.0, float(nmax)).astype(np.uint8)
    return d_f16, dmin_f16, sc, mn, u


def q4_k_quantize(x: np.ndarray) -> bytes:
    """GGML Q4_K: 256 elements -> 144-byte super-block {fp16 d, fp16 dmin, scales[12], qs[128]}."""
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 8, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 144), dtype=np.uint8)
    step = min(nb, 2048)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        d_f16, dmin_f16, sc, mn, u = _quantize_k4_k5_subblocks(b[i:j], 15)
        out[i:j, 0:2] = d_f16.view(np.uint8).reshape(n, 2)
        out[i:j, 2:4] = dmin_f16.view(np.uint8).reshape(n, 2)
        out[i:j, 4:16] = _pack_scales_k4(sc, mn)
        ug = u.reshape(n, 4, 2, 32)
        qs = (ug[:, :, 0, :] & np.uint8(0x0F)) | ((ug[:, :, 1, :] & np.uint8(0x0F)) << np.uint8(4))
        out[i:j, 16:144] = qs.reshape(n, 128)
    return out.tobytes()


def q5_k_quantize(x: np.ndarray) -> bytes:
    """GGML Q5_K: 256 elements -> 176-byte super-block {fp16 d, fp16 dmin, scales[12], qh[32], ql[128]}."""
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 8, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 176), dtype=np.uint8)
    step = min(nb, 2048)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        d_f16, dmin_f16, sc, mn, u = _quantize_k4_k5_subblocks(b[i:j], 31)
        out[i:j, 0:2] = d_f16.view(np.uint8).reshape(n, 2)
        out[i:j, 2:4] = dmin_f16.view(np.uint8).reshape(n, 2)
        out[i:j, 4:16] = _pack_scales_k4(sc, mn)
        ug = u.reshape(n, 4, 2, 32)
        ql = (ug[:, :, 0, :] & np.uint8(0x0F)) | ((ug[:, :, 1, :] & np.uint8(0x0F)) << np.uint8(4))
        qh = np.zeros((n, 32), dtype=np.uint8)
        for g in range(4):
            qh |= ((ug[:, g, 0, :] >> np.uint8(4)) & np.uint8(1)) << np.uint8(2 * g)
            qh |= ((ug[:, g, 1, :] >> np.uint8(4)) & np.uint8(1)) << np.uint8(2 * g + 1)
        out[i:j, 16:48] = qh
        out[i:j, 48:176] = ql.reshape(n, 128)
    return out.tobytes()


def q6_k_quantize(x: np.ndarray) -> bytes:
    """GGML Q6_K: 256 elements -> 210-byte super-block {ql[128], qh[64], sc[16], fp16 d}."""
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 16, 16)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 210), dtype=np.uint8)
    step = min(nb, 2048)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        sub = b[i:j]  # (n, 16, 16)
        idx = np.argmax(np.abs(sub), axis=2, keepdims=True)
        max_signed = np.take_along_axis(sub, idx, axis=2).squeeze(axis=2)
        scale = -max_signed / np.float32(32.0)

        inv0 = np.where(scale != 0.0, np.float32(1.0) / np.where(scale != 0.0, scale, np.float32(1.0)), np.float32(0.0))
        q0 = np.clip(np.rint(sub * inv0[:, :, None]), -32.0, 31.0)
        err0 = np.sum((sub - scale[:, :, None] * q0) ** 2, axis=2)

        sum_qq = np.sum(q0 * q0, axis=2)
        sum_qx = np.sum(q0 * sub, axis=2)
        s_ls = np.where(sum_qq > np.float32(1e-12), sum_qx / np.where(sum_qq > np.float32(1e-12), sum_qq, np.float32(1.0)), scale)
        inv1 = np.where(s_ls != 0.0, np.float32(1.0) / np.where(s_ls != 0.0, s_ls, np.float32(1.0)), np.float32(0.0))
        q1 = np.clip(np.rint(sub * inv1[:, :, None]), -32.0, 31.0)
        err1 = np.sum((sub - s_ls[:, :, None] * q1) ** 2, axis=2)
        scale = np.where(err1 < err0, s_ls, scale)

        max_sc = np.abs(scale).max(axis=1)
        d_f16 = np.clip(max_sc / np.float32(127.0), np.float32(0.0), np.float32(65504.0)).astype(np.float16)
        d_f32 = d_f16.astype(np.float32)
        inv_d = np.where(d_f32 > 0.0, np.float32(1.0) / np.where(d_f32 > 0.0, d_f32, np.float32(1.0)), np.float32(0.0))
        sc = np.clip(np.rint(scale * inv_d[:, None]), -127.0, 127.0).astype(np.int8)

        eff = d_f32[:, None] * sc.astype(np.float32)
        inv_eff = np.where(eff != 0.0, np.float32(1.0) / np.where(eff != 0.0, eff, np.float32(1.0)), np.float32(0.0))
        q = np.clip(np.rint(sub * inv_eff[:, :, None]), -32.0, 31.0).astype(np.int16)
        u = (q + 32).astype(np.uint8).reshape(n, 2, 4, 32)

        ql = np.empty((n, 2, 64), dtype=np.uint8)
        ql[:, :, 0:32] = (u[:, :, 0, :] & np.uint8(0x0F)) | ((u[:, :, 2, :] & np.uint8(0x0F)) << np.uint8(4))
        ql[:, :, 32:64] = (u[:, :, 1, :] & np.uint8(0x0F)) | ((u[:, :, 3, :] & np.uint8(0x0F)) << np.uint8(4))
        qh = (
            ((u[:, :, 0, :] >> np.uint8(4)) & np.uint8(3))
            | (((u[:, :, 1, :] >> np.uint8(4)) & np.uint8(3)) << np.uint8(2))
            | (((u[:, :, 2, :] >> np.uint8(4)) & np.uint8(3)) << np.uint8(4))
            | (((u[:, :, 3, :] >> np.uint8(4)) & np.uint8(3)) << np.uint8(6))
        )
        out[i:j, 0:128] = ql.reshape(n, 128)
        out[i:j, 128:192] = qh.reshape(n, 64)
        out[i:j, 192:208] = sc.view(np.uint8)
        out[i:j, 208:210] = d_f16.view(np.uint8).reshape(n, 2)
    return out.tobytes()


def nvfp4_row_bytes(cols: int) -> int:
    if cols % 64 != 0:
        raise ValueError(f"NVFP4 requires cols divisible by 64, got {cols}")
    return (cols // 64) * 36  # 4 UE4M3 scales + 32 packed E2M1 bytes per 64 values


def nvfp4_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Pack ModelOpt / compressed-tensors NVFP4 rows into Basalt's GGML_TYPE_NVFP4 blocks.

    codes:  uint8 [rows, cols // 2], value 2i in low nibble of byte i, 2i+1 in high nibble
    scales: uint8 [rows, cols // 16] UE4M3
    """
    rows, cols = codes.shape[0], codes.shape[1] * 2
    nb = cols // 64
    c32 = np.ascontiguousarray(codes, dtype=np.uint8).view(np.uint32).reshape(rows, nb, 4, 2)
    lo, hi = c32[..., 0], c32[..., 1]
    ev = (lo & np.uint32(0x0F0F0F0F)) | ((hi & np.uint32(0x0F0F0F0F)) << np.uint32(4))
    od = ((lo >> np.uint32(4)) & np.uint32(0x0F0F0F0F)) | (hi & np.uint32(0xF0F0F0F0))
    out = np.empty((rows, nb, 36), np.uint8)
    out[..., :4] = np.ascontiguousarray(scales, dtype=np.uint8).reshape(rows, nb, 4)
    q = out[..., 4:].reshape(rows, nb, 4, 4, 2)
    q[..., 0] = ev.view(np.uint8).reshape(rows, nb, 4, 4)
    q[..., 1] = od.view(np.uint8).reshape(rows, nb, 4, 4)
    return out.reshape(-1)


def _e4m3_encode_pos(x: np.ndarray) -> np.ndarray:
    """Round positive float32 values to nearest finite positive E4M3FN byte (0..126)."""
    lut = E4M3_LUT[:127]  # monotonically increasing 0.0 .. 448.0
    xc = np.clip(np.asarray(x, dtype=np.float32), 0.0, 448.0)
    idx = np.searchsorted(lut, xc)
    idx = np.clip(idx, 0, 126)
    prev = np.maximum(idx - 1, 0)
    use_prev = (xc - lut[prev]) < (lut[idx] - xc)
    return np.where(use_prev, prev, idx).astype(np.uint8)


def fp32_to_nvfp4(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize a float32 [rows, cols] matrix (cols % 64 == 0) to NVFP4 (codes, scales, s2)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = w.shape
    amax_global = float(np.abs(w).max())
    s2 = amax_global / (6.0 * 448.0) if amax_global > 0.0 else 1.0
    if s2 <= 0.0:
        s2 = 1.0
    blocks = w.reshape(rows, cols // 16, 16)
    b_amax = np.abs(blocks).max(axis=2)
    sc_target = b_amax / (6.0 * s2)
    sc_u8 = _e4m3_encode_pos(sc_target)
    sc_val = E4M3_LUT[sc_u8] * s2
    inv = np.where(sc_val > 0.0, 1.0 / np.where(sc_val > 0.0, sc_val, 1.0), 0.0).astype(np.float32)
    normed = blocks * inv[:, :, None]
    sign = (normed < 0.0).astype(np.uint8) << 3
    mag = np.abs(normed)
    # Thresholds between [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]: [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    code = np.digitize(mag, [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]).astype(np.uint8)
    q = (sign | code).reshape(rows, cols // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).astype(np.uint8)
    return packed, sc_u8, float(s2)


def fp8_block128_dequant(w_u8: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantize FP8 E4M3 [rows, cols] with [rows//128, cols//128] block scales."""
    rows, cols = w_u8.shape
    wf = E4M3_LUT[w_u8]
    s = np.repeat(np.repeat(scale.astype(np.float32), 128, axis=0), 128, axis=1)
    return wf * s[:rows, :cols]


# ------------------------------------------------------------------ safetensors indexing
class SafetensorsIndex:
    """Zero-copy header index over one or more safetensors shards."""

    def __init__(self, shards: list[pathlib.Path]):
        self.shards = list(shards)
        # name -> (path, abs_offset, nbytes, dtype, shape)
        self.t: dict[str, tuple[pathlib.Path, int, int, str, tuple[int, ...]]] = {}
        for p in self.shards:
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                a, b = info["data_offsets"]
                self.t[name] = (p, base + a, b - a, info["dtype"], tuple(int(d) for d in info["shape"]))

    def read_f32(self, name: str) -> np.ndarray:
        p, off, nbytes, dt, shape = self.t[name]
        with open(p, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        if dt == "BF16":
            return bf16_bytes_to_f32(raw, shape)
        if dt == "F32":
            return f32_bytes_to_f32(raw, shape)
        if dt == "F16":
            return f16_bytes_to_f32(raw, shape)
        raise ValueError(f"{name}: unsupported float dtype {dt}")

    def read_raw(self, name: str) -> tuple[bytes, str, tuple[int, ...]]:
        p, off, nbytes, dt, shape = self.t[name]
        with open(p, "rb") as f:
            f.seek(off)
            return f.read(nbytes), dt, shape


# ------------------------------------------------------------------ multiprocessing workers
def _nvfp4_expert_worker(chunk: list) -> bytes | str:
    """Convert a batch of compressed-tensors NVFP4 routed experts into Basalt blobs."""
    out = []
    open_files: dict[str, object] = {}
    try:
        for ex in chunk:
            parts = []
            tail = []
            for (wp, wo, wn, wsh), (sp, so, sn, ssh), (gp, go, gn, invert_scale) in ex:
                wf = open_files.get(wp)
                if wf is None:
                    wf = open_files[wp] = open(wp, "rb")
                wf.seek(wo)
                codes = np.frombuffer(wf.read(wn), dtype=np.uint8).reshape(wsh)

                sf = open_files.get(sp)
                if sf is None:
                    sf = open_files[sp] = open(sp, "rb")
                sf.seek(so)
                scales = np.frombuffer(sf.read(sn), dtype=np.uint8).reshape(ssh)

                gf = open_files.get(gp)
                if gf is None:
                    gf = open_files[gp] = open(gp, "rb")
                gf.seek(go)
                g_raw = struct.unpack("<f", gf.read(4))[0]
                if not math.isfinite(g_raw) or g_raw <= 0.0:
                    return f"non-finite or non-positive scale {g_raw} in {gp}"
                s2 = (1.0 / g_raw) if invert_scale else g_raw
                parts.append(nvfp4_rows(codes, scales).tobytes())
                tail.append(s2)
            parts.append(struct.pack("<4f", tail[0], tail[1], tail[2], 0.0))
            out.append(b"".join(parts))
        return b"".join(out)
    finally:
        for f in open_files.values():
            f.close()


def _mtp_fp8_expert_worker(chunk: list) -> bytes | str:
    """Dequantize FP8 block [128,128] MTP experts and quantize to NVFP4 Basalt blobs."""
    out = []
    open_files: dict[str, object] = {}
    try:
        for ex in chunk:
            parts = []
            tail = []
            for (wp, wo, wn, wdt, wsh), (sp, so, sn, sdt, ssh) in ex:
                wf = open_files.get(wp)
                if wf is None:
                    wf = open_files[wp] = open(wp, "rb")
                wf.seek(wo)
                wraw = wf.read(wn)
                if wdt == "F8_E4M3":
                    sf = open_files.get(sp)
                    if sf is None:
                        sf = open_files[sp] = open(sp, "rb")
                    sf.seek(so)
                    sraw = sf.read(sn)
                    s_arr = bf16_bytes_to_f32(sraw, ssh) if sdt == "BF16" else f32_bytes_to_f32(sraw, ssh)
                    w_f32 = fp8_block128_dequant(np.frombuffer(wraw, dtype=np.uint8).reshape(wsh), s_arr)
                elif wdt == "BF16":
                    w_f32 = bf16_bytes_to_f32(wraw, wsh)
                elif wdt == "F32":
                    w_f32 = f32_bytes_to_f32(wraw, wsh)
                else:
                    return f"unsupported MTP expert dtype {wdt}"
                codes, scales, s2 = fp32_to_nvfp4(w_f32)
                parts.append(nvfp4_rows(codes, scales).tobytes())
                tail.append(s2)
            parts.append(struct.pack("<4f", tail[0], tail[1], tail[2], 0.0))
            out.append(b"".join(parts))
        return b"".join(out)
    finally:
        for f in open_files.values():
            f.close()


def _q8_chunk_worker(args: tuple[str, int, int, str, tuple[int, ...], str, int, int, int]) -> bytes:
    """Quantize a slice of rows [r0, r1) of a BF16/F32 matrix to Q8_0."""
    path, off, elem_bytes, dt, shape, mode, r0, r1, extra = args
    cols = shape[-1]
    row_bytes = cols * elem_bytes
    with open(path, "rb") as f:
        f.seek(off + r0 * row_bytes)
        raw = f.read((r1 - r0) * row_bytes)
    arr = bf16_bytes_to_f32(raw, (r1 - r0, cols)) if dt == "BF16" else f32_bytes_to_f32(raw, (r1 - r0, cols))
    return q8_0_quantize(arr)


# ------------------------------------------------------------------ metadata & tokenizer
def build_tokenizer_kv(ck_dir: pathlib.Path, tc: dict, gen: dict) -> dict:
    """Build GGUF-format tokenizer metadata from Hugging Face tokenizer.json + tokenizer_config.json."""
    n_vocab = int(tc["vocab_size"])
    tj = json.loads((ck_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((ck_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError(f"tokenizer.json: expected BPE, got {model.get('type')!r}")

    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if max(rev) >= n_vocab:
        raise ValueError(f"tokenizer.json: max id {max(rev)} >= vocab_size {n_vocab}")

    tokens: list[str] = []
    types: list[int] = []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(UNUSED)
            continue
        t = rev[i]
        tokens.append(t)
        if i in added:
            special = bool(added[i].get("special")) or (t.startswith("<|") and t.endswith("|>"))
            types.append(CONTROL if special else USER_DEFINED)
        else:
            types.append(NORMAL)

    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    ids = {t: i for i, t in enumerate(tokens)}

    def find_id(key: str, fallback: int | None = None) -> int | None:
        v = tcfg.get(key)
        if isinstance(v, dict):
            v = v.get("content")
        if isinstance(v, str) and v in ids:
            return ids[v]
        return fallback

    eos_cfg = gen.get("eos_token_id", tc.get("eos_token_id", 154820))
    eos_list = eos_cfg if isinstance(eos_cfg, list) else [eos_cfg]
    eos_id = int(eos_list[0]) if eos_list else find_id("eos_token", 154820)
    pad_id = int(gen.get("pad_token_id", tc.get("pad_token_id", eos_id)))
    bos_id = ids.get("<sop>", find_id("bos_token"))
    eot_id = ids.get("<|user|>", eos_list[1] if len(eos_list) > 1 else None)
    eom_id = ids.get("<|observation|>", eos_list[2] if len(eos_list) > 2 else None)

    kv: dict = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "glm4",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.eos_token_id": int(eos_id),
        "tokenizer.ggml.padding_token_id": int(pad_id),
        "tokenizer.ggml.unknown_token_id": int(pad_id),
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.ggml.clean_spaces": False,
    }
    if bos_id is not None:
        kv["tokenizer.ggml.bos_token_id"] = int(bos_id)
    if eot_id is not None:
        kv["tokenizer.ggml.eot_token_id"] = int(eot_id)
    if eom_id is not None:
        kv["tokenizer.ggml.eom_token_id"] = int(eom_id)

    tpl_file = ck_dir / "chat_template.jinja"
    tpl = tpl_file.read_text(encoding="utf-8") if tpl_file.is_file() else tcfg.get("chat_template")
    if tpl:
        kv["tokenizer.chat_template"] = tpl
    return kv


def build_gguf_kv(ck_dir: pathlib.Path, cfg: dict, gen: dict, name: str, has_mtp: bool) -> dict:
    tc = cfg.get("text_config", cfg)
    n_main = int(tc["num_hidden_layers"])
    n_nextn = int(tc.get("num_nextn_predict_layers", 0)) if has_mtp else 0
    block_count = n_main + n_nextn
    layer_types = list(tc["layer_types"])
    n_kv_heads = [0 if t == "linear_attention" else 1 for t in layer_types] + [1] * n_nextn
    lin = tc["linear_attn_config"]
    kv_lora = int(tc["kv_lora_rank"])
    qk_rope = int(tc.get("qk_rope_head_dim", 0))
    qk_nope = int(tc["qk_nope_head_dim"])
    v_dim = int(tc["v_head_dim"])
    limit = float(tc.get("swiglu_limit", 10.0))

    P = "glm5-next."
    kv: dict = {
        "general.architecture": "glm5-next",
        "general.type": "model",
        "general.name": name,
        "general.quantization_version": 2,
        "general.sampling.temp": float(gen.get("temperature", 1.0)),
        "general.sampling.top_p": float(gen.get("top_p", 0.95)),
        P + "block_count": block_count,
        P + "context_length": int(tc["max_position_embeddings"]),
        P + "embedding_length": int(tc["hidden_size"]),
        P + "feed_forward_length": int(tc["intermediate_size"]),
        P + "attention.head_count": int(tc["num_attention_heads"]),
        P + "attention.head_count_kv": n_kv_heads,
        P + "attention.layer_norm_rms_epsilon": float(tc["rms_norm_eps"]),
        P + "attention.layer_norm_epsilon": 1e-6,
        P + "expert_count": int(tc["n_routed_experts"]),
        P + "expert_used_count": int(tc["num_experts_per_tok"]),
        P + "expert_group_count": int(tc.get("n_group", 1)),
        P + "expert_group_used_count": int(tc.get("topk_group", 1)),
        P + "expert_gating_func": 2,
        P + "vocab_size": int(tc["vocab_size"]),
        P + "nextn_predict_layers": n_nextn,
        P + "ssm.conv_kernel": int(lin["short_conv_kernel_size"]),
        P + "kda.head_dim": int(lin["head_dim"]),
        P + "kda.gate_lower_bound": float(lin.get("gate_lower_bound", -5.0)),
        P + "attention.q_lora_rank": int(tc["q_lora_rank"]),
        P + "attention.kv_lora_rank": kv_lora,
        P + "rope.dimension_count": qk_rope,
        P + "attention.key_length": kv_lora + qk_rope,
        P + "attention.value_length": kv_lora,
        P + "attention.key_length_mla": qk_nope + qk_rope,
        P + "attention.value_length_mla": v_dim,
        P + "attention.indexer.head_count": int(tc["index_n_heads"]),
        P + "attention.indexer.key_length": int(tc["index_head_dim"]),
        P + "attention.indexer.top_k": int(tc["index_topk"]),
        P + "attention.indexer.kpool": int(tc["index_kpool"]),
        P + "attention.indexer.kpool_select_tail": bool(tc.get("index_kpool_always_select_tail", True)),
        P + "attention.indexer.index_share_mtp": bool(tc.get("index_share_for_mtp_iteration", True)),
        P + "hyper_connection.count": int(tc["hc_mult"]),
        P + "hyper_connection.sinkhorn_iterations": int(tc["hc_sinkhorn_iters"]),
        P + "hyper_connection.epsilon": float(tc["hc_eps"]),
        P + "leading_dense_block_count": int(tc["first_k_dense_replace"]),
        P + "expert_feed_forward_length": int(tc["moe_intermediate_size"]),
        P + "expert_shared_count": int(tc["n_shared_experts"]),
        P + "expert_weights_scale": float(tc["routed_scaling_factor"]),
        P + "expert_weights_norm": bool(tc["norm_topk_prob"]),
        P + "swiglu_clamp_exp": [limit] * block_count,
        P + "swiglu_clamp_shexp": [limit] * block_count,
    }
    if "indexer_types" in tc:
        kv[P + "attention.indexer.types"] = [t == "full" for t in tc["indexer_types"]]
    kv.update(build_tokenizer_kv(ck_dir, tc, gen))
    return kv


# ------------------------------------------------------------------ tensor planner
def _tensor_bytes(dtype_id: int, gguf_shape: list[int]) -> int:
    ne0 = gguf_shape[0]
    rows = math.prod(gguf_shape[1:]) if len(gguf_shape) > 1 else 1
    if dtype_id == GGML_F32:
        return ne0 * rows * 4
    if dtype_id == GGML_Q8_0:
        if ne0 % 32 != 0:
            raise ValueError(f"Q8_0 requires dim0 % 32 == 0, got {gguf_shape}")
        return (ne0 // 32) * 34 * rows
    if dtype_id == GGML_Q4_K:
        if ne0 % 256 != 0:
            raise ValueError(f"Q4_K requires dim0 % 256 == 0, got {gguf_shape}")
        return (ne0 // 256) * 144 * rows
    if dtype_id == GGML_Q5_K:
        if ne0 % 256 != 0:
            raise ValueError(f"Q5_K requires dim0 % 256 == 0, got {gguf_shape}")
        return (ne0 // 256) * 176 * rows
    if dtype_id == GGML_Q6_K:
        if ne0 % 256 != 0:
            raise ValueError(f"Q6_K requires dim0 % 256 == 0, got {gguf_shape}")
        return (ne0 // 256) * 210 * rows
    raise ValueError(f"unsupported dtype_id {dtype_id}")


def plan_non_expert_tensors(
    tc: dict,
    has_mtp: bool,
    mtp_idx: SafetensorsIndex | None,
    dense_quant: str = "q5",
) -> tuple[list[dict], list[dict]]:
    """Return (gguf_plan, mtp_dense_plan) describing every non-expert tensor in exact GGUF order.

    dense_quant profiles:
      - 'q5' (default): Q5_K for large attn/FFN/shexp/eh_proj, Q6_K for lm_head, Q8_0 for k_b/v_b/q_a/kv_a/ssm/indexer/embd
      - 'q4':           Q4_K for attn_{q,k,v,output}, Q5_K for attn_q_b/FFN/shexp/eh_proj, Q6_K for lm_head, Q8_0 for rest
      - 'q8':           Q8_0 for all quantized non-expert tensors (legacy)
    """
    if dense_quant == "q8":
        q_attn = q_qb = q_ffn = q_out = GGML_Q8_0
    elif dense_quant == "q5":
        q_attn = q_qb = q_ffn = GGML_Q5_K
        q_out = GGML_Q6_K
    elif dense_quant == "q4":
        q_attn = GGML_Q4_K
        q_qb = q_ffn = GGML_Q5_K
        q_out = GGML_Q6_K
    else:
        raise ValueError(f"unsupported dense_quant {dense_quant!r} (expected 'q5', 'q4', or 'q8')")
    E = int(tc["hidden_size"])
    V = int(tc["vocab_size"])
    n_main = int(tc["num_hidden_layers"])
    n_dense = int(tc["first_k_dense_replace"])
    n_ff = int(tc["intermediate_size"])
    n_exp = int(tc["n_routed_experts"])
    n_sh = int(tc["n_shared_experts"])
    sh = int(tc["moe_intermediate_size"]) * n_sh
    nH = int(tc["num_attention_heads"])
    lin = tc["linear_attn_config"]
    HD = int(lin["head_dim"])
    D = nH * HD
    conv = int(lin["short_conv_kernel_size"])
    QL = int(tc["q_lora_rank"])
    KV = int(tc["kv_lora_rank"])
    QK = int(tc["qk_nope_head_dim"])
    VM = int(tc["v_head_dim"])
    idx_h = int(tc["index_n_heads"])
    idx_d = int(tc["index_head_dim"])
    kpool = int(tc["index_kpool"])
    hc = int(tc["hc_mult"])
    hc_mix = (2 + hc) * hc
    layer_types = list(tc["layer_types"])

    gguf_items: list[dict] = []
    mtp_pool_items: list[dict] = []

    def add(gguf_name: str, hf_name: str, dtype_id: int, shape: list[int],
            *, src: str = "main", transform: str | None = None, mtp_pool: bool = False):
        rec = {
            "gguf_name": gguf_name,
            "hf_name": hf_name,
            "src": src,
            "dtype_id": dtype_id,
            "shape": shape,
            "bytes": _tensor_bytes(dtype_id, shape),
            "transform": transform,
            "mtp_pool": mtp_pool,
        }
        if mtp_pool:
            mtp_pool_items.append(rec)
        else:
            gguf_items.append(rec)

    # Globals
    add("token_embd.weight", "model.language_model.embed_tokens.weight", GGML_Q8_0, [E, V])
    add("output_norm.weight", "model.language_model.norm.weight", GGML_F32, [E])
    add("output.weight", "lm_head.weight", q_out, [E, V])

    # Main layers 0..n_main-1
    for l in range(n_main):
        p = f"model.language_model.layers.{l}"
        b = f"blk.{l}"
        add(f"{b}.attn_norm.weight", f"{p}.input_layernorm.weight", GGML_F32, [E])
        add(f"{b}.ffn_norm.weight", f"{p}.post_attention_layernorm.weight", GGML_F32, [E])
        add(f"{b}.hc_attn_base.weight", f"{p}.hc_attn_base", GGML_F32, [hc_mix])
        add(f"{b}.hc_attn_fn.weight", f"{p}.hc_attn_fn", GGML_F32, [hc * E, hc_mix])
        add(f"{b}.hc_attn_scale.weight", f"{p}.hc_attn_scale", GGML_F32, [3])
        add(f"{b}.hc_ffn_base.weight", f"{p}.hc_ffn_base", GGML_F32, [hc_mix])
        add(f"{b}.hc_ffn_fn.weight", f"{p}.hc_ffn_fn", GGML_F32, [hc * E, hc_mix])
        add(f"{b}.hc_ffn_scale.weight", f"{p}.hc_ffn_scale", GGML_F32, [3])

        if layer_types[l] == "linear_attention":
            add(f"{b}.attn_q.weight", f"{p}.self_attn.q_proj.weight", q_attn, [E, D])
            add(f"{b}.attn_k.weight", f"{p}.self_attn.k_proj.weight", q_attn, [E, D])
            add(f"{b}.attn_v.weight", f"{p}.self_attn.v_proj.weight", q_attn, [E, D])
            add(f"{b}.attn_output.weight", f"{p}.self_attn.o_proj.weight", q_attn, [D, E])
            add(f"{b}.ssm_a", f"{p}.self_attn.A_log", GGML_F32, [nH], transform="neg_exp")
            add(f"{b}.ssm_dt.bias", f"{p}.self_attn.dt_bias", GGML_F32, [D])
            add(f"{b}.ssm_beta.weight", f"{p}.self_attn.b_proj.weight", GGML_Q8_0, [E, nH])
            add(f"{b}.ssm_conv1d_q.weight", f"{p}.self_attn.q_conv1d.weight", GGML_F32, [conv, 1, D], transform="conv1d")
            add(f"{b}.ssm_conv1d_k.weight", f"{p}.self_attn.k_conv1d.weight", GGML_F32, [conv, 1, D], transform="conv1d")
            add(f"{b}.ssm_conv1d_v.weight", f"{p}.self_attn.v_conv1d.weight", GGML_F32, [conv, 1, D], transform="conv1d")
            add(f"{b}.ssm_f_a.weight", f"{p}.self_attn.f_a_proj.weight", GGML_Q8_0, [E, HD])
            add(f"{b}.ssm_f_b.weight", f"{p}.self_attn.f_b_proj.weight", GGML_Q8_0, [HD, D])
            add(f"{b}.ssm_g_a.weight", f"{p}.self_attn.g_a_proj.weight", GGML_Q8_0, [E, HD])
            add(f"{b}.ssm_g_b.weight", f"{p}.self_attn.g_b_proj.weight", GGML_Q8_0, [HD, D])
            add(f"{b}.ssm_norm.weight", f"{p}.self_attn.o_norm.weight", GGML_F32, [HD])
        else:
            add(f"{b}.attn_q_a.weight", f"{p}.self_attn.q_a_proj.weight", GGML_Q8_0, [E, QL])
            add(f"{b}.attn_q_a_norm.weight", f"{p}.self_attn.q_a_layernorm.weight", GGML_F32, [QL])
            add(f"{b}.attn_q_b.weight", f"{p}.self_attn.q_b_proj.weight", q_qb, [QL, nH * QK])
            add(f"{b}.attn_kv_a_mqa.weight", f"{p}.self_attn.kv_a_proj_with_mqa.weight", GGML_Q8_0, [E, KV])
            add(f"{b}.attn_kv_a_norm.weight", f"{p}.self_attn.kv_a_layernorm.weight", GGML_F32, [KV])
            add(f"{b}.attn_k_b.weight", f"{p}.self_attn.kv_b_proj.weight", GGML_Q8_0, [QK, KV, nH], transform="k_b")
            add(f"{b}.attn_v_b.weight", f"{p}.self_attn.kv_b_proj.weight", GGML_Q8_0, [KV, VM, nH], transform="v_b")
            add(f"{b}.attn_output.weight", f"{p}.self_attn.o_proj.weight", q_attn, [nH * VM, E])
            add(f"{b}.indexer.attn_q_b.weight", f"{p}.self_attn.indexer.wq_b.weight", GGML_Q8_0, [QL, idx_h * idx_d])
            add(f"{b}.indexer.attn_k.weight", f"{p}.self_attn.indexer.wk.weight", GGML_Q8_0, [E, idx_d])
            add(f"{b}.indexer.k_norm.weight", f"{p}.self_attn.indexer.k_norm.weight", GGML_F32, [idx_d])
            add(f"{b}.indexer.k_norm.bias", f"{p}.self_attn.indexer.k_norm.bias", GGML_F32, [idx_d])
            add(f"{b}.indexer.proj.weight", f"{p}.self_attn.indexer.weights_proj.weight", GGML_F32, [E, idx_h])
            add(f"{b}.indexer_compressor_gate.weight", f"{p}.self_attn.indexer.index_kpool_compress_gate", GGML_F32, [E, idx_d])
            add(f"{b}.indexer_compressor_ape.weight", f"{p}.self_attn.indexer.index_kpool_compress_ape", GGML_F32, [idx_d, kpool])

        if l < n_dense:
            add(f"{b}.ffn_gate.weight", f"{p}.mlp.gate_proj.weight", q_ffn, [E, n_ff])
            add(f"{b}.ffn_up.weight", f"{p}.mlp.up_proj.weight", q_ffn, [E, n_ff])
            add(f"{b}.ffn_down.weight", f"{p}.mlp.down_proj.weight", q_ffn, [n_ff, E])
        else:
            add(f"{b}.ffn_gate_inp.weight", f"{p}.mlp.gate.weight", GGML_F32, [E, n_exp])
            add(f"{b}.exp_probs_b.bias", f"{p}.mlp.gate.e_score_correction_bias", GGML_F32, [n_exp])
            add(f"{b}.ffn_gate_shexp.weight", f"{p}.mlp.shared_experts.gate_proj.weight", q_ffn, [E, sh])
            add(f"{b}.ffn_up_shexp.weight", f"{p}.mlp.shared_experts.up_proj.weight", q_ffn, [E, sh])
            add(f"{b}.ffn_down_shexp.weight", f"{p}.mlp.shared_experts.down_proj.weight", q_ffn, [sh, E])

    # MTP drafter block (blk.45)
    if has_mtp and mtp_idx is not None:
        dl = n_main
        p = f"model.language_model.layers.{dl}"
        b = f"blk.{dl}"
        # Quantized tensors of blk.45 -> served from gguf section (listed in meta.tensors AND kind-0 rows in mtp/dense.index)
        add(f"{b}.attn_q_a.weight", f"{p}.self_attn.q_a_proj.weight", GGML_Q8_0, [E, QL], src="mtp")
        add(f"{b}.attn_q_b.weight", f"{p}.self_attn.q_b_proj.weight", q_qb, [QL, nH * QK], src="mtp")
        add(f"{b}.attn_kv_a_mqa.weight", f"{p}.self_attn.kv_a_proj_with_mqa.weight", GGML_Q8_0, [E, KV], src="mtp")
        add(f"{b}.attn_k_b.weight", f"{p}.self_attn.kv_b_proj.weight", GGML_Q8_0, [QK, KV, nH], src="mtp", transform="k_b")
        add(f"{b}.attn_v_b.weight", f"{p}.self_attn.kv_b_proj.weight", GGML_Q8_0, [KV, VM, nH], src="mtp", transform="v_b")
        add(f"{b}.attn_output.weight", f"{p}.self_attn.o_proj.weight", q_attn, [nH * VM, E], src="mtp")
        add(f"{b}.ffn_gate_shexp.weight", f"{p}.mlp.shared_experts.gate_proj.weight", q_ffn, [E, sh], src="mtp")
        add(f"{b}.ffn_up_shexp.weight", f"{p}.mlp.shared_experts.up_proj.weight", q_ffn, [E, sh], src="mtp")
        add(f"{b}.ffn_down_shexp.weight", f"{p}.mlp.shared_experts.down_proj.weight", q_ffn, [sh, E], src="mtp")
        add(f"{b}.nextn.eh_proj.weight", f"{p}.eh_proj.weight", q_ffn, [2 * E, E], src="mtp")
        if f"{p}.self_attn.indexer.wq_b.weight" in mtp_idx.t:
            add(f"{b}.indexer.attn_q_b.weight", f"{p}.self_attn.indexer.wq_b.weight", GGML_Q8_0, [QL, idx_h * idx_d], src="mtp")
            add(f"{b}.indexer.attn_k.weight", f"{p}.self_attn.indexer.wk.weight", GGML_Q8_0, [E, idx_d], src="mtp")

        # Float tensors of blk.45 -> mtp/dense pool (kind 2 = F32)
        add(f"{b}.attn_norm.weight", f"{p}.input_layernorm.weight", GGML_F32, [E], src="mtp", mtp_pool=True)
        add(f"{b}.ffn_norm.weight", f"{p}.post_attention_layernorm.weight", GGML_F32, [E], src="mtp", mtp_pool=True)
        add(f"{b}.attn_q_a_norm.weight", f"{p}.self_attn.q_a_layernorm.weight", GGML_F32, [QL], src="mtp", mtp_pool=True)
        add(f"{b}.attn_kv_a_norm.weight", f"{p}.self_attn.kv_a_layernorm.weight", GGML_F32, [KV], src="mtp", mtp_pool=True)
        add(f"{b}.ffn_gate_inp.weight", f"{p}.mlp.gate.weight", GGML_F32, [E, n_exp], src="mtp", mtp_pool=True)
        add(f"{b}.exp_probs_b.bias", f"{p}.mlp.gate.e_score_correction_bias", GGML_F32, [n_exp], src="mtp", mtp_pool=True)
        add(f"{b}.nextn.enorm.weight", f"{p}.enorm.weight", GGML_F32, [E], src="mtp", mtp_pool=True)
        add(f"{b}.nextn.hnorm.weight", f"{p}.hnorm.weight", GGML_F32, [E], src="mtp", mtp_pool=True)
        add(f"{b}.nextn.shared_head_norm.weight", f"{p}.shared_head.norm.weight", GGML_F32, [E], src="mtp", mtp_pool=True)
        if f"{p}.self_attn.indexer.k_norm.weight" in mtp_idx.t:
            add(f"{b}.indexer.k_norm.weight", f"{p}.self_attn.indexer.k_norm.weight", GGML_F32, [idx_d], src="mtp", mtp_pool=True)
            add(f"{b}.indexer.k_norm.bias", f"{p}.self_attn.indexer.k_norm.bias", GGML_F32, [idx_d], src="mtp", mtp_pool=True)
            add(f"{b}.indexer.proj.weight", f"{p}.self_attn.indexer.weights_proj.weight", GGML_F32, [E, idx_h], src="mtp", mtp_pool=True)
            add(f"{b}.indexer_compressor_gate.weight", f"{p}.self_attn.indexer.index_kpool_compress_gate", GGML_F32, [E, idx_d], src="mtp", mtp_pool=True)
            add(f"{b}.indexer_compressor_ape.weight", f"{p}.self_attn.indexer.index_kpool_compress_ape", GGML_F32, [idx_d, kpool], src="mtp", mtp_pool=True)

    return gguf_items, mtp_pool_items


def encode_tensor(item: dict, idx: SafetensorsIndex, tc: dict) -> bytes:
    """Read HF tensor, apply any GLM5-Next architectural transform, and return F32 or Q8_0 bytes."""
    hf_name = item["hf_name"]
    tr = item["transform"]
    arr = idx.read_f32(hf_name)

    if tr == "neg_exp":
        nH = int(tc["num_attention_heads"])
        arr = -np.exp(arr.astype(np.float32).reshape(-1)[:nH])
    elif tr == "conv1d":
        conv = int(tc["linear_attn_config"]["short_conv_kernel_size"])
        D = int(tc["num_attention_heads"]) * int(tc["linear_attn_config"]["head_dim"])
        arr = arr.reshape(D, 1, conv)
    elif tr in ("k_b", "v_b"):
        nH = int(tc["num_attention_heads"])
        QK = int(tc["qk_nope_head_dim"])
        VM = int(tc["v_head_dim"])
        KV = int(tc["kv_lora_rank"])
        kv_b = arr.reshape(nH, QK + VM, KV)
        if tr == "k_b":
            arr = np.ascontiguousarray(kv_b[:, :QK, :].transpose(0, 2, 1))  # (nH, KV, QK) -> GGUF [QK, KV, nH]
        else:
            arr = np.ascontiguousarray(kv_b[:, QK:, :])  # (nH, VM, KV) -> GGUF [KV, VM, nH]

    want_shape = tuple(reversed(item["shape"]))
    if arr.shape != want_shape:
        if arr.size == math.prod(want_shape):
            arr = arr.reshape(want_shape)
        else:
            raise ValueError(f"{item['gguf_name']}: HF {hf_name} shape {arr.shape} != expected {want_shape}")

    if not np.isfinite(arr).all():
        raise ValueError(f"{item['gguf_name']}: non-finite values in {hf_name}")

    if item["dtype_id"] == GGML_F32:
        out = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    elif item["dtype_id"] == GGML_Q8_0:
        out = q8_0_quantize(arr)
    elif item["dtype_id"] == GGML_Q4_K:
        out = q4_k_quantize(arr)
    elif item["dtype_id"] == GGML_Q5_K:
        out = q5_k_quantize(arr)
    elif item["dtype_id"] == GGML_Q6_K:
        out = q6_k_quantize(arr)
    else:
        raise ValueError(f"unsupported dtype_id {item['dtype_id']}")

    if len(out) != item["bytes"]:
        raise ValueError(f"{item['gguf_name']}: encoded {len(out)} bytes != planned {item['bytes']}")
    return out


# ------------------------------------------------------------------ main conversion pipeline
def fingerprint(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    n = path.stat().st_size
    head = min(n, 64 << 20)
    with open(path, "rb") as f:
        h.update(f.read(head))
        if n > head:
            f.seek(max(head, n - (64 << 20)))
            h.update(f.read())
    h.update(str(n).encode())
    return h.hexdigest()


def _bounded_thread_map(fn, iterable, workers: int, max_inflight: int | None = None):
    """Stream results in order using a ThreadPoolExecutor with bounded in-flight memory."""
    if workers <= 1:
        for item in iterable:
            yield fn(item)
        return
    limit = max_inflight or (workers * 2)
    it = iter(iterable)
    pending: collections.deque[concurrent.futures.Future] = collections.deque()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in range(limit):
            try:
                pending.append(pool.submit(fn, next(it)))
            except StopIteration:
                break
        while pending:
            fut = pending.popleft()
            yield fut.result()
            try:
                pending.append(pool.submit(fn, next(it)))
            except StopIteration:
                pass


def build_pack(
    ck_dir: pathlib.Path,
    out_path: pathlib.Path,
    name: str,
    workers: int,
    force: bool,
    dense_quant: str = "q5",
    repack_dense_from: pathlib.Path | None = None,
) -> None:
    t0 = time.monotonic()
    if out_path.exists() and not force:
        raise SystemExit(f"output already exists: {out_path} (use --force to overwrite)")
    if repack_dense_from is not None and repack_dense_from.resolve() == out_path.resolve():
        raise SystemExit("--repack-dense-from and --out must be different files")

    cfg = json.loads((ck_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    gen_path = ck_dir / "generation_config.json"
    gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}

    # Index main safetensors shards
    idx_file = ck_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wmap.values()))
        main_shards = [ck_dir / s for s in shard_names]
    else:
        main_shards = sorted(p for p in ck_dir.glob("model*.safetensors") if p.name != "model_mtp.safetensors")
    if not main_shards:
        raise SystemExit(f"no model safetensors shards found in {ck_dir}")
    for p in main_shards:
        if not p.is_file():
            raise SystemExit(f"missing shard: {p}")

    mtp_path = ck_dir / "model_mtp.safetensors"
    has_mtp = mtp_path.is_file()

    print(f"[glm5next] indexing {len(main_shards)} main shard(s)" + (" + model_mtp.safetensors" if has_mtp else "") + " ...", flush=True)
    main_idx = SafetensorsIndex(main_shards)
    mtp_idx = SafetensorsIndex([mtp_path]) if has_mtp else None

    # Validate geometry
    n_main = int(tc["num_hidden_layers"])
    n_dense = int(tc["first_k_dense_replace"])
    n_expert = int(tc["n_routed_experts"])
    E = int(tc["hidden_size"])
    n_ff_exp = int(tc["moe_intermediate_size"])
    sparse_layers = list(range(n_dense, n_main))

    # Plan dense & quantized non-expert tensors
    gguf_items, mtp_pool_items = plan_non_expert_tensors(tc, has_mtp, mtp_idx, dense_quant=dense_quant)
    for it in gguf_items:
        idx_obj = main_idx if it["src"] == "main" else mtp_idx
        if it["hf_name"] not in idx_obj.t:
            raise SystemExit(f"missing checkpoint tensor for {it['gguf_name']}: {it['hf_name']}")
    for it in mtp_pool_items:
        if it["hf_name"] not in mtp_idx.t:
            raise SystemExit(f"missing MTP checkpoint tensor for {it['gguf_name']}: {it['hf_name']}")

    blob_bytes = 2 * n_ff_exp * nvfp4_row_bytes(E) + E * nvfp4_row_bytes(n_ff_exp) + 16
    layer_bytes = n_expert * blob_bytes
    total_experts_bytes = len(sparse_layers) * layer_bytes
    shapes = ((n_ff_exp, E), (n_ff_exp, E), (E, n_ff_exp))

    src_pack: ModelFile | None = None
    if repack_dense_from is not None:
        src_pack = ModelFile(str(repack_dense_from))
        _, ex_sz = src_pack.section("experts")
        if ex_sz != total_experts_bytes:
            raise SystemExit(f"{repack_dense_from}: experts size {ex_sz} != planned {total_experts_bytes}")
        if has_mtp:
            _, mtp_ex_sz = src_pack.section("mtp/experts")
            if mtp_ex_sz != layer_bytes:
                raise SystemExit(f"{repack_dense_from}: mtp/experts size {mtp_ex_sz} != planned {layer_bytes}")
        print(
            f"[glm5next] repack-dense mode: reusing NVFP4 experts ({ex_sz / (1 << 30):.2f} GiB) "
            f"from {repack_dense_from.name}",
            flush=True,
        )
    else:
        # Plan NVFP4 routed experts (layers n_dense .. n_main-1)
        # Auto-detect compressed-tensors (weight_packed + weight_global_scale -> invert) vs ModelOpt (weight + weight_scale_2)
        sample_pfx = f"model.language_model.layers.{sparse_layers[0]}.mlp.experts.0.gate_proj"
        if f"{sample_pfx}.weight_packed" in main_idx.t:
            w_suf, s_suf, g_suf, invert_scale = "weight_packed", "weight_scale", "weight_global_scale", True
            print("[glm5next] detected compressed-tensors NVFP4 layout (inverting weight_global_scale)", flush=True)
        elif f"{sample_pfx}.weight" in main_idx.t:
            w_suf, s_suf, g_suf, invert_scale = "weight", "weight_scale", "weight_scale_2", False
            print("[glm5next] detected NVIDIA ModelOpt NVFP4 layout", flush=True)
        else:
            raise SystemExit(f"cannot detect NVFP4 expert layout at {sample_pfx}")

        def build_layer_expert_jobs(layer: int):
            entries = []
            for e in range(n_expert):
                pfx = f"model.language_model.layers.{layer}.mlp.experts.{e}"
                ex = []
                for role, (rows, cols) in zip(ROLES, shapes):
                    wp, wo, wn, wdt, wsh = main_idx.t[f"{pfx}.{role}.{w_suf}"]
                    sp, so, sn, sdt, ssh = main_idx.t[f"{pfx}.{role}.{s_suf}"]
                    gp, go, gn, gdt, _ = main_idx.t[f"{pfx}.{role}.{g_suf}"]
                    if wdt != "U8" or wsh != (rows, cols // 2):
                        raise ValueError(f"{pfx}.{role}.{w_suf}: expected U8 {(rows, cols // 2)}, got {wdt} {wsh}")
                    if sdt != "F8_E4M3" or ssh != (rows, cols // 16):
                        raise ValueError(f"{pfx}.{role}.{s_suf}: expected F8_E4M3 {(rows, cols // 16)}, got {sdt} {ssh}")
                    if gdt != "F32":
                        raise ValueError(f"{pfx}.{role}.{g_suf}: expected F32, got {gdt}")
                    ex.append(((str(wp), wo, wn, wsh), (str(sp), so, sn, ssh), (str(gp), go, gn, invert_scale)))
                entries.append(ex)
            return entries

        # Pre-validate all expert tensors exist before writing a single byte
        print(f"[glm5next] validating {len(sparse_layers) * n_expert * 3} routed NVFP4 expert linears ...", flush=True)
        for l in sparse_layers:
            for e in range(n_expert):
                pfx = f"model.language_model.layers.{l}.mlp.experts.{e}"
                for role in ROLES:
                    for suf in (w_suf, s_suf, g_suf):
                        k = f"{pfx}.{role}.{suf}"
                        if k not in main_idx.t:
                            raise SystemExit(f"missing expert tensor: {k}")

    # Build gguf_kv (and extract tokenizer/* unless copying verbatim from repack_dense_from)
    kv = build_gguf_kv(ck_dir, cfg, gen, name, has_mtp)
    basalt_tokenizer = None
    if src_pack is None:
        import tokenizer as basalt_tokenizer

    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".partial")
    partial.unlink(missing_ok=True)

    # Precompute offsets for gguf section (32-byte aligned)
    gguf_total = 0
    gpu_dense_total = 0
    for it in gguf_items:
        it["offset"] = gguf_total
        pad = (-it["bytes"]) % ALIGN
        it["pad"] = pad
        gguf_total += it["bytes"] + pad
        if it["gguf_name"] != "token_embd.weight":
            gpu_dense_total += it["bytes"]

    # Precompute offsets for mtp/dense pool (32-byte aligned)
    mtp_dense_total = 0
    for it in mtp_pool_items:
        it["offset"] = mtp_dense_total
        pad = (-it["bytes"]) % ALIGN
        it["pad"] = pad
        mtp_dense_total += it["bytes"] + pad
        gpu_dense_total += it["bytes"]

    print(
        f"[glm5next] plan (dense_quant={dense_quant}): gguf={gguf_total / (1 << 30):.3f} GiB "
        f"(GPU dense={gpu_dense_total / (1 << 20):.1f} MiB, {len(gguf_items)} tensors), "
        f"experts={total_experts_bytes / (1 << 30):.3f} GiB ({len(sparse_layers)} layers x {n_expert}), "
        f"mtp={'yes' if has_mtp else 'no'}, workers={workers}",
        flush=True,
    )

    w = ModelWriter(str(partial))
    ok = False
    try:
        # 1. tokenizer/*
        if src_pack is not None:
            for sec_name in sorted(src_pack.names()):
                if sec_name.startswith("tokenizer/"):
                    w.add_bytes(sec_name, src_pack.read(sec_name))
        else:
            with tempfile.TemporaryDirectory() as td:
                td_path = pathlib.Path(td)
                basalt_tokenizer.extract_metadata(kv, td_path)
                for p in sorted((td_path / "tokenizer").iterdir()):
                    if p.is_file():
                        w.add_bytes("tokenizer/" + p.name, p.read_bytes())
        print(f"[glm5next] wrote tokenizer/* ({time.monotonic() - t0:.1f}s)", flush=True)

        # 2. gguf section (parallelized encoding with bounded in-flight memory)
        def _encode_one(it: dict) -> tuple[bytes, int]:
            idx_obj = main_idx if it["src"] == "main" else mtp_idx
            return encode_tensor(it, idx_obj, tc), it["pad"]

        def gguf_chunks() -> Iterator[bytes]:
            done = 0
            gguf_workers = min(workers, 12)
            for data, pad in _bounded_thread_map(_encode_one, gguf_items, gguf_workers, max_inflight=min(gguf_workers, 8)):
                yield data
                if pad:
                    yield b"\0" * pad
                done += 1
                if done % 150 == 0 or done == len(gguf_items):
                    print(f"  [gguf] {done}/{len(gguf_items)} tensors ({time.monotonic() - t0:.1f}s)", flush=True)

        w.add_chunks("gguf", gguf_chunks())
        print(f"[glm5next] wrote gguf ({gguf_total / (1 << 30):.3f} GiB, {time.monotonic() - t0:.1f}s)", flush=True)

        # 3. dense & dense.index (all main tensors served from gguf section -> kind-0 rows, empty pool)
        dense_rows = []
        for it in gguf_items:
            if it["src"] != "main":
                continue
            ne0 = int(it["shape"][0])
            ne1 = math.prod(int(d) for d in it["shape"][1:]) if len(it["shape"]) > 1 else 0
            blck = TYPE_BLOCK_ELEMS.get(it["dtype_id"], 32)
            dense_rows.append([it["gguf_name"], "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), str(it["dtype_id"]), "0", str(blck)] + ["0"] * 7)
        dense_idx_txt = (
            "# dense index v3\n"
            f"# align {ALIGN} pool 0 tensors {len(dense_rows)}\n"
            + "".join(" ".join(r) + "\n" for r in dense_rows)
        ).encode("utf-8")
        w.add_bytes("dense", b"")
        w.add_bytes("dense.index", dense_idx_txt)

        # 4. experts & experts.layout
        if src_pack is not None:
            ex_off, ex_sz = src_pack.section("experts")
            print(f"[glm5next] copying experts ({ex_sz / (1 << 30):.3f} GiB) from {repack_dense_from.name} ...", flush=True)
            w.add_file("experts", str(repack_dense_from), ex_off, ex_sz)
            w.add_bytes("experts.layout", src_pack.read("experts.layout"))
            print(f"[glm5next] copied experts ({ex_sz / (1 << 30):.3f} GiB, {time.monotonic() - t0:.1f}s)", flush=True)
        else:
            def all_expert_jobs():
                for l in sparse_layers:
                    entries = build_layer_expert_jobs(l)
                    for s in range(0, n_expert, EXPERTS_PER_JOB):
                        yield entries[s:s + EXPERTS_PER_JOB]

            total_jobs = len(sparse_layers) * ((n_expert + EXPERTS_PER_JOB - 1) // EXPERTS_PER_JOB)

            def expert_chunks() -> Iterator[bytes]:
                done_jobs = 0
                for res in _bounded_thread_map(_nvfp4_expert_worker, all_expert_jobs(), workers, max_inflight=workers * 2):
                    if isinstance(res, str):
                        raise RuntimeError(res)
                    yield res
                    done_jobs += 1
                    if done_jobs % 36 == 0 or done_jobs == total_jobs:
                        pct = 100.0 * done_jobs / total_jobs
                        print(f"  [experts] {done_jobs}/{total_jobs} batches ({pct:.1f}%, {time.monotonic() - t0:.1f}s)", flush=True)

            w.add_chunks("experts", expert_chunks())
            if w.entries[-1][2] != total_experts_bytes:
                raise RuntimeError(f"experts bytes mismatch: wrote {w.entries[-1][2]}, planned {total_experts_bytes}")

            layout_lines = [f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {total_experts_bytes})"]
            for i, l in enumerate(sparse_layers):
                layout_lines.append(f"{l} {GGML_NVFP4} {GGML_NVFP4} {i * layer_bytes} {blob_bytes}")
            w.add_bytes("experts.layout", ("\n".join(layout_lines) + "\n").encode("utf-8"))
            print(f"[glm5next] wrote experts ({total_experts_bytes / (1 << 30):.3f} GiB, {time.monotonic() - t0:.1f}s)", flush=True)

        # 5. MTP sections (blk.45)
        mtp_meta = None
        if has_mtp and mtp_idx is not None:
            dl = n_main

            def mtp_dense_chunks() -> Iterator[bytes]:
                for it in mtp_pool_items:
                    yield encode_tensor(it, mtp_idx, tc)
                    if it["pad"]:
                        yield b"\0" * it["pad"]

            w.add_chunks("mtp/dense", mtp_dense_chunks())

            # mtp/dense.index: kind-2 rows for F32 pool tensors, kind-0 rows for quantized blk.45 tensors in gguf
            mtp_rows = []
            for it in mtp_pool_items:
                ne0 = int(it["shape"][0])
                ne1 = math.prod(int(d) for d in it["shape"][1:]) if len(it["shape"]) > 1 else 0
                mtp_rows.append([
                    it["gguf_name"], "0", "2", str(it["offset"]), str(it["bytes"]),
                    str(it["offset"]), str(it["bytes"]), str(ne0), str(ne1),
                    "0", "0", "1",
                ] + ["0"] * 7)
            for it in gguf_items:
                if it["src"] != "mtp":
                    continue
                ne0 = int(it["shape"][0])
                ne1 = math.prod(int(d) for d in it["shape"][1:]) if len(it["shape"]) > 1 else 0
                blck = TYPE_BLOCK_ELEMS.get(it["dtype_id"], 32)
                mtp_rows.append([
                    it["gguf_name"], "0", "0", "0", "0", "0", "0", str(ne0), str(ne1),
                    str(it["dtype_id"]), "0", str(blck),
                ] + ["0"] * 7)
            mtp_idx_txt = (
                "# dense index v3\n"
                f"# align {ALIGN} pool {mtp_dense_total} tensors {len(mtp_rows)}\n"
                + "".join(" ".join(r) + "\n" for r in mtp_rows)
            ).encode("utf-8")
            w.add_bytes("mtp/dense.index", mtp_idx_txt)

            if src_pack is not None:
                mtp_off, mtp_sz = src_pack.section("mtp/experts")
                w.add_file("mtp/experts", str(repack_dense_from), mtp_off, mtp_sz)
                w.add_bytes("mtp/experts.layout", src_pack.read("mtp/experts.layout"))
            else:
                # MTP routed experts: FP8 block [128,128] -> NVFP4
                mtp_entries = []
                for e in range(n_expert):
                    pfx = f"model.language_model.layers.{dl}.mlp.experts.{e}"
                    ex = []
                    for role in ROLES:
                        wp, wo, wn, wdt, wsh = mtp_idx.t[f"{pfx}.{role}.weight"]
                        sk = f"{pfx}.{role}.weight_scale"
                        if sk in mtp_idx.t:
                            sp, so, sn, sdt, ssh = mtp_idx.t[sk]
                        else:
                            sp, so, sn, sdt, ssh = wp, 0, 0, "", ()
                        ex.append(((str(wp), wo, wn, wdt, wsh), (str(sp), so, sn, sdt, ssh)))
                    mtp_entries.append(ex)

                mtp_job_list = [mtp_entries[s:s + EXPERTS_PER_JOB] for s in range(0, n_expert, EXPERTS_PER_JOB)]

                def mtp_expert_chunks() -> Iterator[bytes]:
                    for res in _bounded_thread_map(_mtp_fp8_expert_worker, mtp_job_list, workers, max_inflight=workers * 2):
                        if isinstance(res, str):
                            raise RuntimeError(res)
                        yield res

                w.add_chunks("mtp/experts", mtp_expert_chunks())
                mtp_layout = (
                    f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {layer_bytes})\n"
                    f"{dl} {GGML_NVFP4} {GGML_NVFP4} 0 {blob_bytes}\n"
                ).encode("utf-8")
                w.add_bytes("mtp/experts.layout", mtp_layout)
            mtp_meta = {
                "source": "safetensors-fp8-to-nvfp4",
                "layers": [dl],
                "sections": ["mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/experts.layout"],
                "experts": {"layers": [dl], "gate_type_id": GGML_NVFP4, "down_type_id": GGML_NVFP4, "bytes": layer_bytes},
            }
            print(f"[glm5next] wrote mtp/* ({layer_bytes / (1 << 30):.3f} GiB, {time.monotonic() - t0:.1f}s)", flush=True)

        # 6. meta
        P = "glm5-next."
        geo = {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}
        tensors_meta = {
            it["gguf_name"]: {
                "type": TYPE_NAME[it["dtype_id"]],
                "type_id": it["dtype_id"],
                "shape": it["shape"],
                "bytes": it["bytes"],
                "offset": it["offset"],
            }
            for it in gguf_items
        }
        all_sources = main_shards + ([mtp_path] if has_mtp else [])
        meta = {
            "format": "basalt",
            "version": 2,
            "name": name,
            "arch": "glm5next",
            "geometry": geo,
            "converter": {"tool": "convert_glm5next_nvfp4.py", "dense_quant": dense_quant},
            "sources": [{"path": p.name, "size": p.stat().st_size, "fingerprint": fingerprint(p)} for p in all_sources],
            "gguf_kv": kv,
            "tensors": tensors_meta,
            "license": {"name": "MIT", "text": MIT_LICENSE},
            "mtp": mtp_meta,
            "vision": None,
        }
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except Exception:
                pass
            partial.unlink(missing_ok=True)

    if out_path.exists():
        out_path.unlink()
    os.replace(partial, out_path)
    print(f"[glm5next] DONE: {out_path} ({out_path.stat().st_size / (1 << 30):.3f} GiB) in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert GLM-5.3-Flash / GLM-Steam NVFP4 safetensors directly to .basalt")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint directory (config.json, safetensors, tokenizer.json)")
    ap.add_argument("--out", required=True, help="Output .basalt path")
    ap.add_argument("--name", default="GLM-Steam-320B-A18B-v2 NVFP4", help="Pack display name")
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 8, 16), help="Worker threads for packing")
    ap.add_argument("--dense-quant", choices=("q5", "q4", "q8"), default="q5",
                    help="Dense projection quant profile: q5 (default, Q5_K/Q6_K), q4 (Q4_K attn + Q5_K FFN), q8 (all Q8_0)")
    ap.add_argument("--repack-dense-from", default=None,
                    help="Existing .basalt pack to stream-copy NVFP4 experts & MTP experts from (re-quantizes dense only)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output file")
    args = ap.parse_args()
    build_pack(
        pathlib.Path(args.checkpoint),
        pathlib.Path(args.out),
        args.name,
        max(1, args.workers),
        args.force,
        dense_quant=args.dense_quant,
        repack_dense_from=pathlib.Path(args.repack_dense_from) if args.repack_dense_from else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
