"""End-to-end tests of the weight-pack converters (ISTA GGUF -> Basalt pack, Muse Q8_0 GGUF -> NVFP4) on tiny models."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ai_station.engines import basalt_ista, betta
from tests import basalt_tools
from tests.basalt_tools.model_file import ModelFile
from tests.test_cyber_basalt import _write_fake_basalt_pack, _write_fake_safetensors

try:
    import numpy as np
except ImportError:
    np = None

NO_NUMPY = "NumPy not installed; the converters only run under Basalt's Python, which bundles it"

# Tiny Qwen4 geometry. Projections are WIDTH wide; SSM has K_HEADS key heads and V_HEADS value heads of HEAD rows.
WIDTH, HEAD, K_HEADS, V_HEADS, LOWRANK, HC_COUNT, N_EXPERT = 64, 32, 2, 4, 32, 4, 34
QK_ROWS, V_ROWS = 2 * K_HEADS * HEAD, V_HEADS * HEAD
# Value head j takes HF block (j % K_HEADS) * (V_HEADS // K_HEADS) + j // K_HEADS.
HEAD_ORDER = (0, 2, 1, 3)
MTP_FF = 128
TYPE_ID = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "Q4_K": 12, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ4_XS": 23,
           "BF16": 30}
BLOCK = {"Q4_0": (32, 18), "Q8_0": (32, 34), "Q4_K": (256, 144), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
         "IQ4_XS": (256, 136)}
DENSE_KIND = {"BF16": "4", "F16": "5", "F32": "2"}


def _write_gguf(path: Path, kv: dict, tensors: list[tuple[str, list[int], str, bytes]]) -> None:
    def text(s: str) -> bytes:
        return struct.pack("<Q", len(s.encode())) + s.encode()

    def value(v) -> tuple[int, bytes]:
        if isinstance(v, int):
            return 4, struct.pack("<I", v)
        if isinstance(v, float):
            return 6, struct.pack("<f", v)
        if isinstance(v, str):
            return 8, text(v)
        items = [value(x) for x in v]
        return 9, struct.pack("<IQ", items[0][0], len(items)) + b"".join(raw for _, raw in items)

    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for key, v in kv.items():
        vt, raw = value(v)
        head += text(key) + struct.pack("<I", vt) + raw
    data = bytearray()
    for name, dims, type_name, raw in tensors:
        data += bytes(-len(data) % 32)
        head += text(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, TYPE_ID[type_name], len(data))
        data += raw
    head += bytes(-len(head) % 32)
    path.write_bytes(bytes(head + data))


def _values(rng, *shape):
    """Floats that F32, F16 and BF16 all hold exactly, so float conversions can be compared bit for bit."""
    return rng.integers(-127, 128, size=shape).astype(np.float32) / 128


def _bf16(x) -> bytes:
    return (np.ascontiguousarray(x, dtype="<f4").view("<u4") >> 16).astype("<u2").tobytes()


def _from_bf16(raw: bytes):
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def _floats(raw: bytes, type_name: str):
    if type_name == "BF16":
        return _from_bf16(raw)
    return np.frombuffer(raw, dtype="<f2" if type_name == "F16" else "<f4").astype(np.float32)


def _encode(x, type_name: str) -> bytes:
    if type_name == "BF16":
        return _bf16(x)
    return np.ascontiguousarray(x, dtype="<f2" if type_name == "F16" else "<f4").tobytes()


def _random_blocks(rng, type_name: str, count: int) -> bytes:
    """Opaque bytes of the size `count` elements take; for tensors the converter must copy untouched."""
    elements, size = BLOCK[type_name]
    return rng.integers(0, 256, size=count // elements * size, dtype=np.uint8).tobytes()


def _q8_source(rng, count: int):
    """Q8_0 blocks and the values they stand for."""
    blocks = np.zeros(count // 32, dtype=[("d", "<f2"), ("q", "i1", 32)])
    blocks["d"] = 2.0 ** -rng.integers(6, 10, size=len(blocks))
    blocks["q"] = rng.integers(-127, 128, size=(len(blocks), 32))
    return blocks.tobytes(), (blocks["d"].astype(np.float32)[:, None] * blocks["q"]).ravel()


def _decode_q8(raw: bytes):
    blocks = np.frombuffer(raw, dtype=[("d", "<f2"), ("q", "i1", 32)])
    return (blocks["d"].astype(np.float32)[:, None] * blocks["q"]).ravel()


def _q4_0_source(rng, count: int):
    nibbles = rng.integers(0, 16, size=(count // 32, 32)).astype(np.uint8)
    blocks = np.zeros((len(nibbles), 18), dtype=np.uint8)
    blocks[:, :2] = np.frombuffer(np.float16(0.125).tobytes(), dtype=np.uint8)
    blocks[:, 2:] = nibbles[:, :16] | (nibbles[:, 16:] << 4)
    return blocks.tobytes(), ((nibbles.astype(np.float32) - 8) * 0.125).ravel()


def _q4_k_source(rng, count: int):
    """Q4_K blocks with random 6-bit scales and minima, decoded here element by element as ggml lays them out."""
    raw, values = bytearray(), []
    for _ in range(count // 256):
        d, dmin = 0.015625, 0.0078125
        head = rng.integers(0, 256, size=12)
        quants = rng.integers(0, 256, size=128)
        raw += struct.pack("<ee", d, dmin) + bytes(head.astype(np.uint8)) + bytes(quants.astype(np.uint8))
        for sub in range(8):
            if sub < 4:
                scale, low = head[sub] & 63, head[sub + 4] & 63
            else:
                scale = (head[sub + 4] & 15) | ((head[sub - 4] >> 6) << 4)
                low = (head[sub + 4] >> 4) | ((head[sub] >> 6) << 4)
            group, shift = sub // 2, 4 * (sub % 2)
            values += [d * int(scale) * ((int(quants[32 * group + i]) >> shift) & 15) - dmin * int(low)
                       for i in range(32)]
    return bytes(raw), np.array(values, dtype=np.float32)


def _ternary_q4_k(rng, count: int):
    """Q4_K blocks whose values are exactly {-1, 0, 1, 2} * step, which Basalt's Q2_0 must hold without error."""
    codes = rng.integers(-1, 3, size=(count // 256, 256))
    codes[:, ::64] = 2  # Every Q2_0 block reaches its maximum, which fixes its step.
    steps = 2.0 ** -rng.integers(1, 4, size=len(codes))
    raw = bytearray()
    for code, step in zip(codes, steps):
        quants = (code + 1).reshape(4, 2, 32).astype(np.uint8)
        raw += struct.pack("<ee", step, step) + bytes([1] * 8 + [0x11] * 4)
        raw += (quants[:, 0] | quants[:, 1] << 4).tobytes()
    return bytes(raw), (codes * steps[:, None]).astype(np.float32).ravel()


def _decode_q2_blob(blob: bytes, ff: int):
    """One MTP expert: interleaved gate/up codes, down codes, then their fp16 steps."""
    codes_gu, codes_d = 2 * ff * (WIDTH // 64) * 16, WIDTH * (ff // 64) * 16
    at = 0

    def take(n: int):
        nonlocal at
        at += n
        return np.frombuffer(blob[at - n:at], dtype=np.uint8)

    def decode(codes, steps):
        codes = codes.reshape(-1, 16)
        unpacked = np.stack([(codes >> shift) & 3 for shift in (0, 2, 4, 6)], axis=2).reshape(len(codes), 64)
        return (unpacked.astype(np.float32) - 1) * np.frombuffer(steps.tobytes(), dtype="<f2")[:, None]

    gu_codes, d_codes = take(codes_gu), take(codes_d)
    gu = decode(gu_codes, take(codes_gu // 8)).reshape(2 * ff, WIDTH)
    down = decode(d_codes, take(codes_d // 8)).reshape(WIDTH, ff)
    assert at == len(blob), f"MTP expert blob: {len(blob)} bytes, layout takes {at}"
    return gu[0::2], gu[1::2], down


class _Tensor:
    """A main-layer tensor after llama.cpp's merged views are split: its source bytes and dense pool form."""

    def __init__(self, cols: int, rows: int, src: str, raw: bytes, values=None, dense: str = "", q8: bool = False):
        self.dims = [cols, rows] if rows else [cols]
        self.src, self.raw, self.values, self.dense, self.q8 = src, raw, values, dense, q8


class _IstaModel:
    """Two main layers over two shards, a PLE shard and, with `mtp`, a third nextn layer."""

    def __init__(self, root: Path, *, mtp: bool = True, mixed: bool = True):
        rng = np.random.default_rng(7)
        self.layers = 2
        self.tensors: dict[str, _Tensor] = {}
        self.experts: dict[str, tuple[str, bytes]] = {}
        self.mtp: dict[str, object] = {}
        self.mtp_experts: dict[str, object] = {}
        shard1: list = []
        shard2: list = []

        def add(shard, name, cols, rows, src, *, dense="", q8=False, pair=None):
            count = cols * max(rows, 1)
            if pair is not None:
                raw, values = pair
            elif src in ("F32", "BF16"):
                values = _values(rng, count)
                raw = _encode(values, src)
            elif src == "Q8_0":
                raw, values = _q8_source(rng, count)
            else:
                raw, values = _random_blocks(rng, src, count), None
            self.tensors[name] = _Tensor(cols, rows, src, raw, values, dense, q8)
            if shard is not None:
                shard.append((name, self.tensors[name].dims, src, raw))

        def merged(shard, layer, name, src, parts):
            for part, rows, dense, q8 in parts:
                add(None, f"blk.{layer}.{part}.weight", WIDTH, rows, src, dense=dense, q8=q8)
            names = [f"blk.{layer}.{part}.weight" for part, *_ in parts]
            shard.append((f"blk.{layer}.{name}.weight", [WIDTH, sum(rows for _, rows, _, _ in parts)], src,
                          b"".join(self.tensors[n].raw for n in names)))

        def qkv_gate(shard, layer, src, q8):
            merged(shard, layer, "attn_qkv_gate", src,
                   [("attn_qkv", QK_ROWS + V_ROWS, "", q8), ("attn_gate", V_ROWS, "", q8)])

        add(shard1, "token_embd.weight", WIDTH, 8, "Q8_0")
        add(shard1, "output_norm.weight", WIDTH, 0, "F32", dense="F32")
        add(shard1, "output_hc_down.weight", WIDTH, LOWRANK, "BF16", dense="BF16")
        add(shard1, "output_hc_up.weight", WIDTH, LOWRANK, "BF16", dense="BF16")

        qkv_gate(shard1, 0, "Q8_0", False)
        # Ties must round to even, anything above a tie must round up.
        ties = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8, -(1 + 2 ** -8), 1 + 2 ** -8 + 2 ** -20], dtype=np.float32)
        beta = np.resize(ties, V_HEADS * WIDTH)
        alpha = _values(rng, V_HEADS * WIDTH)
        add(None, "blk.0.ssm_beta.weight", WIDTH, V_HEADS, "F32", dense="BF16", pair=(_encode(beta, "F32"), beta))
        add(None, "blk.0.ssm_alpha.weight", WIDTH, V_HEADS, "F32", dense="BF16", pair=(_encode(alpha, "F32"), alpha))
        shard1.append(("blk.0.ssm_beta_alpha.weight", [WIDTH, 2 * V_HEADS], "F32",
                       self.tensors["blk.0.ssm_beta.weight"].raw + self.tensors["blk.0.ssm_alpha.weight"].raw))
        for path, src in (("attn", "BF16"), ("ffn", "F32")):
            merged(shard1, 0, f"hc_{path}_down_inject", src,
                   [(f"hc_{path}_down", LOWRANK, "BF16", False), (f"hc_{path}_inject", HC_COUNT, "BF16", False)])
            add(shard1, f"blk.0.hc_{path}_up.weight", WIDTH, LOWRANK, "BF16", dense="BF16")
        add(shard1, "blk.0.attn_q_norm.weight", WIDTH, 0, "F32", dense="F32")
        add(shard1, "blk.0.attn_q.weight", WIDTH, WIDTH, "IQ4_XS")
        add(shard1, "blk.0.attn_k.weight", WIDTH, WIDTH, "BF16", q8=True)
        add(shard1, "blk.0.attn_v.weight", WIDTH, WIDTH, "BF16", q8=True)
        add(shard1, "blk.0.ssm_out.weight", V_ROWS, WIDTH, "IQ4_XS")
        add(shard1, "blk.0.ssm_conv1d.weight", 4, QK_ROWS + V_ROWS, "Q4_0", dense="F32",
            pair=_q4_0_source(rng, 4 * (QK_ROWS + V_ROWS)))
        add(shard1, "blk.0.ssm_a", V_HEADS, 0, "F32", dense="F32")
        add(shard1, "blk.0.ple_conv1d.weight", 4, WIDTH, "F32", dense="F16")
        add(shard1, "blk.0.indexer.q_proj.weight", WIDTH, 4, "Q4_K", dense="BF16", pair=_q4_k_source(rng, 4 * WIDTH))
        add(shard1, "blk.0.indexer.k_proj.weight", WIDTH, 2, "F32", dense="BF16")

        qkv_gate(shard2, 1, "F32", True)
        add(shard2, "blk.1.attn_k.weight", WIDTH, WIDTH, "BF16", q8=True)
        add(shard2, "blk.1.hc_attn_up.weight", WIDTH, LOWRANK, "BF16", dense="BF16")

        expert_types = (("IQ3_XXS", "IQ3_XXS", "IQ3_XXS"),
                        ("IQ3_XXS", "IQ2_XS", "Q4_K") if mixed else ("IQ3_XXS", "IQ3_XXS", "IQ3_XXS"))
        for layer, (shard, types) in enumerate(zip((shard1, shard2), expert_types)):
            for role, src in zip(("gate", "up", "down"), types):
                name = f"blk.{layer}.ffn_{role}_exps.weight"
                raw = _random_blocks(rng, src, WIDTH * WIDTH * N_EXPERT)
                self.experts[name] = (src, raw)
                shard.append((name, [WIDTH, WIDTH, N_EXPERT], src, raw))

        # The main shard's PLE table loses against the one from the PLE shard.
        shard1.append(("per_layer_token_embd.weight", [WIDTH, 8], "Q8_0", _q8_source(rng, WIDTH * 8)[0]))
        ple: list = []
        add(ple, "per_layer_token_embd.weight", WIDTH, 8, "Q8_0")

        if mtp:
            self._add_mtp(rng, shard2)

        self.metadata = {
            "general.architecture": "qwen4exp",
            "general.name": "tiny",
            "qwen4exp.block_count": 3 if mtp else 2,
            "qwen4exp.expert_count": N_EXPERT,
            "qwen4exp.ssm.state_size": HEAD,
            "qwen4exp.ssm.group_count": K_HEADS,
            "qwen4exp.ssm.time_step_rank": V_HEADS,
            "qwen4exp.hyper_connection.low_rank": LOWRANK,
            "qwen4exp.hyper_connection.count": HC_COUNT,
            "qwen4exp.indexer.head_count": 2,
            "qwen4exp.indexer.head_dim": 2,
            "qwen4exp.attention.per_layer": [8, 9, 10] if mtp else [8, 9],
            "qwen4exp.unbounded": float("inf"),
            "split.count": 2,
            "tokenizer.ggml.tokens": ["a", "b", "ab"],
            "tokenizer.ggml.merges": ["a b"],
        }
        if mtp:
            self.metadata["qwen4exp.nextn_predict_layers"] = 1

        self.root = root
        self.shard1 = root / "tiny-00001-of-00002.gguf"
        self.shard2 = root / "tiny-00002-of-00002.gguf"
        self.ple = root / "ple.gguf"
        _write_gguf(self.shard1, self.metadata, shard1)
        _write_gguf(self.shard2, {"split.no": 1}, shard2)
        _write_gguf(self.ple, {}, ple)
        self.basalt_root = basalt_tools.install(root / "basalt")
        vocab = self.basalt_root / "data" / "draft-vocab" / "qwen4-mtp.txt"
        vocab.parent.mkdir(parents=True)
        vocab.write_text("# draft ids\n5 1 4\n\n 2\n", encoding="utf-8")

    def _add_mtp(self, rng, shard: list) -> None:
        def add(suffix: str, cols: int, rows: int, src: str = "F32"):
            count = cols * max(rows, 1)
            if src == "Q8_0":
                raw, values = _q8_source(rng, count)
            else:
                values = _values(rng, count)
                raw = _encode(values, src)
            self.mtp[suffix] = values.reshape(rows, cols) if rows else values
            shard.append((f"blk.2.{suffix}", [cols, rows] if rows else [cols], src, raw))

        add("nextn.eh_proj.weight", 4096, WIDTH)
        add("hc_attn_down_inject.weight", WIDTH, 260)
        add("hc_ffn_down_inject.weight", WIDTH, 260, "BF16")
        add("nextn.hc_head_down.weight", WIDTH, 32)
        add("nextn.hc_head_up.weight", WIDTH, 32)
        add("hc_attn_up.weight", WIDTH, 32, "BF16")
        add("hc_ffn_up.weight", WIDTH, 32)
        add("ffn_gate_inp.weight", WIDTH, 4)
        add("ffn_down_shexp.weight", WIDTH, WIDTH, "Q8_0")
        add("ffn_gate_shexp.weight", WIDTH, WIDTH, "BF16")
        add("ffn_up_shexp.weight", WIDTH, WIDTH)
        add("indexer.q_proj.weight", WIDTH, 4)
        add("indexer.k_proj.weight", WIDTH, 2)
        for name in ("attn_k.weight", "attn_output.weight", "attn_q.weight", "attn_v.weight"):
            add(name, WIDTH, WIDTH)
        for name in ("nextn.hc_head_norm", "hc_attn_norm", "ffn_gate_inp_shexp", "hc_ffn_norm", "indexer.k_norm",
                     "indexer.q_norm", "attn_k_norm", "attn_q_norm", "nextn.enorm", "nextn.hnorm"):
            add(name + ".weight", WIDTH, 0)
        for role, cols, rows in (("gate", WIDTH, MTP_FF), ("up", WIDTH, MTP_FF), ("down", MTP_FF, WIDTH)):
            raw, values = _ternary_q4_k(rng, cols * rows * N_EXPERT)
            self.mtp_experts[role] = values.reshape(N_EXPERT, rows, cols)
            shard.append((f"blk.2.ffn_{role}_exps.weight", [cols, rows, N_EXPERT], "Q4_K", raw))

    def mtp_dense(self) -> list[tuple[str, str, object]]:
        """What Basalt's mtp/dense section has to hold, in order."""
        m = {key.removesuffix(".weight"): value for key, value in self.mtp.items()}
        di_a, di_f = m["hc_attn_down_inject"], m["hc_ffn_down_inject"]
        rows = [
            ("fc_embedding", "q8_0", m["nextn.eh_proj"][:, :2048]),
            ("fc_hidden", "q8_0", m["nextn.eh_proj"][:, 2048:]),
            ("hyper_connection_mixer.hc_norm", "f32", m["nextn.hc_head_norm"]),
            ("hyper_connection_mixer.input_mix_weight_down", "bf16", m["nextn.hc_head_down"]),
            ("hyper_connection_mixer.input_mix_weight_up", "bf16", m["nextn.hc_head_up"]),
            ("attn_hyper_connection.block_inject_weight", "bf16", di_a[256:]),
            ("attn_hyper_connection.hc_norm", "f32", m["hc_attn_norm"]),
            ("attn_hyper_connection.input_mix_weight_down", "bf16", di_a[:256]),
            ("attn_hyper_connection.input_mix_weight_up", "bf16", m["hc_attn_up"]),
            ("mlp.gate", "bf16", m["ffn_gate_inp"]),
            ("mlp.shared_expert.down_proj", "q8_0", m["ffn_down_shexp"]),
            ("mlp.shared_expert.gate_proj", "q8_0", m["ffn_gate_shexp"]),
            ("mlp.shared_expert.up_proj", "q8_0", m["ffn_up_shexp"]),
            ("mlp.shared_expert_gate", "bf16", m["ffn_gate_inp_shexp"][None, :]),
            ("mlp_hyper_connection.block_inject_weight", "bf16", di_f[256:]),
            ("mlp_hyper_connection.hc_norm", "f32", m["hc_ffn_norm"]),
            ("mlp_hyper_connection.input_mix_weight_down", "bf16", di_f[:256]),
            ("mlp_hyper_connection.input_mix_weight_up", "bf16", m["hc_ffn_up"]),
            ("self_attn.indexer.index_qk_proj", "q8_0", np.vstack([m["indexer.q_proj"], m["indexer.k_proj"]])),
            ("self_attn.indexer.k_layernorm", "f32", m["indexer.k_norm"]),
            ("self_attn.indexer.q_layernorm", "f32", m["indexer.q_norm"]),
            ("self_attn.k_norm", "f32", m["attn_k_norm"]),
            ("self_attn.k_proj", "q8_0", m["attn_k"]),
            ("self_attn.o_proj", "q8_0", m["attn_output"]),
            ("self_attn.q_norm", "f32", m["attn_q_norm"]),
            ("self_attn.q_proj", "q8_0", m["attn_q"]),
            ("self_attn.v_proj", "q8_0", m["attn_v"]),
            ("pre_fc_norm_embedding", "f32", m["nextn.enorm"]),
            ("pre_fc_norm_hidden", "f32", m["nextn.hnorm"]),
        ]
        return [(name + ".weight", kind, value) for name, kind, value in rows]

    def convert(self, out: Path, **kwargs) -> Path:
        kwargs.setdefault("ple_shard", self.ple)
        with basalt_tools.isolated_imports():
            return basalt_ista.convert_ista_to_basalt(
                self.shard1, self.shard2, out, name="tiny-pack", basalt_root=self.basalt_root, **kwargs)


class _PackAssertions(unittest.TestCase):
    def assert_q8(self, raw: bytes, want) -> None:
        want = np.asarray(want, dtype=np.float32).reshape(-1, 32)
        got = _decode_q8(raw).reshape(-1, 32)
        # Half a code step, plus the fp16 rounding of the step over 127 codes.
        bound = np.abs(want).max(axis=1, keepdims=True) * (0.5 / 127 + 2 ** -11) + 1e-7
        self.assertTrue(np.all(np.abs(got - want) <= bound), f"Q8_0 error {np.abs(got - want).max()}")

    def assert_floats(self, raw: bytes, type_name: str, want) -> None:
        want = np.asarray(want, dtype=np.float32).ravel()
        got = _floats(raw, type_name)
        self.assertEqual(got.size, want.size)
        half_ulp = {"BF16": 2.0 ** -8, "F16": 2.0 ** -11, "F32": 0.0}[type_name]
        self.assertTrue(np.all(np.abs(got - want) <= np.abs(want) * half_ulp), f"{type_name} values differ")

    def dense_rows(self, pack: ModelFile) -> dict[str, list[str]]:
        lines = pack.read("dense.index").decode().splitlines()
        return {line.split()[0]: line.split() for line in lines if not line.startswith("#")}

    def tensor_bytes(self, pack: ModelFile, meta: dict, name: str) -> bytes:
        entry = meta["tensors"][name]
        return pack.read("gguf")[entry["offset"]:entry["offset"] + entry["bytes"]]

    def dense_bytes(self, pack: ModelFile, name: str) -> bytes:
        row = self.dense_rows(pack)[name]
        return pack.read("dense")[int(row[3]):int(row[3]) + int(row[4])]

    def assert_no_output(self, out: Path) -> None:
        self.assertFalse(out.exists(), "a failed conversion left a pack behind")
        self.assertFalse(out.with_name(out.name + ".part").exists(), "a failed conversion left its .part file")


@unittest.skipIf(np is None, NO_NUMPY)
class IstaConversionTests(_PackAssertions):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.model = _IstaModel(cls.root)
        cls.progress: list[tuple[int, int, str]] = []
        cls.checks = 0

        def count() -> bool:
            cls.checks += 1
            return False

        cls.out = cls.model.convert(cls.root / "out" / "tiny.basalt", cancel_check=count,
                                    progress_cb=lambda *event: cls.progress.append(event))
        cls.pack = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.pack.read("meta"))

    def test_header_tokenizer_and_progress(self) -> None:
        self.assertTrue(basalt_ista.verify_pack_header(self.out, min_bytes=65536))
        self.assertFalse(self.out.with_name("tiny.basalt.part").exists())
        self.assertEqual(self.pack.read("tokenizer/vocab.json"), b'["a", "b", "ab"]')
        self.assertEqual(self.pack.read("tokenizer/merges.txt"), b"a b")
        done = [event[0] for event in self.progress]
        self.assertEqual(done, sorted(done))
        total = self.progress[-1][1]
        self.assertEqual(self.progress[-1], (total, total, "Ready"))
        self.assertLessEqual(max(done), total)

    def test_every_tensor_in_the_gguf_section_matches_its_source(self) -> None:
        self.assertEqual(set(self.meta["tensors"]), set(self.model.tensors))
        for name, tensor in self.model.tensors.items():
            with self.subTest(tensor=name):
                entry = self.meta["tensors"][name]
                self.assertEqual(entry["shape"], tensor.dims)
                self.assertEqual(entry["offset"] % 4096, 0)
                raw = self.tensor_bytes(self.pack, self.meta, name)
                if tensor.q8:
                    self.assertEqual((entry["type"], entry["type_id"]), ("Q8_0", 8))
                    self.assertEqual(len(raw), int(np.prod(tensor.dims)) // 32 * 34)
                    self.assert_q8(raw, tensor.values)
                else:
                    self.assertEqual((entry["type"], entry["type_id"]), (tensor.src, TYPE_ID[tensor.src]))
                    self.assertEqual(raw, tensor.raw)

    def test_dense_pool_holds_the_float_forms_and_marks_native_projections(self) -> None:
        rows = self.dense_rows(self.pack)
        self.assertEqual(set(rows), set(self.model.tensors) - {"per_layer_token_embd.weight"})
        end = 0
        for name, row in rows.items():
            tensor = self.model.tensors[name]
            with self.subTest(tensor=name):
                self.assertEqual(len(row), 19)
                self.assertEqual(row[7:9], [str(tensor.dims[0]), str(tensor.dims[1] if len(tensor.dims) > 1 else 0)])
                if not tensor.dense:
                    self.assertEqual((row[2], row[4], row[9]), ("0", "0", "8"))
                    continue
                self.assertEqual((row[2], row[9]), (DENSE_KIND[tensor.dense], "0"))
                self.assertEqual(int(row[3]) % 64, 0)
                self.assertEqual(row[3], row[5])
                self.assertEqual(int(row[3]), end)
                end += int(row[4]) + -int(row[4]) % 64
                raw = self.dense_bytes(self.pack, name)
                if tensor.src == tensor.dense:
                    self.assertEqual(raw, tensor.raw)
                else:
                    self.assert_floats(raw, tensor.dense, tensor.values)
        self.assertEqual(len(self.pack.read("dense")), end)
        ties = np.frombuffer(self.dense_bytes(self.pack, "blk.0.ssm_beta.weight"), dtype="<u2")[:4]
        self.assertEqual(ties.tolist(), [0x3F80, 0x3F82, 0xBF80, 0x3F81])

    def test_experts_are_copied_bit_for_bit_with_their_layout(self) -> None:
        want, layout, offset = bytearray(), [], 0
        for layer in range(self.model.layers):
            parts = [self.model.experts[f"blk.{layer}.ffn_{role}_exps.weight"] for role in ("gate", "up", "down")]
            sizes = [len(raw) // N_EXPERT for _, raw in parts]
            for expert in range(N_EXPERT):
                for (_, raw), size in zip(parts, sizes):
                    want += raw[expert * size:(expert + 1) * size]
            gate, up, down = (TYPE_ID[src] for src, _ in parts)
            layout.append(f"{layer} {gate} {down} {offset} {sum(sizes)} {up}\n")
            offset += sum(sizes) * N_EXPERT
        self.assertEqual(self.pack.read("experts"), bytes(want))
        header = f"# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert {N_EXPERT}, total {offset})\n"
        self.assertEqual(self.pack.read("experts.layout").decode(), header + "".join(layout))

    def test_hc8_copies_follow_the_engine_order_and_match_their_matrices(self) -> None:
        names = [f"blk.0.hc_{path}_{kind}.weight" for path in ("attn", "ffn") for kind in ("down", "up", "inject")]
        names += ["blk.1.hc_attn_up.weight", "output_hc_down.weight", "output_hc_up.weight"]
        want = [(name, self.model.tensors[name].values.reshape(-1, WIDTH)) for name in names]
        want += [(f"mtp.{name}", value) for name, kind, value in self.model.mtp_dense()
                 if kind == "bf16" and "hyper_connection" in name]
        section = self.pack.read("hc8")
        magic, version, count = struct.unpack_from("<8sII", section)
        self.assertEqual((magic, version, count), (b"BASALTH8", 1, len(want)))
        for index, (name, matrix) in enumerate(want):
            with self.subTest(tensor=name):
                entry = struct.unpack_from("<128sIIIIQQ", section, 16 + index * 160)
                raw_name, rows, cols, step_cols, _, at, size = entry
                self.assertEqual(raw_name.rstrip(b"\0").decode(), name)
                self.assertEqual((rows, cols), matrix.shape)
                self.assertEqual(at % 256, 0)
                self.assertEqual(size, rows * cols + rows * step_cols * 2)
                codes = np.frombuffer(section, dtype=np.int8, count=rows * cols, offset=at)
                steps = np.frombuffer(section, dtype="<f2", count=rows * step_cols, offset=at + rows * cols)
                steps = steps.reshape(rows, step_cols)[:, :cols // 32].astype(np.float32)
                groups = matrix.reshape(rows, cols // 32, 32)
                got = codes.reshape(groups.shape).astype(np.float32) * steps[:, :, None]
                bound = np.abs(groups).max(axis=2, keepdims=True) * (0.5 / 127 + 2 ** -10) + 1e-7
                self.assertTrue(np.all(np.abs(got - groups) <= bound))

    def test_mtp_drafter_is_extracted_from_the_nextn_layer(self) -> None:
        index = [line.split() for line in self.pack.read("mtp/dense.index").decode().splitlines()]
        dense = self.pack.read("mtp/dense")
        want = self.model.mtp_dense()
        self.assertEqual([row[0] for row in index], [name for name, _, _ in want])
        for row, (name, kind, value) in zip(index, want):
            with self.subTest(tensor=name):
                shape = value.shape if value.ndim == 2 else (1, value.size)
                at, size = int(row[4]), int(row[5])
                self.assertEqual((row[1], int(row[2]), int(row[3])), (kind, *shape))
                self.assertEqual(at % 256, 0)
                raw = dense[at:at + size]
                if kind == "q8_0":
                    self.assert_q8(raw, value)
                else:
                    self.assert_floats(raw, kind.upper(), value)
        blobs = self.pack.read("mtp/experts")
        size = len(blobs) // N_EXPERT
        for expert in range(N_EXPERT):
            with self.subTest(expert=expert):
                decoded = _decode_q2_blob(blobs[expert * size:(expert + 1) * size], MTP_FF)
                for role, got in zip(("gate", "up", "down"), decoded):
                    np.testing.assert_array_equal(got, self.model.mtp_experts[role][expert], err_msg=role)
        self.assertEqual(np.frombuffer(self.pack.read("mtp/draft_vocab"), dtype="<i4").tolist(), [5, 1, 4, 2])

    def test_meta_is_consistent_with_the_pack(self) -> None:
        kv = self.meta["gguf_kv"]
        self.assertEqual(kv["qwen4exp.block_count"], 2)
        self.assertNotIn("qwen4exp.nextn_predict_layers", kv)
        self.assertEqual(kv["qwen4exp.attention.per_layer"], [8, 9])
        self.assertEqual(kv["qwen4exp.unbounded"], "inf")
        self.assertEqual((self.meta["format"], self.meta["version"], self.meta["name"]), ("basalt", 2, "tiny-pack"))
        self.assertEqual(self.meta["sources"], [{"file": p.name, "bytes": p.stat().st_size}
                                                for p in (self.model.shard1, self.model.shard2, self.model.ple)])
        self.assertEqual(self.meta["mtp"], {"expert_format": "q2_0", "draft_vocab": True, "dense": {"tuning": None},
                                            "from": f"{self.model.shard1.name} blk.2"})
        converted = {row["name"]: row["dst_type"] for row in self.meta["conversions"]["tensors"]
                     if row["dst_type"] == "Q8_0"}
        self.assertEqual(set(converted), {name for name, t in self.model.tensors.items() if t.q8})
        for absent in ("overrides", "dflash2", "vision", "sections_from"):
            self.assertNotIn(absent, self.meta)

    def test_cancellation_leaves_no_output_and_keeps_an_earlier_pack(self) -> None:
        for stop_at in (1, self.checks // 2, self.checks):
            with self.subTest(check=stop_at, of=self.checks):
                seen = 0

                def cancel(stop_at: int = stop_at) -> bool:
                    nonlocal seen
                    seen += 1
                    return seen >= stop_at

                out = self.root / f"cancel-{stop_at}.basalt"
                with self.assertRaises(InterruptedError):
                    self.model.convert(out, cancel_check=cancel)
                self.assert_no_output(out)
        earlier = self.root / "earlier.basalt"
        earlier.write_bytes(b"earlier pack")
        with self.assertRaises(InterruptedError):
            self.model.convert(earlier, cancel_check=lambda: True)
        self.assertEqual(earlier.read_bytes(), b"earlier pack")

    def test_wrong_or_missing_input_raises_without_output(self) -> None:
        other = self.root / "other.gguf"
        _write_gguf(other, {"general.architecture": "llama"}, [])
        junk = self.root / "junk.gguf"
        junk.write_bytes(b"not a model")
        cut = self.root / "cut.gguf"
        cut.write_bytes(self.model.shard2.read_bytes()[:self.model.shard2.stat().st_size // 2])
        out = self.root / "bad.basalt"
        cases = ((self.root / "missing.gguf", None, FileNotFoundError), (junk, None, ValueError),
                 (other, None, ValueError), (self.model.shard1, cut, (ValueError, OSError)))
        for shard1, shard2, error in cases:
            with self.subTest(shard1=shard1.name), basalt_tools.isolated_imports():
                with self.assertRaises(error):
                    basalt_ista.convert_ista_to_basalt(shard1, shard2, out, name="x",
                                                       basalt_root=self.model.basalt_root)
                self.assert_no_output(out)


    def test_shard_that_lost_whole_expert_blocks_is_rejected(self) -> None:
        # The rest still divides evenly by the expert count, so only the byte count reveals the loss.
        with tempfile.TemporaryDirectory() as tmp:
            model = _IstaModel(Path(tmp), mtp=False, mixed=False)
            os.truncate(model.shard2, model.shard2.stat().st_size - N_EXPERT * BLOCK["IQ3_XXS"][1])
            out = Path(tmp) / "short.basalt"
            with self.assertRaisesRegex(ValueError, "is truncated: blk.1.ffn_down_exps"):
                model.convert(out)
            self.assert_no_output(out)


@unittest.skipIf(np is None, NO_NUMPY)
class IstaOverrideTests(_PackAssertions):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.model = _IstaModel(cls.root, mtp=False, mixed=False)

    def _load(self, out: Path):
        pack = ModelFile(str(out))
        return pack, json.loads(pack.read("meta"))

    def test_bf16_override_applies_the_checkpoint_layout_transforms(self) -> None:
        rng = np.random.default_rng(11)
        hf = {
            "self_attn.k_proj.weight": _values(rng, WIDTH, WIDTH),
            "self_attn.q_norm.weight": _values(rng, WIDTH),
            "linear_attn.in_proj_qkv.weight": _values(rng, QK_ROWS + V_ROWS, WIDTH),
            "linear_attn.in_proj_z.weight": _values(rng, V_ROWS, WIDTH),
            "linear_attn.out_proj.weight": _values(rng, WIDTH, V_ROWS),
            "linear_attn.conv1d.weight": _values(rng, QK_ROWS + V_ROWS, 1, 4),
            "linear_attn.A_log": _values(rng, V_HEADS),
            "self_attn.indexer.index_qk_proj.weight": _values(rng, 6, WIDTH),
        }
        folder = self.root / "bf16"
        _write_fake_safetensors(folder / "model.safetensors", {
            f"model.language_model.layers.0.{key}": ("BF16", list(value.shape), _bf16(value))
            for key, value in hf.items()})
        pack, meta = self._load(self.model.convert(self.root / "bf16.basalt", bf16_override_dir=folder))

        def heads(x, axis: int = 0):
            blocks = np.split(x, V_HEADS, axis=axis)
            return np.concatenate([blocks[i] for i in HEAD_ORDER], axis=axis)

        def v_rows(x):
            return np.concatenate([x[:QK_ROWS], heads(x[QK_ROWS:])])

        qk = hf["self_attn.indexer.index_qk_proj.weight"]
        for name, want in (("attn_k", hf["self_attn.k_proj.weight"]),
                           ("attn_qkv", v_rows(hf["linear_attn.in_proj_qkv.weight"])),
                           ("attn_gate", heads(hf["linear_attn.in_proj_z.weight"])),
                           ("ssm_out", heads(hf["linear_attn.out_proj.weight"], axis=1))):
            with self.subTest(tensor=name):
                self.assert_q8(self.tensor_bytes(pack, meta, f"blk.0.{name}.weight"), want)
        for name, type_name, want in (
                ("attn_q_norm.weight", "F32", hf["self_attn.q_norm.weight"] + 1),
                ("ssm_conv1d.weight", "F32", v_rows(hf["linear_attn.conv1d.weight"].reshape(-1, 4))),
                ("ssm_a", "F32", heads(-np.exp(hf["linear_attn.A_log"].astype(np.float64)).astype(np.float32))),
                ("indexer.q_proj.weight", "BF16", qk[:4]),
                ("indexer.k_proj.weight", "BF16", qk[4:])):
            with self.subTest(tensor=name):
                self.assertEqual(meta["tensors"][f"blk.0.{name}"]["type"], type_name)
                raw = self.tensor_bytes(pack, meta, f"blk.0.{name}")
                self.assertEqual(raw, self.dense_bytes(pack, f"blk.0.{name}"))
                self.assert_floats(raw, type_name, want)
        self.assertEqual(meta["overrides"], ["bf16_override(bf16: 4 q8 + 5 float)"])

    def test_lora_delta_is_added_to_the_base_weights(self) -> None:
        rng = np.random.default_rng(12)
        folder = self.root / "lora"
        deltas, shards = {}, {}
        for module, rows in (("self_attn.k_proj", WIDTH), ("linear_attn.in_proj_z", V_ROWS)):
            a, b = _values(rng, 2, WIDTH) / 4, _values(rng, rows, 2) / 4
            stem = f"base_model.model.model.layers.0.{module}"
            shards[stem + ".lora_A.weight"] = ("F32", list(a.shape), a.tobytes())
            shards[stem + ".lora_B.weight"] = ("F32", list(b.shape), b.tobytes())
            deltas[module] = (b @ a) * 2
        _write_fake_safetensors(folder / "adapter_model.safetensors", shards)
        (folder / "adapter_config.json").write_text('{"r": 2, "lora_alpha": 4}', encoding="utf-8")
        pack, meta = self._load(self.model.convert(self.root / "lora.basalt", lora_dir=folder))
        gate = np.split(deltas["linear_attn.in_proj_z"], V_HEADS)
        for name, delta in (("attn_k", deltas["self_attn.k_proj"]),
                            ("attn_gate", np.concatenate([gate[i] for i in HEAD_ORDER]))):
            with self.subTest(tensor=name):
                base = self.model.tensors[f"blk.0.{name}.weight"].values
                self.assert_q8(self.tensor_bytes(pack, meta, f"blk.0.{name}.weight"), base + delta.ravel())
        self.assertEqual(meta["overrides"], ["lora(lora: 2 q8)"])

        _write_fake_safetensors(folder / "adapter_model.safetensors", {
            "layers.0.self_attn.k_proj.lora_A.weight": ("F32", [1, WIDTH], bytes(4 * WIDTH)),
            "layers.0.self_attn.k_proj.lora_B.weight": ("F32", [2, 1], bytes(8))})
        out = self.root / "lora-bad.basalt"
        with self.assertRaisesRegex(ValueError, "LoRA shape mismatch"):
            self.model.convert(out, lora_dir=folder)
        self.assert_no_output(out)

    def test_dense_i8_source_replaces_projections(self) -> None:
        rng = np.random.default_rng(13)
        codes = rng.integers(-127, 128, size=(WIDTH, WIDTH)).astype(np.int8)
        steps = (2.0 ** -rng.integers(6, 10, size=WIDTH)).astype("<f4")
        record = {"offset": 0, "scales_offset": codes.size, "in": WIDTH, "out": WIDTH}
        source = self.root / "int8.basalt"
        _write_fake_basalt_pack(source, {
            "meta": json.dumps({"dense_i8": {"scale": "fp32", "tensors": {"blk.0.attn_k.weight": record}}}).encode(),
            "dense_i8": codes.tobytes() + steps.tobytes()})
        pack, meta = self._load(self.model.convert(self.root / "d8.basalt", dense_i8_source_pack=source))
        self.assert_q8(self.tensor_bytes(pack, meta, "blk.0.attn_k.weight"), codes * steps[:, None])
        self.assert_q8(self.tensor_bytes(pack, meta, "blk.0.attn_v.weight"),
                       self.model.tensors["blk.0.attn_v.weight"].values)
        self.assertEqual(meta["overrides"], ["dense_i8_source(int8.basalt: 1 q8)"])

    def test_standalone_vision_and_dflash2(self) -> None:
        rng = np.random.default_rng(14)
        mmproj = self.root / "mmproj.gguf"
        mmproj.write_bytes(rng.integers(0, 256, size=5000, dtype=np.uint8).tobytes())
        drafter = self.root / "dflash2"
        tensors = {
            "fc.weight": _values(rng, 2, WIDTH),
            "layers.0.self_attn.q_proj.weight": _values(rng, 4, WIDTH),
            "layers.0.input_layernorm.weight": _values(rng, WIDTH),
            "layers.0.mlp.down_proj.weight": _values(rng, 4, WIDTH),
            # A projection whose width is no multiple of the Q8_0 block stays BF16.
            "layers.0.mlp.up_proj.weight": _values(rng, 4, 16),
        }
        quantized = {"fc.weight", "layers.0.self_attn.q_proj.weight", "layers.0.mlp.down_proj.weight"}
        _write_fake_safetensors(drafter / "model.safetensors",
                                {k: ("BF16", list(v.shape), _bf16(v)) for k, v in tensors.items()})
        (drafter / "config.json").write_text(json.dumps({
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "intermediate_size": 128, "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 5000.0},
            "dflash_config": {"mask_token_id": 2, "target_layer_ids": [0, 1]}}), encoding="utf-8")
        out = self.model.convert(self.root / "extras.basalt", mmproj_path=mmproj, dflash2_dir=drafter)
        pack, meta = self._load(out)

        self.assertEqual(pack.read("vision/mmproj"), mmproj.read_bytes())
        sidecar = self.root / "vocab-only.gguf"
        sidecar.write_bytes(pack.read("vision/text_vocab"))
        vocab = basalt_ista.GgufShard(sidecar)
        self.assertEqual(vocab.tensors, [])
        self.assertNotIn("split.count", vocab.metadata)
        self.assertEqual(vocab.metadata["tokenizer.ggml.tokens"], ["a", "b", "ab"])
        self.assertEqual(meta["vision"]["mmproj_bytes"], 5000)

        section, record = pack.read("dflash2"), meta["dflash2"]
        self.assertEqual((record["bytes"], record["layers"], record["rope_theta"], record["target_layers"]),
                         (len(section), 1, 5000.0, [0, 1]))
        self.assertEqual(set(record["tensors"]), set(tensors))
        for name, value in tensors.items():
            with self.subTest(tensor=name):
                entry = record["tensors"][name]
                raw = section[entry["offset"]:entry["offset"] + entry["bytes"]]
                self.assertEqual(entry["offset"] % 256, 0)
                self.assertEqual(entry["shape"], list(value.shape))
                if name in quantized:
                    self.assertEqual(entry["type"], "Q8_0")
                    self.assert_q8(raw, value)
                else:
                    self.assertEqual((entry["type"], raw), ("BF16", _bf16(value)))
        self.assertEqual(np.frombuffer(pack.read("mtp/draft_vocab"), dtype="<i4").tolist(), [5, 1, 4, 2])
        self.assertNotIn("mtp", meta)
        self.assertNotIn("mtp/experts", pack.names())
        # With one expert type per layer the layout stays in the older v5 form.
        self.assertTrue(pack.read("experts.layout").startswith(b"# experts v5:"))
        self.assertEqual(len(pack.read("experts.layout").decode().splitlines()[1].split()), 5)

    def test_base_pack_sections_are_grafted_byte_for_byte(self) -> None:
        rng = np.random.default_rng(15)
        inject = _values(rng, HC_COUNT, WIDTH)
        line = f"attn_hyper_connection.input_mix_weight_down.weight bf16 {HC_COUNT} {WIDTH} 0 {HC_COUNT * WIDTH * 2}\n"
        grafted = {
            "dflash2": b"drafter bytes", "vision/mmproj": b"projector bytes", "mtp/dense": _bf16(inject),
            "mtp/dense.index": line.encode(), "mtp/experts": b"mtp expert bytes", "mtp/draft_vocab": b"\x07\0\0\0",
        }
        base_meta = {"dflash2": {"format": 1}, "vision": {"mmproj": "vision/mmproj"}, "mtp": {"from": "base"}}
        base = self.root / "base.basalt"
        _write_fake_basalt_pack(base, {"meta": json.dumps(base_meta).encode(), **grafted,
                                       "vision/text_vocab": b"stale vocabulary", "experts": b"not wanted"})
        pack, meta = self._load(self.model.convert(self.root / "graft.basalt", base_pack=base))
        for name, data in grafted.items():
            with self.subTest(section=name):
                self.assertEqual(pack.read(name), data)
        self.assertTrue(pack.read("vision/text_vocab").startswith(b"GGUF"))
        self.assertNotEqual(pack.read("experts"), b"not wanted")
        self.assertEqual({k: meta[k] for k in base_meta}, base_meta)
        self.assertEqual(meta["sections_from"], {"file": base.name, "sections": list(grafted)})
        self.assertIn(f"mtp.{line.split()[0]}".encode(), pack.read("hc8"))


# Muse tensors are MUSE_WIDTH wide; rows come in NVFP4's 128-row tiles. The first one spans two 2048-row windows.
MUSE_WIDTH = 128
MUSE_MATRICES = {
    "token_embd.weight": (["token_embd.weight"], 2304),
    "blk.0.attn_qgkv.weight": ([f"blk.0.attn_{x}.weight" for x in ("q", "gate", "k", "v")], 128),
    "blk.0.attn_output.weight": (["blk.0.attn_output.weight"], 128),
    "blk.0.ffn_up.weight": (["blk.0.ffn_up.weight"], 384),
    "blk.0.ffn_down.weight": (["blk.0.ffn_down.weight"], 128),
}
MUSE_NORMS = ("blk.0.post_ffw_norm.weight", "output_norm.weight")
MUSE_EDITED = {"token_embd.weight", "blk.0.attn_output.weight", "blk.0.ffn_down.weight"}


def _e4m3(code):
    exponent, mantissa = code >> 3, code & 7
    return np.where(exponent == 0, mantissa / 8 * 2.0 ** -6, (1 + mantissa / 8) * 2.0 ** (exponent - 7.0))


def _e2m1(packed: bytes):
    """Low nibble first."""
    pairs = np.frombuffer(packed, dtype=np.uint8)
    nibbles = np.stack([pairs & 15, pairs >> 4], axis=1).ravel()
    magnitude = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    return magnitude[nibbles & 7] * np.where(nibbles & 8, -1, 1)


def _plane_codes(planes: bytes, rows: int, width: int):
    """Group scale codes from 128-row x 4-group tiles: (tile, group of four, row in 32, 32-row block, group)."""
    codes = np.frombuffer(planes, dtype=np.uint8)
    row, group = np.meshgrid(np.arange(rows), np.arange(width // 16), indexing="ij")
    tile, column, lane, block, inner = row // 128, group // 4, row % 32, row % 128 // 32, group % 4
    return codes[(((tile * (width // 64) + column) * 32 + lane) * 4 + block) * 4 + inner]


@unittest.skipIf(np is None, NO_NUMPY)
class BettaQuantizeTests(unittest.TestCase):
    def assert_nvfp4(self, packed: bytes, codes, weights, scale: float) -> None:
        """Every group takes the nearest E4M3 scale and every weight the nearest E2M1 value under it."""
        groups = weights.reshape(-1, 16).astype(np.float64)
        codes = codes.reshape(-1)
        target = np.abs(groups).max(axis=1) / (6 * scale)
        table = _e4m3(np.arange(127))
        self.assertLess(int(codes.max()), 127, "127 is NaN")
        nearest = np.abs(table[None, :] - target[:, None]).min(axis=1)
        self.assertTrue(np.all(np.abs(table[codes] - target) <= nearest + 1e-6 * target), "group scale is not nearest")
        step = table[codes] * scale
        got = _e2m1(packed).reshape(-1, 16)
        live = step > 0
        self.assertTrue(np.all(groups[~live] == 0), "a non-zero group decodes to zero")
        wanted = groups[live] / step[live, None]
        grid = np.array([-6, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 4, 6])
        best = np.abs(grid[None, None, :] - wanted[:, :, None]).min(axis=2)
        # The converter rounds the ratio to 1/256 before its lookup.
        self.assertTrue(np.all(np.abs(got[live] - wanted) <= best + 1 / 256), "a weight is not nearest")

    def test_quantize_round_trips_through_an_independent_decoder(self) -> None:
        rng = np.random.default_rng(3)
        blocks = np.zeros(400, dtype=[("d", "<f2"), ("q", "i1", 32)])
        blocks["d"] = rng.choice([-1, 1], size=400) * rng.uniform(1e-3, 2e-2, size=400)
        blocks["q"] = rng.integers(-127, 128, size=(400, 32))
        blocks["q"][5] = 0
        weights = blocks["d"].astype(np.float64)[:, None] * blocks["q"]
        packed, codes = betta.quantize(blocks, 0.37)
        self.assert_nvfp4(packed, codes, weights, 0.37)
        decoded = _e2m1(packed).reshape(-1, 16) * (_e4m3(codes.astype(int)) * 0.37)[:, None]
        error = np.linalg.norm(decoded - weights.reshape(-1, 16)) / np.linalg.norm(weights)
        # NVFP4's own rounding of uniformly distributed weights is about 10 percent.
        self.assertLess(error, 0.12)

    def test_local_q4_projection_decodes_rotary_rows_before_nvfp4(self) -> None:
        width, rows = 64, 384
        raw, values = _q4_0_source(np.random.default_rng(42), width * rows)
        with tempfile.TemporaryDirectory() as tmp, basalt_tools.isolated_imports():
            sys.path.insert(0, str(basalt_tools.install(Path(tmp)) / "tools"))
            path = Path(tmp) / "projection.bin"
            path.write_bytes(raw)
            source = SimpleNamespace(path=path, data_start=0)
            tensor = basalt_ista.GgufTensor("blk.0.attn_q.weight", [width, rows], 2, "Q4_0", 0)
            chunks = betta.matrix_chunks(source, [tensor], [width, rows], 0.37, SimpleNamespace(map=map))
            data = b"".join(chunks)
        end = rows * width // 2
        expected = values.reshape(-1, 64, 2, width).transpose(0, 2, 1, 3)
        self.assert_nvfp4(data[:end], _plane_codes(data[end:], rows, width), expected, 0.37)

    def test_embedding_and_head_are_padded_to_a_whole_tile(self) -> None:
        width, rows, padded = 64, 202048, 202112
        blocks = np.zeros((rows, width // 32), dtype=[("d", "<f2"), ("q", "i1", 32)])
        blocks["d"][-1], blocks["q"][-1] = 1, 6
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.bin"
            path.write_bytes(blocks.tobytes())
            tensor = basalt_ista.GgufTensor("output.weight", [width, rows], 8, "Q8_0", 0)
            source = SimpleNamespace(path=path, data_start=0)
            executor = SimpleNamespace(map=map)
            data = b"".join(betta.matrix_chunks(source, [tensor], [width, padded], 1.0, executor))
            self.assertEqual(len(data), padded * width // 2 + padded * width // 16)
            packed, planes = data[:padded * width // 2], data[padded * width // 2:]
            codes = _plane_codes(planes, padded, width)
            decoded = _e2m1(packed[(rows - 2) * width // 2:]).reshape(-1, width)
            self.assertTrue(np.all(decoded[0] == 0))
            self.assertTrue(np.all(decoded[1] * _e4m3(int(codes[rows - 1, 0])) == 6))
            self.assertTrue(np.all(decoded[2:] == 0))
            self.assertTrue(np.all(codes[rows:] == 0))
            for bad_tensor, shape in ((basalt_ista.GgufTensor("output.weight", [width, 64], 8, "Q8_0", 0), [width, 64]),
                                      (tensor, [width * 2, padded])):
                with self.assertRaisesRegex(ValueError, "Unexpected Q8_0 projection"):
                    list(betta.matrix_chunks(source, [bad_tensor], shape, 1.0, executor))


@unittest.skipIf(np is None, NO_NUMPY)
class BettaBuildTests(unittest.TestCase):
    assert_nvfp4 = BettaQuantizeTests.assert_nvfp4

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = np.random.default_rng(5)

        def noise(size: int) -> bytes:
            return rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()

        self.weights: dict[str, object] = {}
        self.norms: dict[str, object] = {}
        self.scales: dict[str, float] = {}
        self.base: dict[str, bytes] = {}
        types: dict[str, tuple[str, list[int]]] = {}
        source: list = []
        for index, (key, (names, rows)) in enumerate(MUSE_MATRICES.items()):
            for name in names:
                raw, values = _q8_source(rng, MUSE_WIDTH * rows)
                source.append((name, [MUSE_WIDTH, rows], "Q8_0", raw))
                self.weights[name] = values.reshape(rows, MUSE_WIDTH)
            total = rows * len(names)
            types[key] = ("NVFP4_PLANES", [MUSE_WIDTH, total])
            self.base[key] = noise(total * MUSE_WIDTH // 2 + total * MUSE_WIDTH // 16)
            scale_key = key.removesuffix(".weight") + ".scale"
            self.scales[key] = 0.5 ** index
            types[scale_key] = ("F32", [1])
            self.base[scale_key] = struct.pack("<f", self.scales[key])
        for name in MUSE_NORMS:
            # Exact in BF16 before and after the centered offset is removed.
            self.norms[name] = 1 + rng.integers(1, 64, size=MUSE_WIDTH).astype(np.float32) / 64
            source.append((name, [MUSE_WIDTH], "F32", self.norms[name].astype("<f4").tobytes()))
            types[name] = ("BF16", [MUSE_WIDTH])
            self.base[name] = noise(2 * MUSE_WIDTH)
        for name in ("v.blk.0.ffn_down.weight", "dflash.blk.0.attn_output.weight", "blk.0.ffn_down.input_scale"):
            types[name] = ("BF16", [64])
            self.base[name] = noise(128)

        self.src = self.root / "muse-Q8_0.gguf"
        self.source = source
        _write_gguf(self.src, {"general.architecture": "museglimmer"}, source)
        gguf, table = bytearray(), {}
        for key, (type_name, shape) in types.items():
            gguf += bytes(-len(gguf) % 4096)
            table[key] = {"type": type_name, "shape": shape, "offset": len(gguf), "bytes": len(self.base[key])}
            gguf += self.base[key]
        self.meta = {
            "arch": "museglimmer", "drafter": {}, "name": "official", "tensors": table, "sources": [{"path": "base"}],
            "checkpoint": {"nvfp4": "official"}, "license": {"name": "Apache-2.0"},
            "gguf_kv": {"general.name": "official", "general.license": "apache-2.0"},
        }
        self.gguf = bytes(gguf)
        self.pack = self._base_pack("base.basalt", self.meta)
        self.out = self.root / "out.basalt"
        self.digest = hashlib.sha256(self.src.read_bytes()).hexdigest()
        self.variants = {value[0]: value for value in betta.SOURCES.values()}

    def _base_pack(self, name: str, meta: dict) -> Path:
        path = self.root / name
        _write_fake_basalt_pack(path, {"meta": json.dumps(meta).encode(), "tokenizer/vocab.json": b"{}",
                                       "tokenizer/merges.txt": b"a b", "gguf": self.gguf})
        return path

    def _build(self, variant: str | None, base: Path | None = None) -> None:
        known = {self.digest: self.variants[variant]} if variant else {}
        with basalt_tools.isolated_imports(), mock.patch.dict(betta.SOURCES, known), redirect_stdout(StringIO()):
            # The folders betta.py puts on sys.path when it runs as a script.
            tools = basalt_tools.install(self.root / "basalt") / "tools"
            sys.path[:0] = [str(Path(basalt_ista.__file__).parent), str(tools)]
            betta.build(self.src, base or self.pack, self.out, "converted")

    def _result(self):
        pack = ModelFile(str(self.out))
        meta = json.loads(pack.read("meta"))
        gguf = pack.read("gguf")
        data = {k: gguf[t["offset"]:t["offset"] + t["bytes"]] for k, t in meta["tensors"].items()}
        self.assertTrue(all(t["offset"] % 4096 == 0 for t in meta["tensors"].values()))
        self.assertEqual(pack.read("tokenizer/vocab.json"), b"{}")
        self.assertEqual(pack.read("tokenizer/merges.txt"), b"a b")
        return meta, data

    def _assert_matrix(self, key: str, data: bytes) -> None:
        names, rows = MUSE_MATRICES[key]
        total = rows * len(names)
        expected = []
        for name in names:
            weights = self.weights[name]
            if name.endswith((".attn_q.weight", ".attn_k.weight")):
                # GGUF alternates the rotary halves of a 128-row head; the pack stores one half, then the other.
                order = [*range(0, 128, 2), *range(1, 128, 2)]
                weights = np.concatenate([weights[at:at + 128][order] for at in range(0, rows, 128)])
            expected.append(weights)
        split = total * MUSE_WIDTH // 2
        codes = _plane_codes(data[split:], total, MUSE_WIDTH)
        self.assert_nvfp4(data[:split], codes, np.concatenate(expected), self.scales[key])

    def _assert_record(self, meta: dict, variant: str) -> None:
        self.assertEqual((meta["name"], meta["gguf_kv"]["general.name"]), ("converted", "converted"))
        self.assertEqual(meta["sources"][1], {"path": self.src.name, "size": self.src.stat().st_size,
                                              "sha256": self.digest})
        self.assertEqual(meta["checkpoint"]["nvfp4"], self.variants[variant][1])
        self.assertEqual(meta["converter"], {"tool": "AI Station " + variant})

    def test_replace_only_variant_changes_only_the_edited_matrices(self) -> None:
        self._build("atomic")
        meta, data = self._result()
        self.assertEqual(set(data), set(self.base))
        for key, original in self.base.items():
            with self.subTest(tensor=key):
                if key in MUSE_EDITED:
                    self.assertNotEqual(data[key], original)
                    self._assert_matrix(key, data[key])
                    self.assertEqual(meta["tensors"][key]["how"], "atomic_q8_to_nvfp4")
                else:
                    self.assertEqual(data[key], original)
                    self.assertNotIn("how", meta["tensors"][key])
        self._assert_record(meta, "atomic")
        self.assertEqual(meta["license"], self.meta["license"])
        self.assertEqual(meta["gguf_kv"]["general.license"], "apache-2.0")

    def test_full_variant_requantizes_every_text_weight(self) -> None:
        self._build("betta")
        meta, data = self._result()
        for key, original in self.base.items():
            with self.subTest(tensor=key):
                if key in MUSE_MATRICES:
                    self._assert_matrix(key, data[key])
                    self.assertEqual(meta["tensors"][key]["how"], "betta_q8_to_nvfp4")
                elif key in MUSE_NORMS:
                    offset = 1 if key.startswith("blk.") else 0
                    np.testing.assert_array_equal(_from_bf16(data[key]), self.norms[key] - offset)
                    self.assertEqual(meta["tensors"][key]["how"], "betta_bf16")
                else:
                    self.assertEqual(data[key], original)
        self._assert_record(meta, "betta")
        self.assertNotIn("license", meta)
        self.assertNotIn("general.license", meta["gguf_kv"])

    def test_local_build_checks_vocabulary_and_keeps_fine_tune_template(self) -> None:
        vocab = {"tokenizer.ggml.tokens": ["zero", "one"], "tokenizer.ggml.merges": ["a b"],
                 "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1, "tokenizer.ggml.padding_token_id": 2}
        self.meta["gguf_kv"].update(vocab)
        _write_fake_basalt_pack(self.pack, {"meta": json.dumps(self.meta).encode(), "gguf": self.gguf,
                                            "tokenizer/chat_template.jinja": b"base"})
        with basalt_tools.isolated_imports(), redirect_stdout(StringIO()), mock.patch.object(betta, "validate_source"):
            tools = basalt_tools.install(self.root / "basalt") / "tools"
            sys.path[:0] = [str(Path(basalt_ista.__file__).parent), str(tools)]
            import model_file

            _write_gguf(self.src, {**vocab, "tokenizer.ggml.tokens": ["one", "zero"]}, self.source)
            with self.assertRaisesRegex(ValueError, "Tokenizer mismatch"):
                betta.build(self.src, self.pack, self.out, "custom", local=True)
            self.assertFalse(self.out.exists())
            _write_gguf(self.src, {**vocab, "tokenizer.chat_template": "fine-tune"}, self.source)
            with mock.patch.object(model_file.ModelFile, "verify", create=True, return_value=True) as verify:
                betta.build(self.src, self.pack, self.out, "custom", local=True)
            result = ModelFile(str(self.out))
            self.assertEqual(verify.call_count, len(result.names()))
            self.assertEqual(result.read("tokenizer/chat_template.jinja"), b"fine-tune")
            self.assertEqual(json.loads(result.read("meta"))["gguf_kv"]["tokenizer.chat_template"], "fine-tune")

    def test_unknown_source_or_wrong_base_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self._build(None)
        self.assertFalse(self.out.exists())
        for change in ({"arch": "qwen4exp"}, {"drafter": None}):
            meta = {k: v for k, v in {**self.meta, **change}.items() if v is not None}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "official Muse Glimmer"):
                self._build("betta", self._base_pack("wrong.basalt", meta))
            self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
