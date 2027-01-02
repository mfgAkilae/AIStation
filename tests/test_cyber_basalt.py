"""Unit tests for Qwen4 Cybersecurity models on Basalt 0.7.3 (NVFP4 + ISTA GSQ-RCO) and llama.cpp ISTA."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_station import autotune, catalog, provision, vram
from ai_station.config import Config
from ai_station.engines import basalt as basalt_engine
from ai_station.engines import basalt_ista
from ai_station.engines import qwen4 as qwen4_engine
from tests import basalt_tools


RTX_5090 = {
    "index": 0,
    "name": "NVIDIA GeForce RTX 5090",
    "vendor": "nvidia",
    "mem_total": 32607.0,
    "mem_free": 30000.0,
    "nvfp4": True,
}
RTX_5070_TI = {
    "index": 0,
    "name": "NVIDIA GeForce RTX 5070 Ti",
    "vendor": "nvidia",
    "mem_total": 16303.0,
    "mem_free": 14800.0,
    "nvfp4": True,
}
RTX_5070 = {
    "index": 0,
    "name": "NVIDIA GeForce RTX 5070",
    "vendor": "nvidia",
    "mem_total": 12227.0,
    "mem_free": 11200.0,
    "nvfp4": True,
}
RTX_4090 = {
    "index": 0,
    "name": "NVIDIA GeForce RTX 4090",
    "vendor": "nvidia",
    "mem_total": 24576.0,
    "mem_free": 23000.0,
    "nvfp4": False,
}

ALL_CYBER_BASALT_NVFP4 = (
    basalt_engine.KEY_CYBER_REZRAF,
    basalt_engine.KEY_CYBER_SERGIOGMN,
    basalt_engine.KEY_CYBER_RUMIII,
)
ALL_CYBER_BASALT_ISTA = (
    basalt_engine.KEY_ISTA_CYBER_REZRAF,
    basalt_engine.KEY_ISTA_CYBER_SERGIOGMN,
    basalt_engine.KEY_ISTA_CYBER_RUMIII,
)


def _write_fake_basalt_pack(path: Path, sections: dict[str, bytes], *, pad_to: int = 0) -> None:
    """Create a valid BASALTMF v2 file with arbitrary named sections (for unit tests)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header_size = 65536
    entries: list[bytes] = []
    body = bytearray()
    for name, data in sections.items():
        pad = -len(body) % 4096
        if pad:
            body += b"\x00" * pad
        off = header_size + len(body)
        body += data
        nm = name.encode("utf-8")[:63]
        entries.append(nm + b"\x00" * (64 - len(nm)) + struct.pack("<QQ", off, len(data)) + b"\x00" * 48)
    total = header_size + len(body)
    if pad_to > total:
        body += b"\x00" * (pad_to - total)
        total = pad_to
    hdr = bytearray(header_size)
    struct.pack_into("<8sIIQ", hdr, 0, basalt_ista.BASALT_MAGIC, basalt_ista.BASALT_VERSION, len(entries), total)
    pos = 64
    for ent in entries:
        hdr[pos : pos + 128] = ent
        pos += 128
    with path.open("wb") as fh:
        fh.write(hdr)
        fh.write(body)


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a minimal valid safetensors shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr: dict[str, dict] = {}
    blob = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        a = len(blob)
        blob += raw
        b = len(blob)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [a, b]}
    hbytes = json.dumps(hdr).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hbytes)))
        fh.write(hbytes)
        fh.write(blob)


class CyberBasaltCatalogTests(unittest.TestCase):
    def test_all_seven_qwen4_cyber_models_registered(self) -> None:
        expected = (*ALL_CYBER_BASALT_NVFP4, *ALL_CYBER_BASALT_ISTA, "qwen4-ista-cyber-sergiogmn")
        for mid in expected:
            self.assertIn(mid, catalog.MODELS, mid)
            spec = catalog.MODELS[mid]
            self.assertEqual(spec["family"], "qwen4", mid)
            self.assertEqual(spec["category"], "cybersecurity", mid)
            self.assertEqual(spec["context"], 1_048_576, mid)
            if mid.startswith("qwen4-basalt"):
                self.assertEqual(spec["engine"], "basalt", mid)
                self.assertTrue(spec.get("blackwell_required"), mid)
                self.assertIn(mid, basalt_engine.PACKS, mid)
            else:
                self.assertEqual(spec["engine"], "llama_qwen4", mid)
                self.assertIn(mid, qwen4_engine.GGUF_PROFILES, mid)

    def test_cyber_aliases(self) -> None:
        cases = {
            "rezraf": "qwen4-basalt-cyber-rezraf",
            "cyber-rezraf": "qwen4-basalt-cyber-rezraf",
            "sergiogmn": "qwen4-basalt-cyber-sergiogmn",
            "cyber-sergiogmn": "qwen4-basalt-cyber-sergiogmn",
            "rumiii": "qwen4-basalt-cyber-rumiii",
            "cyberdefence": "qwen4-basalt-cyber-rumiii",
            "cyber-rumiii": "qwen4-basalt-cyber-rumiii",
            "cyber-rezraf-ista": "qwen4-basalt-ista-cyber-rezraf",
            "cyber-sergiogmn-ista": "qwen4-basalt-ista-cyber-sergiogmn",
            "cyber-rumiii-ista": "qwen4-basalt-ista-cyber-rumiii",
            "sergiogmn-ista": "qwen4-ista-cyber-sergiogmn",
        }
        for alias, target in cases.items():
            self.assertEqual(catalog.resolve_model_id(alias), target, alias)

    def test_vram_planning_and_gpu_gating(self) -> None:
        for mid in ALL_CYBER_BASALT_NVFP4:
            p5090 = vram.plan_fit(Config(model=mid, slots=4), mid, RTX_5090, host_ram_gib=64.0)
            self.assertTrue(p5090["ok"], mid)
            self.assertEqual(p5090["basalt_kv_effective"], "nvfp4", mid)
            self.assertEqual(p5090["spec_type"], "dflash2", mid)
            self.assertEqual(p5090["context"], 1_048_576, mid)
            # 16 GB Blackwell and non-Blackwell 24 GB cannot run 34 GB NVFP4 Basalt
            self.assertFalse(vram.plan_fit(Config(model=mid), mid, RTX_5070_TI, host_ram_gib=64.0)["ok"], mid)
            self.assertFalse(vram.plan_fit(Config(model=mid), mid, RTX_4090, host_ram_gib=64.0)["ok"], mid)

        for mid in ALL_CYBER_BASALT_ISTA:
            p5090 = vram.plan_fit(Config(model=mid), mid, RTX_5090, host_ram_gib=64.0)
            p5070ti = vram.plan_fit(Config(model=mid), mid, RTX_5070_TI, host_ram_gib=64.0)
            p5070 = vram.plan_fit(Config(model=mid), mid, RTX_5070, host_ram_gib=64.0)
            p4090 = vram.plan_fit(Config(model=mid), mid, RTX_4090, host_ram_gib=64.0)
            self.assertTrue(p5090["ok"], mid)
            self.assertTrue(p5070ti["ok"], mid)
            self.assertEqual(p5070ti["spec_type"], "mtp", mid)
            self.assertEqual(p5070ti["context"], 1_048_576, mid)
            self.assertIn("ISTA IQ3_XXS", p5070ti["notes"][0], mid)
            self.assertFalse(p5070["ok"], mid)
            self.assertFalse(p4090["ok"], mid)

        # llama.cpp ISTA sergiogmn works on non-Blackwell RTX 4090
        p_llama_4090 = vram.plan_fit(
            Config(model="qwen4-ista-cyber-sergiogmn"),
            "qwen4-ista-cyber-sergiogmn",
            RTX_4090,
            host_ram_gib=64.0,
            avail_ram_gib=50.0,
        )
        self.assertTrue(p_llama_4090["ok"])
        self.assertGreaterEqual(p_llama_4090["context"], 262_144)

    def test_autotune_supports_all_cyber_models(self) -> None:
        host = {"ram_total_gib": 128.0, "ram_avail_gib": 96.0}
        for mid in (*ALL_CYBER_BASALT_NVFP4, *ALL_CYBER_BASALT_ISTA, "qwen4-ista-cyber-sergiogmn"):
            at = autotune.compute_autotune(Config(model=mid), mid, RTX_5090, host=host, mode="balanced")
            self.assertTrue(at["ok"], mid)
            self.assertTrue(at["summary"], mid)

    def test_basalt_build_command_for_cyber_nvfp4_and_ista(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v073_rt = root / "basalt-0.7.3-loop1"
            (v073_rt / "tools").mkdir(parents=True)
            py_rt = root / "basalt-0.6.2-21e0661f-station3"
            (py_rt / "vendor").mkdir(parents=True)

            # NVFP4 Cyber defaults to auto DFlash-2 (no explicit --drafter passed in auto T=1)
            cfg_nv = Config(model="qwen4-basalt-cyber-rezraf", basalt_drafter="auto", vision=True)
            cmd_nv, _ = basalt_engine.build_command(
                cfg_nv, v073_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-cyber-rezraf-basalt",
                model_key="qwen4-basalt-cyber-rezraf",
                py_env_root=py_rt, gpu_index=0,
            )
            self.assertNotIn("--drafter", cmd_nv)
            self.assertEqual(cmd_nv[cmd_nv.index("--kv") + 1], "nvfp4")

            # ISTA Cyber defaults to explicit --drafter mtp
            cfg_ista = Config(model="qwen4-basalt-ista-cyber-rumiii", basalt_drafter="auto", vision=True)
            cmd_ista, _ = basalt_engine.build_command(
                cfg_ista, v073_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-cyberdefence-rumiii-basalt-ista",
                model_key="qwen4-basalt-ista-cyber-rumiii",
                py_env_root=py_rt, gpu_index=0,
            )
            self.assertIn("--drafter", cmd_ista)
            self.assertEqual(cmd_ista[cmd_ista.index("--drafter") + 1], "mtp")

    def test_cyber_graft_prefers_matching_sibling_nvfp4_pack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            sergio_pack = models / basalt_engine.CYBER_SERGIOGMN_DIR / basalt_engine.CYBER_SERGIOGMN_PACK
            mxfp8_pack = models / basalt_engine.PACK_DIR / basalt_engine.MXFP8_PACK
            sergio_pack.parent.mkdir(parents=True, exist_ok=True)
            mxfp8_pack.parent.mkdir(parents=True, exist_ok=True)
            sergio_pack.write_bytes(b"s")
            mxfp8_pack.write_bytes(b"m")

            def fake_find(own_models, model_id=basalt_engine.KEY, *, need_loop=False):
                if model_id == basalt_engine.KEY_CYBER_SERGIOGMN:
                    return sergio_pack
                if model_id == basalt_engine.KEY_MXFP8:
                    return mxfp8_pack
                return None

            with mock.patch.object(basalt_engine, "find_model_file", side_effect=fake_find):
                picked_cyber = basalt_engine.find_base_pack_for_graft(
                    models, model_id=basalt_engine.KEY_ISTA_CYBER_SERGIOGMN
                )
                picked_stock = basalt_engine.find_base_pack_for_graft(
                    models, model_id=basalt_engine.KEY_ISTA_IQ3
                )
            self.assertEqual(picked_cyber, sergio_pack)
            self.assertEqual(picked_stock, mxfp8_pack)

    def test_provision_resolve_assets_all_six_cyber_basalt_models(self) -> None:
        empty_sibs = {
            "qwen_prefixes": [], "model_dirs": [], "basalt_dirs": [],
            "strata_dirs": [], "gemma_dirs": [], "inkling_dirs": [], "scan_dirs": [],
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(basalt_engine, "discover_sibling_assets", return_value=empty_sibs),
            mock.patch.object(qwen4_engine, "discover_sibling_assets", return_value=empty_sibs),
        ):
            root = Path(tmp)
            cfg = Config(storage_dir=str(root), basalt_loop="t2")

            # 1. rezraf NVFP4: nested HF remote path (`basalt/...`) AND basalt_loop != off must NOT redirect to stock LEGACY_PACK_REPO
            a_rez = provision.resolve_model_assets(cfg, "qwen4-basalt-cyber-rezraf")
            names_rez = {f["name"] for f in a_rez["files"]}
            self.assertIn(basalt_engine.CYBER_REZRAF_PACK, names_rez)
            self.assertNotIn("Qwen4-35B-A3B-NVFP4.basalt", names_rez)

            # 2. sergiogmn NVFP4: direct download from johnlockejrr
            a_ser = provision.resolve_model_assets(cfg, "qwen4-basalt-cyber-sergiogmn")
            names_ser = {f["name"] for f in a_ser["files"]}
            self.assertIn(basalt_engine.CYBER_SERGIOGMN_PACK, names_ser)

            # 3. Rumiii NVFP4 splice: requires base NVFP4 pack + 8 pinned Rumiii BF16 files + local splice marker
            cfg_t1 = Config(storage_dir=str(root), basalt_loop="off")
            a_rum = provision.resolve_model_assets(cfg_t1, "qwen4-basalt-cyber-rumiii")
            names_rum = {f["name"] for f in a_rum["files"]}
            self.assertIn(basalt_engine.PACK, names_rum)
            self.assertIn("model-00019-of-00033.safetensors", names_rum)
            self.assertIn("model-00033-of-00033.safetensors", names_rum)
            self.assertTrue(any("local splice" in n for n in names_rum))

            # 4. sergiogmn ISTA Basalt: uses sergiogmn shard1 + shared Q8_0 PLE
            a_ser_i = provision.resolve_model_assets(cfg_t1, "qwen4-basalt-ista-cyber-sergiogmn")
            names_ser_i = {f["name"] for f in a_ser_i["files"]}
            self.assertIn(qwen4_engine.ISTA_CYBER_SERGIOGMN_IQ3_BASE, names_ser_i)
            self.assertIn(qwen4_engine.ISTA_PLE_Q8, names_ser_i)

            # 5. Rumiii ISTA Basalt: stock ISTA shard1 + Q8_0 PLE + 8 Rumiii BF16 diff files
            a_rum_i = provision.resolve_model_assets(cfg_t1, "qwen4-basalt-ista-cyber-rumiii")
            names_rum_i = {f["name"] for f in a_rum_i["files"]}
            self.assertIn(qwen4_engine.ISTA_IQ3_BASE, names_rum_i)
            self.assertIn(qwen4_engine.ISTA_PLE_Q8, names_rum_i)
            self.assertIn("model-00031-of-00033.safetensors", names_rum_i)

            # 6. rezraf ISTA Basalt: AtomicChat 1.8 RCO + shared Q8_0 PLE + rezraf LoRA fallback when NVFP4 absent
            a_rez_i = provision.resolve_model_assets(cfg_t1, "qwen4-basalt-ista-cyber-rezraf")
            names_rez_i = {f["name"] for f in a_rez_i["files"]}
            self.assertIn(basalt_engine.CYBER_REZRAF_RCO_FILE, names_rez_i)
            self.assertIn(qwen4_engine.ISTA_PLE_Q8, names_rez_i)
            self.assertIn("adapter_model.safetensors", names_rez_i)

            # Shared Q8_0 PLE placed in stock ISTA folder is reused zero-copy by sergiogmn ISTA,
            # while a truncated/wrong-sized file is rejected by the size integrity guard.
            ple_file = cfg.resolved_models_dir() / qwen4_engine.ISTA_DIR / qwen4_engine.ISTA_PLE_Q8
            ple_file.parent.mkdir(parents=True, exist_ok=True)
            ple_file.write_bytes(b"GGUF")
            found_dir = qwen4_engine.find_profile_file(
                cfg.resolved_models_dir(), "qwen4-ista-cyber-sergiogmn", qwen4_engine.ISTA_PLE_Q8,
            )
            self.assertIsNone(found_dir)


class CyberBasaltSpliceTests(unittest.TestCase):
    def test_verify_pack_header_nvfp4_and_ista(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.basalt"
            secs = {k: b"x" * 16 for k in basalt_ista.REQUIRED_NVFP4_SECTIONS}
            _write_fake_basalt_pack(p, secs)
            self.assertTrue(
                basalt_ista.verify_pack_header(p, min_bytes=65536, required_sections=basalt_ista.REQUIRED_NVFP4_SECTIONS)
            )
            self.assertFalse(
                basalt_ista.verify_pack_header(p, min_bytes=65536, required_sections=basalt_ista.REQUIRED_SECTIONS)
            )

    def test_gdn_and_i8_math_roundtrip_if_numpy_available(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy not installed in system Python (runs under Basalt bundled Python)")

        # Check GDN head permutation is a bijection and i8 row quantization roundtrips cleanly
        idx = basalt_ista._gdn_index(4096, 0, 32, 16, 128, np)
        self.assertEqual(len(idx), 4096)
        self.assertEqual(len(set(idx.tolist())), 4096)

        rng = np.random.default_rng(42)
        w = rng.standard_normal((64, 128)).astype(np.float32) * 0.25
        q, sq = basalt_ista._i8_quantize_rows(w, "fp32", np)
        self.assertEqual(q.shape, (64, 128))
        self.assertEqual(sq.shape, (64,))
        recon = q.astype(np.float32) * sq.astype(np.float32)[:, None]
        cos = float(np.dot(w.ravel(), recon.ravel()) / (np.linalg.norm(w) * np.linalg.norm(recon)))
        self.assertGreater(cos, 0.9999)

    def test_splice_bf16_into_basalt_pack_synthetic(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy not installed in system Python (runs under Basalt bundled Python)")

        with tempfile.TemporaryDirectory() as tmp, basalt_tools.isolated_imports():
            tdir = Path(tmp)
            # The real Basalt tools where installed, the stand-ins everywhere else.
            real = basalt_tools.REAL_TOOLS
            basalt_root = real.parent if (real / "model_file.py").is_file() else basalt_tools.install(tdir / "basalt")
            base_pack = tdir / "base_nvfp4.basalt"
            out_pack = tdir / "spliced_nvfp4.basalt"
            bf16_dir = tdir / "bf16"

            # Build synthetic dense_i8 (1 tensor: blk.0.attn_q.weight, 64x64) and dense (1 tensor: blk.0.attn_q_norm.weight, 64 F32)
            w_orig = np.ones((64, 64), dtype=np.float32) * 0.5
            w_new = np.ones((64, 64), dtype=np.float32) * -1.25
            q_orig, s_orig = basalt_ista._i8_quantize_rows(w_orig, "fp32", np)
            q_bytes = q_orig.tobytes()
            pad = -len(q_bytes) % basalt_ista.I8_ALIGN
            soff = len(q_bytes) + pad
            sc_bytes = s_orig.astype("<f4").tobytes()
            end_pad = -(soff + len(sc_bytes)) % basalt_ista.I8_ALIGN
            blob_orig = q_bytes + b"\x00" * pad + sc_bytes + b"\x00" * end_pad
            d_orig = np.full((64,), 1.0, dtype="<f4").tobytes()
            d_new_f32 = np.full((64,), 2.5, dtype="<f4")
            d_new_bf16_u16 = (d_new_f32.view(np.uint32) >> 16).astype("<u2")
            w_new_bf16_u16 = (w_new.view(np.uint32) >> 16).astype("<u2")

            dense_index = (
                "# dense index v3\n"
                "# align 64 pool 256 tensors 2\n"
                "blk.0.attn_q.weight 0 0 0 0 0 0 64 64 8 0 32 0 0 0 0 0 0 0\n"
                f"blk.0.attn_q_norm.weight 0 2 0 {len(d_orig)} 0 {len(d_orig)} 64 0 0 0 1 0 0 0 0 0 0 0\n"
            )
            meta = {
                "format": "basalt",
                "version": 2,
                "name": "base",
                "gguf_kv": {
                    "qwen4exp.ssm.state_size": 128,
                    "qwen4exp.ssm.group_count": 16,
                    "qwen4exp.ssm.time_step_rank": 32,
                    "qwen4exp.indexer.head_count": 4,
                    "qwen4exp.indexer.head_dim": 128,
                },
                "dense_i8": {
                    "scale": "fp32",
                    "align": basalt_ista.I8_ALIGN,
                    "tensors": {
                        "blk.0.attn_q.weight": {
                            "offset": 0,
                            "scales_offset": soff,
                            "in": 64,
                            "out": 64,
                        }
                    },
                },
                "dflash2": {"format": 1},
            }
            experts_sentinel = b"EXPERTS_SENTINEL_1234567890"
            dflash2_sentinel = b"DFLASH2_SENTINEL_ABCDEF"
            sections = {
                "meta": json.dumps(meta).encode("utf-8"),
                "dense": d_orig,
                "dense.index": dense_index.encode("utf-8"),
                "dense_i8": blob_orig,
                "experts": experts_sentinel,
                "experts.layout": b"# experts v5\n",
                "gguf": b"GGUF_SENTINEL",
                "hc_fp8": b"HCFP8_SENTINEL",
                "head_i8": b"HEADI8_SENTINEL",
                "dflash2": dflash2_sentinel,
            }
            _write_fake_basalt_pack(base_pack, sections)
            _write_fake_safetensors(
                bf16_dir / "model-00001-of-00001.safetensors",
                {
                    "model.language_model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 64], w_new_bf16_u16.tobytes()),
                    "model.language_model.layers.0.self_attn.q_norm.weight": ("BF16", [64], d_new_bf16_u16.tobytes()),
                },
            )
            res = basalt_ista.splice_bf16_into_basalt_pack(
                base_pack=base_pack,
                bf16_dir=bf16_dir,
                out_path=out_pack,
                basalt_root=basalt_root,
                name="spliced-test",
            )
            self.assertEqual(res, out_pack)
            self.assertTrue(
                basalt_ista.verify_pack_header(out_pack, min_bytes=65536, required_sections=basalt_ista.REQUIRED_NVFP4_SECTIONS)
            )
            # Verify untouched sections copied byte-for-byte & spliced weights updated cleanly
            from model_file import ModelFile
            mf = ModelFile(str(out_pack))
            self.assertEqual(mf.read("experts"), experts_sentinel)
            self.assertEqual(mf.read("dflash2"), dflash2_sentinel)
            new_norm = np.frombuffer(mf.read("dense")[: len(d_orig)], dtype="<f4")
            # Remember HF `norm` transform adds +1.0 (Qwen3/4 RMSNorm convention) -> 2.5 + 1.0 = 3.5!
            self.assertTrue(np.allclose(new_norm, 3.5, atol=1e-2))
            new_meta = json.loads(mf.read("meta"))
            self.assertEqual(new_meta["splice"]["dense_i8_modified"], 1)
            self.assertEqual(new_meta["splice"]["dense_float_modified"], 1)
            w_back = basalt_ista._read_dense_i8_tensor(out_pack, mf, new_meta["dense_i8"], "blk.0.attn_q.weight", np)
            self.assertIsNotNone(w_back)
            self.assertTrue(np.allclose(w_back, -1.25, atol=0.02))

    def test_run_basalt_subprocess_move_no_replace_and_watch_conversion_kills_tree(self) -> None:
        import os
        import subprocess
        import sys
        import threading
        import time

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 1. _run_basalt_subprocess publishes via move_no_replace (never overwrites existing file)
            out_pack = tdir / "existing.basalt"
            out_pack.write_bytes(b"KEEP_USER_PACK")
            writer = tdir / "emit.py"
            writer.write_text(
                "import pathlib, struct, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
                "hdr = bytearray(65536)\n"
                "struct.pack_into('<8sIIQ', hdr, 0, b'BASALTMF', 2, 0, 65536)\n"
                "out.write_bytes(bytes(hdr))\n",
                encoding="utf-8",
            )
            real_verify = basalt_ista.verify_pack_header
            with mock.patch.object(
                basalt_ista, "verify_pack_header",
                side_effect=lambda p, **kw: real_verify(p, min_bytes=65536, required_sections=kw.get("required_sections", frozenset())),
            ):
                with self.assertRaises(FileExistsError):
                    basalt_ista._run_basalt_subprocess(
                        Path(sys.executable), writer, [], out_pack,
                        required_sections=frozenset(), err_prefix="failed",
                    )
            self.assertEqual(out_pack.read_bytes(), b"KEEP_USER_PACK")

            # 2. watch_conversion kills a silent subprocess and its spawned child process on cancel
            child_pid_file = tdir / "child.pid"
            spawner = tdir / "spawn_tree.py"
            spawner.write_text(
                "import pathlib, subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [sys.executable, str(spawner)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=os.name != "nt",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            cancel = threading.Event()
            with basalt_ista.watch_conversion(proc, cancel):
                deadline = time.monotonic() + 5
                while not child_pid_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(child_pid_file.is_file())
                child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                cancel.set()
                proc.wait(timeout=10)
            self.assertIsNotNone(proc.poll())
            # Verify grandchild was also terminated
            deadline = time.monotonic() + 5
            alive = True
            while time.monotonic() < deadline:
                if os.name == "nt":
                    chk = subprocess.run(
                        ["tasklist", "/FI", f"PID eq {child_pid}", "/NH"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    alive = str(child_pid) in (chk.stdout or "")
                else:
                    try:
                        os.kill(child_pid, 0)
                        alive = True
                    except OSError:
                        alive = False
                if not alive:
                    break
                time.sleep(0.05)
            self.assertFalse(alive, f"Grandchild process {child_pid} survived watch_conversion cancel")


if __name__ == "__main__":
    unittest.main()
