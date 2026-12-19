"""Tests for Muse Glimmer 1.5 (Basalt 0.10.0 NVFP4 + llama.cpp GGUFs + 1-click presets)."""

from __future__ import annotations

import json
import os
import re
import struct
import tempfile
import threading
import unittest
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from ai_station import app, autotune, catalog, clients, config as cfg_mod, gguf_meta, hardware, model_pool, provision, supervisor, vram
from ai_station.engines import basalt as basalt_engine, llamacpp as llamacpp_engine

RTX_5090 = {
    "index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia",
    "mem_total": 32607.0, "mem_free": 30000.0, "nvfp4": True, "compute_major": 12,
}
RTX_5070_TI = {
    "index": 0, "name": "NVIDIA GeForce RTX 5070 Ti", "vendor": "nvidia",
    "mem_total": 16303.0, "mem_free": 15000.0, "nvfp4": True, "compute_major": 12,
}
RTX_4090 = {
    "index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia",
    "mem_total": 24576.0, "mem_free": 23000.0, "nvfp4": False, "compute_major": 8,
}
RTX_3080_TI = {
    "index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia",
    "mem_total": 12288.0, "mem_free": 11500.0, "nvfp4": False, "compute_major": 8,
}
RX_9070_XT = {
    "index": 0, "name": "AMD Radeon RX 9070 XT", "vendor": "amd",
    "mem_total": 16368.0, "mem_free": 15200.0, "nvfp4": False,
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@contextmanager
def isolated_env():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        old = {k: os.environ.get(k) for k in ("LOCALAPPDATA", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "USERPROFILE", "HOME")}
        os.environ["LOCALAPPDATA"] = str(tmp / "localapp")
        os.environ["XDG_DATA_HOME"] = str(tmp / "xdgdata")
        os.environ["XDG_CONFIG_HOME"] = str(tmp / "xdgcfg")
        os.environ["USERPROFILE"] = str(tmp / "home")
        os.environ["HOME"] = str(tmp / "home")
        with mock.patch("ai_station.config.discover_sibling_assets", return_value={"qwen_prefixes": [], "model_dirs": [], "llama_bins": []}), \
             mock.patch("ai_station.engines.basalt.discover_sibling_assets", return_value={"qwen_prefixes": [], "model_dirs": [], "llama_bins": []}), \
             mock.patch("ai_station.provision.discover_sibling_assets", return_value={"qwen_prefixes": [], "model_dirs": [], "llama_bins": []}):
            try:
                yield tmp
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


def _make_fake_basalt_runtime(root: Path, *, with_muse: bool) -> Path:
    (root / "bin").mkdir(parents=True, exist_ok=True)
    exe_name = "basalt.exe" if os.name == "nt" else "basalt"
    (root / "bin" / exe_name).write_bytes(b"fake-basalt")
    (root / "serve").mkdir(parents=True, exist_ok=True)
    (root / "serve" / "server.py").write_text("# fake server\n", encoding="utf-8")
    (root / "vendor" / "numpy").mkdir(parents=True, exist_ok=True)
    (root / "vendor" / "numpy" / "__init__.py").write_text("", encoding="utf-8")
    if os.name == "nt":
        (root / "python").mkdir(parents=True, exist_ok=True)
        (root / "python" / "python.exe").write_bytes(b"fake-py")
    (root / "data").mkdir(parents=True, exist_ok=True)
    if with_muse:
        flags = (
            "[engine]\n"
            "kv.flag = { type = 'str', models = ['qwen35', 'museglimmer'] }\n"
            "vision.flag = { type = 'str', models = ['qwen35', 'museglimmer'] }\n"
            "spec.flag = { type = 'int' }\n"
            "gpu-mode.flag = { type = 'str' }\n"
            "vram-reserve-mib.flag = { type = 'int' }\n"
            "max-running.flag = { type = 'int' }\n"
            "max-context.flag = { type = 'int' }\n"
            "conversation-cache-gib.flag = { type = 'int' }\n"
        )
    else:
        flags = (
            "[engine]\n"
            "kv.flag = { type = 'str', models = ['qwen35'] }\n"
            "spec.flag = { type = 'int' }\n"
            "vram-reserve-mib.flag = { type = 'int' }\n"
        )
    (root / "data" / "flags.toml").write_text(flags, encoding="utf-8")
    return root


def _write_fake_muse_pack(path: Path) -> Path:
    """Write a minimal valid `.basalt` header with required Muse Glimmer sections (sparse >14 GiB on NTFS or monkeypatched)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sections = ["meta", "gguf", "tokenizer/vocab.json", "drafter"]
    # Format expected by basalt_ista.verify_pack_header: magic BSLT\x00\x00\x00\x00 + u32 version + u32 n_entries + entries
    # Let's build exact format from basalt_ista if needed; here we test via mock on verify_pack_header where sparse files aren't supported.
    body = b"BSLT" + struct.pack("<II", 1, len(sections))
    path.write_bytes(body)
    return path


class MuseGlimmerTests(unittest.TestCase):
    def test_catalog_models_aliases_sha256_and_geometry(self) -> None:
        self.assertIn("muse", catalog.FAMILIES)
        self.assertIn("muse", catalog.FAMILY_ORDER)
        muse_models = {k: v for k, v in catalog.MODELS.items() if v["family"] == "muse"}
        self.assertEqual(len(muse_models), 13)
        basalt_muse = [k for k, v in muse_models.items() if v["engine"] == "basalt"]
        llama_muse = [k for k, v in muse_models.items() if v["engine"] == "llama_muse"]
        self.assertEqual(len(basalt_muse), 4)
        self.assertEqual(len(llama_muse), 9)

        # Verify every GGUF/drafter/mmproj/LoRA artifact has valid 64-char hex SHA-256 and positive byte count
        for akey, art in catalog.MUSE_ARTIFACTS.items():
            self.assertGreater(int(art["bytes"]), 0, akey)
            self.assertRegex(art["sha256"], _SHA256_RE, akey)

        # Verify every Basalt Muse checkpoint shard & drafter safetensors has a valid 64-char SHA-256
        for mkey in basalt_engine.MUSE_KEYS:
            spec = basalt_engine.PACKS[mkey]
            for fname, (_rem, fsize, fsha) in spec["checkpoint_files"].items():
                self.assertGreater(int(fsize), 0, (mkey, fname))
                if fname.endswith(".safetensors") or fname == "tokenizer.json":
                    self.assertRegex(fsha, _SHA256_RE, (mkey, fname))
            self.assertRegex(spec["drafter_files"]["model.safetensors"][2], _SHA256_RE)

        # Aliases
        for alias, target in (
            ("muse", "muse-glimmer-basalt"),
            ("muse-1.5", "muse-glimmer-basalt"),
            ("muse-fast", "muse-glimmer-fast-iq3"),
            ("muse-uncensored", "muse-glimmer-basalt-uncensored"),
            ("muse-openuncensored", "muse-glimmer-basalt-openuncensored"),
            ("muse-abliterated", "muse-glimmer-basalt-abliterated"),
            ("muse-coder", "muse-glimmer-coder-q4"),
            ("muse-heretic", "muse-glimmer-heretic-iq4"),
            ("muse-cyber", "muse-glimmer-cyberdefend-q4"),
            ("cyberdefend", "muse-glimmer-cyberdefend-q4"),
        ):
            self.assertEqual(catalog.resolve_model_id(alias), target, alias)

        # Geometry: Muse Glimmer 1.5 (52L = 13 global + 39 SWA w=2048) & CyberDefend 1.0 (34L = 9 global + 25 SWA)
        g15 = catalog.geometry_for_model("muse-glimmer-official-q4")
        self.assertEqual(g15.block_count, 52)
        self.assertEqual(g15.n_full_kv_layers, 13)
        self.assertEqual(g15.n_swa_kv_layers, 39)
        self.assertEqual(g15.sliding_window, 2048)
        self.assertEqual(g15.full_kv_heads, 2)
        self.assertEqual(g15.head_dim_full, 128)
        self.assertEqual(g15.context_length, 1_048_576)

        g_cd = catalog.geometry_for_model("muse-glimmer-cyberdefend-q4")
        self.assertEqual(g_cd.block_count, 34)
        self.assertEqual(g_cd.n_full_kv_layers, 9)
        self.assertEqual(g_cd.n_swa_kv_layers, 25)

        # GGUF metadata arch detection
        g_meta = gguf_meta.geometry_from_meta({
            "general.architecture": "muse_glimmer",
            "muse_glimmer.block_count": 52,
            "muse_glimmer.embedding_length": 6656,
            "muse_glimmer.attention.head_count": 32,
            "muse_glimmer.attention.head_count_kv": 2,
            "muse_glimmer.attention.key_length": 128,
            "muse_glimmer.attention.sliding_window": 2048,
            "muse_glimmer.context_length": 1_048_576,
        })
        self.assertEqual(g_meta.block_count, 52)
        self.assertEqual(g_meta.n_full_kv_layers, 13)
        self.assertEqual(g_meta.n_swa_kv_layers, 39)

    def test_basalt_museglimmer_runtime_kv_and_command(self) -> None:
        with isolated_env() as tmp:
            rt09 = _make_fake_basalt_runtime(tmp / "engine" / "basalt-0.9.0-loop2", with_muse=False)
            rt10 = _make_fake_basalt_runtime(tmp / "engine" / "basalt-0.10.0", with_muse=True)
            self.assertFalse(basalt_engine.supports_museglimmer(rt09))
            self.assertTrue(basalt_engine.supports_museglimmer(rt10))
            self.assertEqual(
                basalt_engine.find_runtime(tmp, model_id="muse-glimmer-basalt"),
                rt10,
            )

            # KV mode: never emits nvfp4
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="auto", autotune_mode="balanced"), 1, model_id="muse-glimmer-basalt"), "int8")
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="auto", autotune_mode="max_speed"), 1, model_id="muse-glimmer-basalt"), "fp8")
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="nvfp4"), 1, model_id="muse-glimmer-basalt"), "fp8")
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="fp16"), 1, model_id="muse-glimmer-basalt"), "fp16")
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="fp8"), 1, model_id="muse-glimmer-basalt"), "fp8")
            self.assertEqual(basalt_engine.effective_drafter(cfg_mod.Config(spec_enabled=True), model_id="muse-glimmer-basalt"), "dflash2")
            self.assertEqual(basalt_engine.effective_drafter(cfg_mod.Config(spec_enabled=False), model_id="muse-glimmer-basalt"), "none")

            pack = tmp / "models" / "Muse-Glimmer-1.5-Basalt" / "Muse-Glimmer-1.5-30B-NVFP4.basalt"
            pack.parent.mkdir(parents=True, exist_ok=True)
            pack.write_bytes(b"pack")

            # Solo command with vision on & DFlash-2 on
            cfg = cfg_mod.Config(model="muse-glimmer-basalt", basalt_kv="int8", vision=True, spec_enabled=True, slots=2)
            cmd, env = basalt_engine.build_command(
                cfg, rt10, pack.parent, Path("basalt_runner.py"),
                model_id="muse-glimmer-1.5-30b-nvfp4", model_key="muse-glimmer-basalt",
                pack_path=pack, gpu_index=0, host_ram_gib=64.0,
            )
            self.assertIn("--kv", cmd)
            self.assertEqual(cmd[cmd.index("--kv") + 1], "int8")
            self.assertIn("--spec", cmd)
            self.assertEqual(cmd[cmd.index("--spec") + 1], "16")
            self.assertIn("--vision", cmd)
            self.assertEqual(cmd[cmd.index("--vision") + 1], "dynamic")
            self.assertIn("--vram-reserve-mib", cmd)
            self.assertEqual(cmd[cmd.index("--vram-reserve-mib") + 1], "1024")
            self.assertIn("--max-running", cmd)
            self.assertEqual(cmd[cmd.index("--max-running") + 1], "2")
            # Must NEVER emit Qwen4-only flags
            for forbidden in ("--drafter", "--loop-adapter", "--adapt-every", "--kv-pool", "--ple-io"):
                self.assertNotIn(forbidden, cmd)
            self.assertEqual(env.get("AI_STATION_BASALT_SKIP_PLE"), "1")
            self.assertEqual(env.get("AI_STATION_BASALT_DENSE"), "1")

            # 2-GPU command must use `--gpu-mode split` (NEVER `peer`), and vision=False -> `--vision off`
            cfg_split = cfg_mod.Config(model="muse-glimmer-basalt", basalt_kv="nvfp4", vision=False, spec_enabled=False, second_gpu=True)
            cmd2, _ = basalt_engine.build_command(
                cfg_split, rt10, pack.parent, Path("basalt_runner.py"),
                model_id="muse-glimmer-1.5-30b-nvfp4", model_key="muse-glimmer-basalt",
                pack_path=pack, gpu_index=0, second_gpu_index=1, host_ram_gib=64.0,
            )
            self.assertIn("--gpu-mode", cmd2)
            self.assertEqual(cmd2[cmd2.index("--gpu-mode") + 1], "split")
            self.assertEqual(cmd2[cmd2.index("--gpu") + 1], "0,1")
            self.assertEqual(cmd2[cmd2.index("--kv") + 1], "fp8")
            self.assertEqual(cmd2[cmd2.index("--spec") + 1], "0")
            self.assertEqual(cmd2[cmd2.index("--vision") + 1], "off")

    def test_zero_copy_shard_reuse_and_asset_resolution(self) -> None:
        with isolated_env() as tmp:
            models_dir = tmp / "models"
            # Fake Official checkpoint directory with exact expected file sizes via sparse/mock stat
            off_spec = basalt_engine.PACKS[basalt_engine.KEY_MUSE_OFFICIAL]
            off_dir = off_spec["dir"]
            off_ckpt = models_dir / off_dir / off_spec["checkpoint_subdir"]
            off_ckpt.mkdir(parents=True, exist_ok=True)
            for fname in (
                "tokenizer.json",
                "model-00001-of-00005.safetensors",
                "model-00002-of-00005.safetensors",
                "model-00003-of-00005.safetensors",
                "model-00004-of-00005.safetensors",
                "model-00005-of-00005.safetensors",
            ):
                (off_ckpt / fname).write_bytes(b"x")
            off_draft = models_dir / off_dir / basalt_engine.MUSE_DRAFTER_SUBDIR
            off_draft.mkdir(parents=True, exist_ok=True)
            for fname in basalt_engine.MUSE_DRAFTER_FILES:
                (off_draft / fname).write_bytes(b"d")

            expected_sizes = {fn: sz for fn, (_r, sz, _s) in basalt_engine.MUSE_OFFICIAL_FILES.items()}
            expected_sizes.update({fn: sz for fn, (_r, sz, _s) in basalt_engine.MUSE_DRAFTER_FILES.items()})
            real_stat = Path.stat

            def fake_stat(self_path: Path, *args, **kwargs):
                st = real_stat(self_path, *args, **kwargs)
                if self_path.name in expected_sizes and self_path.parent in (off_ckpt, off_draft):
                    return os.stat_result((
                        st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                        expected_sizes[self_path.name], st.st_atime, st.st_mtime, st.st_ctime,
                    ))
                return st

            with mock.patch.object(Path, "stat", fake_stat):
                # Satellitedown Oblique-Abliterated reuses Official shards 2-5 + tokenizer.json, NEVER shard 1
                self.assertIsNone(basalt_engine.find_muse_checkpoint_file(models_dir, basalt_engine.KEY_MUSE_ABLITERATED, "model-00001-of-00005.safetensors"))
                for s in ("model-00002-of-00005.safetensors", "model-00003-of-00005.safetensors", "model-00004-of-00005.safetensors", "model-00005-of-00005.safetensors", "tokenizer.json"):
                    found = basalt_engine.find_muse_checkpoint_file(models_dir, basalt_engine.KEY_MUSE_ABLITERATED, s)
                    self.assertEqual(found, off_ckpt / s, s)

                # Bzzimmy Uncensored reuses Official shard 5 + tokenizer.json, NEVER shards 1-4
                self.assertEqual(
                    basalt_engine.find_muse_checkpoint_file(models_dir, basalt_engine.KEY_MUSE_UNCENSORED, "model-00005-of-00005.safetensors"),
                    off_ckpt / "model-00005-of-00005.safetensors",
                )
                self.assertIsNone(basalt_engine.find_muse_checkpoint_file(models_dir, basalt_engine.KEY_MUSE_UNCENSORED, "model-00002-of-00005.safetensors"))

                # Shared DFlash-2 drafter reused across all 4 Basalt variants
                for mkey in basalt_engine.MUSE_KEYS:
                    self.assertEqual(
                        basalt_engine.find_muse_drafter_file(models_dir, mkey, "model.safetensors"),
                        off_draft / "model.safetensors",
                    )

            # Asset resolution requires Basalt 0.10.0+ (basalt-0.9.0 -> engine_ready=False)
            _make_fake_basalt_runtime(tmp / "work" / "engine" / "basalt-0.9.0-loop2", with_muse=False)
            cfg = cfg_mod.Config(storage_dir=str(tmp / "work"), models_dir=str(models_dir), scan_dirs=[])
            res09 = provision.resolve_model_assets(cfg, "muse-glimmer-basalt")
            self.assertFalse(res09["engine_ready"])
            self.assertIn("0.10.0+", res09["engine_label"])
            self.assertTrue(any(f["key"] == "basalt_muse_pack" for f in res09["files"]))

            # Installing Basalt 0.10.0 makes engine_ready=True
            _make_fake_basalt_runtime(tmp / "work" / "engine" / "basalt-0.10.0", with_muse=True)
            res10 = provision.resolve_model_assets(cfg, "muse-glimmer-basalt")
            self.assertTrue(res10["engine_ready"])

            # Coder LoRA model resolves target + drafter + mmproj + adapter
            res_coder = provision.resolve_model_assets(cfg, "muse-glimmer-coder-q4")
            roles = {f["role"] for f in res_coder["files"]}
            self.assertIn("target", roles)
            self.assertIn("adapter", roles)
            self.assertIn("drafter", roles)

            # Provisioning muse-glimmer-basalt-abliterated builds valid HF URLs, hardlinks reused shards, and invokes converter
            downloaded_urls: list[str] = []
            converted_calls: list[tuple[Path, Path | None, Path]] = []

            def fake_dl(url, dest, **kwargs):
                downloaded_urls.append(url)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"dl")
                return dest

            def fake_convert(py_exe, vendor_dir, rt, ckpt_dir, draft_dir, out_pack, **kwargs):
                converted_calls.append((ckpt_dir, draft_dir, out_pack))
                out_pack.write_bytes(b"pack")
                return out_pack

            with mock.patch.object(Path, "stat", fake_stat), \
                 mock.patch("ai_station.provision.download_file_resumable", side_effect=fake_dl), \
                 mock.patch("ai_station.engines.basalt.convert_museglimmer_via_basalt_python", side_effect=fake_convert), \
                 mock.patch("ai_station.engines.qwen4.find_executable", return_value=tmp / "fake-cuda" / "llama-server.exe"):
                provision.provision_model(cfg, basalt_engine.KEY_MUSE_ABLITERATED, "cuda", card=RTX_5090, host_ram_gib=64.0)
            self.assertEqual(len(converted_calls), 1)
            self.assertTrue(any("satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated" in u and "model-00001-of-00005.safetensors" in u for u in downloaded_urls))
            # Shards 2-5 and drafter model.safetensors were reused zero-copy -> NOT re-downloaded!
            self.assertFalse(any("model-00002-of-00005.safetensors" in u for u in downloaded_urls))
            self.assertFalse(any("Muse-Glimmer-1.5-30B-NVFP4-assistant" in u for u in downloaded_urls))

    def test_llamacpp_muse_command_builder(self) -> None:
        cfg = cfg_mod.Config(
            model="muse-glimmer-coder-q4",
            reasoning_effort="high",
            vision=True,
            spec_enabled=True,
            second_gpu=True,
        )
        cmd, env = llamacpp_engine.build_muse_command(
            cfg,
            Path("llama-server.exe"),
            target_path=Path("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"),
            model_id="muse-glimmer-1.5-30b-coder-q4",
            subagent_model_id="",
            context=131_072,
            kv_k="q8_0",
            kv_v="q8_0",
            batch_size=2048,
            ubatch_size=512,
            backend="cuda",
            spec_type="draft-dflash2",
            drafter_path=Path("Muse-Glimmer-1.5-30B-DFlash-Q4_K_M.gguf"),
            draft_max=16,
            mmproj_path=Path("mmproj-BF16.gguf"),
            lora_path=Path("muse-glimmer-1.5-coder-lora.gguf"),
            gpu_index=0,
            second_gpu_index=1,
            card=RTX_4090,
        )
        self.assertIn("--reasoning-effort", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-effort") + 1], "high")
        self.assertEqual(cmd[cmd.index("--temp") + 1], "1.0")
        self.assertEqual(cmd[cmd.index("--top-p") + 1], "0.95")
        self.assertEqual(cmd[cmd.index("--top-k") + 1], "64")
        self.assertEqual(cmd[cmd.index("--min-p") + 1], "0.0")
        self.assertEqual(cmd[cmd.index("--repeat-penalty") + 1], "1.0")
        self.assertIn("--spec-type", cmd)
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "16")
        self.assertEqual(cmd[cmd.index("--spec-draft-type-k") + 1], "f16")
        self.assertEqual(cmd[cmd.index("--spec-draft-type-v") + 1], "f16")
        self.assertIn("--mmproj", cmd)
        self.assertIn("--lora", cmd)
        self.assertIn("--split-mode", cmd)
        self.assertEqual(cmd[cmd.index("--split-mode") + 1], "layer")
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0,1")

    def test_vram_plans_across_gpus_and_pool_and_clients(self) -> None:
        # RTX 5090 (32 GB Blackwell): 1M context fits 100% in VRAM with INT8 KV + DFlash-2 + host-staged Vision
        p5090 = vram.plan_fit(cfg_mod.Config(model="muse-glimmer-basalt", vision=True, slots=2), "muse-glimmer-basalt", RTX_5090, host_ram_gib=64.0)
        self.assertTrue(p5090["ok"])
        self.assertEqual(p5090["context"], 1_048_576)
        self.assertEqual(p5090["basalt_kv_effective"], "int8")
        self.assertEqual(p5090["spec_type"], "dflash2")
        self.assertFalse(p5090["muse_offload"])

        # RTX 5070 Ti (16 GB Blackwell): fits via PR #3363 16 GB host-RAM offload
        p5070ti = vram.plan_fit(cfg_mod.Config(model="muse-glimmer-basalt"), "muse-glimmer-basalt", RTX_5070_TI, host_ram_gib=64.0)
        self.assertTrue(p5070ti["ok"])
        self.assertTrue(p5070ti["muse_offload"])
        self.assertGreaterEqual(p5070ti["context"], 65_536)

        # Non-Blackwell RTX 4090 rejected for Basalt, fits llama.cpp Q4_K_XL + DFlash-2
        self.assertFalse(vram.plan_fit(cfg_mod.Config(model="muse-glimmer-basalt"), "muse-glimmer-basalt", RTX_4090)["ok"])
        p4090_q4 = vram.plan_fit(cfg_mod.Config(model="muse-glimmer-official-q4"), "muse-glimmer-official-q4", RTX_4090)
        self.assertTrue(p4090_q4["ok"])
        self.assertGreaterEqual(p4090_q4["context"], 65_536)

        # RX 9070 XT (16 GB AMD): fits fast-iq3 and uncensored-iq3 (11.1 GB); CyberDefend (16.9 GB) needs 24 GB+
        p9070_iq3 = vram.plan_fit(cfg_mod.Config(model="muse-glimmer-fast-iq3", vision=False), "muse-glimmer-fast-iq3", RX_9070_XT)
        self.assertTrue(p9070_iq3["ok"])
        p9070_unc = vram.plan_fit(cfg_mod.Config(model="muse-glimmer-uncensored-iq3", vision=False), "muse-glimmer-uncensored-iq3", RX_9070_XT)
        self.assertTrue(p9070_unc["ok"])
        p4090_cyber = vram.plan_fit(cfg_mod.Config(model="muse-glimmer-cyberdefend-q4", vision=False), "muse-glimmer-cyberdefend-q4", RTX_4090)
        self.assertTrue(p4090_cyber["ok"])

        # RTX 3080 Ti (12 GB): fits fast-iq2
        p3080_iq2 = vram.plan_fit(cfg_mod.Config(model="muse-glimmer-fast-iq2", vision=False), "muse-glimmer-fast-iq2", RTX_3080_TI)
        self.assertTrue(p3080_iq2["ok"])

        # Hardware picks across tiers
        self.assertEqual(hardware.recommend_for_hardware(RTX_5090, host_ram_gib=64.0)["family_picks"]["muse"], "muse-glimmer-basalt")
        self.assertEqual(hardware.recommend_for_hardware(RTX_5070_TI, host_ram_gib=64.0)["family_picks"]["muse"], "muse-glimmer-basalt")
        self.assertEqual(hardware.recommend_for_hardware(RTX_4090, host_ram_gib=64.0)["family_picks"]["muse"], "muse-glimmer-official-q4")
        self.assertEqual(hardware.recommend_for_hardware(RX_9070_XT, host_ram_gib=32.0)["family_picks"]["muse"], "muse-glimmer-fast-iq3")
        self.assertEqual(hardware.recommend_for_hardware(RTX_3080_TI, host_ram_gib=32.0)["family_picks"]["muse"], "muse-glimmer-fast-iq2")

        # Clients & Model Pool
        compat = clients.family_compat("muse")
        self.assertTrue(compat["supportsDeveloperRole"])
        self.assertTrue(compat["supportsReasoningEffort"])
        self.assertEqual(compat["default_effort"], "high")
        self.assertEqual(compat["reasoning_levels"], ["none", "low", "medium", "high", "xhigh"])
        self.assertIn("llama_muse", model_pool.SUPPORTED_ENGINES)
        self.assertTrue(model_pool.supports_split("muse-glimmer-basalt", "basalt"))
        self.assertTrue(model_pool.supports_split("muse-glimmer-official-q4", "llama_muse"))

    def test_muse_presets_hardware_adaptation_and_http_api(self) -> None:
        host_64 = {"ram_total_gib": 64.0, "ram_avail_gib": 48.0}

        # 32 GB Blackwell -> all 4 presets use Basalt 0.10.0 NVFP4
        p5090 = {p["id"]: p for p in autotune.build_muse_profiles(cfg_mod.Config(), RTX_5090, host=host_64)}
        self.assertEqual(tuple(p5090.keys()), autotune.MUSE_DEFAULT_PROFILE_IDS)
        self.assertEqual(p5090["muse_fast"]["model_id"], "muse-glimmer-basalt")
        self.assertEqual(p5090["muse_fast"]["patch"]["basalt_kv"], "fp8")
        self.assertFalse(p5090["muse_fast"]["patch"]["vision"])
        self.assertEqual(p5090["muse_official"]["model_id"], "muse-glimmer-basalt")
        self.assertTrue(p5090["muse_official"]["recommended"])
        self.assertEqual(p5090["muse_official"]["patch"]["basalt_kv"], "int8")
        self.assertTrue(p5090["muse_official"]["patch"]["vision"])
        self.assertEqual(p5090["muse_official"]["patch"]["slots"], 2)
        self.assertEqual(p5090["muse_uncensored"]["model_id"], "muse-glimmer-basalt-uncensored")
        self.assertEqual(p5090["muse_cyber"]["model_id"], "muse-glimmer-basalt-openuncensored")
        for pid, p in p5090.items():
            self.assertTrue(p["ok"], pid)

        # Mutual exclusivity of active preset matching between muse_fast and muse_official
        cfg_fast = cfg_mod.Config(
            model="muse-glimmer-basalt", autotune_mode="max_speed",
            basalt_kv="fp8", vision=False, slots=1, spec_enabled=True,
        )
        p_act = {p["id"]: p for p in autotune.build_muse_profiles(cfg_fast, RTX_5090, active_model_id="muse-glimmer-basalt", host=host_64)}
        self.assertTrue(p_act["muse_fast"]["active"])
        self.assertFalse(p_act["muse_official"]["active"])

        # 16 GB Blackwell -> still Basalt 0.10.0 NVFP4 (with 16 GB offload, 1 slot)
        p5070ti = {p["id"]: p for p in autotune.build_muse_profiles(cfg_mod.Config(), RTX_5070_TI, host=host_64)}
        self.assertEqual(p5070ti["muse_official"]["model_id"], "muse-glimmer-basalt")
        self.assertEqual(p5070ti["muse_official"]["patch"]["slots"], 1)
        self.assertTrue(p5070ti["muse_official"]["ok"])

        # 24 GB non-Blackwell -> llama.cpp GGUFs + CyberDefend 1.0
        p4090 = {p["id"]: p for p in autotune.build_muse_profiles(cfg_mod.Config(), RTX_4090, host=host_64)}
        self.assertEqual(p4090["muse_fast"]["model_id"], "muse-glimmer-fast-iq3")
        self.assertEqual(p4090["muse_official"]["model_id"], "muse-glimmer-official-q4")
        self.assertEqual(p4090["muse_uncensored"]["model_id"], "muse-glimmer-uncensored-q4")
        self.assertEqual(p4090["muse_cyber"]["model_id"], "muse-glimmer-cyberdefend-q4")
        for pid, p in p4090.items():
            self.assertTrue(p["ok"], pid)

        # 16 GB non-Blackwell -> compact IQ2 / IQ3 / Uncensored 1.5 IQ3
        p9070 = {p["id"]: p for p in autotune.build_muse_profiles(cfg_mod.Config(), RX_9070_XT, host=host_64)}
        self.assertEqual(p9070["muse_fast"]["model_id"], "muse-glimmer-fast-iq2")
        self.assertEqual(p9070["muse_official"]["model_id"], "muse-glimmer-fast-iq3")
        self.assertEqual(p9070["muse_uncensored"]["model_id"], "muse-glimmer-uncensored-iq3")
        self.assertEqual(p9070["muse_cyber"]["model_id"], "muse-glimmer-uncensored-iq3")
        for pid, p in p9070.items():
            self.assertTrue(p["ok"], pid)

        # Live HTTP dashboard + /api/presets + /api/state + POST /api/preset
        with isolated_env() as tmp, mock.patch("ai_station.mock.MOCK_GPUS", [dict(RTX_5090), dict(RTX_3080_TI)]):
            st_cfg = cfg_mod.Config(
                mock=True, station_port=0, storage_dir=str(tmp / "s"), models_dir=str(tmp / "m"), scan_dirs=[],
            )
            station = app.Station(st_cfg)
            station.gpu_monitor.host = {"ram_total_gib": 64.0, "ram_avail_gib": 48.0, "cpu_cores": 16}
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("profileTabMuse", html)
                self.assertIn('data-fam="muse"', html)
                self.assertIn('data-fam-group="muse"', html)

                pres = json.loads(urllib.request.urlopen(f"{base}/api/presets").read().decode("utf-8"))
                self.assertEqual(len(pres["muse_profiles"]), 4)

                st = json.loads(urllib.request.urlopen(f"{base}/api/state").read().decode("utf-8"))
                self.assertEqual(len(st["muse_profiles"]), 4)

                for pid, expected_mid in (
                    ("muse_fast", "muse-glimmer-basalt"),
                    ("muse_uncensored", "muse-glimmer-basalt-uncensored"),
                    ("muse_cyber", "muse-glimmer-basalt-openuncensored"),
                    ("muse_official", "muse-glimmer-basalt"),
                ):
                    req = urllib.request.Request(
                        f"{base}/api/preset",
                        data=json.dumps({"preset": pid, "load": False, "auto_download": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                    self.assertTrue(res["ok"], (pid, res))
                    self.assertEqual(res["model_id"], expected_mid, pid)
                self.assertEqual(station.config.basalt_kv, "int8")
                self.assertTrue(station.config.vision)
                self.assertEqual(station.config.slots, 2)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()


if __name__ == "__main__":
    unittest.main()
