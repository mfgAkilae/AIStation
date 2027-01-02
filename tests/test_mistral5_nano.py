"""Tests for Mistral 5 Nano (Basalt 0.10.0 MXFP4 + llama.cpp b13525+ GGUFs + 1-click presets)."""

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
        with mock.patch("ai_station.engines.qwen4._system_cublas", return_value=True), \
             mock.patch("ai_station.config.discover_sibling_assets", return_value={"qwen_prefixes": [], "model_dirs": [], "llama_bins": [], "llama_bin_roots": []}), \
             mock.patch("ai_station.engines.basalt.discover_sibling_assets", return_value={"qwen_prefixes": [], "model_dirs": [], "llama_bins": [], "llama_bin_roots": []}), \
             mock.patch("ai_station.engines.llamacpp.discover_sibling_assets", return_value={"qwen_prefixes": [], "model_dirs": [], "llama_bins": [], "llama_bin_roots": []}):
            try:
                yield tmp
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


def _make_fake_basalt_runtime(root: Path, *, with_mistral5: bool, with_route_flags: bool = False) -> Path:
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
    models_list = "['qwen4exp', 'mistral5', 'museglimmer']" if with_mistral5 else "['qwen4exp']"
    route_models = "['qwen4exp', 'mistral5']" if with_route_flags else "['qwen4exp']"
    flags = (
        "[engine]\n"
        f"kv.flag = {{ type = 'str', models = {models_list} }}\n"
        f"spec.flag = {{ type = 'int', models = {models_list} }}\n"
        f"route-tail-skip.flag = {{ type = 'custom', models = {route_models} }}\n"
        f"route-prior.flag = {{ type = 'custom', models = {route_models} }}\n"
        "gpu-mode.flag = { type = 'str' }\n"
        "vram-reserve-mib.flag = { type = 'int' }\n"
        "peer-reserve-mib.flag = { type = 'custom' }\n"
        "max-running.flag = { type = 'int' }\n"
        "max-context.flag = { type = 'i64' }\n"
    )
    (root / "data" / "flags.toml").write_text(flags, encoding="utf-8")
    return root


def _make_fake_llama_bin(folder: Path, *, backend: str = "cuda") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / ("llama-server.exe" if os.name == "nt" else "llama-server")
    exe.write_bytes(b"fake-llama-server")
    if backend == "cuda":
        (folder / ("cudart64_13.dll" if os.name == "nt" else "libcudart.so.13")).write_bytes(b"cuda")
    elif backend == "rocm":
        (folder / ("ggml-hip.dll" if os.name == "nt" else "libggml-hip.so")).write_bytes(b"hip")
    return exe


class Mistral5NanoTests(unittest.TestCase):
    def test_catalog_models_aliases_sha256_and_geometry(self) -> None:
        self.assertIn("mistral5", catalog.FAMILIES)
        self.assertIn("mistral5", catalog.FAMILY_ORDER)
        m5_models = {k: v for k, v in catalog.MODELS.items() if v["family"] == "mistral5"}
        self.assertEqual(len(m5_models), 14)
        basalt_m5 = [k for k, v in m5_models.items() if v["engine"] == "basalt"]
        llama_m5 = [k for k, v in m5_models.items() if v["engine"] == "llama_mistral5"]
        self.assertEqual(len(basalt_m5), 4)
        self.assertEqual(len(llama_m5), 10)

        # Verify every GGUF / MTP / mmproj artifact has valid 64-char hex SHA-256 and positive byte count
        for akey, art in catalog.MISTRAL5_ARTIFACTS.items():
            self.assertGreater(int(art["bytes"]), 0, akey)
            self.assertRegex(art["sha256"], _SHA256_RE, akey)

        # Verify Basalt packs & Blackfrost Derisked safetensors shards + Basalt 0.10.0 release archives have valid SHA-256s
        for bkey in (
            basalt_engine.KEY_MISTRAL5_OFFICIAL,
            basalt_engine.KEY_MISTRAL5_UNCENSORED,
            basalt_engine.KEY_MISTRAL5_HERETIC,
        ):
            spec = basalt_engine.PACKS[bkey]
            self.assertGreater(int(spec["size"]), 50_000_000_000, bkey)
            self.assertRegex(spec["sha256"], _SHA256_RE, bkey)
        derisk_spec = basalt_engine.PACKS[basalt_engine.KEY_MISTRAL5_DERISKED]
        for fname, (_rem, fsize, fsha) in derisk_spec["checkpoint_files"].items():
            self.assertGreater(int(fsize), 0, fname)
            if fname.endswith(".safetensors") or fname == "tekken.json":
                self.assertRegex(fsha, _SHA256_RE, fname)
        for plat, digest in (*basalt_engine.ARCHIVE_HASHES.items(), *basalt_engine.LOOP_ARCHIVE_HASHES.items()):
            self.assertRegex(digest, _SHA256_RE, plat)

        # Aliases
        for alias, target in (
            ("mistral5", "mistral5-nano-basalt"),
            ("mistral-5-nano", "mistral5-nano-basalt"),
            ("nemochonk", "mistral5-nano-basalt"),
            ("mistral5-official", "mistral5-nano-official-mxfp4"),
            ("mistral5-fast", "mistral5-nano-fast-iq2"),
            ("mistral5-gsq", "mistral5-nano-fast-gsq-iq3"),
            ("mistral5-concise", "mistral5-nano-concise-q2k"),
            ("mistral5-uncensored", "mistral5-nano-basalt-uncensored"),
            ("mistral5-heretic", "mistral5-nano-basalt-heretic"),
            ("mistral5-cyber", "mistral5-nano-basalt-derisked"),
            ("mistral5-derisked", "mistral5-nano-basalt-derisked"),
            ("mistral5-cyber-iq3", "mistral5-nano-cyber-derisked-iq3"),
            ("mistral5-cyber-iq2", "mistral5-nano-cyber-derisked-iq2"),
        ):
            self.assertEqual(catalog.resolve_model_id(alias), target, alias)

        # Exact Mistral 5 Nano geometry (40 blocks: 8 sparse attn + 32 DeltaProduct, 512 experts top-10, 1M ctx)
        geom = catalog.geometry_for_model("mistral5-nano-official-mxfp4")
        self.assertEqual(geom.block_count, 40)
        self.assertEqual(geom.n_full_kv_layers, 8)
        self.assertEqual(geom.n_swa_kv_layers, 0)
        self.assertEqual(geom.full_kv_heads, 1)
        self.assertEqual(geom.head_dim_full, 256)
        self.assertEqual(geom.embedding_length, 3072)
        self.assertEqual(geom.expert_count, 512)
        self.assertEqual(geom.expert_used_count, 10)
        self.assertEqual(geom.context_length, 1_048_576)

        # GGUF metadata arch detection
        kvh_list = [1 if i in (3, 7, 12, 17, 22, 27, 32, 36) else 0 for i in range(40)]
        g_meta = gguf_meta.geometry_from_meta({
            "general.architecture": "nemochonk",
            "nemochonk.block_count": 40,
            "nemochonk.embedding_length": 3072,
            "nemochonk.attention.head_count": 16,
            "nemochonk.attention.head_count_kv": kvh_list,
            "nemochonk.attention.key_length": 256,
            "nemochonk.expert_count": 512,
            "nemochonk.expert_used_count": 10,
            "nemochonk.context_length": 1_048_576,
        })
        self.assertEqual(g_meta.block_count, 40)
        self.assertEqual(g_meta.n_full_kv_layers, 8)
        self.assertEqual(g_meta.full_kv_heads, 1)
        self.assertEqual(g_meta.expert_count, 512)

    def test_basalt_mistral5_runtime_kv_and_command(self) -> None:
        with isolated_env() as tmp:
            rt08 = _make_fake_basalt_runtime(tmp / "engine" / "basalt-0.8.0-loop1", with_mistral5=False)
            rt10 = _make_fake_basalt_runtime(tmp / "engine" / "basalt-0.10.0", with_mistral5=True)
            self.assertFalse(basalt_engine.supports_mistral5(rt08))
            self.assertTrue(basalt_engine.supports_mistral5(rt10))
            self.assertEqual(
                basalt_engine.find_runtime(tmp, model_id="mistral5-nano-basalt"),
                rt10,
            )

            # KV mode: only fp8 or int8 emitted (never nvfp4 or fp16)
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="auto", autotune_mode="balanced"), 1, model_id="mistral5-nano-basalt"), "int8")
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="auto", autotune_mode="max_speed"), 1, model_id="mistral5-nano-basalt"), "fp8")
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="nvfp4"), 1, model_id="mistral5-nano-basalt"), "fp8")
            self.assertEqual(basalt_engine.effective_kv(cfg_mod.Config(basalt_kv="fp16"), 1, model_id="mistral5-nano-basalt"), "int8")
            self.assertEqual(basalt_engine.effective_drafter(cfg_mod.Config(spec_enabled=True), model_id="mistral5-nano-basalt"), "mtp")
            self.assertEqual(basalt_engine.effective_drafter(cfg_mod.Config(spec_enabled=False), model_id="mistral5-nano-basalt"), "none")
            self.assertEqual(basalt_engine.effective_context(cfg_mod.Config(autotune_mode="max_speed"), model_id="mistral5-nano-basalt"), 65_536)
            self.assertEqual(basalt_engine.effective_context(cfg_mod.Config(autotune_mode="balanced"), model_id="mistral5-nano-basalt"), 1_048_576)

            pack = tmp / "models" / "Mistral-5-Nano-Basalt" / "Mistral-5-Nano-Preview-MXFP4.basalt"
            pack.parent.mkdir(parents=True, exist_ok=True)
            pack.write_bytes(b"pack")

            # Solo command with vision on & MTP on
            cfg = cfg_mod.Config(model="mistral5-nano-basalt", basalt_kv="int8", vision=True, spec_enabled=True, slots=2)
            cmd, env = basalt_engine.build_command(
                cfg, rt10, pack.parent, Path("basalt_runner.py"),
                model_id="mistral-5-nano-basalt", model_key="mistral5-nano-basalt",
                pack_path=pack, gpu_index=0, host_ram_gib=64.0,
            )
            self.assertEqual(cmd[cmd.index("--kv") + 1], "int8")
            self.assertEqual(cmd[cmd.index("--spec") + 1], "4")
            self.assertEqual(cmd[cmd.index("--vision") + 1], "dynamic")
            self.assertEqual(cmd[cmd.index("--vram-reserve-mib") + 1], "512")
            self.assertEqual(cmd[cmd.index("--max-running") + 1], "2")
            for forbidden in ("--drafter", "--loop-adapter", "--adapt-every", "--kv-pool", "--ple-io"):
                self.assertNotIn(forbidden, cmd)
            self.assertEqual(env.get("AI_STATION_BASALT_SKIP_PLE"), "1")
            self.assertNotIn("AI_STATION_BASALT_FREE_TOOLS", env)
            self.assertNotIn("AI_STATION_BASALT_DENSE", env)

            # 2-GPU command must use `--gpu-mode peer` (NEVER `split`), and vision=False -> `--vision off`
            cfg_peer = cfg_mod.Config(model="mistral5-nano-basalt", basalt_kv="nvfp4", vision=False, spec_enabled=False, second_gpu=True)
            cmd2, _ = basalt_engine.build_command(
                cfg_peer, rt10, pack.parent, Path("basalt_runner.py"),
                model_id="mistral-5-nano-basalt", model_key="mistral5-nano-basalt",
                pack_path=pack, gpu_index=0, second_gpu_index=1, host_ram_gib=64.0,
            )
            self.assertEqual(cmd2[cmd2.index("--gpu-mode") + 1], "peer")
            self.assertEqual(cmd2[cmd2.index("--gpu") + 1], "0,1")
            self.assertEqual(cmd2[cmd2.index("--kv") + 1], "fp8")
            self.assertEqual(cmd2[cmd2.index("--spec") + 1], "0")
            self.assertEqual(cmd2[cmd2.index("--vision") + 1], "off")

            # Route flags: omitted when runtime flags.toml lacks mistral5 support, emitted when supported, and never duplicated
            cfg_route = cfg_mod.Config(
                model="mistral5-nano-basalt", basalt_kv="int8",
                basalt_route_tail_skip=6, basalt_route_prior=0.05,
            )
            cmd_no_route, _ = basalt_engine.build_command(
                cfg_route, rt10, pack.parent, Path("basalt_runner.py"),
                model_id="mistral-5-nano-basalt", model_key="mistral5-nano-basalt",
                pack_path=pack, gpu_index=0, host_ram_gib=64.0,
            )
            self.assertNotIn("--route-tail-skip", cmd_no_route)
            self.assertNotIn("--route-prior", cmd_no_route)

            rt10_turbo = _make_fake_basalt_runtime(
                tmp / "engine" / "basalt-0.10.0-loop1", with_mistral5=True, with_route_flags=True,
            )
            cmd_route, _ = basalt_engine.build_command(
                cfg_route, rt10_turbo, pack.parent, Path("basalt_runner.py"),
                model_id="mistral-5-nano-basalt", model_key="mistral5-nano-basalt",
                pack_path=pack, gpu_index=0, host_ram_gib=64.0,
            )
            self.assertEqual(cmd_route[cmd_route.index("--route-tail-skip") + 1], "6")
            self.assertEqual(cmd_route[cmd_route.index("--route-prior") + 1], "0.05")

            cfg_override = cfg_mod.Config(
                model="mistral5-nano-basalt", basalt_kv="int8",
                basalt_route_tail_skip=6, basalt_route_prior=0.05,
                extra_args="--route-tail-skip 7 --route-prior 0.1",
            )
            cmd_override, _ = basalt_engine.build_command(
                cfg_override, rt10_turbo, pack.parent, Path("basalt_runner.py"),
                model_id="mistral-5-nano-basalt", model_key="mistral5-nano-basalt",
                pack_path=pack, gpu_index=0, host_ram_gib=64.0,
            )
            self.assertEqual(cmd_override.count("--route-tail-skip"), 1)
            self.assertEqual(cmd_override[cmd_override.index("--route-tail-skip") + 1], "7")
            self.assertEqual(cmd_override.count("--route-prior"), 1)
            self.assertEqual(cmd_override[cmd_override.index("--route-prior") + 1], "0.1")

    def test_basalt_and_llamacpp_provisioning_and_derisked_convert(self) -> None:
        with isolated_env() as tmp:
            models_dir = tmp / "models"
            work_dir = tmp / "work"
            cfg = cfg_mod.Config(storage_dir=str(work_dir), models_dir=str(models_dir), scan_dirs=[])

            # Basalt 0.8.0 -> engine_ready=False for mistral5; installing 0.10.0 -> engine_ready=True
            _make_fake_basalt_runtime(work_dir / "engine" / "basalt-0.8.0-loop1", with_mistral5=False)
            res08 = provision.resolve_model_assets(cfg, "mistral5-nano-basalt")
            self.assertFalse(res08["engine_ready"])
            self.assertIn("0.10.0+", res08["engine_label"])

            res_derisk = provision.resolve_model_assets(cfg, "mistral5-nano-basalt-derisked")
            self.assertTrue(any(f["key"] == "basalt_mistral5_pack" for f in res_derisk["files"]))

            _make_fake_basalt_runtime(work_dir / "engine" / "basalt-0.10.0", with_mistral5=True)
            res10 = provision.resolve_model_assets(cfg, "mistral5-nano-basalt")
            self.assertTrue(res10["engine_ready"])

            # Provisioning mistral5-nano-basalt-derisked downloads Blackfrost shards, auto-installs converter tools, and invokes converter
            downloaded_urls: list[str] = []
            converted_calls: list[tuple[Path, Path, Path | None]] = []
            conv_install_calls: list[Path] = []
            fake_conv_root = work_dir / "engine" / basalt_engine.V0100_CONVERTER_BUILD

            def fake_dl(url, dest, **kwargs):
                downloaded_urls.append(url)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"dl")
                return dest

            def fake_install_conv(prefix, progress, cancelled, log, *, runtime_root=None):
                conv_install_calls.append(prefix)
                return fake_conv_root

            def fake_convert(py_exe, vendor_dir, rt, ckpt_dir, out_pack, **kwargs):
                converted_calls.append((ckpt_dir, out_pack, kwargs.get("converter_root")))
                out_pack.write_bytes(b"pack")
                return out_pack

            with mock.patch("ai_station.provision.download_file_resumable", side_effect=fake_dl), \
                 mock.patch("ai_station.engines.basalt.install_v0100_converter", side_effect=fake_install_conv), \
                 mock.patch("ai_station.engines.basalt.convert_mistral5_via_basalt_python", side_effect=fake_convert), \
                 mock.patch("ai_station.engines.qwen4.find_executable", return_value=tmp / "fake-cuda" / "llama-server.exe"):
                provision.provision_model(cfg, basalt_engine.KEY_MISTRAL5_DERISKED, "cuda", card=RTX_5090, host_ram_gib=64.0)
            self.assertEqual(len(conv_install_calls), 1)
            self.assertEqual(len(converted_calls), 1)
            self.assertEqual(converted_calls[0][2], fake_conv_root)
            self.assertTrue(any("Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked" in u for u in downloaded_urls))

            # llama.cpp b13435 does NOT satisfy llama_mistral5; b13525 DOES
            _make_fake_llama_bin(work_dir / "bin" / "b13435-cuda", backend="cuda")
            inst_old = provision.check_installation(cfg, "mistral5-nano-fast-iq2", "cuda", card=RTX_4090, host_ram_gib=64.0)
            self.assertFalse(inst_old["engine_ready"])
            self.assertIn(llamacpp_engine.NEMOCHONK_LLAMA_TAG, inst_old["assets"]["engine_label"])

            _make_fake_llama_bin(work_dir / "bin" / f"{llamacpp_engine.NEMOCHONK_LLAMA_TAG}-cuda", backend="cuda")
            inst_new = provision.check_installation(cfg, "mistral5-nano-fast-iq2", "cuda", card=RTX_4090, host_ram_gib=64.0)
            self.assertTrue(inst_new["engine_ready"])

    def test_llamacpp_mistral5_command_builder_and_moe_offload(self) -> None:
        self.assertEqual(llamacpp_engine.mistral5_reasoning_effort("none"), "low")
        self.assertEqual(llamacpp_engine.mistral5_reasoning_effort("minimal"), "low")
        self.assertEqual(llamacpp_engine.mistral5_reasoning_effort("low"), "low")
        self.assertEqual(llamacpp_engine.mistral5_reasoning_effort("medium"), "high")
        self.assertEqual(llamacpp_engine.mistral5_reasoning_effort("high"), "high")
        self.assertEqual(llamacpp_engine.mistral5_reasoning_effort("xhigh"), "max")
        self.assertEqual(llamacpp_engine.mistral5_reasoning_effort("max"), "max")

        # 28 exact MoE blocks in NemoChonk (skipping dense/no-FFN blocks 0, 1, 2, 6, 11, ...)
        self.assertEqual(len(llamacpp_engine.NEMOCHONK_MOE_BLOCKS), 28)
        self.assertEqual(llamacpp_engine.mistral5_cpu_moe_override(0), "")
        self.assertEqual(llamacpp_engine.mistral5_cpu_moe_override(4), r"blk\.(3|4|5|7)\.ffn_.*_exps\.=CPU")

        cfg = cfg_mod.Config(model="mistral5-nano-cyber-derisked-iq3", reasoning_effort="xhigh", vision=True, spec_enabled=True)
        cmd, env = llamacpp_engine.build_mistral5_command(
            cfg,
            Path("llama-server.exe"),
            target_path=Path("Nano-95B-A7B-DERISKED-UD-IQ3_XXS.gguf"),
            model_id="mistral-5-nano",
            subagent_model_id="",
            context=262_144,
            kv_k="q8_0",
            kv_v="q8_0",
            batch_size=2048,
            ubatch_size=512,
            backend="cuda",
            spec_type="draft-mtp",
            drafter_path=Path("mtp-Nano-95B-A7B-DERISKED-MXFP4-Q8_0.gguf"),
            draft_max=3,
            mmproj_path=Path("mmproj-Nano-95B-A7B-DERISKED-BF16.gguf"),
            cpu_layers=6,
            gpu_index=0,
            card=RTX_4090,
        )
        self.assertEqual(cmd[cmd.index("--reasoning-effort") + 1], "max")
        self.assertEqual(cmd[cmd.index("--temp") + 1], "1.0")
        self.assertEqual(cmd[cmd.index("--top-p") + 1], "1.0")
        self.assertEqual(cmd[cmd.index("--min-p") + 1], "0.005")
        self.assertEqual(cmd[cmd.index("-ot") + 1], r"blk\.(3|4|5|7|8|9)\.ffn_.*_exps\.=CPU")
        self.assertIn("--threads", cmd)
        self.assertIn("--mmproj", cmd)
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "3")
        self.assertIn("--spec-draft-model", cmd)
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")

    def test_vram_plans_across_gpus_and_pool_and_clients(self) -> None:
        # RTX 5090 (32 GB Blackwell + 64 GB RAM): Basalt 1M ctx + hot experts + MTP + dynamic vision
        p5090 = vram.plan_fit(cfg_mod.Config(model="mistral5-nano-basalt", vision=True, slots=2), "mistral5-nano-basalt", RTX_5090, host_ram_gib=64.0)
        self.assertTrue(p5090["ok"])
        self.assertEqual(p5090["context"], 1_048_576)
        self.assertEqual(p5090["basalt_kv_effective"], "int8")
        self.assertEqual(p5090["spec_type"], "mtp")
        self.assertGreater(p5090["basalt_experts_per_layer"], 150)

        # RTX 5090 + 3080 Ti peer mode sets split=True and peer=True
        p5090_peer = vram.plan_fit(
            cfg_mod.Config(model="mistral5-nano-basalt", second_gpu=True),
            "mistral5-nano-basalt", RTX_5090, second_card=RTX_3080_TI, host_ram_gib=64.0,
        )
        self.assertTrue(p5090_peer["ok"])
        self.assertTrue(p5090_peer["split"])
        self.assertTrue(p5090_peer["peer"])

        # RTX 5090 with Unsloth Fast IQ2_XXS (26.8 GB) & Cyber Derisked IQ2_XXS (28.3 GB): 100% VRAM resident (0 CPU offload)
        p5090_iq2 = vram.plan_fit(cfg_mod.Config(model="mistral5-nano-fast-iq2", vision=False), "mistral5-nano-fast-iq2", RTX_5090, host_ram_gib=32.0)
        self.assertTrue(p5090_iq2["ok"])
        self.assertEqual(p5090_iq2["cpu_layers"], 0)
        self.assertEqual(p5090_iq2["gpu_expert_pct"], 100)
        self.assertEqual(p5090_iq2["spec_type"], "ngram-mod")  # dropped 3.53 GB MTP to preserve 100% VRAM

        p5090_cyber_iq2 = vram.plan_fit(cfg_mod.Config(model="mistral5-nano-cyber-derisked-iq2", vision=False), "mistral5-nano-cyber-derisked-iq2", RTX_5090, host_ram_gib=32.0)
        self.assertTrue(p5090_cyber_iq2["ok"])
        self.assertLessEqual(p5090_cyber_iq2["cpu_layers"], 1)
        self.assertGreaterEqual(p5090_cyber_iq2["gpu_expert_pct"], 96)
        p5090_cyber_iq2_clean = vram.plan_fit(
            cfg_mod.Config(model="mistral5-nano-cyber-derisked-iq2", vision=False, slots=1, autotune_mode="max_speed"),
            "mistral5-nano-cyber-derisked-iq2", RTX_5090, host_ram_gib=32.0,
        )
        self.assertTrue(p5090_cyber_iq2_clean["ok"])
        self.assertEqual(p5090_cyber_iq2_clean["cpu_layers"], 0)
        self.assertEqual(p5090_cyber_iq2_clean["gpu_expert_pct"], 100)

        # RTX 5070 Ti (16 GB Blackwell + 64 GB RAM): Basalt fits with 256K ctx + RAM expert tier
        p5070ti = vram.plan_fit(cfg_mod.Config(model="mistral5-nano-basalt"), "mistral5-nano-basalt", RTX_5070_TI, host_ram_gib=64.0)
        self.assertTrue(p5070ti["ok"])
        self.assertEqual(p5070ti["context"], 262_144)

        # Non-Blackwell RTX 4090 rejected for Basalt, fits Official MXFP4 / GSQ IQ3 / Cyber IQ3 / Concise via MoE offload
        self.assertFalse(vram.plan_fit(cfg_mod.Config(model="mistral5-nano-basalt"), "mistral5-nano-basalt", RTX_4090, host_ram_gib=64.0)["ok"])
        for mid in ("mistral5-nano-official-mxfp4", "mistral5-nano-fast-gsq-iq3", "mistral5-nano-cyber-derisked-iq3", "mistral5-nano-concise-q2k"):
            p = vram.plan_fit(cfg_mod.Config(model=mid, vision=False), mid, RTX_4090, host_ram_gib=64.0)
            self.assertTrue(p["ok"], mid)
            self.assertGreater(p["cpu_layers"], 0, mid)
            self.assertLess(p["cpu_layers"], 28, mid)

        # RX 9070 XT (16 GB AMD) & RTX 3080 Ti (12 GB): compact IQ2 models fit cleanly
        for card_row in (RX_9070_XT, RTX_3080_TI):
            for mid in ("mistral5-nano-fast-iq2", "mistral5-nano-uncensored-iq2", "mistral5-nano-cyber-derisked-iq2"):
                p = vram.plan_fit(cfg_mod.Config(model=mid, vision=False), mid, card_row, host_ram_gib=48.0)
                self.assertTrue(p["ok"], (card_row["name"], mid))

        # No GPU detected fails honestly
        p_none = vram.plan_fit(cfg_mod.Config(model="mistral5-nano-basalt"), "mistral5-nano-basalt", None)
        self.assertFalse(p_none["ok"])
        self.assertIn("No GPU detected", p_none["error"])

        # Hardware picks across tiers
        self.assertEqual(hardware.recommend_for_hardware(RTX_5090, host_ram_gib=64.0)["family_picks"]["mistral5"], "mistral5-nano-basalt")
        self.assertEqual(hardware.recommend_for_hardware(RTX_5090, host_ram_gib=32.0)["family_picks"]["mistral5"], "mistral5-nano-fast-iq2")
        self.assertEqual(hardware.recommend_for_hardware(RTX_5070_TI, host_ram_gib=64.0)["family_picks"]["mistral5"], "mistral5-nano-basalt")
        self.assertEqual(hardware.recommend_for_hardware(RTX_4090, host_ram_gib=64.0)["family_picks"]["mistral5"], "mistral5-nano-fast-gsq-iq3")
        self.assertEqual(hardware.recommend_for_hardware(RX_9070_XT, host_ram_gib=48.0)["family_picks"]["mistral5"], "mistral5-nano-fast-iq2")
        self.assertEqual(hardware.recommend_for_hardware(RTX_3080_TI, host_ram_gib=32.0)["family_picks"]["mistral5"], "mistral5-nano-fast-iq2")

        # Clients & Model Pool
        compat = clients.family_compat("mistral5")
        self.assertTrue(compat["supportsDeveloperRole"])
        self.assertTrue(compat["supportsReasoningEffort"])
        self.assertEqual(compat["default_effort"], "high")
        self.assertEqual(compat["reasoning_levels"], ["low", "high", "max"])
        self.assertIn("llama_mistral5", model_pool.SUPPORTED_ENGINES)
        self.assertTrue(model_pool.supports_split("mistral5-nano-basalt", "basalt"))
        self.assertTrue(model_pool.supports_split("mistral5-nano-official-mxfp4", "llama_mistral5"))

    def test_mistral5_presets_hardware_adaptation_and_http_api(self) -> None:
        host_64 = {"ram_total_gib": 64.0, "ram_avail_gib": 48.0}
        host_32 = {"ram_total_gib": 32.0, "ram_avail_gib": 24.0}

        # 32 GB Blackwell + 64 GB RAM -> all 4 presets use Basalt 0.10.0 MXFP4
        p5090 = {p["id"]: p for p in autotune.build_mistral5_profiles(cfg_mod.Config(), RTX_5090, host=host_64)}
        self.assertEqual(tuple(p5090.keys()), autotune.MISTRAL5_DEFAULT_PROFILE_IDS)
        self.assertEqual(p5090["mistral5_fast"]["model_id"], "mistral5-nano-basalt")
        self.assertEqual(p5090["mistral5_fast"]["patch"]["basalt_kv"], "fp8")
        self.assertEqual(p5090["mistral5_fast"]["patch"]["context_size"], 65_536)
        self.assertFalse(p5090["mistral5_fast"]["patch"]["vision"])
        self.assertEqual(p5090["mistral5_official"]["model_id"], "mistral5-nano-basalt")
        self.assertTrue(p5090["mistral5_official"]["recommended"])
        self.assertEqual(p5090["mistral5_official"]["patch"]["basalt_kv"], "int8")
        self.assertTrue(p5090["mistral5_official"]["patch"]["vision"])
        self.assertEqual(p5090["mistral5_official"]["patch"]["slots"], 2)
        self.assertEqual(p5090["mistral5_uncensored"]["model_id"], "mistral5-nano-basalt-heretic")
        self.assertEqual(p5090["mistral5_cyber"]["model_id"], "mistral5-nano-basalt-derisked")
        for pid, p in p5090.items():
            self.assertTrue(p["ok"], pid)

        # Mutual exclusivity of active preset matching between mistral5_fast and mistral5_official
        cfg_fast = cfg_mod.Config(
            model="mistral5-nano-basalt", autotune_mode="max_speed",
            basalt_kv="fp8", vision=False, slots=1, spec_enabled=True, context_size=65_536,
        )
        p_act = {p["id"]: p for p in autotune.build_mistral5_profiles(cfg_fast, RTX_5090, active_model_id="mistral5-nano-basalt", host=host_64)}
        self.assertTrue(p_act["mistral5_fast"]["active"])
        self.assertFalse(p_act["mistral5_official"]["active"])

        # 32 GB Blackwell + 32 GB RAM -> adapts to 100%-VRAM compact GGUFs instead of spilling Basalt to SSD
        p5090_32g = {p["id"]: p for p in autotune.build_mistral5_profiles(cfg_mod.Config(), RTX_5090, host=host_32)}
        self.assertEqual(p5090_32g["mistral5_fast"]["model_id"], "mistral5-nano-fast-iq2")
        self.assertEqual(p5090_32g["mistral5_uncensored"]["model_id"], "mistral5-nano-uncensored-iq2")
        self.assertEqual(p5090_32g["mistral5_cyber"]["model_id"], "mistral5-nano-cyber-derisked-iq2")
        for pid, p in p5090_32g.items():
            self.assertTrue(p["ok"], pid)

        # 24 GB non-Blackwell + 64 GB RAM -> llama.cpp GGUFs (Fast IQ2, GSQ IQ3, Uncensored Q3, Cyber Derisked IQ3)
        p4090 = {p["id"]: p for p in autotune.build_mistral5_profiles(cfg_mod.Config(), RTX_4090, host=host_64)}
        self.assertEqual(p4090["mistral5_fast"]["model_id"], "mistral5-nano-fast-iq2")
        self.assertEqual(p4090["mistral5_official"]["model_id"], "mistral5-nano-fast-gsq-iq3")
        self.assertEqual(p4090["mistral5_uncensored"]["model_id"], "mistral5-nano-uncensored-q3km")
        self.assertEqual(p4090["mistral5_cyber"]["model_id"], "mistral5-nano-cyber-derisked-iq3")
        for pid, p in p4090.items():
            self.assertTrue(p["ok"], pid)

        # 16 GB AMD + 48 GB RAM -> compact GSQ/IQ2 presets
        p9070 = {p["id"]: p for p in autotune.build_mistral5_profiles(cfg_mod.Config(), RX_9070_XT, host={"ram_total_gib": 48.0, "ram_avail_gib": 38.0})}
        self.assertEqual(p9070["mistral5_fast"]["model_id"], "mistral5-nano-fast-iq2")
        self.assertEqual(p9070["mistral5_official"]["model_id"], "mistral5-nano-gsq-iq2xs")
        self.assertEqual(p9070["mistral5_uncensored"]["model_id"], "mistral5-nano-uncensored-iq2")
        self.assertEqual(p9070["mistral5_cyber"]["model_id"], "mistral5-nano-cyber-derisked-iq2")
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
                self.assertIn("profileTabMistral5", html)
                self.assertIn('data-fam="mistral5"', html)
                self.assertIn('data-fam-group="mistral5"', html)

                pres = json.loads(urllib.request.urlopen(f"{base}/api/presets").read().decode("utf-8"))
                self.assertEqual(len(pres["mistral5_profiles"]), 4)

                st = json.loads(urllib.request.urlopen(f"{base}/api/state").read().decode("utf-8"))
                self.assertEqual(len(st["mistral5_profiles"]), 4)

                for pid, expected_mid in (
                    ("mistral5_fast", "mistral5-nano-basalt"),
                    ("mistral5_uncensored", "mistral5-nano-basalt-heretic"),
                    ("mistral5_cyber", "mistral5-nano-basalt-derisked"),
                    ("mistral5_official", "mistral5-nano-basalt"),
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

    def test_local_mistral5_gguf_with_local_mtp_drafter_launches_with_spec_draft_model(self) -> None:
        # BH-055: _plan_llama_mistral5 must include "drafter" so local Mistral 5 Nano GGUFs pass --spec-draft-model.
        def _write_gguf(path: Path, kv_pairs: dict) -> None:
            buf = bytearray(b"GGUF")
            buf += struct.pack("<IQQ", 3, 0, len(kv_pairs))
            for k, v in kv_pairs.items():
                kb = k.encode("utf-8")
                buf += struct.pack("<Q", len(kb)) + kb
                if isinstance(v, str):
                    vb = v.encode("utf-8")
                    buf += struct.pack("<IQ", 8, len(vb)) + vb
                elif isinstance(v, int):
                    buf += struct.pack("<II", 4, v)
            path.write_bytes(bytes(buf))

        with isolated_env() as tmp:
            work_dir = tmp / "work"
            models_dir = tmp / "models"
            models_dir.mkdir(parents=True)
            target_p = models_dir / "Custom-NemoChonk-Nano-95B-IQ2_XXS.gguf"
            mtp_p = models_dir / "mtp-Custom-NemoChonk-Nano-95B-Q8_0.gguf"
            _write_gguf(target_p, {
                "general.architecture": "nemochonk",
                "general.name": "Custom NemoChonk Nano 95B",
                "nemochonk.block_count": 40,
                "nemochonk.embedding_length": 3072,
                "nemochonk.attention.head_count": 16,
                "nemochonk.attention.head_count_kv": 1,
                "nemochonk.attention.key_length": 256,
                "nemochonk.expert_count": 512,
                "nemochonk.expert_used_count": 10,
                "nemochonk.context_length": 1_048_576,
            })
            _write_gguf(mtp_p, {
                "general.architecture": "nemochonk",
                "general.name": "MTP Custom NemoChonk Nano 95B",
                "nemochonk.block_count": 1,
                "nemochonk.embedding_length": 3072,
            })
            _make_fake_llama_bin(work_dir / "bin" / f"{llamacpp_engine.NEMOCHONK_LLAMA_TAG}-cuda", backend="cuda")

            lib = gguf_meta.scan_local_library([models_dir])
            self.assertEqual(len(lib.models), 1)
            self.assertEqual(len(lib.drafters), 1)
            local_id = lib.models[0]["id"]
            # Size target & drafter realistically (~20 GiB + ~2 GiB) so drafter fits cleanly on 32 GB GPU
            lib.models[0]["bytes"] = 20 * (1024 ** 3)
            lib.drafters[0]["bytes"] = 2 * (1024 ** 3)

            cfg = cfg_mod.Config(
                storage_dir=str(work_dir), models_dir=str(models_dir), scan_dirs=[],
                model=local_id, context_size=262_144, vision=False, spec_enabled=True,
            )
            plan = vram.plan_fit(cfg, local_id, RTX_5090, library=lib, host_ram_gib=64.0)
            self.assertTrue(plan["ok"], plan.get("error"))
            self.assertFalse(plan["drafter_dropped"])
            self.assertEqual(plan["spec_type"], "ngram-mod,draft-mtp")
            self.assertIsNotNone(plan.get("drafter"))
            self.assertEqual(Path(plan["drafter"]["path"]), mtp_p.resolve())

            launch = supervisor.build_launch_spec(cfg, local_id, "cuda", RTX_5090, library=lib, host_ram_gib=64.0)
            self.assertTrue(launch["ok"], launch.get("error"))
            cmd = launch["cmd"]
            self.assertIn("--spec-draft-model", cmd)
            self.assertEqual(Path(cmd[cmd.index("--spec-draft-model") + 1]), mtp_p.resolve())

            # When VRAM is tight and drafter is dropped to save MoE layers, plan["drafter"] must be None
            tight_card = dict(RTX_3080_TI, index=0)
            lib.models[0]["bytes"] = 26 * (1024 ** 3)
            lib.drafters[0]["bytes"] = 4 * (1024 ** 3)
            plan_dropped = vram.plan_fit(cfg, local_id, tight_card, library=lib, host_ram_gib=64.0)
            self.assertTrue(plan_dropped["ok"], plan_dropped.get("error"))
            self.assertTrue(plan_dropped["drafter_dropped"])
            self.assertIsNone(plan_dropped.get("drafter"))

    def test_mistral5_gguf_split_budget_consistency_and_q4_stepdown(self) -> None:
        # BH-056 Part A: Multi-GPU split accounts for 2nd-GPU overhead and keeps cpu_layers/offload_gib/needed_gib consistent.
        cfg_split = cfg_mod.Config(model="mistral5-nano-official-mxfp4", second_gpu=True, vision=False, spec_enabled=False)
        p_overflow = vram.plan_fit(
            cfg_split, "mistral5-nano-official-mxfp4", RTX_5090, second_card=RTX_3080_TI, host_ram_gib=64.0,
        )
        self.assertTrue(p_overflow["ok"], p_overflow.get("error"))
        self.assertTrue(p_overflow["split"])
        # 53.4 GB (~49.7 GiB) exceeds RTX 5090 (30,000 MiB) + RTX 3080 Ti (11,500 MiB) = ~40.5 GiB combined -> must spill!
        self.assertGreater(p_overflow["cpu_layers"], 0)
        self.assertLess(p_overflow["gpu_expert_pct"], 100)
        self.assertGreater(p_overflow["offload_gib"], 0.0)
        combined_free_gib = (RTX_5090["mem_free"] + RTX_3080_TI["mem_free"]) / 1024.0
        self.assertLessEqual(p_overflow["needed_gib"], combined_free_gib + 0.05)
        self.assertGreater(p_overflow["fixed_gib"] + p_overflow["offload_gib"], 49.0)

        # Model that fits 100% across both GPUs reports 0 cpu_layers/offload_gib and includes 2nd-GPU split overhead vs solo
        cfg_iq2_solo = cfg_mod.Config(model="mistral5-nano-fast-iq2", second_gpu=False, vision=False, spec_enabled=False, context_size=131_072)
        cfg_iq2_split = cfg_mod.Config(model="mistral5-nano-fast-iq2", second_gpu=True, vision=False, spec_enabled=False, context_size=131_072)
        p_solo = vram.plan_fit(cfg_iq2_solo, "mistral5-nano-fast-iq2", RTX_5090, host_ram_gib=64.0)
        p_split = vram.plan_fit(cfg_iq2_split, "mistral5-nano-fast-iq2", RTX_5090, second_card=RTX_3080_TI, host_ram_gib=64.0)
        self.assertTrue(p_solo["ok"] and p_split["ok"])
        self.assertTrue(p_split["split"])
        self.assertEqual(p_split["cpu_layers"], 0)
        self.assertEqual(p_split["gpu_expert_pct"], 100)
        self.assertEqual(p_split["offload_gib"], 0.0)
        self.assertGreater(p_split["needed_gib"], p_solo["needed_gib"])

        # BH-056 Part B: Q4_0 step-down includes 1M and 512K instead of dropping straight to 256K.
        cfg_1m = cfg_mod.Config(
            model="mistral5-nano-official-mxfp4", context_size=1_048_576, kv_cache="auto",
            vision=False, spec_enabled=False, fit_context=True,
        )
        # ~13.0 GiB free: Q8_0 1M fails on Windows & Linux, Q4_0 1M fits on both
        card_1m_q4 = dict(RTX_4090, mem_free=13_300.0)
        p_1m = vram.plan_fit(cfg_1m, "mistral5-nano-official-mxfp4", card_1m_q4, host_ram_gib=64.0)
        self.assertTrue(p_1m["ok"], p_1m.get("error"))
        self.assertTrue(p_1m["kv_downgraded"])
        self.assertEqual((p_1m["kv_k"], p_1m["kv_v"]), ("q4_0", "q4_0"))
        self.assertEqual(p_1m["context"], 1_048_576)

        # ~10.7 GiB free: Q4_0 1M fails on Windows & Linux, Q4_0 512K fits on both
        card_512k_q4 = dict(RTX_4090, mem_free=11_000.0)
        p_512k = vram.plan_fit(cfg_1m, "mistral5-nano-official-mxfp4", card_512k_q4, host_ram_gib=64.0)
        self.assertTrue(p_512k["ok"], p_512k.get("error"))
        self.assertTrue(p_512k["kv_downgraded"])
        self.assertEqual((p_512k["kv_k"], p_512k["kv_v"]), ("q4_0", "q4_0"))
        self.assertEqual(p_512k["context"], 524_288)


if __name__ == "__main__":
    unittest.main()
