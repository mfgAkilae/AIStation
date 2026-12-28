"""Tests for all 4 engine command builders and Supervisor single-owner cancellation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from ai_station import supervisor as sup_mod
from ai_station.config import Config
from ai_station.engines import basalt as basalt_engine
from ai_station.engines import basalt_ista
from ai_station.engines import llamacpp as llamacpp_engine
from ai_station.engines import q27 as q27_engine
from ai_station.engines import qwen4 as qwen4_engine
from ai_station.supervisor import Supervisor, probe_api
from tests.isolation import isolated_env


class EngineCommandTests(unittest.TestCase):
    def test_gemma4_command_never_passes_reasoning_effort(self) -> None:
        cfg = Config(model="gemma4-31b-q4xl-32g", slots=2, main_first=True, idle_unload_minutes=15)
        tuning = cfg.resolve_gemma_tuning("gemma4-coding")
        cmd, env = llamacpp_engine.build_gemma_command(
            cfg, Path("/bin/llama-server"),
            target_path=Path("/models/gemma4.gguf"),
            model_id="gemma-4", subagent_model_id="gemma-4-subagent",
            context=131072, kv_k="q8_0", kv_v="nvfp4",
            batch_size=2048, ubatch_size=512, backend="cuda",
            tuning=tuning, spec_type="ngram-mod,draft-mtp",
            drafter_path=Path("/models/mtp.gguf"), draft_max=6, gpu_index=0,
        )
        self.assertNotIn("--reasoning-effort", cmd)
        self.assertIn("--reasoning", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-budget") + 1], "4096")
        self.assertNotIn("--backend-sampling", cmd)
        self.assertIn("--sleep-idle-seconds", cmd)
        self.assertIn("900", cmd)
        self.assertIn("gemma-4,gemma-4-subagent", cmd)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")

    def test_gemma_reasoning_modes_and_explicit_budgets(self):
        for args in ("--reasoning-budget=1024", "--reasoning-budget -1"):
            tuning = Config(extra_args=args).resolve_gemma_tuning()
            self.assertFalse(tuning["auto_reasoning_budget"])
            self.assertEqual(tuning["reasoning_budget"], -1)
        for options, mode, budget in [
            ({"reasoning_mode": "off"}, "off", None),
            ({"tuning_profile": "gemma4-fast"}, "off", None),
            ({"tuning_profile": "custom"}, "on", None),
            ({"reasoning_budget": 0}, "on", "0"),
            ({"reasoning_budget": 8192}, "on", "8192"),
        ]:
            with self.subTest(options=options):
                cfg = Config(**options)
                tuning = cfg.resolve_gemma_tuning("gemma4-creative")
                self.assertFalse(tuning.get("auto_reasoning_budget"))
                cmd, _ = llamacpp_engine.build_gemma_command(
                    cfg, Path("/bin/llama-server"), target_path=Path("/models/gemma4.gguf"),
                    model_id="gemma-4", subagent_model_id="sub", context=65536,
                    kv_k="q8_0", kv_v="q8_0", batch_size=2048, ubatch_size=512,
                    backend="cuda", tuning=tuning,
                )
                self.assertEqual(cmd[cmd.index("--reasoning") + 1], mode)
                self.assertEqual("--backend-sampling" in cmd, budget is None)
                if budget is None:
                    self.assertNotIn("--reasoning-budget", cmd)
                else:
                    self.assertEqual(cmd[cmd.index("--reasoning-budget") + 1], budget)

    def test_inkling_command_pins_dflash2_f16_draft_kv_and_reasoning_effort(self) -> None:
        cfg = Config(model="nvfp4-dflash2-32g", reasoning_effort="xhigh")
        cmd, _ = llamacpp_engine.build_inkling_command(
            cfg, Path("/bin/llama-server"),
            target_path=Path("/models/inkling.gguf"),
            model_id="inkling-2-mini", subagent_model_id="inkling-2-mini-subagent",
            context=262144, kv_k="nvfp4", kv_v="nvfp4",
            batch_size=4096, ubatch_size=1024, backend="cuda",
            spec_type="draft-dflash2", drafter_path=Path("/models/dflash2.gguf"),
            draft_max=7, gpu_index=0,
        )
        self.assertIn("--reasoning-effort", cmd)
        self.assertIn("xhigh", cmd)
        k_idx = cmd.index("--spec-draft-type-k")
        v_idx = cmd.index("--spec-draft-type-v")
        self.assertEqual(cmd[k_idx + 1], "f16")
        self.assertEqual(cmd[v_idx + 1], "f16")
        self.assertNotIn("-ot", cmd)

    def test_inkling_command_emits_looped_aware_prelude_coda_override_never_core(self) -> None:
        cfg = Config(model="iq3-dflash2", reasoning_effort="high")
        blocks = (0, 1, 2, 3, 4, 5, 18, 19)
        cmd, _ = llamacpp_engine.build_inkling_command(
            cfg, Path("/bin/llama-server"),
            target_path=Path("/models/Inkling-2-Mini-UD-IQ3_XXS.gguf"),
            model_id="inkling-2-mini", subagent_model_id="inkling-2-mini-subagent",
            context=65536, kv_k="q4_0", kv_v="q4_0",
            batch_size=2048, ubatch_size=512, backend="cuda",
            spec_type="ngram-mod,draft-dflash2", drafter_path=Path("/models/dflash2-q4.gguf"),
            draft_max=7, gpu_index=0, cpu_moe_blocks=blocks,
        )
        self.assertIn("-ot", cmd)
        ot_val = cmd[cmd.index("-ot") + 1]
        self.assertEqual(ot_val, r"blk\.(0|1|2|3|4|5|18|19)\.ffn_.*_exps\.=CPU")
        self.assertIn("--threads", cmd)
        self.assertNotIn("--n-cpu-moe", cmd)
        # Ensure none of the 12 Loop Core blocks (6..17) appear in the override regex
        for core_blk in range(6, 18):
            self.assertNotRegex(ot_val, rf"(?<!\d){core_blk}(?!\d)")

    def test_basalt_speed_waits_for_selected_gpu_before_sizing_experts(self) -> None:
        card = {"index": 0, "name": "RTX 5090", "mem_free": 32187}
        busy = dict(card, mem_free=19500)
        other = dict(card, index=1)
        plan = {"model_id": "qwen4-basalt", "basalt_cache_slots": 10240}
        cancel = mock.Mock()
        cancel.wait.return_value = False
        log = mock.Mock()
        with mock.patch.object(sup_mod.hardware, "_query_nvidia", side_effect=[
            [other, busy], [other, busy], [other, card],
        ]) as query:
            sup_mod._wait_for_basalt_experts(plan, "max_speed", card, cancel, log)
            self.assertEqual(query.call_count, 3)
            self.assertEqual(cancel.wait.call_count, 2)
        with mock.patch.object(sup_mod.hardware, "_query_nvidia", return_value=[busy]) as query:
            sup_mod._wait_for_basalt_experts(plan, "balanced", card, cancel, log)
            sup_mod._wait_for_basalt_experts(dict(plan, split=True), "max_speed", card, cancel, log)
            sup_mod._wait_for_basalt_experts(dict(plan, model_id="qwen4-basalt-mxfp8"), "max_speed", card, cancel, log)
            query.assert_not_called()
            cancel.wait.return_value = True
            sup_mod._wait_for_basalt_experts(plan, "max_speed", card, cancel, log)
            self.assertEqual(query.call_count, 1)
            cancel.wait.return_value = False
            sup_mod._wait_for_basalt_experts(plan, "max_speed", card, cancel, log)
            self.assertIn("RAM", log.call_args.args[0])

    def test_basalt_command_caps_expert_cache_and_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v073_rt = root / "basalt-0.7.3"
            py_rt = root / "basalt-0.6.2-21e0661f-station3"
            (py_rt / "vendor").mkdir(parents=True)
            cfg = Config(model="qwen4-basalt", api_key="secret12345678", slots=4, basalt_memory="ram", basalt_drafter="mtp")
            cmd, env = basalt_engine.build_command(
                cfg, v073_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt", py_env_root=py_rt, free_mib=18000.0, gpu_index=0,
            )
            # Basalt 0.7.3 uses native NVML adaptive expert swapping (no fixed --expert-cache) and tensor-core batched NVFP4 KV
            self.assertNotIn("--expert-cache", cmd)
            self.assertNotIn("--diag-fixed-experts", cmd)
            self.assertEqual(env.get("AI_STATION_BASALT_API_KEY"), "secret12345678")
            self.assertEqual(env.get("AI_STATION_BASALT_VENDOR"), str((py_rt / "vendor").resolve()))
            self.assertEqual(cmd[cmd.index("--kv") + 1], "nvfp4")
            self.assertEqual(cmd[cmd.index("--drafter") + 1], "mtp")

            # MXFP8 auto KV selects int8, 256K ctx, and auto MTP drafter (saves ~500 MiB VRAM for 8-bit experts)
            cfg_mx = Config(model="qwen4-basalt-mxfp8", slots=1, basalt_kv="auto")
            cmd_mx, env_mx = basalt_engine.build_command(
                cfg_mx, v073_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt-mxfp8", model_key="qwen4-basalt-mxfp8",
                py_env_root=py_rt, free_mib=30000.0, gpu_index=0,
            )
            self.assertEqual(cmd_mx[cmd_mx.index("--kv") + 1], "int8")
            self.assertEqual(cmd_mx[cmd_mx.index("--max-context") + 1], "262144")
            self.assertEqual(cmd_mx[cmd_mx.index("--drafter") + 1], "mtp")
            self.assertTrue(cmd_mx[cmd_mx.index("--model") + 1].endswith(basalt_engine.MXFP8_PACK))
            self.assertEqual(env_mx.get("AI_STATION_BASALT_RAM_MIN_GIB"), "48")

            # NVFP4 auto drafter omits --drafter so Basalt 0.7.3 picks DFlash-2 (or MTP on legacy packs)
            cmd_nv, _ = basalt_engine.build_command(
                Config(model="qwen4-basalt", slots=1, basalt_drafter="auto"), v073_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt", py_env_root=py_rt, free_mib=30000.0, gpu_index=0,
            )
            self.assertNotIn("--drafter", cmd_nv)

            # NVIDIA ModelOpt NVFP4 (BF16 PLE) pack uses pinned filename, 56 GiB RAM PLE threshold, 1M ctx, NVFP4 KV, and auto DFlash-2
            cmd_nvnv, env_nvnv = basalt_engine.build_command(
                Config(model="qwen4-basalt-nvidia-nvfp4", slots=1, basalt_kv="auto"), v073_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-nvidia-nvfp4", model_key="qwen4-basalt-nvidia-nvfp4",
                py_env_root=py_rt, free_mib=30000.0, gpu_index=0,
            )
            self.assertTrue(cmd_nvnv[cmd_nvnv.index("--model") + 1].endswith(basalt_engine.NVIDIA_PACK))
            self.assertEqual(cmd_nvnv[cmd_nvnv.index("--kv") + 1], "nvfp4")
            self.assertEqual(cmd_nvnv[cmd_nvnv.index("--max-context") + 1], "1048576")
            self.assertNotIn("--drafter", cmd_nvnv)
            self.assertEqual(env_nvnv.get("AI_STATION_BASALT_RAM_MIN_GIB"), "56")

            # Legacy 0.6.2 runtime (used for Looped-Qwen4) keeps explicit --expert-cache + --diag-fixed-experts and INT8 multi-slot
            cmd_leg, _ = basalt_engine.build_command(
                Config(model="qwen4-basalt", slots=4, basalt_kv="auto"), py_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt", free_mib=18000.0, gpu_index=0,
            )
            self.assertIn("--expert-cache", cmd_leg)
            self.assertIn("--diag-fixed-experts", cmd_leg)
            self.assertEqual(cmd_leg[cmd_leg.index("--kv") + 1], "int8")
            self.assertEqual(cmd_leg[cmd_leg.index("--spec") + 1], "8")

            # Explicit nvfp4 override is honored even on legacy 0.6.2 with 4 slots
            cfg_nvfp4 = Config(model="qwen4-basalt", slots=4, basalt_kv="nvfp4")
            cmd_nvfp4, _ = basalt_engine.build_command(
                cfg_nvfp4, py_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt", free_mib=28000.0, gpu_index=0,
            )
            self.assertEqual(cmd_nvfp4[cmd_nvfp4.index("--kv") + 1], "nvfp4")

    def test_basalt_ista_command_and_header_validation(self) -> None:
        import struct

        def _make_fake_basalt(path: Path, section_names: list[str]) -> None:
            total = 65536 + 4096
            buf = bytearray(total)
            struct.pack_into("<8sIIQ", buf, 0, b"BASALTMF", 2, len(section_names), total)
            for idx, sname in enumerate(section_names):
                pos = 64 + idx * 128
                raw = sname.encode("utf-8")[:63]
                buf[pos:pos + len(raw)] = raw
                struct.pack_into("<QQ", buf, pos + 64, 65536, 16)
            path.write_bytes(bytes(buf))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v073_rt = root / "basalt-0.7.3"
            py_rt = root / "basalt-0.6.2-21e0661f-station3"
            (py_rt / "vendor").mkdir(parents=True)
            req = sorted(basalt_ista.REQUIRED_SECTIONS)
            standalone_pack = root / basalt_engine.ISTA_IQ2_PACK
            grafted_pack = root / basalt_engine.ISTA_IQ3_PACK
            _make_fake_basalt(standalone_pack, req + ["mtp/dense", "mtp/experts"])
            _make_fake_basalt(grafted_pack, req + ["mtp/dense", "mtp/experts", "dflash2", "vision/mmproj"])

            self.assertTrue(basalt_ista.verify_pack_header(standalone_pack, min_bytes=65536))
            self.assertFalse(basalt_ista.verify_pack_header(standalone_pack, min_bytes=1024 * 1024))
            bad_pack = root / "corrupt.basalt"
            _make_fake_basalt(bad_pack, ["meta", "dense"])
            self.assertFalse(basalt_ista.verify_pack_header(bad_pack, min_bytes=65536))

            # Auto settings on ISTA IQ3_XXS with Loop T=2 -> 1M ctx, NVFP4 KV, Dec-7 MTP, 32 GiB RAM min, and --loop-adapter when present!
            loop_t2_dir = root / "models" / basalt_engine.LOOP_DIR / "t2"
            loop_t2_dir.mkdir(parents=True)
            for fname, (_, fsize, _) in basalt_engine.LOOP_ADAPTER_FILES["t2"].items():
                (loop_t2_dir / fname).write_bytes(b"\x00" * fsize)
            cfg_iq3 = Config(storage_dir=str(root), model="qwen4-basalt-ista-iq3xxs", basalt_loop="t2", basalt_kv="auto", basalt_drafter="auto")
            cmd_iq3, env_iq3 = basalt_engine.build_command(
                cfg_iq3, root / basalt_engine.BUILD, root, root / "boot.py",
                model_id="qwen4-35b-a3b-basalt-ista-iq3xxs", model_key="qwen4-basalt-ista-iq3xxs",
                pack_path=grafted_pack, py_env_root=py_rt, free_mib=30000.0, gpu_index=0,
            )
            self.assertEqual(cmd_iq3[cmd_iq3.index("--kv") + 1], "nvfp4")
            self.assertEqual(cmd_iq3[cmd_iq3.index("--max-context") + 1], "1048576")
            self.assertEqual(cmd_iq3[cmd_iq3.index("--drafter") + 1], "mtp")
            self.assertEqual(env_iq3.get("AI_STATION_BASALT_RAM_MIN_GIB"), "32")
            self.assertIn("--loop-adapter", cmd_iq3)
            self.assertNotIn("--expert-cache", cmd_iq3)

            # Explicit DFlash-2 works on grafted pack, but falls back cleanly to MTP on standalone pack without dflash2
            cfg_df = Config(model="qwen4-basalt-ista-iq3xxs", basalt_drafter="dflash2", vision=True)
            cmd_gr, _ = basalt_engine.build_command(
                cfg_df, v073_rt, root, root / "boot.py",
                model_id="qwen4-35b-a3b-basalt-ista-iq3xxs", model_key="qwen4-basalt-ista-iq3xxs",
                pack_path=grafted_pack, py_env_root=py_rt, free_mib=30000.0, gpu_index=0,
            )
            self.assertEqual(cmd_gr[cmd_gr.index("--drafter") + 1], "dflash2")
            self.assertEqual(cmd_gr[cmd_gr.index("--vision") + 1], "dynamic")

            cmd_st, _ = basalt_engine.build_command(
                Config(model="qwen4-basalt-ista-iq2s", basalt_drafter="dflash2", vision=True),
                v073_rt, root, root / "boot.py",
                model_id="qwen4-35b-a3b-basalt-ista-iq2s", model_key="qwen4-basalt-ista-iq2s",
                pack_path=standalone_pack, py_env_root=py_rt, free_mib=14000.0, gpu_index=0,
            )
            self.assertEqual(cmd_st[cmd_st.index("--drafter") + 1], "mtp")
            self.assertEqual(cmd_st[cmd_st.index("--vision") + 1], "off")

    def test_basalt_runtime_flags_supports_v07_and_v08_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "flags.toml").write_text(
                "[engine]\n"
                "dmtp-weights.flag = {value = 'FORMAT'}\n"
                "serve.help = 'stay resident'\n"
                "short-read.flag = {value = 'N', default = 64}\n"
                "[server]\n"
                "kv-pool.flag = {value = 'on|full|N'}\n"
                "[bench]\n"
                "community.flag = {}\n",
                encoding="utf-8",
            )
            flags = basalt_engine.runtime_flags(root)
            self.assertTrue({"dmtp-weights", "serve", "short-read", "kv-pool"}.issubset(flags))
            self.assertNotIn("community", flags)
            self.assertTrue(basalt_engine.runtime_supports_flag(root, "dmtp-weights"))
            self.assertFalse(basalt_engine.runtime_supports_flag(root, "community"))

            (data_dir / "flags.toml").write_text(
                "[engine.adapt-every]\ndefault = 4\n[server.prompt-cache]\ndefault = 6\n",
                encoding="utf-8",
            )
            self.assertEqual(basalt_engine.runtime_flags(root), frozenset({"adapt-every", "prompt-cache"}))

    def test_basalt_pack_header_supports_v3_single_file(self) -> None:
        import struct

        def _write(path: Path, ver: int, part: int = 0, extra: int = 0) -> None:
            names = sorted(basalt_ista.REQUIRED_SECTIONS) + ["head_i8"]
            total = 65536 + 4096
            buf = bytearray(total)
            struct.pack_into("<8sIIQBB", buf, 0, b"BASALTMF", ver, len(names), total, part, extra)
            for idx, sname in enumerate(names):
                pos = 64 + idx * 128
                raw = sname.encode("utf-8")
                buf[pos:pos + len(raw)] = raw
                struct.pack_into("<QQ", buf, pos + 64, 65536, 16)
            path.write_bytes(bytes(buf))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v3 = root / "single-v3.basalt"
            _write(v3, 3, part=0, extra=0)
            self.assertTrue(basalt_ista.verify_pack_header(v3, min_bytes=65536))
            self.assertIn("head_i8", basalt_ista.pack_sections(v3))

            v3_multi = root / "multi-v3.basalt"
            _write(v3_multi, 3, part=0, extra=1)
            self.assertFalse(basalt_ista.verify_pack_header(v3_multi, min_bytes=65536))

            v3_part2 = root / "part2-v3.basalt"
            _write(v3_part2, 3, part=1, extra=1)
            self.assertFalse(basalt_ista.verify_pack_header(v3_part2, min_bytes=65536))

            v4 = root / "future-v4.basalt"
            _write(v4, 4)
            self.assertFalse(basalt_ista.verify_pack_header(v4, min_bytes=65536))
            self.assertEqual(basalt_ista.pack_sections(v4), set())

    def test_basalt_command_conversation_cache_flags(self) -> None:
        cfg = Config(model="qwen4-basalt", slots=4)
        root = Path("/tmp/ai-station-test")
        cmd, _ = basalt_engine.build_command(
            cfg, root / "rt", root / "m", root / "boot.py",
            model_id="qwen4-35b-a3b-basalt", free_mib=30000.0, gpu_index=0, conversation_cache_gib=32,
        )
        self.assertEqual(cmd[cmd.index("--conversation-cache-mib") + 1], "32768")
        self.assertEqual(cmd[cmd.index("--conversation-cache-slots") + 1], "16")
        cmd_small, _ = basalt_engine.build_command(
            cfg, root / "rt", root / "m", root / "boot.py",
            model_id="qwen4-35b-a3b-basalt", free_mib=30000.0, gpu_index=0, conversation_cache_gib=2,
        )
        self.assertEqual(cmd_small[cmd_small.index("--conversation-cache-slots") + 1], "4")
        cmd_off, _ = basalt_engine.build_command(
            cfg, root / "rt", root / "m", root / "boot.py",
            model_id="qwen4-35b-a3b-basalt", free_mib=30000.0, gpu_index=0,
        )
        self.assertNotIn("--conversation-cache-mib", cmd_off)

    def test_launch_spec_passes_planned_conversation_cache_to_basalt(self) -> None:
        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30000.0}
        install = {"ready": True, "assets": {"engine_path": "/rt", "model_dir": "/m", "cuda_lib_dir": ""}}
        with mock.patch.object(sup_mod.provision, "check_installation", return_value=install):
            launch = sup_mod.build_launch_spec(
                Config(model="qwen4-basalt", slots=4), "qwen4-basalt", "cuda", rtx5090,
                host_ram_gib=247.7, avail_ram_gib=190.0,
            )
        self.assertTrue(launch["ok"], launch.get("error"))
        cmd = launch["cmd"]
        self.assertEqual(cmd[cmd.index("--conversation-cache-mib") + 1], str(47 * 1024))
        self.assertEqual(cmd[cmd.index("--conversation-cache-slots") + 1], "23")

    def test_basalt_loop2_performance_flags_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loop2_rt = root / "basalt-0.7.3-loop2"
            (loop2_rt / "data").mkdir(parents=True)
            (loop2_rt / "data" / "flags.toml").write_text(
                "\n".join(
                    f"[engine.{k}]"
                    for k in (
                        "kv-pool",
                        "conversation-cache-eviction",
                        "conversation-cache-min-tokens",
                        "prompt-cache",
                        "checkpoint-pool-mib",
                        "adapt-every",
                        "dmtp-weights",
                    )
                ),
                encoding="utf-8",
            )
            loop1_rt = root / "basalt-0.7.3-loop1"
            (loop1_rt / "bin").mkdir(parents=True)
            py_rt = root / "basalt-0.6.2-21e0661f-station3"
            (py_rt / "vendor").mkdir(parents=True)

            # ISTA on RTX 5090 + 248 GiB RAM gets 8 slots, value eviction, 8192 min-tokens,
            # 1M KV floor, 16 checkpoints / 16 GiB checkpoint pool, and --adapt-every 0.
            cfg = Config(model="qwen4-basalt-ista-cyber-sergiogmn", slots=8, basalt_drafter="dmtp")
            cmd, _ = basalt_engine.build_command(
                cfg, loop2_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-cyber-sergiogmn-basalt-ista",
                model_key="qwen4-basalt-ista-cyber-sergiogmn",
                py_env_root=py_rt, free_mib=30500.0, gpu_index=0,
                conversation_cache_gib=80, host_ram_gib=247.7,
            )
            self.assertEqual(cmd[cmd.index("--max-running") + 1], "8")
            self.assertEqual(cmd[cmd.index("--drafter") + 1], "dmtp")
            self.assertEqual(cmd[cmd.index("--conversation-cache-mib") + 1], "81920")
            self.assertEqual(cmd[cmd.index("--conversation-cache-slots") + 1], "40")
            self.assertEqual(cmd[cmd.index("--conversation-cache-eviction") + 1], "value")
            self.assertEqual(cmd[cmd.index("--conversation-cache-min-tokens") + 1], "8192")
            self.assertEqual(cmd[cmd.index("--kv-pool") + 1], "1M")
            self.assertEqual(cmd[cmd.index("--prompt-cache") + 1], "16")
            self.assertEqual(cmd[cmd.index("--checkpoint-pool-mib") + 1], "16384")
            self.assertEqual(cmd[cmd.index("--adapt-every") + 1], "0")

            # Tight 16 GB card skips --kv-pool floor and --adapt-every 0
            cmd_16g, _ = basalt_engine.build_command(
                Config(model="qwen4-basalt-ista-iq3xxs", slots=2),
                loop2_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt-ista-iq3xxs",
                model_key="qwen4-basalt-ista-iq3xxs",
                py_env_root=py_rt, free_mib=14800.0, gpu_index=0,
                conversation_cache_gib=8, host_ram_gib=64.0,
            )
            self.assertNotIn("--kv-pool", cmd_16g)
            self.assertNotIn("--adapt-every", cmd_16g)
            self.assertNotIn("--prompt-cache", cmd_16g)

            # Explicit extra_args override prevents duplicate auto flags
            cfg_ov = Config(
                model="qwen4-basalt-ista-iq3xxs", slots=4,
                extra_args="--kv-pool 2M --prompt-cache 24 --adapt-every 4",
            )
            cmd_ov, _ = basalt_engine.build_command(
                cfg_ov, loop2_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt-ista-iq3xxs",
                model_key="qwen4-basalt-ista-iq3xxs",
                py_env_root=py_rt, free_mib=30500.0, gpu_index=0,
                conversation_cache_gib=48, host_ram_gib=247.7,
            )
            self.assertEqual(cmd_ov.count("--kv-pool"), 1)
            self.assertEqual(cmd_ov[cmd_ov.index("--kv-pool") + 1], "2M")
            self.assertEqual(cmd_ov.count("--prompt-cache"), 1)
            self.assertEqual(cmd_ov[cmd_ov.index("--prompt-cache") + 1], "24")
            self.assertEqual(cmd_ov.count("--adapt-every"), 1)
            self.assertEqual(cmd_ov[cmd_ov.index("--adapt-every") + 1], "4")

            # Legacy loop1 runtime does not emit loop2-only flags and falls back cleanly from dmtp
            cmd_l1, _ = basalt_engine.build_command(
                cfg, loop1_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-cyber-sergiogmn-basalt-ista",
                model_key="qwen4-basalt-ista-cyber-sergiogmn",
                py_env_root=py_rt, free_mib=30500.0, gpu_index=0,
                conversation_cache_gib=80, host_ram_gib=247.7,
            )
            self.assertEqual(cmd_l1[cmd_l1.index("--drafter") + 1], "mtp")
            self.assertNotIn("--kv-pool", cmd_l1)
            self.assertNotIn("--conversation-cache-eviction", cmd_l1)
            self.assertNotIn("--prompt-cache", cmd_l1)
            self.assertNotIn("--adapt-every", cmd_l1)

            # Basalt 0.8.0+ (including -loop1 and managed 0.8.0-* directories) keeps loop2+ optimizations
            v080_rt = root / "basalt-0.8.0-loop1"
            (v080_rt / "data").mkdir(parents=True)
            (v080_rt / "data" / "flags.toml").write_text(
                "[engine]\nkv-pool.flag = {value = 'N'}\nadapt-every.flag = {value = 'N'}\n"
                "dmtp-weights.flag = {value = 'FORMAT'}\nloop-adapter.flag = {value = 'PATH'}\n",
                encoding="utf-8",
            )
            self.assertTrue(basalt_engine.is_loop2_v073_runtime(v080_rt))
            self.assertTrue(basalt_engine.is_loop2_v073_runtime(root / "0.8.0-2a44e5a362d2"))
            self.assertFalse(basalt_engine.is_loop2_v073_runtime(loop1_rt))
            cmd_080, env_080 = basalt_engine.build_command(
                cfg, v080_rt, root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-cyber-sergiogmn-basalt-ista",
                model_key="qwen4-basalt-ista-cyber-sergiogmn",
                py_env_root=py_rt, free_mib=30500.0, gpu_index=0,
                conversation_cache_gib=80, host_ram_gib=247.7,
            )
            self.assertEqual(cmd_080[cmd_080.index("--kv-pool") + 1], "1M")
            self.assertEqual(cmd_080[cmd_080.index("--adapt-every") + 1], "0")
            self.assertEqual(cmd_080[cmd_080.index("--drafter") + 1], "dmtp")
            self.assertEqual(env_080.get("AI_STATION_BASALT_COMMIT_AWARE"), "1")

    def test_q27_runner_compat_for_v012_signatures(self) -> None:
        from types import SimpleNamespace
        from ai_station.engines import q27_runner

        seen: list[tuple] = []

        class FakeHandler:
            def do_GET(self):
                return None

        class FakeServer:
            pass

        class FakeEngine:
            def submit(self, req, model_gen=None):
                seen.append((req, model_gen))
                return "ok"

        def orig_sampling(body, top_k_key="top_k", defaults=None):
            return {"temperature": (defaults or {}).get("temperature", 0.6), "top_k": body.get(top_k_key, 20), "defaults": defaults}

        srv = SimpleNamespace(
            Handler=FakeHandler, Server=FakeServer, EngineClient=FakeEngine,
            MODEL_NAME="qwen38-gittensor-dflash", sampling_of=orig_sampling,
        )
        q27_runner._install_reasoning_compat(srv)
        q27_runner._install_subagent(srv, "qwen38-gittensor-dflash-subagent", main_first=True)

        body = {}
        prof = {"chat_template_kwargs": {"custom": 1}, "reasoning_effort": "medium"}
        self.assertEqual(srv.template_kwargs(body, True, {"medium": "medium"}, prof), {"custom": 1, "reasoning_effort": "medium", "enable_thinking": True})
        self.assertEqual(srv.responses_template_kwargs({"reasoning": {"effort": "high"}}, True, {}, None)["reasoning_effort"], "xhigh")
        self.assertEqual(srv.anthropic_template_kwargs({"thinking": {"type": "disabled"}}, True, {}, None)["enable_thinking"], False)
        # Legacy 2-arg call (q27 0.8.1) still works
        self.assertEqual(srv.template_kwargs({"reasoning_effort": "none"}, True), {"enable_thinking": False})
        # sampling_of forwards defaults kwarg (q27 0.12.0)
        srv.template_kwargs(body, True, {}, None)
        samp = srv.sampling_of(body, defaults={"temperature": 0.4})
        self.assertEqual(samp["temperature"], 0.4)
        self.assertEqual(samp["defaults"], {"temperature": 0.4})
        # EngineClient.submit forwards model_gen (q27 0.12.0)
        FakeEngine().submit({"ids": [1]}, model_gen=7)
        self.assertEqual(seen, [({"ids": [1], "priority": 0}, 7)])

    def test_qwen4_llamacpp_command_includes_cpu_moe_and_ple(self) -> None:
        cfg = Config(model="qwen4-nvfp4", qwen4_profile="coding")
        cmd, _ = qwen4_engine.build_command(
            cfg, "qwen4-nvfp4", Path("/bin/llama-server"), Path("/models/q4"),
            free_mib=24000.0, gpu_index=0,
        )
        self.assertIn("--ple", cmd)
        self.assertIn("--n-cpu-moe", cmd)

    def test_q27_command_includes_spec_and_main_first(self) -> None:
        cfg = Config(model="qwen38-gittensor", slots=4, main_first=True, q27_kv="nvfp4")
        cmd, env = q27_engine.build_command(
            cfg, Path("/rt/q27"), Path("/m/w"), Path("/m/spec"),
            context=262144, subagent_context=65536, gpu_index=0,
        )
        self.assertIn("--draft-dir", cmd)
        self.assertIn("--kv-dtype", cmd)
        self.assertIn("nvfp4", cmd)
        self.assertEqual(env["AI_STATION_MAIN_FIRST"], "1")
        self.assertEqual(env["AI_STATION_SUBAGENT_CONTEXT"], "65536")

    def test_supervisor_stop_cancels_cleanly(self) -> None:
        sup = Supervisor(Config())
        sup.stop()
        snap = sup.snapshot()
        self.assertEqual(snap["state"], "stopped")

    def test_probe_api_waits_for_basalt_weight_load_completion(self) -> None:
        state = {"loaded": False, "loading": True}

        class FakeBasaltHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                del format, args

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({
                        "status": "ok",
                        "service": "basalt",
                        "loaded": state["loaded"],
                        "loading": state["loading"],
                    }).encode("utf-8")
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "qwen4-35b-a3b-basalt"}]}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), FakeBasaltHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            cfg = Config(api_host="127.0.0.1", api_port=srv.server_address[1])
            self.assertIsNone(probe_api(cfg, timeout=1.0, require_ready=True))
            state["loaded"] = True
            state["loading"] = False
            res = probe_api(cfg, timeout=1.0, require_ready=True)
            self.assertIsNotNone(res)
            self.assertEqual(res["models"], ["qwen4-35b-a3b-basalt"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_supervisor_stop_refuses_unmanaged_external_and_recovers_owned_pid(self) -> None:
        with isolated_env():
            cfg = Config(api_host="127.0.0.1", api_port=18991)
            sup = Supervisor(cfg)

            # Unmanaged external server: stop() must refuse honestly and NOT lie state="stopped"
            sup.state = "running"
            sup.external = True
            ok, msg = sup.stop()
            self.assertFalse(ok)
            self.assertIn("external", msg.lower())
            self.assertEqual(sup.state, "running")
            self.assertTrue(sup.external)

            # Station-owned engine surviving via engine-{port}.json: adopt_external recovers PID & stop kills it
            sup2 = Supervisor(cfg)
            popen_extra = {"start_new_session": True} if os.name != "nt" else {}
            dummy = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                **popen_extra,
            )
            try:
                sup_mod._write_engine_state(cfg, {
                    "pid": dummy.pid,
                    "port": cfg.api_port,
                    "model_id": "qwen4-basalt",
                    "api_model_id": "qwen4-35b-a3b-basalt",
                    "engine": "basalt",
                    "engine_label": "Basalt 0.6.2",
                    "family": "qwen4",
                    "started_at": time.time(),
                })
                with mock.patch.object(sup_mod, "probe_api", return_value={"ok": True, "models": ["qwen4-35b-a3b-basalt"]}), \
                        mock.patch.object(sup_mod, "_listening_pid_on_port", return_value=dummy.pid):
                    self.assertTrue(sup2.adopt_external())
                self.assertEqual(sup2.state, "running")
                self.assertFalse(sup2.external)
                self.assertEqual(sup2._adopted_pid, dummy.pid)
                self.assertEqual(sup2.model_id, "qwen4-basalt")

                ok2, _ = sup2.stop()
                self.assertTrue(ok2)
                self.assertEqual(sup2.state, "stopped")
                self.assertIsNone(sup2._adopted_pid)
                self.assertFalse(sup_mod._pid_alive(dummy.pid))
                self.assertFalse(sup_mod._engine_state_path(cfg).exists())
            finally:
                if dummy.poll() is None:
                    dummy.kill()
                    dummy.wait(timeout=5)

    def test_supervisor_stop_reports_error_when_terminate_fails_and_clears_free_before(self) -> None:
        with isolated_env():
            cfg = Config(api_host="127.0.0.1", api_port=18992)
            sup = Supervisor(cfg)

            class _FakeProc:
                pid = 999999

                def poll(self):
                    return None

            sup._proc = _FakeProc()  # type: ignore[assignment]
            sup.state = "running"
            sup.free_before = {"0|RTX 5090": 30000.0}
            with mock.patch.object(sup_mod, "_terminate_process_tree", return_value=False):
                ok, err = sup.stop()
            self.assertFalse(ok)
            self.assertEqual(sup.state, "error")
            self.assertIn("still running", err.lower())
            self.assertIsNotNone(sup._proc)

            with mock.patch.object(sup_mod, "_terminate_process_tree", return_value=True):
                ok2, _ = sup.stop()
            self.assertTrue(ok2)
            self.assertEqual(sup.state, "stopped")
            self.assertEqual(sup.free_before, {})

    def test_supervisor_refuses_start_when_port_occupied_and_cleans_child_on_exception(self) -> None:
        with isolated_env():
            cfg = Config(api_host="127.0.0.1", api_port=18993)
            sup = Supervisor(cfg)
            card = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30000.0}

            # Occupied port prevents spawning a doomed child
            with mock.patch.object(sup_mod, "probe_api", return_value={"ok": True, "models": ["existing"]}):
                ok, msg = sup.start("qwen4-basalt", "cuda", card)
            self.assertFalse(ok)
            self.assertIn("occupied", msg.lower())
            self.assertEqual(sup.state, "error")

            # Exception after Popen must terminate child and clear _proc / free_before
            sup2 = Supervisor(cfg)
            spawned_pids: list[int] = []
            orig_popen = subprocess.Popen

            def _tracking_popen(cmd, **kw):
                p = orig_popen(cmd, **kw)
                if cmd and cmd[0] == sys.executable:
                    spawned_pids.append(p.pid)
                return p

            fake_launch = {
                "ok": True,
                "model_id": "qwen4-basalt",
                "api_model_id": "qwen4-35b-a3b-basalt",
                "engine": "basalt",
                "engine_label": "Basalt 0.6.2",
                "family": "qwen4",
                "plan": {"ok": True, "context": 1048576, "kv_label": "NVFP4", "needed_gib": 26.5},
                "assets": {},
                "cmd": [sys.executable, "-c", "import time; time.sleep(30)"],
                "env": dict(os.environ),
            }
            calls = {"n": 0}

            def _probe_side_effect(*_a, **_kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    return None  # pre-spawn port check passes
                raise RuntimeError("injected worker crash")

            with (
                mock.patch.object(sup_mod, "build_launch_spec", return_value=fake_launch),
                mock.patch.object(sup_mod, "probe_api", side_effect=_probe_side_effect),
                mock.patch.object(sup_mod.subprocess, "Popen", side_effect=_tracking_popen),
            ):
                ok2, _ = sup2.start("qwen4-basalt", "cuda", card)
                self.assertTrue(ok2)
                deadline = time.monotonic() + 30.0  # Starting a process can take seconds on a busy CI runner.
                while time.monotonic() < deadline and sup2.state == "starting":
                    time.sleep(0.05)

            self.assertEqual(sup2.state, "error")
            self.assertIn("injected worker crash", sup2.error)
            self.assertIsNone(sup2._proc)
            self.assertEqual(sup2.free_before, {})
            self.assertEqual(len(spawned_pids), 1)
            self.assertFalse(sup_mod._pid_alive(spawned_pids[0]))

    def test_supervisor_skip_port_probe_and_wakes_on_ready_marker(self) -> None:
        with isolated_env():
            cfg = Config(api_host="127.0.0.1", api_port=18994, register_clients=False, agents=[])
            sup = Supervisor(cfg)
            card = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30000.0}
            fake_launch = {
                "ok": True,
                "model_id": "gemma4-31b-q4xl-32g",
                "api_model_id": "gemma-4",
                "engine": "llama_gemma",
                "engine_label": "llama.cpp b13435",
                "family": "gemma4",
                "plan": {"ok": True, "context": 49152, "needed_gib": 20.0},
                "assets": {},
                "cmd": [sys.executable, "-c", "import time; print('server_on_li: listening on http://localhost:18994', flush=True); time.sleep(10)"],
                "env": dict(os.environ),
            }
            changed = threading.Event()
            with mock.patch.object(sup_mod, "probe_api", return_value={"ok": True, "models": ["gemma-4"]}) as probe:
                ok, _ = sup.start(
                    "gemma4-31b-q4xl-32g", "cuda", card,
                    prepared_launch=fake_launch, skip_port_probe=True, on_state_change=changed.set,
                )
                self.assertTrue(ok)
                self.assertTrue(changed.wait(3.0))
                self.assertEqual(sup.state, "running")
                # Only the post-marker require_ready probe ran; the pre-spawn probe was skipped.
                self.assertEqual(probe.call_count, 1)
                self.assertTrue(probe.call_args.kwargs.get("require_ready"))
            ok_stop, _ = sup.stop()
            self.assertTrue(ok_stop)

    def test_windows_job_object_kills_on_close_and_releases_for_keep(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only Job Object behavior")
        job1 = sup_mod._WinJobObject()
        p1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.assertTrue(job1.assign(p1))
            job1.close()
            p1.wait(timeout=5)
            self.assertIsNotNone(p1.poll())
        finally:
            if p1.poll() is None:
                p1.kill()
                p1.wait(timeout=5)

        job2 = sup_mod._WinJobObject()
        p2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
        try:
            self.assertTrue(job2.assign(p2))
            job2.release_for_keep()
            time.sleep(0.1)
            self.assertIsNone(p2.poll())
            p2.wait(timeout=5)
        finally:
            if p2.poll() is None:
                p2.kill()
                p2.wait(timeout=5)

    def test_llama_exit_names_the_loader_error(self) -> None:
        sup = Supervisor(Config())
        log = ["0.00.157.767 I srv  llama_server: initializing ...",
               "0.00.256.872 E gguf_init_from_file: failed to open GGUF file 'b.gguf' (No such file or directory)",
               "0.00.264.941 E llama_model_load: error loading model: llama_model_loader: failed to load GGUF split from b.gguf",
               "0.00.264.969 E srv    load_model: failed to load model, 'a.gguf'"]
        self.assertEqual(sup._diagnose(1, log)[0],
                         "Server exited with code 1: llama_model_loader: failed to load GGUF split from b.gguf")
        self.assertIn("failed to open GGUF file", sup._diagnose(1, log[:2])[0])
        self.assertTrue(sup._diagnose(1, log[:1])[0].endswith("code 1"))
        trace = ["Traceback (most recent call last):", '  File "server.py", line 2, in <module>', "RuntimeError: broken release"]
        self.assertEqual(sup._diagnose(1, trace)[0], "Server exited with code 1: RuntimeError: broken release")

    def test_exit_tracking_ends_with_the_process_or_the_time_limit(self) -> None:
        self.addCleanup(sup_mod._exits.clear)
        sup_mod._exits.clear()
        gone, closed = [False], []
        sup_mod._track_exit(lambda: gone[0], lambda: closed.append(1))
        self.assertTrue(sup_mod.exiting())
        gone[0] = True
        self.assertFalse(sup_mod.exiting())
        self.assertEqual(closed, [1])
        with mock.patch.object(sup_mod, "EXIT_LIMIT", -1):
            sup_mod._track_exit(lambda: False)
        self.assertFalse(sup_mod.exiting())

    def test_untracked_engine_exit_is_logged(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only Job Object behavior")
        job = sup_mod._WinJobObject()
        self.addCleanup(job.close)
        with mock.patch.dict(sup_mod._warned, clear=True), mock.patch.object(job, "_k32") as k32:
            k32.QueryInformationJobObject.return_value = 0
            with self.assertLogs("ai-station", "WARNING") as logs:
                job._track_members()
                job._track_members()
        self.assertEqual(len(logs.output), 1, "repeated failures must not flood the log")
        self.assertIn("Cannot watch the stopped engine exit", logs.output[0])

    def test_failing_telemetry_parser_is_logged_once_and_keeps_the_engine_log(self) -> None:
        sup = Supervisor(Config(), on_log_line=mock.Mock(side_effect=ValueError("bad field")))
        with mock.patch.dict(sup_mod._warned, clear=True), self.assertLogs("ai-station", "WARNING") as logs:
            for i in range(50):
                sup._append_log(f"slot print_timing {i}")
        self.assertEqual(len(logs.output), 1)
        self.assertIn("slot print_timing 0", logs.output[0])
        self.assertIn("bad field", logs.output[0])
        self.assertIn("slot print_timing 49", sup.log)

    def test_stop_tracks_engines_started_by_a_launcher(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only Job Object behavior")
        self.addCleanup(sup_mod._exits.clear)
        sup_mod._exits.clear()
        code = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
                "print(p.pid, flush=True); p.wait()")
        job = sup_mod._WinJobObject()
        launcher = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        try:
            self.assertTrue(job.assign(launcher))
            engine = int(launcher.stdout.readline())
            self.assertTrue(job.terminate())
            self.assertGreaterEqual(len(sup_mod._exits), 2)
            deadline = time.monotonic() + 10
            while sup_mod.exiting() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertFalse(sup_mod.exiting())
            self.assertFalse(sup_mod._pid_alive(engine))
        finally:
            launcher.kill()
            launcher.wait(timeout=5)
            launcher.stdout.close()
            job.close()


if __name__ == "__main__":
    unittest.main()
