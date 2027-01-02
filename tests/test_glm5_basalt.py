"""Unit tests for GLM-Steam-320B-A18B-v2 NVFP4 (glm5next) support in AI Station."""
from __future__ import annotations

import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from ai_station import autotune, catalog, clients, config as cfg_mod, hardware, metrics, vram
from ai_station.engines import basalt as basalt_engine


RTX_5090 = {
    "index": 0,
    "name": "NVIDIA GeForce RTX 5090",
    "vendor": "nvidia",
    "mem_total": 32607.0,
    "mem_free": 31000.0,
    "compute_major": 12,
    "compute_minor": 0,
}

RTX_3080_TI = {
    "index": 1,
    "name": "NVIDIA GeForce RTX 3080 Ti",
    "vendor": "nvidia",
    "mem_total": 12288.0,
    "mem_free": 6000.0,
    "compute_major": 8,
    "compute_minor": 6,
}


class Glm5BasaltTest(unittest.TestCase):
    def test_catalog_and_aliases(self):
        self.assertIn("glm5", catalog.FAMILIES)
        self.assertIn("glm5", catalog.FAMILY_ORDER)
        for alias in ("glm5", "glm-5.3", "glm-5.3-flash", "glm5-flash", "glm-5.3-flash-nvfp4"):
            self.assertEqual(catalog.resolve_model_id(alias), "glm-5.3-flash-nvfp4")
        for alias in ("glm-steam", "glm-steam-320b", "steam", "glm-steam-320b-nvfp4"):
            self.assertEqual(catalog.resolve_model_id(alias), "glm-steam-320b-nvfp4")
        spec = catalog.get_model("glm-steam-320b-nvfp4")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["family"], "glm5")
        self.assertEqual(spec["engine"], "basalt")
        self.assertEqual(spec["max_slots"], 1)
        self.assertTrue(basalt_engine.is_glm5("glm-steam-320b-nvfp4"))

    def test_original_flash_is_a_verified_download_with_its_own_name(self):
        mid = "glm-5.3-flash-nvfp4"
        spec = catalog.get_model(mid)
        self.assertEqual((spec["category"], spec["family"], spec["api_model_id"]), ("official", "glm5", "glm-5.3-flash"))
        pack = basalt_engine.pack_spec(mid)
        self.assertRegex(pack["sha256"], "^[0-9a-f]{64}$")
        self.assertRegex(pack["rev"], "^[0-9a-f]{40}$")
        self.assertEqual(pack["size"], spec["bytes"])
        self.assertTrue(basalt_engine.is_glm5(mid))
        self.assertFalse(basalt_engine.is_glm5_exl3(mid))
        cfg = cfg_mod.Config(model=mid)
        plan = vram.plan_fit(cfg, mid, RTX_5090, host_ram_gib=128.0, avail_ram_gib=100.0)
        text = " ".join(plan["warnings"] + plan["notes"])
        self.assertIn("GLM-5.3 Flash NVFP4 needs", text)
        self.assertNotIn("Steam", text)
        for mode in ("balanced", "max_speed", "max_context"):
            tuned = autotune.compute_autotune(cfg, mid, RTX_5090, host={"ram_gib": 248.0, "ram_avail_gib": 200.0},
                                              all_gpus=[RTX_5090, RTX_3080_TI], mode=mode)
            self.assertIn("GLM-5.3 Flash", str(tuned))
            self.assertNotIn("Steam", str(tuned))
            self.assertNotIn("--spec 3", str(tuned))

    def test_exl3_packs_only_use_a_runtime_that_can_load_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            for name in ("basalt-0.9.0-loop2", "basalt-0.10.0", "basalt-0.10.0-loop1"):
                (prefix / "engine" / name).mkdir(parents=True)
            find = lambda mid: basalt_engine.find_runtime(prefix, model_id=mid)
            with mock.patch.object(basalt_engine, "_has_core", side_effect=Path.is_dir), \
                    mock.patch.object(basalt_engine, "find_py_env", return_value=prefix), \
                    mock.patch.object(basalt_engine, "discover_sibling_assets", return_value={"qwen_prefixes": []}):
                self.assertEqual(find("glm-5.3-flash-nvfp4").name, "basalt-0.9.0-loop2")
                self.assertEqual(find("glm-steam-320b-exl3").name, "basalt-0.9.0-loop2")
                # A newer upstream release has no route flags for GLM-5, so our build stays in charge.
                (prefix / "engine" / basalt_engine.BUILD).mkdir()
                (prefix / "engine" / basalt_engine.LOOP_BUILD).mkdir()
                for mid in basalt_engine.GLM5_KEYS:
                    self.assertEqual(find(mid).name, basalt_engine.LOOP_BUILD)
                self.assertEqual(find("qwen4-basalt").name, basalt_engine.BUILD)
                self.assertEqual(basalt_engine.find_runtime(prefix, need_loop=True).name, basalt_engine.LOOP_BUILD)
                (prefix / "engine" / "basalt-0.9.0-loop2").rmdir()
                (prefix / "engine" / basalt_engine.LOOP_BUILD).rmdir()
                self.assertEqual(find("glm-5.3-flash-nvfp4").name, basalt_engine.BUILD)
                (prefix / "engine" / basalt_engine.BUILD).rmdir()
                self.assertIsNone(find("glm-steam-320b-exl3-hybrid"))
                for name in ("basalt-0.9.0-loop2", "basalt-0.10.0", "basalt-0.10.0-loop1"):
                    shutil.rmtree(prefix / "engine" / name, ignore_errors=True)
                (prefix / "engine" / "basalt-0.8.0-loop1").mkdir()
                self.assertIsNone(find("glm-5.3-flash-nvfp4"))
                self.assertEqual(find("qwen4-basalt").name, "basalt-0.8.0-loop1")

    def test_runner_drops_only_the_tool_grammar(self):
        """Basalt's GLM-5 tool grammar loses every argument after the first."""
        from ai_station.engines import basalt_runner

        module = types.ModuleType("serve.service_load")
        module.grammar_spec = lambda enabled, tools, choice, raw, fmt, parallel=True: {"tools": tools, "format": fmt}
        package = types.ModuleType("serve")
        package.service_load = module
        with mock.patch.dict(sys.modules, {"serve": package, "serve.service_load": module}):
            basalt_runner.drop_tool_grammar()
        self.assertIsNone(module.grammar_spec(True, [{}], "auto", [{}], None, False))
        self.assertEqual(module.grammar_spec(True, None, None, None, "json"), {"tools": None, "format": "json"})

    def test_nvfp4_drafter_is_opt_in_and_long_contexts_reserve_more_vram(self):
        def drafter(mid, **kw):
            return basalt_engine.effective_drafter(cfg_mod.Config(model=mid, **kw), model_id=mid)
        for mid in ("glm-5.3-flash-nvfp4", "glm-steam-320b-nvfp4"):
            self.assertEqual(drafter(mid), "none")
            self.assertEqual(drafter(mid, basalt_drafter="mtp"), "mtp")
            self.assertEqual(drafter(mid, basalt_drafter="mtp", spec_enabled=False), "none")
        for mid in basalt_engine.GLM5_EXL3_KEYS:
            self.assertEqual(drafter(mid), "mtp")
        mid = "glm-5.3-flash-nvfp4"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / basalt_engine.LOOP_BUILD
            for context, reserve in ((65_536, "512"), (131_072, "1920")):
                cmd, _ = basalt_engine.build_command(
                    config=cfg_mod.Config(model=mid, context_size=context), runtime_root=root, model_folder=Path(tmp),
                    model_id="glm-5.3-flash", model_key=mid, bootstrap=Path(tmp) / "run.py")
                self.assertEqual(cmd[cmd.index("--vram-reserve-mib") + 1], reserve)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(basalt_engine, "runtime_supports_flag_for_model", return_value=True), \
                mock.patch.object(basalt_engine, "is_loop2_v073_runtime", return_value=True):
            for kwargs, spec in (({}, "0"), ({"basalt_drafter": "mtp"}, "3")):
                cmd, _ = basalt_engine.build_command(
                    config=cfg_mod.Config(model=mid, **kwargs), runtime_root=Path(tmp), model_folder=Path(tmp),
                    model_id="glm-5.3-flash", model_key=mid, bootstrap=Path(tmp) / "run.py")
                self.assertEqual(cmd[cmd.index("--spec") + 1], spec)

    def test_vram_plan_and_ram_warnings(self):
        cfg = cfg_mod.Config(model="glm-steam-320b-nvfp4", slots=4, basalt_kv="nvfp4", basalt_loop="t2")
        plan = vram.plan_fit(cfg, "glm-steam-320b-nvfp4", RTX_5090, host_ram_gib=248.0, avail_ram_gib=200.0)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["slots"], 1)
        self.assertEqual(plan["kv_k"], "fp16")
        self.assertEqual(plan["basalt_loop"], "off")
        self.assertEqual(plan["spec_type"], "none")
        self.assertEqual(plan["context"], 65_536)
        self.assertEqual(plan["warnings"], [])

        tight = vram.plan_fit(cfg, "glm-steam-320b-nvfp4", RTX_5090, host_ram_gib=248.0, avail_ram_gib=140.0)
        self.assertTrue(tight["ok"])
        self.assertTrue(any("currently free" in w for w in tight["warnings"]))

    def test_build_command_omits_unsupported_glm5_flags(self):
        cfg = cfg_mod.Config(model="glm-steam-320b-nvfp4", slots=4, vision=True, spec_enabled=True, basalt_kv="nvfp4")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "basalt-0.7.3"
            (root / "bin").mkdir(parents=True)
            (root / "python").mkdir(parents=True)
            mdir = Path(td) / "TheDrummer"
            mdir.mkdir()
            pack = mdir / basalt_engine.GLM_STEAM_PACK
            pack.write_bytes(b"BASALT\x00\x00")
            boot = Path(td) / "basalt_runner.py"
            boot.write_text("", encoding="utf-8")

            cmd, env = basalt_engine.build_command(
                cfg, root, mdir, boot,
                model_id="glm-steam-320b-a18b-v2",
                model_key="glm-steam-320b-nvfp4",
                pack_path=pack,
                gpu_index=0,
            )
            self.assertNotIn("--max-running", cmd)
            self.assertNotIn("--kv", cmd)
            self.assertNotIn("--drafter", cmd)
            self.assertIn("--spec", cmd)
            self.assertEqual(cmd[cmd.index("--spec") + 1], "0")
            self.assertIn("--vision", cmd)
            self.assertEqual(cmd[cmd.index("--vision") + 1], "off")
            self.assertEqual(env.get("AI_STATION_BASALT_SKIP_PLE"), "1")
            self.assertEqual(env.get("AI_STATION_BASALT_FREE_TOOLS"), "1")

    def test_autotune_and_clients(self):
        cfg = cfg_mod.Config(model="glm-steam-320b-nvfp4")
        res = autotune.compute_autotune(
            cfg, "glm-steam-320b-nvfp4", RTX_5090,
            host={"ram_gib": 248.0, "ram_avail_gib": 200.0},
            mode="max_speed",
        )
        self.assertEqual(res["patch"]["context_size"], 32_768)
        self.assertEqual(res["patch"]["slots"], 1)
        self.assertTrue(res["patch"]["spec_enabled"])
        self.assertEqual(res["patch"]["basalt_route_tail_skip"], 0)
        self.assertFalse(res["patch"]["second_gpu"])

        res_peer = autotune.compute_autotune(
            cfg, "glm-steam-320b-nvfp4", RTX_5090,
            all_gpus=[RTX_5090, RTX_3080_TI],
            host={"ram_gib": 248.0, "ram_avail_gib": 200.0},
            mode="balanced",
        )
        # On Windows/WDDM multi-GPU peer halves CUDA host-VMM pinning, so autotune keeps Solo RTX 5090 default.
        self.assertFalse(res_peer["patch"]["second_gpu"])
        self.assertTrue(res_peer["patch"]["spec_enabled"])
        self.assertEqual(res_peer["patch"]["basalt_route_tail_skip"], 0)

        prof = clients.family_compat("glm5")
        self.assertTrue(prof["reasoning"])
        self.assertEqual(prof["default_effort"], "high")
        self.assertEqual(prof["reasoning_levels"], ["none", "high"])

        rec = hardware.recommend_for_hardware(RTX_5090, host_ram_gib=248.0)
        self.assertEqual(rec["family_picks"].get("glm5"), "glm-5.3-flash-nvfp4")

    def test_glm5_peer_gpu_profile_and_opt_in_tail_skip(self):
        cfg = cfg_mod.Config(
            model="glm-steam-320b-nvfp4",
            second_gpu=True,
            basalt_route_tail_skip=7,
        )
        # VRAM planner accepts RTX 3080 Ti with 6 GiB free as peer GPU for GLM5.
        plan = vram.plan_fit(
            cfg,
            "glm-steam-320b-nvfp4",
            RTX_5090,
            second_card=RTX_3080_TI,
            host_ram_gib=248.0,
            avail_ram_gib=200.0,
        )
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["split"])
        self.assertEqual(plan["second_gpu"]["index"], 1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "basalt-0.7.3-loop2"
            (root / "bin").mkdir(parents=True)
            (root / "python").mkdir(parents=True)
            mdir = Path(td) / "TheDrummer"
            mdir.mkdir()
            pack = mdir / basalt_engine.GLM_STEAM_PACK
            pack.write_bytes(b"BASALT\x00\x00")
            prof = pack.with_suffix(".prof")
            prof.write_bytes(b"\x01\x00\x00\x00" + b"\x00" * 64)
            boot = Path(td) / "basalt_runner.py"
            boot.write_text("", encoding="utf-8")

            cmd, env = basalt_engine.build_command(
                cfg, root, mdir, boot,
                model_id="glm-steam-320b-a18b-v2",
                model_key="glm-steam-320b-nvfp4",
                pack_path=pack,
                gpu_index=0,
                second_gpu_index=1,
            )
            self.assertIn("--gpu", cmd)
            self.assertEqual(cmd[cmd.index("--gpu") + 1], "0,1")
            self.assertIn("--gpu-mode", cmd)
            self.assertEqual(cmd[cmd.index("--gpu-mode") + 1], "peer")
            self.assertIn("--peer-reserve-mib", cmd)
            self.assertIn("--expert-profile", cmd)
            self.assertEqual(Path(cmd[cmd.index("--expert-profile") + 1]), prof.resolve())
            self.assertIn("--route-tail-skip", cmd)
            self.assertEqual(cmd[cmd.index("--route-tail-skip") + 1], "7")
            self.assertIn("--spec", cmd)
            self.assertEqual(cmd[cmd.index("--spec") + 1], "0")
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0,1")
            self.assertEqual(env.get("AI_STATION_BASALT_COMMIT_AWARE"), "1")

            # Exact routing (0) is the default. The blk.45 MTP drafter (--spec 3) is opt-in for NVFP4 packs.
            cfg_exact = cfg_mod.Config(model="glm-steam-320b-nvfp4", basalt_route_tail_skip=0, basalt_drafter="mtp")
            cmd_exact, env_exact = basalt_engine.build_command(
                cfg_exact, root, mdir, boot,
                model_id="glm-steam-320b-a18b-v2",
                model_key="glm-steam-320b-nvfp4",
                pack_path=pack,
                gpu_index=0,
            )
            self.assertNotIn("--route-tail-skip", cmd_exact)
            self.assertNotIn("--gpu-mode", cmd_exact)
            self.assertEqual(cmd_exact[cmd_exact.index("--spec") + 1], "3")
            self.assertEqual(env_exact.get("CUDA_VISIBLE_DEVICES"), "0")

            cfg_nospec = cfg_mod.Config(model="glm-steam-320b-nvfp4", spec_enabled=False)
            cmd_ns, _ = basalt_engine.build_command(
                cfg_nospec, root, mdir, boot,
                model_id="glm-steam-320b-a18b-v2",
                model_key="glm-steam-320b-nvfp4",
                pack_path=pack,
                gpu_index=0,
            )
            self.assertEqual(cmd_ns[cmd_ns.index("--spec") + 1], "0")

            root_loop1 = Path(td) / "basalt-0.7.3-loop1"
            (root_loop1 / "bin").mkdir(parents=True)
            (root_loop1 / "python").mkdir(parents=True)
            cmd_l1, env_l1 = basalt_engine.build_command(
                cfg, root_loop1, mdir, boot,
                model_id="glm-steam-320b-a18b-v2",
                model_key="glm-steam-320b-nvfp4",
                pack_path=pack,
                gpu_index=0,
            )
            self.assertNotIn("--route-tail-skip", cmd_l1)
            self.assertEqual(cmd_l1[cmd_l1.index("--spec") + 1], "0")
            self.assertNotIn("AI_STATION_BASALT_COMMIT_AWARE", env_l1)

    def test_glm5_basalt_telemetry_fields_and_fallbacks(self):
        tracker = metrics.Tracker()
        # Case 1: Full loop2 GLM5 INFO metadata (kv=fp16, expert_total, expert_cache_mib, ram_experts_mib, pool_workers).
        payload = {
            "engine": {
                "version": "0.7.3",
                "kv": "fp16",
                "batch_slots": 1,
                "expert_slots": 2115,
                "expert_total": 12960,
                "expert_cache_mib": 26650,
                "ram_experts_mib": 122880,
                "pool_workers": 15,
                "max_context": 65536,
            },
            "hardware": {
                "gpus": [{
                    "vram_parts": {
                        "experts": 22118 << 20,
                        "kv": 1024 << 20,
                        "other": 6123 << 20,
                    }
                }],
                "ram_parts": {"experts": 122880 << 20},
            },
            "live": {"state": "idle", "slots": {"active": 0, "max": 1, "queue_depth": 0, "kv_used": 0, "kv_cap": 65536}},
        }
        tracker.ingest_basalt(prom_text="", json_metrics=payload, slots_data=[], gpu=RTX_5090)
        snap = tracker.snapshot()
        self.assertEqual(snap["kv_pool"]["kv_dtype"], "FP16")
        ei = snap["engine_info"]
        self.assertEqual(ei["kv_dtype"], "FP16")
        self.assertEqual(ei["expert_slots"], 2115)
        self.assertEqual(ei["expert_total"], 12960)
        self.assertEqual(ei["expert_cache_mib"], 26650)
        self.assertEqual(ei["ram_experts_mib"], 122880)
        self.assertEqual(ei["pool_workers"], 15)

        # Case 2: Older runtime omitting kv / expert_cache_mib / ram_experts_mib falls back to jhw & avoids fake "NVFP4".
        tracker2 = metrics.Tracker()
        legacy_payload = {
            "engine": {
                "version": "0.7.3",
                "batch_slots": 1,
                "expert_slots": 1620,
                "max_context": 65536,
            },
            "hardware": {
                "gpus": [{"vram_parts": {"experts": 20418 << 20, "kv": 0, "other": 9000 << 20}}],
                "ram_parts": {"experts": 118000 << 20},
            },
            "live": {"state": "idle", "slots": {"active": 0, "max": 1, "queue_depth": 0, "kv_used": 0, "kv_cap": 65536}},
        }
        tracker2.ingest_basalt(prom_text="", json_metrics=legacy_payload, slots_data=[], gpu=RTX_5090)
        snap2 = tracker2.snapshot()
        self.assertEqual(snap2["kv_pool"]["kv_dtype"], "")
        self.assertEqual(snap2["engine_info"]["expert_cache_mib"], 20418)
        self.assertEqual(snap2["engine_info"]["ram_experts_mib"], 118000)

    def test_basalt_engine_gpu_identity_and_live_speculative_decode_metrics(self) -> None:
        tracker = metrics.Tracker()
        # Simulate GpuMonitor passing the wrong card (RTX 3080 Ti, 12 GiB) while Basalt runs on RTX 5090 (32 GiB)
        wrong_monitor_gpu = {
            "index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "short_name": "RTX 3080 Ti",
            "util": 11.0, "mem_used": 4300.0, "mem_total": 12288.0,
            "power": 27.0, "power_limit": 350.0, "temp": 40.0, "fan": 0.0,
        }
        prom = (
            "basalt_requests_running 1\n"
            "basalt_draft_tokens_total 0\n"
            "basalt_draft_tokens_accepted_total 0\n"
            'basalt_draft_position_offered_total{model_name="glm",position="1"} 200\n'
            'basalt_draft_position_accepted_total{model_name="glm",position="1"} 158\n'
        )
        payload = {
            "engine": {"version": "0.7.3", "kv": "fp16", "mtp_max": 2, "batch_slots": 1, "max_context": 131072},
            "hardware_static": {
                "gpus": [
                    {"index": 0, "name": "NVIDIA GeForce RTX 5090", "bus": "0000:01:00.0"},
                    {"index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "bus": "0000:02:00.0"},
                ]
            },
            "hardware": {
                "gpus": [
                    {
                        "index": 0,
                        "util": 92.0,
                        "power": 340.0,
                        "power_limit": 518.0,
                        "temp": 61.0,
                        "sm_clock": 2925,
                        "pcie_gen": 5,
                        "pcie_width": 8,
                        "mem_used": 30924 << 20,
                        "mem_total": 32607 << 20,
                        "vram_parts": {"experts": 18708 << 20, "kv": 3389 << 20, "other": 8827 << 20},
                    },
                    {
                        "index": 1,
                        "util": 11.0,
                        "power": 27.0,
                        "power_limit": 350.0,
                        "temp": 40.0,
                        "mem_used": 4300 << 20,
                        "mem_total": 12288 << 20,
                        "vram_parts": None,
                    },
                ]
            },
            "live": {"state": "generating", "tok_s": 20.6, "slots": {"active": 1, "queue_depth": 0}},
        }
        slots = [
            {
                "id": 0, "state": "decoding", "is_processing": True,
                "n_ctx": 131072, "ctx_used": 3600, "prompt_tokens": 3184, "generated": 416,
                "tok_s": 20.6, "ttft_s": 12.9, "accept_pos": [0.79],
            }
        ]
        tracker.ingest_basalt(prom_text=prom, slots_data=slots, json_metrics=payload, gpu=wrong_monitor_gpu, now=2000.0)
        snap = tracker.snapshot()

        # Engine GPU must anchor to RTX 5090 and never inherit RTX 3080 Ti sensors
        hw_gpu = snap["hardware_ext"]["gpu"]
        self.assertTrue(hw_gpu["engine_gpu"])
        self.assertFalse(hw_gpu["matches_monitor"])
        self.assertEqual(hw_gpu["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(hw_gpu["short_name"], "RTX 5090")
        self.assertEqual(hw_gpu["mem_total_mib"], 32607.0)
        self.assertEqual(hw_gpu["power"], 340)
        self.assertNotIn("fan", hw_gpu)

        # History point uses RTX 5090 telemetry, not the mismatched 3080 Ti monitor row
        pt = snap["history"][-1]
        self.assertEqual(pt["util"], 92.0)
        self.assertEqual(pt["power"], 340.0)
        self.assertGreater(pt["mem_pct"], 90.0)

        # Live speculative decode counters update during active generation before any request finishes
        self.assertEqual(snap["totals"]["drafted"], 200)
        self.assertEqual(snap["totals"]["accepted"], 158)
        self.assertEqual(snap["totals"]["accept_pct"], 79.0)
        self.assertEqual(snap["live"]["accept_pct"], 79.0)
        self.assertEqual(snap["live"]["mean_accept"], 1.79)

    def test_exl3_catalog_planner_and_model_pool(self) -> None:
        from ai_station import model_pool

        for alias in ("glm-steam-exl3", "glm5-exl3", "glm-steam-320b-3bpw", "glm-steam-320b-exl3"):
            self.assertEqual(catalog.resolve_model_id(alias), "glm-steam-320b-exl3")
        self.assertTrue(basalt_engine.is_glm5("glm-steam-320b-exl3"))
        self.assertTrue(basalt_engine.is_glm5_exl3("glm-steam-320b-exl3"))
        self.assertFalse(basalt_engine.is_glm5_exl3("glm-steam-320b-nvfp4"))
        self.assertTrue(model_pool.supports_split("glm-steam-320b-exl3", "basalt"))
        self.assertTrue(model_pool.supports_split("glm-steam-320b-nvfp4", "basalt"))

        rec_128 = hardware.recommend_for_hardware(RTX_5090, host_ram_gib=128.0)
        self.assertEqual(rec_128["family_picks"].get("glm5"), "glm-steam-320b-exl3")

        cfg = cfg_mod.Config(model="glm-steam-320b-exl3", second_gpu=True)
        plan = vram.plan_fit(
            cfg, "glm-steam-320b-exl3", RTX_5090,
            second_card=RTX_3080_TI, host_ram_gib=128.0, avail_ram_gib=120.0,
        )
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["split"])
        self.assertEqual(plan["second_gpu"], RTX_3080_TI)
        self.assertTrue(any("0.9.0-loop2+" in n for n in plan["notes"]))

        plan_low = vram.plan_fit(cfg_mod.Config(model="glm-steam-320b-exl3"), "glm-steam-320b-exl3", RTX_5090, host_ram_gib=96.0, avail_ram_gib=80.0)
        self.assertTrue(any("EXL3 3.14bpw" in w for w in plan_low["warnings"]))

        plan_128k = vram.plan_fit(
            cfg_mod.Config(model="glm-steam-320b-nvfp4", context_size=131_072),
            "glm-steam-320b-nvfp4", RTX_5090, host_ram_gib=248.0, avail_ram_gib=200.0,
        )
        self.assertTrue(any("exceeds 64K" in w for w in plan_128k["warnings"]))

    def test_flags_toml_model_gating_route_prior_and_exl3_profile(self) -> None:
        with self.assertRaises(ValueError):
            cfg_mod.Config(basalt_route_prior=-0.1).validate()
        with self.assertRaises(ValueError):
            cfg_mod.Config(basalt_route_prior=16.5).validate()
        with self.assertRaises(ValueError):
            cfg_mod.Config(basalt_route_prior=float("nan")).validate()
        with self.assertRaises(ValueError):
            cfg_mod.Config(basalt_route_prior=True).validate()  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as td:
            root_stock = Path(td) / "0.8.0-2a44e5a362d2"
            (root_stock / "bin").mkdir(parents=True)
            (root_stock / "python").mkdir(parents=True)
            (root_stock / "data").mkdir(parents=True)
            (root_stock / "data" / "flags.toml").write_text(
                '[engine]\n'
                'spec.flag = {value = "N", models = ["qwen4exp", "glm5next"]}\n'
                'route-tail-skip.flag = {value = "[R]", models = ["qwen4exp", "ernie55"]}\n'
                'route-prior.flag = {value = "[LAMBDA]", models = ["qwen4exp", "ernie55"]}\n'
                '[server]\n'
                'spec.flag = {value = "N", forward = true, section = "engine"}\n',
                encoding="utf-8",
            )
            self.assertTrue(basalt_engine.runtime_supports_flag_for_model(root_stock, "spec", "glm5next"))
            self.assertFalse(basalt_engine.runtime_supports_flag_for_model(root_stock, "spec", "unknown"))
            self.assertFalse(basalt_engine.runtime_supports_flag_for_model(root_stock, "route-tail-skip", "glm5next"))
            self.assertFalse(basalt_engine.runtime_supports_flag_for_model(root_stock, "route-prior", "glm5next"))
            self.assertTrue(basalt_engine.runtime_supports_flag_for_model(root_stock, "route-tail-skip", "qwen4exp"))

            root_090 = Path(td) / "basalt-0.9.0-loop1"
            (root_090 / "bin").mkdir(parents=True)
            (root_090 / "python").mkdir(parents=True)
            (root_090 / "data").mkdir(parents=True)
            (root_090 / "data" / "flags.toml").write_text(
                '[engine]\n'
                'spec.flag = {value = "N", models = ["qwen4exp", "glm5next"]}\n'
                'route-tail-skip.flag = {value = "[R]", models = ["qwen4exp", "glm5next"]}\n'
                'route-prior.flag = {value = "[LAMBDA]", models = ["qwen4exp", "glm5next"]}\n',
                encoding="utf-8",
            )

            mdir = Path(td) / "TheDrummer"
            mdir.mkdir()
            pack_exl3 = mdir / basalt_engine.GLM_STEAM_EXL3_PACK
            pack_exl3.write_bytes(b"BASALT\x00\x00")
            nvfp4_prof = mdir / "GLM-Steam-320B-A18B-v2-NVFP4.prof"
            nvfp4_prof.write_bytes(b"\x01" * 64)
            boot = Path(td) / "basalt_runner.py"
            boot.write_text("", encoding="utf-8")

            cfg = cfg_mod.Config(
                model="glm-steam-320b-exl3",
                basalt_route_tail_skip=7,
                basalt_route_prior=0.05,
                second_gpu=True,
            )
            cmd_stock, _ = basalt_engine.build_command(
                cfg, root_stock, mdir, boot,
                model_id="glm-steam-320b-a18b-v2-exl3",
                model_key="glm-steam-320b-exl3",
                pack_path=pack_exl3,
                gpu_index=0,
                second_gpu_index=1,
            )
            self.assertNotIn("--route-tail-skip", cmd_stock)
            self.assertNotIn("--route-prior", cmd_stock)
            self.assertNotIn("--gpu-mode", cmd_stock)
            self.assertEqual(cmd_stock[cmd_stock.index("--gpu") + 1], "0")

            cmd_090, _ = basalt_engine.build_command(
                cfg, root_090, mdir, boot,
                model_id="glm-steam-320b-a18b-v2-exl3",
                model_key="glm-steam-320b-exl3",
                pack_path=pack_exl3,
                gpu_index=0,
                second_gpu_index=1,
            )
            self.assertEqual(cmd_090[cmd_090.index("--route-tail-skip") + 1], "7")
            self.assertEqual(cmd_090[cmd_090.index("--route-prior") + 1], "0.05")
            self.assertEqual(Path(cmd_090[cmd_090.index("--expert-profile") + 1]), nvfp4_prof.resolve())
            self.assertNotIn("--gpu-mode", cmd_090)
            self.assertEqual(cmd_090[cmd_090.index("--gpu") + 1], "0")
            self.assertEqual(cmd_090[cmd_090.index("--vram-reserve-mib") + 1], "1920")

            root_090_l2 = Path(td) / "basalt-0.9.0-loop2"
            (root_090_l2 / "bin").mkdir(parents=True)
            (root_090_l2 / "python").mkdir(parents=True)
            (root_090_l2 / "data").mkdir(parents=True)
            (root_090_l2 / "data" / "flags.toml").write_text(
                (root_090 / "data" / "flags.toml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            cmd_l2, _ = basalt_engine.build_command(
                cfg, root_090_l2, mdir, boot,
                model_id="glm-steam-320b-a18b-v2-exl3",
                model_key="glm-steam-320b-exl3",
                pack_path=pack_exl3,
                gpu_index=0,
                second_gpu_index=1,
            )
            self.assertEqual(cmd_l2[cmd_l2.index("--gpu") + 1], "0,1")
            self.assertEqual(cmd_l2[cmd_l2.index("--gpu-mode") + 1], "peer")
            self.assertEqual(cmd_l2[cmd_l2.index("--vram-reserve-mib") + 1], "512")

    def test_find_runtime_prefers_local_090_loop_over_managed_080(self) -> None:
        from ai_station.engines import runtime_store

        def _make_rt(path: Path) -> None:
            for rel in ("bin/" + basalt_engine.binary(path).name, "serve/server.py", "vendor/numpy/__init__.py", "python/python.exe"):
                f = path / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.touch()

        with tempfile.TemporaryDirectory() as td:
            own = Path(td)
            managed_080 = runtime_store.directory(own, "basalt") / "0.8.0-2a44e5a362d2"
            _make_rt(managed_080)
            runtime_store.save(own, "basalt", {"active": managed_080.name})
            local_090 = own / "engine" / "basalt-0.9.0-loop1"
            _make_rt(local_090)

            empty_sibs = {"qwen_prefixes": [], "llama_bin_roots": [], "model_dirs": []}
            with mock.patch.object(basalt_engine, "discover_sibling_assets", return_value=empty_sibs):
                self.assertEqual(basalt_engine.find_runtime(own), local_090)
                self.assertEqual(basalt_engine.find_runtime(own, model_id="glm-steam-320b-nvfp4"), local_090)

                managed_090 = runtime_store.directory(own, "basalt") / "0.9.0-abcdef123456"
                _make_rt(managed_090)
                runtime_store.save(own, "basalt", {"active": managed_090.name})
                self.assertEqual(basalt_engine.find_runtime(own, model_id="glm-steam-320b-nvfp4"), local_090)
                self.assertEqual(basalt_engine.find_runtime(own), managed_090)

                local_090_l2 = own / "engine" / "basalt-0.9.0-loop2"
                _make_rt(local_090_l2)
                self.assertEqual(basalt_engine.find_runtime(own, model_id="glm-steam-320b-nvfp4"), local_090_l2)

    def test_exl3_hybrid_catalog_and_glm5_default_profiles(self) -> None:
        import json
        import threading
        import urllib.request
        from ai_station import app, model_pool
        from tests.isolation import isolated_env

        for alias in (
            "glm-steam-exl3-hybrid", "glm-steam-hybrid", "glm5-hybrid",
            "glm5-exl3-hybrid", "glm-steam-320b-hybrid", "glm-steam-320b-exl3-hybrid",
        ):
            self.assertEqual(catalog.resolve_model_id(alias), "glm-steam-320b-exl3-hybrid")
        self.assertTrue(basalt_engine.is_glm5("glm-steam-320b-exl3-hybrid"))
        self.assertTrue(basalt_engine.is_glm5_exl3("glm-steam-320b-exl3-hybrid"))
        self.assertTrue(basalt_engine.is_glm5_exl3_hybrid("glm-steam-320b-exl3-hybrid"))
        self.assertFalse(basalt_engine.is_glm5_exl3_hybrid("glm-steam-320b-exl3"))
        self.assertTrue(model_pool.supports_split("glm-steam-320b-exl3-hybrid", "basalt"))

        rec_104 = hardware.recommend_for_hardware(RTX_5090, host_ram_gib=104.0)
        self.assertEqual(rec_104["family_picks"].get("glm5"), "glm-steam-320b-exl3-hybrid")

        # Hidden on non-Blackwell / small GPUs or <92 GiB RAM
        self.assertEqual(autotune.build_glm5_profiles(cfg_mod.Config(), RTX_3080_TI, host={"ram_total_gib": 248.0}), [])
        self.assertEqual(autotune.build_glm5_profiles(cfg_mod.Config(), RTX_5090, host={"ram_total_gib": 64.0}), [])

        host_256 = {"ram_total_gib": 248.0, "ram_avail_gib": 200.0}
        profs = {
            p["id"]: p
            for p in autotune.build_glm5_profiles(
                cfg_mod.Config(), RTX_5090, host=host_256, all_gpus=[RTX_5090, RTX_3080_TI],
            )
        }
        self.assertEqual(tuple(profs.keys()), autotune.GLM5_DEFAULT_PROFILE_IDS)
        self.assertEqual(profs["glm5_speed"]["model_id"], "glm-steam-320b-exl3-hybrid")
        self.assertEqual(profs["glm5_speed"]["patch"]["context_size"], 32_768)
        self.assertFalse(profs["glm5_speed"]["patch"]["second_gpu"])
        self.assertTrue(profs["glm5_speed"]["patch"]["spec_enabled"])

        self.assertEqual(profs["glm5_peer"]["model_id"], "glm-steam-320b-exl3-hybrid")
        self.assertTrue(profs["glm5_peer"]["patch"]["second_gpu"])
        self.assertTrue(profs["glm5_peer"]["ok"])
        self.assertIn("+ Peer", profs["glm5_peer"]["summary"])

        self.assertEqual(profs["glm5_balanced"]["model_id"], "glm-steam-320b-exl3")
        self.assertEqual([p["id"] for p in profs.values() if p["recommended"]], ["glm5_flash"])
        self.assertEqual(profs["glm5_flash"]["model_id"], "glm-5.3-flash-nvfp4")
        profs_128 = autotune.build_glm5_profiles(cfg_mod.Config(), RTX_5090, host={"ram_total_gib": 128.0})
        self.assertEqual([p["id"] for p in profs_128 if p["recommended"]], ["glm5_balanced"])
        self.assertEqual(profs["glm5_balanced"]["patch"]["context_size"], 65_536)

        self.assertEqual(profs["glm5_precision"]["model_id"], "glm-steam-320b-nvfp4")
        self.assertFalse(profs["glm5_precision"]["patch"]["spec_enabled"])
        self.assertIn("1-tok", profs["glm5_precision"]["summary"])

        # Solo 5090 disables glm5_peer; busy 3080 Ti warns to free VRAM while keeping patch selectable
        profs_solo = {p["id"]: p for p in autotune.build_glm5_profiles(cfg_mod.Config(), RTX_5090, host=host_256)}
        self.assertFalse(profs_solo["glm5_peer"]["ok"])
        busy_3080 = {**RTX_3080_TI, "mem_free": 1400.0}
        profs_busy = {
            p["id"]: p
            for p in autotune.build_glm5_profiles(
                cfg_mod.Config(), RTX_5090, host=host_256, all_gpus=[RTX_5090, busy_3080],
            )
        }
        self.assertTrue(profs_busy["glm5_peer"]["ok"])
        self.assertIn("Free GPU 1", profs_busy["glm5_peer"]["badge"])

        # 96-119 GiB RAM recommends glm5_speed
        profs_104 = {
            p["id"]: p
            for p in autotune.build_glm5_profiles(cfg_mod.Config(), RTX_5090, host={"ram_total_gib": 104.0})
        }
        self.assertTrue(profs_104["glm5_speed"]["recommended"])

        # Active matching distinguishes glm5_speed vs glm5_peer and resolves via get_profile
        cfg_peer = cfg_mod.Config(model="glm-steam-320b-exl3-hybrid", autotune_mode="max_speed", context_size=32_768, second_gpu=True)
        profs_act = {
            p["id"]: p
            for p in autotune.build_glm5_profiles(
                cfg_peer, RTX_5090, active_model_id="glm-steam-320b-exl3-hybrid",
                host=host_256, all_gpus=[RTX_5090, RTX_3080_TI],
            )
        }
        self.assertTrue(profs_act["glm5_peer"]["active"])
        self.assertFalse(profs_act["glm5_speed"]["active"])
        self.assertEqual(
            autotune.get_profile("glm5_precision", cfg_mod.Config(), RTX_5090, host=host_256)["model_id"],
            "glm-steam-320b-nvfp4",
        )

        # HTTP dashboard & /api/presets + /api/preset wiring
        with isolated_env() as tmp, mock.patch("ai_station.mock.MOCK_GPUS", [dict(RTX_5090), dict(RTX_3080_TI)]):
            st_cfg = cfg_mod.Config(
                mock=True, station_port=0, storage_dir=str(tmp / "s"), models_dir=str(tmp / "m"), scan_dirs=[],
            )
            station = app.Station(st_cfg)
            station.gpu_monitor.host = {"ram_total_gib": 248.0, "ram_avail_gib": 200.0, "cpu_cores": 16}
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("profileTabGlm5", html)
                pres = json.loads(urllib.request.urlopen(f"{base}/api/presets").read().decode("utf-8"))
                self.assertEqual(len(pres["glm5_profiles"]), 5)
                st = json.loads(urllib.request.urlopen(f"{base}/api/state").read().decode("utf-8"))
                self.assertEqual(len(st["glm5_profiles"]), 5)
                req = urllib.request.Request(
                    f"{base}/api/preset",
                    data=json.dumps({"preset": "glm5_precision", "load": False, "auto_download": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                self.assertTrue(res["ok"])
                self.assertEqual(res["model_id"], "glm-steam-320b-nvfp4")
                self.assertFalse(station.config.spec_enabled)
                req2 = urllib.request.Request(
                    f"{base}/api/preset",
                    data=json.dumps({"preset": "glm5_peer", "load": False, "auto_download": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                res2 = json.loads(urllib.request.urlopen(req2).read().decode("utf-8"))
                self.assertTrue(res2["ok"])
                self.assertEqual(res2["model_id"], "glm-steam-320b-exl3-hybrid")
                self.assertTrue(station.config.second_gpu)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_find_runtime_uses_managed_basalt_loop_with_managed_upstream(self) -> None:
        from ai_station.engines import runtime_store

        def _make_rt(path: Path) -> None:
            for rel in ("bin/" + basalt_engine.binary(path).name, "serve/server.py", "vendor/numpy/__init__.py", "python/python.exe"):
                f = path / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.touch()

        with tempfile.TemporaryDirectory() as td:
            own = Path(td)
            managed_up = runtime_store.directory(own, "basalt") / "0.12.0-111111111111"
            managed_loop = runtime_store.directory(own, "basalt-loop") / "0.10.0-loop2-222222222222"
            _make_rt(managed_up)
            _make_rt(managed_loop)
            runtime_store.save(own, "basalt", {"active": managed_up.name})
            runtime_store.save(own, "basalt-loop", {"active": managed_loop.name})

            empty_sibs = {"qwen_prefixes": [], "llama_bin_roots": [], "model_dirs": []}
            with mock.patch.object(basalt_engine, "discover_sibling_assets", return_value=empty_sibs):
                for mid in basalt_engine.GLM5_KEYS:
                    self.assertEqual(basalt_engine.find_runtime(own, model_id=mid), managed_loop, mid)
                self.assertEqual(basalt_engine.find_runtime(own, model_id="qwen4-basalt"), managed_up)

    def test_basalt_extract_archive_rejects_traversal_and_link_escapes(self) -> None:
        import io
        import tarfile
        import zipfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = root / "stage"

            # Unsafe zip paths & zip symlinks
            for bad_name in ("../escape.txt", "/abs.txt", "C:evil.txt", "sub/../../escape.txt"):
                zpath = root / "bad.zip"
                with zipfile.ZipFile(zpath, "w") as zf:
                    zf.writestr(bad_name, b"bad")
                with self.assertRaises(ValueError):
                    basalt_engine._extract_archive(zpath, stage, lambda: False)
            zlink = root / "link.zip"
            with zipfile.ZipFile(zlink, "w") as zf:
                zi = zipfile.ZipInfo("bin/evil")
                zi.external_attr = (0o120777 << 16)
                zf.writestr(zi, "../../outside")
            with self.assertRaises(ValueError):
                basalt_engine._extract_archive(zlink, stage, lambda: False)

            # Unsafe tar paths, symlinks, and hardlinks
            def make_tar(path: Path, builder) -> None:
                with tarfile.open(path, "w:gz") as tf:
                    builder(tf)

            def add_file(tf, name: str, data: bytes) -> None:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))

            for bad_name in ("../escape.txt", "/abs.txt", "sub/../../escape.txt"):
                tpath = root / "bad.tar.gz"
                make_tar(tpath, lambda tf, n=bad_name: add_file(tf, n, b"bad"))
                with self.assertRaises((ValueError, RuntimeError)):
                    basalt_engine._extract_archive(tpath, stage, lambda: False)

            tsym = root / "sym.tar.gz"
            def _bad_sym(tf):
                ti = tarfile.TarInfo("dir/escape")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "../../outside.txt"
                tf.addfile(ti)
            make_tar(tsym, _bad_sym)
            with self.assertRaises((ValueError, RuntimeError)):
                basalt_engine._extract_archive(tsym, stage, lambda: False)

            thard = root / "hard.tar.gz"
            def _bad_hard(tf):
                ti = tarfile.TarInfo("dir/escape")
                ti.type = tarfile.LNKTYPE
                ti.linkname = "../outside.txt"
                tf.addfile(ti)
            make_tar(thard, _bad_hard)
            with self.assertRaises((ValueError, RuntimeError)):
                basalt_engine._extract_archive(thard, stage, lambda: False)

            # Safe tar extracts and flattens single top-level dir
            exe_name = basalt_engine.binary(Path(".")).name
            tgood = root / "good.tar.gz"
            make_tar(tgood, lambda tf: (
                add_file(tf, f"./basalt-0.12.0/bin/{exe_name}", b"bin"),
                add_file(tf, "./basalt-0.12.0/serve/server.py", b"# ok\n"),
            ))
            out = basalt_engine._extract_archive(tgood, root / "good_stage", lambda: False)
            self.assertEqual(out.name, "basalt-0.12.0")
            self.assertTrue((out / "bin" / exe_name).is_file())

    def test_q27_traversal_checkpoint_sha_oci_and_bundled_version(self) -> None:
        import hashlib
        import io
        import json
        import tarfile
        from ai_station.engines import q27

        # 1. list_repo_files & download_repo reject traversal / backslash / drive / absolute paths
        for bad in ("../evil.bin", "sub/../../evil.bin", r"sub\evil.bin", "/etc/passwd", "C:evil.bin"):
            payload = json.dumps([{"type": "file", "path": bad, "size": 4}]).encode("utf-8")
            with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(payload)):
                with self.assertRaises(ValueError):
                    q27.list_repo_files("org/repo", "rev")
            with tempfile.TemporaryDirectory() as td:
                with mock.patch.object(q27, "list_repo_files", return_value=[{"path": bad, "size": 4, "sha256": ""}]):
                    with self.assertRaises(ValueError):
                        q27.download_repo("org/repo", "rev", Path(td))

        # 2. is_checkpoint_complete requires valid non-empty tokenizer JSON for weights, skips for drafters
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "Qwen3.8-27B-NVFP4-RTX5090-Gittensor"
            ckpt.mkdir()
            (ckpt / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
            hdr = json.dumps({"w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
            (ckpt / "model.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\0\0")
            self.assertFalse(q27.is_checkpoint_complete(ckpt))
            (ckpt / "tokenizer.json").write_text("", encoding="utf-8")
            self.assertFalse(q27.is_checkpoint_complete(ckpt))
            (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertFalse(q27.is_checkpoint_complete(ckpt))
            (ckpt / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
            self.assertTrue(q27.is_checkpoint_complete(ckpt))
            # Corrupt tokenizer_config.json alongside valid tokenizer.json fails completeness
            (ckpt / "tokenizer_config.json").write_text("{broken", encoding="utf-8")
            self.assertFalse(q27.is_checkpoint_complete(ckpt))
            (ckpt / "tokenizer_config.json").write_text('{"eos_token": "</s>"}', encoding="utf-8")
            self.assertTrue(q27.is_checkpoint_complete(ckpt))

            # Drafter checkpoints (e.g. DSpine) have no tokenizer and still validate cleanly
            drafter = Path(td) / "Qwen3.8-27B-DSpine-b16"
            drafter.mkdir()
            (drafter / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
            (drafter / "model.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\0\0")
            self.assertTrue(q27.is_checkpoint_complete(drafter))

        # 3. download_repo verifies SHA on existing same-size file, moves corrupt aside, and uses publish_no_replace
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "repo"
            target.mkdir()
            good_bytes = b"good-weight-data"
            good_sha = hashlib.sha256(good_bytes).hexdigest()
            corrupt_bytes = b"BAD!-weight-data"
            self.assertEqual(len(good_bytes), len(corrupt_bytes))
            dest = target / "weights.bin"
            dest.write_bytes(corrupt_bytes)
            files = [{"path": "weights.bin", "size": len(good_bytes), "sha256": good_sha}]
            with mock.patch.object(q27, "list_repo_files", return_value=files), \
                    mock.patch("urllib.request.urlopen", return_value=io.BytesIO(good_bytes)):
                q27.download_repo("org/repo", "rev", target)
            self.assertEqual(dest.read_bytes(), good_bytes)
            self.assertEqual((target / "weights.bin.old").read_bytes(), corrupt_bytes)

        # 4. _install_linux_q27_from_oci handles pinned absolute container symlinks outside consumed subtrees,
        # allows safe relative internal symlinks & OCI whiteouts, and still rejects Tar Slip / escaping links.
        with tempfile.TemporaryDirectory() as td:
            prefix = Path(td)
            cache = prefix / "engine" / "q27-oci-cache"
            cache.mkdir(parents=True)

            def _cache_layer(builder) -> str:
                tmp_layer = cache / "tmp_layer.tar.gz"
                with tarfile.open(tmp_layer, "w:gz") as tf:
                    builder(tf)
                hex_d = hashlib.sha256(tmp_layer.read_bytes()).hexdigest()
                final = cache / f"{hex_d}.tar.gz"
                if final.exists():
                    tmp_layer.unlink()
                else:
                    tmp_layer.rename(final)
                return f"sha256:{hex_d}"

            def _add_file(tf: tarfile.TarFile, name: str, data: bytes) -> None:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))

            def _add_sym(tf: tarfile.TarFile, name: str, linkname: str) -> None:
                ti = tarfile.TarInfo(name)
                ti.type = tarfile.SYMTYPE
                ti.linkname = linkname
                tf.addfile(ti)

            # Valid OCI layers: pinned absolute symlink opt/venv/bin/python -> /opt/python/... plus consumed subtrees
            def _layer0(tf: tarfile.TarFile) -> None:
                _add_sym(tf, "opt/venv/bin/python", "/opt/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12")
                _add_file(tf, "opt/q27/libq27.so.1", b"ELF-q27")
                _add_sym(tf, "opt/q27/libq27.so", "libq27.so.1")
                _add_file(tf, "work/frontend/server.py", b"# server\n")
                _add_file(tf, "work/stale.py", b"# remove-me\n")
                _add_file(tf, "opt/venv/lib/python3.12/site-packages/demo_pkg/__init__.py", b"OK = 1\n")
                _add_file(tf, "opt/venv/lib/python3.12/site-packages/pip/ignored.py", b"# drop\n")

            def _layer1(tf: tarfile.TarFile) -> None:
                _add_file(tf, "work/.wh.stale.py", b"")

            d0, d1 = _cache_layer(_layer0), _cache_layer(_layer1)
            with mock.patch.object(q27, "Q27_OCI_LAYERS", (d0, d1)):
                installed = q27._install_linux_q27_from_oci(prefix, None, lambda: False, None)
            self.assertEqual(installed, prefix / "engine" / "q27")
            self.assertTrue((installed / "lib" / "libq27.so.1").is_file())
            self.assertTrue((installed / "lib" / "libq27.so").exists() or (installed / "lib" / "libq27.so").is_symlink())
            self.assertTrue((installed / "app" / "frontend" / "server.py").is_file())
            self.assertFalse((installed / "app" / "stale.py").exists())
            self.assertFalse((installed / "app" / ".wh.stale.py").exists())
            self.assertTrue((installed / "site-packages" / "demo_pkg" / "__init__.py").is_file())
            self.assertFalse((installed / "site-packages" / "pip").exists())

            # Tar Slip traversal outside stage must still raise
            d_slip = _cache_layer(lambda tf: _add_file(tf, "../escape.txt", b"bad"))
            with mock.patch.object(q27, "Q27_OCI_LAYERS", (d_slip,)):
                with self.assertRaises((ValueError, RuntimeError, tarfile.TarError)):
                    q27._install_linux_q27_from_oci(prefix, None, lambda: False, None)
            self.assertFalse((prefix / "engine" / "escape.txt").exists())

            # Escaping relative symlink, absolute symlink, hardlink escape, and FIFO inside work/ must still raise
            d_esc_sym = _cache_layer(lambda tf: _add_sym(tf, "work/escape", "../../outside.txt"))
            d_abs_sym = _cache_layer(lambda tf: _add_sym(tf, "work/abs", "/etc/passwd"))

            def _bad_hard(tf: tarfile.TarFile) -> None:
                ti = tarfile.TarInfo("work/hard")
                ti.type = tarfile.LNKTYPE
                ti.linkname = "../outside.txt"
                tf.addfile(ti)

            def _bad_fifo(tf: tarfile.TarFile) -> None:
                ti = tarfile.TarInfo("work/pipe")
                ti.type = tarfile.FIFOTYPE
                tf.addfile(ti)

            for bad_digest in (d_esc_sym, d_abs_sym, _cache_layer(_bad_hard), _cache_layer(_bad_fifo)):
                with mock.patch.object(q27, "Q27_OCI_LAYERS", (bad_digest,)):
                    with self.assertRaises((ValueError, RuntimeError, tarfile.TarError)):
                        q27._install_linux_q27_from_oci(prefix, None, lambda: False, None)

        # 5. find_runtime skips bundled q27 when .engine_version is missing or older than Q27_VERSION
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            own = root / "own"
            bundled_root = root / "bundled"
            bundled = bundled_root / "q27"
            q27.q27_library_path(bundled).parent.mkdir(parents=True, exist_ok=True)
            q27.q27_library_path(bundled).write_bytes(b"lib")
            q27.q27_server_path(bundled).parent.mkdir(parents=True, exist_ok=True)
            q27.q27_server_path(bundled).write_text("# srv\n", encoding="utf-8")
            empty_sibs = {"qwen_prefixes": []}
            with mock.patch.dict("os.environ", {"AI_STATION_Q27_DIR": "", "QWEN_STATION_Q27_DIR": ""}), \
                    mock.patch.object(q27.installer, "installed_app_root", return_value=bundled_root), \
                    mock.patch.object(q27, "discover_sibling_assets", return_value=empty_sibs):
                self.assertIsNone(q27.find_runtime(own))
                (bundled / ".engine_version").write_text("q27-0.8.1\n", encoding="utf-8")
                self.assertIsNone(q27.find_runtime(own))
                (bundled / ".engine_version").write_text(f"q27-{q27.Q27_VERSION}\n", encoding="utf-8")
                self.assertEqual(q27.find_runtime(own), bundled)

    def test_q27_runner_patches_and_calls_matching_guarded_attribute(self) -> None:
        from ai_station.engines import q27_runner

        def _run_case(initial_attr: str | None) -> None:
            called: list[tuple[str, str]] = []

            class FakeSeq:
                def __init__(self, rid, req, now):
                    self.rid = rid

            class FakeScheduler:
                KvFull = RuntimeError
                def submit(self, rid, req): ...
                def can_prefill(self, s): return True
                def suspend(self, v): ...
                def send(self, *args): ...
                def settings(self): return {}
                def poll(self, block=False): ...
                def decode_turn(self, s):
                    called.append(("decode", s.rid))
                    raise StopIteration("done")
                def report(self, force=False): ...

            if initial_attr is not None:
                setattr(FakeScheduler, initial_attr, lambda self, kind, s: called.append(("unpatched", kind)))

            mod = types.SimpleNamespace(
                Seq=FakeSeq, Scheduler=FakeScheduler, PREFILL="PREFILL", DECODE="DECODE",
                ImageError=ValueError, log=lambda *_: None,
            )
            q27_runner._install_worker_main_first(mod)
            expected_attr = "guarded" if initial_attr == "guarded" else "_guarded"
            self.assertTrue(hasattr(FakeScheduler, expected_attr))
            sched = FakeScheduler()
            sched.engine = types.SimpleNamespace(max_tokens=1024, has_vision=False, memory_report=lambda: {})
            sched.engine_seqs = 1
            sched.spec = "none"
            sched.batch = False
            sched.credit = 0.0
            sched.alive = [types.SimpleNamespace(rid="r1", phase="DECODE", dead=False, started=True, priority=0, last_run=0.0)]
            sched.waiting = []
            sched.held_until = (None, 0.0)
            with self.assertRaises(StopIteration):
                sched.run()
            self.assertEqual(called, [("decode", "r1")])

        for initial_attr in ("guarded", "_guarded", None):
            with self.subTest(initial_attr=initial_attr):
                _run_case(initial_attr)

    def test_nemochonk_delegates_to_install_llama_cpp_and_qwen4_rocm_uses_pinned_tag(self) -> None:
        import os as _os
        from ai_station.engines import llamacpp as llamacpp_engine, qwen4 as qwen4_engine

        with tempfile.TemporaryDirectory() as td:
            cfg = cfg_mod.Config(storage_dir=td)
            expected = Path(td) / "bin" / f"{llamacpp_engine.LLAMA_CPP_TAG}-cuda" / "llama-server.exe"
            with mock.patch.object(llamacpp_engine, "find_nemochonk_llama_server", return_value=None), \
                    mock.patch.object(llamacpp_engine, "install_llama_cpp", return_value=expected) as inst:
                got = llamacpp_engine.install_nemochonk_llama_cpp(cfg, backend="cuda")
            self.assertEqual(got, expected)
            inst.assert_called_once()
            self.assertEqual(inst.call_args.kwargs["backend"], "cuda")
            self.assertEqual(inst.call_args.kwargs["min_build"], llamacpp_engine.NEMOCHONK_MIN_BUILD)

            # Linux ROCm error guard still fires before delegating
            with mock.patch.object(llamacpp_engine, "find_nemochonk_llama_server", return_value=None), \
                    mock.patch.object(llamacpp_engine.os, "name", "posix"):
                with self.assertRaisesRegex(RuntimeError, "Vulkan"):
                    llamacpp_engine.install_nemochonk_llama_cpp(cfg, backend="rocm")
                self.assertEqual(llamacpp_engine.pinned_tag("rocm"), llamacpp_engine.LLAMA_CPP_LINUX_ROCM_TAG)
                self.assertEqual(llamacpp_engine.pinned_tag("vulkan"), llamacpp_engine.LLAMA_CPP_TAG)

            # Qwen4 Linux ROCm uses pinned_tag ("b13468") instead of ISTA_BUILD ("b13895")
            prefix = Path(td) / "qwen4_linux"
            exe = "llama-server.exe" if _os.name == "nt" else "llama-server"
            rocm_tag = llamacpp_engine.LLAMA_CPP_LINUX_ROCM_TAG
            rocm_exe = prefix / "engine" / f"llama-{rocm_tag}-rocm" / exe
            with mock.patch.object(llamacpp_engine, "pinned_tag", side_effect=lambda rt: rocm_tag if rt == "rocm" else llamacpp_engine.LLAMA_CPP_TAG):
                self.assertIn(rocm_tag, qwen4_engine.engine_label_for("qwen4-ista-iq3xxs", "rocm"))
                rocm_exe.parent.mkdir(parents=True, exist_ok=True)
                rocm_exe.write_bytes(b"bin")
                self.assertEqual(
                    qwen4_engine.find_executable(prefix, key="qwen4-ista-iq3xxs", backend="rocm"),
                    rocm_exe,
                )
                rocm_exe.unlink()
                def fake_dl(url, archive, expected_sha, progress, cancelled):
                    self.assertIn(rocm_tag, url)
                    archive.write_bytes(b"stub")
                def fake_unpack(archive, stage):
                    (stage / exe).write_bytes(b"bin")
                with mock.patch.object(qwen4_engine, "download_verified", side_effect=fake_dl), \
                        mock.patch.object(qwen4_engine, "_unpack", side_effect=fake_unpack):
                    installed = qwen4_engine.install_runtime(
                        prefix, None, lambda: False, lambda _m: None, key="qwen4-ista-iq3xxs", backend="rocm",
                    )
                self.assertEqual(installed, rocm_exe)


if __name__ == "__main__":
    unittest.main()
