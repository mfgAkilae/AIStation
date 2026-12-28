"""Regression tests for the VRAM budget and the settings used at launch."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from ai_station import hardware, provision, supervisor, vram
from ai_station.config import Config
from ai_station.engines import llamacpp, strata


RTX_5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607, "mem_free": 31000}
RTX_3080_TI = {"index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "mem_total": 12288, "mem_free": 11000}


class GpuLaunchConsistencyTests(unittest.TestCase):
    def test_basalt_mistral_peer_still_needs_primary_projections_kv_and_reserve(self):
        mid = "mistral5-nano-basalt"
        cfg = Config(model=mid, second_gpu=True, spec_enabled=True, context_size=1_048_576)
        for primary_free in (1024, 13 * 1024):
            with self.subTest(primary_free=primary_free):
                plan = vram.plan_fit(cfg, mid, dict(RTX_5090, mem_free=primary_free), second_card=RTX_3080_TI)
                self.assertFalse(plan["ok"])
                self.assertGreater(plan["needed_gib"], plan["free_gib"])

        peer = dict(RTX_3080_TI, mem_free=vram.MIN_BASALT_PEER_FREE_MIB)
        primary = dict(RTX_5090, mem_free=14 * 1024)
        self.assertEqual(vram.minimum_second_gpu_free_mib(mid), peer["mem_free"])
        plan = vram.plan_fit(cfg, mid, primary, second_card=peer)
        self.assertTrue(plan["ok"], plan["error"])
        self.assertTrue(plan["peer"])
        self.assertFalse(vram.plan_fit(cfg, mid, primary, second_card=dict(peer, mem_free=2559))["ok"])
        self.assertFalse(vram.plan_fit(cfg, mid, primary)["ok"])

    def test_inkling_budgets_the_selected_backend_and_servers_kv_formats(self):
        mid = "nvfp4-dflash2-32g"
        cfg = Config(model=mid, kv_cache="nvfp4/nvfp4", context_size=262_144)
        server = Path(__file__)
        stock = "--cache-type-k TYPE\n    cache types: q8_0, q4_0\n"
        custom = "--cache-type-k TYPE\n    cache types: q8_0, q4_0, nvfp4\n"
        for backend, help_text, expected in (
            ("vulkan", custom, "q4_0"),
            ("cuda", stock, "q4_0"),
            ("cuda", custom, "nvfp4"),
        ):
            with (
                self.subTest(backend=backend, expected=expected),
                mock.patch.object(llamacpp, "installed_server", return_value=server) as installed,
                mock.patch.object(llamacpp, "server_help", return_value=help_text),
                mock.patch.dict(llamacpp._kv_support_cache, clear=True),
            ):
                plan = vram.plan_fit(cfg, mid, RTX_5090, backend=backend)
                if backend == "vulkan":
                    installed.assert_not_called()
                else:
                    installed.assert_called_once_with(mock.ANY, backend)
                self.assertTrue(plan["ok"], plan["error"])
                self.assertEqual((plan["kv_k"], plan["kv_v"]), (expected, expected))
                budget = round(plan["context"] * vram.inkling_kv_bytes_per_token(expected, expected, dflash2=True) / 1024**3, 2)
                self.assertEqual(plan["context"], 262_144)
                self.assertEqual(plan["kv_gib"], budget)
                self.assertEqual(llamacpp.sanitize_kv_for_server(server, plan["kv_k"], plan["kv_v"], backend),
                                 (expected, expected))

    def test_provisioned_server_change_rechecks_budget_and_drafter(self):
        mid = "nvfp4-dflash2-32g"
        cfg = Config(model=mid, kv_cache="nvfp4/nvfp4", context_size=262_144)
        original, fallback = Path("trial"), Path("fallback")
        installed = {"ready": True, "assets": {"engine_path": fallback, "target_path": Path("weights")}}
        refreshed = {"ready": True, "assets": dict(installed["assets"], drafter_path=Path("new-draft"))}
        with (
            mock.patch.object(llamacpp, "installed_server", return_value=original),
            mock.patch.object(llamacpp, "server_supports_kv_type",
                              side_effect=lambda path, kv, backend: path == original or kv == "q4_0"),
            mock.patch.object(provision, "check_installation", side_effect=[installed, refreshed]) as check,
            mock.patch.object(llamacpp, "build_inkling_command", return_value=([], {})) as build,
        ):
            result = supervisor.build_launch_spec(cfg, mid, "cuda", RTX_5090)
        self.assertTrue(result["ok"], result)
        before, after = [call.kwargs["plan"] for call in check.call_args_list]
        self.assertLess(before["kv_gib"], after["kv_gib"])
        self.assertEqual(result["plan"], after)
        self.assertEqual(build.call_args.kwargs["kv_v"], "q4_0")
        self.assertEqual(build.call_args.kwargs["drafter_path"], Path("new-draft"))

    def test_inkling_vulkan_auto_fit_cannot_reintroduce_nvfp4(self):
        mid = "nvfp4-dflash2-32g"
        cfg = Config(model=mid, autotune_mode="max_context", fit_context=True)
        plan = vram.plan_fit(cfg, mid, dict(RTX_5090, mem_free=23500), backend="vulkan")
        self.assertTrue(plan["ok"], plan["error"])
        self.assertEqual((plan["kv_k"], plan["kv_v"]), ("q4_0", "q4_0"))

    def test_gemma_optional_and_required_split_check_both_gpus_for_nvfp4(self):
        mid = "gemma4-31b-q4xl-32g"
        cfg = Config(model=mid, kv_cache="q8_0/nvfp4", context_size=131_072, second_gpu=True)
        primary = dict(RTX_5090, mem_free=23000)
        second_blackwell = dict(RTX_5090, index=1, mem_free=11000)
        for require_split in (False, True):
            for peer, expected in ((RTX_3080_TI, "q4_0"), (second_blackwell, "nvfp4")):
                with self.subTest(require_split=require_split, expected=expected):
                    plan = vram.plan_fit(cfg, mid, primary, second_card=peer, require_split=require_split)
                    self.assertTrue(plan["split"])
                    self.assertEqual((plan["kv_k"], plan["kv_v"]), ("q8_0", expected))
        single = vram.plan_fit(cfg, mid, RTX_5090, second_card=RTX_3080_TI)
        self.assertTrue(single["ok"], single["error"])
        self.assertFalse(single["split"])
        self.assertEqual(single["kv_v"], "nvfp4")

    def test_mistral_gguf_split_also_uses_stock_kv_on_mixed_gpus(self):
        mid = "mistral5-nano-fast-iq2"
        cfg = Config(model=mid, kv_cache="q8_0/nvfp4", context_size=131_072, second_gpu=True)
        plan = vram.plan_fit(cfg, mid, RTX_5090, second_card=RTX_3080_TI)
        self.assertTrue(plan["ok"], plan["error"])
        self.assertTrue(plan["split"])
        self.assertEqual((plan["kv_k"], plan["kv_v"]), ("q8_0", "q4_0"))

    def test_strata_passes_zero_vram_reserve_to_both_engines(self):
        mid = "qwen4-strata-compact"
        cfg = Config(model=mid, strata_vram_reserve_mib=0)
        plan = strata.plan_strata(cfg, mid, RTX_5090, host_ram_gib=64.0, avail_ram_gib=48.0)
        self.assertEqual(plan["strata_vram_reserve_mib"], 0)
        fixture = Path(__file__)
        prep_paths = {key: fixture for key in ("gguf", "pack", "profile")}
        with mock.patch.object(strata, "_launch_tokenizer_dir", return_value=fixture):
            for route, flag in (("main", "--vram-reserve-mib"), ("q4_lite", "--vram-reserve")):
                with self.subTest(route=route):
                    run_config = strata.build_run_config(
                        cfg, model_id=mid, api_model_id=mid, subagent_model_id="",
                        control_root=fixture.parent, engine_dir=fixture.parent,
                        model_path=fixture, ple_path=fixture, tokenizer_dir=fixture,
                        plan=dict(plan, strata_route=route), prep_paths=prep_paths,
                    )
                    args = run_config["args"]
                    self.assertEqual(args[args.index(flag) + 1], "0")

    def test_matched_nvidia_budget_survives_merge_and_fast_poll(self):
        cuda_card = dict(RTX_5090, index=1, source="nvidia-smi")
        dxgi_card = dict(RTX_5090, index=0, source="dxgi", mem_budget=30000)
        [merged] = hardware._merge_gpu_rows([cuda_card], [dxgi_card])
        self.assertEqual((merged["index"], merged["mem_free"], merged["mem_budget"]), (1, 31000, 30000))

        with mock.patch.object(hardware, "host_profile", return_value={"ram_total_gib": 64.0, "ram_avail_gib": 48.0}):
            monitor = hardware.GpuMonitor()
        monitor.latest = merged
        monitor.all_gpus = [merged]
        monitor._active_name = merged["name"]
        monitor._poll_count = 1
        fresh = dict(cuda_card, mem_free=30500)
        with mock.patch.object(hardware, "query_once", return_value=[fresh]), mock.patch.object(monitor, "_update_cooling"):
            monitor._poll_once()
        self.assertEqual((monitor.latest["mem_free"], monitor.latest["mem_budget"]), (30500, 30000))


if __name__ == "__main__":
    unittest.main()
