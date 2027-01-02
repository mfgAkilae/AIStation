"""Tests for the measured Vulkan VRAM planner (RX 6800 XT class cards) and the hardened telemetry path."""

from __future__ import annotations

import time
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from ai_station import app, hardware, metrics, vram_guard, wddm
from ai_station.config import Config
from ai_station.engines import qwen4
from tests.dashboard import dashboard_source

IQ3 = "qwen4-ista-iq3xxs"
IQ2 = "qwen4-ista-iq2s"


def _radeon(free_gib: float) -> dict:
    return {"index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd", "mem_total": 16368.0, "mem_free": free_gib * 1024.0}


def _plan(key: str, card: dict, **overrides) -> dict:
    cfg = Config()
    for name, value in overrides.items():
        setattr(cfg, name, value)
    return qwen4.plan_ista(cfg, key, card, host_ram_gib=31.9, avail_ram_gib=20.0, plat="windows")


class VulkanVramModelTests(unittest.TestCase):
    # (profile, context, expert layers in RAM, MTP, peak dedicated VRAM in MiB) measured on llama.cpp b13083 Vulkan
    MEASURED = (
        (IQ2, 131_072, 18, False, 8_807), (IQ2, 131_072, 13, False, 10_053), (IQ2, 131_072, 9, False, 11_029),
        (IQ2, 131_072, 7, False, 11_488), (IQ2, 32_768, 13, False, 9_362), (IQ2, 32_768, 9, False, 10_246),
        (IQ2, 32_768, 6, False, 10_951), (IQ2, 32_768, 4, False, 11_258), (IQ2, 262_144, 18, False, 10_004),
        (IQ2, 131_072, 18, True, 9_863), (IQ2, 131_072, 13, True, 10_995), (IQ2, 32_768, 13, True, 9_943),
        (IQ2, 131_072, 0, False, 13_043), (IQ2, 229_376, 0, False, 13_949), (IQ2, 262_144, 0, False, 14_235),
        (IQ3, 131_072, 0, False, 14_946), (IQ3, 131_072, 0, True, 15_858), (IQ3, 131_072, 4, False, 13_901),
        (IQ3, 524_288, 0, False, 18_586), (IQ3, 1_048_576, 0, False, 23_374),
    )

    def test_model_never_undershoots_a_measured_run_and_stays_close(self) -> None:
        for key, ctx, layers, mtp, measured in self.MEASURED:
            with self.subTest(key=key, ctx=ctx, layers=layers, mtp=mtp):
                predicted = qwen4.ista_vulkan_peak_mib(key, ctx, cpu_layers=layers, mtp=mtp)
                self.assertGreaterEqual(predicted, measured)
                self.assertLess(predicted - measured, 260)

    def test_expert_layer_tables_cover_all_forty_blocks(self) -> None:
        for key in (IQ3, IQ2):
            layers = qwen4.GGUF_PROFILES[key]["expert_layers_mib"]
            self.assertEqual(len(layers), qwen4.EXPERT_LAYERS)
            self.assertLess(sum(layers), qwen4.GGUF_PROFILES[key]["vk_weights_mib"])

    def test_cpu_layers_to_free_uses_real_block_sizes(self) -> None:
        layers = qwen4.ISTA_IQ3_EXPERT_LAYERS_MIB
        self.assertEqual(qwen4.cpu_layers_to_free(layers, 0), 0)
        self.assertEqual(qwen4.cpu_layers_to_free(layers, 1), 1)
        self.assertEqual(qwen4.cpu_layers_to_free(layers, 242), 1)
        self.assertEqual(qwen4.cpu_layers_to_free(layers, 243), 2)
        self.assertEqual(qwen4.cpu_layers_to_free(layers, 10**9), 40)

    def test_dflash2_vulkan_vram_model_matches_b13171_measurements(self) -> None:
        # Measured on llama.cpp b13171 Vulkan with dflash2-Qwen4-35B-A3B-Q4_K_M.gguf (load MiB)
        cases = (
            (IQ2, 196_608, 0, 14_272),
            (IQ2, 163_840, 0, 13_974),
            (IQ3, 262_144, 9, 14_440),
            (IQ3, 262_144, 12, 13_662),
        )
        for key, ctx, layers, measured_load in cases:
            with self.subTest(key=key, ctx=ctx, layers=layers):
                predicted = qwen4.ista_vulkan_peak_mib(key, ctx, cpu_layers=layers, dflash2=True)
                self.assertGreaterEqual(predicted, measured_load)
                self.assertLess(predicted - measured_load, 280)

    def test_kv_cost_grows_faster_past_131k(self) -> None:
        base = qwen4.ista_vulkan_kv_mib(131_072, "q4_0", "q4_0")
        self.assertAlmostEqual(base, 1_044, delta=1)
        self.assertAlmostEqual(qwen4.ista_vulkan_kv_mib(262_144, "q4_0", "q4_0"), base * 2.17, delta=1)
        self.assertGreater(qwen4.ista_vulkan_kv_mib(131_072, "q8_0", "q8_0"), base * 1.7)


class RadeonPlanTests(unittest.TestCase):
    def test_balanced_keeps_most_experts_on_a_16gb_radeon(self) -> None:
        plan = _plan(IQ3, _radeon(14.2))
        self.assertTrue(plan["ok"])
        # On Windows WDDM with 1.8 GiB desktop used (14.2 GiB free), Balanced stays at 128K with 70% GPU experts
        # instead of stretching to 256K and pinning the 16 GB card at 96% VRAM (WDDM overflow trap).
        self.assertEqual(plan["context"], 131_072)
        self.assertEqual(plan["cpu_layers"], 12)
        self.assertGreaterEqual(plan["gpu_expert_pct"], 70)
        self.assertEqual(plan["spec_type"], "ngram-mod,draft-dflash2")
        self.assertEqual(plan["draft_max"], 2)
        self.assertLessEqual(plan["needed_gib"], 14.2)
        predicted = qwen4.ista_vulkan_peak_mib(IQ3, plan["context"], cpu_layers=plan["cpu_layers"], dflash2=True)
        self.assertLessEqual(
            predicted + qwen4.ISTA_VK_WIN_HYBRID_HEADROOM_MIB,
            14.2 * 1024 - qwen4.ISTA_VK_RESERVE_GIB["windows"] * 1024,
        )

    def test_balanced_drops_to_128k_when_256k_would_park_too_many_layers(self) -> None:
        plan = _plan(IQ3, _radeon(13.2))
        self.assertEqual(plan["context"], 131_072)
        self.assertGreaterEqual(plan["gpu_expert_pct"], 60)
        wide = _plan(IQ3, _radeon(13.2), context_size=262_144)
        self.assertGreater(wide["cpu_layers"], plan["cpu_layers"])
        self.assertGreater(wide["cpu_layers"], qwen4.ISTA_VK_BALANCED_CPU_LAYERS)

    def test_context_ladder_on_a_16gb_radeon(self) -> None:
        layers = [_plan(IQ3, _radeon(14.2), context_size=ctx)["cpu_layers"] for ctx in (65_536, 131_072, 262_144, 524_288)]
        self.assertEqual(layers, [10, 12, 16, 24])  # with DFlash-2 Q4_K_M + Windows WDDM safety headroom
        no_spec = [_plan(IQ3, _radeon(14.2), context_size=ctx, spec_enabled=False)["cpu_layers"] for ctx in (65_536, 131_072, 262_144, 524_288)]
        self.assertEqual(no_spec, [7, 8, 13, 21])

    def test_rx6800xt_desktop_vram_plus_dxgi_budget_never_exceeds_wddm_ceiling(self) -> None:
        # Reproduce the exact RX 6800 XT feedback scenario (NO RDP: normal Windows desktop using 0.7-3.0 GiB,
        # DXGI Budget still reported at ~15,200 MiB = total - 1,168 MiB WDDM OS cut).
        # Total adapter dedicated VRAM (desktop + engine peak) must stay well below mem_budget at every point!
        for free_gib in (15.3, 15.0, 14.2, 13.6, 13.0):
            card = {
                "index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
                "mem_total": 16368.0, "mem_free": free_gib * 1024.0, "mem_budget": 15200.0,
            }
            with self.subTest(free_gib=free_gib):
                plan = _plan(IQ3, card)
                self.assertTrue(plan["ok"])
                self.assertEqual(plan["context"], 131_072)
                self.assertEqual(plan["spec_type"], "ngram-mod,draft-dflash2")
                peak = qwen4.ista_vulkan_peak_mib(IQ3, plan["context"], cpu_layers=plan["cpu_layers"], dflash2=True)
                other_used = 16368.0 - free_gib * 1024.0
                # Leaves >= 1.0 GiB below WDDM's 15,200 MiB ceiling for long-prefill + live desktop growth
                self.assertLessEqual(
                    other_used + peak,
                    15200.0 - qwen4.ISTA_VK_BUDGET_MARGIN_MIB - qwen4.ISTA_VK_WIN_HYBRID_HEADROOM_MIB + 32.0,
                )

        # When DXGI *does* lower mem_budget for RDP / active 3D apps (budget < free), never double-subtract other_used
        rdp_card = {
            "index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
            "mem_total": 16368.0, "mem_free": 14.0 * 1024.0, "mem_budget": 13200.0,
        }
        rdp_plan = _plan(IQ3, rdp_card)
        self.assertTrue(rdp_plan["ok"])
        rdp_peak = qwen4.ista_vulkan_peak_mib(IQ3, rdp_plan["context"], cpu_layers=rdp_plan["cpu_layers"], dflash2=True)
        self.assertLessEqual(rdp_peak, 13200.0 - qwen4.ISTA_VK_BUDGET_MARGIN_MIB - qwen4.ISTA_VK_WIN_HYBRID_HEADROOM_MIB + 32.0)
        self.assertLessEqual(rdp_plan["cpu_layers"], 17)  # proves other_used was NOT double-subtracted

        # Linux Vulkan has no WDDM overhead and keeps the tighter 0.40 GiB reserve (more GPU layers than Windows)
        win_plan = _plan(IQ3, _radeon(14.2))
        linux_plan = qwen4.plan_ista(Config(), IQ3, _radeon(14.2), host_ram_gib=31.9, avail_ram_gib=20.0, plat="linux")
        self.assertLess(linux_plan["cpu_layers"], win_plan["cpu_layers"])
        self.assertEqual(linux_plan["cpu_layers"], 7)
        linux_256 = qwen4.plan_ista(Config(context_size=262_144), IQ3, _radeon(14.2), host_ram_gib=31.9, avail_ram_gib=20.0, plat="linux")
        self.assertEqual(linux_256["cpu_layers"], 12)

    def test_inkling_windows_vulkan_respects_wddm_adapter_ceiling(self) -> None:
        from ai_station import vram as vram_mod

        card = {
            "index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
            "mem_total": 16368.0, "mem_free": 13.6 * 1024.0, "mem_budget": 15200.0,
        }
        cfg = Config(model="iq3-dflash2", scan_dirs=[])
        with mock.patch.object(vram_mod.os, "name", "nt"):
            plan = vram_mod.plan_fit(cfg, "iq3-dflash2", card, host_ram_gib=31.9)
        self.assertTrue(plan["ok"])
        other_used_gib = (16368.0 - 13.6 * 1024.0) / 1024.0
        engine_gib = float(plan["fixed_gib"]) + float(plan["kv_gib"])
        self.assertLessEqual(other_used_gib + engine_gib, (15200.0 - vram_mod.INK_BUDGET_MARGIN_MIB) / 1024.0 + 0.05)

    def test_windows_process_budget_caps_the_plan(self) -> None:
        # Idle 12 GB card: 12.0 GiB look free, but Windows grants one process 11,316 MiB.
        free = {"index": 0, "name": "AMD Radeon RX 6700 XT", "vendor": "amd", "mem_total": 12288.0, "mem_free": 12270.0}
        capped = dict(free, mem_budget=11316.0)
        loose, tight = _plan(IQ2, free, context_size=131_072), _plan(IQ2, capped, context_size=131_072)
        self.assertGreater(tight["cpu_layers"], loose["cpu_layers"])
        peak = qwen4.ista_vulkan_peak_mib(IQ2, 131_072, cpu_layers=tight["cpu_layers"])
        self.assertLessEqual(peak, 11316.0 - qwen4.ISTA_VK_BUDGET_MARGIN_MIB)
        # A budget above the card size (shared-memory adapters report system RAM) is ignored.
        self.assertEqual(_plan(IQ2, dict(free, mem_budget=210288.0), context_size=131_072)["cpu_layers"], loose["cpu_layers"])

    def test_more_free_vram_never_parks_more_layers_across_the_20gb_line(self) -> None:
        previous = 99
        for free in (19.0, 19.6, 19.9, 20.0, 20.4, 21.0, 22.0):
            card = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "mem_total": 24560.0, "mem_free": free * 1024.0}
            layers = _plan(IQ3, card, context_size=524_288, kv_cache="f16/f16")["cpu_layers"]
            with self.subTest(free=free):
                self.assertLessEqual(layers, previous)
            previous = layers

    def test_flat_vram_mode_reaches_the_engine(self) -> None:
        card = _radeon(14.2)
        cfg = Config()
        cfg.vulkan_flat_vram = True
        plan = qwen4.plan_ista(cfg, IQ3, card, host_ram_gib=31.9, avail_ram_gib=20.0, plat="windows")
        self.assertTrue(plan["flat_vram"])
        self.assertTrue(any("Flat VRAM mode" in note for note in plan["notes"]))
        with mock.patch.object(qwen4.llamacpp_engine, "resolve_ggml_device", return_value="Vulkan0"):
            args, env = qwen4.build_command(cfg, IQ3, Path("llama-server.exe"), Path("M"), plan=plan, card=card, backend="vulkan")
            plain_args, plain_env = qwen4.build_command(Config(), IQ3, Path("llama-server.exe"), Path("M"), plan=plan, card=card, backend="vulkan")
        self.assertEqual(env.get("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"), "1")
        # Never pass --no-op-offload (it collapses hybrid GPU prefill from ~1500 to ~175 tok/s on RX 6800 XT)
        self.assertNotIn("--no-op-offload", args)
        self.assertNotIn("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", plain_env)
        self.assertNotIn("--no-op-offload", plain_args)

    def test_vulkan_always_launches_with_the_calibrated_batch_size(self) -> None:
        roomy = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "mem_total": 24560.0, "mem_free": 23500.0}
        cfg = Config()
        plan = qwen4.plan_ista(cfg, IQ3, roomy, host_ram_gib=63.9, avail_ram_gib=20.0, plat="windows")
        self.assertEqual(plan["cpu_layers"], 0)
        with mock.patch.object(qwen4.llamacpp_engine, "resolve_ggml_device", return_value="Vulkan0"):
            args, _env = qwen4.build_command(cfg, IQ3, Path("llama-server.exe"), Path("M"), plan=plan, card=roomy, backend="vulkan")
        self.assertEqual((args[args.index("--batch-size") + 1], args[args.index("--ubatch-size") + 1]), ("2048", "512"))

    def test_less_free_vram_moves_more_layers_but_never_overcommits(self) -> None:
        previous = -1
        for free in (14.6, 14.2, 13.8, 13.2, 12.4, 11.0):
            with self.subTest(free=free):
                plan = _plan(IQ3, _radeon(free), context_size=131_072)
                self.assertTrue(plan["ok"])
                self.assertGreaterEqual(plan["cpu_layers"], previous)
                previous = plan["cpu_layers"]
                peak = qwen4.ista_vulkan_peak_mib(IQ3, plan["context"], cpu_layers=plan["cpu_layers"])
                self.assertLess(peak, free * 1024)

    def test_max_speed_trades_context_for_layers_and_max_context_keeps_1m(self) -> None:
        balanced = _plan(IQ3, _radeon(14.2))
        fast = _plan(IQ3, _radeon(14.2), autotune_mode="max_speed")
        self.assertEqual(fast["context"], 65_536)
        self.assertLess(fast["cpu_layers"], balanced["cpu_layers"])
        wide = _plan(IQ3, _radeon(14.2), autotune_mode="max_context")
        self.assertEqual(wide["context"], qwen4.NATIVE_CONTEXT)

    def test_iq2s_runs_fully_resident_on_16gb(self) -> None:
        # Clean Windows desktop (14.8+ GiB free): IQ2_S + DFlash-2 (n=3) stays 100% GPU resident without hitting WDDM ceiling
        plan = _plan(IQ2, _radeon(14.8))
        self.assertEqual(plan["cpu_layers"], 0)
        self.assertEqual(plan["gpu_expert_pct"], 100)
        self.assertEqual(plan["context"], 131_072)
        self.assertEqual(plan["spec_type"], "ngram-mod,draft-dflash2")
        self.assertEqual(plan["draft_max"], 3)
        self.assertEqual(_plan(IQ2, _radeon(15.2))["context"], 163_840)
        self.assertEqual(_plan(IQ2, _radeon(15.2))["cpu_layers"], 0)
        self.assertEqual(_plan(IQ2, _radeon(15.4))["context"], 196_608)
        self.assertEqual(_plan(IQ2, _radeon(15.4))["cpu_layers"], 0)
        # Tight 1M max_context drops DFlash-2 to zero-VRAM ngram-mod rather than shrinking context to 512K
        tight_1m = _plan(IQ2, _radeon(13.5), autotune_mode="max_context")
        self.assertEqual(tight_1m["context"], qwen4.NATIVE_CONTEXT)
        self.assertEqual(tight_1m["spec_type"], "ngram-mod")

    def test_explicit_context_and_spec_switch_are_respected(self) -> None:
        plan = _plan(IQ3, _radeon(14.2), context_size=262_144)
        self.assertEqual(plan["context"], 262_144)
        self.assertGreater(plan["cpu_layers"], 5)
        off = _plan(IQ3, _radeon(14.2), spec_enabled=False)
        self.assertEqual(off["spec_type"], "none")

    def test_vulkan_uses_dflash2_across_vendors_and_falls_back_when_tight(self) -> None:
        roomy = {"index": 0, "name": "Intel(R) Arc(TM) Pro B60", "vendor": "intel", "mem_total": 24480.0, "mem_free": 23500.0}
        plan = _plan(IQ3, roomy, backend="vulkan")
        self.assertEqual(plan["cpu_layers"], 0)
        self.assertEqual(plan["spec_type"], "ngram-mod,draft-dflash2")
        self.assertEqual(plan["draft_max"], 3)
        tight = {"index": 0, "name": "Intel(R) Arc(TM) A770", "vendor": "intel", "mem_total": 16288.0, "mem_free": 14900.0}
        plan = _plan(IQ3, tight, backend="vulkan")
        self.assertEqual(plan["spec_type"], "ngram-mod,draft-dflash2")
        self.assertEqual(plan["draft_max"], 2)

    def test_cuda_plan_keeps_the_generic_model_and_mtp(self) -> None:
        card = {"index": 0, "name": "NVIDIA GeForce RTX 5080", "vendor": "nvidia", "mem_total": 16303.0, "mem_free": 14900.0,
                "source": "nvidia-smi"}
        plan = _plan(IQ3, card)
        self.assertEqual(plan["runtime_backend"], "cuda")
        self.assertEqual(plan["context"], 262_144)
        self.assertEqual(plan["spec_type"], "ngram-mod,draft-mtp")

    def test_command_follows_the_plan(self) -> None:
        card = _radeon(14.2)
        cfg = Config()
        plan = qwen4.plan_ista(cfg, IQ3, card, host_ram_gib=31.9, avail_ram_gib=20.0, plat="windows")
        with mock.patch.object(qwen4.llamacpp_engine, "resolve_ggml_device", return_value="Vulkan0"):
            args, _env = qwen4.build_command(cfg, IQ3, Path("llama-server.exe"), Path("M"), plan=plan, card=card, backend="vulkan")
        self.assertEqual(args[args.index("--n-cpu-moe") + 1], "12")
        self.assertEqual(args[args.index("--ctx-size") + 1], "131072")
        self.assertEqual(args[args.index("--spec-type") + 1], "ngram-mod,draft-dflash2")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "2")
        self.assertEqual(args[args.index("--spec-draft-p-min") + 1], "0")
        self.assertEqual(args[args.index("--spec-draft-type-k") + 1], "q4_0")
        self.assertTrue(args[args.index("-md") + 1].endswith(qwen4.ISTA_DFLASH2_Q4))
        self.assertEqual(args[args.index("--load-mode") + 1], "none")
        self.assertEqual(args[args.index("--lazy-mode") + 1], "on")
        self.assertNotIn("draft-mtp", args)

        # 100% GPU resident IQ2_S uses n_max=3 and keeps F16 draft KV (no --spec-draft-type-k q4_0)
        clean_card = _radeon(14.8)
        plan_iq2 = qwen4.plan_ista(cfg, IQ2, clean_card, host_ram_gib=31.9, avail_ram_gib=20.0, plat="windows")
        with mock.patch.object(qwen4.llamacpp_engine, "resolve_ggml_device", return_value="Vulkan0"):
            args_iq2, _ = qwen4.build_command(cfg, IQ2, Path("llama-server.exe"), Path("M"), plan=plan_iq2, card=clean_card, backend="vulkan")
        self.assertEqual(args_iq2[args_iq2.index("--spec-draft-n-max") + 1], "3")
        self.assertNotIn("--spec-draft-type-k", args_iq2)

        # Missing DFlash-2 file in explicit file_paths gracefully degrades to ngram-mod instead of crashing
        with mock.patch.object(qwen4.llamacpp_engine, "resolve_ggml_device", return_value="Vulkan0"):
            fallback_args, _ = qwen4.build_command(
                cfg, IQ3, Path("llama-server.exe"), Path("M"), plan=plan, card=card, backend="vulkan",
                file_paths={qwen4.ISTA_IQ3_BASE: Path("M") / qwen4.ISTA_IQ3_BASE},
            )
        self.assertEqual(fallback_args[fallback_args.index("--spec-type") + 1], "ngram-mod")
        self.assertNotIn("-md", fallback_args)

        cfg.spec_enabled = False
        plan = qwen4.plan_ista(cfg, IQ3, card, host_ram_gib=31.9, avail_ram_gib=20.0, plat="windows")
        with mock.patch.object(qwen4.llamacpp_engine, "resolve_ggml_device", return_value="Vulkan0"):
            args, _env = qwen4.build_command(cfg, IQ3, Path("llama-server.exe"), Path("M"), plan=plan, card=card, backend="vulkan")
        self.assertNotIn("--spec-type", args)


class WddmDecodeTests(unittest.TestCase):
    LUID = "luid_0x00000000_0x000184d0"

    def test_luid_key_matches_counter_instance_names(self) -> None:
        self.assertEqual(wddm.luid_key(0, 0x184D0), self.LUID)

    def test_engine_util_sums_processes_and_takes_busiest_engine(self) -> None:
        items = [
            ("pid_10_luid_0x00000000_0x000184D0_phys_0_eng_0_engtype_3D", 20.0),
            ("pid_11_luid_0x00000000_0x000184D0_phys_0_eng_0_engtype_3D", 35.0),
            ("pid_10_luid_0x00000000_0x000184D0_phys_0_eng_5_engtype_Compute", 91.5),
            ("pid_12_luid_0x00000000_0x000184D0_phys_0_eng_5_engtype_Compute", 30.0),
            ("pid_10_luid_0x00000000_0x0001D07D_phys_0_eng_0_engtype_3D", 4.0),
            ("no luid here", 99.0),
            ("pid_9_luid_0x00000000_0x0001D07D_phys_0_eng_1_engtype_Copy", float("nan")),
        ]
        util = wddm.aggregate_engine_util(items)
        self.assertEqual(util[self.LUID], 100.0)  # 121.5 on the compute engine, capped
        self.assertEqual(util["luid_0x00000000_0x0001d07d"], 4.0)

    def test_adapter_memory_in_mib(self) -> None:
        mem = wddm.aggregate_adapter_memory([("luid_0x00000000_0x000184D0_phys_0", 14.0 * 1024 ** 3)])
        self.assertEqual(mem[self.LUID], 14_336.0)

    def test_pmlog_maps_radeon_sensors_and_drops_nonsense(self) -> None:
        row = wddm.decode_pmlog({
            wddm.PMLOG_TEMPERATURE_EDGE: 71, wddm.PMLOG_TEMPERATURE_HOTSPOT: 88, wddm.PMLOG_FAN_PERCENTAGE: 46,
            wddm.PMLOG_FAN_RPM: 1480, wddm.PMLOG_ASIC_POWER: 233, wddm.PMLOG_CLK_GFXCLK: 2310,
            wddm.PMLOG_CLK_MEMCLK: 1990, wddm.PMLOG_INFO_ACTIVITY_GFX: 97, wddm.PMLOG_BUS_SPEED: 4, wddm.PMLOG_BUS_LANES: 16,
        })
        self.assertEqual(row, {
            "temp": 71.0, "fan": 46.0, "fan_rpm": 1480, "power": 233.0, "sm_clock": 2310, "mem_clock": 1990,
            "util": 97.0, "pcie_gen": 4, "pcie_width": 16,
        })
        self.assertEqual(wddm.decode_pmlog({wddm.PMLOG_TEMPERATURE_EDGE: 0, wddm.PMLOG_ASIC_POWER: 65535}), {})
        self.assertEqual(wddm.decode_pmlog({wddm.PMLOG_TEMPERATURE_GFX: 52, wddm.PMLOG_GFX_POWER: 31}),
                         {"temp": 52.0, "power_gfx": 31.0})

    def test_kmt_perf_data_units(self) -> None:
        row = wddm.decode_kmt(
            {"Temperature": 705, "FanRPM": 1500, "MemoryFrequency": 7_001_000_000},
            {"MaxFanRPM": 3000}, {"Frequency": 2_310_000_000},
        )
        self.assertEqual(row, {"temp": 70.5, "fan": 50.0, "fan_rpm": 1500, "mem_clock": 7001, "sm_clock": 2310})
        self.assertEqual(wddm.decode_kmt({"Temperature": 0, "FanRPM": 0, "MemoryFrequency": 0}, None, None), {})


class AdlMappingTests(unittest.TestCase):
    XT = {"name": "AMD Radeon RX 6800 XT", "index": 0, "pnp": "PCI\\VEN_1002&DEV_73BF&SUBSYS_E3A1174B&REV_C1"}
    APU = {"name": "AMD Radeon(TM) Graphics", "index": 8, "pnp": "PCI\\VEN_1002&DEV_164E&SUBSYS_88771043&REV_C1"}

    def test_card_is_matched_by_pci_device_id(self) -> None:
        self.assertEqual(wddm.pick_adl_adapter([self.APU, self.XT], name="Radeon RX 6800 XT", device_id=0x73BF), 0)
        self.assertEqual(wddm.pick_adl_adapter([self.APU, self.XT], name="AMD Radeon(TM) Graphics", device_id=0x164E), 8)

    def test_a_card_adl_does_not_list_never_borrows_the_other_cards_sensors(self) -> None:
        self.assertIsNone(wddm.pick_adl_adapter([self.APU], name="AMD Radeon RX 6800 XT", device_id=0x73BF))

    def test_two_identical_cards_stay_without_adl_sensors(self) -> None:
        twin = dict(self.XT, index=3)
        self.assertIsNone(wddm.pick_adl_adapter([self.XT, twin], name=self.XT["name"], device_id=0x73BF, twins=2))
        self.assertIsNone(wddm.pick_adl_adapter([self.XT, twin], name=self.XT["name"], device_id=0x73BF))

    def test_name_is_the_fallback_when_adl_has_no_pnp_id(self) -> None:
        bare = [{"name": "AMD Radeon RX 6800 XT", "index": 2, "pnp": ""}]
        self.assertEqual(wddm.pick_adl_adapter(bare, name="amd radeon rx 6800 xt", device_id=0x73BF), 2)
        self.assertIsNone(wddm.pick_adl_adapter(bare, name="AMD Radeon RX 7900 XT", device_id=0x744C))


class WindowsQueryTests(unittest.TestCase):
    def test_in_process_rows_win_and_powershell_is_only_the_fallback(self) -> None:
        rows = [
            {"index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd", "util": 96.0, "mem_used": 14000.0,
             "mem_total": 16368.0, "mem_free": 2368.0, "power": 233.0, "power_gfx": 190.0, "temp": 71.0, "source": "windows-wddm"},
            {"index": 1, "name": "AMD Radeon(TM) Graphics", "vendor": "amd", "util": 1.0, "mem_used": 200.0,
             "mem_total": 512.0, "mem_free": 312.0, "power": 150.0, "power_gfx": 9.0, "temp": 50.0, "source": "windows-wddm"},
            {"index": 2, "name": "Parsec Virtual Display Adapter", "vendor": "unknown", "util": 0.0, "mem_used": 0.0,
             "mem_total": 0.0, "mem_free": 0.0, "source": "windows-wddm"},
        ]
        with mock.patch.object(wddm, "sample", return_value=[dict(r) for r in rows]), \
                mock.patch.object(hardware, "_query_windows_powershell") as powershell:
            out = hardware._query_windows()
        powershell.assert_not_called()
        self.assertEqual([r["name"] for r in out], ["AMD Radeon RX 6800 XT", "AMD Radeon(TM) Graphics"])
        self.assertEqual(out[0]["power"], 233.0)  # discrete card: whole-ASIC power
        self.assertEqual(out[1]["power"], 9.0)    # APU: graphics rail, not the SoC package
        self.assertNotIn("power_gfx", out[0])

        with mock.patch.object(wddm, "sample", side_effect=OSError("no counters")), \
                mock.patch.object(hardware, "_query_windows_powershell", return_value=[{"name": "fallback"}]) as powershell:
            self.assertEqual(hardware._query_windows(), [{"name": "fallback"}])
        powershell.assert_called_once()

    def test_a_row_without_memory_usage_falls_back_instead_of_reading_as_zero_free(self) -> None:
        partial = [{"index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd", "util": None, "mem_used": None,
                    "mem_total": 16368.0, "mem_free": None, "source": "windows-wddm"}]
        full = [{"index": 0, "name": "AMD Radeon RX 6800 XT", "mem_total": 16368.0, "mem_free": 14500.0}]
        with mock.patch.object(wddm, "sample", return_value=partial), \
                mock.patch.object(hardware, "_query_windows_powershell", return_value=full) as powershell:
            self.assertEqual(hardware._query_windows(), full)
        powershell.assert_called_once()

    def test_an_adapter_without_dedicated_memory_does_not_force_the_fallback(self) -> None:
        rows = [
            {"index": 0, "name": "AMD Radeon RX 6800 XT", "mem_used": 1800.0, "mem_total": 16368.0, "mem_free": 14568.0},
            {"index": 1, "name": "Some UMA Graphics", "mem_used": None, "mem_total": None, "mem_free": None},
        ]
        with mock.patch.object(wddm, "sample", return_value=[dict(r) for r in rows]), \
                mock.patch.object(hardware, "_query_windows_powershell") as powershell:
            self.assertEqual(len(hardware._query_windows()), 2)
        powershell.assert_not_called()


class StrataIngestHardeningTests(unittest.TestCase):
    def test_text_in_numeric_engine_fields_does_not_raise(self) -> None:
        tracker = metrics.Tracker()
        tracker.ingest_strata("", json_metrics={
            "engine": {"spec": "mtp", "max_context": "262144", "parallel": "auto", "expert_slots": None},
            "live": {"running": "1", "state": "generating", "tok_s": "55.5", "queued": "x"},
            "totals": {"requests": "2", "output_tokens": 300, "prompt_ms": "n/a"},
            "requests": [{"id": "a", "prompt_tokens": "100", "reused": None, "output_tokens": 200, "prompt_ms": "bad",
                          "first_engine_token_s": 0.42, "duration_s": 4.4, "finish": "length", "slot": "0"}],
        })
        snap = tracker.snapshot()
        self.assertEqual(snap["engine_info"]["mtp_max"], 0)
        self.assertEqual(snap["live"]["kv_capacity"], 262_144)
        self.assertEqual(snap["live"]["gen_tps"], 55.5)
        request = snap["requests"][-1]
        self.assertEqual(request["ttft_s"], 0.42)          # Strata names it first_engine_token_s
        self.assertEqual(request["gen_tps"], 50.0)          # wall clock after the first token: 199 tokens / 3.98 s
        self.assertEqual(snap["totals"]["avg_gen_tps"], 50.0)
        # two requests counted, one described: the other one's finish reason is unknown, not "stop"
        self.assertEqual(snap["totals"]["finish_reasons"], {"length": 1})

    def test_decode_rate_needs_a_timer_or_a_ttft(self) -> None:
        tracker = metrics.Tracker()
        tracker.ingest_strata("", json_metrics={
            "totals": {"requests": 1, "output_tokens": 200},
            "requests": [{"id": "a", "prompt_tokens": 9000, "output_tokens": 200, "duration_s": 30.0, "finish": "stop"}],
        })
        request = tracker.snapshot()["requests"][-1]
        self.assertIsNone(request["gen_tps"])  # 30 s include the prefill: 200 / 30 would understate decode

    def test_finish_reasons_restart_with_the_engine(self) -> None:
        tracker = metrics.Tracker()
        first = {"totals": {"requests": 2, "output_tokens": 500},
                 "requests": [{"id": "a", "output_tokens": 250, "finish": "length"}, {"id": "b", "output_tokens": 250, "finish": "stop"}]}
        tracker.ingest_strata("", json_metrics=first)
        self.assertEqual(tracker.snapshot()["totals"]["finish_reasons"], {"length": 1, "stop": 1})
        restarted = {"totals": {"requests": 1, "output_tokens": 40}, "requests": [{"id": "c", "output_tokens": 40, "finish": "stop"}]}
        tracker.ingest_strata("", json_metrics=restarted)
        self.assertEqual(tracker.snapshot()["totals"]["finish_reasons"], {"stop": 1})

    def test_text_in_engine_hardware_fields_is_skipped_field_by_field(self) -> None:
        tracker = metrics.Tracker()
        tracker.ingest_strata("", json_metrics={
            "live": {"state": "generating", "tok_s": 61},
            "hardware": {"gpu_util": 97, "gpu_mem_used": "N/A", "gpu_mem_total": 17163091968, "gpu_temp": "hot",
                         "gpu_power": 231.5, "cpu": "n/a", "ram_total": "?", "disk_read_mb": None},
        })
        snap = tracker.snapshot()
        self.assertEqual(snap["live"]["gen_tps"], 61.0)  # the engine sample survives
        gpu = snap["hardware_ext"]["gpu"]
        self.assertEqual((gpu["util"], gpu["power"], gpu["mem_total_mib"]), (97, 231.5, 16368.0))
        self.assertNotIn("temp", gpu)
        self.assertNotIn("mem_used_mib", gpu)

    def test_slots_join_capacity_with_live_state(self) -> None:
        merged = metrics.merge_strata_slots(
            [{"id": 0, "n_ctx": 262_144, "n_prompt_tokens": 100, "is_processing": False},
             {"id": 1, "n_ctx": 262_144, "n_prompt_tokens": 0, "is_processing": False}],
            [{"slot": 0, "state": "decoding", "generated": 12, "tok_s": 55.5, "prompt_read": None},
             {"slot": 1, "state": "idle", "held_tokens": 4_000}],
        )
        self.assertEqual(merged[0]["n_ctx"], 262_144)
        self.assertEqual(merged[0]["state"], "decoding")
        self.assertNotIn("prompt_read", merged[0])
        self.assertEqual(metrics.merge_strata_slots(None, [{"slot": 0}]), [{"slot": 0}])
        self.assertEqual(metrics.merge_strata_slots([{"id": 0}], None), [{"id": 0}])

        tracker = metrics.Tracker()
        tracker.ingest_strata("", merged, json_metrics={"engine": {"max_context": 524_288}, "live": {"state": "generating"}})
        seqs = tracker.snapshot()["seqs"]
        self.assertEqual((seqs[0]["state"], seqs[0]["out"], seqs[0]["tok_s"], seqs[0]["n_ctx"]), ("running", 12, 55.5, 262_144))
        self.assertEqual((seqs[1]["state"], seqs[1]["ctx_used"]), ("warm", 4_000))

    def test_safe_number_helpers(self) -> None:
        self.assertEqual(metrics.to_int("mtp"), 0)
        self.assertEqual(metrics.to_int("12.7"), 12)
        self.assertEqual(metrics.to_int(None, 3), 3)
        self.assertEqual(metrics.to_float("nan", 1.5), 1.5)
        self.assertEqual(metrics.to_float("2.5"), 2.5)


class PollerResilienceTests(unittest.TestCase):
    GPU = {"name": "AMD Radeon RX 6800 XT", "util": 96.0, "temp": 71.0, "power": 233.0, "mem_used": 14000.0, "mem_total": 16368.0}

    def _station(self, engine_state: str, poll_engine) -> types.SimpleNamespace:
        station = types.SimpleNamespace(
            supervisor=types.SimpleNamespace(poll_adopted=lambda: None, snapshot=lambda: {"state": engine_state, "engine": "strata"}),
            gpu_monitor=types.SimpleNamespace(latest=self.GPU, host={"ram_total_gib": 31.9, "ram_avail_gib": 5.6, "cpu_cores": 24}),
            tracker=metrics.Tracker(),
        )
        station._poll_engine = poll_engine
        station._vram_guard_tick = lambda snap: None
        return station

    def test_hardware_history_survives_a_failing_engine_sample(self) -> None:
        def boom(snap, gpu, host):
            raise ValueError("invalid literal for int() with base 10: 'mtp'")

        station = self._station("running", boom)
        with self.assertRaises(ValueError):
            app.Station._poll_metrics_once(station)
        history = station.tracker.snapshot()["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual((history[0]["util"], history[0]["temp"], history[0]["power"]), (96.0, 71.0, 233.0))
        self.assertTrue(history[0]["hardware_only"])
        self.assertGreaterEqual(station.tracker.snapshot()["sampled_at"] + 0.1, history[0]["t"])

    def test_hardware_tick_fills_in_when_the_engine_returns_nothing(self) -> None:
        station = self._station("running", lambda snap, gpu, host: None)
        app.Station._poll_metrics_once(station)
        app.Station._poll_metrics_once(station)
        self.assertEqual(len(station.tracker.snapshot()["history"]), 2)

    def test_engine_sample_is_not_doubled_by_a_hardware_tick(self) -> None:
        def ingest(snap, gpu, host):
            station.tracker.ingest_strata("", json_metrics={"live": {"state": "generating", "tok_s": 60}}, gpu=gpu, host=host)

        station = self._station("running", ingest)
        app.Station._poll_metrics_once(station)
        history = station.tracker.snapshot()["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["gen"], 60.0)
        self.assertFalse(history[0].get("hardware_only"))

    def test_host_only_sample_still_reaches_the_history(self) -> None:
        station = self._station("stopped", lambda snap, gpu, host: None)
        station.gpu_monitor.latest = None
        app.Station._poll_metrics_once(station)
        self.assertEqual(len(station.tracker.snapshot()["history"]), 1)

    def test_hardware_tick_survives_a_failing_supervisor(self) -> None:
        station = self._station("running", lambda snap, gpu, host: None)
        station.supervisor.poll_adopted = mock.Mock(side_effect=OSError("process gone"))
        with self.assertRaises(OSError):
            app.Station._poll_metrics_once(station)
        self.assertEqual(len(station.tracker.snapshot()["history"]), 1)

    def test_loop_keeps_running_after_an_exception(self) -> None:
        calls = []
        stop = mock.Mock()
        stop.is_set.side_effect = [False, False, False, True]
        stop.wait.return_value = None

        def once():
            calls.append(1)
            if len(calls) == 1:
                raise ValueError("bad sample")

        station = types.SimpleNamespace(
            _stop=stop, config=types.SimpleNamespace(mock=False), _poll_metrics_once=once,
            updates=types.SimpleNamespace(maybe_check_periodic=lambda: None),
        )
        with self.assertLogs("ai-station", level="ERROR"):
            app.Station._poll_metrics_loop(station)
        self.assertEqual(len(calls), 3)

    def test_loop_adapts_poll_interval_for_headless_idle_vs_active_ui(self) -> None:
        waits: list[float] = []
        stop = mock.Mock()
        stop.is_set.side_effect = [False, True]
        stop.wait.side_effect = lambda sec: waits.append(sec)

        # Headless idle -> 4.0s minus elapsed tick duration (keeps cadence drift-free)
        st_idle = types.SimpleNamespace(
            _stop=stop, config=types.SimpleNamespace(mock=True), _poll_metrics_once=lambda: None,
            updates=types.SimpleNamespace(maybe_check_periodic=lambda: None),
            last_poll=0.0, tracker=types.SimpleNamespace(activity="idle"),
        )
        with mock.patch("ai_station.app.time.monotonic", side_effect=[100.0, 100.25]):
            app.Station._poll_metrics_loop(st_idle)
        self.assertEqual(len(waits), 1)
        self.assertAlmostEqual(waits[0], 3.75, places=3)

        # Active local dashboard -> 1.0s minus elapsed tick duration
        waits.clear()
        stop.is_set.side_effect = [False, True]
        st_ui = types.SimpleNamespace(
            _stop=stop, config=types.SimpleNamespace(mock=True), _poll_metrics_once=lambda: None,
            updates=types.SimpleNamespace(maybe_check_periodic=lambda: None),
            last_poll=time.time(), tracker=types.SimpleNamespace(activity="idle"),
        )
        with mock.patch("ai_station.app.time.monotonic", side_effect=[200.0, 200.1]):
            app.Station._poll_metrics_loop(st_ui)
        self.assertEqual(len(waits), 1)
        self.assertAlmostEqual(waits[0], 0.9, places=3)

        # Slow tick clamps wait to 0.05s floor instead of sleeping negatively
        waits.clear()
        stop.is_set.side_effect = [False, True]
        with mock.patch("ai_station.app.time.monotonic", side_effect=[300.0, 302.5]):
            app.Station._poll_metrics_loop(st_ui)
        self.assertEqual(len(waits), 1)
        self.assertAlmostEqual(waits[0], 0.05, places=3)

    def test_local_http_pool_retries_stale_keepalive_but_not_timeouts(self) -> None:
        pool = app._LocalHttpPool()

        # Timeout on a reused connection must not retry and double-stall the poller.
        stale_timeout = mock.Mock()
        stale_timeout.sock = mock.Mock()
        stale_timeout.request.side_effect = TimeoutError("timed out")
        pool._conns[("127.0.0.1", 8003)] = stale_timeout
        with mock.patch("ai_station.app.http.client.HTTPConnection") as ctor:
            res = pool.get_text("http://127.0.0.1:8003/metrics", headers={}, timeout=1.5)
        self.assertIsNone(res)
        ctor.assert_not_called()
        stale_timeout.sock.settimeout.assert_called_once_with(1.5)

        # Stale keep-alive disconnect on a reused connection retries once on a fresh socket.
        stale_closed = mock.Mock()
        stale_closed.sock = mock.Mock()
        stale_closed.request.side_effect = ConnectionResetError("peer closed")
        fresh_conn = mock.Mock()
        fresh_resp = mock.Mock(status=200, will_close=False)
        fresh_resp.read.return_value = b'{"ok":true}'
        fresh_conn.getresponse.return_value = fresh_resp
        pool._conns[("127.0.0.1", 8003)] = stale_closed
        with mock.patch("ai_station.app.http.client.HTTPConnection", return_value=fresh_conn) as ctor:
            res = pool.get_text("http://127.0.0.1:8003/metrics", headers={}, timeout=1.5)
        self.assertEqual(res, '{"ok":true}')
        ctor.assert_called_once()

    def test_local_http_pool_serves_other_engines_while_one_hangs(self) -> None:
        pool = app._LocalHttpPool()
        entered, release = threading.Event(), threading.Event()

        def connect(host, port, timeout):
            conn = mock.Mock(sock=None)
            conn.getresponse.return_value = mock.Mock(status=200, will_close=False, read=lambda: str(port).encode())
            if port == 1:
                conn.request.side_effect = lambda *a, **k: (entered.set(), release.wait(30))
            return conn

        with mock.patch("ai_station.app.http.client.HTTPConnection", side_effect=connect):
            hung = threading.Thread(target=pool.get_text, args=("http://127.0.0.1:1/m", {}, 1.5), daemon=True)
            hung.start()
            try:
                self.assertTrue(entered.wait(10))
                # Enough engines to evict idle connections. The busy one has to survive.
                for port in range(2, 40):
                    self.assertEqual(pool.get_text(f"http://127.0.0.1:{port}/m", {}, 1.5), str(port))
                self.assertIn(("127.0.0.1", 1), pool._conns)
                self.assertLessEqual(len(pool._conns), 16)
            finally:
                release.set()
                hung.join(10)

    def test_dashboard_telemetry_gap_and_freshness_tolerate_idle_4s_cadence(self) -> None:
        import re
        html = dashboard_source()
        m_gap = re.search(r"const TELEMETRY_GAP_SECONDS\s*=\s*(\d+)\s*;", html)
        self.assertIsNotNone(m_gap, "TELEMETRY_GAP_SECONDS constant missing from dashboard.html")
        gap_s = int(m_gap.group(1))
        self.assertGreaterEqual(gap_s, 8)
        self.assertIn("p.t - last > TELEMETRY_GAP_SECONDS", html)
        self.assertIn("m.sampled_at - last.t < TELEMETRY_GAP_SECONDS", html)
        self.assertIn("m.sampled_at - latest.t < TELEMETRY_GAP_SECONDS", html)

    def test_basalt_headless_idle_skips_redundant_slots_poll(self) -> None:
        seen_urls: list[str] = []

        def fake_get_text(url: str, api_key: str = "", timeout: float = 1.5, accept: str = "*/*"):
            seen_urls.append(url)
            if "format=prometheus" in url:
                return "basalt_requests_running 0\n"
            if url.endswith("/metrics"):
                return '{"live":{"state":"idle","slots":{"active":0},"queued":0}}'
            return "[]"

        tracker = mock.Mock()
        st = types.SimpleNamespace(
            config=types.SimpleNamespace(local_host="127.0.0.1", api_port=8003, api_key="", idle_unload_minutes=0),
            last_poll=0.0,
            tracker=tracker,
        )
        with mock.patch.object(app, "_http_get_text", side_effect=fake_get_text):
            app.Station._poll_engine(st, {"engine": "basalt"}, None, None)
        self.assertFalse(any(u.endswith("/slots") for u in seen_urls), seen_urls)
        tracker.ingest_basalt.assert_called_once()

        # When dashboard is active, /slots is still polled
        seen_urls.clear()
        st.last_poll = time.time()
        with mock.patch.object(app, "_http_get_text", side_effect=fake_get_text):
            app.Station._poll_engine(st, {"engine": "basalt"}, None, None)
        self.assertTrue(any(u.endswith("/slots") for u in seen_urls), seen_urls)


class VramGuardTests(unittest.TestCase):
    def test_process_memory_sums_one_pid_over_adapters(self) -> None:
        items = [
            ("pid_4120_luid_0x00000000_0x000184D0_phys_0", 1024.0 * 1024 * 1400),
            ("pid_4120_luid_0x00000000_0x00011111_phys_0", 1024.0 * 1024 * 20),
            ("pid_41200_luid_0x00000000_0x000184D0_phys_0", 1024.0 * 1024 * 999),
        ]
        self.assertEqual(wddm.process_memory_mib(items, 4120), 1420.0)
        self.assertEqual(wddm.process_memory_mib(items, 7), 0.0)

    def test_guard_needs_a_sustained_overflow(self) -> None:
        guard = vram_guard.VramGuard()
        for shared in (120.0, 480.0, 1500.0, 300.0, 1300.0, 1300.0, 1300.0):
            self.assertFalse(guard.observe(shared))  # staging buffers and a short spike are not an overflow
        self.assertTrue(guard.observe(1393.0, now=1000.0))
        self.assertFalse(guard.observe(2000.0))  # trips once per engine run
        self.assertEqual(guard.snapshot()["spill_mib"], 1393)
        guard.restart_pending = True
        self.assertFalse(guard.restart_due(True, now=100.0))
        guard.end_run()
        self.assertFalse(guard.tripped)
        self.assertFalse(guard.restart_pending)
        self.assertIsNone(guard.idle_since)
        self.assertTrue(guard.snapshot()["tripped"])  # the event stays visible on the dashboard

    def _station(self, *, flat: bool, activity: str = "idle"):
        config = types.SimpleNamespace(vulkan_flat_vram=flat, save_path=lambda: Path("settings.json"))
        station = types.SimpleNamespace(
            config=config, vram_guard=vram_guard.VramGuard(), active_model_id=IQ3,
            tracker=types.SimpleNamespace(activity=activity), start_model=mock.Mock(return_value=(True, "ok")),
        )
        station._vram_guard_restart = lambda *a, **kw: app.Station._vram_guard_restart(station, *a, **kw)
        return station

    SNAP = {"state": "running", "engine": "llama_qwen4", "pid": 4120, "external": False, "plan": {"runtime_backend": "vulkan"}}

    def _tick(self, station, shared: float, times: int, snap: dict | None = None) -> None:
        with mock.patch.object(wddm, "process_memory", return_value={"dedicated": 11000.0, "shared": shared}):
            for _ in range(times):
                app.Station._vram_guard_tick(station, snap or self.SNAP)

    def test_overflow_switches_to_flat_vram_and_restarts_when_idle(self) -> None:
        station = self._station(flat=False, activity="generating")
        with mock.patch.object(app, "save_settings") as save:
            self._tick(station, 1400.0, vram_guard.SPILL_SAMPLES)
            self.assertTrue(station.config.vulkan_flat_vram)
            save.assert_called_once_with(
                {"vulkan_flat_vram": True, "vram_guard_version": 2},
                path=Path("settings.json"),
            )
            station.start_model.assert_not_called()  # never in the middle of an answer
            station.tracker.activity = "idle"
            with mock.patch.object(app.threading, "Thread") as thread, mock.patch.object(vram_guard.time, "monotonic") as clock:
                clock.return_value = 100.0
                self._tick(station, 1400.0, 1)
                clock.return_value = 100.0 + vram_guard.RESTART_IDLE_S - 1
                self._tick(station, 1400.0, 1)
                thread.assert_not_called()  # an agent's next turn may be milliseconds away
                station.tracker.activity = "generating"
                self._tick(station, 1400.0, 1)
                station.tracker.activity = "idle"
                clock.return_value = 200.0
                self._tick(station, 1400.0, 1)
                thread.assert_not_called()  # the quiet period starts over after every request
                clock.return_value = 200.0 + vram_guard.RESTART_IDLE_S
                self._tick(station, 1400.0, 1)
            thread.assert_called_once()
            thread.call_args.kwargs["target"]()
        station.start_model.assert_called_once_with(IQ3, force_reload=True, select_active=False)
        self.assertIn("flat VRAM mode", station.vram_guard.snapshot()["message"])

    def test_quiet_engine_cuda_and_external_engines_are_left_alone(self) -> None:
        station = self._station(flat=False)
        with mock.patch.object(app, "save_settings") as save:
            self._tick(station, 300.0, 20)
            self._tick(station, 5000.0, 20, dict(self.SNAP, plan={"runtime_backend": "cuda"}))
            self._tick(station, 5000.0, 20, dict(self.SNAP, external=True))
            self._tick(station, 5000.0, 20, dict(self.SNAP, engine="strata"))
        save.assert_not_called()
        self.assertFalse(station.config.vulkan_flat_vram)

    def test_cpu_moe_host_memory_and_unfilled_vram_never_trip_guard(self) -> None:
        # Reproduce RX 6800 XT v1.1.8: 29 CPU layers (~7.8 GiB offload_mib), 7.5 GiB shared, 11.0/16.0 GiB VRAM
        station = self._station(flat=False)
        snap_29 = dict(self.SNAP, plan={"runtime_backend": "vulkan", "offload_mib": 7800.0})
        gpu_not_full = {"mem_used": 11264.0, "mem_total": 16368.0, "mem_budget": 15200.0}
        with mock.patch.object(app, "save_settings") as save, \
                mock.patch.object(wddm, "process_memory", return_value={"dedicated": 9500.0, "shared": 7680.0}):
            for _ in range(10):
                app.Station._vram_guard_tick(station, snap_29, gpu_not_full)
        save.assert_not_called()
        self.assertFalse(station.config.vulkan_flat_vram)

        # Reproduce RX 6800 XT v1.1.7: 8 CPU layers (1976 MiB offload) + staging -> 3.0 GiB shared is NOT a spill
        snap_8 = dict(self.SNAP, plan={"runtime_backend": "vulkan", "offload_mib": 1976.0})
        gpu_tight = {"mem_used": 15667.0, "mem_total": 16368.0, "mem_budget": 15200.0}
        with mock.patch.object(app, "save_settings") as save, \
                mock.patch.object(wddm, "process_memory", return_value={"dedicated": 13500.0, "shared": 3072.0}):
            for _ in range(10):
                app.Station._vram_guard_tick(station, snap_8, gpu_tight)
        save.assert_not_called()
        self.assertFalse(station.config.vulkan_flat_vram)

    def test_load_config_clears_stale_v118_vram_guard_flags(self) -> None:
        import json
        import tempfile
        from ai_station.config import load_config

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "ai-station.json"
            cfg_path.write_text(
                json.dumps({"vulkan_flat_vram": True, "vulkan_vram_cushion_mib": 6144}),
                encoding="utf-8",
            )
            loaded = load_config(str(cfg_path))
            self.assertFalse(loaded.vulkan_flat_vram)
            self.assertEqual(loaded.vulkan_vram_cushion_mib, 0)
            self.assertEqual(loaded.vram_guard_version, 2)
            persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertFalse(persisted["vulkan_flat_vram"])
            self.assertEqual(persisted["vulkan_vram_cushion_mib"], 0)
            self.assertEqual(persisted["vram_guard_version"], 2)

    def test_overflow_in_flat_mode_bumps_session_cushion_then_caps_and_warns(self) -> None:
        # Stage 2: when flat VRAM mode is already on and genuine overflow persists, VramGuard schedules up to
        # MAX_CUSHION_RESTARTS bounded, session-scoped reserve bumps (never persisted to disk) before warning only.
        station = self._station(flat=True, activity="generating")
        with mock.patch.object(app, "save_settings") as save, self.assertLogs("ai-station", level="WARNING"):
            # 1st overflow in flat mode (~920 MiB spill -> +1536 MiB reserve) schedules idle restart without saving
            self._tick(station, 920.0, vram_guard.SPILL_SAMPLES)
            save.assert_not_called()
            self.assertEqual(station.vram_guard.extra_reserve_mib, 1536)
            self.assertEqual(station.vram_guard.cushion_restarts, 1)
            self.assertTrue(station.vram_guard.restart_pending)
            self.assertIn("+1.5 GiB", station.vram_guard.snapshot()["message"])

            station.tracker.activity = "idle"
            with mock.patch.object(app.threading, "Thread") as thread, mock.patch.object(vram_guard.time, "monotonic") as clock:
                clock.return_value = 100.0
                self._tick(station, 920.0, 1)
                clock.return_value = 100.0 + vram_guard.RESTART_IDLE_S
                self._tick(station, 920.0, 1)
            thread.assert_called_once()
            thread.call_args.kwargs["target"]()
            station.start_model.assert_called_once_with(IQ3, force_reload=True, select_active=False)

            # Simulate new engine run (end_run preserves session cushion, clears tripped flag)
            station.vram_guard.end_run()
            station.tracker.activity = "generating"
            self.assertEqual(station.vram_guard.extra_reserve_mib, 1536)

            # 2nd overflow hits hard cap (3072 MiB) -> 2nd and final cushion restart
            self._tick(station, 1200.0, vram_guard.SPILL_SAMPLES)
            save.assert_not_called()
            self.assertEqual(station.vram_guard.extra_reserve_mib, vram_guard.MAX_EXTRA_RESERVE_MIB)
            self.assertEqual(station.vram_guard.cushion_restarts, vram_guard.MAX_CUSHION_RESTARTS)
            self.assertTrue(station.vram_guard.restart_pending)

            # 3rd overflow after cap is exhausted -> warns only, never spirals
            station.vram_guard.end_run()
            self._tick(station, 1400.0, vram_guard.SPILL_SAMPLES + 2)
            save.assert_not_called()
            self.assertFalse(station.vram_guard.restart_pending)
            self.assertIn("lower the context", station.vram_guard.snapshot()["message"])

        # Manual stop / model switch / settings change clears the session cushion back to 0
        station.vram_guard.clear_event()
        self.assertEqual(station.vram_guard.extra_reserve_mib, 0)
        self.assertEqual(station.vram_guard.cushion_restarts, 0)

    def test_vram_guard_never_under_corrects_1_3_gib_spill_and_tracks_growing_peak(self) -> None:
        # Screenshot regression: a 1.3 GiB (1330 MiB) spill must never be clamped down to +1.2 GiB (< spill!)
        guard = vram_guard.VramGuard()
        self.assertEqual(guard.bump_cushion(1330.0), 1792)  # +1.75 GiB clears 1.3 GiB spill + headroom in one restart

        # Growing spill while waiting for idle widens the pending reserve without burning a 2nd restart slot
        station = self._station(flat=True, activity="prefill")
        with mock.patch.object(app, "save_settings") as save, self.assertLogs("ai-station", level="WARNING"):
            self._tick(station, 950.0, vram_guard.SPILL_SAMPLES)
            self.assertEqual(station.vram_guard.extra_reserve_mib, 1536)
            self.assertEqual(station.vram_guard.cushion_restarts, 1)
            self._tick(station, 1650.0, 1)
            self.assertEqual(station.vram_guard.extra_reserve_mib, 2048)
            self.assertEqual(station.vram_guard.cushion_restarts, 1)
            self.assertEqual(station.vram_guard.snapshot()["spill_mib"], 1650)
            self.assertIn("+2.0 GiB", station.vram_guard.snapshot()["message"])
            save.assert_not_called()

    def test_real_spill_detects_adapter_budget_breach_with_desktop_vram(self) -> None:
        # Adapter at 15,250 / 16,368 MiB (budget 15,200) while desktop holds 2,400 MiB -> proc_dedicated is 12,850
        # (< budget - 512) and free is 1,118 (> 1024), yet adapter_used >= budget - 512 so spill MUST be detected.
        spill = vram_guard.real_spill_mib(
            4300.0,
            offload_mib=2480.0,
            dedicated_used_mib=15250.0,
            dedicated_total_mib=16368.0,
            proc_dedicated_mib=12850.0,
            budget_mib=15200.0,
        )
        self.assertAlmostEqual(spill, 4300.0 - (2480.0 + vram_guard.HYBRID_STAGING_MIB), places=1)

    def test_stop_during_pending_overflow_preserves_cushion_and_restart_api_applies_it(self) -> None:
        import json
        import tempfile
        import threading
        import urllib.request

        with tempfile.TemporaryDirectory() as td:
            cfg = Config(mock=True, gpu_match="6800 XT", station_port=0, open_window=False, scan_dirs=[], config_path=str(Path(td) / "ai-station.json"))
            station = app.Station(cfg)
            station.active_model_id = IQ3
            station.vram_guard.observe(1330.0)
            for _ in range(vram_guard.SPILL_SAMPLES - 1):
                station.vram_guard.observe(1330.0)
            station.vram_guard.bump_cushion(1330.0)
            station.vram_guard.restart_pending = True

            # Stopping an overflowing run keeps the cushion armed for the next Start instead of wiping it to 0
            station.stop_model()
            self.assertEqual(station.vram_guard.extra_reserve_mib, 1792)
            self.assertFalse(station.vram_guard.restart_pending)
            self.assertIn("+1.8 GiB", station.vram_guard.snapshot()["message"])

            # A second (non-pending) manual stop resets the cushion back to 0
            station.stop_model()
            self.assertEqual(station.vram_guard.extra_reserve_mib, 0)

            # POST /api/restart while restart_pending is True clears restart_pending and restarts with the cushion
            station.vram_guard.event = {"at": 1.0, "spill_mib": 1330, "action": ""}
            station.vram_guard.bump_cushion(1330.0)
            station.vram_guard.restart_pending = True
            station.start_model = mock.Mock(return_value=(True, "Starting"))
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/api/restart", data=b"{}", method="POST")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["ok"])
                station.start_model.assert_called_once_with(IQ3, auto_download=False)
                self.assertFalse(station.vram_guard.restart_pending)
                self.assertEqual(station.vram_guard.extra_reserve_mib, 1792)
                self.assertIn("restarted", station.vram_guard.snapshot()["message"])
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_wddm_invalidate_adapters_and_post_stop_reclaim_wait(self) -> None:
        sampler = wddm.WddmSampler()
        with mock.patch.object(wddm, "enumerate_adapters", return_value=[{"name": "RX 6800 XT", "mem_budget": 15200.0}]) as enum_fn, \
                mock.patch.object(wddm, "registry_adapter_info", return_value={}) as reg_fn:
            sampler._refresh_adapters(100.0)
            self.assertEqual(enum_fn.call_count, 1)
            self.assertEqual(reg_fn.call_count, 1)
            sampler._refresh_adapters(102.0)  # within 5s cache -> no re-query
            self.assertEqual(enum_fn.call_count, 1)
            sampler.invalidate_adapters()
            sampler._refresh_adapters(102.5)  # invalidated -> re-queries DXGI budget immediately, keeps 30s registry cache
            self.assertEqual(enum_fn.call_count, 2)
            self.assertEqual(reg_fn.call_count, 1)

        # Post-stop VRAM reclaim waits for mem_free to recover before re-planning
        readings = [6000.0, 11200.0, 13900.0]
        idx = {"i": 0}
        card_state = {"index": 0, "name": "AMD Radeon RX 6800 XT", "mem_free": 6000.0}

        def fake_discover(timeout: float = 3.0) -> None:
            card_state["mem_free"] = readings[min(idx["i"], len(readings) - 1)]
            idx["i"] += 1

        st = types.SimpleNamespace(
            gpu_monitor=types.SimpleNamespace(discover_now=fake_discover),
            current_card=lambda: dict(card_state),
        )
        with mock.patch.object(app.time, "sleep"):
            app.Station._refresh_gpu_after_stop(st, {hardware.gpu_key(card_state): 14000.0}, card_state)
        self.assertEqual(idx["i"], 3)
        self.assertEqual(card_state["mem_free"], 13900.0)

    def test_extra_vram_reserve_moves_extra_iq3_layers_off_rx6800xt(self) -> None:
        # Reproduce RX 6800 XT 16 GB running IQ3_XXS with 15.3 GiB free and 15.2 GiB DXGI process budget:
        card = {
            "index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
            "mem_total": 16368.0, "mem_free": 15.3 * 1024.0, "mem_budget": 15200.0,
        }
        base = qwen4.plan_ista(Config(), IQ3, card, host_ram_gib=31.9, avail_ram_gib=20.0, plat="windows")
        cushioned = qwen4.plan_ista(
            Config(), IQ3, card, host_ram_gib=31.9, avail_ram_gib=20.0, plat="windows",
            extra_vram_reserve_mib=1280,
        )
        self.assertTrue(base["ok"])
        self.assertTrue(cushioned["ok"])
        self.assertEqual(cushioned["extra_vram_reserve_mib"], 1280)
        self.assertGreater(cushioned["cpu_layers"], base["cpu_layers"])
        peak = qwen4.ista_vulkan_peak_mib(IQ3, cushioned["context"], cpu_layers=cushioned["cpu_layers"], dflash2=True)
        self.assertLessEqual(peak, 15200.0 - qwen4.ISTA_VK_BUDGET_MARGIN_MIB - 1280.0 + 32.0)
        self.assertTrue(any("VRAM guard cushion" in n for n in cushioned["notes"]))

    def test_vram_guard_works_in_transparent_pool_with_concurrent_worker_and_syncs_reserve(self) -> None:
        vk_snap = {
            "state": "running", "engine": "llama_qwen4", "model_id": IQ3,
            "pid": 4120, "external": False, "plan": {"runtime_backend": "vulkan"},
        }
        basalt_snap = {
            "state": "running", "engine": "basalt", "model_id": "qwen4-basalt",
            "pid": 5100, "external": False, "plan": {"runtime_backend": "cuda"},
        }
        vk_slot = types.SimpleNamespace(
            worker=types.SimpleNamespace(state="running", snapshot=lambda: dict(vk_snap), config=Config()),
            tracker=types.SimpleNamespace(activity="generating", history_seq=1, record_hardware_tick=lambda **_kw: None),
            poll=None,
        )
        basalt_slot = types.SimpleNamespace(
            worker=types.SimpleNamespace(state="running", snapshot=lambda: dict(basalt_snap), config=Config()),
            tracker=types.SimpleNamespace(activity="idle", history_seq=1, record_hardware_tick=lambda **_kw: None),
            poll=None,
        )
        reserve_calls: list[tuple[str, int]] = []
        pool = types.SimpleNamespace(
            automatic=True,
            changed=threading.Condition(),
            live={IQ3: vk_slot, "qwen4-basalt": basalt_slot},
            routes={IQ3: types.SimpleNamespace(model=IQ3), "qwen4-basalt": types.SimpleNamespace(model="qwen4-basalt")},
            router=types.SimpleNamespace(update_devices=lambda *_a, **_kw: None),
            poll_targets=lambda: [(1, basalt_slot), (0, vk_slot)],
            set_extra_vram_reserve=lambda mid, mib: reserve_calls.append((mid, mib)),
            extra_vram_reserve_mib=0,
        )
        gpu_vk = {"index": 0, "vendor": "amd", "name": "AMD Radeon RX 6800 XT", "mem_used": 15600.0, "mem_total": 16368.0}
        gpu_nv = {"index": 1, "vendor": "nvidia", "name": "NVIDIA RTX 5090", "mem_used": 20000.0, "mem_total": 32768.0}

        station = types.SimpleNamespace(
            config=types.SimpleNamespace(vulkan_flat_vram=True, save_path=lambda: Path("settings.json")),
            vram_guard=vram_guard.VramGuard(),
            active_model_id="qwen4-basalt",  # Different active_model_id; pool worker model_id must be targeted!
            _stop=threading.Event(),
            _lifecycle_lock=threading.RLock(),
            supervisor=types.SimpleNamespace(
                state="stopped", poll_adopted=lambda: None,
                snapshot=lambda: {"state": "stopped", "engine": "", "plan": {}},
            ),
            desktop_pool=types.SimpleNamespace(pool=pool),
            gpu_monitor=types.SimpleNamespace(latest=gpu_nv, all_gpus=[gpu_vk, gpu_nv], host={}),
            optimizer=types.SimpleNamespace(check_idle=lambda _p: None),
            # Unused single-model tracker is "idle" while Vulkan worker is "generating" (must check worker!).
            tracker=types.SimpleNamespace(activity="idle", history_seq=1, record_hardware_tick=lambda **_kw: None),
            start_model=mock.Mock(return_value=(True, "Starting")),
        )
        station._poll_engine = lambda *_a, **_kw: None
        station._vram_guard_tick = lambda *a, **kw: app.Station._vram_guard_tick(station, *a, **kw)
        station._vram_guard_restart = lambda *a, **kw: app.Station._vram_guard_restart(station, *a, **kw)

        with mock.patch.object(wddm, "process_memory", return_value={"dedicated": 14500.0, "shared": 1330.0}), \
                mock.patch.object(app.threading, "Thread") as thread_cls, \
                mock.patch.object(vram_guard.time, "monotonic") as clock, \
                self.assertLogs("ai-station", level="WARNING"):
            # Let pool-telemetry threads run normally while intercepting only vram-guard-restart thread.
            real_thread = threading.Thread
            restart_targets: list = []

            def thread_factory(*args, **kwargs):
                if kwargs.get("name") == "vram-guard-restart":
                    restart_targets.append(kwargs["target"])
                    return mock.Mock()
                return real_thread(*args, **kwargs)

            thread_cls.side_effect = thread_factory
            clock.return_value = 100.0
            for _ in range(vram_guard.SPILL_SAMPLES):
                app.Station._poll_metrics_once(station)
            # Stopped single-model supervisor and Basalt worker must NOT wipe streak!
            self.assertTrue(station.vram_guard.tripped)
            self.assertTrue(station.vram_guard.restart_pending)
            self.assertEqual(station.vram_guard.extra_reserve_mib, 1792)
            self.assertEqual(pool.extra_vram_reserve_mib, 0)
            self.assertEqual(reserve_calls[-1], (IQ3, 1792))
            self.assertEqual(restart_targets, [])

            # Even though single-model tracker is "idle", Vulkan worker is still "generating" -> no restart!
            clock.return_value = 200.0
            app.Station._poll_metrics_once(station)
            self.assertEqual(restart_targets, [])

            # Now Vulkan worker becomes idle while single-model tracker is busy -> restart triggers after idle window!
            station.tracker.activity = "generating"
            vk_slot.tracker.activity = "idle"
            clock.return_value = 300.0
            app.Station._poll_metrics_once(station)
            self.assertEqual(restart_targets, [])
            clock.return_value = 300.0 + vram_guard.RESTART_IDLE_S
            app.Station._poll_metrics_once(station)
            self.assertEqual(len(restart_targets), 1)
            restart_targets[0]()
            station.start_model.assert_called_once_with(IQ3, force_reload=True, select_active=False)

            # Late restart callback after Stop/Unload clears event or removes live worker must NOT resurrect it.
            station.start_model.reset_mock()
            ev = station.vram_guard.event
            station.vram_guard.clear_event()
            app.Station._vram_guard_restart(station, IQ3, ev)
            station.start_model.assert_not_called()

            station.vram_guard.event = ev
            pool.live.pop(IQ3, None)
            app.Station._vram_guard_restart(station, IQ3, ev)
            station.start_model.assert_not_called()

    def test_vram_guard_pool_reserve_scoping_restart_preservation_and_clear_on_switch_or_gpu_change(self) -> None:
        import json
        import tempfile
        import threading
        import urllib.request
        from ai_station import model_pool

        with tempfile.TemporaryDirectory() as td:
            cfg = Config(
                mock=False,
                open_window=False,
                scan_dirs=[],
                station_port=0,
                api_port=8003,
                config_path=str(Path(td) / "ai-station.json"),
                storage_dir=td,
            )
            station = app.Station(cfg)
            self.addCleanup(station.shutdown)
            gpu_vk = {
                "index": 0, "vendor": "amd", "name": "AMD Radeon RX 6800 XT",
                "mem_total": 16368.0, "mem_used": 1024.0, "mem_free": 15344.0,
            }
            gpu_nv = {
                "index": 1, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 5090",
                "mem_total": 32768.0, "mem_used": 1024.0, "mem_free": 31744.0,
            }
            station.gpu_monitor.all_gpus = [gpu_vk, gpu_nv]
            station.gpu_monitor.latest = gpu_nv

            routes = {
                IQ3: model_pool.Route(IQ3, ()),
                "qwen4-basalt": model_pool.Route("qwen4-basalt", ()),
                "gemma4-12b-q8-16g": model_pool.Route("gemma4-12b-q8-16g", ()),
            }
            with mock.patch.object(model_pool, "pool_cards", return_value={0: gpu_vk, 1: gpu_nv}), \
                    mock.patch.object(model_pool, "installed_routes", return_value=dict(routes)):
                pool = model_pool.Pool(cfg, {"automatic": True}, Path(td), allow_empty=True, preserve_extras=True)
            self.addCleanup(pool.close)
            station.desktop_pool.pool = pool

            # (a) Vulkan cushion must NOT leak globally to unrelated models in the pool.
            app._sync_pool_vram_reserve(pool, IQ3, 1792)
            self.assertEqual(pool.extra_vram_reserve_mib, 0)
            self.assertEqual(pool._extra_reserve_for(pool.routes[IQ3]), 1792)
            self.assertEqual(pool._extra_reserve_for(pool.routes["qwen4-basalt"]), 0)
            self.assertEqual(pool._extra_reserve_for(pool.routes["gemma4-12b-q8-16g"]), 0)

            # (b) _vram_guard_restart when active_model_id != target_mid preserves cushion, event, and active_model_id.
            station.active_model_id = "qwen4-basalt"
            ev = {"at": 1.0, "spill_mib": 1330, "action": ""}
            station.vram_guard.event = ev
            station.vram_guard.extra_reserve_mib = 1792
            vk_slot = types.SimpleNamespace(
                worker=types.SimpleNamespace(state="running", stop=lambda: (True, "")),
                gpus=(0,),
            )
            with pool.changed:
                pool.live[IQ3] = vk_slot

            observed_at_start: list[tuple[str, int, int, bool]] = []
            done_ev = threading.Event()
            done_ev.set()

            def fake_start_async(mid, *, preferred_gpus=None, force_reload=False):
                del preferred_gpus
                observed_at_start.append((
                    mid,
                    pool._extra_reserve_for(pool.routes[IQ3]),
                    pool._extra_reserve_for(pool.routes["qwen4-basalt"]),
                    force_reload,
                ))
                return "loading", done_ev, []

            with mock.patch.object(pool, "start_async", side_effect=fake_start_async), \
                    mock.patch.object(station.setup, "check", return_value={"state": "done"}):
                station._vram_guard_restart(IQ3, ev)

            self.assertEqual(observed_at_start, [(IQ3, 1792, 0, True)])
            self.assertEqual(station.active_model_id, "qwen4-basalt")
            self.assertIs(station.vram_guard.event, ev)
            self.assertEqual(station.vram_guard.extra_reserve_mib, 1792)
            # Cushion stays armed in the pool after _vram_guard_restart returns so async pool-load plans with it.
            self.assertEqual(pool._extra_reserve_for(pool.routes[IQ3]), 1792)
            self.assertEqual(pool._extra_reserve_for(pool.routes["qwen4-basalt"]), 0)

            # (c1) Switching active model clears the OLD model's cushion and never leaks it onto the new model.
            station.active_model_id = IQ3
            observed_at_start.clear()
            with mock.patch.object(pool, "start_async", side_effect=fake_start_async), \
                    mock.patch.object(station.setup, "check", return_value={"state": "done"}):
                ok, msg = station.switch_model("qwen4-basalt", auto_download=False, persist=False, async_start=True)
            self.assertTrue(ok, msg)
            self.assertEqual(station.active_model_id, "qwen4-basalt")
            self.assertEqual(station.vram_guard.extra_reserve_mib, 0)
            self.assertEqual(pool._extra_reserve_for(pool.routes[IQ3]), 0)
            self.assertEqual(pool._extra_reserve_for(pool.routes["qwen4-basalt"]), 0)
            self.assertEqual(observed_at_start[-1][2], 0)

            # _select_switch_model clears prev_mid (not mid).
            app._sync_pool_vram_reserve(pool, IQ3, 1536)
            station.active_model_id = IQ3
            station._select_switch_model("qwen4-basalt", persist=False)
            self.assertEqual(pool._extra_reserve_for(pool.routes[IQ3]), 0)

            # (c2) Changing gpu_match via /api/settings clears ALL pool cushions (including non-active models).
            app._sync_pool_vram_reserve(pool, IQ3, 1536)
            app._sync_pool_vram_reserve(pool, "gemma4-12b-q8-16g", 1024)
            pool.extra_vram_reserve_mib = 512
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/settings",
                    data=json.dumps({"gpu_match": "6800 XT", "restart": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertEqual(pool._extra_reserve_for(pool.routes[IQ3]), 0)
                self.assertEqual(pool._extra_reserve_for(pool.routes["gemma4-12b-q8-16g"]), 0)
                self.assertEqual(pool.extra_vram_reserve_mib, 0)
            finally:
                httpd.shutdown()
                httpd.server_close()

            # switch_gpu() also clears all pool cushions.
            app._sync_pool_vram_reserve(pool, IQ3, 1280)
            station.switch_gpu("5090")
            self.assertEqual(pool._extra_reserve_for(pool.routes[IQ3]), 0)

            with pool.changed:
                pool.live.clear()


class DashboardLayoutAndSpecTests(unittest.TestCase):
    def test_trim_per_pos_keeps_up_to_64_positions_and_caps_runaway(self) -> None:
        raw = {i: 10.0 for i in range(80)}
        trimmed = metrics._trim_per_pos(raw, 100.0)
        self.assertEqual(len(trimmed), 64)
        self.assertEqual(trimmed[0], 10.0)

    def test_trim_per_pos_drops_trailing_zero_percent_noise(self) -> None:
        # Both 0.02% (0%) and 0.06% (<1%) trailing single-hit noise are trimmed; real >=1% stays.
        raw = {0: 2260.0, 1: 1153.0, 36: 2.0, 40: 1.0}
        trimmed = metrics._trim_per_pos(raw, 4612.0)
        self.assertEqual(trimmed, [49.0, 25.0])

    def test_idle_igpu_without_pdh_dedicated_instance_does_not_discard_discrete_radeon(self) -> None:
        rows = [
            {
                "index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
                "util": 88.0, "mem_used": 14000.0, "mem_total": 16368.0, "mem_free": 2368.0,
                "mem_budget": 14800.0, "power": 235.0, "temp": 68.0, "sm_clock": 2300,
                "source": "windows-wddm",
            },
            {
                "index": 1, "name": "AMD Radeon(TM) Graphics", "vendor": "amd",
                "util": 0.0, "mem_used": None, "mem_total": 512.0, "mem_free": None,
                "source": "windows-wddm",
            },
        ]
        with mock.patch.object(wddm, "sample", return_value=[dict(r) for r in rows]), \
                mock.patch.object(hardware, "_query_windows_powershell") as powershell:
            out = hardware._query_windows()
        powershell.assert_not_called()
        self.assertEqual(out[0]["power"], 235.0)
        self.assertEqual(out[0]["temp"], 68.0)
        self.assertEqual(out[0]["mem_budget"], 14800.0)
        self.assertEqual(out[1]["mem_used"], 0.0)
        self.assertEqual(out[1]["mem_free"], 512.0)

    def test_card_listed_several_times_by_windows_counts_once(self) -> None:
        def adapter(luid, **extra):
            return {"name": "AMD Radeon RX 6800 XT", "vendor_id": wddm.VENDOR_AMD, "device_id": 0x73BF, "mem_total": 16368,
                    "mem_budget": 15200.0, "display_active": False, "luid": (0, luid), **extra}

        igpu = adapter(9, name="AMD Radeon(TM) Graphics", device_id=0x13C0, mem_total=512)
        listed = [adapter(1), adapter(2, display_active=True), adapter(3), igpu]
        pci = {1: (11, 0, 0), 2: (11, 0, 0), 3: (12, 0, 0), 9: (122, 0, 0)}
        counters = {"util_ready": {"ok": 1.0}, "util": {wddm.luid_key(0, 2): 70.0}, "shared": {},
                    "dedicated": {wddm.luid_key(0, 1): 0.0, wddm.luid_key(0, 2): 5000.0, wddm.luid_key(0, 3): 100.0}}

        def sample(addresses):
            sampler = wddm.WddmSampler()
            sampler._pdh = mock.Mock(sample=mock.Mock(return_value=counters))
            sampler._kmt = mock.Mock(address=mock.Mock(side_effect=lambda luid: addresses.get(luid[1])),
                                     read=mock.Mock(return_value={}))
            with mock.patch.object(wddm, "IS_WINDOWS", True), \
                    mock.patch.object(wddm, "enumerate_adapters", return_value=[dict(a) for a in listed]), \
                    mock.patch.object(wddm, "registry_adapter_info", return_value={}), \
                    mock.patch.object(sampler, "_adl_read", return_value={}):
                return sampler.sample(), sampler._kmt.address

        rows, address = sample(pci)
        # The second card of the same model stays, and the memory use comes from whichever entry reports it.
        self.assertEqual([(r["name"], r["mem_used"], r["util"], r["display_active"]) for r in rows], [
            ("AMD Radeon RX 6800 XT", 5000.0, 70.0, True), ("AMD Radeon RX 6800 XT", 100.0, 0.0, False),
            ("AMD Radeon(TM) Graphics", None, 0.0, False)])
        self.assertNotIn(mock.call((0, 9)), address.call_args_list)
        self.assertEqual(len(sample({})[0]), 4)  # Without an address nothing is dropped.

    def test_iq2s_balanced_avoids_cpu_layer_cliff_at_14_gib_free(self) -> None:
        plan = _plan(IQ2, _radeon(14.0))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["context"], 131_072)
        self.assertLessEqual(plan["cpu_layers"], 8)

    def test_build_command_pins_spec_draft_device_on_vulkan(self) -> None:
        plan = _plan(IQ2, _radeon(14.2))
        cfg = Config()
        with mock.patch.object(qwen4.llamacpp_engine, "resolve_ggml_device", return_value="Vulkan1"):
            args, _ = qwen4.build_command(
                cfg, IQ2, Path("llama-server.exe"), Path("models"),
                plan=plan, card=_radeon(14.2), backend="vulkan",
                file_paths={qwen4.ISTA_DFLASH2_Q4: Path("models") / qwen4.ISTA_DFLASH2_Q4},
            )
        self.assertIn("--device", args)
        self.assertEqual(args[args.index("--device") + 1], "Vulkan1")
        self.assertIn("--spec-draft-device", args)
        self.assertEqual(args[args.index("--spec-draft-device") + 1], "Vulkan1")

    def test_agents_sync_immediately_on_settings_save_even_when_stopped_or_needs_restart(self) -> None:
        import json
        import os
        import tempfile
        import threading
        import urllib.request
        from ai_station import clients

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            oc_file = root / ".config" / "opencode" / "opencode.json"
            cfg = Config(
                mock=True,
                gpu_match="6800 XT",
                station_port=0,
                api_port=8003,
                open_window=False,
                scan_dirs=[],
                config_path=str(root / "ai-station.json"),
            )
            with mock.patch.dict(os.environ, {"USERPROFILE": str(root), "HOME": str(root), "XDG_CONFIG_HOME": "~/.config"}):
                self.assertEqual(clients.opencode_path(), oc_file)
                station = app.Station(cfg)
                self.assertEqual(station.supervisor.state, "stopped")
                httpd = app.make_http_server(station)
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    # Enable opencode AND change context_size (needs_restart=True) while engine is stopped!
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/settings",
                        data=json.dumps({"agents": ["opencode"], "context_size": 131_072, "restart": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(body["ok"])
                    self.assertTrue(oc_file.is_file())
                    self.assertEqual(body["agent_results"][0]["id"], "opencode")
                    self.assertTrue(body["agent_results"][0]["ok"])

                    # Explicit /api/agents/sync also works on demand
                    req2 = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/agents/sync",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=5) as resp2:
                        body2 = json.loads(resp2.read().decode("utf-8"))
                    self.assertTrue(body2["ok"])
                    self.assertEqual(body2["agents"][0]["status"], "ok")
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_dashboard_prevents_wide_per_pos_chart_from_crushing_slots_panel(self) -> None:
        html = dashboard_source()
        self.assertIn(".grid-2-eq { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);", html)
        self.assertIn(".grid-2 { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);", html)
        self.assertIn("min-width: 0;", html)
        self.assertIn("tail grouped", html)
        self.assertIn("[[8, 16], [16, 32], [32, 64]", html)

    def test_profile_plan_line_labels_dflash2_mtp_and_ngram_accurately(self) -> None:
        from ai_station import autotune

        df = autotune._profile_plan_line("llama_qwen4", {"ok": True, "context": 131_072, "kv_k": "q4_0", "spec_type": "ngram-mod,draft-dflash2", "gpu_expert_pct": 100})
        self.assertIn("DFlash-2", df)
        self.assertNotIn("MTP", df)
        mtp = autotune._profile_plan_line("llama_qwen4", {"ok": True, "context": 262_144, "kv_k": "q8_0", "spec_type": "draft-mtp", "gpu_expert_pct": 100})
        self.assertIn("MTP", mtp)
        ng = autotune._profile_plan_line("llama_qwen4", {"ok": True, "context": 1_048_576, "kv_k": "q4_0", "spec_type": "ngram-mod", "gpu_expert_pct": 10})
        self.assertIn("n-gram", ng)

    def test_iq2s_allrounder_stays_monotonic_down_to_13_2_gib_free(self) -> None:
        prev_cpu = -1
        for free in (14.4, 14.2, 14.0, 13.8, 13.5, 13.2):
            plan = _plan(IQ2, _radeon(free))
            self.assertEqual(plan["context"], 131_072, f"unexpected context jump at {free} GiB")
            self.assertGreaterEqual(plan["cpu_layers"], prev_cpu)
            self.assertLessEqual(plan["cpu_layers"], 10)
            prev_cpu = plan["cpu_layers"]

    def test_dashboard_includes_vram_guard_restart_escape_hatch(self) -> None:
        html = dashboard_source()
        self.assertIn('id="vramGuardBanner"', html)
        self.assertIn('id="btnVramGuardRestart"', html)
        self.assertIn('api("/api/restart"', html)

    def test_vram_guard_banner_clears_when_switching_to_strata(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            cfg = Config(mock=True, gpu_match="6800 XT", scan_dirs=[], config_path=str(Path(td) / "ai-station.json"))
            station = app.Station(cfg)
            station.active_model_id = IQ3
            station.vram_guard.event = {"at": 1.0, "spill_mib": 1843, "action": "The engine was restarted in flat VRAM mode."}
            station.switch_model("qwen4-strata-compact", auto_download=False, persist=False, async_start=False)
            self.assertIsNone(station.vram_guard.event)
            self.assertFalse(station.state_payload()["vram_guard"]["tripped"])
            self.assertEqual(station.state_payload()["vram_guard"]["message"], "")

    def test_opencode_writes_explicit_qwen4_thinking_sampling_options(self) -> None:
        import json
        import tempfile
        from ai_station import catalog, clients

        with tempfile.TemporaryDirectory() as td:
            oc_file = Path(td) / "opencode.json"
            cfg = Config(agents=["opencode"])
            clients.sync_agents(cfg, "qwen4-strata-compact", 131_072, opencode_file=oc_file)
            doc = json.loads(oc_file.read_text(encoding="utf-8"))
            api_id = catalog.model_api_id("qwen4-strata-compact")
            opts = doc["provider"]["ai-station"]["models"][api_id]["options"]
            self.assertEqual(opts["reasoningEffort"], "high")
            self.assertEqual(opts["temperature"], 1.0)
            self.assertEqual(opts["top_p"], 0.95)
            self.assertEqual(opts["top_k"], 20)
            self.assertEqual(opts["min_p"], 0.0)

    def test_dashboard_prefers_strata_backend_over_engine_cuda_alias(self) -> None:
        html = dashboard_source()
        self.assertIn("srv.plan && srv.plan.strata_backend", html)

    def test_adl_pmlog_power_board_and_sensor_limits(self) -> None:
        # RDNA3+ board power + SmartShift limit directly in PMLog
        row = wddm.decode_pmlog({
            wddm.PMLOG_BOARD_POWER: 312,
            wddm.PMLOG_ASIC_POWER: 295,
            wddm.PMLOG_SSDGPU_POWERLIMIT: 340,
        })
        self.assertEqual(row["power"], 312.0)
        self.assertEqual(row["power_limit"], 340.0)

        # Zero board power falls back cleanly to ASIC power (RDNA2 RX 6800 XT)
        rdna2 = wddm.decode_pmlog({
            wddm.PMLOG_BOARD_POWER: 0,
            wddm.PMLOG_ASIC_POWER: 257,
            wddm.PMLOG_SSTOTAL_POWERLIMIT: 0,
        })
        self.assertEqual(rdna2["power"], 257.0)
        self.assertNotIn("power_limit", rdna2)

        # ADL2_Adapter_PMLog_SensorLimits_Get supplies the wattage ceiling for the matching power rail
        lim = wddm.decode_pmlog_limits(
            {
                wddm.PMLOG_BOARD_POWER: (0, 0),
                wddm.PMLOG_ASIC_POWER: (0, 300),
                wddm.PMLOG_GFX_POWER: (0, 260),
            },
            sensors={wddm.PMLOG_ASIC_POWER: 257},
        )
        self.assertEqual(lim, {"power_limit": 300.0, "power_limit_gfx": 260.0})

        # Out-of-range / sentinel limits are ignored instead of poisoning percentages
        self.assertEqual(
            wddm.decode_pmlog_limits({
                wddm.PMLOG_ASIC_POWER: (0, 1000),
                wddm.PMLOG_BOARD_POWER: (0, 65535),
                wddm.PMLOG_GFX_POWER: (50, 20),
            }),
            {},
        )

        # Integrated APU switches both power and power_limit to the GFX rail in _query_wddm
        sample_rows = [
            {
                "index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd",
                "mem_total": 16368.0, "mem_used": 14336.0, "mem_free": 2032.0,
                "power": 257.0, "power_limit": 300.0, "power_gfx": 210.0, "power_limit_gfx": 250.0,
            },
            {
                "index": 1, "name": "AMD Radeon(TM) Graphics", "vendor": "amd",
                "mem_total": 512.0, "mem_used": 100.0, "mem_free": 412.0,
                "power": 120.0, "power_limit": 170.0, "power_gfx": 14.0, "power_limit_gfx": 35.0,
            },
        ]
        with mock.patch.object(wddm, "sample", return_value=[dict(r) for r in sample_rows]):
            out = hardware._query_wddm()
        self.assertEqual((out[0]["power"], out[0]["power_limit"]), (257.0, 300.0))
        self.assertNotIn("power_limit_gfx", out[0])
        self.assertEqual((out[1]["power"], out[1]["power_limit"]), (14.0, 35.0))
        self.assertNotIn("power_limit_gfx", out[1])

    def test_dashboard_plots_power_curve_and_peak_subtitle_without_power_limit(self) -> None:
        html = dashboard_source()
        # Power card falls back to Peak W instead of bare "—" when power draw is live but power_limit is absent
        self.assertIn("Peak ${Math.round(pwrPeak)} W · Limit n/a", html)
        # Chart auto-scales Watt readings into a plotted curve instead of returning null & printing "Power limit unavailable"
        self.assertIn("Math.max(50, Math.ceil(maxPower / 50) * 50)", html)
        self.assertIn("W (/${powerScale} W)", html)
        self.assertNotIn("Power limit unavailable", html)


if __name__ == "__main__":
    unittest.main()
