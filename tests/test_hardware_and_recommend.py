"""Tests for GPU discovery, host RAM detection, and hardware-ideal default recommendations."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from ai_station import autotune, catalog, hardware
from ai_station.config import Config


class HardwareRecommendTests(unittest.TestCase):
    def test_rtx_5090_high_ram_picks_qwen4_basalt(self) -> None:
        card = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30200.0}
        rec = hardware.recommend_for_hardware(card, host_ram_gib=128.0, avail_ram_gib=96.0)
        self.assertEqual(rec["model_id"], "qwen4-basalt")
        self.assertEqual(rec["family_picks"]["qwen4"], "qwen4-basalt")
        self.assertEqual(rec["family_picks"]["qwen38"], "qwen38-gittensor")
        self.assertEqual(rec["family_picks"]["gemma4"], "gemma4-31b-q4xl-32g")
        self.assertEqual(rec["family_picks"]["inkling"], "nvfp4-dflash2-32g")

    def test_rtx_5090_low_ram_picks_qwen38_gittensor(self) -> None:
        card = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30200.0}
        rec = hardware.recommend_for_hardware(card, host_ram_gib=24.0, avail_ram_gib=18.0)
        self.assertEqual(rec["model_id"], "qwen38-gittensor")
        # Low-RAM 5090 picks 100%-VRAM ISTA IQ3_XXS for Qwen4 instead of SSD-streaming Basalt
        self.assertEqual(rec["family_picks"]["qwen4"], "qwen4-ista-iq3xxs")

    def test_32gb_non_blackwell_picks_qwen4(self) -> None:
        card = {"index": 0, "name": "NVIDIA RTX 6000 Ada Generation", "vendor": "nvidia", "mem_total": 32768.0, "mem_free": 31000.0}
        rec = hardware.recommend_for_hardware(card, host_ram_gib=64.0)
        self.assertEqual(rec["model_id"], "qwen4-ista-iq3xxs")
        self.assertEqual(rec["family_picks"]["qwen4"], "qwen4-ista-iq3xxs")
        self.assertIsNone(rec["family_picks"]["qwen38"])
        self.assertEqual(rec["family_picks"]["inkling"], "q4xl-dflash2-32g")
        self.assertEqual(rec["family_picks"]["gemma4"], "gemma4-31b-q4xl-32g")

    def test_24gb_gpu_picks_qwen4(self) -> None:
        rtx4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "mem_total": 24576.0, "mem_free": 23000.0}
        rec_nv = hardware.recommend_for_hardware(rtx4090, host_ram_gib=64.0)
        self.assertEqual(rec_nv["model_id"], "qwen4-ista-iq3xxs")
        self.assertEqual(rec_nv["family_picks"]["inkling"], "iq4xs-dflash2-24g")
        self.assertEqual(rec_nv["family_picks"]["gemma4"], "gemma4-26b-a4b-q4xl-24g")

        rx7900 = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "mem_total": 24576.0, "mem_free": 23000.0}
        rec_amd = hardware.recommend_for_hardware(rx7900, host_ram_gib=64.0)
        self.assertEqual(rec_amd["model_id"], "qwen4-strata-balanced")
        self.assertEqual(rec_amd["family_picks"]["inkling"], "iq4xs-dflash2-24g")

    def test_16gb_rx6800xt_picks_qwen4_strata_compact(self) -> None:
        card = {"index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd", "mem_total": 16368.0, "mem_free": 15200.0}
        rec = hardware.recommend_for_hardware(card, host_ram_gib=32.0)
        self.assertEqual(rec["model_id"], "qwen4-strata-compact")
        self.assertEqual(rec["recommended_preset"], "qwen4_fast")
        self.assertEqual(rec["family_picks"]["qwen4"], "qwen4-strata-compact")
        self.assertEqual(rec["family_picks"]["inkling"], "iq3-dflash2")
        self.assertEqual(rec["family_picks"]["gemma4"], "gemma4-12b-q8-16g")

    def test_12gb_gpu_picks_qwen4_ista_iq2s(self) -> None:
        card = {"index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "mem_total": 12288.0, "mem_free": 11800.0}
        rec = hardware.recommend_for_hardware(card, host_ram_gib=32.0)
        self.assertEqual(rec["model_id"], "qwen4-ista-iq2s")
        self.assertEqual(rec["family_picks"]["qwen4"], "qwen4-ista-iq2s")
        self.assertEqual(rec["family_picks"]["inkling"], "q2xl-dflash2-12g")
        self.assertEqual(rec["family_picks"]["gemma4"], "gemma4-12b-q4xl-12g")

    def test_8gb_gpu_picks_gemma4_on_tight_ram_and_qwen4_on_32gb_ram(self) -> None:
        card = {"index": 0, "name": "NVIDIA GeForce RTX 4060", "vendor": "nvidia", "mem_total": 8192.0, "mem_free": 7600.0}
        rec_low = hardware.recommend_for_hardware(card, host_ram_gib=16.0)
        self.assertEqual(rec_low["model_id"], "gemma4-e4b-q8-12g")
        self.assertEqual(rec_low["family_picks"]["qwen4"], "qwen4-ista-iq2s")
        self.assertIsNone(rec_low["family_picks"]["inkling"])

        rec_32 = hardware.recommend_for_hardware(card, host_ram_gib=32.0)
        self.assertEqual(rec_32["model_id"], "qwen4-ista-iq2s")

    def test_multi_gpu_selection_and_manual_override(self) -> None:
        rows = [
            {"index": 0, "name": "Microsoft Basic Display Adapter", "vendor": "unknown", "mem_total": 0.0, "mem_free": 0.0},
            {"index": 1, "name": "AMD Radeon(TM) Graphics", "vendor": "amd", "mem_total": 512.0, "mem_free": 400.0},
            {"index": 2, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "mem_total": 12288.0, "mem_free": 11900.0},
            {"index": 3, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30000.0},
        ]
        sel = hardware.select_relevant_gpu(rows, host_ram_gib=128.0)
        self.assertEqual(sel["card"]["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(sel["recommended_model"], "qwen4-basalt")

        sel_3080 = hardware.select_relevant_gpu(rows, match="3080 Ti", host_ram_gib=128.0)
        self.assertEqual(sel_3080["card"]["name"], "NVIDIA GeForce RTX 3080 Ti")
        self.assertEqual(sel_3080["recommended_model"], "qwen4-ista-iq2s")

    def test_manual_gpu_prefers_index_then_full_name_then_substring(self) -> None:
        rows = [
            {"index": 0, "name": "NVIDIA GeForce GTX 1080", "vendor": "nvidia", "mem_total": 8192},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "mem_total": 24576},
            {"index": 2, "name": "AMD Radeon RX 7900 XT", "vendor": "amd", "mem_total": 20480},
        ]
        for match, index in (("1", 1), ("amd radeon rx 7900 xt", 2), ("7900", 1), ("1080", 0)):
            with self.subTest(match=match):
                selection = hardware.select_relevant_gpu(rows, match=match, host_ram_gib=64)
                self.assertFalse(selection["auto"])
                self.assertEqual(selection["card"]["index"], index)

    def test_autotune_and_muse_preset_preview_override_saved_context(self) -> None:
        card = {"index": 0, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia",
                "mem_total": 12288, "mem_free": 11865}
        mid = "muse-glimmer-strata-atomic-iq3"
        cfg = Config(model_settings={mid: {"context_size": 1_048_576, "vision": True}})
        original = copy.deepcopy(cfg)
        tuned = autotune.compute_autotune(cfg, mid, card, mode="max_speed", plat="windows")
        self.assertEqual(tuned["patch"]["context_size"], 32_768)
        self.assertEqual(tuned["plan"]["context"], 32_768)
        self.assertEqual(tuned["plan"]["vision_mode"], "cpu")

        profiles = autotune.build_muse_profiles(cfg, card, plat="windows")
        preset = next(profile for profile in profiles if profile["id"] == "muse_uncensored")
        self.assertEqual(preset["model_id"], mid)
        self.assertEqual(preset["plan"]["context"], preset["patch"]["context_size"])
        self.assertEqual(preset["plan"]["vision_mode"], "off")
        self.assertEqual(cfg, original)

    def test_autotune_single_gpu_probe_ignores_saved_short_context(self) -> None:
        primary = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia",
                   "mem_total": 32768, "mem_free": 30000}
        peer = {"index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia",
                "mem_total": 12288, "mem_free": 11000}
        mid = "muse-glimmer-fast-iq2"
        cfg = Config(model_settings={mid: {"context_size": 8192, "second_gpu": True}})
        tuned = autotune.compute_autotune(cfg, mid, primary, all_gpus=[primary, peer], mode="balanced")
        self.assertFalse(tuned["patch"]["second_gpu"])
        self.assertGreaterEqual(tuned["plan"]["context"], 32_768)

    def test_preset_builders_plan_with_effective_patch(self) -> None:
        from unittest import mock

        card = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia",
                "mem_total": 32768, "mem_free": 30000}
        cfg = Config(model_settings={mid: {"context_size": 8192, "slots": 4} for mid in catalog.MODELS})
        original = copy.deepcopy(cfg)

        def capture_plan(candidate, mid, card, **kwargs):
            return {"model_id": mid, "resolved": candidate.for_model(mid)}

        with mock.patch.object(autotune.vram, "plan_fit", side_effect=capture_plan):
            for build in (autotune.build_qwen4_profiles, autotune.build_inkling_profiles,
                          autotune.build_glm5_profiles, autotune.build_muse_profiles,
                          autotune.build_mistral5_profiles):
                profiles = build(cfg, card, host={"ram_total_gib": 128}, plat="windows")
                self.assertTrue(profiles, build.__name__)
                for profile in profiles:
                    with self.subTest(preset=profile["id"]):
                        resolved = profile["plan"]["resolved"]
                        for key, value in profile["patch"].items():
                            self.assertEqual(getattr(resolved, key), value, key)
        self.assertEqual(cfg, original)

    def test_display_telemetry_preserves_uuid_and_older_driver_fallback(self):
        from unittest.mock import Mock, patch

        line = "1, NVIDIA GeForce RTX 3080 Ti, 4, 4200, 12288, 8088, 24, 350, 42, 0, 210, 405, 4, 16, N/A"
        with patch.object(hardware.subprocess, "run", return_value=Mock(
                returncode=0, stdout=line + ", Enabled, GPU-one")):
            card = hardware._query_nvidia(with_uuid=True)[0]
            self.assertTrue(card["display_active"])
            self.assertEqual(card["uuid"], "GPU-one")
        with patch.object(hardware.subprocess, "run", side_effect=[
                Mock(returncode=1, stdout="display_active unsupported", stderr=""),
                Mock(returncode=0, stdout=line + ", GPU-one")]):
            card = hardware._query_nvidia(with_uuid=True)[0]
            self.assertIsNone(card["display_active"])
            self.assertEqual(card["uuid"], "GPU-one")
            matched = hardware._merge_gpu_rows([card], [dict(card, index=0, display_active=True)])
            self.assertTrue(matched[0]["display_active"])
            self.assertEqual(matched[0]["index"], 1)
            asleep = dict(card, display_active=False)
            attached = hardware._merge_gpu_rows([asleep], [dict(card, index=0, display_active=True)])
            self.assertTrue(attached[0]["display_active"])
            self.assertTrue(attached[0]["desktop_attached"])
            self.assertFalse(asleep["display_active"])

    def test_nvidia_and_windows_and_sysfs_parsers(self) -> None:
        nv = hardware.parse_nvidia_line("0, NVIDIA GeForce RTX 5090, 12, 2400, 32607, 30207, 45.2, 575.0, 42, 30")
        self.assertIsNotNone(nv)
        self.assertEqual(nv["mem_total"], 32607.0)
        nv14 = hardware.parse_nvidia_line(
            "0, NVIDIA GeForce RTX 5090, 64, 29400, 32607, 3207, 385.5, 575.0, 68, 52, 2610, 14001, 5, 16"
        )
        self.assertIsNotNone(nv14)
        self.assertEqual(nv14["sm_clock"], 2610)
        self.assertEqual(nv14["mem_clock"], 14001)
        self.assertEqual(nv14["pcie_gen"], 5)
        self.assertEqual(nv14["pcie_width"], 16)
        win = hardware.parse_windows_payload({
            "adapters": [{"index": 0, "name": "AMD Radeon RX 6800 XT", "mem_total": 16368, "driver": "24.1"}],
            "counters": [{"luid": "luid_0x0_0x1", "mem_used": 1200, "mem_shared": 100, "util": 9.5}],
        })
        self.assertEqual(len(win), 1)
        self.assertEqual(win[0]["mem_free"], 15168.0)
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "card0" / "device"
            dev.mkdir(parents=True)
            (dev / "mem_info_vram_total").write_text(str(16 * 1024**3), encoding="utf-8")
            (dev / "mem_info_vram_used").write_text(str(1 * 1024**3), encoding="utf-8")
            (dev / "vendor").write_text("0x1002", encoding="utf-8")
            (dev / "device").write_text("0x73bf", encoding="utf-8")
            sysfs = hardware.query_linux_sysfs(Path(tmp))
            self.assertEqual(len(sysfs), 1)
            self.assertIn("6800 XT", sysfs[0]["name"])
            self.assertIsNone(sysfs[0]["display_active"])
            connector = Path(tmp) / "card0-DP-1"
            connector.mkdir()
            for state in ("enabled", "disabled"):
                (connector / "enabled").write_text(state)
                self.assertEqual(hardware.query_linux_sysfs(Path(tmp))[0]["display_active"], state == "enabled")

    def test_gpu_monitor_never_latches_onto_fallback_gpu_or_wddm_index_collision(self) -> None:
        from unittest import mock

        rtx_5090_nv = {
            "index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia",
            "util": 88.0, "mem_used": 30200.0, "mem_total": 32607.0, "mem_free": 2407.0,
            "power": 320.0, "power_limit": 518.0, "temp": 58.0, "fan": 45.0,
            "source": "nvidia-smi",
        }
        rtx_3080_nv = {
            "index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia",
            "util": 11.0, "mem_used": 4300.0, "mem_total": 12288.0, "mem_free": 7988.0,
            "power": 27.0, "power_limit": 350.0, "temp": 40.0, "fan": 0.0,
            "source": "nvidia-smi",
        }
        amd_igpu = {
            "index": 2, "name": "AMD Radeon(TM) Graphics", "vendor": "amd",
            "util": 0.0, "mem_used": 100.0, "mem_total": 512.0, "mem_free": 412.0,
            "source": "windows-wddm",
        }
        # Windows DXGI/WDDM puts monitor-attached 3080 Ti at index 0 and 5090 at index 2!
        wddm_only = [
            {"index": 0, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "util": 11.0, "mem_used": 4300.0, "mem_total": 12288.0, "mem_free": 7988.0, "source": "windows-wddm"},
            {"index": 1, "name": "AMD Radeon(TM) Graphics", "vendor": "amd", "util": 0.0, "mem_used": 100.0, "mem_total": 512.0, "mem_free": 412.0, "source": "windows-wddm"},
            {"index": 2, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "util": 0.0, "mem_used": 30200.0, "mem_total": 32607.0, "mem_free": 2407.0, "source": "windows-wddm"},
        ]

        # 1) Explicit match="NVIDIA GeForce RTX 5090": single dropout & WDDM fallback must keep RTX 5090.
        mon = hardware.GpuMonitor(match="NVIDIA GeForce RTX 5090")
        responses = [
            [dict(rtx_5090_nv), dict(rtx_3080_nv), dict(amd_igpu)],  # discover_now
            [dict(rtx_3080_nv)],                                     # poll 1: transient 5090 dropout
            [dict(r) for r in wddm_only],                            # poll 2: transient nvidia-smi timeout -> WDDM
            [dict(rtx_5090_nv, util=95.0), dict(rtx_3080_nv)],       # poll 3: 5090 returns
        ]
        with mock.patch.object(hardware, "query_once", side_effect=responses):
            mon.discover_now()
            self.assertEqual(mon.latest["name"], "NVIDIA GeForce RTX 5090")
            mon._poll_once()
            self.assertEqual(mon.latest["name"], "NVIDIA GeForce RTX 5090")
            mon._poll_count = 20  # force full_scan
            mon._poll_once()
            self.assertEqual(mon.latest["name"], "NVIDIA GeForce RTX 5090")
            mon._poll_once()
            self.assertEqual(mon.latest["name"], "NVIDIA GeForce RTX 5090")
            self.assertEqual(mon.latest["util"], 95.0)
            # Non-NVIDIA iGPU preserved without index collision
            nv_cards = [g for g in mon.all_gpus if g["vendor"] == "nvidia"]
            self.assertEqual([g["index"] for g in nv_cards], [0, 1])

        # 2) Auto mode (match=""): transient dropout doesn't flap, and even after 3 misses it snaps back to 5090.
        mon_auto = hardware.GpuMonitor(match="")
        auto_responses = [
            [dict(rtx_5090_nv), dict(rtx_3080_nv)],  # discover_now -> 5090
            [dict(rtx_3080_nv)],                     # miss 1 -> stays 5090
            [dict(rtx_3080_nv)],                     # miss 2 -> stays 5090
            [dict(rtx_3080_nv)],                     # miss 3 -> temporary fallback 3080 Ti
            [dict(rtx_5090_nv), dict(rtx_3080_nv)],  # 5090 returns -> snaps back immediately!
        ]
        with mock.patch.object(hardware, "query_once", side_effect=auto_responses):
            mon_auto.discover_now()
            self.assertEqual(mon_auto.latest["name"], "NVIDIA GeForce RTX 5090")
            mon_auto._poll_once()
            self.assertEqual(mon_auto.latest["name"], "NVIDIA GeForce RTX 5090")
            mon_auto._poll_once()
            self.assertEqual(mon_auto.latest["name"], "NVIDIA GeForce RTX 5090")
            mon_auto._poll_once()
            self.assertEqual(mon_auto.latest["name"], "NVIDIA GeForce RTX 3080 Ti")
            mon_auto._poll_once()
            self.assertEqual(mon_auto.latest["name"], "NVIDIA GeForce RTX 5090")

    def test_linux_sysfs_pci_metadata_new_amd_ids_and_safe_numeric_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Known new AMD PCI IDs + PCI_SLOT_NAME + pci_device_id
            for idx, (dev_id, _expected_name) in enumerate((
                ("0x7590", "AMD Radeon RX 9060 XT"),
                ("0x73a5", "AMD Radeon RX 6950 XT"),
                ("0x73ef", "AMD Radeon RX 6650 XT"),
            )):
                dev = root / f"card{idx}" / "device"
                dev.mkdir(parents=True)
                (dev / "mem_info_vram_total").write_text(str(16 * 1024**3), encoding="utf-8")
                (dev / "mem_info_vram_used").write_text(str(1 * 1024**3), encoding="utf-8")
                (dev / "vendor").write_text("0x1002", encoding="utf-8")
                (dev / "device").write_text(dev_id, encoding="utf-8")
                (dev / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0{idx + 1}:00.0\n", encoding="utf-8")

            # 2. Card with product_name still records pci_bus & pci_device_id, and handles non-numeric hwmon values
            dev3 = root / "card3" / "device"
            hm3 = dev3 / "hwmon" / "hwmon0"
            hm3.mkdir(parents=True)
            (dev3 / "mem_info_vram_total").write_text(str(16 * 1024**3), encoding="utf-8")
            (dev3 / "mem_info_vram_used").write_text(str(2 * 1024**3), encoding="utf-8")
            (dev3 / "vendor").write_text("0x1002", encoding="utf-8")
            (dev3 / "device").write_text("0x7550", encoding="utf-8")
            (dev3 / "product_name").write_text("AMD Radeon RX 9070 XT", encoding="utf-8")
            (dev3 / "uevent").write_text("PCI_SLOT_NAME=0000:0a:00.0\n", encoding="utf-8")
            (hm3 / "temp1_input").write_text("N/A", encoding="utf-8")
            (hm3 / "power1_average").write_text("", encoding="utf-8")
            (hm3 / "power1_input").write_text("150000000", encoding="utf-8")
            (hm3 / "power1_cap").write_text("bad", encoding="utf-8")

            # 3. Card with empty/non-numeric VRAM is skipped cleanly without ValueError
            dev4 = root / "card4" / "device"
            dev4.mkdir(parents=True)
            (dev4 / "mem_info_vram_total").write_text("", encoding="utf-8")
            (dev4 / "mem_info_vram_used").write_text("bad", encoding="utf-8")

            rows = hardware.query_linux_sysfs(root)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["name"], "AMD Radeon RX 9060 XT")
            self.assertEqual(rows[0]["pci_bus"], "0000:01:00.0")
            self.assertEqual(rows[0]["pci_device_id"], "0x7590")
            self.assertEqual(rows[1]["name"], "AMD Radeon RX 6950 XT")
            self.assertEqual(rows[2]["name"], "AMD Radeon RX 6650 XT")
            self.assertEqual(rows[3]["pci_bus"], "0000:0a:00.0")
            self.assertEqual(rows[3]["pci_device_id"], "0x7550")
            self.assertIsNone(rows[3]["temp"])
            self.assertEqual(rows[3]["power"], 150.0)
            self.assertIsNone(rows[3]["power_limit"])

    def test_windows_powershell_queries_use_utf8_encoding(self) -> None:
        from unittest import mock

        done_gpu = mock.Mock(returncode=0, stdout='{"adapters":[],"counters":[]}', stderr="")
        with mock.patch.object(hardware.subprocess, "run", return_value=done_gpu) as run:
            self.assertEqual(hardware._query_windows_powershell(), [])
        self.assertEqual(run.call_args.kwargs.get("encoding"), "utf-8")
        self.assertEqual(run.call_args.kwargs.get("errors"), "replace")
        self.assertIn("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);", run.call_args.args[0][-1])

        done_proc = mock.Mock(returncode=0, stdout="[]", stderr="")
        with (
            mock.patch.object(hardware.os, "name", "nt"),
            mock.patch.object(hardware.subprocess, "run", return_value=done_proc) as run_proc,
        ):
            self.assertEqual(hardware.gpu_processes(), [])
        self.assertEqual(run_proc.call_args.kwargs.get("encoding"), "utf-8")
        self.assertEqual(run_proc.call_args.kwargs.get("errors"), "replace")
        self.assertIn("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);", run_proc.call_args.args[0][-1])


if __name__ == "__main__":
    unittest.main()
