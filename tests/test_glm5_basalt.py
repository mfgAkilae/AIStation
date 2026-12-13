"""Unit tests for GLM-Steam-320B-A18B-v2 NVFP4 (glm5next) support in AI Station."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ai_station import autotune, catalog, clients, config as cfg_mod, hardware, vram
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


class Glm5BasaltTest(unittest.TestCase):
    def test_catalog_and_aliases(self):
        self.assertIn("glm5", catalog.FAMILIES)
        self.assertIn("glm5", catalog.FAMILY_ORDER)
        for alias in ("glm-steam", "glm-steam-320b", "glm5", "glm-5.3", "steam", "glm-steam-320b-nvfp4"):
            self.assertEqual(catalog.resolve_model_id(alias), "glm-steam-320b-nvfp4")
        spec = catalog.get_model("glm-steam-320b-nvfp4")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["family"], "glm5")
        self.assertEqual(spec["engine"], "basalt")
        self.assertEqual(spec["max_slots"], 1)
        self.assertTrue(basalt_engine.is_glm5("glm-steam-320b-nvfp4"))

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

    def test_autotune_and_clients(self):
        cfg = cfg_mod.Config(model="glm-steam-320b-nvfp4")
        res = autotune.compute_autotune(
            cfg, "glm-steam-320b-nvfp4", RTX_5090,
            host={"ram_gib": 248.0, "ram_avail_gib": 200.0},
            mode="max_speed",
        )
        self.assertEqual(res["patch"]["context_size"], 32_768)
        self.assertEqual(res["patch"]["slots"], 1)
        self.assertFalse(res["patch"]["spec_enabled"])

        prof = clients.family_compat("glm5")
        self.assertTrue(prof["reasoning"])
        self.assertEqual(prof["default_effort"], "high")
        self.assertEqual(prof["reasoning_levels"], ["none", "high"])

        rec = hardware.recommend_for_hardware(RTX_5090, host_ram_gib=248.0)
        self.assertEqual(rec["family_picks"].get("glm5"), "glm-steam-320b-nvfp4")


if __name__ == "__main__":
    unittest.main()
