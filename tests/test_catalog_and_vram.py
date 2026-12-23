"""Tests for the unified model catalog, aliases, and calibrated VRAM planning invariants."""

from __future__ import annotations

import unittest
from pathlib import Path

from ai_station import catalog, vram
from ai_station.config import Config


class CatalogAndVramTests(unittest.TestCase):
    def test_catalog_completeness_and_uniqueness(self) -> None:
        self.assertEqual(len(catalog.MODELS), 108)
        fams = {m["family"] for m in catalog.MODELS.values()}
        self.assertEqual(fams, {"qwen4", "mistral5", "muse", "glm5", "qwen38", "gemma4", "inkling"})
        for mid, spec in catalog.MODELS.items():
            self.assertTrue(spec.get("title"), mid)
            self.assertTrue(spec.get("engine"), mid)
            self.assertTrue(spec.get("api_model_id"), mid)
            if spec["engine"] in ("llama_gemma", "llama_inkling", "llama_muse", "llama_mistral5"):
                self.assertIn(spec["target"], catalog.ALL_ARTIFACTS, mid)
                if spec.get("drafter"):
                    self.assertIn(spec["drafter"], catalog.ALL_ARTIFACTS, mid)
                if spec.get("mmproj"):
                    self.assertIn(spec["mmproj"], catalog.ALL_ARTIFACTS, mid)
                if spec.get("lora"):
                    self.assertIn(spec["lora"], catalog.ALL_ARTIFACTS, mid)

    def test_every_model_plans_on_every_card_with_auto_fit_off(self) -> None:
        cards = [
            {"index": 0, "name": name, "vendor": vendor, "backend": backend, "mem_total": gib * 1024.0, "mem_free": gib * 1000.0}
            for name, vendor, backend, gib in (
                ("NVIDIA GeForce RTX 5090", "nvidia", "cuda", 32), ("NVIDIA GeForce RTX 4090", "nvidia", "cuda", 24),
                ("NVIDIA GeForce RTX 3080 Ti", "nvidia", "cuda", 12), ("AMD Radeon RX 6800 XT", "amd", "vulkan", 16),
            )
        ]
        for mid in catalog.MODELS:
            for fit_context in (True, False):
                config = Config(scan_dirs=[], model=mid, context_size=262_144, fit_context=fit_context)
                for card in cards:
                    with self.subTest(model=mid, card=card["name"], fit_context=fit_context):
                        plan = vram.plan_fit(config, mid, card, host_ram_gib=64.0, avail_ram_gib=48.0)
                        self.assertEqual(plan["model_id"], mid)

    def test_forced_context_counts_the_drafter_like_the_fitted_one(self) -> None:
        card = {"index": 0, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "mem_total": 12288.0, "mem_free": 11800.0}
        for mid in ("muse-glimmer-official-q4", "gemma4-31b-q4xl-32g"):
            forced = vram.plan_fit(Config(scan_dirs=[], model=mid, context_size=131_072, fit_context=False), mid, card)
            bare = vram.plan_fit(
                Config(scan_dirs=[], model=mid, context_size=131_072, fit_context=False, spec_enabled=False), mid, card)
            self.assertEqual((forced["context"], bare["context"]), (131_072, 131_072))
            if forced["drafter"]:
                self.assertGreater(forced["kv_gib"], bare["kv_gib"])

    def test_released_model_names_keep_working(self) -> None:
        """Clients store these names. Add new ones to the list, and give a removed or renamed model an alias."""
        released = set((Path(__file__).parent / "released_models.txt").read_text(encoding="utf-8").split())
        served = {catalog.model_api_id(mid) for mid in catalog.MODELS}
        self.assertEqual({*catalog.MODELS, *served} - released, set(), "Add these to tests/released_models.txt")
        for name in released - served:
            self.assertIn(catalog.resolve_model_id(name), catalog.MODELS, name)

    def test_aliases_resolve_to_valid_models(self) -> None:
        for alias, target in catalog.MODEL_ALIASES.items():
            self.assertIn(target, catalog.MODELS, alias)
            self.assertEqual(catalog.resolve_model_id(alias), target)

    def test_gemma4_auto_kv_never_chooses_fp8(self) -> None:
        for steps in (vram.GEMMA_KV_STEPS_FP4, vram.GEMMA_KV_STEPS_STOCK):
            for k, v in steps:
                self.assertNotEqual(k, "f8_e4m3")
                self.assertNotEqual(v, "f8_e4m3")

        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 26000.0, "nvfp4": True}
        cfg = Config(model="gemma4-31b-q4xl-32g", kv_cache="auto")
        plan = vram.plan_fit(cfg, "gemma4-31b-q4xl-32g", rtx5090)
        self.assertTrue(plan["ok"])
        self.assertNotEqual(plan["kv_k"], "f8_e4m3")
        self.assertNotEqual(plan["kv_v"], "f8_e4m3")

        # Explicit FP8 on Blackwell triggers warning
        cfg_fp8 = Config(model="gemma4-31b-q4xl-32g", kv_cache="f8_e4m3/f8_e4m3")
        plan_fp8 = vram.plan_fit(cfg_fp8, "gemma4-31b-q4xl-32g", rtx5090)
        self.assertTrue(any("FP8" in w for w in plan_fp8["warnings"]))

    def test_gemma_thinking_budget_for_presets_and_local_ggufs(self):
        card = dict(index=0, name="RTX 5090", vendor="nvidia", mem_total=32607, mem_free=31600, nvfp4=True)
        library = vram.LocalLibrary(targets=[
            dict(id="local:" + name, path=name, filename=name, architecture=arch, geometry={}, bytes=10**10)
            for name, arch in (("Artemis", "gemma4"), ("Sprinkle", "gemma4"), ("Other", "llama"))
        ])
        for mid in ("artemis-v1.2-q5ks-32g", "sprinkle-vanilla-iq4xs-24g", "gemma4-31b-q4xl-32g",
                    "local:Artemis", "local:Sprinkle", "local:Other"):
            with self.subTest(mid=mid):
                plan = vram.plan_fit(Config(model=mid), mid, card, library=library)
                self.assertTrue(plan["ok"], plan["error"])
                tuning = plan["tuning"]
                gemma = mid != "local:Other"
                self.assertEqual(tuning["reasoning_budget"], 4096 if gemma else -1)
                self.assertEqual(bool(tuning.get("auto_reasoning_budget")), gemma)

    def test_gemma4_non_blackwell_swaps_nvfp4_to_q4_0(self) -> None:
        rtx3090 = {"index": 0, "name": "NVIDIA GeForce RTX 3090", "vendor": "nvidia", "mem_total": 24576.0, "mem_free": 23000.0}
        cfg = Config(model="gemma4-31b-qat-24g", kv_cache="auto")
        plan = vram.plan_fit(cfg, "gemma4-31b-qat-24g", rtx3090)
        self.assertTrue(plan["ok"])
        self.assertNotEqual(plan["kv_v"], "nvfp4")

    def test_gemma4_qat_uses_qat_mtp_drafter(self) -> None:
        self.assertEqual(catalog.MODELS["gemma4-31b-qat-24g"]["drafter"], "mtp_31b_qat_q8")

    def test_gemma4_second_gpu_split_expands_context(self) -> None:
        gpu0 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "mem_total": 24576.0, "mem_free": 22500.0}
        gpu1 = {"index": 1, "name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "mem_total": 12288.0, "mem_free": 11500.0}
        cfg = Config(model="gemma4-31b-q5xl-32g", second_gpu=True)
        plan = vram.plan_fit(cfg, "gemma4-31b-q5xl-32g", gpu0, second_card=gpu1)
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["split"])

    def test_inkling_dflash2_f16_draft_kv_and_ubatch_stepdown(self) -> None:
        self.assertEqual(vram.inkling_draft_kv_types("nvfp4", "nvfp4", "draft-dflash2"), ("f16", "f16"))
        b, ub = vram.inkling_effective_batch_sizes(catalog.MODELS["nvfp4-dflash2-32g"], 786_432)
        self.assertEqual(ub, 512)
        rx6800 = {"index": 0, "name": "AMD Radeon RX 6800 XT", "vendor": "amd", "mem_total": 16368.0, "mem_free": 15200.0}
        plan = vram.plan_fit(Config(model="iq3-dflash2"), "iq3-dflash2", rx6800)
        self.assertTrue(plan["ok"])
        self.assertGreaterEqual(plan["context"], 32768)

    def test_q27_requires_blackwell_and_fits_5090(self) -> None:
        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30000.0}
        rtx4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "mem_total": 24576.0, "mem_free": 23000.0}
        p5090 = vram.plan_fit(Config(model="qwen38-gittensor"), "qwen38-gittensor", rtx5090)
        p4090 = vram.plan_fit(Config(model="qwen38-gittensor"), "qwen38-gittensor", rtx4090)
        self.assertTrue(p5090["ok"])
        self.assertEqual(p5090["context"], 262_144)
        self.assertFalse(p4090["ok"])

    def test_basalt_ram_vs_ssd_and_physical_vram_cap(self) -> None:
        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 22000.0}
        p_ram = vram.plan_fit(Config(model="qwen4-basalt", basalt_memory="auto"), "qwen4-basalt", rtx5090, host_ram_gib=64.0)
        p_ssd = vram.plan_fit(Config(model="qwen4-basalt", basalt_memory="auto"), "qwen4-basalt", rtx5090, host_ram_gib=32.0)
        self.assertTrue(p_ram["ok"])
        self.assertEqual(p_ram["basalt_memory_effective"], "ram")
        self.assertEqual(p_ssd["basalt_memory_effective"], "ssd")
        self.assertLess(p_ram["basalt_cache_slots"], 10240)
        self.assertEqual(p_ram["basalt_kv_effective"], "nvfp4")
        self.assertEqual(p_ram["kv_label"], "NVFP4 elastic")

        p_multi = vram.plan_fit(Config(model="qwen4-basalt", slots=4, basalt_kv="auto"), "qwen4-basalt", rtx5090, host_ram_gib=64.0)
        self.assertEqual(p_multi["basalt_kv_effective"], "nvfp4")
        self.assertEqual(p_multi["kv_label"], "NVFP4 elastic batched")

        p_loop_multi = vram.plan_fit(Config(model="qwen4-basalt", slots=4, basalt_kv="auto", basalt_loop="t2"), "qwen4-basalt", rtx5090, host_ram_gib=64.0)
        self.assertEqual(p_loop_multi["basalt_kv_effective"], "nvfp4")
        self.assertEqual(p_loop_multi["kv_label"], "NVFP4 elastic batched")
        self.assertEqual(p_loop_multi["spec_type"], "mtp")
        self.assertTrue(p_loop_multi["basalt_v073"])

        p_nvfp4_multi = vram.plan_fit(Config(model="qwen4-basalt", slots=4, basalt_kv="nvfp4"), "qwen4-basalt", rtx5090, host_ram_gib=64.0)
        self.assertEqual(p_nvfp4_multi["basalt_kv_effective"], "nvfp4")
        self.assertEqual(p_nvfp4_multi["kv_label"], "NVFP4 elastic batched")

        p_mxfp8 = vram.plan_fit(Config(model="qwen4-basalt-mxfp8", slots=1, basalt_kv="auto"), "qwen4-basalt-mxfp8", rtx5090, host_ram_gib=128.0)
        self.assertTrue(p_mxfp8["ok"])
        self.assertEqual(p_mxfp8["basalt_memory_effective"], "ram")
        self.assertEqual(p_mxfp8["basalt_kv_effective"], "int8")
        self.assertEqual(p_mxfp8["context"], 262_144)
        self.assertEqual(p_mxfp8["spec_type"], "mtp")
        self.assertGreater(p_mxfp8["basalt_conversation_cache_gib"], 0)

        p_mxfp8_1m = vram.plan_fit(
            Config(model="qwen4-basalt-mxfp8", autotune_mode="max_context", slots=1, basalt_kv="nvfp4"),
            "qwen4-basalt-mxfp8", rtx5090, host_ram_gib=128.0,
        )
        self.assertTrue(p_mxfp8_1m["ok"])
        self.assertEqual(p_mxfp8_1m["context"], 1_048_576)

        # Basalt ISTA IQ3_XXS fits 16 GB+ Blackwell and IQ2_S fits 12 GB+ Blackwell (both reject non-Blackwell)
        rtx5070ti = {"index": 0, "name": "NVIDIA GeForce RTX 5070 Ti", "vendor": "nvidia", "mem_total": 16303.0, "mem_free": 14800.0}
        rtx5070 = {"index": 0, "name": "NVIDIA GeForce RTX 5070", "vendor": "nvidia", "mem_total": 12227.0, "mem_free": 11200.0}
        rtx4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "mem_total": 24576.0, "mem_free": 23000.0}
        p_iq3_5070ti = vram.plan_fit(Config(model="qwen4-basalt-ista-iq3xxs"), "qwen4-basalt-ista-iq3xxs", rtx5070ti, host_ram_gib=64.0)
        self.assertTrue(p_iq3_5070ti["ok"])
        self.assertEqual(p_iq3_5070ti["basalt_kv_effective"], "nvfp4")
        self.assertEqual(p_iq3_5070ti["spec_type"], "mtp")
        self.assertEqual(p_iq3_5070ti["context"], 1_048_576)
        self.assertFalse(vram.plan_fit(Config(model="qwen4-basalt-ista-iq3xxs"), "qwen4-basalt-ista-iq3xxs", rtx5070, host_ram_gib=64.0)["ok"])
        self.assertFalse(vram.plan_fit(Config(model="qwen4-basalt-ista-iq3xxs"), "qwen4-basalt-ista-iq3xxs", rtx4090, host_ram_gib=64.0)["ok"])

        p_iq2_5070 = vram.plan_fit(Config(model="qwen4-basalt-ista-iq2s"), "qwen4-basalt-ista-iq2s", rtx5070, host_ram_gib=64.0)
        self.assertTrue(p_iq2_5070["ok"])
        self.assertEqual(p_iq2_5070["basalt_kv_effective"], "nvfp4")
        self.assertEqual(p_iq2_5070["spec_type"], "mtp")
        self.assertFalse(vram.plan_fit(Config(model="qwen4-basalt-ista-iq2s"), "qwen4-basalt-ista-iq2s", rtx4090, host_ram_gib=64.0)["ok"])
        self.assertEqual(p_mxfp8_1m["basalt_kv_effective"], "nvfp4")

        p_mxfp8_low_ram = vram.plan_fit(Config(model="qwen4-basalt-mxfp8", slots=1), "qwen4-basalt-mxfp8", rtx5090, host_ram_gib=32.0)
        self.assertTrue(p_mxfp8_low_ram["ok"])
        self.assertEqual(p_mxfp8_low_ram["basalt_memory_effective"], "ssd")

        # NVIDIA ModelOpt NVFP4 (BF16 PLE) requires 32 GB Blackwell, streams BF16 PLE from SSD under 64 GiB RAM, and uses RAM >= 64 GiB
        p_nv_ram = vram.plan_fit(
            Config(model="qwen4-basalt-nvidia-nvfp4", slots=1, basalt_kv="auto"),
            "qwen4-basalt-nvidia-nvfp4", rtx5090, host_ram_gib=128.0,
        )
        p_nv_ssd = vram.plan_fit(
            Config(model="qwen4-basalt-nvidia-nvfp4", slots=1, basalt_kv="auto"),
            "qwen4-basalt-nvidia-nvfp4", rtx5090, host_ram_gib=48.0,
        )
        self.assertTrue(p_nv_ram["ok"])
        self.assertEqual(p_nv_ram["basalt_memory_effective"], "ram")
        self.assertEqual(p_nv_ram["basalt_kv_effective"], "nvfp4")
        self.assertEqual(p_nv_ram["spec_type"], "dflash2")
        self.assertEqual(p_nv_ram["context"], 1_048_576)
        self.assertTrue(p_nv_ssd["ok"])
        self.assertEqual(p_nv_ssd["basalt_memory_effective"], "ssd")
        self.assertFalse(vram.plan_fit(Config(model="qwen4-basalt-nvidia-nvfp4"), "qwen4-basalt-nvidia-nvfp4", rtx4090, host_ram_gib=128.0)["ok"])
        self.assertEqual(catalog.resolve_model_id("nvidia-nvfp4"), "qwen4-basalt-nvidia-nvfp4")
        self.assertEqual(catalog.resolve_model_id("qwen4-nvidia-nvfp4"), "qwen4-basalt-nvidia-nvfp4")

    def test_basalt_conversation_cache_sized_from_total_ram(self) -> None:
        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 30000.0}

        def plan(ram: float, **cfg) -> dict:
            return vram.plan_fit(Config(model="qwen4-basalt", slots=4, **cfg), "qwen4-basalt", rtx5090, host_ram_gib=ram)

        # Auto: a quarter of what the model and a 16 GiB headroom leave, capped at 96 GiB
        self.assertEqual(plan(247.7)["basalt_conversation_cache_gib"], 47)
        self.assertEqual(plan(512.0)["basalt_conversation_cache_gib"], 96)
        self.assertEqual(plan(96.0)["basalt_conversation_cache_gib"], 9)
        self.assertEqual(plan(32.0)["basalt_conversation_cache_gib"], 2)  # SSD placement holds less RAM
        self.assertEqual(plan(64.0)["basalt_conversation_cache_gib"], 0)  # RAM placement leaves too little
        self.assertEqual(plan(0.0)["basalt_conversation_cache_gib"], 0)   # unknown RAM: off
        self.assertIn("Conversation cache: 47 GiB RAM, up to 23 parked conversations", plan(247.7)["notes"])
        self.assertIn("Conversation cache: off (not enough RAM beside the model)", plan(64.0)["notes"])
        self.assertIn("Conversation cache: off (host RAM unknown)", plan(0.0)["notes"])

        # Explicit values win over the RAM rule, 0 turns it off without a note
        self.assertEqual(plan(64.0, basalt_conversation_cache_gib=16)["basalt_conversation_cache_gib"], 16)
        off = plan(247.7, basalt_conversation_cache_gib=0)
        self.assertEqual(off["basalt_conversation_cache_gib"], 0)
        self.assertFalse(any(n.startswith("Conversation cache") for n in off["notes"]))

        # The one-line summary behind the Settings preview and --check shows the budget
        self.assertIn("conv cache 47 GiB", vram.describe_plan(plan(247.7)))
        self.assertIn("conv cache off", vram.describe_plan(off))
        self.assertNotIn("conv cache", vram.describe_plan(
            vram.plan_fit(Config(model="qwen4-q4"), "qwen4-q4", rtx5090, host_ram_gib=247.7)))

        # Basalt 0.7.3 Qwen4 allows up to 8 slots in the shared KV pool
        p8 = vram.plan_fit(Config(model="qwen4-basalt", slots=8), "qwen4-basalt", rtx5090, host_ram_gib=247.7)
        self.assertEqual(p8["slots"], 8)

        # An explicit budget beyond the RAM beside the model warns; one that fits does not
        tight = plan(96.0, basalt_conversation_cache_gib=64)
        self.assertTrue(any(w.startswith("Conversation cache 64 GiB is more than the 38 GiB") for w in tight["warnings"]))
        roomy = plan(247.7, basalt_conversation_cache_gib=64)
        self.assertFalse(any(w.startswith("Conversation cache") for w in roomy["warnings"]))
        self.assertFalse(any(w.startswith("Conversation cache") for w in plan(96.0)["warnings"]))

        # Config rejects non-integers and bools, as the JSON load and the Settings API do
        for bad in (True, 16.5, -2, 257):
            with self.assertRaises(ValueError, msg=repr(bad)):
                Config(model="qwen4-basalt", basalt_conversation_cache_gib=bad).validate()

    def test_qwen4_llamacpp_dynamic_cpu_moe(self) -> None:
        rtx4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "mem_total": 24576.0, "mem_free": 22000.0}
        plan = vram.plan_fit(Config(model="qwen4-q4"), "qwen4-q4", rtx4090, host_ram_gib=64.0, avail_ram_gib=50.0)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["context"], 1_048_576)
        self.assertGreater(plan["cpu_layers"], 18)

    def test_q27_fit_respects_wddm_margin_and_budget_cap(self) -> None:
        rtx5090_tight = {
            "index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia",
            "mem_total": 32607.0, "mem_free": 18_700.0,  # 18.26 GiB free -> minus 0.6 WDDM = 17.66 < reserve + 32K KV
        }
        self.assertIsNone(vram.fit_q27_context(18_700.0, "qwen38-gittensor", card=rtx5090_tight))

    def test_inkling_geometry_lookup_and_calibrated_nvfp4_dflash2_budget(self) -> None:
        geom = catalog.geometry_for_model("nvfp4-dflash2-32g")
        self.assertEqual(geom.family, "26.4B Looped MoE")
        # Target-side DFlash2+FA scratch stays calibrated at 1,000 B/tok for nvfp4/nvfp4 (NOT 8,200 f16!)
        self.assertEqual(vram.inkling_kv_bytes_per_token("nvfp4", "nvfp4", dflash2=True), 10_600)
        rtx5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 31000.0, "nvfp4": True}
        plan = vram.plan_fit(Config(model="nvfp4-dflash2-32g", context_size=524_288), "nvfp4-dflash2-32g", rtx5090)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["context"], 524_288)

    def test_plan_fit_without_gpu_fails_honestly(self) -> None:
        self.assertEqual(vram.gpu_vram_tier(None), "unknown")
        for mid in ("qwen4-basalt", "qwen4-strata-compact", "qwen4-q4", "qwen38-gittensor", "gemma4-31b-q4xl-32g", "iq3-dflash2"):
            plan = vram.plan_fit(Config(model=mid), mid, None)
            self.assertFalse(plan["ok"], mid)
            self.assertIn("No GPU detected", plan["error"])


if __name__ == "__main__":
    unittest.main()
