"""Tests for the unified model catalog, aliases, and calibrated VRAM planning invariants."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from ai_station import catalog, gguf_meta, vram
from ai_station.config import Config


def _write_gguf_v3(path: Path, kv_items: list[tuple[str, int, bytes]], *, pad_to: int = 0) -> None:
    """Write a raw GGUF v3 header with explicit (key, vtype, raw_value_bytes) entries."""
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kv_items))
    for key, vtype, payload in kv_items:
        kb = key.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype) + payload
    if pad_to > len(buf):
        buf += b"\x00" * (pad_to - len(buf))
    path.write_bytes(bytes(buf))


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


class CatalogAndVramTests(unittest.TestCase):
    def test_catalog_completeness_and_uniqueness(self) -> None:
        self.assertEqual(len(catalog.MODELS), 119)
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

    def test_basalt_needed_gib_capped_for_adaptive_cache_and_muse_16g_fits_context(self) -> None:
        # BH-013: Adaptive Basalt models must not return static est_vram_gib > free VRAM when ok=True.
        cases = [
            ("qwen4-basalt-ista-iq2s", {"index": 0, "name": "NVIDIA GeForce RTX 5070", "vendor": "nvidia", "mem_total": 12227.0, "mem_free": 10500.0}),
            ("qwen4-basalt-ista-iq3xxs", {"index": 0, "name": "NVIDIA GeForce RTX 5070 Ti", "vendor": "nvidia", "mem_total": 16303.0, "mem_free": 14200.0}),
            ("qwen4-basalt-mxfp8", {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 27000.0}),
            ("glm-5.3-flash-nvfp4", {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 26500.0}),
            ("qwen4-basalt", {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 22000.0}),
        ]
        for mid, card in cases:
            with self.subTest(model=mid, free=card["mem_free"]):
                plan = vram.plan_fit(Config(model=mid), mid, card, host_ram_gib=256.0, avail_ram_gib=200.0)
                self.assertTrue(plan["ok"], plan.get("error"))
                self.assertLessEqual(plan["needed_gib"], plan["free_gib"])
                self.assertLessEqual(plan["needed_gib"] * 1024.0, card["mem_free"] + 51.2)
                self.assertLessEqual(plan["fixed_gib"], plan["needed_gib"])

        # Roomy 32 GB card still caps at est_vram_gib (26.5 GiB for qwen4-basalt)
        rtx5090_roomy = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607.0, "mem_free": 31000.0}
        p_roomy = vram.plan_fit(Config(model="qwen4-basalt"), "qwen4-basalt", rtx5090_roomy, host_ram_gib=64.0)
        self.assertTrue(p_roomy["ok"])
        self.assertEqual(p_roomy["needed_gib"], 26.5)

        # Insufficient free VRAM on supported Blackwell fails honestly with needed_gib > free_gib
        rtx5070_tight = {"index": 0, "name": "NVIDIA GeForce RTX 5070", "vendor": "nvidia", "mem_total": 12227.0, "mem_free": 7000.0}
        p_tight = vram.plan_fit(Config(model="qwen4-basalt-ista-iq2s"), "qwen4-basalt-ista-iq2s", rtx5070_tight, host_ram_gib=64.0)
        self.assertFalse(p_tight["ok"])
        self.assertGreater(p_tight["needed_gib"], p_tight["free_gib"])

        # BH-013: Basalt Muse Glimmer on 16 GB Blackwell must run KV downgrade & context fitting against eff_free_mib
        rtx5070ti = {"index": 0, "name": "NVIDIA GeForce RTX 5070 Ti", "vendor": "nvidia", "mem_total": 16303.0, "mem_free": 15000.0, "compute_major": 12}
        p_max_ctx = vram.plan_fit(
            Config(model="muse-glimmer-basalt", context_size=1_048_576, basalt_kv="nvfp4", vision=False, fit_context=True),
            "muse-glimmer-basalt", rtx5070ti, host_ram_gib=64.0,
        )
        self.assertTrue(p_max_ctx["ok"], p_max_ctx.get("error"))
        self.assertTrue(p_max_ctx["muse_offload"])
        self.assertLess(p_max_ctx["context"], 1_048_576)
        self.assertGreaterEqual(p_max_ctx["context"], 131_072)
        self.assertLessEqual(p_max_ctx["needed_gib"], p_max_ctx["free_gib"])

        # Auto KV on 16 GB Blackwell requesting 1M downgrades INT8 -> NVFP4 and fits context within free VRAM
        p_auto_1m = vram.plan_fit(
            Config(model="muse-glimmer-basalt", context_size=1_048_576, basalt_kv="auto", vision=False, fit_context=True),
            "muse-glimmer-basalt", rtx5070ti, host_ram_gib=64.0,
        )
        self.assertTrue(p_auto_1m["ok"], p_auto_1m.get("error"))
        self.assertEqual(p_auto_1m["basalt_kv_effective"], "nvfp4")
        self.assertTrue(p_auto_1m["kv_downgraded"])
        self.assertLess(p_auto_1m["context"], 1_048_576)
        self.assertLessEqual(p_auto_1m["needed_gib"], p_auto_1m["free_gib"])

        # 16 GB Blackwell with < 12.84 GiB base footprint free fails cleanly even above min_free_mib (11,000 MiB)
        rtx5070ti_crowded = dict(rtx5070ti, mem_free=11500.0)
        p_crowded = vram.plan_fit(
            Config(model="muse-glimmer-basalt", basalt_kv="auto", vision=False),
            "muse-glimmer-basalt", rtx5070ti_crowded, host_ram_gib=64.0,
        )
        self.assertFalse(p_crowded["ok"])
        self.assertIn("VRAM", p_crowded["error"])

    def test_split_gguf_sums_all_shards_and_preserves_shard_bytes(self) -> None:
        # BH-014: Complete split Shard 1 sums bytes/gb across all shards 1..N while keeping shard_bytes for single-file matching.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = root / "BigModel-Q4_K_M-00001-of-00003.gguf"
            s2 = root / "BigModel-Q4_K_M-00002-of-00003.gguf"
            s3 = root / "BigModel-Q4_K_M-00003-of-00003.gguf"
            single = root / "SingleModel-Q4_K_M.gguf"

            base_kv = [
                ("general.architecture", 8, _gguf_str("llama")),
                ("general.name", 8, _gguf_str("BigModel")),
            ]
            _write_gguf_v3(s1, base_kv, pad_to=1000)
            _write_gguf_v3(s2, [("split.no", 4, struct.pack("<I", 1))], pad_to=2000)
            _write_gguf_v3(single, base_kv, pad_to=1500)

            # Before shard 3 exists, split is incomplete -> bytes == shard_bytes == 1000
            partial = gguf_meta.inspect_gguf(s1)
            self.assertIsNotNone(partial)
            self.assertEqual(partial["bytes"], 1000)
            self.assertEqual(partial["shard_bytes"], 1000)

            # Once shard 3 appears, cached inspect_gguf refreshes total bytes across shards 1..3
            _write_gguf_v3(s3, [("split.no", 4, struct.pack("<I", 2))], pad_to=3000)
            complete = gguf_meta.inspect_gguf(s1)
            self.assertIsNotNone(complete)
            self.assertEqual(complete["bytes"], 6000)
            self.assertEqual(complete["shard_bytes"], 1000)
            self.assertEqual(complete["gb"], round(6000 / 1e9, 2))

            # Non-first shard keeps its own size
            meta_s2 = gguf_meta.inspect_gguf(s2)
            self.assertIsNotNone(meta_s2)
            self.assertEqual(meta_s2["bytes"], 2000)
            self.assertEqual(meta_s2["shard_bytes"], 2000)

            # LocalLibrary exposes full split bytes on the model and still matches single-shard size via find_file_match
            lib = gguf_meta.scan_local_library([root])
            by_name = {m["filename"]: m for m in lib.models}
            self.assertEqual(set(by_name), {s1.name, single.name})
            self.assertEqual(by_name[s1.name]["bytes"], 6000)
            self.assertEqual(by_name[s1.name]["shard_bytes"], 1000)
            self.assertEqual(by_name[single.name]["bytes"], 1500)
            self.assertEqual(by_name[single.name]["shard_bytes"], 1500)
            self.assertEqual(lib.find_file_match(s1.name, 1000), s1.resolve())
            self.assertIsNone(lib.find_file_match(s1.name, 9999))
            self.assertEqual(lib.find_file_match(single.name, 1500), single.resolve())

    def test_malformed_and_array_typed_ggufs_do_not_crash(self) -> None:
        # BH-054: Malformed seeks, nested arrays, zero/array alignment, and array-typed int keys must not raise.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Huge uint64 string length in a skipped key -> would raise OverflowError on seek
            huge_str = root / "huge_str.gguf"
            _write_gguf_v3(huge_str, [("custom.junk", 8, struct.pack("<Q", (1 << 64) - 1))])
            self.assertIsNone(gguf_meta.inspect_gguf(huge_str))
            self.assertEqual(gguf_meta.cpu_only_tensor_bytes(huge_str), 0)

            # 2. Huge scalar array count -> would raise OverflowError on seek
            huge_arr = root / "huge_arr.gguf"
            _write_gguf_v3(huge_arr, [("custom.arr", 9, struct.pack("<IQ", 10, (1 << 62)))])
            self.assertIsNone(gguf_meta.inspect_gguf(huge_arr))
            self.assertEqual(gguf_meta.cpu_only_tensor_bytes(huge_arr), 0)

            # 3. Huge string array count -> would hang / seek past EOF
            huge_sarr = root / "huge_sarr.gguf"
            _write_gguf_v3(huge_sarr, [("custom.sarr", 9, struct.pack("<IQ", 8, (1 << 50)))])
            self.assertIsNone(gguf_meta.inspect_gguf(huge_sarr))
            self.assertEqual(gguf_meta.cpu_only_tensor_bytes(huge_sarr), 0)

            # 4. Deeply nested arrays (et == 9) -> would raise RecursionError
            nested = root / "nested_arr.gguf"
            depth = 1500
            nested_payload = struct.pack("<IQ", 9, 1) * depth + struct.pack("<IQ", 4, 0)
            _write_gguf_v3(nested, [("custom.nested", 9, nested_payload)])
            self.assertIsNone(gguf_meta.inspect_gguf(nested))
            self.assertEqual(gguf_meta.cpu_only_tensor_bytes(nested), 0)

            # 5. Zero and array-typed general.alignment in cpu_only_tensor_bytes
            zero_align = root / "zero_align.gguf"
            _write_gguf_v3(zero_align, [("general.alignment", 4, struct.pack("<I", 0))])
            self.assertEqual(gguf_meta.cpu_only_tensor_bytes(zero_align), 0)

            arr_align = root / "arr_align.gguf"
            _write_gguf_v3(arr_align, [("general.alignment", 9, struct.pack("<IQI", 4, 1, 32))])
            self.assertEqual(gguf_meta.cpu_only_tensor_bytes(arr_align), 0)

            # 6. Array-typed integer metadata keys in inspect_gguf (file_type, split.no, block_count)
            arr_meta = root / "arr_meta.gguf"
            _write_gguf_v3(arr_meta, [
                ("general.architecture", 8, _gguf_str("llama")),
                ("general.file_type", 9, struct.pack("<IQI", 4, 1, 15)),
                ("split.no", 9, struct.pack("<IQI", 4, 1, 0)),
                ("llama.block_count", 9, struct.pack("<IQI", 4, 1, 32)),
                ("llama.embedding_length", 9, struct.pack("<IQI", 4, 1, 4096)),
            ])
            info = gguf_meta.inspect_gguf(arr_meta)
            self.assertIsNotNone(info)
            self.assertEqual(info["split_no"], 0)
            self.assertEqual(info["quant"], "GGUF")
            self.assertEqual(info["geometry"]["block_count"], 32)

        # 7. Direct geometry_from_meta with non-scalar/invalid values must not raise TypeError/ZeroDivisionError
        geom = gguf_meta.geometry_from_meta({
            "general.architecture": "llama",
            "llama.block_count": [32],
            "llama.embedding_length": "bad",
            "llama.attention.head_count": 0,
            "llama.attention.head_count_kv": ["bad", None],
        })
        self.assertEqual(geom.block_count, 32)
        self.assertEqual(geom.full_kv_heads, 8)

    def test_generic_hybrid_gguf_counts_nonzero_kv_layers(self) -> None:
        # BH-057: Hybrid local GGUFs with 0s in per-layer head_count_kv must count only non-zero attention layers.
        kvh_4x = [4 if i % 4 == 3 else 0 for i in range(40)]
        geom_hybrid = gguf_meta.geometry_from_meta({
            "general.architecture": "qwen35_hybrid",
            "qwen35_hybrid.block_count": 40,
            "qwen35_hybrid.embedding_length": 4096,
            "qwen35_hybrid.attention.head_count": 16,
            "qwen35_hybrid.attention.head_count_kv": kvh_4x,
            "qwen35_hybrid.attention.key_length": 128,
            "qwen35_hybrid.context_length": 262_144,
        })
        self.assertEqual(geom_hybrid.block_count, 40)
        self.assertEqual(geom_hybrid.n_full_kv_layers, 10)
        self.assertEqual(geom_hybrid.full_kv_heads, 4)

        geom_dense = gguf_meta.geometry_from_meta({
            "general.architecture": "llama",
            "llama.block_count": 40,
            "llama.embedding_length": 4096,
            "llama.attention.head_count": 16,
            "llama.attention.head_count_kv": [4] * 40,
            "llama.attention.key_length": 128,
            "llama.context_length": 262_144,
        })
        self.assertEqual(geom_dense.n_full_kv_layers, 40)
        self.assertEqual(
            vram.gemma_kv_bytes_per_token(geom_dense, "f16", "f16", include_f16_extra=False),
            4 * vram.gemma_kv_bytes_per_token(geom_hybrid, "f16", "f16", include_f16_extra=False),
        )

        # 8x hybrid (8 attention layers out of 64)
        kvh_8x = [2 if i % 8 == 7 else 0 for i in range(64)]
        geom_8x = gguf_meta.geometry_from_meta({
            "general.architecture": "jamba_hybrid",
            "jamba_hybrid.block_count": 64,
            "jamba_hybrid.attention.head_count_kv": kvh_8x,
        })
        self.assertEqual(geom_8x.n_full_kv_layers, 8)
        self.assertEqual(geom_8x.full_kv_heads, 2)

    def test_gemma4_canonical_template_turn_framing_and_balanced_braces(self) -> None:
        # BH-053: Verify canonical Gemma 4 template turn framing, content ordering, and balanced declaration braces.
        tpl_path = Path(__file__).resolve().parent.parent / "ai_station" / "templates" / "gemma4-canonical-2026-07-09.jinja"
        src = tpl_path.read_text(encoding="utf-8")
        self.assertIn("Published: 2026-07-09", src)
        self.assertIn("prev_message_type == 'tool_response' and enable_thinking", src)
        self.assertIn("set ns.prev_message_type = None", src)

        try:
            import jinja2
        except ImportError:
            return

        env = jinja2.Environment()
        tmpl = env.from_string(src)

        def _render(messages, *, tools=None, enable_thinking=True, add_generation_prompt=True):
            return tmpl.render(
                bos_token="<bos>",
                messages=messages,
                tools=tools,
                enable_thinking=enable_thinking,
                add_generation_prompt=add_generation_prompt,
            )

        # 1. format_function_declaration: omitted params['type'] & non-OBJECT / omitted response['type'] keep balanced braces
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a key",
                    "parameters": {
                        "properties": {"key": {"type": "string", "description": "Key name"}},
                        "required": ["key"],
                    },
                    "response": {"description": "Found value", "type": "string"},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Ping host",
                    "parameters": {"properties": {"host": {"type": "string"}}},
                    "response": {"description": "Status text"},
                },
            },
        ]
        rendered_tools = _render([{"role": "user", "content": "hi"}], tools=tools, enable_thinking=False)
        for decl in rendered_tools.split("<|tool>")[1:]:
            body = decl.split("<tool|>", 1)[0]
            self.assertEqual(body.count("{"), body.count("}"), body)
            self.assertNotIn(",}", body)
        self.assertIn('parameters:{properties:{key:{description:<|"|>Key name<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>key<|"|>]}', rendered_tools)
        self.assertIn('response:{description:<|"|>Found value<|"|>,type:<|"|>STRING<|"|>}', rendered_tools)
        self.assertIn('response:{description:<|"|>Status text<|"|>}', rendered_tools)

        # 2. OpenAI assistant with BOTH content and tool_calls followed by role:tool + add_generation_prompt=True
        msgs_openai = [
            {"role": "user", "content": "Check Berlin weather."},
            {
                "role": "assistant",
                "content": "Let me check that.",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Berlin"}}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "15C sunny"},
        ]
        out_think = _render(msgs_openai, enable_thinking=True, add_generation_prompt=True)
        self.assertLess(out_think.index("Let me check that."), out_think.index("<|tool_call>"))
        self.assertNotIn("<turn|>\n<|channel>thought\n", out_think)
        self.assertTrue(out_think.endswith("<tool_response|><|channel>thought\n"), out_think)
        self.assertEqual(out_think.count("<|turn>"), out_think.count("<turn|>") + 1)

        out_nothink = _render(msgs_openai, enable_thinking=False, add_generation_prompt=True)
        self.assertLess(out_nothink.index("Let me check that."), out_nothink.index("<|tool_call>"))
        self.assertTrue(out_nothink.endswith("<tool_response|>"), out_nothink)
        self.assertEqual(out_nothink.count("<|turn>"), out_nothink.count("<turn|>") + 1)

        # 3. Legacy embedded tool_responses with final content closes turn and reopens <|turn>model\n on generation prompt
        msgs_legacy = [
            {"role": "user", "content": "Check Berlin weather."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Berlin"}}}
                ],
                "tool_responses": [{"name": "get_weather", "response": "15C sunny"}],
                "content": "It is 15C and sunny.",
            },
        ]
        out_legacy = _render(msgs_legacy, enable_thinking=True, add_generation_prompt=True)
        self.assertLess(out_legacy.index("<tool_response|>"), out_legacy.index("It is 15C and sunny."))
        self.assertTrue(out_legacy.endswith("It is 15C and sunny.<turn|>\n<|turn>model\n"), out_legacy)
        self.assertEqual(out_legacy.count("<|turn>"), out_legacy.count("<turn|>") + 1)

        out_legacy_nt = _render(msgs_legacy, enable_thinking=False, add_generation_prompt=True)
        self.assertTrue(out_legacy_nt.endswith("It is 15C and sunny.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"), out_legacy_nt)
        self.assertEqual(out_legacy_nt.count("<|turn>"), out_legacy_nt.count("<turn|>") + 1)


if __name__ == "__main__":
    unittest.main()
