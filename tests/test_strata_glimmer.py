"""Native Strata Glimmer profiles, runtime selection and isolated launches."""

import json
from pathlib import Path
import unittest
from unittest import mock

from ai_station import autotune, catalog, measured, model_pool, provision, settings, supervisor, vram
from ai_station.config import Config
from ai_station.engines import glimmer, strata
from tests.isolation import isolated_env


AMPERE = {"index": 1, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 3080 Ti",
          "uuid": "GPU-test-ampere", "mem_total": 12288, "mem_free": 11865}
BIG = dict(AMPERE, name="NVIDIA GeForce RTX 4090", index=0, mem_total=24576, mem_free=22528)
ATOMIC = "muse-glimmer-strata-atomic-iq3"


def _file(path: Path, content: str = "test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _install(root, pkg):
    control = root / "engine" / f"strata-control-{glimmer.CONTROL}"
    _file(strata.control_python(control))
    _file(control / "serve" / "server.py")
    _file(control / "strata_control" / "qwen4_family.py")
    _file(control / "strata_control" / "glimmer_family.py")
    engine = strata.engine_install_dir(root, pkg)
    _file(engine / pkg["exe"])
    _file(engine / "engine-component.json", json.dumps({"version": glimmer.VERSION}))


class GlimmerTests(unittest.TestCase):
    def test_pinned_packages_have_distinct_runtime_paths(self):
        for (platform, backend, variant), base in strata.ENGINE_PACKAGES.items():
            with self.subTest(platform=platform, backend=backend, variant=variant):
                pkg = glimmer.package(base)
                self.assertEqual(strata.control_version(pkg), glimmer.CONTROL)
                self.assertRegex(pkg["sha256"], r"^[a-f0-9]{64}$")
                self.assertGreater(pkg["size"], 0)
                self.assertTrue(pkg["url"].endswith("/" + pkg["asset"]))
                self.assertIn(f"strata-glimmer-{glimmer.VERSION}-{platform}", pkg["asset"])
                self.assertIn("glimmer", strata.engine_install_dir(Path("work"), pkg).parts)
                self.assertNotEqual(strata.engine_install_dir(Path("work"), base), strata.engine_install_dir(Path("work"), pkg))

    def test_planner_distinguishes_gpu_memory_and_model(self):
        cfg = Config(model=ATOMIC, slots=1, vision=True, second_gpu=True, strata_loop="t2")
        plan = vram.plan_fit(cfg, ATOMIC, AMPERE, second_card=BIG)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["strata_route"], "glimmer")
        self.assertEqual(plan["context"], 131072)
        self.assertFalse(plan["split"])
        self.assertTrue(plan["drafter_dropped"])
        self.assertEqual(plan["vision_mode"], "cpu")
        self.assertEqual(vram.plan_fit(cfg, ATOMIC, BIG)["spec_type"], "dflash2")
        self.assertEqual(vram.plan_fit(Config(), "muse-glimmer-strata-iq2xs", AMPERE)["spec_type"], "dflash2")
        self.assertEqual(plan["offload_gib"], 0)
        larger = vram.plan_fit(cfg, "muse-glimmer-strata-atomic-iq3s", AMPERE)
        self.assertTrue(larger["ok"])
        self.assertIn("Dense layers", larger["warnings"][0])
        self.assertIn("RAM offload", vram.describe_plan(larger))
        self.assertGreater(vram.plan_fit(Config(), "muse-glimmer-strata-atomic-iq4xs", AMPERE)["offload_gib"], 0)
        self.assertFalse(vram.plan_fit(cfg, ATOMIC, dict(AMPERE, mem_free=1024))["ok"])
        self.assertFalse(vram.plan_fit(cfg, ATOMIC, dict(AMPERE, name="Intel Arc", vendor="intel"))["ok"])
        self.assertFalse(vram.plan_fit(cfg, "muse-glimmer-basalt-atomic", AMPERE)["ok"])
        amd = dict(BIG, vendor="amd", name="AMD Radeon RX 7900 XTX")
        self.assertEqual(vram.plan_fit(cfg, ATOMIC, amd)["strata_backend"], "hip")

    def test_atomic_preset_on_12gb_cuda_keeps_one_card_and_leaves_amd_alone(self):
        def preset(card):
            profiles = autotune.build_muse_profiles(Config(), card, all_gpus=[card, BIG])
            return next(profile for profile in profiles if profile["id"] == "muse_uncensored")

        chosen = preset(AMPERE)
        self.assertEqual(chosen["model_id"], ATOMIC)
        self.assertEqual(catalog.resolve_model_id("muse-strata-atomic"), ATOMIC)
        self.assertEqual(chosen["plan"]["context"], 131072)
        self.assertFalse(chosen["patch"]["second_gpu"])
        self.assertTrue(chosen["plan"]["drafter_dropped"])
        amd = dict(AMPERE, name="AMD Radeon RX 6700 XT", vendor="amd")
        self.assertEqual(preset(amd)["model_id"], "muse-glimmer-uncensored-iq2")

    def test_glimmer_requires_matching_control_module_and_engine_version(self):
        with isolated_env() as root:
            pkg = glimmer.package(strata.select_engine_package(AMPERE))
            _install(root, pkg)
            control, engine, _, _ = strata.resolve_runtime(root, pkg)
            (control / "strata_control" / "glimmer_family.py").unlink()
            _file(engine / "engine-component.json", '{"version": "0.1.89"}')
            self.assertEqual(strata.resolve_runtime(root, pkg)[:2], (None, None))

    def test_qwen_install_does_not_make_glimmer_ready_or_download_ple(self):
        with isolated_env() as root:
            cfg = Config(storage_dir=str(root), model=ATOMIC)
            pkg = strata.select_engine_package(AMPERE)
            _file(strata.engine_install_dir(root, pkg) / strata.main_engine_exe_name())
            _file(strata.engine_install_dir(root, pkg) / "engine-component.json", "{}")
            status = provision.check_installation(cfg, ATOMIC, "cuda", card=AMPERE)
            self.assertFalse(status["engine_ready"])
            self.assertFalse(status["assets"]["shape_engine_ready"])
            self.assertEqual([x["key"] for x in status["missing"]], ["muse_target_unc_iq3"])
            self.assertEqual(status["missing_bytes"], catalog.MODELS[ATOMIC]["bytes"] +
                             strata.CONTROL_ASSETS[glimmer.CONTROL][strata.current_platform()][1] +
                             glimmer.package(pkg)["size"])
            missing = provision.check_installation(cfg, ATOMIC, "cuda", card=BIG)["missing"]
            self.assertEqual([x["role"] for x in missing], ["target", "drafter"])

    def test_setup_reuses_sibling_and_starts_with_selected_gpu_and_tokenizer(self):
        with isolated_env() as root:
            sibling = root / "sibling"
            cfg = Config(storage_dir=str(root), model=ATOMIC, scan_dirs=[str(sibling)],
                         glimmer_kv="q4_1", reasoning_effort="max", strata_loop="t2")
            cfg._pool_run_config_path = root / "run.json"
            pkg = glimmer.package(strata.select_engine_package(AMPERE))
            _install(root, pkg)
            art = catalog.MUSE_ARTIFACTS["muse_target_unc_iq3"]
            target = _file(sibling / art["local"])
            with mock.patch.dict(art, bytes=4), mock.patch.object(provision, "download_gguf_artifact") as download:
                status = provision.provision_model(cfg, ATOMIC, "cuda", card=AMPERE)
                self.assertTrue(status["ready"], status.get("missing"))
                download.assert_not_called()
                launch = supervisor.build_launch_spec(cfg, ATOMIC, "cuda", AMPERE)
                self.assertTrue(launch["ok"], launch.get("error"))
                profile = json.loads(cfg._pool_run_config_path.read_text(encoding="utf-8"))
                self.assertEqual(profile["arch"], "muse-glimmer")
                # Windows runners may provide an 8.3 TEMP path. The launch profile uses absolute, resolved paths.
                self.assertEqual(profile["args"], ["--model", str(target.resolve()), "--ctx", "131072",
                                                   "--parallel", "1", "--kv", "q4_1"])
                self.assertEqual(profile["reasoning_effort"], "xhigh")
                self.assertNotIn("qwen4_mtp", profile)
                self.assertEqual(profile["gpu"], 1)
                self.assertEqual(profile["env"]["CUDA_VISIBLE_DEVICES"], AMPERE["uuid"])
                self.assertEqual(launch["env"]["CUDA_VISIBLE_DEVICES"], AMPERE["uuid"])
                self.assertEqual([p.resolve() for p in model_pool.weight_paths(launch["assets"])], [target.resolve()])
                items = {item["id"]: item for item in provision.build_catalog(cfg, AMPERE)}
                self.assertTrue(items[ATOMIC]["ready"])
                self.assertFalse(items["qwen4-strata-compact"]["engine_ready"])
                self.assertTrue(Path(profile["tokenizer"]).is_relative_to(root.resolve() / "engine"))
                self.assertEqual(list(sibling.iterdir()), [target])
                self.assertFalse(supervisor.build_launch_spec(cfg, ATOMIC, "cuda", AMPERE, require_split=True)["ok"])
                target.write_bytes(b"x")
                self.assertFalse(provision.check_installation(cfg, ATOMIC, "cuda", card=AMPERE)["ready"])

    def test_sidecars_settings_and_autotune(self):
        with isolated_env() as root:
            cfg = Config(storage_dir=str(root), model=ATOMIC, vision=True, slots=2, context_size=32768)
            _install(root, glimmer.package(strata.select_engine_package(BIG)))
            with mock.patch.object(provision, "find_gguf_artifact", side_effect=lambda c, k, lib: root / k):
                launch = supervisor.build_launch_spec(cfg, ATOMIC, "cuda", BIG)
            self.assertTrue(launch["ok"], launch.get("error"))
            profile = launch["run_config"]
            self.assertIn("--draft", profile["args"])
            self.assertIn("--mmproj", profile["args"])
            self.assertEqual(profile["glimmer_draft"], str((root / "glimmer_drafter").resolve()))
            self.assertEqual(profile["glimmer_mmproj"], str((root / "glimmer_mmproj").resolve()))
            self.assertEqual(len(model_pool.weight_paths(launch["assets"])), 3)
            self.assertIn("q4_1", settings.export_settings(cfg)["choices"]["glimmer_kv"])
            self.assertEqual(settings.coerce_patch({"glimmer_kv": "q8_0"}), {"glimmer_kv": "q8_0"})
            tuned = autotune.compute_autotune(cfg, ATOMIC, AMPERE, mode="max_speed")
            self.assertEqual(tuned["plan"]["context"], 32768)
            self.assertNotIn("strata_ple", tuned["patch"])
            trials = list(measured.candidates(cfg, ATOMIC, "strata", 4, 131072))
            self.assertIn({"glimmer_kv": "q4_1"}, trials)
            self.assertFalse(any("strata_kv" in t for t in trials))
