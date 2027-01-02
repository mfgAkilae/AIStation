"""Placement, idle-only eviction, routing and memory lifetime checks without CUDA."""

import http.client
import io
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from ai_station import app, hardware, model_pool as mp, pool_control, vram, weight_cache
from ai_station.engines import llamacpp, qwen4, strata
from ai_station.config import Config
from ai_station.supervisor import Supervisor
from ai_station.weight_cache import WeightCache
from tests.isolation import isolate


MAIN = "qwen4-basalt"
GEMMA = "gemma4-31b-q4xl-32g"
CARDS = [
    dict(index=0, uuid="GPU-main", name="NVIDIA GeForce RTX 5090", vendor="nvidia",
         mem_free=30000, mem_total=32607),
    dict(index=1, uuid="GPU-helper", name="NVIDIA GeForce RTX 3080 Ti", vendor="nvidia",
         mem_free=11000, mem_total=12288),
]


RADEON = dict(index=2, vendor="amd", name="AMD Radeon RX 6800 XT", mem_total=16384,
              mem_free=15000, pool_device=True)


class MultiVendorTests(unittest.TestCase):
    def test_inventory_preserves_cuda_indices_and_reindexes_drm(self):
        with patch.object(hardware, "_query_nvidia", return_value=CARDS), patch.object(
            hardware, "_query_windows", return_value=[dict(RADEON, index=0)]
        ), patch.object(hardware, "query_linux_sysfs", return_value=[dict(RADEON, index=0)]):
            cards = mp.pool_cards()
        self.assertEqual(list(cards), [0, 1, 2])
        self.assertEqual(cards[2]["vendor"], "amd")
        self.assertEqual(mp.placement(mp.Route(GEMMA, (2,)), 512, cards)[0]["mem_free"], 14488)
        for props in ({"mem_free": None}, {"memory_estimated": True}):
            with self.assertRaises(RuntimeError):
                mp.placement(mp.Route(GEMMA, (2,)), 512, {2: dict(RADEON, **props)})

    def test_device_matching_is_unique_and_backend_specific(self):
        listing = "Vulkan0: NVIDIA GeForce RTX 5090 (32768 MiB)\nVulkan1: AMD Radeon RX 6800 XT (16384 MiB)\n"
        with patch.object(llamacpp.subprocess, "run") as run:
            run.return_value = Mock(stdout=listing, stderr="", returncode=0)
            self.assertEqual(llamacpp.resolve_ggml_device(Path(__file__), RADEON, "vulkan"), "Vulkan1")
            run.return_value.stdout += "Vulkan2: AMD Radeon RX 6800 XT (16384 MiB)\n"
            self.assertIsNone(llamacpp.resolve_ggml_device(Path(__file__), RADEON, "vulkan"))
            self.assertIsNone(llamacpp.resolve_ggml_device(Path(__file__), RADEON, "rocm"))

    def test_amd_catalog_excludes_basalt_and_uses_rocm_fallback(self):
        from ai_station.gguf_meta import LocalLibrary
        def check(cfg, mid, backend, library, **kwargs):
            self.assertNotEqual(mid, MAIN)
            return {"ready": mid == GEMMA and backend == "rocm", "assets": {}}
        with patch.object(mp.provision, "check_installation", side_effect=check):
            routes = mp.installed_routes(Config(), LocalLibrary(), {2: RADEON})
        self.assertEqual(set(routes), {GEMMA})

    @patch.object(mp.supervisor, "build_launch_spec")
    def test_amd_runtime_selection_and_isolation(self, build):
        cfg = Config()
        build.side_effect = [
            {"ok": False, "error": "Vulkan unavailable"},
            dict(ok=True, assets={}, engine="llama_gemma", env={}, cmd=["server", "--device", "ROCm0"],
                 plan={"needed_gib": 8}),
        ]
        launch = mp.prepare(cfg, mp.Route(GEMMA, (2,)), None, [RADEON], 512)
        self.assertEqual([call.args[2] for call in build.call_args_list], ["vulkan", "rocm"])
        self.assertEqual(cfg.backend, "rocm")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", launch["env"])
        build.side_effect = None
        build.return_value = dict(ok=True, assets={}, engine="llama_gemma", env={}, cmd=["server"],
                                  plan={"needed_gib": 8})
        with self.assertRaisesRegex(RuntimeError, "uniquely"):
            mp.prepare(Config(), mp.Route(GEMMA, (2,)), None, [RADEON], 512)
        with self.assertRaisesRegex(RuntimeError, "two NVIDIA"):
            mp.prepare(Config(), mp.Route(GEMMA, (0, 2)), None, [CARDS[0], RADEON], 512)

    @patch.object(mp.supervisor, "build_launch_spec")
    def test_strata_hip_device_choice_and_no_llama_flags(self, build):
        route = mp.Route("qwen4-strata-compact", (2,))
        build.return_value = dict(ok=True, assets={}, engine="strata", env={}, cmd=["strata-runner"],
                                  plan={"needed_gib": 12, "strata_backend": "hip"})
        launch = mp.prepare(Config(), route, None, [RADEON], 512)
        # HIP numbers a Ryzen's integrated Radeon as device 0, and Strata never overrides a named device.
        self.assertNotIn("HIP_VISIBLE_DEVICES", launch["env"])
        self.assertEqual(launch["cmd"], ["strata-runner"])
        # With several usable cards the engine's own list names the device, in its own numbering.
        listing = ("device 0: AMD Radeon(TM) Graphics\n  arch gfx1036, 8.0 GiB, wave32\n  cannot run: not compiled for it\n"
                   "device 1: AMD Radeon RX 9070 XT\n  arch gfx1201, 16.0 GiB, wave32\n"
                   "device 2: AMD Radeon RX 6800 XT\n  arch gfx1030, 16.0 GiB, wave32\n")
        several = dict(RADEON, strata_hip_cards=2)
        build.return_value["assets"] = {"engine_path": "engine"}
        build.return_value["plan"]["strata_pkg"] = {"archs": ("gfx1030",)}
        with patch.object(strata.subprocess, "run", return_value=Mock(stdout=listing)) as run:
            for text in (listing, listing.replace("AMD Radeon RX 6800 XT", "AMD Radeon Graphics")):  # Else by architecture.
                run.return_value.stdout = text
                build.return_value["env"] = {}
                launch = mp.prepare(Config(), route, None, [several], 512)
                self.assertEqual(launch["env"], {"HIP_VISIBLE_DEVICES": "2"})
            build.return_value["env"] = {"HIP_VISIBLE_DEVICES": "1"}  # The user's own choice.
            self.assertEqual(mp.prepare(Config(), route, None, [several], 512)["env"], {"HIP_VISIBLE_DEVICES": "1"})
            build.return_value["env"] = {}
            twin = listing.replace("RX 9070 XT", "RX 6800 XT")
            for text, error in ((twin, r"RX 6800 XT \(gfx1201\), AMD Radeon RX 6800 XT \(gfx1030\)"), ("", "use: none")):
                run.return_value.stdout = text
                with self.assertRaisesRegex(RuntimeError, error):
                    mp.prepare(Config(), route, None, [several], 512)

    @patch.object(mp.supervisor, "build_launch_spec")
    def test_rounded_plans_still_fit_the_card_they_fill(self, build):
        route = mp.Route("qwen4-strata-compact", (2,))
        for free, fits in ((10548, True), (10525, True), (10490, False)):  # 10.3 GiB is 10547 MiB
            with self.subTest(free):
                build.return_value = dict(ok=True, assets={}, engine="strata", env={}, cmd=["strata-runner"],
                                          plan={"needed_gib": 10.3, "strata_backend": "hip"})
                if fits:
                    mp.prepare(Config(), route, None, [dict(RADEON, mem_free=free)], 512)
                else:
                    with self.assertRaisesRegex(RuntimeError, "Plan needs 10547 MiB VRAM, only 10490"):
                        mp.prepare(Config(), route, None, [dict(RADEON, mem_free=free)], 512)
        build.return_value["plan"] = {"needed_mib": 10526, "strata_backend": "hip"}
        with self.assertRaisesRegex(RuntimeError, "Plan needs"):
            mp.prepare(Config(), route, None, [dict(RADEON, mem_free=10525)], 512)


class PlacementTests(unittest.TestCase):
    def test_catalog_discovery_snapshot_expires_after_each_scan(self):
        from ai_station import config
        with patch.object(config, "_scan_sibling_assets", side_effect=[{}, {"model_dirs": []}]) as scan:
            with config.catalog_scan():
                self.assertEqual(config.discover_sibling_assets(), {})
                self.assertEqual(config.discover_sibling_assets(), {})
                self.assertEqual(scan.call_count, 1)
            self.assertEqual(config.discover_sibling_assets(), {"model_dirs": []})

    def test_automatic_catalog_uses_installed_cuda_targets_only(self):
        from ai_station.gguf_meta import LocalLibrary
        lib = LocalLibrary(targets=[{"id": "local:tiny", "filename": "tiny.gguf", "path": "tiny.gguf"}])
        checked = []

        def check(cfg, mid, backend, library, **kwargs):
            self.assertEqual((cfg.backend, backend), ("cuda", "cuda"))
            checked.append(mid)
            return {"ready": mid in (MAIN, GEMMA, "local:tiny"),
                    "assets": {"runtime_backend": "vulkan" if mid == MAIN else "cuda"}}

        cfg = Config(backend="vulkan")
        with patch.object(mp.provision, "check_installation", side_effect=check):
            routes = mp.installed_routes(cfg, lib, {0: CARDS[0]})
        self.assertEqual(set(routes), {GEMMA, "local:tiny"})
        self.assertNotIn("qwen4-strata-compact", routes)
        self.assertEqual(cfg.backend, "vulkan")
        with self.assertRaises(ValueError):
            mp.parse_profile({"automatic": "yes"}, lib)

    def test_tuning_overrides_are_per_alias_and_validated(self):
        cfg = Config(model_settings={MAIN: {"context_size": 65536, "slots": 2}})
        common = {"model": MAIN, "gpus": [0]}
        profile = {"models": {"a": common, "b": dict(common, tuning={"context_size": 0, "slots": 1})}}
        routes, _, _ = mp.parse_profile(profile, None)
        a, b = [mp.worker_config(cfg, r, Path("private")).for_model(MAIN) for r in routes.values()]
        self.assertEqual((a.context_size, a.slots), (65536, 2))
        self.assertEqual((b.context_size, b.slots), (0, 1))
        for bad in (None, {"slots": True}, {"slots": 9}, {"context_size": 4096},
                    {"context_size": None}, {"context_size": 1048577}, {"extra_args": "--port"}):
            profile["models"]["b"]["tuning"] = bad
            with self.assertRaises(ValueError):
                mp.parse_profile(profile, None)

    def test_qwen4_explicit_context_reaches_command_and_plan(self):
        cfg = Config(model="qwen4-q4", context_size=16384, slots=2)
        plan = vram.plan_fit(cfg, cfg.model, CARDS[0])
        cmd, _ = qwen4.build_command(cfg, cfg.model, Path("server"), Path("models"), plan=plan)
        self.assertEqual(plan["context"], 16384)
        self.assertEqual(int(cmd[cmd.index("--ctx-size")+1]), plan["pool_context"])

    def test_dense_local_model_has_no_phantom_swa_allocation(self):
        geom = mp.catalog.geometry_for_model("local:dense", {"geometry": {
            "n_swa_kv_layers": 0, "swa_kv_heads": 0, "head_dim_swa": 0, "sliding_window": 0,
        }})
        self.assertEqual(vram.gemma_swa_fixed_gib(geom, "f16", "f16"), 0)

    def test_explicit_split_even_if_one_card_fits(self):
        cfg = Config(second_gpu=True, context_size=16384, kv_cache="nvfp4/nvfp4")
        plan = vram.plan_fit(cfg, GEMMA, CARDS[0], second_card=CARDS[1], require_split=True)
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["split"])
        self.assertNotIn("nvfp4", (plan["kv_k"], plan["kv_v"]))
        self.assertFalse(vram.plan_fit(cfg, GEMMA, CARDS[0], second_card=CARDS[1])["split"])

    def test_dynamic_profile(self):
        profile = {"models": {"a": {"model": MAIN, "gpus": [0]}}, "dynamic": True}
        with patch.object(hardware, "host_memory_gib", return_value=(65, 50)):
            self.assertEqual(mp.parse_profile(profile, None)[1], 32)
            self.assertEqual(mp.parse_profile(dict(profile, ram_gib=10), None)[1], 10)
        for override in (dict(dynamic=1), dict(idle_minutes=True), dict(idle_minutes=-1),
                         dict(idle_minutes=1441), dict(dynamic=False, idle_minutes=1)):
            self.assertRaises(ValueError, mp.parse_profile, dict(profile, **override), None)

    def test_profile_validation(self):
        for row in ({"gpus": []}, {"gpus": [True]}, {"gpus": [0, 0]}, {"gpus": [0, 1]},
                    {"gpus": [0], "ram": True}, {"gpus": [1], "model": "missing"},
                    {"gpus": [1], "args": "--gpu 0"}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                mp.parse_profile({"models": {MAIN: row}}, None)

    def test_no_fallback_to_unrequested_gpu(self):
        with patch.object(hardware, "pool_gpus", return_value=CARDS):
            self.assertRaises(RuntimeError, mp.placement, mp.Route(MAIN, (2,)), 512)
            self.assertRaises(RuntimeError, mp.placement, mp.Route(MAIN, (1,)), 12000)
            self.assertEqual(mp.placement(mp.Route(MAIN, (1,)), 500)[0]["mem_free"], 10500)
        with patch.object(hardware, "pool_gpus", return_value=[dict(CARDS[1], mem_free=None)]):
            self.assertRaises(RuntimeError, mp.placement, mp.Route(MAIN, (1,)), 512)

    def test_worker_settings_isolated(self):
        cfg = Config(lan=True, api_port=8003, model_settings={MAIN: {
            "second_gpu": True, "extra_env": "CUDA_VISIBLE_DEVICES=0", "slots": 2,
        }})
        worker = mp.worker_config(cfg, mp.Route(MAIN, (1,)), Path("private"))
        self.assertEqual(worker.bind_host, "127.0.0.1")
        self.assertFalse(worker.register_clients)
        self.assertNotEqual(worker.key_file_path, cfg.key_file_path)
        self.assertFalse(worker.for_model(MAIN).second_gpu)
        self.assertFalse(worker.extra_env)
        self.assertEqual(worker.for_model(MAIN).slots, 2)
        self.assertTrue(cfg.lan)
        self.assertTrue(cfg.model_settings[MAIN]["second_gpu"])

    @patch.object(mp.supervisor, "build_launch_spec")
    def test_uuid_order_and_capacity(self, build):
        launch = dict(ok=True, assets={}, engine="llama_gemma", env={"CUDA_VISIBLE_DEVICES": "0,1"},
                      cmd=["--fit-target", "768"], plan={"needed_gib": 35})
        build.return_value = launch
        mp.prepare(Config(), mp.Route(GEMMA, (1, 0)), None, CARDS[::-1], 512)
        self.assertEqual(launch["env"]["CUDA_VISIBLE_DEVICES"], "GPU-helper,GPU-main")
        self.assertTrue(build.call_args.kwargs["require_split"])
        self.assertIn("--tensor-split", launch["cmd"])
        self.assertEqual(launch["cmd"][1], "1280")
        self.assertNotIn("--fit", launch["cmd"])
        with self.assertRaisesRegex(RuntimeError, "available"):
            mp.prepare(Config(), mp.Route(GEMMA, (0,)), None, CARDS[:1], 512)

    @patch.object(mp.supervisor, "build_launch_spec")
    def test_prepare_adds_fast_llama_flags_without_overriding(self, build):
        cfg = Config()
        route = mp.Route(GEMMA, (0,))
        for os_name, engine, expect_none in (
            ("nt", "llama_local", True),
            ("nt", "llama_gemma", True),
            ("nt", "llama_qwen4", False),
            ("posix", "llama_gemma", False),
        ):
            with (self.subTest(os_name=os_name, engine=engine),
                  patch.object(hardware, "host_memory_gib", return_value=(64.0, 32.0)),
                  patch.object(mp.os, "name", os_name)):
                spec = dict(ok=True, assets={}, engine=engine, env={"CUDA_VISIBLE_DEVICES": "0"},
                            cmd=["llama-server"], plan={"needed_gib": 20})
                build.return_value = spec
                mp.prepare(cfg, route, None, CARDS[:1], 512)
                self.assertEqual(spec["cmd"][spec["cmd"].index("--fit") + 1], "off")
                if expect_none:
                    self.assertEqual(spec["cmd"][spec["cmd"].index("--load-mode") + 1], "none")
                else:
                    self.assertNotIn("--load-mode", spec["cmd"])

    def test_dynamic_worker_config_enables_basalt_ram_memory(self):
        cfg = Config(basalt_memory="auto")
        self.assertEqual(mp.worker_config(cfg, mp.Route(MAIN, (0,)), Path("private")).basalt_memory, "auto")
        self.assertEqual(mp.worker_config(cfg, mp.Route(MAIN, (0,)), Path("private"), dynamic=True).basalt_memory, "ram")

    @patch.object(mp.supervisor, "build_launch_spec")
    def test_basalt_peer_requires_supported_runtime(self, build):
        build.return_value = dict(ok=True, assets={}, engine="basalt", env={"CUDA_VISIBLE_DEVICES": "0"},
                                  cmd=["--gpu", "0"], plan={"needed_gib": 26})
        route = mp.Route("qwen4-basalt-mxfp8", (0, 1))
        with self.assertRaisesRegex(RuntimeError, "peer support"):
            mp.prepare(Config(), route, None, CARDS, 512)

    def test_q27_supported_and_expands_checkpoint_dir_weights(self):
        self.assertIn("q27", mp.SUPPORTED_ENGINES)
        self.assertEqual(mp.backends("qwen38-gittensor", "q27", CARDS[0], "auto"), ("cuda",))
        self.assertEqual(mp.backends("qwen38-gittensor", "q27", RADEON, "auto"), ())
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "q27-ckpt"
            ckpt.mkdir()
            shard1 = ckpt / "model-00001-of-00002.safetensors"
            shard2 = ckpt / "model-00002-of-00002.safetensors"
            readme = ckpt / "README.md"
            for p in (shard1, shard2, readme):
                p.write_bytes(b"data")
            paths = mp.weight_paths({"target_path": str(ckpt)})
            self.assertEqual(paths, (shard1, shard2))
        with patch.object(hardware, "host_memory_gib", return_value=(64.0, 32.0)), \
                patch.object(mp.supervisor, "build_launch_spec", return_value=dict(
                    ok=True, assets={}, engine="q27", env={"CUDA_VISIBLE_DEVICES": "0"},
                    cmd=["python", "q27_runner.py"], plan={"needed_gib": 20})):
            launch = mp.prepare(Config(), mp.Route("qwen38-gittensor", (0,)), None, CARDS[:1], 512)
        self.assertEqual(launch["env"]["CUDA_VISIBLE_DEVICES"], "GPU-main")


class PoolTests(unittest.TestCase):
    def setUp(self):
        isolate(self)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.file = root / "tiny.gguf"
        self.file.write_bytes(b"weights")
        cfg = Config(storage_dir=str(root))
        profile = {"ram_gib": 1, "models": {
            "main": {"model": MAIN, "gpus": [0], "ram": True},
            "other": {"model": GEMMA, "gpus": [0]},
            "helper": {"model": GEMMA, "gpus": [1]},
            "both": {"model": GEMMA, "gpus": [0, 1]},
        }}
        self.profile = profile
        self.pool = mp.Pool(cfg, profile, root)
        self.addCleanup(self.pool.close)
        for obj, attr, result in [
            (mp, "prepare", {"assets": {"target_path": str(self.file)}}),
            (hardware, "host_memory_gib", (64, 32)),
        ]:
            self.patch(obj, attr, return_value=result)
        self.patch(hardware, "pool_gpus", return_value=CARDS)
        self.patch(mp.supervisor, "Supervisor", side_effect=self.worker)
        self.pin = self.patch(weight_cache, "_pin")

    def patch(self, obj, attr, **kwargs):
        p = patch.object(obj, attr, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    @staticmethod
    def worker(cfg, on_log_line=None):
        worker = Mock(config=cfg, state="running", api_model_id="backend-id")
        worker.start.return_value = worker.stop.return_value = (True, "")
        return worker

    def wait_parked(self, pool=None, timeout=2.0):
        pool = pool or self.pool
        with pool.changed:
            self.assertTrue(pool.changed.wait_for(lambda: not pool._park_queue and pool._parking_name is None, timeout))

    def dynamic_pool(self, capacity=1, dual=False):
        models = {n: {"model": GEMMA, "gpus": [0]} for n in ("a", "b", "c")}
        if dual:
            models.update(helper={"model": GEMMA, "gpus": [1]}, both={"model": GEMMA, "gpus": [0, 1]})
        pool = mp.Pool(self.pool.config, {"dynamic": True, "models": models, "idle_minutes": 1}, self.file.parent)
        self.addCleanup(pool.close)
        def placement(route, reserve, rows):
            cards = []
            for i in route.gpus:
                count = sum(i in slot.gpus for slot in pool.live.values())
                if count >= capacity and rows[i]["mem_free"] != rows[i]["mem_total"]:
                    raise RuntimeError("Not enough VRAM")
                cards.append(rows[i])
            return cards
        self.patch(mp, "placement", side_effect=placement)
        return pool

    def automatic_pool(self):
        routes = {mid: mp.Route(mid, ()) for mid in (MAIN, GEMMA)}
        self.patch(mp, "installed_routes", return_value=routes)
        pool = mp.Pool(self.pool.config, {"automatic": True}, self.file.parent)
        self.addCleanup(pool.close)
        self.assertEqual(pool.cache.budget, 32 * 2**30)
        self.assertFalse(pool.live)
        return pool

    def test_admission_uses_the_launch_of_the_version_that_took_over(self):
        other = self.file.with_name("other.gguf")
        other.write_bytes(b"x")
        launch = {"engine": "llama_gemma", "assets": {"target_path": str(other)}, "plan": {"slots": 3}, "cmd": []}

        def worker(cfg, on_log_line=None):
            made = self.worker(cfg)
            made.launch, made.notice = launch, "Running on b100"
            return made

        self.patch(mp.supervisor, "Supervisor", side_effect=worker)
        pool = self.dynamic_pool()
        with pool.lease("a"):
            slot = pool.live["a"]
            self.assertEqual(slot.plan["slots"], 3)
            self.assertEqual([p.name for p in slot.paths], ["other.gguf"])
            self.assertIn("Running on b100", [e["message"] for e in pool.events])

    def test_adaptive_reload_waits_for_idle_and_preserves_settings(self):
        pool = self.automatic_pool()
        with pool.lease(MAIN) as original:
            pool.live[MAIN].plan.update(slots=1, context=32768)
            with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, timeout=0, demand_context=1000):
                self.fail("An active worker cannot be resized")
            original.stop.assert_not_called()
        with pool.lease(MAIN, demand_context=1500) as parallel:
            self.assertIsNot(parallel, original)
            self.assertEqual((parallel.config.slots, parallel.config.context_size), (2, 8192))
            pool.live[MAIN].plan.update(slots=2, context=8192)
        with pool.lease(MAIN, demand_context=12000) as expanded:
            self.assertEqual(expanded.config.context_size, 16384)
        self.assertEqual((pool.config.slots, pool.config.context_size), (1, 0))
        pool.config.model_settings[MAIN] = {"slots": 2}
        self.assertIsNone(pool._auto_shape(MAIN, 5000))

    def test_adaptive_context_waits_for_partial_worker_to_drain(self):
        pool = self.automatic_pool()
        waiting = threading.Event()
        wait = pool.changed.wait

        def signal_wait(timeout):
            waiting.set()
            return wait(timeout)

        def expand():
            with pool.lease(MAIN, timeout=5, demand_context=12000) as worker:
                return worker

        with ThreadPoolExecutor(max_workers=1) as executor:
            with pool.lease(MAIN) as original:
                slot = pool.live[MAIN]
                slot.plan.update(slots=2, context=8192, adaptive_context=True)
                pool.router.demand.changed[MAIN] = time.monotonic()
                with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, timeout=0, demand_context=12000):
                    self.fail("Spare slot cannot fit this request")
                with patch.object(pool.changed, "wait", side_effect=signal_wait):
                    job = executor.submit(expand)
                    self.assertTrue(waiting.wait(2))
                    with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, timeout=0, demand_context=100):
                        self.fail("Later requests must not prevent the worker from draining")
                self.assertEqual(slot.active, 1)
                original.stop.assert_not_called()
            expanded = job.result(timeout=6)
        original.stop.assert_called_once()
        self.assertIsNot(expanded, original)
        self.assertEqual(expanded.config.context_size, 16384)
        self.assertFalse(pool._queue)
        self.assertEqual(pool.waiting[MAIN], 0)

    def test_sizing_uses_target_model_instead_of_selected_model_slots(self):
        pool = self.automatic_pool()
        pool.config.model = GEMMA
        pool.config.slots = 8
        pool.config.model_settings[MAIN] = {"context_size": 16384}
        pool.waiting[MAIN] = 2
        self.assertEqual(pool._auto_shape(MAIN, 1024), (2, 0))
        self.assertIsNone(pool._auto_shape(GEMMA, 1024))
        pool.waiting[MAIN] = 0

    def test_measured_trial_is_exclusive_and_replays_only_on_routed_start(self):
        from ai_station import benchmark
        pool = self.automatic_pool()
        pool.config.config_path = str(self.file.parent / "station.json")
        pool.tuner = mp.measured.Store(pool.config)
        device = mp.routing.gpu_id(CARDS[0])
        cancel = threading.Event()

        def prepare(cfg, *args):
            return dict(cmd=["server"], engine="basalt", engine_label="v1",
                        assets={"target_path": str(self.file)},
                        plan=dict(slots=cfg.slots, context=cfg.context_size or 32768))

        self.patch(mp, "prepare", side_effect=prepare)
        with pool.lease(MAIN):
            with self.assertRaises(benchmark.Cancelled), pool.tuning_trial(MAIN, device, {}, cancel):
                self.fail("Cannot start a trial while serving a request")
        with pool.tuning_trial(MAIN, device, {"slots": 2}, cancel) as (trial, key, shape):
            self.assertEqual(trial.plan["slots"], 2)
            with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, timeout=0):
                self.fail("A request cannot reuse a temporary worker")
            self.assertTrue(cancel.is_set())
        self.assertNotIn(MAIN, pool.live)
        self.assertIsNone(pool.starting)
        self.assertIsNone(pool._idle_cancel)
        pool.tuner.save(dict(scope=key, time=1, winners={"Coding": dict(
            patch={"slots": 2}, shape=shape, slots=2, context=32768)}))
        with pool.lease(MAIN, demand_context=1000, role="coding", required_gpu=device) as worker:
            self.assertEqual(worker.config.slots, 2)
            self.assertEqual(pool.live[MAIN].plan["measured_profile"], "Coding")
        self.assertEqual(pool.config.slots, 1)
        with pool.changed:
            pool._stop(MAIN)
        with pool.lease(MAIN, required_gpu=device) as worker:
            self.assertEqual(worker.config.slots, 1)

    def test_idle_tuning_waits_for_demand_and_skips_busy_gpu(self):
        from ai_station import benchmark
        pool = self.automatic_pool()
        station = Mock(config=pool.config)
        station.desktop_pool.pool = pool
        optimizer = benchmark.Optimizer(station)
        pool.tuner.not_before = 0
        device = mp.routing.gpu_id(CARDS[0])
        pool.tuner.pending[MAIN] = device
        with patch.object(pool.router, "devices", return_value={0: dict(CARDS[0], util=80)}) as devices, \
                patch.object(optimizer, "start") as start:
            optimizer.next_tune = 0
            self.assertFalse(optimizer._idle_tune(pool))
            devices.return_value[0]["util"] = 2
            with pool.lease(MAIN):
                optimizer.next_tune = 0
                self.assertFalse(optimizer._idle_tune(pool))
            optimizer.next_tune = 0
            self.assertFalse(optimizer._idle_tune(pool))
            pool.live[MAIN].last_used -= 200
            pool.live[MAIN].worker.engine_label = "A"
            optimizer.next_tune = 0
            self.assertTrue(optimizer._idle_tune(pool))
            start.assert_called_once_with([MAIN], False, tune=True, idle=True, device=device)
            optimizer.action(dict(action="tuning", enabled=False))
            optimizer.next_tune = 0
            self.assertFalse(optimizer._idle_tune(pool))

    def test_idle_qualification_checks_build_once_and_honors_opt_out(self):
        from ai_station import benchmark
        pool = self.automatic_pool()
        optimizer = benchmark.Optimizer(Mock(config=pool.config))
        with pool.lease(MAIN) as worker:
            worker.engine_label = "engine-1"
        pool.live[MAIN].last_used = time.perf_counter() - 150
        with patch.object(benchmark, "history", return_value=[]), patch.object(optimizer, "start") as start:
            optimizer.next_check = 0
            optimizer.check_idle(pool)
            start.assert_called_once_with([MAIN], False, agent=True, idle=True)
            optimizer.next_check = 0
            optimizer.check_idle(pool)
            optimizer.action(dict(action="qualify", enabled=False))
            worker.engine_label = "engine-2"
            optimizer.next_check = 0
            optimizer.check_idle(pool)
            start.assert_called_once()

    def test_only_idle_resident_can_be_qualified_and_demand_cancels(self):
        pool = self.automatic_pool()
        cancel = threading.Event()
        with self.assertRaises(mp.PoolConflictError), pool.lease_resident(MAIN, cancel):
            self.fail("Resident-only checks cannot cold load")
        with pool.lease(MAIN):
            with self.assertRaises(mp.PoolConflictError), pool.lease_resident(MAIN, cancel):
                self.fail("Active workers are protected")
        with pool.lease_resident(MAIN, cancel):
            with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, timeout=0):
                self.fail("Only one slot")
            self.assertTrue(cancel.is_set())
        self.assertFalse(pool.live[MAIN].active)

    def test_helper_overflows_before_waiting_on_unusable_slots(self):
        pool = self.automatic_pool()
        alias = "station/subagent"
        pool.routes = {MAIN: pool.routes[MAIN]}
        pool.peers = mp.peers.parse([dict(name="lab", origin="https://lab.invalid", model="remote",
                                         overflow=[alias])], mp.routing.ALIASES)
        handler = object.__new__(mp.handler_for(pool))
        handler.headers = {}
        handler.try_peer = Mock(return_value=True)
        with pool.lease(MAIN) as worker:
            worker.config.main_first = True
            pool.live[MAIN].plan.update(slots=4, subagent_fits=False, subagent_context=4096)
            with pool.lease(MAIN, timeout=0) as ordinary:
                self.assertIs(ordinary, worker)
            with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, timeout=0, helper=True):
                self.fail("Helpers cannot share the active main context")
            with patch.object(pool, "lease", side_effect=AssertionError("Tried local worker before peer")), \
                    patch.object(mp.routing, "evidence", return_value=[]):
                handler.route_virtual(dict(model=alias, messages=[]), "/v1/chat/completions")
        handler.try_peer.assert_called_once()
        self.assertIs(handler.try_peer.call_args.args[0], pool.peers["station/host/lab"])

    def test_peer_stream_overflow_and_restricted_profiles(self):
        pool = self.automatic_pool()
        calls = []

        class Backend(mp.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                calls.append((json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                              self.headers.get("Authorization")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: hello\n\ndata: [DONE]\n\n")

        with mp.ThreadingHTTPServer(("127.0.0.1", 0), Backend) as peer, \
                mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            for server in (peer, api):
                threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                entry = dict(name="lab", origin=f"http://127.0.0.1:{peer.server_port}",
                             model="external", overflow=["station/auto"])
                pool.peers = mp.peers.parse([entry], mp.routing.ALIASES)
                pool.config.api_key = "client-only"
                alias = "station/host/lab"
                self.assertIn(alias, [m["id"] for m in pool.model_cards()])

                def request(model):
                    from contextlib import closing
                    with closing(http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=4)) as conn:
                        body = dict(model=model, messages=[dict(role="user", content="secret prompt")], stream=True)
                        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                                     {"Authorization": "Bearer client-only"})
                        res = conn.getresponse()
                        return res.status, res.read()

                self.assertEqual(request(alias), (200, b"data: hello\n\ndata: [DONE]\n\n"))
                pool.routes.clear()
                self.assertEqual(request("station/auto")[0], 200)
                pool.config.routing_profiles["station/auto"] = dict(models=[MAIN], fallback=False)
                self.assertEqual(request("station/auto")[0], 400)
                self.assertEqual([x[0]["model"] for x in calls], ["external", "external"])
                self.assertTrue(all(x[1] is None for x in calls))
                self.assertNotIn("secret prompt", json.dumps(pool.routing_status()))
                self.assertEqual(pool.peers[alias].active, 0)
            finally:
                api.shutdown()
                peer.shutdown()

    def test_localbench_and_qualifications_change_order_without_overriding_pin(self):
        pool = self.automatic_pool()
        alias = "station/auto"
        cards = mp.pool_cards()
        pool.config.routing_profiles[alias] = dict(gpu=mp.routing.gpu_id(cards[0]))
        task = mp.routing.workload(dict(model=alias, messages=[dict(content="review this code")]))
        pool.router.challenge = {MAIN: dict(rates={"Code": 98}), GEMMA: dict(rates={"Code": 12})}
        report = {}
        with pool.changed:
            self.assertEqual(pool.router.rank(pool, task, cards, [], alias=alias, report=report)[0], (MAIN, 0))
            self.assertTrue(any("LocalBench review" in x for x in report["candidates"][0]["reasons"]))
            row = dict(model=MAIN, gpu=hardware.gpu_key(cards[0]), size=4096, build="trial", slots=1,
                       quality={"groups": {}}, checks={}, agent={"tasks": {
                           name: dict(passed=False, seconds=2) for name in ("review", "repair", "tools", "tests")}})
            self.assertEqual(pool.router.rank(pool, task, cards, [row], alias=alias)[0], (GEMMA, 0))

    def test_peer_failure_before_headers_uses_local_worker_once(self):
        pool = self.automatic_pool()
        alias = "station/fast"
        pool.routes = {MAIN: pool.routes[MAIN]}
        pool.peers = mp.peers.parse([dict(name="lab", origin="https://lab.invalid", model="remote",
                                         overflow=[alias])], mp.routing.ALIASES)
        seen = []

        class Backend(mp.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

        with mp.ThreadingHTTPServer(("127.0.0.1", 0), Backend) as backend, \
                mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            for server in (backend, api):
                threading.Thread(target=server.serve_forever, daemon=True).start()
            conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
            try:
                with pool.lease(MAIN) as worker:
                    worker.config.api_port = backend.server_port
                    # Release the occupied slot when the peer connection fails.
                    def offline():
                        with pool.changed:
                            pool.live[MAIN].plan.update(slots=2)
                        raise ConnectionError
                    with patch.object(mp.peers.Peer, "connect", side_effect=offline) as connect:
                        conn.request("POST", "/v1/chat/completions", json.dumps({"model": alias, "messages": []}))
                        self.assertEqual(conn.getresponse().read(), b"{}")
                        connect.assert_called_once()
                self.assertEqual(len(seen), 1)
                self.assertEqual(pool.peers["station/host/lab"].snapshot()["state"], "cooldown")
                self.assertEqual(pool.router.decisions[0]["selected"], MAIN)
            finally:
                conn.close()
                api.shutdown()
                backend.shutdown()

    def test_parked_weights_make_room_for_a_model_that_needs_the_ram(self):
        pool = self.automatic_pool()
        pool.routes["glm"] = mp.Route("glm-5.3-flash-nvfp4", ())
        launch = dict(engine="basalt", plan=dict(basalt_memory_effective="ram"))
        closed = []
        for parked in (MAIN, GEMMA):
            pool.cache.entries[parked] = (2**30, Mock(close=lambda n=parked: closed.append(n)))

        def memory():
            return 256, 145 + 34 * len(closed)
        with patch.object(mp.hardware, "host_memory_gib", side_effect=memory):
            pool._make_ram_room("glm", dict(launch, engine="llama_local"))
            self.assertEqual(closed, [])
            pool._make_ram_room("glm", launch)
        self.assertEqual(closed, [MAIN])
        self.assertIn("Released from RAM to make space", [e["message"] for e in pool.events])
        self.assertFalse([e for e in pool.events if "SSD" in e["message"]])
        with patch.object(mp.hardware, "host_memory_gib", return_value=(256, 120)):
            pool._make_ram_room("glm", launch)
        self.assertEqual(closed, [MAIN, GEMMA])
        self.assertTrue([e for e in pool.events if "SSD" in e["message"]])

    def test_next_model_waits_until_the_previous_engine_is_really_gone(self):
        pool = self.automatic_pool()
        polls, early = [], []

        def exiting():
            # The launcher reports "stopped" at once. The engine needs a few more polls.
            polls.append(1)
            return MAIN not in pool.live and len(polls) < 6

        cards = mp.pool_cards()
        placement = mp.placement

        def place(route, reserve, rows):
            if pool.live or 0 < len(polls) < 6:
                early.append(route.model)
                raise RuntimeError("Plan needs 20000 MiB VRAM")
            return placement(route, reserve, rows)

        with pool.lease(MAIN):
            pass
        with pool.changed:
            pool._stop(MAIN)
            polls.clear()
        with patch.object(mp.supervisor, "exiting", side_effect=exiting), \
                patch.object(mp, "placement", side_effect=place), \
                patch.object(mp, "pool_cards", return_value=cards), pool.lease(GEMMA, timeout=0):
            self.assertIn(GEMMA, pool.live)
        self.assertEqual(early, [])
        self.assertGreaterEqual(len(polls), 6)

    def test_cold_models_keep_quality_when_the_newest_row_is_long_context(self):
        pool = self.automatic_pool()
        name = next(iter(pool.routes))
        groups = {g: {"a": 1.0, "b": 1.0, "c": 1.0} for g in ("coding", "reasoning")}
        base = dict(model=pool.routes[name].model, gpu="g", build="b", slots=1, decode=50, ttft=1,
                    checks={}, config="x", suite=1, context=140000)
        rows = [dict(base, size=131072, time=2),
                dict(base, size=4096, time=1, quality=dict(version=mp.routing.quality.VERSION, groups=groups))]
        with patch.object(mp.routing, "evidence", return_value=rows):
            entry = next(m for m in mp.routing.capabilities(pool)["models"] if m["id"] == name)
        self.assertIsNotNone(entry["quality"])

    def test_auto_helper_uses_spare_main_slot_before_loading_another_model(self):
        pool = self.automatic_pool()
        alias = "station/subagent"
        pool.config.routing_profiles[alias] = dict(models=[GEMMA])
        task = mp.routing.workload({"model": alias, "max_tokens": 256})
        report = {}

        def rank():
            with pool.changed:
                return pool.router.rank(pool, task, mp.pool_cards(), [], report=report)

        with pool.lease(MAIN) as worker:
            slot = pool.live[MAIN]
            worker.config.main_first = True
            slot.plan.update(slots=2, context=8192, subagent_context=2048, subagent_fits=True)
            self.assertEqual(rank()[0], (MAIN, 0))
            self.assertIn("reuse free subagent slot", report["candidates"][0]["reasons"])
            self.assertEqual(mp.routing.capabilities(pool)["models"][0]["free_helper_slots"], 1)
            with pool.lease(MAIN, timeout=0, helper=True) as helper:
                self.assertIs(worker, helper)
                self.assertEqual(slot.active, 2)
                self.assertEqual(rank()[0][0], GEMMA)
            slot.plan["subagent_fits"] = False
            self.assertEqual(mp.routing.capabilities(pool)["models"][0]["free_helper_slots"], 0)
            self.assertEqual(rank()[0][0], GEMMA)
            with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, timeout=0, helper=True):
                self.fail("A free slot alone cannot guarantee an independent context")
            slot.plan["subagent_fits"] = True
            slot.plan["subagent_context"] = 128
            self.assertNotIn(MAIN, [name for name, _ in rank()])
            slot.plan["subagent_context"] = 2048
            pool.config.routing_profiles[alias]["fallback"] = False
            self.assertEqual([name for name, _ in rank()], [GEMMA])
            pool.config.routing_profiles[alias] = dict(gpu=mp.routing.gpu_id(CARDS[1]))
            self.assertTrue(all(index == 1 for _, index in rank()))

    def test_desktop_pressure_selects_small_helper_and_preserves_reserve(self):
        pool = self.automatic_pool()
        alias = "station/subagent"
        usual = "qwen4-ista-iq2s"
        small = "local:tiny"
        pool.routes = {m: mp.Route(m, ()) for m in (usual, small)}
        pool.config.routing_profiles[alias] = dict(models=[usual])
        cards = mp.pool_cards()
        cards[1].update(mem_free=6000, display_active=True)
        task = mp.routing.workload({"model": alias})
        original = mp.catalog.get_model

        def spec(name, *args):
            if name == small:
                return dict(engine="llama_local", bytes=512 * 2**20, context=32768)
            return original(name, *args)

        passed = {"tasks": {k: dict(passed=True, seconds=1) for k in mp.routing.agentbench.TASKS}}
        failed = {"tasks": {k: dict(passed=False, seconds=1) for k in mp.routing.agentbench.TASKS}}

        def evidence(agent):
            return [dict(model=small, gpu="other", slots=1, size=4096, build="b", engine="e", config="c",
                         context=32768, checks={}, agent=agent)]
        rows = evidence(passed)

        def rank():
            with pool.changed, patch.object(mp.catalog, "get_model", side_effect=spec):
                return pool.router.rank(pool, task, cards, rows)

        self.assertEqual(rank()[0], (small, 1))
        # Fitting the helper GPU does not qualify an untested or failing model.
        for rows in ([], evidence(failed)):
            self.assertEqual(rank(), [(usual, 0), (small, 1)])
        rows = evidence(passed)
        cards[1]["display_active"] = False
        self.assertEqual(rank()[0], (usual, 1))
        cards[1]["display_active"] = True
        cards[1]["mem_free"] = 6350
        self.assertEqual(rank()[0], (usual, 1))
        cards[1]["mem_free"] = 9500
        self.assertEqual(rank()[0], (usual, 1))
        cards[1]["mem_free"] = 6000
        pool.config.routing_profiles[alias]["fallback"] = False
        self.assertEqual(rank(), [(usual, 0)])
        with patch.object(mp, "pool_cards", return_value=cards), patch.object(
                mp, "prepare", return_value={"assets": {"target_path": str(self.file)}}) as plan:
            with pool.lease(usual, preferred_gpus=(1,)):
                actual = plan.call_args.args[3][0]
                self.assertEqual(actual["mem_free"], 6000 - pool.reserve - 1024)
                self.assertEqual(cards[1]["mem_free"], 6000)

    def test_auto_gpu_roles_are_stable_but_yield_to_pressure(self):
        pool = self.automatic_pool()
        # A small helper fits both cards. More free memory alone does not move it.
        tiny = "qwen4-ista-iq2s"
        pool.routes[tiny] = mp.Route(tiny, ())
        cards = mp.pool_cards()
        def target(alias):
            pool.config.routing_profiles[alias] = dict(models=[tiny], fallback=False)
            task = mp.routing.workload({"model": alias})
            with pool.changed:
                return pool.router.rank(pool, task, cards, [])[0][1]

        helper = "station/subagent"
        self.assertEqual(target(helper), 1)
        cards[0]["mem_free"] = 9000
        self.assertEqual(target("station/coding"), 0)
        cards[1]["util"] = 95
        self.assertEqual(target(helper), 0)
        cards[1].update(util=5, mem_free=1000)
        self.assertEqual(target(helper), 0)
        cards[1]["mem_free"] = 11000
        with pool.lease(GEMMA, preferred_gpus=(1,)):
            self.assertEqual(target(helper), 0)
        self.assertEqual(target(helper), 1)
        with pool.lease(tiny, preferred_gpus=(0,)):
            self.assertEqual(target(helper), 0)
        self.assertEqual(mp.routing.assignment(helper, {}, {0: cards[0]})["target"], 0)

    def test_a_slow_check_is_no_wait_for_an_old_engine(self):
        # The Windows clock moves in steps of 16 ms, so a single check can look like a wait. A wait repeats failed plans.
        answers = [False, True, False]

        def slow():
            time.sleep(.03)
            return answers.pop(0)

        with patch.object(mp.supervisor, "exiting", side_effect=slow), self.pool.changed:
            self.assertFalse(self.pool._await_exit("main"))
            self.assertTrue(self.pool._await_exit("main"))
        self.assertFalse(answers)

    def test_manual_pin_waits_for_stream_and_moves_only_idle_worker(self):
        pool = self.automatic_pool()
        pin = mp.routing.gpu_id(CARDS[1])
        with pool.lease(MAIN) as original:
            self.assertEqual(pool.live[MAIN].gpus, (0,))
            with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, required_gpu=pin, timeout=0):
                self.fail("An active stream owns this worker")
            original.stop.assert_not_called()
        with patch.object(mp, "prepare", side_effect=RuntimeError("does not fit")) as plan:
            with self.assertRaisesRegex(RuntimeError, "does not fit"), pool.lease(MAIN, required_gpu=pin):
                self.fail("Must not widen a pin to another device or a split")
            self.assertEqual([call.args[1].gpus for call in plan.call_args_list], [(1,)])
            original.stop.assert_not_called()
        with pool.lease(MAIN, required_gpu=pin) as moved:
            self.assertIsNot(original, moved)
            self.assertEqual(pool.live[MAIN].gpus, (1,))
        with pool.lease(MAIN, required_gpu=pin) as same:
            self.assertIs(moved, same)
        original.stop.assert_called_once()

    def test_manual_pin_survives_telemetry_and_index_changes(self):
        pool = self.automatic_pool()
        pin = mp.routing.gpu_id(CARDS[1])
        alias = "station/coding"
        pool.config.routing_profiles[alias] = {"gpu": pin}
        telemetry = mp.pool_cards()
        for row in telemetry.values():
            row.pop("uuid")
        pool.router.update_devices(telemetry, telemetry=True)
        task = mp.routing.workload({"model": alias})
        with pool.changed:
            choices = pool.router.rank(pool, task, pool.router.devices(), [])
            self.assertEqual({i for _, i in choices}, {1})
        swapped = [dict(CARDS[1], index=0), dict(CARDS[0], index=1)]
        with patch.object(hardware, "pool_gpus", return_value=swapped):
            with pool.lease(MAIN, required_gpu=pin):
                self.assertEqual(pool.live[MAIN].gpus, (0,))
                self.assertEqual(pool.live[MAIN].device_ids, (pin,))
        with patch.object(hardware, "pool_gpus", return_value=[CARDS[0]]):
            with self.assertRaisesRegex(RuntimeError, "Pinned GPU unavailable"), pool.lease(GEMMA, required_gpu=pin):
                self.fail("A disconnected device must not be substituted")

    def test_http_fallback_models_cannot_escape_pin(self):
        pool = self.automatic_pool()
        alias = "station/auto"
        pool.config.routing_profiles[alias] = dict(gpu=mp.routing.gpu_id(CARDS[1]), models=[MAIN])
        attempted = []

        def cannot_fit(cfg, route, *args):
            attempted.append((route.model, route.gpus))
            raise RuntimeError("Insufficient VRAM")

        with mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            threading.Thread(target=api.serve_forever, daemon=True).start()
            conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
            try:
                with patch.object(mp, "prepare", side_effect=cannot_fit):
                    conn.request("POST", "/v1/chat/completions", json.dumps({"model": alias, "messages": []}))
                    response = conn.getresponse()
                    self.assertEqual(response.status, 503)
                    self.assertIn(b"pinned GPU", response.read())
                self.assertEqual(attempted, [(MAIN, (1,)), (GEMMA, (1,))])
                self.assertFalse(pool.router.cooldown)
                self.assertFalse(pool.live)
            finally:
                conn.close()
                api.shutdown()

    def test_missing_pin_is_visible_and_rejected_over_http(self):
        pool = self.automatic_pool()
        alias = "station/auto"
        pool.config.routing_profiles[alias] = {"gpu": mp.routing.gpu_id(dict(CARDS[0], uuid="GPU-gone"))}
        with mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            threading.Thread(target=api.serve_forever, daemon=True).start()
            conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
            try:
                conn.request("GET", "/v1/capabilities")
                caps = json.loads(conn.getresponse().read())
                row = next(v for v in caps["virtual"] if v["id"] == alias)
                self.assertEqual(row["candidates"], 0)
                self.assertIsNone(row["placement"]["target"])
                conn.request("POST", "/v1/chat/completions", json.dumps({"model": alias, "messages": []}))
                response = conn.getresponse()
                self.assertEqual(response.status, 503)
                self.assertIn(b"Pinned GPU unavailable", response.read())
                self.assertFalse(pool.live)
                self.assertEqual(pool.router.decisions[0]["placement"]["mode"], "manual")
            finally:
                conn.close()
                api.shutdown()

    def test_priority_queue_preserves_live_stream_and_fifo(self):
        pool = self.automatic_pool()
        order = []

        def consume(label, priority):
            with pool.lease(MAIN, timeout=5, priority=priority):
                order.append(label)

        with ThreadPoolExecutor(max_workers=4) as executor:
            jobs = []
            with pool.lease(MAIN):
                for label, priority in (("helper", "background"), ("a", "normal"), ("b", "normal"), ("top", "high")):
                    jobs.append(executor.submit(consume, label, priority))
                    with pool.changed:
                        self.assertTrue(pool.changed.wait_for(lambda: pool.waiting[MAIN] == len(jobs), 1))
                self.assertEqual(order, [])
                with self.assertRaises(mp.PoolConflictError), pool.lease(MAIN, timeout=0):
                    self.fail("No slots free")
            for future in jobs:
                future.result(timeout=6)
        self.assertEqual(order, ["top", "a", "b", "helper"])
        self.assertFalse(pool._queue)
        self.assertEqual(pool.waiting[MAIN], 0)

    def test_priority_aging_and_profile_ranking(self):
        pool = self.automatic_pool()
        pool._queue = {1: (MAIN, 0, time.monotonic()-31), 2: (MAIN, 2, time.monotonic())}
        self.assertTrue(pool._has_turn(1, False))
        pool._queue.clear()
        profile = {"models": [MAIN, GEMMA], "priority": "high", "fallback": False}
        pool.config.routing_profiles = {"station/auto": profile}
        request = mp.routing.workload({"model": "station/auto", "messages": [{"role":"user","content":"code"}]})
        report = {}
        with pool.changed:
            choices = pool.router.rank(pool, request, mp.pool_cards(), [], alias="station/auto", report=report)
            self.assertEqual([n for n, i in choices], [MAIN, GEMMA])
            self.assertEqual(report["priority"], "high")
            self.assertIn("preference 1", report["candidates"][0]["reasons"])
            pool.router.failed(MAIN)
            self.assertEqual(pool.router.rank(pool, request, mp.pool_cards(), [], alias="station/auto")[0][0], GEMMA)
            profile["models"] = [MAIN]
            self.assertEqual([n for n, i in pool.router.rank(pool, request, mp.pool_cards(), [], alias="station/auto")], [MAIN])
            profile["models"] = ["missing"]
            self.assertEqual(pool.router.rank(pool, request, mp.pool_cards(), [], alias="station/auto"), [])

    def test_json_quality_applies_only_to_structured_requests(self):
        row = {"checks": {}, "quality": {"version": mp.routing.quality.VERSION,
                                        "groups": {"json": {"types": True, "filter": True}}}}
        def cost(**options):
            task = mp.routing.workload({"model": "station/fast", **options})
            return mp.routing.cost(task, {}, row, 0, 1, 0)

        self.assertEqual(cost(), cost(response_format={"type": "text"}))
        self.assertLess(cost(response_format={"type": "json_object"}), cost())
        self.assertLess(cost(text={"format": {"type": "json_schema"}}), cost())

    def test_virtual_workloads_and_affinity(self):
        def task(text, **extra):
            return mp.routing.workload({"model": "station/auto", "messages": [
                {"role": "user", "content": text}], **extra})
        self.assertEqual(task("Bitte analysiere den Entwurf").kind, "reasoning")
        self.assertEqual(task("Hello", tools=[{}]).kind, "coding")
        self.assertEqual(task("Fix this Python module").kind, "coding")
        image = task([{"type": "image_url", "image_url": {"url": "a"*30000}}])
        self.assertEqual(image.kind, "vision")
        self.assertLess(image.context, 2000)
        pool = self.automatic_pool()
        cards = mp.pool_cards()
        work = task("test")
        with pool.changed:
            self.assertFalse(pool.router.rank(pool, image, cards, []))
            self.assertFalse(pool.router.rank(pool, task("test", max_tokens=2000000), cards, []))
            pool.router.success(work, GEMMA)
            self.assertEqual(pool.router.rank(pool, work, cards, [])[0][0], GEMMA)
            pool.router.failed(GEMMA)
            self.assertEqual(pool.router.rank(pool, work, cards, [])[0][0], MAIN)
        self.assertNotIn("test", str(pool.router.sticky))
        self.assertIsNone(self.pool.model_card("station/auto"))
        self.assertTrue(pool.model_card("station/auto")["ai_station"]["virtual"])

    def test_vision_uses_effective_worker_capability(self):
        pool = self.automatic_pool()
        task = mp.routing.workload({"model": "station/vision"})
        with pool.lease(MAIN) as worker:
            worker.config.vision = True
            with pool.changed:
                slot = pool.live[MAIN]
                slot.vision = mp.routing.can_see("basalt", {}, worker.config, ["--vision", "off"])
                self.assertFalse(pool.router.rank(pool, task, mp.pool_cards(), []))
                slot.vision = mp.routing.can_see("basalt", {}, worker.config, ["--vision", "dynamic"])
                self.assertEqual(pool.router.rank(pool, task, mp.pool_cards(), [])[0][0], MAIN)

    def test_rank_uses_measurements_gpu_and_slots(self):
        pool = self.automatic_pool()
        cards = mp.pool_cards()
        work = mp.routing.workload({"model": "station/coding", "tools": [{}]})
        checks = dict(answer=True, stream=True, no_loop=True, multi_turn=True, json=True, tools=True, coding=True)
        row = dict(model=GEMMA, gpu=hardware.gpu_key(cards[0]), size=4096, build="test",
                   slots=1, checks=checks, decode=300, ttft=.1)
        with pool.changed:
            self.assertEqual(pool.router.rank(pool, work, cards, [row])[0], (GEMMA, 0))
            checks["tools"] = False
            self.assertNotIn((GEMMA, 0), pool.router.rank(pool, work, cards, [row]))
        with pool.lease(GEMMA):
            with pool.changed:
                self.assertEqual(pool.router.rank(pool, work, cards, [])[0][0], MAIN)

    def test_routed_stream_requires_completion_before_affinity(self):
        pool = self.automatic_pool()
        self.patch(mp.routing, "evidence", return_value=[])
        for name in (MAIN, GEMMA):
            with pool.lease(name):
                pool.live[name].plan.update(slots=1, context=8192)
        handler = object.__new__(mp.handler_for(pool))
        handler.headers = {}
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        chat = "/v1/chat/completions"
        responses = "/v1/responses"
        sse = "text/event-stream; charset=utf-8"
        delta = b'data: {"choices":[{"delta":{"content":"[DONE]"},"finish_reason":null}]}\n\n'
        for target, content_type, chunks, success in (
            (chat, sse, [delta], False),
            (chat, sse, [b"data: [DONE]\n"], False),
            (chat, sse, [delta, b"data: [DO", b"NE]\r", b"\n\r\n"], True),
            ("/v1/completions", sse, [b"data: [DONE]\r\r"], True),
            (chat, sse, [b'data: {"choices":[{"finish_reason":"stop"}]}\n\n'], True),
            (responses, sse, [b'event: response.output_text.done\ndata: {}\n\n'], False),
            (responses, sse, [b'data: {"type":"response.failed"}\n\n'], False),
            (responses, sse, [b"event: response.comp", b"leted\ndata: {}\n\n"], True),
            (responses, sse, [b'data: {"type":"response.', b'completed"}\n\n'], True),
            (chat, "application/json", [b'{"choices":[]}'], True),
        ):
            with self.subTest(target=target, chunks=chunks):
                pool.router.sticky.clear()
                handler.wfile = io.BytesIO()
                result = Mock(status=200, length=None)
                result.getheader.return_value = content_type
                result.read1.side_effect = [*chunks, b""]
                with patch.object(http.client, "HTTPConnection") as connect:
                    conn = connect.return_value
                    conn.getresponse.return_value.__enter__.return_value = result
                    handler.route_virtual(dict(model="station/auto", prompt_cache_key="session"), target)
                    conn.request.assert_called_once()
                    connect.assert_called_once()
                self.assertEqual(handler.wfile.getvalue(), b"".join(chunks))
                self.assertEqual(pool.router.decisions[0]["outcome"], "HTTP 200" if success else "Interrupted")
                self.assertEqual(pool.router.demand.outcomes[-1][-1], success)
                self.assertEqual(bool(pool.router.sticky), success)
                self.assertFalse(any(slot.active for slot in pool.live.values()))

    def test_virtual_http_fallback_then_stream_once(self):
        pool = self.automatic_pool()
        seen = []
        class Backend(mp.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if seen[-1].get("probe") == "client_error":
                    self.send_response(400)
                    self.end_headers()
                    return
                if seen[-1].get("probe") == "incomplete":
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"4\r\npart\r\n")
                    return
                self.send_response(503 if len(seen) == 1 else 200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if len(seen) > 1:
                    self.wfile.write(b"data: hello\n\ndata: [DONE]\n\n")

        with mp.ThreadingHTTPServer(("127.0.0.1", 0), Backend) as backend, \
                mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            for server in (backend, api):
                threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for name in (MAIN, GEMMA):
                    with pool.lease(name) as worker:
                        worker.config.api_port = backend.server_port
                        worker.api_model_id = "backend-" + name
                body = dict(model="station/auto", messages=[{"role": "user", "content": "hi"}], stream=True)
                pool.router.success(mp.routing.workload(body), MAIN)
                conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
                conn.request("POST", "/v1/chat/completions", json.dumps(body))
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("X-Station-Model"), GEMMA)
                self.assertEqual(response.read(), b"data: hello\n\ndata: [DONE]\n\n")
                conn.close()
                self.assertEqual([x["model"] for x in seen], ["backend-"+MAIN, "backend-"+GEMMA])
                self.assertNotIn(MAIN, pool.live)
                self.assertEqual(pool.live[GEMMA].active, 0)
                self.assertIn(MAIN, pool.router.cooldown)
                trace = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
                try:
                    trace.request("GET", "/v1/routing")
                    history = json.loads(trace.getresponse().read())
                finally:
                    trace.close()
                self.assertEqual(history["queue"], [])
                decision = history["decisions"][0]
                self.assertEqual((decision["alias"], decision["selected"], decision["attempt"]),
                                 ("station/auto", GEMMA, 2))
                self.assertEqual(decision["placement"]["mode"], "auto")
                self.assertEqual(decision["placement"]["target"], 0)
                self.assertEqual(decision["gpus"], [0])
                self.assertNotIn("messages", json.dumps(decision))
                self.assertEqual(pool.router.decisions[1]["outcome"], "Worker failed")
                for probe, status, expected in (("client_error", 400, b""), ("incomplete", 200, b"part")):
                    count = len(seen)
                    conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
                    conn.request("POST", "/v1/chat/completions", json.dumps(dict(body, probe=probe)))
                    response = conn.getresponse()
                    self.assertEqual(response.status, status)
                    self.assertEqual(response.read(), expected)
                    self.assertEqual(len(seen), count + 1)
                    conn.close()
            finally:
                api.shutdown()
                backend.shutdown()

    def test_slot_trial_is_temporary_and_refuses_active_requests(self):
        pool = self.automatic_pool()
        with pool.lease(MAIN):
            with self.assertRaises(RuntimeError), pool.trial_slots(MAIN, 2, (0,)):
                self.fail("An active worker must be preserved")
        with self.assertRaisesRegex(ValueError, "cancel"), pool.trial_slots(MAIN, 2, (0,)) as worker:
            self.assertEqual(worker.config.slots, 2)
            self.assertIsNone(pool.routes[MAIN].slots)
            with self.assertRaises(LookupError), pool.lease_running(MAIN):
                self.fail("Trial worker leaked")
            raise ValueError("cancel")
        self.assertNotIn(MAIN, pool.live)
        self.assertIsNone(pool.starting)

    def test_automatic_tries_free_gpu_then_supported_split(self):
        pool = self.automatic_pool()
        with patch.object(hardware, "pool_gpus", return_value=[dict(CARDS[0], mem_free=1000), CARDS[1]]):
            with pool.lease(MAIN):
                self.assertEqual(pool.live[MAIN].gpus, (1,))

        def split_only(cfg, route, *args):
            if not cfg.second_gpu:
                raise RuntimeError("Not enough VRAM")
            return {"assets": {"target_path": str(self.file)}}

        with patch.object(mp, "prepare", side_effect=split_only), pool.lease(GEMMA):
            self.assertEqual(pool.live[GEMMA].gpus, (0, 1))
            self.assertIn(MAIN, pool.live)

    def test_automatic_park_and_restore_protects_active_request(self):
        pool = self.automatic_pool()

        def fits(cfg, route, lib, cards, reserve):
            if pool.live and cards[0]["mem_free"] < 31000:
                raise RuntimeError("Not enough VRAM")
            return {"assets": {"target_path": str(self.file)}}

        with patch.object(mp, "prepare", side_effect=fits), patch.object(
                hardware, "pool_gpus", return_value=CARDS[:1]):
            with pool.lease(MAIN) as first:
                with self.assertRaises(mp.PoolConflictError):
                    with pool.lease(GEMMA, timeout=0):
                        self.fail("Cannot evict an active request")
                first.stop.assert_not_called()
            with pool.lease(GEMMA):
                self.wait_parked(pool)
                self.assertEqual(pool.status()["models"][MAIN]["state"], "ram")
            with pool.lease(MAIN) as restored:
                self.assertIsNot(first, restored)
                self.assertTrue(any(e["message"] == "Loading parked weights" for e in pool.events))

    def test_automatic_refresh_and_unambiguous_api_names(self):
        pool = self.automatic_pool()
        with patch.object(mp.catalog, "model_api_id", return_value="shared"):
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                pool.request_name("shared")
            self.assertEqual(pool.request_name(GEMMA), GEMMA)
            with pool.lease(MAIN) as active, patch.object(mp, "installed_routes", return_value={}):
                pool.refresh_library(pool.library)
                active.stop.assert_not_called()
                self.assertEqual(pool.request_name("shared"), MAIN)
                self.assertNotIn(GEMMA, pool.routes)

    def test_dynamic_keeps_fitting_workers_then_reclaims_lru_and_restores(self):
        pool = self.dynamic_pool(capacity=2)
        with pool.lease("a") as first, pool.lease("b") as second:
            self.assertEqual(len(pool.live), 2)
        with pool.lease("a"):
            pass
        with pool.lease("c"):
            first.stop.assert_not_called()
            second.stop.assert_called_once()
            self.wait_parked(pool)
            self.assertEqual(pool.status()["models"]["b"]["state"], "ram")
        pool.cache.budget = 7
        with pool.lease("b") as restored:
            self.assertIsNot(restored, second)
            self.wait_parked(pool)
            self.assertEqual(list(pool.cache.entries), ["a"])
            self.assertTrue(any(e["message"] == "Loading parked weights" for e in pool.events))

    def test_dynamic_uses_idle_peer_and_reports_actual_device(self):
        pool = self.dynamic_pool(dual=True)
        with pool.lease("a") as first:
            state, done, errors = pool.start_async("b")
            self.assertEqual(state, "loading")
            self.assertTrue(done.wait(2))
            self.assertFalse(errors)
            self.assertEqual(pool.status()["models"]["b"]["gpus"], (1,))
            self.assertEqual(pool.poll_targets()[1][0], 1)
            self.assertEqual(pool.unload_many(gpus={1})[:2], (["b"], ["b"]))
            first.stop.assert_not_called()
        with pool.lease("both"):
            self.assertEqual(pool.status()["models"]["both"]["gpus"], (0, 1))

    def test_dynamic_never_evicts_active_and_waits_for_release(self):
        pool = self.dynamic_pool()
        with ThreadPoolExecutor() as executor:
            with pool.lease("a") as worker:
                with self.assertRaises(mp.PoolConflictError):
                    with pool.lease("b", timeout=0):
                        self.fail()
                def dispatch():
                    with pool.lease("b", timeout=3):
                        return True
                future = executor.submit(dispatch)
                with pool.changed:
                    self.assertTrue(pool.changed.wait_for(lambda: pool.waiting["b"], 1))
                worker.stop.assert_not_called()
            self.assertTrue(future.result(timeout=3))
        self.wait_parked(pool)
        self.assertEqual(pool.status()["models"]["a"]["state"], "ram")

    def test_dynamic_does_not_evict_for_impossible_plan(self):
        pool = self.dynamic_pool()
        with pool.lease("a") as first:
            pass
        mp.prepare.side_effect = RuntimeError("Model too large")
        with self.assertRaises(RuntimeError):
            with pool.lease("b"):
                self.fail()
        first.stop.assert_not_called()

    def test_dynamic_retries_underestimated_gpu_allocation_only_after_reclaim(self):
        pool = self.dynamic_pool(capacity=2)
        with pool.lease("a") as first:
            pass
        def fail_once(cfg, on_log_line=None):
            worker = self.worker(cfg)
            worker.state = "error"
            worker.error = "Server exited"
            worker.hint = "GPU ran out of VRAM. Lower Context Size"
            mp.supervisor.Supervisor.side_effect = self.worker
            return worker
        mp.supervisor.Supervisor.side_effect = fail_once
        with pool.lease("b"):
            first.stop.assert_called_once()
            self.wait_parked(pool)
            self.assertEqual(pool.status()["models"]["a"]["state"], "ram")

    def test_dynamic_idle_parking_and_pressure(self):
        pool = self.dynamic_pool()
        with pool.lease("a") as worker:
            with pool.changed:
                pool.live["a"].last_used -= 61
                pool._reclaim_idle()
                worker.stop.assert_not_called()
        with pool.changed:
            pool._reclaim_idle()
            worker.stop.assert_not_called()
            pool.live["a"].last_used -= 61
            pool._reclaim_idle()
        self.wait_parked(pool)
        self.assertEqual(pool.status()["models"]["a"]["state"], "ram")
        with pool.changed:
            hardware.host_memory_gib.return_value = (64, 7)
            pool._reclaim_idle()
        self.assertEqual(pool.status()["models"]["a"]["state"], "cold")

    def test_live_tuning_protects_active_workers_and_keeps_other_devices(self):
        control = pool_control.DesktopPool(Config(mock=True))
        control.pool = self.pool
        control.settings["profile"] = self.profile
        row = dict(self.profile["models"]["main"], tuning={"context_size": 32768})
        with self.pool.lease("helper") as helper:
            with self.pool.lease("main") as main:
                with self.assertRaisesRegex(RuntimeError, "active"):
                    control.tune("main", row, CARDS)
            control.tune("main", row, CARDS)
            helper.stop.assert_not_called()
            main.stop.assert_called_once()
            self.assertEqual(self.pool.status()["models"]["main"]["state"], "ram")
            with self.pool.lease("main") as new:
                self.assertEqual(new.config.context_size, 32768)

    def test_metrics_are_sampled_per_worker_and_archived_on_park(self):
        station = Mock()
        station.desktop_pool.pool = self.pool
        station.supervisor.snapshot.return_value = {"state": "stopped"}
        station.gpu_monitor.all_gpus = CARDS
        with self.pool.lease("main") as main, self.pool.lease("helper") as helper:
            main.snapshot.return_value = {"log": ["private " + main.config.api_key], "engine": "basalt"}
            helper.snapshot.return_value = {"log": ["helper"], "engine": "llama_local"}
            app.Station._poll_metrics_once(station)
            self.assertEqual(station._poll_engine.call_count, 2)
            calls = {id(call.kwargs["tracker"]): call for call in station._poll_engine.call_args_list}
            for i, name in enumerate(("main", "helper")):
                slot = self.pool.live[name]
                call = calls[id(slot.tracker)]
                self.assertEqual(call.args[1], CARDS[i])
                self.assertIs(call.kwargs["config"], slot.worker.config)
            self.pool.live["main"].tracker.ingest_log_line("eval time = 1000 ms / 120 tokens (120 tokens per second)")
            self.assertFalse(self.pool.telemetry("helper")["metrics"]["requests"])
        self.pool.unload("main", False)
        saved = self.pool.telemetry("main")
        self.assertNotIn(main.config.api_key, json.dumps(saved))
        self.assertEqual(saved["metrics"]["requests"][0]["gen_tokens"], 120)
        self.assertEqual(saved["events"][0]["message"], "Parked in RAM")
        self.pool.reset_stats("main")
        self.assertNotIn("metrics", self.pool.telemetry("main"))

    def test_parallel_pins_and_ram_reuse(self):
        with self.pool.lease("main") as main, self.pool.lease("helper") as helper:
            with self.assertRaisesRegex(RuntimeError, "active"):
                self.pool.unload("main", False)
            with self.assertRaisesRegex(RuntimeError, "active"):
                with self.pool.lease("both", timeout=0):
                    self.fail()
            with self.pool.lease("main") as again:
                self.assertIs(again, main)
                self.assertEqual(self.pool.status()["models"]["main"]["active"], 2)
        with self.pool.lease("other"):
            main.stop.assert_called_once()
            helper.stop.assert_not_called()
            self.wait_parked()
            self.assertEqual(self.pool.status()["ram_bytes"], 7)
        with self.pool.lease("main"):
            # Unchanged pinned weights remain locked across reload to avoid re-locking on next eviction.
            self.assertEqual(self.pool.status()["ram_bytes"], 7)
        with self.pool.lease("both"):
            helper.stop.assert_called_once()
            self.assertEqual(list(self.pool.live), ["both"])
        self.assertEqual(self.pin.call_count, 1)
        self.pool.unload("main", True)
        self.assertFalse(self.pool.cache.used)

    def test_async_parking_does_not_block_incoming_lease_and_reuses_pins(self):
        pool = self.dynamic_pool(capacity=1)
        pin_started = threading.Event()
        pin_release = threading.Event()

        def blocking_pin(_view, cancel=None):
            pin_started.set()
            while not pin_release.wait(0.01):
                if cancel is not None and cancel.is_set():
                    raise weight_cache.PinCancelled()

        self.pin.side_effect = blocking_pin
        with pool.lease("a"):
            pass
        # lease("b") must yield immediately even while "a" is still blocked inside _pin.
        with pool.lease("b"):
            self.assertTrue(pin_started.wait(2))
            self.assertEqual(pool.status()["models"]["a"]["state"], "parking")
            pin_release.set()
        self.wait_parked(pool)
        self.assertEqual(pool.status()["models"]["a"]["state"], "ram")
        self.assertEqual(self.pin.call_count, 1)
        # Switch back to "a" (pins "b"), then back to "b" ("a" is already pinned -> no 3rd pin call).
        with pool.lease("a"):
            pass
        self.wait_parked(pool)
        self.assertEqual(self.pin.call_count, 2)
        with pool.lease("b"):
            pass
        self.wait_parked(pool)
        self.assertEqual(self.pin.call_count, 2)

    def test_cold_unload_cancels_inflight_background_park(self):
        pool = self.dynamic_pool(capacity=1)
        pin_started = threading.Event()
        cancelled = threading.Event()

        def slow_pin(_view, cancel=None):
            pin_started.set()
            while cancel is None or not cancel.wait(0.01):
                pass
            cancelled.set()
            raise weight_cache.PinCancelled()

        self.pin.side_effect = slow_pin
        with pool.lease("a"):
            pass
        with pool.lease("b"):
            self.assertTrue(pin_started.wait(2))
            pool.unload("a", cold=True)
            self.assertTrue(cancelled.is_set())
            self.assertNotIn("a", pool.cache.entries)
            self.assertEqual(pool.status()["models"]["a"]["state"], "cold")

    def test_cache_eviction_prefers_running_entries_over_parked_ones(self):
        cache = WeightCache(1)
        self.addCleanup(cache.close)
        cache.budget = 14
        cache.park("parked", (self.file,))
        cache.park("running", (self.file,))
        cache.park("incoming", (self.file,), prefer_evict={"running"})
        self.assertEqual(set(cache.entries), {"parked", "incoming"})

    def test_wait_for_stream_before_switch(self):
        entered = threading.Event()
        def switch():
            entered.set()
            with self.pool.lease("other"):
                return True
        with ThreadPoolExecutor() as executor:
            with self.pool.lease("main") as worker:
                future = executor.submit(switch)
                self.assertTrue(entered.wait(2))
                self.assertFalse(future.done())
                worker.stop.assert_not_called()
            self.assertTrue(future.result(timeout=3))

    def test_stop_failure_keeps_ownership(self):
        with self.pool.lease("main") as worker:
            worker.stop.return_value = (False, "still running")
        with self.assertRaisesRegex(RuntimeError, "still running"):
            with self.pool.lease("other"):
                self.fail()
        self.assertEqual(list(self.pool.live), ["main"])

    def test_cache_failure_is_visible_and_recovers(self):
        self.pin.side_effect = OSError("lock limit")
        with self.pool.lease("main"):
            pass
        self.pool.unload("main", False)
        status = self.pool.status()["models"]["main"]
        self.assertEqual(status["state"], "cold")
        self.assertIn("lock limit", status["warning"])
        with patch.object(mp.supervisor, "Supervisor", Supervisor):
            station = app.Station(self.pool.config)
        self.addCleanup(station.shutdown)
        station.active_model_id = "main"
        with patch.object(station.desktop_pool, "pool", self.pool):
            server = station._pool_state_overlay(None)[1]
        self.assertIn("lock limit", server["park_note"])  # A hint. The engine itself did not fail.
        self.assertFalse(server["error"])
        with self.pool.lease("main"):
            self.assertIsNone(self.pool.status()["models"]["main"]["warning"])

    def test_cache_limit_and_eviction(self):
        cache = WeightCache(1)
        self.addCleanup(cache.close)
        cache.budget = 7
        cache.park("a", (self.file,))
        cache.park("b", (self.file,))
        self.assertEqual(list(cache.entries), ["b"])
        with self.assertRaises(OSError):
            cache.park("oversize", (self.file, self.file))
        self.assertEqual(cache.used, 7)

    def test_gemma_budget_only_adjusts_automatic_thinking(self):
        auto = {"auto_reasoning_budget": True, "reasoning_budget": 4096}
        for plan in (None, {"family": "local", "tuning": auto},
                     {"family": "gemma4", "tuning": {"reasoning_budget": 8192}}):
            payload = {"max_tokens": 128}
            mp._reserve_gemma_answer(plan, payload)
            self.assertEqual(payload, {"max_tokens": 128})
        for limit in (None, True, 0, -1, "512", 8192):
            payload = {"max_tokens": limit}
            mp._reserve_gemma_answer({"family": "gemma4", "tuning": auto}, payload)
            self.assertNotIn("reasoning_budget_tokens", payload)

    def test_http_stream_rewrites_model_and_releases_lease(self):
        self.pool.config.api_key = "abcdefgh"
        seen = []
        class Backend(mp.BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: hello\n\ndata: [DONE]\n\n")
        with mp.ThreadingHTTPServer(("127.0.0.1", 0), Backend) as backend, \
                mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(self.pool)) as api:
            for server in (backend, api):
                threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with self.pool.lease("main") as worker:
                    worker.config.api_port = backend.server_port
                conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
                conn.request("GET", "/v1/models")
                self.assertEqual(conn.getresponse().status, 401)
                conn.request("POST", "/v1/chat/completions", json.dumps({"model": "main", "stream": True}),
                             {"Authorization": "Bearer abcdefgh"})
                self.assertEqual(conn.getresponse().read(), b"data: hello\n\ndata: [DONE]\n\n")
                conn.close()
                self.assertEqual(seen, [{"model": "backend-id", "stream": True}])
                self.assertEqual(self.pool.status()["models"]["main"]["active"], 0)
            finally:
                api.shutdown()
                backend.shutdown()

    def test_preferred_gpu_evicts_preferred_card_before_fallback(self):
        pool = self.automatic_pool()
        def fits(cfg, route, lib, cards, reserve):
            idx = cards[0]["index"]
            occupied = any(idx in s.gpus for s in pool.live.values())
            if occupied and cards[0]["mem_free"] < cards[0]["mem_total"] - reserve:
                raise RuntimeError("Not enough VRAM")
            return {"assets": {"target_path": str(self.file)}}
        with patch.object(mp, "prepare", side_effect=fits):
            # External request (no preferred GPU): loads MAIN on GPU 0, then GEMMA on free GPU 1 without eviction.
            with pool.lease(MAIN):
                self.assertEqual(pool.live[MAIN].gpus, (0,))
            with pool.lease(GEMMA):
                self.assertEqual(pool.live[GEMMA].gpus, (1,))
                self.assertIn(MAIN, pool.live)
            # Explicit preferred GPU 0 for GEMMA parks MAIN on GPU 0 and moves GEMMA onto GPU 0.
            pool.unload(GEMMA, cold=False)
            with pool.lease(GEMMA, preferred_gpus=(0,)):
                self.assertEqual(pool.live[GEMMA].gpus, (0,))
                self.assertNotIn(MAIN, pool.live)
            self.wait_parked(pool)
            self.assertEqual(pool.status()["models"][MAIN]["state"], "ram")

    def test_subagent_routing_health_live_limits_and_safe_extras(self):
        cfg = Config(model_settings={MAIN: {
            "extra_args": "--kv-pool 1M --port 9999 --host 0.0.0.0 --prompt-cache 16",
            "extra_env": "Q27_ACT_A4X2=all CUDA_VISIBLE_DEVICES=0 AI_STATION_API_KEY=leak",
        }})
        preserved = mp.worker_config(cfg, mp.Route(MAIN, (0,)), Path("private"), preserve_extras=True)
        self.assertEqual(preserved.extra_args, "--kv-pool 1M --prompt-cache 16")
        self.assertEqual(preserved.extra_env, "Q27_ACT_A4X2=all")

        pool = self.automatic_pool()
        pool.config.main_first = True
        sub_id = mp.catalog.subagent_api_id(MAIN, pool.library)
        self.assertEqual(pool.resolve_request(sub_id), (MAIN, True))

        # Live limit updates & release_all_ram
        with pool.lease(MAIN):
            pass
        pool.unload(MAIN, cold=False)
        self.assertEqual(pool.cache.used, 7)
        pool.update_limits(ram_gib=0, idle_minutes=5, reserve_mib=1024)
        self.assertEqual(pool.idle_seconds, 300)
        self.assertEqual(pool.reserve, 1024)
        self.assertEqual(pool.cache.budget, 32 * 2**30)
        self.assertEqual(pool.release_all_ram(), [MAIN])
        self.assertEqual(pool.cache.used, 0)

        # GET /health returns 200 with loaded models
        with mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            threading.Thread(target=api.serve_forever, daemon=True).start()
            try:
                with pool.lease(MAIN):
                    conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read())
                    self.assertEqual(body["status"], "ok")
                    self.assertEqual(body["loaded"], [MAIN])
                    conn.close()
            finally:
                api.shutdown()

    def test_names_of_replaced_models_reach_the_successor(self):
        self.patch(mp, "installed_routes", return_value={"amuse-glummer-30b-v1-basalt": mp.Route("amuse-glummer-30b-v1-basalt", ())})
        pool = mp.Pool(self.pool.config, {"automatic": True}, self.file.parent)
        self.addCleanup(pool.close)
        self.assertEqual(pool.resolve_request("betta-30b-v1e-basalt"), ("amuse-glummer-30b-v1-basalt", False))
        self.assertEqual(pool.resolve_request("betta-30b-v1e-basalt-subagent"), ("amuse-glummer-30b-v1-basalt", True))
        self.assertEqual(pool.resolve_request("betta-30b"), ("betta-30b", False))

    def test_missing_models_are_explained_to_clients(self):
        pool = self.pool
        ready = {"ready": True, "assets": {"files": []}}
        absent = {"ready": False, "missing_bytes": 9, "assets": {"files": [{"role": "target", "bytes": 9, "present": False}]}}
        check = self.patch(mp.provision, "check_installation", return_value=absent)
        api_id = mp.catalog.model_api_id("muse-glimmer-basalt")
        blackwell = [dict(CARDS[0], name="NVIDIA GeForce RTX 5090")]
        self.patch(mp, "pool_cards", side_effect=lambda: {c["index"]: c for c in hardware.pool_gpus()})
        hardware.pool_gpus.return_value = blackwell
        with mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            threading.Thread(target=api.serve_forever, daemon=True).start()

            def ask(model, method="POST"):
                conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=10)
                try:
                    if method == "GET":
                        conn.request("GET", f"/v1/models/{model}")
                    else:
                        conn.request("POST", "/v1/chat/completions", json.dumps({"model": model, "messages": []}))
                    response = conn.getresponse()
                    error = json.loads(response.read())["error"]
                    return response.status, error["code"], error["message"]
                finally:
                    conn.close()

            for method in ("POST", "GET"):
                with self.subTest(method=method):
                    self.assertEqual(ask("renamed", method)[:2], (404, "model_not_found"))
                    status, code, message = ask(api_id, method)
                    self.assertEqual((status, code), (404, "model_not_ready"))
                    self.assertIn("is not installed", message)
            check.return_value = ready
            self.assertIn("not part of the running model pool", ask(api_id)[2])
            hardware.pool_gpus.return_value = []
            self.assertIn("no supported GPU", ask(api_id)[2])
            api.shutdown()

    def test_rejected_uploads_receive_the_reply_instead_of_a_reset(self):
        pool = self.pool
        pool.config.api_key = "secretkey"
        with mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            threading.Thread(target=api.serve_forever, daemon=True).start()

            def post(headers, path="/v1/chat/completions"):
                conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=10)
                try:
                    conn.request("POST", path, b"x" * 2_000_000, headers)
                    return conn.getresponse().status
                finally:
                    conn.close()

            good = {"Authorization": "Bearer secretkey"}
            for _ in range(15):
                self.assertEqual(post({"Authorization": "Bearer wrong"}), 401)
                self.assertEqual(post({**good, "Origin": "http://localhost:3000"}), 403)
                self.assertEqual(post(good, "/v1/unknown"), 404)
            api.shutdown()

    def test_a_hung_worker_does_not_delay_the_others(self):
        station = Mock()
        station.desktop_pool.pool = self.pool
        station.supervisor.snapshot.return_value = {"state": "stopped"}
        station.gpu_monitor.all_gpus = CARDS
        release, polled = threading.Event(), []
        with self.pool.lease("main"), self.pool.lease("helper"):
            hung, healthy = self.pool.live["main"], self.pool.live["helper"]

            def poll(_snap, _gpu, _host, *, config, tracker):
                polled.append(tracker)
                if tracker is hung.tracker:
                    release.wait(30)

            station._poll_engine.side_effect = poll
            try:
                started = time.monotonic()
                for _ in range(2):
                    app.Station._poll_metrics_once(station)
                self.assertLess(time.monotonic() - started, 5)
                self.assertEqual(sum(t is healthy.tracker for t in polled), 2)
                self.assertEqual(sum(t is hung.tracker for t in polled), 1)
                self.assertEqual(station._vram_guard_tick.call_count, 6)  # Two workers and the main engine, twice.
                self.assertTrue(hung.tracker.snapshot()["history"])
            finally:
                release.set()
                hung.poll.join(10)

    def test_openai_and_sillytavern_model_discovery_and_compat_endpoints(self):
        local_id = "local:artemis-31b-q5-k-s"
        pool = self.automatic_pool()
        pool.routes[local_id] = mp.Route(local_id, ())
        pool.config.api_key = "secretkey"
        seen: list[tuple[str, str, dict | bytes | None]] = []

        class Backend(mp.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                del format, args

            def do_GET(self):
                seen.append(("GET", self.path, None))
                if self.path == "/props":
                    body = json.dumps({
                        "chat_template": "{{ messages }}",
                        "default_generation_settings": {"n_ctx": 65536},
                    }).encode()
                elif self.path == "/slots":
                    body = json.dumps([{"id": 0, "state": 0}]).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b""
                payload = json.loads(raw) if raw else None
                seen.append(("POST", self.path, payload))
                body = json.dumps({"ok": True, "path": self.path, "tokens": [1, 2, 3]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with mp.ThreadingHTTPServer(("127.0.0.1", 0), Backend) as backend, \
                mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(pool)) as api:
            for server in (backend, api):
                threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                auth = {"Authorization": "Bearer secretkey"}
                xkey = {"X-API-Key": "secretkey"}
                conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)

                # All standard /v1/models and /models variants work without loading any model.
                for path in ("/v1/models", "/v1/models/", "/v1/models?detailed=true", "/models", "/models/"):
                    conn.request("GET", path, headers=xkey)
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200, path)
                    doc = json.loads(resp.read())
                    self.assertEqual(doc["object"], "list")
                    self.assertEqual([m["id"] for m in doc["data"]], [MAIN, GEMMA, local_id, *mp.routing.ALIASES])
                    self.assertEqual(doc["models"], doc["data"])
                    self.assertIsInstance(doc["data"][0]["created"], int)
                    self.assertEqual(doc["data"][0]["status"]["value"], "unloaded")
                    self.assertGreater(doc["data"][0]["context_length"], 0)
                    self.assertEqual(doc["data"][0]["meta"]["n_ctx"], doc["data"][0]["context_length"])
                self.assertEqual(pool.live, {})

                # HEAD on /v1/models and /v1/health returns 200 with empty body.
                for path in ("/v1/models", "/models", "/health", "/v1/health"):
                    conn.request("HEAD", path, headers=auth)
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200, path)
                    self.assertGreater(int(resp.getheader("Content-Length", "0")), 0)
                    self.assertEqual(resp.read(), b"")

                # Single model lookup supports URL-encoded local:... IDs and API aliases.
                conn.request("GET", "/v1/models/local%3Aartemis-31b-q5-k-s", headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["id"], local_id)

                conn.request("GET", f"/models/{mp.catalog.model_api_id(GEMMA, pool.library)}", headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["id"], GEMMA)

                conn.request("GET", "/v1/models/does-not-exist", headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 404)
                resp.read()

                # Omitting model when nothing is loaded returns 400.
                conn.request("POST", "/v1/chat/completions", json.dumps({"messages": []}), headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 400)
                resp.read()

                # Load GEMMA: running model moves to the front of /v1/models with status=loaded.
                with pool.lease(GEMMA) as worker:
                    worker.config.api_port = backend.server_port
                    worker.plan = {"context": 65536, "family": "gemma4", "tuning": {
                        "reasoning_budget": 4096, "auto_reasoning_budget": True,
                    }}
                    pool.live[GEMMA].plan = {"context": 65536}

                conn.request("GET", "/v1/models", headers=auth)
                resp = conn.getresponse()
                doc = json.loads(resp.read())
                self.assertEqual([m["id"] for m in doc["data"]], [GEMMA, MAIN, local_id, *mp.routing.ALIASES])
                self.assertEqual(doc["data"][0]["status"]["value"], "loaded")
                self.assertEqual(doc["data"][0]["context_length"], 65536)
                self.assertEqual(doc["data"][1]["status"]["value"], "unloaded")

                # /props, /slots, /tokenize, /detokenize forward to running worker without triggering cold loads.
                conn.request("GET", f"/props?model={GEMMA}", headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["default_generation_settings"]["n_ctx"], 65536)

                conn.request("GET", f"/props?model={MAIN}", headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 404)
                resp.read()
                self.assertEqual(list(pool.live), [GEMMA])

                conn.request("GET", "/slots", headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())[0]["id"], 0)

                conn.request("POST", "/slots/0?action=erase", headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                resp.read()

                conn.request("POST", "/v1/tokenize", json.dumps({"model": GEMMA, "content": "hi"}), headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["tokens"], [1, 2, 3])

                conn.request("POST", "/tokenize", json.dumps({"model": MAIN, "content": "hi"}), headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 503)
                resp.read()
                self.assertEqual(list(pool.live), [GEMMA])

                # Non-/v1, trailing/double slash, llama.cpp /completion, empty model default, and chunked POST.
                conn.request("POST", "/chat/completions", json.dumps({"model": "", "messages": []}), headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["path"], "/v1/chat/completions")

                conn.request("POST", "/v1//chat/completions/", json.dumps({"messages": []}), headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["path"], "/v1/chat/completions")

                conn.request("POST", "/completion", json.dumps({"prompt": "Hello"}), headers=auth)
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["path"], "/completion")

                chunk_payload = json.dumps({"model": GEMMA, "prompt": "Chunked"}).encode()
                chunk_wire = f"{len(chunk_payload):x}\r\n".encode() + chunk_payload + b"\r\n0\r\n\r\n"
                conn.request("POST", "/completions", chunk_wire,
                             headers={**auth, "Transfer-Encoding": "chunked"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["path"], "/v1/completions")

                for path, opts, budget in [
                    ("/chat/completions", {"max_tokens": 1024}, 512),
                    ("/v1/chat/completions", {"max_completion_tokens": 401}, 200),
                    ("/v1/responses", {"max_output_tokens": 128}, 64),
                    ("/v1/chat/completions", {"max_tokens": 32000}, None),
                    ("/chat/completions", {"max_tokens": 512, "reasoning_budget_tokens": 80}, 80),
                    ("/completions", {"max_tokens": 128}, None),
                ]:
                    payload = {"model": GEMMA, "temperature": 0, "stream": True, **opts}
                    conn.request("POST", path, json.dumps(payload), headers=auth)
                    resp = conn.getresponse()
                    resp.read()
                    self.assertEqual(resp.status, 200)
                    expected = dict(payload, model="backend-id")
                    if budget is not None:
                        expected["reasoning_budget_tokens"] = budget
                    self.assertEqual(seen[-1][2], expected)

                # Origin header on POST remains blocked for CSRF defense.
                conn.request("POST", "/v1/chat/completions", json.dumps({"model": GEMMA}),
                             headers={**auth, "Origin": "https://evil.example"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 403)
                resp.read()

                # Close connection and verify forwarded paths and clean lease release.
                conn.close()
                self.assertEqual(pool.status()["models"][GEMMA]["active"], 0)
                self.assertIn(("GET", "/props", None), seen)
                self.assertIn(("GET", "/slots", None), seen)
                self.assertIn(("POST", "/slots/0?action=erase", None), seen)
                self.assertIn(("POST", "/tokenize", {"model": "backend-id", "content": "hi"}), seen)
                self.assertIn(("POST", "/completion", {"prompt": "Hello"}), seen)
                self.assertIn(("POST", "/v1/completions", {"model": "backend-id", "prompt": "Chunked"}), seen)
            finally:
                api.shutdown()
                backend.shutdown()

    def test_unload_and_planning_and_stop_release_pool_lock(self):
        pin_entered = threading.Event()
        pin_release = threading.Event()

        def blocking_pin(_view, cancel=None):
            pin_entered.set()
            while not pin_release.wait(0.01):
                if cancel is not None and cancel.is_set():
                    raise weight_cache.PinCancelled()

        self.pin.side_effect = blocking_pin
        with self.pool.lease("main"), self.pool.lease("helper"):
            pass

        # 1) Synchronous unload(cold=False) releases Pool.changed during map_and_pin()
        with ThreadPoolExecutor(max_workers=2) as executor:
            unload_job = executor.submit(self.pool.unload, "main", False)
            self.assertTrue(pin_entered.wait(2))
            self.assertEqual(self.pool.status()["models"]["main"]["state"], "parking")
            with self.pool.lease("helper", timeout=1) as helper_worker:
                self.assertEqual(helper_worker.state, "running")
            pin_release.set()
            unload_job.result(timeout=3)
        self.assertEqual(self.pool.status()["models"]["main"]["state"], "ram")

        # 2) Blocking worker.stop() releases Pool.changed so other GPUs & status remain responsive
        stop_entered = threading.Event()
        stop_release = threading.Event()
        with self.pool.lease("main") as main_worker:
            pass

        def slow_stop():
            stop_entered.set()
            stop_release.wait(5)
            return True, ""

        main_worker.stop.side_effect = slow_stop
        with ThreadPoolExecutor(max_workers=1) as executor:
            unload_job = executor.submit(self.pool.unload, "main", True)
            self.assertTrue(stop_entered.wait(2))
            self.assertEqual(self.pool.status()["models"]["main"]["state"], "stopping")
            with self.pool.lease("helper", timeout=1) as helper_worker:
                self.assertEqual(helper_worker.state, "running")
            stop_release.set()
            unload_job.result(timeout=3)

        # 3) Blocking prepare() releases Pool.changed so status & running models on other GPUs respond
        prep_entered = threading.Event()
        prep_release = threading.Event()

        def slow_prepare(*args, **kwargs):
            prep_entered.set()
            prep_release.wait(5)
            return {"assets": {"target_path": str(self.file)}}

        with patch.object(mp, "prepare", side_effect=slow_prepare), ThreadPoolExecutor(max_workers=1) as executor:
            load_job = executor.submit(lambda: self.pool.lease("main").__enter__())
            self.assertTrue(prep_entered.wait(2))
            self.assertEqual(self.pool.status()["models"]["main"]["state"], "starting")
            with self.pool.lease("helper", timeout=1):
                pass
            prep_release.set()
            load_job.result(timeout=3)
            with self.pool.changed:
                self.pool.live["main"].active -= 1

    def test_extra_vram_reserve_forwarded_to_build_launch_spec_and_plan_again(self):
        pool = self.automatic_pool()
        seen = []
        captured_launch = []

        def fake_build(cfg, model_id, backend, card, **kwargs):
            seen.append(kwargs.get("extra_vram_reserve_mib"))
            return dict(
                ok=True, assets={"target_path": str(self.file)}, engine="basalt",
                env={"CUDA_VISIBLE_DEVICES": "0"}, cmd=["basalt"], plan={"needed_gib": 10},
            )

        def forward_prepare(cfg, route, lib, cards, reserve, extra_vram_reserve_mib=0):
            cfg.backend = "cuda"
            out = mp._prepare_backend(cfg, route, lib, cards, reserve, extra_vram_reserve_mib=extra_vram_reserve_mib)
            captured_launch.append(out)
            return out

        pool.set_extra_vram_reserve(MAIN, 1280)
        self.assertEqual(pool._extra_reserve_for(pool.routes[MAIN]), 1280)
        pool.extra_vram_reserve_mib = 640
        pool.set_extra_vram_reserve(MAIN, 0)
        self.assertEqual(pool._extra_reserve_for(pool.routes[MAIN]), 640)
        pool.set_extra_vram_reserve(MAIN, 1536)

        with patch.object(mp, "prepare", side_effect=forward_prepare), \
                patch.object(mp.supervisor, "build_launch_spec", side_effect=fake_build):
            with pool.lease(MAIN):
                pass
            self.assertTrue(captured_launch)
            captured_launch[-1]["plan_again"]()
        self.assertEqual(seen, [1536, 1536])

    def test_blocked_queued_start_wakes_other_free_gpu_and_park_loop(self):
        pool = self.dynamic_pool(capacity=1, dual=True)
        entered_plan = threading.Event()
        release_plan = threading.Event()
        real_placement = mp.placement.side_effect

        def controlled_placement(route, reserve, rows):
            if pool.starting == "b":
                if route.gpus == (0,) and rows[0]["mem_free"] != rows[0]["mem_total"]:
                    entered_plan.set()
                    release_plan.wait(3)
                    raise RuntimeError("Not enough VRAM")
                if route.gpus == (1,):
                    raise RuntimeError("Not enough VRAM")
            return real_placement(route, reserve, rows)

        with ThreadPoolExecutor(max_workers=2) as ex:
            with pool.lease("a"):
                with patch.object(mp, "placement", side_effect=controlled_placement):
                    pool.routes["b"] = mp.Route(GEMMA, (0,))
                    pool.routes["helper"] = mp.Route(GEMMA, (1,))
                    f_blocked = ex.submit(lambda: pool.lease("b", timeout=0.5).__enter__())
                    self.assertTrue(entered_plan.wait(2))
                    # While "b" holds pool.starting, queue both a park job for "c" and a waiter for free GPU 1 ("helper")
                    with pool.changed:
                        dummy_slot = mp.Resident(self.worker(pool.config), (self.file,))
                        pool._schedule_park("c", dummy_slot)
                    f_helper = ex.submit(lambda: pool.lease("helper", timeout=2).__enter__())
                    with pool.changed:
                        self.assertTrue(pool.changed.wait_for(lambda: pool.waiting["helper"] == 1, 2))
                    release_plan.set()
                    helper_worker = f_helper.result(timeout=2)
                    self.assertEqual(helper_worker.state, "running")
                    with pool.changed:
                        pool.live["helper"].active -= 1
                    self.wait_parked(pool)
                    self.assertIn("c", pool.cache.entries)
                    with self.assertRaises(mp.PoolConflictError):
                        f_blocked.result(timeout=2)

    def test_blocked_pinned_migration_does_not_starve_idle_resident(self):
        pool = self.automatic_pool()
        gpu0 = mp.routing.gpu_id(CARDS[0])
        gpu1 = mp.routing.gpu_id(CARDS[1])

        def single_slot_fits(cfg, route, lib, cards, reserve):
            idx = cards[0]["index"]
            occupied = any(idx in s.gpus for s in pool.live.values())
            if occupied and cards[0]["mem_free"] < cards[0]["mem_total"] - reserve:
                raise RuntimeError("Not enough VRAM")
            return {"assets": {"target_path": str(self.file)}}

        with patch.object(mp, "prepare", side_effect=single_slot_fits), ThreadPoolExecutor(max_workers=1) as ex:
            # MAIN idle on GPU 0, GEMMA active on GPU 1
            with pool.lease(MAIN, preferred_gpus=(0,)):
                self.assertEqual(pool.live[MAIN].device_ids, (gpu0,))
            with pool.lease(GEMMA, preferred_gpus=(1,)):
                self.assertEqual(pool.live[GEMMA].device_ids, (gpu1,))
                migrated = ex.submit(lambda: pool.lease(MAIN, required_gpu=gpu1, timeout=5).__enter__())
                with pool.changed:
                    self.assertTrue(pool.changed.wait_for(lambda: bool(pool._blocked_tickets), 2))
                # Unpinned request for idle resident MAIN on GPU 0 must succeed immediately!
                started = time.monotonic()
                with pool.lease(MAIN, timeout=1) as w:
                    self.assertEqual(pool.live[MAIN].device_ids, (gpu0,))
                    self.assertEqual(w.state, "running")
                self.assertLess(time.monotonic() - started, 0.5)
            # After GEMMA finishes on GPU 1, the blocked migration ticket succeeds
            moved_worker = migrated.result(timeout=3)
            self.assertEqual(pool.live[MAIN].device_ids, (gpu1,))
            self.assertEqual(moved_worker.state, "running")
            with pool.changed:
                pool.live[MAIN].active -= 1

    def test_lease_and_close_abort_blocked_idle_benchmark_promptly(self):
        from ai_station import benchmark

        received = threading.Event()
        release = threading.Event()

        class HangingBackend(mp.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                received.set()
                release.wait(10)

        with mp.ThreadingHTTPServer(("127.0.0.1", 0), HangingBackend) as backend:
            threading.Thread(target=backend.serve_forever, daemon=True).start()
            try:
                # 1) pool.lease() aborts blocked lease_resident() benchmark probe in <0.5s
                pool = self.automatic_pool()
                with pool.lease(MAIN) as w:
                    w.config.api_port = backend.server_port
                cancel = threading.Event()
                outcome = []

                def idle_check():
                    try:
                        with pool.lease_resident(MAIN, cancel) as worker:
                            benchmark.request(worker, cancel, [benchmark.user("hi")], stream=False)
                    except BaseException as exc:
                        outcome.append(exc)

                t = threading.Thread(target=idle_check, daemon=True)
                t.start()
                self.assertTrue(received.wait(2))
                started = time.monotonic()
                with pool.lease(MAIN, timeout=2):
                    pass
                t.join(2)
                self.assertLess(time.monotonic() - started, 0.5)
                self.assertFalse(t.is_alive())
                self.assertEqual(len(outcome), 1)
                self.assertIsInstance(outcome[0], benchmark.Cancelled)

                # 2) pool.close() aborts blocked tuning_trial() probe in <0.5s
                received.clear()
                outcome.clear()
                cancel2 = threading.Event()
                device = mp.routing.gpu_id(CARDS[0])

                def prepare_trial(cfg, *args):
                    return dict(
                        cmd=["server"], engine="basalt", engine_label="v1",
                        assets={"target_path": str(self.file)},
                        plan=dict(slots=cfg.slots, context=cfg.context_size or 32768),
                    )

                def idle_tune():
                    try:
                        with pool.tuning_trial(MAIN, device, {}, cancel2) as (slot, _scope, _shape):
                            slot.worker.config.api_port = backend.server_port
                            benchmark.request(slot.worker, cancel2, [benchmark.user("hi")], stream=False)
                    except BaseException as exc:
                        outcome.append(exc)

                with patch.object(mp, "prepare", side_effect=prepare_trial):
                    t2 = threading.Thread(target=idle_tune, daemon=True)
                    t2.start()
                    self.assertTrue(received.wait(2))
                    started2 = time.monotonic()
                    pool.close()
                    t2.join(2)
                    self.assertLess(time.monotonic() - started2, 0.5)
                    self.assertFalse(t2.is_alive())
                    self.assertEqual(len(outcome), 1)
                    self.assertIsInstance(outcome[0], benchmark.Cancelled)
            finally:
                release.set()
                backend.shutdown()

    def test_tuning_trial_rejects_occupied_gpu_unless_allow_evict(self):
        pool = self.automatic_pool()
        device = mp.routing.gpu_id(CARDS[0])
        cancel = threading.Event()

        def prepare_trial(cfg, *args):
            return dict(
                cmd=["server"], engine="basalt", engine_label="v1",
                assets={"target_path": str(self.file)},
                plan=dict(slots=cfg.slots, context=cfg.context_size or 32768),
            )

        with patch.object(mp, "prepare", side_effect=prepare_trial):
            with pool.lease(GEMMA, preferred_gpus=(0,)) as gemma_worker:
                pass
            # Idle tuning (allow_evict=False) refuses occupied GPU instead of measuring on half-full VRAM
            with self.assertRaises(mp.PoolConflictError) as ctx:
                with pool.tuning_trial(MAIN, device, {}, cancel):
                    self.fail("Should have rejected occupied GPU")
            self.assertEqual(ctx.exception.code, "device_occupied")
            self.assertIn(GEMMA, pool.live)
            gemma_worker.stop.assert_not_called()

            # Manual tuning (allow_evict=True) stops displaced idle resident cleanly before measuring
            with pool.tuning_trial(MAIN, device, {}, cancel, allow_evict=True) as (slot, _scope, _shape):
                self.assertIsNotNone(slot)
                self.assertNotIn(GEMMA, pool.live)
            gemma_worker.stop.assert_called_once()

    def test_chunked_transfer_trailers_are_capped(self):
        with mp.ThreadingHTTPServer(("127.0.0.1", 0), mp.handler_for(self.pool)) as api:
            threading.Thread(target=api.serve_forever, daemon=True).start()
            try:
                payload = json.dumps({"model": "main", "messages": []}).encode()
                head = f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n"

                def send_chunked(trailers: bytes) -> tuple[int, dict]:
                    conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=5)
                    try:
                        conn.request(
                            "POST", "/pool/unload", head + trailers + b"\r\n",
                            headers={"Transfer-Encoding": "chunked"},
                        )
                        resp = conn.getresponse()
                        return resp.status, json.loads(resp.read())
                    finally:
                        conn.close()

                # Small valid trailers succeed
                status, _ = send_chunked(b"X-One: 1\r\nX-Two: 2\r\n")
                self.assertEqual(status, 200)

                # > 64 trailer lines rejected with 400
                too_many_lines = b"".join(f"X-T{i}: v\r\n".encode() for i in range(65))
                status, body = send_chunked(too_many_lines)
                self.assertEqual(status, 400)
                self.assertIn("Chunked trailers exceed limit", body["error"]["message"])

                # > 32 KiB total trailer bytes rejected with 400
                too_many_bytes = (b"X-Big: " + b"a" * 5000 + b"\r\n") * 7
                status, body = send_chunked(too_many_bytes)
                self.assertEqual(status, 400)
                self.assertIn("Chunked trailers exceed limit", body["error"]["message"])
            finally:
                api.shutdown()

    def test_park_clears_parking_state_on_unexpected_exception_so_close_never_deadlocks(self):
        with self.pool.lease("main"):
            pass
        with patch.object(self.pool.cache, "map_and_pin", side_effect=RuntimeError("unexpected pin crash")):
            with self.assertRaisesRegex(RuntimeError, "unexpected pin crash"):
                self.pool.unload("main", False)
        self.assertIsNone(self.pool._parking_name)
        self.assertEqual(self.pool._parking_bytes, 0)
        self.assertIsNone(self.pool._parking_cancel)

        closed = threading.Event()

        def do_close():
            self.pool.close()
            closed.set()

        t = threading.Thread(target=do_close, daemon=True)
        t.start()
        self.assertTrue(closed.wait(2), "Pool.close() deadlocked after unexpected _park exception")

    def test_tuning_trial_honors_cancel_after_cancel_park_before_stopping_residents(self):
        from ai_station import benchmark

        pool = self.automatic_pool()
        device = mp.routing.gpu_id(CARDS[0])

        def prepare_trial(cfg, *args):
            return dict(
                cmd=["server"], engine="basalt", engine_label="v1",
                assets={"target_path": str(self.file)},
                plan=dict(slots=cfg.slots, context=cfg.context_size or 32768),
            )

        with patch.object(mp, "prepare", side_effect=prepare_trial):
            with pool.lease(GEMMA, preferred_gpus=(0,)) as gemma_worker:
                pass

            # 1) Cancel arrives while waiting for _cancel_park() on initial occupants before _stop_many().
            cancel1 = threading.Event()
            park_ev1 = threading.Event()
            with pool.changed:
                pool._parking_name = GEMMA
                pool._parking_cancel = park_ev1

            def finish_park1():
                if park_ev1.wait(2):
                    cancel1.set()
                    with pool.changed:
                        pool._parking_name = None
                        pool._parking_cancel = None
                        pool.changed.notify_all()

            t1 = threading.Thread(target=finish_park1, daemon=True)
            t1.start()
            with self.assertRaises(benchmark.Cancelled):
                with pool.tuning_trial(MAIN, device, {}, cancel1, allow_evict=True):
                    self.fail("Cancelled trial must not proceed")
            t1.join(2)
            self.assertIn(GEMMA, pool.live)
            gemma_worker.stop.assert_not_called()
            self.assertIsNone(pool.starting)

            # 2) Cancel arrives while waiting for _cancel_park() on index_occupants before _stop_many().
            cancel2 = threading.Event()
            park_ev2 = threading.Event()
            with pool.changed:
                pool.live[GEMMA].device_ids = ("stale-device-id",)
                pool._parking_name = GEMMA
                pool._parking_cancel = park_ev2

            def finish_park2():
                if park_ev2.wait(2):
                    cancel2.set()
                    with pool.changed:
                        pool._parking_name = None
                        pool._parking_cancel = None
                        pool.changed.notify_all()

            t2 = threading.Thread(target=finish_park2, daemon=True)
            t2.start()
            with self.assertRaises(benchmark.Cancelled):
                with pool.tuning_trial(MAIN, device, {}, cancel2, allow_evict=True):
                    self.fail("Cancelled trial must not proceed")
            t2.join(2)
            self.assertIn(GEMMA, pool.live)
            gemma_worker.stop.assert_not_called()
            self.assertIsNone(pool.starting)
