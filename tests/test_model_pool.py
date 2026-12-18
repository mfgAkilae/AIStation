"""Placement, idle-only eviction, routing and memory lifetime checks without CUDA."""

import http.client
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from ai_station import hardware, model_pool as mp, vram, weight_cache
from ai_station.config import Config
from ai_station.weight_cache import WeightCache


MAIN = "qwen4-basalt"
GEMMA = "gemma4-31b-q4xl-32g"
CARDS = [
    dict(index=0, uuid="GPU-main", name="NVIDIA GeForce RTX 5090", vendor="nvidia",
         mem_free=30000, mem_total=32607),
    dict(index=1, uuid="GPU-helper", name="NVIDIA GeForce RTX 3080 Ti", vendor="nvidia",
         mem_free=11000, mem_total=12288),
]


class PlacementTests(unittest.TestCase):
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

    def test_profile_validation(self):
        for row in ({"gpus": []}, {"gpus": [True]}, {"gpus": [0, 0]}, {"gpus": [0, 1]},
                    {"gpus": [0], "ram": True}, {"gpus": [1], "model": "missing"},
                    {"gpus": [1], "args": "--gpu 0"}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                mp.parse_profile({"models": {MAIN: row}}, None)

    def test_no_fallback_to_unrequested_gpu(self):
        with patch.object(hardware, "_query_nvidia", return_value=CARDS):
            self.assertRaises(RuntimeError, mp.placement, mp.Route(MAIN, (2,)), 512)
            self.assertRaises(RuntimeError, mp.placement, mp.Route(MAIN, (1,)), 12000)
            self.assertEqual(mp.placement(mp.Route(MAIN, (1,)), 500)[0]["mem_free"], 10500)
        with patch.object(hardware, "_query_nvidia", return_value=[dict(CARDS[1], mem_free=None)]):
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
        with self.assertRaisesRegex(RuntimeError, "available"):
            mp.prepare(Config(), mp.Route(GEMMA, (0,)), None, CARDS[:1], 512)

    @patch.object(mp.supervisor, "build_launch_spec")
    def test_basalt_peer_requires_supported_runtime(self, build):
        build.return_value = dict(ok=True, assets={}, engine="basalt", env={"CUDA_VISIBLE_DEVICES": "0"},
                                  cmd=["--gpu", "0"], plan={"needed_gib": 26})
        route = mp.Route("qwen4-basalt-mxfp8", (0, 1))
        with self.assertRaisesRegex(RuntimeError, "peer support"):
            mp.prepare(Config(), route, None, CARDS, 512)


class PoolTests(unittest.TestCase):
    def setUp(self):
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
        self.pool = mp.Pool(cfg, profile, root)
        self.addCleanup(self.pool.close)
        for obj, attr, result in [
            (mp, "placement", CARDS), (mp, "prepare", {"assets": {"target_path": str(self.file)}}),
            (hardware, "host_memory_gib", (64, 32)),
        ]:
            self.patch(obj, attr, return_value=result)
        self.patch(mp.supervisor, "Supervisor", side_effect=self.worker)
        self.pin = self.patch(weight_cache, "_pin")

    def patch(self, obj, attr, **kwargs):
        p = patch.object(obj, attr, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    @staticmethod
    def worker(cfg):
        worker = Mock(config=cfg, state="running", api_model_id="backend-id")
        worker.start.return_value = worker.stop.return_value = (True, "")
        return worker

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
            self.assertEqual(self.pool.status()["ram_bytes"], 7)
        with self.pool.lease("main"):
            self.assertEqual(self.pool.status()["ram_bytes"], 0)
        with self.pool.lease("both"):
            helper.stop.assert_called_once()
            self.assertEqual(list(self.pool.live), ["both"])
        self.pool.unload("main", True)
        self.assertFalse(self.pool.cache.used)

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
