"""Desktop pool integration with loopback HTTP and isolated station settings."""

import json
import socket
import threading
import time
import unittest
from contextlib import ExitStack
from unittest.mock import patch
from urllib.request import urlopen

from ai_station import app, pool_control, routing, settings, weight_cache
from ai_station.config import Config
from tests.dashboard import dashboard_source
from tests.isolation import isolated_env
from tests.test_app_and_settings import _req


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class DesktopPoolTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = stack.enter_context(isolated_env())
        self.cfg = Config(storage_dir=str(self.root), config_path=str(self.root / "station.json"),
                          api_port=free_port(), station_port=free_port(), check_updates=False, open_window=False)
        self.data = {"port": self.cfg.api_port, "autostart": True, "profile": {
            "ram_gib": 16, "reserve_mib": 512,
            "models": {"main": {"model": "qwen4-basalt", "gpus": [0], "ram": True}},
        }}
        self.cards = [{"vendor": "nvidia", "index": 0}]

    def test_automatic_desktop_lists_installed_ids_without_saving_generated_rows(self):
        mp = pool_control.model_pool
        control = pool_control.DesktopPool(self.cfg)
        self.addCleanup(control.stop, shutdown=True)
        self.assertTrue(control.settings["profile"]["automatic"])
        self.data["profile"]["automatic"] = True
        routes = {"local:tiny": mp.Route("local:tiny", ())}
        with patch.object(mp.hardware, "pool_gpus", return_value=self.cards), patch.object(
                mp, "installed_routes", return_value=routes):
            control.configure(self.data, None, self.cards, start=True)
        with urlopen(f"http://127.0.0.1:{control.port}/v1/models", timeout=2) as res:
            self.assertEqual([m["id"] for m in json.load(res)["data"]], ["local:tiny", *routing.ALIASES])
        self.assertEqual(control.pool.live, {})
        self.assertTrue(control.snapshot()["status"]["dynamic"])
        with self.assertRaisesRegex(ValueError, "Automatic"):
            control.tune("local:tiny", {}, self.cards)
        self.assertEqual(json.loads(control.path.read_text()), self.data)

    def test_capability_discovery_and_persistent_routing_profile(self):
        from ai_station.config import load_config
        mp = pool_control.model_pool
        station = app.Station(self.cfg)
        self.addCleanup(station.shutdown)
        mid = "qwen4-basalt"
        inventory = patch.object(mp.hardware, "pool_gpus", return_value=self.cards)
        inventory.start()
        self.addCleanup(inventory.stop)
        with patch.object(mp, "installed_routes", return_value={mid: mp.Route(mid, ())}):
            station.desktop_pool.start_transparent(station.library, self.cards)
        with app.make_http_server(station) as httpd:
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{httpd.server_port}/api/routing"
            try:
                status, raw = _req(f"http://127.0.0.1:{self.cfg.api_port}/v1/capabilities")
                self.assertEqual(status, 200)
                caps = json.loads(raw)
                self.assertEqual(len(caps["virtual"]), 6)
                self.assertIsNone(caps["models"][0]["tools"])
                self.assertGreater(caps["models"][0]["context"], 0)
                self.assertFalse(station.desktop_pool.pool.live)
                alias = "station/subagent"
                self.assertEqual(json.loads(_req(url)[1])["profiles"][alias]["priority"], "background")
                policy = {"models": [mid], "priority": "normal", "fallback": False}
                self.assertEqual(_req(url, {"alias": alias, "profile": policy})[0], 200)
                self.assertEqual(load_config(self.cfg.config_path).routing_profiles[alias], policy)
                for bad in ({"models": ["unknown"]}, {"models": [mid, mid]}, {"priority": "urgent"},
                            {"fallback": False}, {"models": "abc"}, {"fallback": 0}):
                    self.assertEqual(_req(url, {"alias": alias, "profile": bad})[0], 400)
                state = json.loads(_req(url)[1])
                self.assertEqual(state["profiles"][alias], policy)
                self.assertEqual(state["placements"][alias]["mode"], "auto")
                self.assertEqual(state["auto_placements"][alias]["target"], 0)
                for bad_gpu in (True, 0, "0", "gpu-" + "0"*20, None, []):
                    self.assertEqual(_req(url, {"alias": alias, "profile": dict(policy, gpu=bad_gpu)})[0], 400)
                pinned = dict(policy, gpu=caps["gpus"][0]["id"])
                status, raw = _req(url, {"alias": alias, "profile": pinned})
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(raw)["placements"][alias]["mode"], "manual")
                self.assertEqual(load_config(self.cfg.config_path).routing_profiles[alias], pinned)
                self.assertEqual(_req(url, {"alias": alias, "profile": dict(policy, gpu="auto")})[0], 200)
                self.assertEqual(load_config(self.cfg.config_path).routing_profiles[alias], policy)
                self.assertEqual(_req(url, {"alias": alias, "profile": {}})[0], 200)
                self.assertEqual(load_config(self.cfg.config_path).routing_profiles, {})
            finally:
                httpd.shutdown()

    def test_import_copy_and_persist_without_mutating_cli_profile(self):
        path = self.root / "model-pool.json"
        original = json.dumps(self.data["profile"])
        path.write_text(original, encoding="utf-8")
        control = pool_control.DesktopPool(self.cfg)
        self.assertEqual(control.settings["profile"], self.data["profile"])
        self.assertFalse(control.settings["autostart"])
        self.data["profile"]["ram_gib"] = 32
        control.configure(self.data, None, self.cards, start=False)
        self.assertIsNone(control.pool)
        self.assertEqual(pool_control.DesktopPool(self.cfg).settings, self.data)
        self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_invalid_or_busy_port_and_missing_device_leave_profile_intact(self):
        control = pool_control.DesktopPool(self.cfg)
        self.assertEqual(control.settings["port"], self.cfg.api_port)
        self.addCleanup(control.stop, shutdown=True)
        for port in (0, True, 99999):
            with self.assertRaises(ValueError):
                control.configure(dict(self.data, port=port), None, self.cards, start=True)
        with self.assertRaisesRegex(ValueError, "NVIDIA"):
            control.configure(self.data, None, [], start=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            self.cfg.api_port = sock.getsockname()[1]
            with self.assertRaisesRegex(RuntimeError, "port"):
                control.configure(self.data, None, self.cards, start=True)
        self.cfg.api_port = self.cfg.station_port
        with self.assertRaisesRegex(ValueError, "dashboard"):
            control.configure(self.data, None, self.cards, start=True)
        self.assertFalse(control.path.exists())
        self.assertIsNone(control.pool)

    def test_failed_pool_save_releases_port_for_immediate_retry(self):
        control = pool_control.DesktopPool(self.cfg)
        self.addCleanup(control.stop, shutdown=True)
        with patch.object(pool_control, "_atomic_write_json", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                control.configure(self.data, None, self.cards, start=True)
        self.assertIsNone(control.pool)
        control.configure(self.data, None, self.cards, start=True)
        with urlopen(f"http://127.0.0.1:{control.port}/v1/models", timeout=2) as res:
            self.assertEqual(json.load(res)["data"][0]["id"], "main")

    def test_failed_rebind_and_failed_save_preserve_old_listener_and_allow_retry(self):
        control = pool_control.DesktopPool(self.cfg)
        self.addCleanup(control.stop, shutdown=True)
        control.configure(self.data, None, self.cards, start=True)
        old = self.cfg.api_port
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            new = busy.getsockname()[1]
            with self.assertRaisesRegex(RuntimeError, "port"):
                settings.apply_settings(self.cfg, {"api_port": new}, prepare_rebind=control.prepare_rebind)
        self.assertFalse(self.cfg.save_path().exists())
        with patch.object(settings, "save_settings", side_effect=OSError("disk full")), self.assertRaises(OSError):
            settings.apply_settings(self.cfg, {"api_port": new}, prepare_rebind=control.prepare_rebind)
        self.assertEqual((self.cfg.api_port, control.port), (old, old))
        with urlopen(f"http://127.0.0.1:{old}/v1/models", timeout=2) as res:
            self.assertEqual(res.status, 200)
        settings.apply_settings(self.cfg, {"api_port": new}, prepare_rebind=control.prepare_rebind)
        self.assertEqual((self.cfg.api_port, control.port), (new, new))
        self.assertEqual(json.loads(self.cfg.save_path().read_text())["api_port"], new)

    def test_async_pool_switch_rejects_overlap_before_changing_selection(self):
        station = app.Station(self.cfg)
        self.addCleanup(station.shutdown)
        old, new = "qwen4-basalt", "gemma4-31b-q4xl-32g"
        station._select_switch_model(old, persist=False)
        station.gpu_monitor.all_gpus = self.cards
        pool = pool_control.model_pool.Pool(self.cfg, self.data["profile"], self.root)
        self.addCleanup(pool.close)
        pool.automatic = True
        pool.routes[new] = pool.routes["main"]
        pool.starting = old
        with patch.object(station.desktop_pool, "pool", pool), patch.object(station, "planning_cards", return_value=(None, [])), \
                patch.object(station.setup, "check", return_value={"state": "ready"}), patch.object(app, "save_settings") as save:
            ok, msg = station.switch_model(new, async_start=True)
            self.assertFalse(ok)
            self.assertIn(old, msg)
            self.assertEqual((station.active_model_id, station.config.model), (old, old))
            save.assert_not_called()
        pool.starting = None

    def test_legacy_pool_port_follows_station_and_preserves_live_listener(self):
        path = self.root / "station.pool.json"
        legacy = dict(self.data, port=8004)
        path.write_text(json.dumps(legacy), encoding="utf-8")
        control = pool_control.DesktopPool(self.cfg)
        self.addCleanup(control.stop, shutdown=True)
        self.assertEqual(control.settings["port"], self.cfg.api_port)
        self.assertTrue(control.settings["autostart"])
        self.assertEqual(control.settings["profile"], legacy["profile"])
        bound = self.cfg.api_port
        control.configure(legacy, None, self.cards, start=True)
        self.assertEqual(json.loads(path.read_text())["port"], bound)
        self.cfg.api_port = free_port()
        self.assertEqual(control.port, bound)
        with urlopen(f"http://127.0.0.1:{bound}/v1/models", timeout=2) as res:
            self.assertEqual(json.load(res)["data"][0]["id"], "main")
        control.stop()
        self.assertEqual(control.snapshot()["settings"]["port"], self.cfg.api_port)
        control.configure(legacy, None, self.cards, start=True)
        self.assertEqual(control.port, self.cfg.api_port)

    def test_stop_refuses_while_loading_and_closes_listener(self):
        control = pool_control.DesktopPool(self.cfg)
        self.addCleanup(control.stop, shutdown=True)
        control.configure(self.data, None, self.cards, start=True)
        control.pool.starting = "main"
        try:
            with self.assertRaisesRegex(RuntimeError, "active requests"):
                control.stop()
            self.assertFalse(control.pool.closing.is_set())
        finally:
            control.pool.starting = None
        control.stop()
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", self.data["port"]), timeout=.2)

    def test_dashboard_endpoints_switch_modes_and_preserve_autostart(self):
        self.cfg.mock = True
        station = app.Station(self.cfg)
        self.addCleanup(station.shutdown)
        with ExitStack() as stack:
            httpd = stack.enter_context(app.make_http_server(station))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            stack.callback(httpd.shutdown)
            url = f"http://127.0.0.1:{httpd.server_port}/api/pool"
            code, raw = _req(url + "?options=1")
            self.assertEqual(code, 200)
            available = {m["id"]: m["split"] for m in json.loads(raw)["options"]}
            self.assertFalse(available["qwen4-basalt"])
            self.assertTrue(available["gemma4-31b-q4xl-32g"])
            body = {"action": "start", "settings": self.data}
            self.assertEqual(_req(url, body)[0], 400)  # mock cannot launch real workers
            self.cfg.mock = False
            station.supervisor.state = "running"
            self.assertEqual(_req(url, body)[0], 400)
            station.supervisor.state = "stopped"
            code, raw = _req(url, body)
            self.assertEqual(code, 200, raw)
            self.assertTrue(json.loads(raw)["running"])
            code, raw = _req(url + "?telemetry=")
            self.assertEqual(json.loads(raw)["telemetry"]["name"], "main")
            row = dict(self.data["profile"]["models"]["main"], tuning={"context_size": 32768})
            code, raw = _req(url, {"action": "tune", "name": "main", "route": row})
            self.assertEqual(code, 200, raw)
            self.assertEqual(pool_control.DesktopPool(self.cfg).settings["profile"]["models"]["main"], row)
            self.assertFalse(station.start_model()[0])
            self.assertFalse(station.switch_model("qwen4-basalt")[0])
            self.assertEqual(_req(url, {"action": "load", "name": "unknown"})[0], 400)
            with urlopen(f"http://127.0.0.1:{self.data['port']}/v1/models", timeout=2) as res:
                self.assertEqual(json.load(res)["data"][0]["id"], "main")
            self.assertEqual(_req(url, {"action": "save", "settings": self.data})[0], 400)
            self.assertEqual(_req(url, {"action": "stop"})[0], 200)
            self.assertFalse(station.desktop_pool.pool)
            self.assertTrue(pool_control.DesktopPool(self.cfg).settings["autostart"])
            with patch.object(station, "start_model") as single, patch.object(station.github, "load"):
                station.start_background()
                single.assert_not_called()
                self.assertIsNotNone(station.desktop_pool.pool)
            self.cfg.mock = True

    def test_pool_reuses_default_api_port_and_follows_bind_host(self):
        shared_port = free_port()
        cfg = Config(storage_dir=str(self.root), config_path=str(self.root / "lan.json"),
                     api_port=shared_port, station_port=free_port(), lan=True,
                     check_updates=False, open_window=False)
        control = pool_control.DesktopPool(cfg)
        self.assertEqual(control.settings["port"], shared_port)
        seen = []

        class FakeServer:
            def __init__(self, addr, _handler):
                seen.append(addr)

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def serve_forever(self, *_a):
                pass

            def shutdown(self):
                pass

        with patch.object(pool_control.model_pool, "PoolHTTPServer", FakeServer):
            control.configure(dict(self.data, port=shared_port), None, self.cards, start=True, persist=False)
            control.stop(shutdown=True)
        self.assertEqual(seen, [(cfg.bind_host, shared_port)])
        self.assertEqual(seen[0][0], "0.0.0.0")

    def test_lifecycle_endpoints_expose_and_control_running_pool(self):
        import types
        from contextlib import ExitStack as _ES
        from ai_station.model_pool import Resident

        class FakeWorker:
            def __init__(self, state="running"):
                self.state = state
                self.error = ""
                self.config = types.SimpleNamespace(
                    api_key="", key_file_path=self.root_path / "none.key", api_port=0
                )

            def snapshot(self):
                return {"state": self.state, "log": []}

            def stop(self):
                self.state = "stopped"
                return True, "stopped"

        FakeWorker.root_path = self.root

        self.cfg.mock = False
        self.cfg.api_port = free_port()
        station = app.Station(self.cfg)
        station.gpu_monitor.all_gpus = [
            {"vendor": "nvidia", "index": 0, "name": "NVIDIA RTX 5090", "short_name": "RTX 5090",
             "mem_used": 10240, "mem_total": 32768, "mem_free": 22528},
            {"vendor": "nvidia", "index": 1, "name": "NVIDIA RTX 3080 Ti", "short_name": "RTX 3080 Ti",
             "mem_used": 4096, "mem_total": 12288, "mem_free": 8192},
        ]
        self.addCleanup(station.shutdown)
        profile = {
            "ram_gib": 32,
            "reserve_mib": 512,
            "models": {
                "main": {"model": "qwen4-basalt", "gpus": [0], "ram": True},
                "helper": {"model": "gemma4-e4b-q8-12g", "gpus": [1], "ram": False},
            },
        }
        station.configure_pool({"port": self.cfg.api_port, "autostart": False, "profile": profile},
                               start=True, persist=False)
        pool = station.desktop_pool.pool
        main_res = Resident(FakeWorker("running"), (), active=0, plan={"context": 65536, "slots": 2, "needed_gib": 20.5})
        helper_res = Resident(FakeWorker("running"), (), active=0, plan={"context": 32768, "slots": 1, "needed_gib": 8.0})
        pool.live["main"] = main_res
        pool.live["helper"] = helper_res
        pool.cache.entries["main"] = (1024, _ES())

        with ExitStack() as stack:
            httpd = stack.enter_context(app.make_http_server(station))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            stack.callback(httpd.shutdown)
            base = f"http://127.0.0.1:{httpd.server_port}"
            code, ping_raw = _req(f"{base}/api/ping")
            self.assertEqual(code, 200)
            ping = json.loads(ping_raw)
            self.assertTrue(ping["pool_running"])
            self.assertEqual(ping["pool_port"], self.cfg.api_port)

            code, st_raw = _req(f"{base}/api/lifecycle/status")
            self.assertEqual(code, 200)
            st = json.loads(st_raw)
            self.assertEqual(st["mode"], "pool")
            self.assertTrue(st["pool_running"])
            self.assertEqual(st["state"], "running")
            self.assertEqual(st["loaded"], ["main", "helper"])
            self.assertEqual(st["pool"]["port"], self.cfg.api_port)
            self.assertEqual(st["pool"]["models"]["main"]["api_model_id"], "main")
            self.assertEqual(st["pool"]["models"]["main"]["planned_gib"], 20.5)
            self.assertEqual(len(st["pool"]["gpus"]), 2)

            # Remote unauthenticated GET /api/pool allowed (same as /api/lifecycle/status), POST /api/pool blocked.
            # Remote unauthenticated GET /api/pool?telemetry= is blocked with 403; authenticated remote strips raw logs.
            with patch.object(app, "_is_loopback_ip", return_value=False):
                self.assertEqual(_req(f"{base}/api/pool")[0], 200)
                self.assertEqual(_req(f"{base}/api/pool?telemetry=")[0], 403)
                self.assertEqual(_req(f"{base}/api/pool?telemetry=main")[0], 403)
                self.assertEqual(_req(f"{base}/api/pool", {"action": "stop"})[0], 403)

            main_res.worker.snapshot = lambda: {"state": "running", "log": ["SENSITIVE_WORKER_LOG"]}
            code_loc, raw_loc = _req(f"{base}/api/pool?telemetry=main")
            self.assertEqual(code_loc, 200)
            self.assertEqual(json.loads(raw_loc)["telemetry"]["server"]["log"], ["SENSITIVE_WORKER_LOG"])
            station.config.api_key = "pool-secret-12345"
            try:
                with patch.object(app, "_is_loopback_ip", return_value=False):
                    code_rem, raw_rem = _req(
                        f"{base}/api/pool?telemetry=main",
                        headers={"Authorization": "Bearer pool-secret-12345"},
                    )
                    self.assertEqual(code_rem, 200)
                    self.assertEqual(json.loads(raw_rem)["telemetry"]["server"]["log"], [])
            finally:
                station.config.api_key = ""

            # Already-loaded pool slot returns already_loaded.
            code, l_raw = _req(f"{base}/api/lifecycle/load", {"model": "main"})
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(l_raw)["status"], "already_loaded")

            # Unknown slot returns 400.
            code, u_bad = _req(f"{base}/api/lifecycle/unload", {"model": "missing"})
            self.assertEqual(code, 400)
            self.assertEqual(json.loads(u_bad)["error"], "unknown_model")

            # Active request blocks GPU unload with 409 without stopping other slots.
            main_res.active = 1
            code, u_busy = _req(f"{base}/api/lifecycle/unload", {})
            self.assertEqual(code, 409)
            self.assertEqual(json.loads(u_busy)["error"], "active_generations")
            self.assertIn("helper", pool.live)
            main_res.active = 0

            # Unload GPU 0 only leaves GPU 1 helper running.
            with patch.object(pool.cache, "park") as park_mock:
                code, u0 = _req(f"{base}/api/lifecycle/unload", {"gpus": [0]})
            self.assertEqual(code, 200)
            u0_data = json.loads(u0)
            self.assertEqual(u0_data["unloaded_models"], ["main"])
            self.assertEqual(u0_data["state"], "running")
            park_mock.assert_called_once()
            self.assertNotIn("main", pool.live)
            self.assertIn("helper", pool.live)

            # Cold unload releases parked RAM cache for main.
            pool.cache.entries["main"] = (2048, _ES())
            code, uc = _req(f"{base}/api/lifecycle/unload", {"model": "main", "cold": True})
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(uc)["released_models"], ["main"])
            self.assertNotIn("main", pool.cache.entries)

            # Combining model and gpus is rejected, and non-string load model is rejected.
            self.assertEqual(_req(f"{base}/api/lifecycle/unload", {"model": "main", "gpus": [0]})[0], 400)
            self.assertEqual(_req(f"{base}/api/lifecycle/load", {"model": 123})[0], 400)
            self.assertEqual(_req(f"{base}/api/lifecycle/load", {"model": "   "})[0], 400)
            self.assertEqual(_req(f"{base}/api/lifecycle/unload", {"force": True})[0], 400)

            # Unload remaining helper transitions state to stopped.
            code, u1 = _req(f"{base}/api/lifecycle/unload", {})
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(u1)["state"], "stopped")
            self.assertEqual(json.loads(u1)["unloaded_models"], ["helper"])

            # Async load sets pool.starting synchronously so an immediate poll sees starting.
            gate = threading.Event()
            def slow_start(name, after_stop):
                end = time.monotonic() + 5
                while not gate.is_set() and time.monotonic() < end:
                    pool.changed.wait(0.02)
                res = Resident(FakeWorker("running"), ())
                pool.live[name] = res
                return res

            with patch.object(pool, "_start", side_effect=slow_start):
                code, la = _req(f"{base}/api/lifecycle/load", {"model": "helper", "wait": False})
                self.assertEqual(code, 202)
                self.assertEqual(json.loads(la)["status"], "loading")
                _, st_mid = _req(f"{base}/api/lifecycle/status")
                mid = json.loads(st_mid)
                self.assertEqual(mid["state"], "starting")
                self.assertEqual(mid["loading"], ["helper"])
                # Concurrent unload while starting returns 409.
                self.assertEqual(_req(f"{base}/api/lifecycle/unload", {"model": "helper"})[0], 409)
                gate.set()
                with pool.changed:
                    pool.changed.notify_all()
                deadline = time.monotonic() + 5
                while pool.starting is not None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertIn("helper", pool.live)

            # Blocking load returns 504 load_timeout when startup exceeds timeout.
            gate2 = threading.Event()
            def blocking_start(name, after_stop):
                end = time.monotonic() + 5
                while not gate2.is_set() and time.monotonic() < end:
                    pool.changed.wait(0.02)
                raise RuntimeError("cancelled")

            with patch.object(pool, "_start", side_effect=blocking_start):
                code, lt = _req(f"{base}/api/lifecycle/load", {"model": "main", "wait": True, "timeout": 1.0})
                self.assertEqual(code, 504)
                self.assertEqual(json.loads(lt)["error"], "load_timeout")
                gate2.set()
                with pool.changed:
                    pool.changed.notify_all()
                deadline = time.monotonic() + 5
                while pool.starting is not None and time.monotonic() < deadline:
                    time.sleep(0.02)

    def test_transparent_background_pool_unifies_presets_parking_telemetry_and_rebind(self):
        import types
        from ai_station.model_pool import Resident, Route

        class FakeWorker:
            def __init__(self, mid, port=0):
                self.state = "running"
                self.error = ""
                self.hint = ""
                self.model_id = mid
                self.api_model_id = mid
                self.config = types.SimpleNamespace(
                    api_key="", key_file_path=self.root_path / f"{mid}.key",
                    api_port=port, backend="cuda", main_first=False,
                )

            def snapshot(self):
                return {
                    "state": self.state, "model_id": self.model_id, "api_model_id": self.api_model_id,
                    "engine": "basalt", "engine_label": "Basalt", "backend": "cuda",
                    "plan": {"context": 65536, "slots": 2, "needed_gib": 20.0},
                    "plan_text": "64K · 2 slots", "log": ["ready"], "error": "", "hint": "",
                }

            def stop(self):
                self.state = "stopped"
                return True, "stopped"

        FakeWorker.root_path = self.root
        weight_file = self.root / "w.gguf"
        weight_file.write_bytes(b"weights")

        self.cfg.mock = False
        self.cfg.autostart = False
        self.cfg.api_port = free_port()
        station = app.Station(self.cfg)
        self.addCleanup(station.shutdown)
        cards = [
            {"vendor": "nvidia", "index": 0, "uuid": "GPU-0", "name": "NVIDIA GeForce RTX 5090",
             "short_name": "RTX 5090", "mem_used": 2048, "mem_total": 32768, "mem_free": 30720, "selected": True},
            {"vendor": "amd", "index": 2, "name": "AMD Radeon(TM) Graphics",
             "short_name": "Radeon", "mem_used": 1024, "mem_total": 16384, "mem_free": 15360, "selected": False},
        ]
        station.gpu_monitor.all_gpus = cards
        station.gpu_monitor.latest = cards[0]
        routes = {
            "qwen4-basalt": Route("qwen4-basalt", ()),
            "gemma4-e4b-q8-12g": Route("gemma4-e4b-q8-12g", ()),
        }

        with patch.object(pool_control.model_pool, "pool_cards", return_value={0: cards[0], 2: cards[1]}), \
                patch.object(pool_control.model_pool, "installed_routes", return_value=dict(routes)), \
                patch.object(station.gpu_monitor, "start"), patch.object(station.github, "load"), \
                patch.object(station.updates, "check_async"), patch.object(station.supervisor, "adopt_external", return_value=False):
            station.start_background(auto_start_model=False)
            pool = station.desktop_pool.pool
            self.assertIsNotNone(pool)
            self.assertTrue(station.desktop_pool.transparent)
            self.assertTrue(pool.automatic)

            # Live worker on GPU 0 + concurrent worker on GPU 2.
            w0 = Resident(FakeWorker("qwen4-basalt"), (weight_file,), plan={"context": 65536, "slots": 2, "needed_gib": 20.0}, gpus=(0,))
            w2 = Resident(FakeWorker("gemma4-e4b-q8-12g"), (weight_file,), plan={"context": 32768, "slots": 1, "needed_gib": 6.0}, gpus=(2,))
            with pool.changed:
                pool.live["qwen4-basalt"] = w0
                pool.live["gemma4-e4b-q8-12g"] = w2
                pool._gpu_free_before["0|NVIDIA GeForce RTX 5090"] = 30720.0

            # planning_cards sees full pre-model free VRAM even while GPU 0 reports low free VRAM.
            cards[0]["mem_free"] = 4096
            planned_card, _ = station.planning_cards()
            self.assertEqual(planned_card["mem_free"], 30720.0)

            # Unified state_payload exposes clean residency + focused telemetry per inspected model.
            st_default = station.state_payload()
            self.assertTrue(st_default["residency"]["enabled"])
            self.assertEqual(len(st_default["residency"]["loaded"]), 2)
            st_gemma = station.state_payload(inspect_model="gemma4-e4b-q8-12g")
            self.assertEqual(st_gemma["telemetry_model_id"], "gemma4-e4b-q8-12g")
            self.assertEqual(st_gemma["telemetry_gpu"]["index"], 2)

            # Stopping parks models in RAM (not cold-unloaded); release_all frees RAM.
            with patch.object(weight_cache, "_pin"), \
                    patch.object(pool_control.model_pool.hardware, "host_memory_gib", return_value=(64, 32)):
                ok, msg, _ = station.stop_model(cold=False)
                self.assertTrue(ok, msg)
                self.assertIn("Parked", msg)
                self.assertEqual(pool.live, {})
                self.assertEqual(set(pool.cache.entries), {"qwen4-basalt", "gemma4-e4b-q8-12g"})
                st_parked = station.state_payload()
                self.assertEqual(len(st_parked["residency"]["loaded"]), 0)
                self.assertEqual(len(st_parked["residency"]["parked"]), 2)
                self.assertEqual(st_parked["server"]["state"], "stopped")

                # Rebinding HTTP listener to a new port preserves parked RAM and running pool.
                new_port = free_port()
                station.config.api_port = new_port
                station.desktop_pool.rebind()
                self.assertEqual(station.desktop_pool.port, new_port)
                self.assertEqual(set(pool.cache.entries), {"qwen4-basalt", "gemma4-e4b-q8-12g"})
                with urlopen(f"http://127.0.0.1:{new_port}/health", timeout=2) as resp:
                    self.assertEqual(json.loads(resp.read())["status"], "ok")

                # Live settings limit update & release_all via /api/pool.
                station.desktop_pool.update_limits(ram_gib=32, idle_minutes=15, reserve_mib=768)
                self.assertEqual(pool.idle_seconds, 900)
                self.assertEqual(pool.reserve, 768)
                station.desktop_pool.model_action("release_all")
                self.assertEqual(pool.cache.used, 0)

        # Dashboard HTML enforces clean Overview presets & pure Telemetry without pool takeover cruft.
        html = dashboard_source()
        for removed in ('id="poolHome"', 'id="poolDialog"', 'id="slotDialog"', 'id="poolInventory"', 'id="poolMemoryPanel"', 'id="btnPool"', '.pool-on'):
            self.assertNotIn(removed, html)
        for required in ('id="memoryStrip"', 'id="telemModelTabs"', 'id="s_pool_ram_gib"', 'id="s_pool_reserve_mib"', 'data-preset="gpu_auto"'):
            self.assertIn(required, html)

    def test_adopted_engine_stop_restores_transparent_pool_and_engine_update_refreshes_routes(self):
        cfg = Config(
            mock=False, open_window=False, scan_dirs=[], api_port=free_port(),
            station_port=free_port(), config_path=str(self.root / "ai-station.json"),
            storage_dir=str(self.root), models_dir=str(self.root / "models"),
        )
        cards = [{
            "index": 0, "name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "uuid": "GPU-0000",
            "mem_total": 32607, "mem_free": 31000, "mem_used": 1607, "supported": True,
            "discrete": True, "blackwell": True, "backend": "cuda",
        }]
        station = app.Station(cfg)
        self.addCleanup(station.shutdown)
        station.gpu_monitor.all_gpus = cards
        station.gpu_monitor.latest = cards[0]

        Route = pool_control.model_pool.Route
        initial_routes = {"qwen4-basalt": Route("qwen4-basalt", ())}
        updated_routes = {
            "qwen4-basalt": Route("qwen4-basalt", ()),
            "gemma4-e4b-q8-12g": Route("gemma4-e4b-q8-12g", ()),
        }
        current_routes = [initial_routes]

        with patch.object(pool_control.model_pool, "pool_cards", return_value={0: cards[0]}), \
                patch.object(pool_control.model_pool, "installed_routes", side_effect=lambda *_a, **_k: dict(current_routes[0])), \
                patch.object(station.gpu_monitor, "start"), patch.object(station.github, "load"), \
                patch.object(station.updates, "check_async"), \
                patch.object(station.supervisor, "adopt_external", return_value=True):
            station.start_background(auto_start_model=False)
            # Adopted single engine held port 8003 at startup, so pool stayed dormant.
            self.assertIsNone(station.desktop_pool.pool)
            station.supervisor.state = "running"
            station.supervisor.external = False

            def fake_stop():
                station.supervisor.state = "stopped"
                return True, "Stopped"

            with patch.object(station.supervisor, "stop", side_effect=fake_stop):
                ok, _msg, _ext = station.stop_model()
                self.assertTrue(ok)
            # Stopping the adopted single engine immediately restores the transparent pool.
            self.assertIsNotNone(station.desktop_pool.pool)
            with urlopen(f"http://127.0.0.1:{station.desktop_pool.port}/v1/models", timeout=2) as resp:
                self.assertEqual([m["id"] for m in json.loads(resp.read())["data"]], ["qwen4-basalt", *routing.ALIASES])

            # Engine update callback refreshes automatic pool routes immediately.
            current_routes[0] = updated_routes
            station._on_engine_update()
            with urlopen(f"http://127.0.0.1:{station.desktop_pool.port}/models", timeout=2) as resp:
                self.assertEqual(
                    [m["id"] for m in json.loads(resp.read())["data"]],
                    ["qwen4-basalt", "gemma4-e4b-q8-12g", *routing.ALIASES],
                )

    def test_tune_blocks_concurrent_lease_until_new_route_is_committed(self):
        mp = pool_control.model_pool
        weight_file = self.root / "w.gguf"
        weight_file.write_bytes(b"weights")
        cards = [
            {"vendor": "nvidia", "index": 0, "uuid": "GPU-0", "name": "RTX 5090", "mem_total": 32768, "mem_free": 30000},
        ]
        control = pool_control.DesktopPool(self.cfg)
        self.addCleanup(control.stop, shutdown=True)
        initial = {
            "port": self.cfg.api_port,
            "autostart": False,
            "profile": {
                "ram_gib": 16,
                "reserve_mib": 512,
                "models": {
                    "main": {
                        "model": "qwen4-basalt", "gpus": [0], "ram": True,
                        "tuning": {"context_size": 16384},
                    },
                },
            },
        }
        stop_entered = threading.Event()
        stop_release = threading.Event()
        launched_contexts: list[int] = []

        class FakeWorker:
            def __init__(self, cfg, on_log_line=None):
                del on_log_line
                self.config = cfg
                self.state = "stopped"
                self.error = ""
                self.hint = ""
                self.launch = None
                self.notice = ""
                self.api_model_id = "backend-id"

            def start(self, *_a, **_kw):
                launched_contexts.append(self.config.context_size)
                self.state = "running"
                return True, ""

            def snapshot(self):
                return {"state": self.state, "log": []}

            def stop(self):
                if self.config.context_size == 16384:
                    stop_entered.set()
                    stop_release.wait(5)
                self.state = "stopped"
                return True, ""

        with patch.object(mp.hardware, "pool_gpus", return_value=cards), \
                patch.object(mp.hardware, "host_memory_gib", return_value=(64, 32)), \
                patch.object(weight_cache, "_pin"), \
                patch.object(mp, "prepare", return_value={"assets": {"target_path": str(weight_file)}}), \
                patch.object(mp.supervisor, "Supervisor", FakeWorker):
            control.configure(initial, None, cards, start=True)
            pool = control.pool
            with pool.lease("main") as first:
                self.assertEqual(first.config.context_size, 16384)

            updated_row = dict(initial["profile"]["models"]["main"], tuning={"context_size": 32768})
            tune_err: list[BaseException] = []
            lease_ctx: list[int] = []
            lease_err: list[BaseException] = []

            def run_tune():
                try:
                    control.tune("main", updated_row, cards)
                except BaseException as exc:
                    tune_err.append(exc)

            def run_lease():
                try:
                    with pool.lease("main", timeout=5) as worker:
                        lease_ctx.append(worker.config.context_size)
                except BaseException as exc:
                    lease_err.append(exc)

            t_tune = threading.Thread(target=run_tune, daemon=True)
            t_tune.start()
            self.assertTrue(stop_entered.wait(2))
            self.assertEqual(pool.starting, "main")

            t_lease = threading.Thread(target=run_lease, daemon=True)
            t_lease.start()
            with pool.changed:
                self.assertTrue(pool.changed.wait_for(lambda: pool.waiting["main"] == 1, 2))
            # While tune() is stopping the old worker, lease() must NOT launch the stale route.
            self.assertEqual(launched_contexts, [16384])

            stop_release.set()
            t_tune.join(5)
            t_lease.join(5)
            self.assertFalse(t_tune.is_alive())
            self.assertFalse(t_lease.is_alive())
            self.assertEqual(tune_err, [])
            self.assertEqual(lease_err, [])
            self.assertEqual(lease_ctx, [32768])
            self.assertEqual(launched_contexts, [16384, 32768])
            self.assertIsNone(pool.starting)
            self.assertEqual(pool.routes["main"].context_size, 32768)
            self.assertEqual(
                json.loads(control.path.read_text(encoding="utf-8"))["profile"]["models"]["main"]["tuning"]["context_size"],
                32768,
            )
