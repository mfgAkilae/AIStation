"""Desktop pool integration with loopback HTTP and isolated station settings."""

import json
import socket
import threading
import unittest
from contextlib import ExitStack
from unittest.mock import patch
from urllib.request import urlopen

from ai_station import app, pool_control
from ai_station.config import Config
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
                          station_port=free_port(), check_updates=False, open_window=False)
        self.data = {"port": free_port(), "autostart": True, "profile": {
            "ram_gib": 16, "reserve_mib": 512,
            "models": {"main": {"model": "qwen4-basalt", "gpus": [0], "ram": True}},
        }}
        self.cards = [{"vendor": "nvidia", "index": 0}]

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
        self.addCleanup(control.stop, shutdown=True)
        for port in (0, True, 99999, self.cfg.api_port, self.cfg.station_port):
            with self.assertRaises(ValueError):
                control.configure(dict(self.data, port=port), None, self.cards, start=True)
        with self.assertRaisesRegex(ValueError, "NVIDIA"):
            control.configure(self.data, None, [], start=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            with self.assertRaisesRegex(RuntimeError, "port"):
                control.configure(dict(self.data, port=sock.getsockname()[1]), None, self.cards, start=True)
        self.assertFalse(control.path.exists())
        self.assertIsNone(control.pool)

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
