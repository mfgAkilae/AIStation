"""Integration tests for AI Station HTTP server, Settings API, Model Switching, and GPU Switching."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from ai_station import app, settings as settings_mod
from ai_station.config import Config
from tests.isolation import isolated_env


def _req(url: str, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


class AppIntegrationTests(unittest.TestCase):
    def test_mock_http_lifecycle_and_hardware_switch(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, html = _req(f"{base}/")
                self.assertEqual(code, 200)
                self.assertIn("AI Station", html)

                code, ping_raw = _req(f"{base}/api/ping")
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(ping_raw)["ok"])

                # Initial mock state picks RTX 5090 -> qwen4-basalt
                _, st_raw = _req(f"{base}/api/state")
                st = json.loads(st_raw)
                self.assertEqual(st["recommendation"]["model_id"], "qwen4-basalt")
                self.assertEqual(st["active_model_id"], "qwen4-basalt")

                # Catalog contains all 48 curated models
                _, cat_raw = _req(f"{base}/api/catalog")
                cat = json.loads(cat_raw)
                self.assertGreaterEqual(len(cat["items"]), 48)

                # Plan preview works without mutating config
                _, plan_raw = _req(f"{base}/api/plan", {"model": "gemma4-31b-q4xl-32g", "slots": 2})
                plan = json.loads(plan_raw)
                self.assertTrue(plan["ok"])
                self.assertEqual(plan["plan"]["slots"], 2)

                # Switch GPU to RX 6800 XT (16 GB) -> hardware recommendation adapts to Inkling IQ3!
                _, gpu_raw = _req(f"{base}/api/gpu", {"match": "6800 XT"})
                gpu_res = json.loads(gpu_raw)
                self.assertEqual(gpu_res["selection"]["recommended_model"], "iq3-dflash2")
                self.assertEqual(gpu_res["active_model_id"], "iq3-dflash2")

                # Switch model to Gemma 4 12B in mock mode -> starts immediately
                _, sw_raw = _req(f"{base}/api/switch", {"model": "gemma4-12b-q8-16g"})
                sw = json.loads(sw_raw)
                self.assertTrue(sw["ok"])
                _, st2_raw = _req(f"{base}/api/state")
                self.assertEqual(json.loads(st2_raw)["server"]["state"], "running")

                # Settings update persists cleanly
                _, set_raw = _req(f"{base}/api/settings", {"idle_unload_minutes": 10, "reasoning_effort": "high"})
                set_res = json.loads(set_raw)
                self.assertTrue(set_res["ok"])
                self.assertEqual(station.config.idle_unload_minutes, 10)

                # Stop server
                _, stop_raw = _req(f"{base}/api/stop", {})
                self.assertTrue(json.loads(stop_raw)["ok"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_settings_validation_rejects_bad_values(self) -> None:
        with isolated_env():
            cfg = Config()
            with self.assertRaises(ValueError):
                settings_mod.apply_settings(cfg, {"slots": 99}, persist=False)
            with self.assertRaises(ValueError):
                settings_mod.apply_settings(cfg, {"api_host": "not-an-ip"}, persist=False)
            with self.assertRaises(ValueError):
                settings_mod.apply_settings(cfg, {"agents": ["unknown-agent"]}, persist=False)


if __name__ == "__main__":
    unittest.main()
