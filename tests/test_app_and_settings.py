"""Integration tests for AI Station HTTP server, Settings API, Model Switching, and GPU Switching."""

from __future__ import annotations

import http.client
import io
import json
import os
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from ai_station import app, config as config_mod, settings as settings_mod
from ai_station.config import Config
from tests.isolation import isolated_env


def _req(url: str, body: dict | None = None, headers: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if body is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read().decode("utf-8")
        finally:
            exc.close()


class ModelSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.saved = {}
        self.path = mock.Mock()
        self.path.is_file.return_value = True
        self.path.open.side_effect = lambda *a, **kw: io.StringIO(json.dumps(self.saved))
        for patcher in (
            mock.patch.object(config_mod, "Path", return_value=self.path),
            mock.patch.object(config_mod, "discover_sibling_assets", return_value={"model_dirs": []}),
            mock.patch.object(config_mod, "_atomic_write_json", side_effect=self._write),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _write(self, path, values) -> None:
        self.assertIs(path, self.path)
        self.saved = values

    def test_preset_switch_resolves_destination_before_applying_patch(self) -> None:
        self.saved = {"model": "a", "model_settings": {"a": {"extra_args": "--only-a", "slots": 2}}}
        cfg = config_mod.load_config("test.json")
        result = settings_mod.apply_settings(cfg, {"model": "b", "slots": 2}, model_id="b", active_model_id="b")
        self.assertEqual(cfg.extra_args, "")
        self.assertEqual(result["changed_model"], ["slots"])
        self.assertEqual(cfg.model_settings["b"], {"slots": 2})
        self.assertEqual(config_mod.load_config("test.json").extra_args, "")
        settings_mod.apply_settings(cfg, {"model": "a", "slots": 3})
        self.assertEqual(cfg.extra_args, "--only-a")
        self.assertEqual(cfg.for_model("b").slots, 2)

    def test_model_only_switch_and_rejected_switch(self) -> None:
        cfg = Config(model="a", extra_args="--only-a", scan_dirs=[])
        with self.assertRaises(ValueError):
            settings_mod.apply_settings(cfg, {"model": "b", "slots": 99}, persist=False)
        self.assertEqual((cfg.model, cfg.extra_args), ("a", "--only-a"))
        settings_mod.apply_settings(cfg, {"model": "b"}, persist=False)
        self.assertEqual((cfg.model, cfg.extra_args), ("b", ""))

    def test_last_override_immediately_restores_active_default(self) -> None:
        self.saved = {"model": "a", "model_settings": {"a": {"slots": 2}, "b": {"slots": 3}}}
        cfg = config_mod.load_config("test.json")
        settings_mod.apply_settings(cfg, {"slots": 1}, model_id="b")
        self.assertEqual(cfg.slots, 2)
        result = settings_mod.apply_settings(cfg, {"slots": 1})
        self.assertTrue(result["needs_restart"])
        self.assertEqual(cfg.model_settings, {})
        self.assertEqual(cfg.slots, 1)
        self.assertEqual(cfg.for_model("a").slots, 1)
        self.assertEqual(config_mod.load_config("test.json").slots, 1)
        self.assertFalse(settings_mod.apply_settings(cfg, {"slots": 1})["changed"])

    def test_legacy_tuning_stays_with_saved_model_on_switch(self) -> None:
        self.saved = {"model": "a", "slots": 2, "extra_args": "--only-a", "unknown": [1], "api_port": 9000}
        cfg = config_mod.load_config("test.json", overrides={"model": "c", "slots": 3})
        config_mod._atomic_write_json.assert_not_called()
        self.assertEqual(cfg.slots, 3)
        config_mod.save_settings({"model": "b"}, path=cfg.save_path())
        self.assertEqual(self.saved, {
            "model": "b", "unknown": [1], "api_port": 9000,
            "model_settings": {"a": {"slots": 2, "extra_args": "--only-a"}},
        })
        loaded = config_mod.load_config("test.json")
        self.assertEqual((loaded.slots, loaded.extra_args), (1, ""))
        self.assertEqual(loaded.for_model("a").slots, 2)

    def test_scoped_save_excludes_cli_and_clears_legacy_values_on_reset(self) -> None:
        self.saved = {"model": "a", "slots": 2}
        cfg = config_mod.load_config("test.json", overrides={"slots": 3, "extra_args": "--cli"})
        settings_mod.apply_settings(cfg, {"vision": True})
        self.assertEqual(self.saved["model_settings"], {"a": {"slots": 2, "vision": True}})
        self.assertEqual((cfg.slots, cfg.extra_args), (3, "--cli"))
        settings_mod.apply_settings(cfg, {}, reset_model=True)
        self.assertEqual(config_mod.load_config("test.json").slots, 1)

    def test_scoped_map_supersedes_stale_mirror_and_keeps_unrelated_fields(self) -> None:
        self.saved = {"model": "b", "slots": 4, "model_settings": {"a": {"slots": 2, "unknown": 7}}}
        cfg = config_mod.load_config("test.json")
        self.assertEqual(cfg.slots, 1)
        settings_mod.apply_settings(cfg, {"vision": True}, model_id="a")
        self.assertEqual(self.saved["model_settings"], {"a": {"slots": 2, "unknown": 7, "vision": True}})
        self.assertNotIn("slots", self.saved)
        self.assertFalse(cfg.vision)

    def test_direct_save_updates_legacy_tuning_without_replacing_other_keys(self) -> None:
        self.saved = {"model": "a", "slots": 2, "vision": True}
        config_mod.save_settings({"slots": 3}, path=self.path)
        self.assertEqual(self.saved["model_settings"], {"a": {"slots": 3, "vision": True}})
        self.assertEqual(config_mod.load_config("test.json").slots, 3)

    def test_modelless_legacy_settings_stay_top_level(self) -> None:
        self.saved = {"slots": 2}
        cfg = config_mod.load_config("test.json")
        self.assertEqual(cfg.slots, 2)
        settings_mod.apply_settings(cfg, {"slots": 3})
        self.assertEqual(self.saved, {"slots": 3})

    def test_first_target_keeps_modelless_legacy_tuning(self) -> None:
        self.saved = {"slots": 3, "vision": True}
        config_mod.save_settings({"basalt_kv": "int8"}, path=self.path, model_id="qwen4-basalt")
        restored = config_mod.load_config("test.json").for_model("qwen4-basalt")
        self.assertEqual((restored.slots, restored.vision, restored.basalt_kv), (3, True, "int8"))
        self.assertNotIn("slots", self.saved)

    def test_save_failure_then_identical_retry_persists_both_scopes(self) -> None:
        self.saved = {"model": "a", "slots": 3}
        cfg = config_mod.load_config("test.json")
        patch = {"slots": 4, "api_port": 9000}
        with mock.patch.object(settings_mod, "save_settings", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                settings_mod.apply_settings(cfg, patch)
        self.assertEqual((cfg.slots, cfg.api_port), (3, 8003))
        self.assertCountEqual(settings_mod.apply_settings(cfg, patch)["changed"], patch)
        restored = config_mod.load_config("test.json")
        self.assertEqual((restored.slots, restored.api_port), (4, 9000))

    def test_cli_alias_scopes_flags_to_canonical_model(self) -> None:
        cfg = config_mod.load_config("test.json", overrides={"model": "basalt", "slots": 4})
        self.assertEqual((cfg.model, cfg.for_model("qwen4-basalt").slots), ("qwen4-basalt", 4))
        self.assertNotIn("basalt", cfg.model_settings)

    def test_reset_also_clears_legacy_alias(self) -> None:
        self.saved = {"model": "basalt", "model_settings": {"basalt": {"slots": 4}}}
        cfg = config_mod.load_config("test.json")
        self.assertEqual(cfg.slots, 4)
        settings_mod.apply_settings(cfg, {}, reset_model=True)
        self.assertEqual(config_mod.load_config("test.json").slots, 1)
        self.assertEqual(self.saved["model_settings"], {})

    def test_cli_local_file_flags_do_not_inherit_the_previous_model(self) -> None:
        self.saved = {"model": "qwen4-basalt", "slots": 4, "extra_args": "--only-basalt"}
        with mock.patch.object(app.gguf_meta, "inspect_gguf", return_value={"id": "local:target"}), \
                mock.patch.object(app, "Station") as station, mock.patch.object(app, "_print_dry_run", return_value=0):
            self.assertEqual(app.main(["--dry-run", "--config", "test.json", "--model-file", __file__,
                                       "--slots", "2", "--basalt-kv", "fp8", "--basalt-drafter", "dmtp"]), 0)
        cfg = station.call_args.args[0]
        self.assertEqual((cfg.model, cfg.slots, cfg.extra_args), ("local:target", 2, ""))
        self.assertEqual(cfg.for_model("qwen4-basalt").slots, 4)
        self.assertEqual((cfg.basalt_kv, cfg.basalt_drafter), ("fp8", "dmtp"))

    def test_cli_api_host_syncs_lan_override(self) -> None:
        self.saved = {"lan": True, "api_host": "0.0.0.0"}
        with mock.patch.object(app, "Station") as station, mock.patch.object(app, "_print_dry_run", return_value=0):
            self.assertEqual(app.main(["--dry-run", "--config", "test.json", "--api-host", "127.0.0.1"]), 0)
        cfg = station.call_args.args[0]
        self.assertEqual(cfg.api_host, "127.0.0.1")
        self.assertFalse(cfg.lan)
        self.assertEqual(cfg.bind_host, "127.0.0.1")
        self.assertFalse(cfg.shared)

        self.saved = {"lan": False, "api_host": "127.0.0.1"}
        with mock.patch.object(app, "Station") as station, mock.patch.object(app, "_print_dry_run", return_value=0):
            self.assertEqual(app.main(["--dry-run", "--config", "test.json", "--api-host", "192.168.1.50"]), 0)
        cfg2 = station.call_args.args[0]
        self.assertEqual(cfg2.api_host, "192.168.1.50")
        self.assertTrue(cfg2.lan)
        self.assertEqual(cfg2.bind_host, "192.168.1.50")
        self.assertTrue(cfg2.shared)

    def test_linux_handover_error_stops_before_launch(self) -> None:
        with mock.patch.object(app.os, "name", "posix"), mock.patch.object(app, "Station") as station, \
                mock.patch.object(app.installer, "linux_handover", return_value="disk full"), \
                mock.patch.object(app.sys, "stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(app.main([]), 1)
            self.assertIn("disk full", stderr.getvalue())
            self.assertIn("AppImage", stderr.getvalue())
            station.assert_not_called()


class AppIntegrationTests(unittest.TestCase):
    def test_auto_preset_rechecks_hardware_download_and_saved_settings(self) -> None:
        with isolated_env():
            station = app.Station(Config(mock=True, open_window=False, scan_dirs=[]))
            try:
                first = station.gpu_preset()
                self.assertTrue(first["ok"], first)
                self.assertEqual(first["model_id"], station.recommendation()["model_id"])
                station.switch_gpu("6800 XT")
                mid = station.recommendation()["model_id"]
                station.config.set_model_overrides(mid, {"slots": 3})
                current = station.gpu_preset()
                self.assertTrue(current["ok"], current)
                self.assertEqual(current["model_id"], mid)
                self.assertEqual(current["plan"]["slots"], 1)
                for stale in (None, first, dict(current, missing_gb=42)):
                    rejected = station.apply_preset("gpu_auto", expected=stale, persist=False)
                    self.assertFalse(rejected["ok"])
                    self.assertEqual(station.config.for_model(mid).slots, 3)
                result = station.apply_preset("gpu_auto", expected=current, persist=False)
                self.assertTrue(result["loaded"], result)
                self.assertEqual(station.supervisor.snapshot()["model_id"], mid)
                self.assertEqual(station.config.for_model(mid).slots, current["plan"]["slots"])
                self.assertTrue(station.gpu_preset()["configured"])
                station.stop_model()
                self.assertEqual(station.gpu_preset()["model_id"], mid)
            finally:
                station.shutdown()

    def test_preset_tuning_is_local_to_gpu_and_workload(self) -> None:
        with isolated_env():
            station = app.Station(Config(mock=True, open_window=False, scan_dirs=[]))
            try:
                before = station.gpu_preset("gpu_multi")
                gpu = before["gpu"]
                tuning = {"model": "gemma4-12b-q8-16g", "slots": 4, "context_size": 65536}
                saved = station.save_preset_tuning("gpu_multi", gpu, tuning)
                self.assertEqual(saved["model_id"], tuning["model"])
                self.assertEqual(saved["plan"]["slots"], 4)
                self.assertEqual(saved["plan"]["context"], 65536)
                self.assertEqual(station.active_model_id, before["model_id"])
                self.assertEqual(station.supervisor.state, "stopped")
                self.assertEqual(station.gpu_preset("gpu_fast")["tuning"], {})
                reloaded = config_mod.load_config(str(station.config.save_path()))
                self.assertEqual(reloaded.preset_tuning, station.config.preset_tuning)
                for bad in ({"slots": 1}, {"slots": 9}, {"slots": True}, {"context_size": 32},
                            {"model": "not-a-model"}, {"backend": "cuda"}):
                    with self.assertRaises(ValueError):
                        station.save_preset_tuning("gpu_multi", gpu, bad)
                self.assertEqual(station.gpu_preset("gpu_multi")["tuning"], tuning)
                station.switch_gpu("6800 XT")
                self.assertEqual(station.gpu_preset("gpu_multi")["tuning"], {})
                with self.assertRaises(ValueError):
                    station.save_preset_tuning("gpu_multi", gpu, {})
                station.switch_gpu("5090")
                self.assertEqual(station.gpu_preset("gpu_multi")["tuning"], tuning)
                reset = station.save_preset_tuning("gpu_multi", gpu, {})
                self.assertEqual(reset["plan"]["slots"], 2)
                self.assertEqual(config_mod.load_config(str(station.config.save_path())).preset_tuning, {})
            finally:
                station.shutdown()

    def test_auto_preset_handles_missing_gpu_and_rejected_plans(self) -> None:
        with isolated_env():
            station = app.Station(Config(mock=True, open_window=False, scan_dirs=[]))
            try:
                with mock.patch.object(station, "planning_cards", return_value=(None, [])):
                    self.assertFalse(station.gpu_preset()["ok"])
                initial = station.active_model_id
                rejected = {"ok": False, "plan": {"error": "Insufficient VRAM"}}
                preview = station.preview_plan
                with mock.patch.object(station, "preview_plan", return_value=rejected):
                    self.assertFalse(station.gpu_preset()["ok"])
                with mock.patch.object(station, "preview_plan", side_effect=lambda patch, **kw:
                        rejected if patch["model"] == initial else preview(patch, **kw)):
                    fallback = station.gpu_preset()
                self.assertTrue(fallback["ok"], fallback)
                self.assertTrue(fallback["fallback"])
                self.assertNotEqual(fallback["model_id"], initial)
                self.assertEqual(station.active_model_id, initial)
            finally:
                station.shutdown()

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

                for preset_id, model, slots in (
                    ("gpu_fast", "qwen4-basalt", 1),
                    ("gpu_multi", "qwen4-basalt", 2),
                    ("gpu_cyber", "qwen4-basalt-cyber-rezraf", 1),
                    ("gpu_writing", "artemis-v1.2-q5ks-32g", 1),
                ):
                    self.assertIn(f'data-preset="{preset_id}"', html)
                    _, raw = _req(f"{base}/api/presets?preset={preset_id}")
                    profile = json.loads(raw)["gpu_preset"]
                    self.assertTrue(profile["ok"], profile)
                    self.assertEqual(profile["id"], preset_id)
                    self.assertEqual(profile["model_id"], model)
                    self.assertEqual(profile["plan"]["slots"], slots)
                self.assertEqual(station.active_model_id, "qwen4-basalt")
                self.assertEqual(station.current_card()["name"], st["gpu"]["name"])

                endpoint = f"{base}/api/preset/tuning"
                payload = {"gpu": profile["gpu"], "preset": "gpu_multi", "tuning": {"slots": 4}}
                code, saved = _req(endpoint, payload)
                self.assertEqual(code, 200, saved)
                custom = json.loads(saved)["gpu_preset"]
                self.assertEqual(custom["plan"]["slots"], 4)
                self.assertEqual(_req(endpoint, dict(payload, tuning={}))[0], 200)
                code, _ = _req(f"{base}/api/preset", {"preset": "gpu_multi", "expected": custom})
                self.assertGreaterEqual(code, 400)
                self.assertEqual(station.supervisor.state, "stopped")

                # Catalog contains all 48 curated models
                _, cat_raw = _req(f"{base}/api/catalog")
                cat = json.loads(cat_raw)
                self.assertGreaterEqual(len(cat["items"]), 48)

                # Plan preview works without mutating config
                _, plan_raw = _req(f"{base}/api/plan", {"model": "gemma4-31b-q4xl-32g", "slots": 2})
                plan = json.loads(plan_raw)
                self.assertTrue(plan["ok"])
                self.assertEqual(plan["plan"]["slots"], 2)

                # Switch GPU to RX 6800 XT (16 GB) -> hardware recommendation adapts to Qwen4 Strata Compact!
                _, gpu_raw = _req(f"{base}/api/gpu", {"match": "6800 XT"})
                gpu_res = json.loads(gpu_raw)
                self.assertEqual(gpu_res["selection"]["recommended_model"], "qwen4-strata-compact")
                self.assertEqual(gpu_res["active_model_id"], "qwen4-strata-compact")

                self.assertFalse(station.apply_preset("gpu_writing", expected=profile, persist=False)["ok"])
                self.assertEqual(station.gpu_preset("gpu_cyber")["model_id"], "cyber-iq3-16g")
                multi = station.gpu_preset("gpu_multi")
                result = station.apply_preset("gpu_multi", expected=multi, persist=False, load=False)
                self.assertTrue(result["ok"], result)
                self.assertEqual(station.config.for_model(result["model_id"]).slots, 2)

                # Switch model to Gemma 4 12B in mock mode -> starts immediately
                _, sw_raw = _req(f"{base}/api/switch", {"model": "gemma4-12b-q8-16g"})
                sw = json.loads(sw_raw)
                self.assertTrue(sw["ok"])
                time.sleep(0.35)
                _, st2_raw = _req(f"{base}/api/state")
                st2 = json.loads(st2_raw)
                self.assertEqual(st2["server"]["state"], "running")
                self.assertIn("kv_pool", st2["metrics"])
                self.assertIn("hardware_ext", st2["metrics"])
                self.assertIn("engine_info", st2["metrics"])

                # Reset metrics endpoint clears accumulated telemetry cleanly
                code, rst_raw = _req(f"{base}/api/metrics/reset", {})
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(rst_raw)["ok"])

                # Settings update persists cleanly
                _, set_raw = _req(f"{base}/api/settings", {"idle_unload_minutes": 10, "reasoning_effort": "high"})
                set_res = json.loads(set_raw)
                self.assertTrue(set_res["ok"])
                self.assertEqual(station.config.idle_unload_minutes, 10)

                # Stop server
                _, stop_raw = _req(f"{base}/api/stop", {})
                self.assertTrue(json.loads(stop_raw)["ok"])

                _, presets_raw = _req(f"{base}/api/presets")
                preset = json.loads(presets_raw)["gpu_preset"]
                self.assertEqual(preset["model_id"], gpu_res["selection"]["recommended_model"])
                code, applied = _req(f"{base}/api/preset", {"preset": "gpu_auto", "expected": preset})
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(applied)["loaded"])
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

    def test_lifecycle_api_load_unload_busy_guard_and_idempotence(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, ping_raw = _req(f"{base}/api/ping")
                self.assertEqual(code, 200)
                ping = json.loads(ping_raw)
                self.assertEqual(ping["app"], "ai-station")
                self.assertEqual(ping["lifecycle_version"], 1)
                self.assertEqual(ping["api_port"], 8003)
                self.assertFalse(ping["auth_required"])

                # Initially stopped
                code, st_raw = _req(f"{base}/api/lifecycle/status")
                self.assertEqual(code, 200)
                st = json.loads(st_raw)
                self.assertEqual(st["state"], "stopped")
                self.assertEqual(st["loaded"], [])
                self.assertIsNone(st["model_id"])
                self.assertEqual(st["configured_model_id"], "qwen4-basalt")

                # Unload when already stopped is idempotent
                code, u0_raw = _req(f"{base}/api/lifecycle/unload", {})
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(u0_raw)["status"], "already_unloaded")

                # Load a Gemma 4 model via lifecycle API (blocking)
                code, l1_raw = _req(f"{base}/api/lifecycle/load", {"model": "gemma4-31b-q4xl-32g", "wait": True})
                self.assertEqual(code, 200)
                l1 = json.loads(l1_raw)
                self.assertEqual(l1["status"], "loaded")
                self.assertEqual(l1["model_id"], "gemma4-31b-q4xl-32g")
                self.assertEqual(l1["api_model_id"], "gemma-4")

                # Status reflects running residency
                code, st2_raw = _req(f"{base}/api/lifecycle/status")
                st2 = json.loads(st2_raw)
                self.assertEqual(st2["state"], "running")
                self.assertEqual(st2["loaded"], ["gemma4-31b-q4xl-32g"])
                self.assertEqual(st2["api_model_id"], "gemma-4")
                self.assertEqual(st2["family"], "gemma4")
                self.assertFalse(st2["busy"])

                # Loading the same model (by preset ID or served api_model_id) is idempotent
                code, l2_raw = _req(f"{base}/api/lifecycle/load", {"model": "gemma-4", "wait": True})
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(l2_raw)["status"], "already_loaded")

                # Active generation blocks non-forced unload with 409
                station._mock_active_requests = 2
                code, busy_raw = _req(f"{base}/api/lifecycle/unload", {"force": False})
                self.assertEqual(code, 409)
                busy = json.loads(busy_raw)
                self.assertEqual(busy["error"], "active_generations")
                self.assertEqual(busy["active_requests"], 2)

                # Once idle, unload stops cleanly
                station._mock_active_requests = 0
                code, u1_raw = _req(f"{base}/api/lifecycle/unload", {"force": False})
                self.assertEqual(code, 200)
                u1 = json.loads(u1_raw)
                self.assertEqual(u1["status"], "unloaded")
                self.assertEqual(u1["unloaded_model_id"], "gemma4-31b-q4xl-32g")
                self.assertEqual(u1["state"], "stopped")
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_other_sites_and_rebound_names_cannot_use_loopback_trust(self) -> None:
        with isolated_env():
            station = app.Station(Config(mock=True, station_port=0, open_window=False, scan_dirs=[]))
            self.addCleanup(station.shutdown)
            httpd = app.make_http_server(station)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            port = httpd.server_address[1]
            own = f"127.0.0.1:{port}"

            def send(method="POST", path="/api/benchmark", **headers):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    names = {k.replace("_", "-"): v for k, v in headers.items()}
                    conn.request(method, path, body='{"action":"unknown"}' if method == "POST" else None, headers=names)
                    response = conn.getresponse()
                    response.read()
                    return response.status
                finally:
                    conn.close()

            # 400 means the request reached the action handler.
            self.assertEqual(send(), 400)
            self.assertEqual(send(Origin=f"http://{own}"), 400)
            self.assertEqual(send(Host=f"localhost:{port}", Origin=f"http://localhost:{port}"), 400)
            self.assertEqual(send(Host=f"app.localhost:{port}", Origin=f"http://app.localhost:{port}"), 400)
            # Loopback must reject wildcard local suffixes and single-label hostnames (DNS rebinding).
            for loopback_rebound in (
                "endorian:8013",
                "pc.tail1.ts.net",
                "box.local:8013",
                "box.lan:8013",
                "box.internal:8013",
                "box.home.arpa:8013",
            ):
                with self.subTest(loopback_rebound=loopback_rebound):
                    self.assertEqual(send(Host=loopback_rebound, Origin=f"http://{loopback_rebound}"), 403)
                    self.assertEqual(send("GET", "/api/state", Host=loopback_rebound), 403)
            # Non-loopback LAN/Tailscale connections still trust local/Tailscale hostnames.
            self.assertTrue(app._trusted_host("endorian:8013"))
            self.assertTrue(app._trusted_host("pc.tail1.ts.net"))
            self.assertFalse(app._trusted_host("endorian:8013", loopback=True))
            self.assertFalse(app._trusted_host("pc.tail1.ts.net", loopback=True))
            self.assertTrue(app._trusted_host("127.0.0.1:8013", loopback=True))
            self.assertTrue(app._trusted_host("[::1]:8013", loopback=True))
            self.assertTrue(app._trusted_host("localhost:8013", loopback=True))
            self.assertTrue(app._trusted_host("sub.localhost:8013", loopback=True))
            with mock.patch.object(app, "_is_loopback_ip", return_value=False):
                self.assertEqual(send("GET", "/api/ping", Host="endorian:8013"), 200)
                self.assertEqual(send("GET", "/api/ping", Host="pc.tail1.ts.net"), 200)
            # HTTP/1.0 request without a Host header is rejected unless keyed with a valid Bearer API key.
            import socket as _socket

            def send_raw_http10(extra_headers: str = "") -> bytes:
                with _socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                    sock.sendall(f"GET /api/ping HTTP/1.0\r\n{extra_headers}\r\n".encode("ascii"))
                    return sock.recv(4096)

            self.assertTrue(send_raw_http10().startswith(b"HTTP/1.0 403 "))
            for origin in ("https://evil.example", "null", "http://127.0.0.1:1", "", "http://[bad"):
                with self.subTest(origin=origin):
                    self.assertEqual(send(Origin=origin), 403)
                    self.assertEqual(send(path="/api/bye", Origin=origin), 403)
            rebound = "evil.example:8013"
            self.assertEqual(send(Host=rebound, Origin=f"http://{rebound}"), 403)
            self.assertEqual(send("GET", "/api/state", Host=rebound), 403)
            self.assertEqual(send("GET", "/api/ping", Host=own), 200)
            with mock.patch.dict(os.environ, {"AI_STATION_TRUSTED_HOSTS": "other.example, station.example"}):
                self.assertEqual(send(Host="station.example", Origin="https://station.example"), 400)
                self.assertEqual(send(Host=rebound), 403)
            station.config.api_key = "secret-key"
            self.assertEqual(send(Host=rebound, Authorization="Bearer secret-key"), 400)
            self.assertEqual(send(Host=rebound, Authorization="Bearer wrong"), 403)
            self.assertEqual(send(Origin="https://evil.example", Authorization="Bearer secret-key"), 403)
            self.assertTrue(send_raw_http10("Authorization: Bearer secret-key\r\n").startswith(b"HTTP/1.0 200 "))
            self.assertTrue(send_raw_http10("Authorization: Bearer wrong\r\n").startswith(b"HTTP/1.0 403 "))

    def test_lan_bind_bearer_auth_and_remote_admin_guard(self) -> None:
        with isolated_env():
            secret = "station-secret-12345"
            cfg = Config(
                mock=True,
                lan=True,
                api_host="0.0.0.0",
                api_key=secret,
                station_port=0,
                api_port=8003,
                open_window=False,
                scan_dirs=[],
            )
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            self.assertEqual(httpd.server_address[0], "0.0.0.0")
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # /api/ping and favicon/manifest assets are always public
                code, ping_raw = _req(f"{base}/api/ping")
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(ping_raw)["auth_required"])
                with mock.patch.object(app, "_is_loopback_ip", return_value=False):
                    for icon_path, magic in (
                        ("/favicon.ico", b"\x00\x00\x01\x00"),
                        ("/favicon.png", b"\x89PNG\r\n\x1a\n"),
                        ("/favicon-32.png", b"\x89PNG\r\n\x1a\n"),
                        ("/favicon-48.png", b"\x89PNG\r\n\x1a\n"),
                        ("/favicon-64.png", b"\x89PNG\r\n\x1a\n"),
                        ("/favicon-256.png", b"\x89PNG\r\n\x1a\n"),
                        ("/favicon.svg", b"<svg "),
                        ("/manifest.webmanifest", b"{"),
                    ):
                        with urllib.request.urlopen(f"{base}{icon_path}", timeout=5) as resp:
                            self.assertEqual(resp.status, 200)
                            self.assertTrue(resp.read().startswith(magic), icon_path)
                    with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                        html = resp.read().decode("utf-8")
                        self.assertIn('rel="icon"', html)
                        self.assertIn("/manifest.webmanifest", html)
                    # The page needs its files before anyone can enter a key.
                    for name in ("dashboard.css", "dashboard.js"):
                        with urllib.request.urlopen(f"{base}/{name}", timeout=5) as resp:
                            self.assertEqual(resp.status, 200)

                # Wrong Bearer header is rejected even on loopback
                code, _ = _req(f"{base}/api/lifecycle/status", headers={"Authorization": "Bearer wrong-key"})
                self.assertEqual(code, 401)

                # Correct Bearer succeeds
                code, st_raw = _req(f"{base}/api/lifecycle/status", headers={"Authorization": f"Bearer {secret}"})
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(st_raw)["ok"])

                # Simulate remote LAN client without Bearer -> 401
                with mock.patch.object(app, "_is_loopback_ip", return_value=False):
                    code, _ = _req(f"{base}/api/lifecycle/status")
                    self.assertEqual(code, 401)
                    # With Bearer -> 200 and /api/state masks api_key
                    code, state_raw = _req(f"{base}/api/state", headers={"Authorization": f"Bearer {secret}"})
                    self.assertEqual(code, 200)
                    self.assertEqual(json.loads(state_raw)["settings"]["values"]["api_key"], "")

                # Without api_key, remote LAN allows lifecycle unload but blocks host admin (/api/quit)
                station.config.api_key = ""
                with mock.patch.object(app, "_is_loopback_ip", return_value=False):
                    code, _ = _req(f"{base}/api/lifecycle/unload", {})
                    self.assertEqual(code, 200)
                    code, _ = _req(f"{base}/api/quit", {})
                    self.assertEqual(code, 403)
                    code, _ = _req(f"{base}/api/settings", {"slots": 2})
                    self.assertEqual(code, 403)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_window_gone_survives_fast_exiting_edge_launcher(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            try:
                class _ExitedLauncher:
                    def poll(self):
                        return 0

                station.window_opened_at = time.time() - 5.0
                station.browser = _ExitedLauncher()
                station.browser_tracked = False  # Edge launcher exited immediately after handing off window
                # Before first poll, must NOT shut down (120s grace)
                self.assertFalse(station.window_gone())

                # Actively polling dashboard -> must NEVER shut down
                station.note_poll()
                self.assertFalse(station.window_gone())

                # Even 20s after last poll without /api/bye, untracked browser waits 150s
                station.last_poll = time.time() - 20.0
                self.assertFalse(station.window_gone())

                # After /api/bye beacon and >6s idle -> cleanly detects closed window
                station.note_bye()
                self.assertTrue(station.window_gone())
            finally:
                station.shutdown()

    def test_bye_endpoint_and_json_500_on_unhandled_error(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, raw = _req(f"{base}/api/bye", {})
                self.assertEqual(code, 200)
                self.assertGreater(station.bye_at, 0.0)

                with mock.patch.object(station, "switch_model", side_effect=RuntimeError("boom")):
                    code, err_raw = _req(f"{base}/api/switch", {"model": "qwen4-basalt"})
                    self.assertEqual(code, 500)
                    self.assertIn("boom", json.loads(err_raw)["error"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_settings_save_and_restart_from_stopped_and_clears_failed_setup(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Stale failed setup is cleared when a model setting changes via Save Only
                station.setup.state = "failed"
                station.setup.error = "stale failure"
                code, raw = _req(f"{base}/api/settings", {"basalt_loop": "t2", "restart": False})
                self.assertEqual(code, 200)
                self.assertEqual(station.setup.state, "done")
                self.assertEqual(station.setup.error, "")

                # Save & Restart while stopped starts the model with auto_download=True
                with mock.patch.object(station, "start_model", return_value=(True, "Starting")) as start_mock:
                    code, raw2 = _req(f"{base}/api/settings", {"basalt_loop": "off", "restart": True})
                    self.assertEqual(code, 200)
                    payload = json.loads(raw2)
                    self.assertTrue(payload["restarted"])
                    self.assertEqual(payload["message"], "Starting")
                    start_mock.assert_called_once_with(station.active_model_id, auto_download=True)

                # Dashboard HTML includes Setup Error banner rendering, Basalt KV and drafter selectors
                code, html = _req(f"{base}/")
                self.assertEqual(code, 200)
                code, script = _req(f"{base}/dashboard.js")
                self.assertEqual(code, 200)
                self.assertIn("Setup Error:", script)
                self.assertIn("s_basalt_kv", html)
                self.assertIn("s_basalt_drafter", html)

                # Basalt KV and drafter settings accept valid modes and reject invalid ones
                code, _ = _req(f"{base}/api/settings", {"basalt_kv": "int8", "restart": False})
                self.assertEqual(code, 200)
                self.assertEqual(station.config.basalt_kv, "int8")
                code, _ = _req(f"{base}/api/settings", {"basalt_kv": "invalid_kv", "restart": False})
                self.assertEqual(code, 400)
                code, _ = _req(f"{base}/api/settings", {"basalt_drafter": "mtp", "restart": False})
                self.assertEqual(code, 200)
                self.assertEqual(station.config.basalt_drafter, "mtp")
                code, _ = _req(f"{base}/api/settings", {"basalt_drafter": "dmtp", "restart": False})
                self.assertEqual(code, 200)
                self.assertEqual(station.config.basalt_drafter, "dmtp")
                code, _ = _req(f"{base}/api/settings", {"basalt_drafter": "invalid_drafter", "restart": False})
                self.assertEqual(code, 400)

                # Basalt conversation cache: -1 auto, 0 off, GiB up to the limit
                self.assertIn("s_basalt_conversation_cache_gib", html)
                self.assertEqual(station.config.basalt_conversation_cache_gib, -1)
                code, _ = _req(f"{base}/api/settings", {"basalt_conversation_cache_gib": 16, "restart": False})
                self.assertEqual(code, 200)
                self.assertEqual(station.config.basalt_conversation_cache_gib, 16)
                # Fractions and non-finite numbers are rejected, not truncated (json accepts Infinity)
                for bad in (-2, 257, "lots", 256.9, -0.5, float("inf"), float("nan")):
                    code, _ = _req(f"{base}/api/settings", {"basalt_conversation_cache_gib": bad, "restart": False})
                    self.assertEqual(code, 400, bad)
                code, _ = _req(f"{base}/api/settings", {"basalt_conversation_cache_gib": 8.0, "restart": False})
                self.assertEqual(code, 200)
                self.assertEqual(station.config.basalt_conversation_cache_gib, 8)
                code, _ = _req(f"{base}/api/settings", {"basalt_conversation_cache_gib": 16, "restart": False})
                self.assertEqual(code, 200)
                self.assertEqual(station.config.basalt_conversation_cache_gib, 16)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_config_corrupt_recovery_atomic_save_and_explicit_path_persistence(self) -> None:
        with isolated_env() as root:
            # 1. Corrupt default ai-station.json recovers gracefully with backup instead of bricking startup
            default_cfg = config_mod.settings_path()
            default_cfg.parent.mkdir(parents=True, exist_ok=True)
            default_cfg.write_text("{corrupt-json", encoding="utf-8")
            with mock.patch.object(config_mod, "app_dir", return_value=root / "empty_app"):
                loaded = config_mod.load_config()
            self.assertEqual(loaded.slots, 1)
            backups = list(default_cfg.parent.glob("ai-station.json.corrupt-*"))
            self.assertEqual(len(backups), 1)

            # Explicit --config still raises ValueError on bad JSON
            bad_explicit = root / "bad.json"
            bad_explicit.write_text("{bad", encoding="utf-8")
            with self.assertRaises(ValueError):
                config_mod.load_config(str(bad_explicit))

            # 2. Explicit --config writes back to the same file (no split-brain with settings_path)
            custom_cfg = root / "portable" / "ai-station.json"
            custom_cfg.parent.mkdir(parents=True, exist_ok=True)
            custom_cfg.write_text(json.dumps({"slots": 2}), encoding="utf-8")
            cfg = config_mod.load_config(str(custom_cfg))
            settings_mod.apply_settings(cfg, {"slots": 4}, persist=True)
            self.assertEqual(json.loads(custom_cfg.read_text(encoding="utf-8"))["slots"], 4)
            self.assertFalse(default_cfg.exists())

            # 3. Concurrent atomic save_settings writes never corrupt JSON
            target = root / "concurrent.json"
            errors: list[Exception] = []

            def _writer(idx: int) -> None:
                try:
                    for j in range(10):
                        config_mod.save_settings({f"k_{idx}": j}, path=target)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            self.assertEqual(errors, [])
            final = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual({final[f"k_{i}"] for i in range(4)}, {9})

    def test_external_stop_409_lifecycle_force_guard_and_strict_booleans(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Strict boolean coercion rejects string "false" (fail-closed)
                for ep, body in (
                    ("/api/lifecycle/unload", {"force": "false"}),
                    ("/api/lifecycle/load", {"persist": "false"}),
                    ("/api/switch", {"model": "qwen4-basalt", "auto_download": "false"}),
                    ("/api/start", {"auto_download": "false"}),
                    ("/api/quit", {"keep_model": "false"}),
                ):
                    code, _ = _req(f"{base}{ep}", body)
                    self.assertEqual(code, 400, ep)

                # Unmanaged external server: /api/stop AND lifecycle/load(force=True) both return 409
                station.supervisor.state = "running"
                station.supervisor.external = True
                code, stop_raw = _req(f"{base}/api/stop", {})
                self.assertEqual(code, 409)
                self.assertEqual(json.loads(stop_raw)["error"], "external_server")
                self.assertEqual(station.supervisor.state, "running")

                code, load_raw = _req(f"{base}/api/lifecycle/load", {"model": "gemma4-31b-q4xl-32g", "force": True})
                self.assertEqual(code, 409)
                self.assertEqual(json.loads(load_raw)["error"], "external_server")
            finally:
                station.supervisor.external = False
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_unauth_lan_blocks_remote_downloads_persist_and_poll_keepalive(self) -> None:
        with isolated_env():
            cfg = Config(
                mock=True, lan=True, api_host="0.0.0.0", api_key="",
                station_port=0, api_port=8003, open_window=False, scan_dirs=[],
            )
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                with mock.patch.object(app, "_is_loopback_ip", return_value=False):
                    # Remote /api/state must not bump last_poll
                    self.assertEqual(station.last_poll, 0.0)
                    code, _ = _req(f"{base}/api/state")
                    self.assertEqual(code, 200)
                    self.assertEqual(station.last_poll, 0.0)

                    code, _ = _req(f"{base}/api/engines/update", {"action": "check"})
                    self.assertEqual(code, 403)

                    # Unauth remote auto_download & persist are rejected with 403
                    code, _ = _req(f"{base}/api/start", {"auto_download": True})
                    self.assertEqual(code, 403)
                    code, _ = _req(f"{base}/api/switch", {"model": "gemma4-31b-q4xl-32g", "auto_download": True})
                    self.assertEqual(code, 403)
                    code, _ = _req(f"{base}/api/lifecycle/load", {"model": "gemma4-31b-q4xl-32g", "persist": True})
                    self.assertEqual(code, 403)

                    # Default remote /api/switch does NOT persist or auto_download
                    code, _ = _req(f"{base}/api/switch", {"model": "gemma4-31b-q4xl-32g"})
                    self.assertEqual(code, 200)
                    self.assertFalse(config_mod.settings_path().exists())
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_switch_lifecycle_race_guard_sleep_wake_and_planning_cards_no_ratchet(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            try:
                # 1. Active async switch blocks non-forced unload with 409 and cancels cleanly on force=True
                calls: list[str] = []

                def fake_start(mid, **_kw):
                    calls.append(mid)
                    return True, "Started"

                with station._lifecycle_lock:
                    # Hold _lifecycle_lock while starting async switch so _worker blocks right before start_model
                    with mock.patch.object(station, "start_model", side_effect=fake_start):
                        ok, _ = station.switch_model("gemma4-31b-q4xl-32g", persist=False, async_start=True)
                        self.assertTrue(ok)
                        st = station.lifecycle_status()
                        self.assertEqual(st["state"], "starting")
                        self.assertEqual(st["loading"], ["gemma4-31b-q4xl-32g"])
                        # Force-cancel generation while lock held, then release lock -> worker must abort!
                        with station._switch_lock:
                            station._switch_gen += 1
                            station._switching_to = ""
                time.sleep(0.1)
                self.assertEqual(calls, [])

                # While _switching_to is active, non-forced unload returns 409 model_loading (never already_unloaded)
                with station._switch_lock:
                    station._switching_to = "gemma4-31b-q4xl-32g"
                code, payload = station.lifecycle_unload(force=False)
                self.assertEqual(code, 409)
                self.assertEqual(payload["error"], "model_loading")
                code2, payload2 = station.lifecycle_unload(force=True)
                self.assertEqual(code2, 200)
                self.assertEqual(payload2["status"], "unloaded")

                # 2. Sleep/Wake grace prevents premature shutdown after >150s OS sleep
                station.window_opened_at = time.time() - 500.0
                station.browser_tracked = False
                station.last_poll = time.time() - 200.0
                self.assertTrue(station.window_gone())
                station.note_wake(45.0)
                self.assertFalse(station.window_gone())

                # 3. planning_cards() does NOT ratchet free_before once supervisor is stopped
                card_key = next(
                    f"{g['index']}|{g['name']}"
                    for g in station.gpu_monitor.all_gpus
                    if g.get("selected")
                )
                station.supervisor.free_before = {card_key: 31000.0}
                station.gpu_monitor.latest["mem_free"] = 18000.0
                for g in station.gpu_monitor.all_gpus:
                    if g.get("selected"):
                        g["mem_free"] = 18000.0
                station.supervisor.state = "running"
                card_running, _ = station.planning_cards()
                self.assertEqual(card_running["mem_free"], 31000.0)
                station.supervisor.state = "stopped"
                card_stopped, _ = station.planning_cards()
                self.assertEqual(card_stopped["mem_free"], 18000.0)
            finally:
                station.shutdown()

    def test_per_model_essentials_isolation_persistence_migration_and_reset(self) -> None:
        with isolated_env() as root:
            # 1. Legacy v1.1.4 global config migrates cleanly to the active model only (zero bleed into other models)
            legacy_path = root / "legacy-ai-station.json"
            legacy_path.write_text(
                json.dumps({
                    "model": "qwen4-ista-iq2s",
                    "context_size": 131_072,
                    "slots": 4,
                    "vision": True,
                    "idle_unload_minutes": 15,
                }),
                encoding="utf-8",
            )
            loaded = config_mod.load_config(str(legacy_path))
            self.assertEqual(loaded.for_model("qwen4-ista-iq2s").context_size, 131_072)
            self.assertEqual(loaded.for_model("qwen4-ista-iq2s").slots, 4)
            self.assertTrue(loaded.for_model("qwen4-ista-iq2s").vision)
            # Another model starts completely clean with defaults — NEVER inherits qwen4-ista-iq2s!
            basalt_cfg = loaded.for_model("qwen4-basalt")
            self.assertEqual(basalt_cfg.context_size, 0)
            self.assertEqual(basalt_cfg.slots, 1)
            self.assertFalse(basalt_cfg.vision)
            # Global settings (e.g. idle_unload_minutes) still apply everywhere
            self.assertEqual(basalt_cfg.idle_unload_minutes, 15)

            # CLI --model override to a different model starts clean instead of leaking legacy active model settings
            loaded_cli = config_mod.load_config(str(legacy_path), overrides={"model": "qwen4-basalt"})
            self.assertEqual(loaded_cli.model, "qwen4-basalt")
            self.assertEqual(loaded_cli.context_size, 0)
            self.assertEqual(loaded_cli.slots, 1)
            self.assertFalse(loaded_cli.vision)
            self.assertEqual(loaded_cli.for_model("qwen4-ista-iq2s").context_size, 131_072)

            # 2. HTTP /api/settings with target_model isolates Model A and Model B cleanly & persists across reload
            cfg_path = root / "per-model.json"
            cfg = Config(
                mock=True, station_port=0, api_port=8003, open_window=False,
                scan_dirs=[], config_path=str(cfg_path),
            )
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Active model on mock RTX 5090 is qwen4-basalt (started with Speed Solo Peak: slots=1, nvfp4)
                self.assertEqual(station.active_model_id, "qwen4-basalt")

                # Edit qwen4-ista-iq2s Essentials WITHOUT affecting active qwen4-basalt
                code, raw_a = _req(
                    f"{base}/api/settings",
                    {
                        "target_model": "qwen4-ista-iq2s",
                        "context_size": 131_072,
                        "slots": 2,
                        "vision": True,
                        "autotune_mode": "custom",
                        "restart": False,
                    },
                )
                self.assertEqual(code, 200)
                res_a = json.loads(raw_a)
                self.assertTrue(res_a["ok"])
                self.assertEqual(res_a["target_model"], "qwen4-ista-iq2s")
                self.assertFalse(res_a["needs_restart"])  # Active model (qwen4-basalt) untouched!

                # Active qwen4-basalt still has its own settings (slots=1, vision=False, context_size=0)
                self.assertEqual(station.config.for_model("qwen4-basalt").slots, 1)
                self.assertFalse(station.config.for_model("qwen4-basalt").vision)
                self.assertEqual(station.config.for_model("qwen4-basalt").context_size, 0)

                # qwen4-ista-iq2s has its own independent settings
                iq2_cfg = station.config.for_model("qwen4-ista-iq2s")
                self.assertEqual(iq2_cfg.context_size, 131_072)
                self.assertEqual(iq2_cfg.slots, 2)
                self.assertTrue(iq2_cfg.vision)

                # Plan preview for qwen4-ista-iq2s uses qwen4-ista-iq2s's settings; Basalt uses Basalt's
                _, plan_iq2 = _req(f"{base}/api/plan", {"model": "qwen4-ista-iq2s"})
                p_iq2 = json.loads(plan_iq2)
                self.assertEqual(p_iq2["plan"]["context"], 131_072)
                self.assertEqual(p_iq2["plan"]["slots"], 2)

                _, plan_bas = _req(f"{base}/api/plan", {"model": "qwen4-basalt"})
                p_bas = json.loads(plan_bas)
                self.assertEqual(p_bas["plan"]["slots"], 1)
                self.assertEqual(p_bas["plan"]["basalt_kv_effective"], "nvfp4")

                # /api/state exports per-model map & defaults for the dashboard UI
                _, st_raw = _req(f"{base}/api/state")
                st = json.loads(st_raw)
                self.assertIn("qwen4-ista-iq2s", st["settings"]["model_settings"])
                self.assertEqual(st["settings"]["model_settings"]["qwen4-ista-iq2s"]["context_size"], 131_072)
                self.assertIn("context_size", st["settings"]["per_model_keys"])

                # Switching to qwen4-ista-iq2s syncs active config to iq2s; switching back restores basalt
                _req(f"{base}/api/switch", {"model": "qwen4-ista-iq2s"})
                self.assertEqual(station.config.context_size, 131_072)
                self.assertEqual(station.config.slots, 2)
                self.assertTrue(station.config.vision)

                _req(f"{base}/api/switch", {"model": "qwen4-basalt"})
                self.assertEqual(station.config.context_size, 0)
                self.assertEqual(station.config.slots, 1)
                self.assertFalse(station.config.vision)

                # Persists cleanly across load_config()
                reloaded = config_mod.load_config(str(cfg_path))
                self.assertEqual(reloaded.for_model("qwen4-ista-iq2s").context_size, 131_072)
                self.assertEqual(reloaded.for_model("qwen4-ista-iq2s").slots, 2)
                self.assertEqual(reloaded.for_model("qwen4-basalt").slots, 1)

                # Resetting qwen4-ista-iq2s clears ONLY qwen4-ista-iq2s back to Auto defaults
                code_rst, _ = _req(
                    f"{base}/api/settings",
                    {"target_model": "qwen4-ista-iq2s", "reset_model": True, "restart": False},
                )
                self.assertEqual(code_rst, 200)
                self.assertNotIn("qwen4-ista-iq2s", station.config.model_settings)
                self.assertEqual(station.config.for_model("qwen4-ista-iq2s").context_size, 0)
                self.assertEqual(station.config.for_model("qwen4-ista-iq2s").slots, 1)
                self.assertFalse(station.config.for_model("qwen4-ista-iq2s").vision)

                # Dashboard HTML exposes per-model reset button and scope indicator
                _, html = _req(f"{base}/")
                self.assertIn("btnResetModelSettings", html)
                self.assertIn("settingsScopeName", html)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_plan_preview_ignores_disallowed_overrides_and_blocks_remote_llama_bin(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                seen_cands: list[Config] = []
                real_check = app.provision.check_installation

                def capture_check(cand, *args, **kwargs):
                    seen_cands.append(cand)
                    return real_check(cand, *args, **kwargs)

                with mock.patch.object(app.provision, "check_installation", side_effect=capture_check):
                    # Local Settings modal sends all form fields; disallowed keys are silently ignored.
                    code, raw = _req(
                        f"{base}/api/plan",
                        {
                            "model": "gemma4-12b-q8-16g",
                            "slots": 2,
                            "llama_server_bin": "/bin/sh",
                            "storage_dir": "/tmp/evil-storage",
                            "models_dir": "/tmp/evil-models",
                            "scan_dirs": ["/etc"],
                            "custom_models": ["/etc/passwd"],
                            "extra_args": "--evil-flag",
                            "extra_env": "LD_PRELOAD=/tmp/evil.so",
                            "api_key": "injected-key-1234",
                            "api_host": "0.0.0.0",
                            "lan": True,
                        },
                    )
                    self.assertEqual(code, 200, raw)
                    data = json.loads(raw)
                    self.assertEqual(data["plan"]["slots"], 2)
                    self.assertEqual(len(seen_cands), 1)
                    cand = seen_cands[0]
                    self.assertEqual(cand.llama_server_bin, "")
                    self.assertEqual(cand.storage_dir, "")
                    self.assertEqual(cand.models_dir, "")
                    self.assertEqual(cand.extra_args, "")
                    self.assertEqual(cand.extra_env, "")
                    self.assertEqual(cand.api_key, "")
                    self.assertFalse(cand.lan)

                # Remote caller attempting to set llama_server_bin receives 403 and never invokes preview_plan.
                with mock.patch.object(app, "_is_loopback_ip", return_value=False), \
                        mock.patch.object(station, "preview_plan", wraps=station.preview_plan) as preview_spy:
                    code, err_raw = _req(
                        f"{base}/api/plan",
                        {"model": "gemma4-12b-q8-16g", "llama_server_bin": "C:\\Windows\\System32\\calc.exe"},
                    )
                    self.assertEqual(code, 403)
                    self.assertEqual(json.loads(err_raw)["error"], "forbidden")
                    preview_spy.assert_not_called()

                    # Empty llama_server_bin (as sent by Settings UI) still works remotely for safe fields.
                    code2, ok_raw = _req(
                        f"{base}/api/plan",
                        {"model": "gemma4-12b-q8-16g", "slots": 2, "llama_server_bin": "", "storage_dir": "/etc"},
                    )
                    self.assertEqual(code2, 200, ok_raw)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_remote_api_key_cannot_escalate_to_host_execution_or_admin_routes(self) -> None:
        with isolated_env() as root:
            secret = "station-secret-12345"
            cfg = Config(
                mock=True,
                lan=True,
                api_host="0.0.0.0",
                api_key=secret,
                station_port=0,
                api_port=8003,
                open_window=False,
                scan_dirs=[],
                config_path=str(root / "ai-station.json"),
            )
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            auth = {"Authorization": f"Bearer {secret}"}
            try:
                with mock.patch.object(app, "_is_loopback_ip", return_value=False):
                    # Safe model-tuning fields still work remotely with a valid Bearer API key.
                    code, raw = _req(f"{base}/api/settings", {"slots": 2, "context_size": 65536}, headers=auth)
                    self.assertEqual(code, 200, raw)
                    self.assertEqual(station.config.slots, 2)

                    # Unchanged loopback-only value alongside safe tuning still succeeds.
                    code, raw = _req(f"{base}/api/settings", {"api_port": 8003, "slots": 3}, headers=auth)
                    self.assertEqual(code, 200, raw)
                    self.assertEqual(station.config.slots, 3)

                    # Unresolved target_model alias ("basalt" -> "qwen4-basalt") must not bypass
                    # _LOOPBACK_ONLY_SETTINGS comparison to wipe loopback extra_args / extra_env.
                    station.config.set_model_overrides(
                        "qwen4-basalt",
                        {"extra_args": "--loopback-arg", "extra_env": "LOOPBACK_SECRET=1"},
                    )
                    station.config.sync_active_model(station.active_model_id)
                    code, err_raw = _req(
                        f"{base}/api/settings",
                        {"target_model": "basalt", "extra_args": "", "extra_env": ""},
                        headers=auth,
                    )
                    self.assertEqual(code, 403, err_raw)
                    self.assertEqual(json.loads(err_raw)["error"], "loopback_required")
                    basalt_cfg = station.config.for_model("qwen4-basalt")
                    self.assertEqual(basalt_cfg.extra_args, "--loopback-arg")
                    self.assertEqual(basalt_cfg.extra_env, "LOOPBACK_SECRET=1")
                    # Passing unchanged values with the alias alongside safe tuning still succeeds.
                    code, ok_raw = _req(
                        f"{base}/api/settings",
                        {
                            "target_model": "basalt",
                            "extra_args": "--loopback-arg",
                            "extra_env": "LOOPBACK_SECRET=1",
                            "slots": 2,
                        },
                        headers=auth,
                    )
                    self.assertEqual(code, 200, ok_raw)
                    self.assertEqual(station.config.for_model("qwen4-basalt").slots, 2)
                    station.config.set_model_overrides("qwen4-basalt", {"extra_args": "", "extra_env": ""})
                    station.config.sync_active_model(station.active_model_id)

                    # Modifying any host-execution / storage / network / agent setting remotely is rejected with 403.
                    for bad_patch in (
                        {"llama_server_bin": "/bin/sh"},
                        {"extra_args": "--exec"},
                        {"extra_env": "LD_PRELOAD=/tmp/pwn.so"},
                        {"storage_dir": str(root / "other")},
                        {"models_dir": str(root / "other-models")},
                        {"scan_dirs": [str(root)]},
                        {"custom_models": [str(root / "m.gguf")]},
                        {"agents": ["opencode"]},
                        {"enabled_agents": ["opencode"]},
                        {"api_key": "attacker-new-key-999"},
                        {"api_host": "127.0.0.1"},
                        {"api_port": 9001},
                        {"lan": False},
                    ):
                        with self.subTest(bad_patch=bad_patch):
                            code, err_raw = _req(f"{base}/api/settings", bad_patch, headers=auth)
                            self.assertEqual(code, 403, err_raw)
                            self.assertEqual(json.loads(err_raw)["error"], "loopback_required")

                    # Host-mutating admin routes require loopback even with valid Bearer API key.
                    for ep, payload in (
                        ("/api/agents/sync", {}),
                        ("/api/setup/start", {"model": "qwen4-basalt", "storage_dir": str(root / "x")}),
                        ("/api/library/add", {"path": str(root)}),
                        ("/api/update/install", {}),
                        ("/api/quit", {}),
                    ):
                        with self.subTest(endpoint=ep):
                            code, err_raw = _req(f"{base}{ep}", payload, headers=auth)
                            self.assertEqual(code, 403, err_raw)
                            self.assertEqual(json.loads(err_raw)["error"], "loopback_required")

                # Verify setup-lan.ps1 uses Domain, Private by default for -ListenAddress and gates Any on -AllowPublic.
                from pathlib import Path

                lan_ps1 = (Path(__file__).resolve().parent.parent / "ai_station" / "setup-lan.ps1").read_text(encoding="utf-8")
                self.assertIn("[switch]$AllowPublic", lan_ps1)
                self.assertIn("-LocalAddress $ListenAddress -Profile Domain, Private", lan_ps1)
                self.assertIn("$wantedProfile = if ($AllowPublic) { 0 } else { 3 }", lan_ps1)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_clickjacking_headers_sec_fetch_dest_and_handler_timeout(self) -> None:
        with isolated_env():
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            self.assertEqual(httpd.RequestHandlerClass.timeout, 30)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                for path in ("/", "/index.html", "/dashboard.css", "/dashboard.js", "/favicon.ico", "/api/ping", "/api/state"):
                    with self.subTest(path=path), urllib.request.urlopen(f"{base}{path}", timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
                        csp = resp.headers.get("Content-Security-Policy") or ""
                        self.assertIn("frame-ancestors 'none'", csp)
                        self.assertIn("base-uri 'none'", csp)
                        self.assertIn("default-src 'self'", csp)

                for path in ("/", "/index.html"):
                    for dest in ("iframe", "frame", "object", "embed", "IFRAME"):
                        with self.subTest(path=path, dest=dest):
                            code, _ = _req(f"{base}{path}", headers={"Sec-Fetch-Dest": dest})
                            self.assertEqual(code, 403)
                    code_doc, _ = _req(f"{base}{path}", headers={"Sec-Fetch-Dest": "document"})
                    self.assertEqual(code_doc, 200)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_remote_state_redacts_secrets_logs_and_local_host_paths(self) -> None:
        with isolated_env() as root:
            secret = "station-secret-12345"
            cfg = Config(
                mock=True,
                lan=True,
                api_host="0.0.0.0",
                api_key=secret,
                station_port=0,
                api_port=8003,
                open_window=False,
                storage_dir=str(root / "storage"),
                models_dir=str(root / "models"),
                llama_server_bin=str(root / "bin" / "llama-server"),
                extra_args="--secret-arg",
                extra_env="HF_TOKEN=hf_supersecret",
                scan_dirs=[str(root / "scan-a")],
                custom_models=[str(root / "custom.gguf")],
                config_path=str(root / "ai-station.json"),
            )
            station = app.Station(cfg)
            station.config.set_model_overrides(
                station.active_model_id,
                {"extra_env": "PER_MODEL_SECRET=1", "extra_args": "--per-model-secret", "slots": 2},
            )
            station.config.sync_active_model(station.active_model_id)
            station.supervisor.log.append("SENSITIVE_ENGINE_LOG_LINE")
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Loopback retains local details.
                code, local_raw = _req(f"{base}/api/state")
                self.assertEqual(code, 200)
                local_st = json.loads(local_raw)
                self.assertEqual(local_st["settings"]["values"]["extra_env"], "PER_MODEL_SECRET=1")
                self.assertIn("SENSITIVE_ENGINE_LOG_LINE", local_st["server"]["log"])

                # Non-loopback (even authenticated) redacts secrets, logs, and host paths.
                with mock.patch.object(app, "_is_loopback_ip", return_value=False):
                    code, rem_raw = _req(f"{base}/api/state", headers={"Authorization": f"Bearer {secret}"})
                    self.assertEqual(code, 200)
                    rem_st = json.loads(rem_raw)
                    vals = rem_st["settings"]["values"]
                    self.assertEqual(vals["api_key"], "")
                    self.assertEqual(vals["extra_env"], "")
                    self.assertEqual(vals["extra_args"], "")
                    self.assertEqual(vals["llama_server_bin"], "")
                    self.assertEqual(vals["storage_dir"], "")
                    self.assertEqual(vals["models_dir"], "")
                    self.assertEqual(vals["scan_dirs"], [])
                    self.assertEqual(vals["custom_models"], [])
                    ms_entry = rem_st["settings"]["model_settings"].get(station.active_model_id) or {}
                    self.assertNotIn("extra_env", ms_entry)
                    self.assertNotIn("extra_args", ms_entry)
                    self.assertEqual(ms_entry.get("slots"), 2)
                    self.assertEqual(rem_st["server"]["log"], [])
                    self.assertEqual(rem_st["setup"]["log"], [])
                    self.assertEqual(rem_st["setup"]["storage_dir"], "")
                    self.assertEqual(rem_st["setup"]["models_dir"], "")
                    self.assertEqual(rem_st["library"]["scan_dirs"], [])
                    self.assertEqual(rem_st["library"]["custom_models"], [])
                    self.assertEqual(rem_st["library"]["models_dir"], "")
                    self.assertEqual(rem_st["lan_script"], "")
                    self.assertTrue(all(a.get("path", "") == "" for a in rem_st["agents"]))
                    self.assertNotIn("PER_MODEL_SECRET", rem_raw)
                    self.assertNotIn("HF_TOKEN", rem_raw)
                    self.assertNotIn("SENSITIVE_ENGINE_LOG_LINE", rem_raw)
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()

    def test_station_config_mutations_synchronize_with_config_lock(self) -> None:
        with isolated_env() as root:
            gguf = root / "tiny.gguf"
            gguf.write_bytes(b"GGUF")
            cfg = Config(mock=True, station_port=0, open_window=False, scan_dirs=[], config_path=str(root / "ai-station.json"))
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                errors: list[BaseException] = []
                stop = threading.Event()

                def reader() -> None:
                    while not stop.is_set():
                        try:
                            station.config.for_model(station.active_model_id)
                            settings_mod.export_settings(station.config, active_model_id=station.active_model_id)
                        except BaseException as exc:
                            errors.append(exc)
                            return

                t = threading.Thread(target=reader, daemon=True)
                t.start()
                try:
                    gpu = station.gpu_preset("gpu_multi")["gpu"]
                    station.save_preset_tuning("gpu_multi", gpu, {"slots": 2})
                    station.switch_gpu("6800 XT")
                    station.switch_gpu("5090")
                    code, _ = _req(f"{base}/api/library/add", {"path": str(gguf)})
                    self.assertEqual(code, 200)
                    code2, _ = _req(f"{base}/api/library/add", {"path": str(root)})
                    self.assertEqual(code2, 200)
                finally:
                    stop.set()
                    t.join(timeout=5)
                self.assertEqual(errors, [])
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()


if __name__ == "__main__":
    unittest.main()
