"""Local GGUF conversion, publication, setup and subsequent real launch planning."""

import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from ai_station import app, catalog, conversion, converted, provision, supervisor
from ai_station.config import Config
from ai_station.engines import basalt, betta, glimmer, qwen4, strata
from tests.test_converters import _write_gguf
from tests.test_muse_glimmer import RTX_5090, _make_fake_basalt_runtime, isolated_env
from tests.test_strata_glimmer import _install


class ConversionTests(unittest.TestCase):
    def setUp(self):
        env = isolated_env()
        self.root = env.__enter__()
        self.addCleanup(env.__exit__, None, None, None)
        patcher = mock.patch("ai_station.engines.qwen4.cublas_missing", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        sibling = self.root / "other station"
        sibling.mkdir()
        self.path = sibling / "custom Q6_K.gguf"
        _write_gguf(self.path, {"general.architecture": "muse-glimmer", "general.name": "My tune",
                                "general.file_type": 18}, [])
        self.original = self.path.read_bytes()
        self.cfg = Config(storage_dir=str(self.root), scan_dirs=[str(sibling)], spec_enabled=False,
                          config_path=str(self.root / "settings.json"), check_updates=False, open_window=False)
        self.lib = self.cfg.scan_library()
        self.source = self.lib.models[0]["id"]
        self.cfg.model = self.source
        _make_fake_basalt_runtime(self.root / "engine" / "basalt-0.10.0", with_muse=True)
        _install(self.root, glimmer.package(strata.select_engine_package(RTX_5090)))

    def choices(self):
        with mock.patch.object(betta, "validate_source"):
            return conversion.choices(self.cfg, self.source, self.lib, RTX_5090)

    def test_refuse_unsupported_architecture_and_incomplete_source(self):
        with self.assertRaisesRegex(ValueError, "Supported sources"):
            conversion.choices(self.cfg, "gemma4-31b-q4xl-32g", self.lib, RTX_5090)
        with self.assertRaisesRegex(ValueError, "Incompatible Muse"):
            conversion.choices(self.cfg, self.source, self.lib, RTX_5090)
        self.assertFalse(self.cfg.resolved_models_dir().exists())

    def test_missing_base_and_output_are_both_budgeted(self):
        with mock.patch.object(conversion, "_free_gb", return_value=25):
            choice, native = self.choices()
        self.assertFalse(choice.preview["enough_space"])
        self.assertGreaterEqual(choice.preview["disk_gb"] - choice.preview["download_gb"], 38)
        self.assertTrue(native.preview["enough_space"])
        self.assertFalse(self.cfg.resolved_models_dir().exists())

    def test_reused_shards_need_space_only_when_copied_to_the_models_volume(self):
        source = self.path.parent / "shard"
        source.touch()
        with (mock.patch.object(basalt, "find_muse_checkpoint_file", return_value=source),
              mock.patch.object(basalt, "find_muse_drafter_file", return_value=source),
              mock.patch.object(conversion, "_free_gb", return_value=41)):
            linked = self.choices()[0].preview
            with mock.patch.object(conversion, "_same_volume", return_value=False):
                copied = self.choices()[0].preview
        self.assertTrue(linked["enough_space"])
        self.assertFalse(copied["enough_space"])
        spec = basalt.pack_spec(basalt.KEY_MUSE_OFFICIAL)
        checkpoint = sum(size for _, size, _ in spec["checkpoint_files"].values())
        self.assertEqual(copied["disk_gb"], round((2 * basalt.MUSE_PACK_EST_SIZE + checkpoint) / 1e9, 2))
        self.assertEqual(linked["download_gb"], copied["download_gb"])

    def test_ista_routes_require_the_selected_file(self):
        source_id = "qwen4-ista-iq3xxs"
        prof = qwen4.GGUF_PROFILES[source_id]
        selected = self.path.parent / prof["base"]
        selected.write_bytes(b"test")
        with mock.patch.object(qwen4, "find_model_dir", return_value=None), \
                mock.patch.object(qwen4, "find_profile_file", return_value=selected), \
                mock.patch.object(strata, "find_gguf_file", return_value=self.path):
            options = conversion.choices(self.cfg, source_id, self.lib, RTX_5090)
            self.assertEqual([o.target for o in options], [basalt.KEY_ISTA_IQ3])
            with mock.patch.object(strata, "find_gguf_file", return_value=selected):
                options = conversion.choices(self.cfg, source_id, self.lib, RTX_5090)
                self.assertEqual([o.target for o in options], [basalt.KEY_ISTA_IQ3, "qwen4-strata-iq3xxs"])

    def test_cancel_stops_a_silent_sidecar_and_removes_partial_output(self):
        script = self.root / "tools/convert/convert.py"
        script.parent.mkdir(parents=True)
        script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
        sidecar = self.root / "sidecar.py"
        sidecar.write_text("import sys, time\nopen(sys.argv[4], 'wb').close()\ntime.sleep(30)\n", encoding="utf-8")
        cancel = threading.Event()
        timer = threading.Timer(0.5, cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        out = self.root / "draft.basalt"
        with mock.patch("ai_station.config.resource_path", return_value=sidecar), self.assertRaises(InterruptedError):
            basalt.convert_museglimmer_via_basalt_python(
                Path(sys.executable), None, self.root, self.path.parent, None, out, name="Test",
                gguf_base=self.root / "base.basalt", gguf_source=self.path.name, local_gguf=True,
                converter_root=self.root, cancel_event=cancel,
            )
        self.assertFalse(out.exists())
        self.assertFalse(out.with_suffix(".basalt.tmp").exists())

    def test_strata_keeps_source_in_place_and_refuses_a_replacement(self):
        choice = self.choices()[1]
        mid = choice.target
        self.cfg.model_settings[mid] = {"spec_enabled": False}
        self.cfg._pool_run_config_path = self.root / "run.json"
        with mock.patch.object(provision, "download_gguf_artifact", side_effect=AssertionError):
            result = provision.provision_model(self.cfg, mid, "cuda", library=choice.library, card=RTX_5090)
        self.assertTrue(result["ready"])
        lib = self.cfg.scan_library()
        self.assertEqual(catalog.engine_of(mid, lib), "strata")
        launch = supervisor.build_launch_spec(self.cfg, mid, "cuda", RTX_5090, library=lib)
        self.assertTrue(launch["ok"], launch.get("error"))
        self.assertEqual(Path(launch["assets"]["target_path"]), self.path.resolve())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), self.original)
        self.path.write_bytes(self.original + b"changed")
        self.assertIsNone(self.cfg.scan_library().find_model(mid))
        self.assertFalse(provision.check_installation(self.cfg, mid, "cuda", lib, card=RTX_5090)["ready"])

    def test_cancel_or_changed_input_leaves_no_profile_or_temporary_pack(self):
        item = self.choices()[0]
        models = self.cfg.resolved_models_dir()
        for cancel in (True, False):
            with self.assertRaises(InterruptedError if cancel else ValueError):
                with converted.publish(models, item.library.find_model(item.target)) as out:
                    out.write_bytes(b"partial")
                    if cancel:
                        raise InterruptedError()
                    self.path.write_bytes(self.original + b"changed")
            self.assertEqual(list((models / "converted").iterdir()), [])

    def test_api_converts_only_confirmed_target_and_preserves_selection(self):
        self.cfg.station_port = 0
        self.cfg.mock = True
        station = app.Station(self.cfg)
        self.addCleanup(station.shutdown)
        server = app.make_http_server(station)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        original_model = station.active_model_id

        def post(**params):
            req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/convert",
                                         json.dumps(dict(model=self.source, **params)).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                return json.load(response)

        def build(_python, _vendor, _rt, folder, _drafter, dest, **kw):
            self.assertEqual(folder / kw["gguf_source"], self.path.resolve())
            self.assertTrue(kw["local_gguf"])
            dest.write_bytes(b"complete")
            kw["progress_cb"](90, 100)

        def valid(path):
            return path.is_file() and path.read_bytes() == b"complete"

        with mock.patch.object(betta, "validate_source"), mock.patch.object(converted, "valid_pack", valid), \
                mock.patch.object(provision, "_official_muse_pack", return_value=self.root / "official.basalt"), \
                mock.patch.object(provision, "_basalt_converter", return_value=self.root), \
                mock.patch.object(basalt, "convert_museglimmer_via_basalt_python", side_effect=build) as run, \
                mock.patch.object(station, "current_card", return_value=RTX_5090), \
                mock.patch("ai_station.setup.save_settings") as save, \
                mock.patch.object(conversion, "_free_gb", return_value=500), \
                mock.patch.object(station.setup, "_disk_free_gb", return_value=500):
            plan = post()["choices"][0]
            self.assertFalse(plan["present"])
            self.assertEqual(plan["engine"], "basalt")
            run.assert_not_called()
            with self.assertRaises(urllib.error.HTTPError) as error:
                post(target="../bad", disk_gb=0, download_gb=0)
            self.assertEqual(error.exception.code, 409)
            with self.assertRaises(urllib.error.HTTPError):
                post(target=plan["target"], disk_gb=0, download_gb=0)
            self.assertTrue(post(**plan)["ok"])
            station.setup._thread.join(10)
            status = station.setup.snapshot()
            self.assertEqual(status["state"], "done", status)
            self.assertTrue(status["conversion"])
            run.assert_called_once()
            save.assert_not_called()
            self.assertEqual(station.active_model_id, original_model)
            self.assertEqual(self.path.read_bytes(), self.original)
            self.assertTrue(post()["choices"][0]["present"])
            self.path.unlink()
            lib = self.cfg.scan_library()
            launch = supervisor.build_launch_spec(self.cfg, plan["target"], "cuda", RTX_5090, library=lib,
                                                  host_ram_gib=64)
            self.assertTrue(launch["ok"], launch.get("error"))
            self.assertEqual(launch["engine"], "basalt")
            self.assertEqual(Path(launch["assets"]["target_path"]).read_bytes(), b"complete")
