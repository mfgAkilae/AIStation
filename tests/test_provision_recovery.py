"""Local setup regressions using tiny files and a silent Python stub."""

import errno
from pathlib import Path
import sys
import unittest
from unittest import mock

from ai_station import provision
from ai_station.config import Config
from ai_station.engines import strata
from tests.isolation import isolated_env


_GPU = dict(index=1, vendor="nvidia", name="NVIDIA GeForce RTX 3080 Ti",
            uuid="GPU-test-ampere", mem_total=12288, mem_free=11865)
_GGUF = "qwen4-strata-iq3xxs"


class ProvisionRecoveryTests(unittest.TestCase):
    def setUp(self):
        env = isolated_env()
        self.root = env.__enter__()
        self.addCleanup(env.__exit__, None, None, None)
        self.cfg = Config(model=_GGUF, scan_dirs=[], models_dir=str(self.root / "models"),
                          storage_dir=str(self.root / "work"), slots=2, spec_enabled=True,
                          strata_drafting="dflash2", vision=False)
        self.setup = provision._Setup(self.cfg, _GGUF, {"family": "qwen4"}, card=_GPU, host_ram_gib=64.0)
        self.source = self.root / "sibling" / "chat_template.jinja"
        self.source.parent.mkdir()
        self.source.write_bytes(b"stub")
        self.setup.models.mkdir()
        self.dest = self.setup.models / self.source.name

    def reuse(self):
        files = {self.source.name: (self.source.name, 4, "")}
        return provision._shard_downloads(self.setup, files, self.setup.models,
                                          lambda *_: self.source, "test", "rev")

    def test_existing_template_survives_link_collision_and_cross_volume_copy(self):
        self.dest.write_bytes(b"custom template")
        with self.assertRaises(FileExistsError):
            self.reuse()
        with (mock.patch.object(provision.os, "link", side_effect=OSError(errno.EXDEV, "other volume")),
              self.assertRaises(FileExistsError)):
            self.reuse()
        self.assertEqual(self.dest.read_bytes(), b"custom template")
        self.assertEqual(self.source.read_bytes(), b"stub")

    def test_cancelled_copy_cleans_up_only_its_partial_file_and_allows_retry(self):
        with mock.patch.object(provision.os, "link", side_effect=OSError(errno.EXDEV, "other volume")):
            with (mock.patch.object(self.setup, "cancelled", side_effect=[False, True]),
                  self.assertRaises(provision.DownloadCancelled)):
                self.reuse()
            self.assertFalse(self.dest.exists())
            self.assertEqual(self.reuse(), [])
        self.assertEqual(self.dest.read_bytes(), b"stub")
        self.assertFalse(self.dest.samefile(self.source))

    def test_prep_probe_preserves_existing_file_and_leaves_no_temporary_file(self):
        sentinel = self.setup.models / ".ai-station-write-test"
        sentinel.write_bytes(b"keep")
        self.assertEqual(strata._writable_prep_base(self.setup.models), self.setup.models)
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.assertEqual(list(self.setup.models.iterdir()), [sentinel])

    def test_main_prep_and_tokenizer_write_under_owned_models_only(self):
        raw = self.source.parent / "tokenizer"
        build = strata.BUILDS["qwen4-strata-compact"]
        with (mock.patch.object(strata, "find_model_file", return_value=self.source),
              mock.patch.object(strata, "find_raw_tokenizer_dir", return_value=raw),
              mock.patch.object(strata, "ensure_main_tier_prepared", return_value={"ok": True}) as prepare):
            provision._prepare_strata_main(self.setup, self.root, build, "q8", None, "off")
        self.assertEqual(prepare.call_args.kwargs["out_base"], self.setup.models / strata.MODEL_DIR)
        self.assertTrue(strata._launch_tokenizer_dir(self.cfg, raw).is_relative_to(self.setup.models.resolve()))
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_multi_slot_fallback_prepares_mtp_with_and_without_plan(self):
        plan = strata.plan_strata(self.cfg, _GGUF, _GPU, host_ram_gib=64.0)
        self.assertEqual(plan["strata_drafting"], "mtp")
        pkg = strata.select_engine_package(_GPU)
        runtime = (self.root, self.root, self.root, pkg)
        for selected in (None, plan):
            self.setup.plan = selected
            with (self.subTest(planned=bool(selected)),
                  mock.patch.object(strata, "resolve_runtime", return_value=runtime),
                  mock.patch.object(strata, "find_gguf_file", return_value=self.source),
                  mock.patch.object(self.setup, "download") as download,
                  mock.patch.object(strata, "ensure_gguf_prepared") as prepare):
                provision._fetch_strata(self.setup)
                download.assert_called_once_with([])
                self.assertTrue(prepare.call_args.kwargs["prepare_mtp"])

    def test_fallback_pack_is_rediscovered_only_when_complete(self):
        build = strata.BUILDS[_GGUF]
        base = strata.data_dir() / "strata-packs" / strata.MODEL_DIR
        preferred = self.setup.models / strata.MODEL_DIR
        preferred.write_bytes(b"occupied")
        self.assertEqual(strata._writable_prep_base(preferred), base)
        paths = strata.gguf_prep_paths(base, build)
        for path in (paths["gguf"], paths["profile"], paths["pack"] / "native_experts.txt",
                     paths["pack"] / "tokenizer" / "vocab.json"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertIsNone(strata.find_gguf_prep_paths(self.setup.models, build, need_mtp=True))
        paths["mtp_rt"].mkdir()
        (paths["mtp_rt"] / "dense.bin").touch()
        assets = provision._Assets(self.setup.work)
        found, tokenizer = provision._add_strata_gguf_prep(assets, self.setup, build, True)
        self.assertEqual(found, paths)
        self.assertEqual(tokenizer, paths["pack"] / "tokenizer")
        self.assertTrue(assets.files[0]["present"])
        runtime = (self.root, self.root, self.root, strata.select_engine_package(_GPU))
        with (mock.patch.object(strata, "resolve_runtime", return_value=runtime),
              mock.patch.object(strata, "find_gguf_file", return_value=self.source),
              mock.patch.object(self.setup, "download") as download,
              mock.patch.object(strata, "ensure_gguf_prepared") as prepare):
            provision._fetch_strata(self.setup)
            download.assert_called_once_with([])
            prepare.assert_not_called()
        self.assertEqual(preferred.read_bytes(), b"occupied")

    def test_minimum_automatic_context_must_fit_vram_after_reserve(self):
        cfg = Config(strata_vram_reserve_mib=2048)
        plan = strata.plan_strata(cfg, "qwen4-strata-compact", dict(_GPU, mem_free=6144), host_ram_gib=64)
        self.assertFalse(plan["ok"])
        self.assertIn("trunk + KV", plan["error"])

    def test_silent_control_helper_stops_on_cancellation(self):
        marker = self.root / "started"
        code = "import time, pathlib; pathlib.Path('started').touch(); time.sleep(30)"
        with (mock.patch.object(strata, "control_python", return_value=Path(sys.executable)),
              self.assertRaises(provision.DownloadCancelled)):
            strata._run_control_script(self.root, code, [], timeout=8, cancelled=marker.exists)
        self.assertTrue(marker.exists())
