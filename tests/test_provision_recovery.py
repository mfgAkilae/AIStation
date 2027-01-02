"""Local setup regressions using tiny files and a silent Python stub."""

import errno
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from ai_station import config as config_mod, converted, provision, settings as settings_mod, setup as setup_mod
from ai_station.config import Config
from ai_station.engines import basalt, basalt_ista, q27, strata
from ai_station.engines.runtime_download import TargetExists
from tests.isolation import isolated_env


_GPU = dict(index=1, vendor="nvidia", name="NVIDIA GeForce RTX 3080 Ti",
            uuid="GPU-test-ampere", mem_total=12288, mem_free=11865)
_GGUF = "qwen4-strata-iq3xxs"


def _write_shard(path, names):
    header = {name: {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]}
              for i, name in enumerate(names)}
    data = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(data).to_bytes(8, "little") + data + bytes(2 * len(names)))


def _cancel_when_started(marker):
    cancelled = threading.Event()

    def cancel():
        end = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < end:
            time.sleep(0.02)
        cancelled.set()

    watcher = threading.Thread(target=cancel)
    watcher.start()
    return cancelled, watcher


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

    def test_cross_volume_copy_does_not_expose_a_partial_final_or_replace_a_racing_file(self):
        def claim_destination(staged, dest):
            self.assertFalse(dest.exists())
            self.assertEqual(staged.read_bytes(), b"stub")
            dest.write_bytes(b"custom template")
            move(staged, dest)

        move = basalt_ista.move_no_replace
        with (mock.patch.object(provision.os, "link", side_effect=OSError(errno.EXDEV, "other volume")),
              mock.patch.object(basalt_ista, "move_no_replace", side_effect=claim_destination),
              self.assertRaises(FileExistsError)):
            self.reuse()
        self.assertEqual(self.dest.read_bytes(), b"custom template")
        self.assertEqual(list(self.setup.models.iterdir()), [self.dest])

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
        paths["gguf"].parent.mkdir(parents=True, exist_ok=True)
        paths["gguf"].write_bytes(b"GGUF\x03\x00\x00\x00")
        for path in (
            paths["profile"],
            paths["pack"] / "native_experts.txt",
            *(paths["pack"] / "tokenizer" / name for name in strata.COMPILED_TOKENIZER_FILES),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        self.assertIsNone(strata.find_gguf_prep_paths(self.setup.models, build, need_mtp=True))
        paths["mtp_rt"].mkdir()
        for name in ("dense.bin", "dense.txt", "experts.txt"):
            (paths["mtp_rt"] / name).write_bytes(b"x")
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

    def test_splice_uses_only_the_pinned_bf16_shards_across_multiple_directories(self):
        sibling = self.source.parent
        managed = self.setup.models / "variant" / "bf16"
        config, index = sibling / "config.json", sibling / "model.safetensors.index.json"
        first, second = sibling / "first.safetensors", managed / "second.safetensors"
        config.write_text('{"model_type":"qwen4"}', encoding="utf-8")
        _write_shard(first, ["q"])
        _write_shard(second, ["v"])
        _write_shard(sibling / "unmodified.safetensors", ["q", "unmodified"])
        index.write_text(json.dumps({"weight_map": {
            "q": first.name, "v": second.name, "unmodified": "unmodified.safetensors",
        }}), encoding="utf-8")
        manifest = {path.name: path for path in (config, index, first, second)}
        pack = {"dir": "variant", "file": "model.basalt", "bf16_repo": "example/model", "bf16_rev": "revision",
                "bf16_files": {name: (name, path.stat().st_size, "") for name, path in manifest.items()}}
        original = {path: path.read_bytes() for path in sibling.iterdir()}

        with (mock.patch.object(basalt, "pack_spec", return_value=pack),
              mock.patch.object(basalt, "find_model_file", return_value=self.source),
              mock.patch.object(basalt, "_pack_search_dirs", return_value=[managed.parent, sibling]),
              mock.patch.object(provision, "_basalt_python", return_value=(self.root, Path(sys.executable), None)),
              mock.patch.object(basalt_ista, "splice_via_basalt_python") as splice,
              mock.patch.object(self.setup, "download") as download):
            provision._build_spliced_pack(self.setup, pack)
            download.assert_called_once_with([])
            selected = splice.call_args.kwargs["bf16_files"]
            self.assertEqual(selected, manifest)
            self.assertEqual(set(basalt_ista._index_safetensors_dir(None, selected)), {"q", "v"})
            second.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing required BF16 override file: second.safetensors"):
                provision._build_spliced_pack(self.setup, pack)
            splice.assert_called_once()
        self.assertEqual({path: path.read_bytes() for path in sibling.iterdir()}, original)

    def test_bf16_manifest_rejects_a_selected_shard_missing_an_indexed_tensor(self):
        shard, index = self.root / "weights.safetensors", self.root / "model.safetensors.index.json"
        _write_shard(shard, ["q"])
        index.write_text(json.dumps({"weight_map": {"q": shard.name, "v": shard.name}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tensor manifest does not match"):
            basalt_ista._index_safetensors_dir(None, {shard.name: shard, index.name: index})

    def test_rco_lora_passes_config_and_weights_from_different_directories(self):
        config = self.source.parent / "adapter_config.json"
        weights = self.setup.models / "variant" / "lora" / "adapter_model.safetensors"
        config.write_text('{"r": 1, "lora_alpha": 1}', encoding="utf-8")
        _write_shard(weights, ["layers.0.self_attn.k_proj.lora_A.weight"])
        manifest = {path.name: path for path in (config, weights)}
        pack = {"dir": "variant", "lora_repo": "example/model", "lora_rev": "revision",
                "lora_files": {name: (name, path.stat().st_size, "") for name, path in manifest.items()}}
        with (mock.patch.object(basalt, "pack_spec", return_value=pack),
              mock.patch.object(basalt, "find_rco_base_file", return_value=self.source),
              mock.patch.object(basalt, "_pack_search_dirs", return_value=[weights.parent.parent, config.parent]),
              mock.patch.object(self.setup, "download") as download):
            _, _, options = provision._fetch_rco_sources(self.setup, pack, [], lambda: self.source)
            download.assert_called_once_with([])
        self.assertEqual(options["lora_files"], manifest)
        tensors = basalt_ista._index_safetensors_dir(None, options["lora_files"], adapter=True)
        with self.assertRaisesRegex(ValueError, "Incomplete LoRA tensor pair"):
            basalt_ista._lora_pairs(tensors)

    def test_q27_skips_malformed_indexes_and_truncated_shards(self):
        broken = self.setup.models / "checkpoint"
        healthy = self.source.parent / "checkpoint"
        for folder in (broken, healthy):
            folder.mkdir()
            (folder / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
            (folder / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
        _write_shard(healthy / "model.safetensors", ["w"])
        good_shard = healthy / "model.safetensors"
        (broken / "model.safetensors").write_bytes(b"x")
        self.assertFalse(q27.is_checkpoint_complete(broken))
        index = broken / "model.safetensors.index.json"
        sibling_discovery = {"qwen_prefixes": [], "model_dirs": [healthy.parent]}
        with mock.patch.object(q27, "discover_sibling_assets", return_value=sibling_discovery):
            for data in ([], {"weight_map": None}, {"weight_map": ["bad"]},
                         {"weight_map": {"w": []}}, {"weight_map": {"w": "../model.safetensors"}},
                         {"weight_map": {"w": "model.safetensors"}}):
                with self.subTest(data=data):
                    index.write_text(json.dumps(data), encoding="utf-8")
                    self.assertFalse(q27.is_checkpoint_complete(broken))
                    self.assertEqual(q27.find_checkpoint_dir(broken.parent, broken.name), healthy)
            (broken / "model.safetensors").write_bytes(good_shard.read_bytes()[:-1])
            self.assertFalse(q27.is_checkpoint_complete(broken))
            (broken / "model.safetensors").write_bytes(good_shard.read_bytes())
            self.assertEqual(q27.find_checkpoint_dir(broken.parent, broken.name), broken)

    def test_incomplete_converted_folder_has_non_destructive_recovery_instructions(self):
        item = converted.profile(self.setup.models, "basalt", {
            "path": str(self.source), "id": "local:source", "name": "Demo", "quant": "Q8_0",
        })
        dest = Path(item["path"]).parent
        dest.mkdir(parents=True)
        record = dest / "profile.json"
        record.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "Move it to a backup location and retry"):
            with converted.publish(self.setup.models, item):
                self.fail("Incomplete destination was accepted")
        self.assertEqual(record.read_text(encoding="utf-8"), "keep")

    def test_ista_staging_is_reclaimed_after_child_failure_and_silent_cancel(self):
        script = self.root / "convert.py"
        marker = self.root / "started"
        out = self.setup.models / "final.basalt"
        script.write_text(
            "from pathlib import Path\nimport sys, time\n"
            "out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
            "out.with_suffix('.basalt.part').write_bytes(b'partial')\n"
            f"Path({str(marker)!r}).touch()\n"
            "if '--crash' in sys.argv:\n    sys.exit(7)\n"
            "time.sleep(30)\n", encoding="utf-8",
        )
        kwargs = {"required_sections": frozenset(), "err_prefix": "failed"}
        with self.assertRaisesRegex(RuntimeError, "exit code 7"):
            basalt_ista._run_basalt_subprocess(Path(sys.executable), script, ["--crash"], out, **kwargs)
        self.assertTrue(marker.exists())
        self.assertEqual(list(out.parent.iterdir()), [])
        marker.unlink()
        cancelled, watcher = _cancel_when_started(marker)
        try:
            with self.assertRaises(InterruptedError):
                basalt_ista._run_basalt_subprocess(
                    Path(sys.executable), script, [], out, cancel_event=cancelled, **kwargs,
                )
        finally:
            watcher.join(timeout=6)
        self.assertTrue(marker.exists())
        self.assertEqual(list(out.parent.iterdir()), [])

    def test_curated_muse_cancellation_stops_a_silent_gguf_sidecar(self):
        converter = self.root / "tools" / "convert" / "convert.py"
        converter.parent.mkdir(parents=True)
        converter.touch()
        sidecar = self.root / "sidecar.py"
        marker = self.root / "hashing"
        sidecar.write_text(
            "from pathlib import Path\nimport sys, time\n"
            "Path(sys.argv[4]).write_bytes(b'partial')\n"
            f"Path({str(marker)!r}).touch()\ntime.sleep(30)\n", encoding="utf-8",
        )
        cancelled, watcher = _cancel_when_started(marker)
        out = self.setup.models / "variant.basalt"
        try:
            with (mock.patch("ai_station.config.resource_path", return_value=sidecar),
                  self.assertRaises(InterruptedError)):
                basalt.convert_museglimmer_via_basalt_python(
                    Path(sys.executable), None, self.root, self.source.parent, None, out,
                    name="Curated", gguf_base=self.source, gguf_source=self.source.name,
                    converter_root=self.root, cancel_event=cancelled,
                )
        finally:
            watcher.join(timeout=6)
        self.assertTrue(marker.exists())
        self.assertEqual(list(out.parent.iterdir()), [])

    def test_retry_reclaims_abandoned_stage_but_preserves_active_and_foreign_paths(self):
        root = self.setup.models
        foreign = root / ".ai-station-building-foreign"
        foreign.mkdir()
        (foreign / "model.basalt.part").write_bytes(b"foreign")
        script = (
            "import os, sys\nfrom pathlib import Path\n"
            f"sys.path.insert(0, {str(Path(basalt_ista.__file__).resolve().parent)!r})\n"
            "from basalt_ista import owned_build_stage\n"
            "with owned_build_stage(Path(sys.argv[1])) as stage:\n"
            "    (stage / 'model.basalt.part').write_bytes(b'abandoned')\n"
            "    os._exit(0)\n"
        )
        subprocess.run([sys.executable, "-B", "-c", script, str(root)], check=True)
        abandoned, = (path for path in root.iterdir() if path != foreign)
        with basalt_ista.owned_build_stage(root) as active:
            self.assertFalse(abandoned.exists())
            (active / "model.basalt.part").write_bytes(b"active")
            with basalt_ista.owned_build_stage(root):
                self.assertEqual((active / "model.basalt.part").read_bytes(), b"active")
        self.assertEqual(list(root.iterdir()), [foreign])
        self.assertEqual((foreign / "model.basalt.part").read_bytes(), b"foreign")

    def test_recovery_keeps_a_stage_while_only_the_converter_child_is_alive(self):
        root = self.setup.models
        marker = self.root / "child-started"
        stop = self.root / "child-stop"
        script = self.root / "worker.py"
        script.write_text(
            "from pathlib import Path\nimport sys, time\n"
            "Path(sys.argv[1]).write_bytes(b'active')\n"
            f"Path({str(marker)!r}).touch()\n"
            "end = time.monotonic() + 10\n"
            f"while not Path({str(stop)!r}).exists() and time.monotonic() < end:\n"
            "    time.sleep(0.02)\n", encoding="utf-8",
        )
        child = None
        try:
            with basalt_ista.owned_build_stage(root) as stage:
                partial = stage / "model.basalt.part"
                child = subprocess.Popen(
                    [sys.executable, "-B", basalt_ista.__file__, "--stage-worker",
                     str(stage.parent), str(script), str(partial)],
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                end = time.monotonic() + 5
                while not marker.exists() and child.poll() is None and time.monotonic() < end:
                    time.sleep(0.02)
                self.assertTrue(marker.exists())
            with basalt_ista.owned_build_stage(root):
                self.assertEqual(partial.read_bytes(), b"active")
        finally:
            stop.touch()
            if child is not None:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        with basalt_ista.owned_build_stage(root):
            self.assertFalse(stage.parent.exists())

    def test_setup_download_rejects_corrupt_existing_and_target_exists(self):
        good = b"valid-model-chunk"
        bad = b"XXXXX-model-chunk"
        sha = hashlib.sha256(good).hexdigest()
        dest = self.setup.models / "weights.gguf"
        dest.write_bytes(bad)

        def fake_dl(_url, target, **kw):
            self.assertFalse(kw.get("reuse", True))
            self.assertFalse(target.exists())
            target.write_bytes(good)
            return target

        row = provision._Download("weights.gguf", dest, "https://example.invalid/w", len(good), sha, "test/repo")
        with mock.patch.object(provision, "download_file_resumable", side_effect=fake_dl):
            self.setup.download([row], skip_existing=True)
        self.assertEqual(dest.read_bytes(), good)
        self.assertTrue(dest.with_name("weights.gguf.old").is_file())
        self.assertEqual(provision.checksum_state(dest, sha), "ok")

        # Racing TargetExists with corrupt file must fail and mark known_bad
        race_bad = self.setup.models / "race_bad.gguf"
        part_bad = race_bad.with_name(race_bad.name + ".part")

        def race_corrupt(_url, target, **_kw):
            part_bad.write_bytes(good)
            target.write_bytes(bad)
            raise TargetExists("exists")

        row_bad = provision._Download("race_bad.gguf", race_bad, "https://example.invalid/b", len(good), sha, "test/repo")
        with mock.patch.object(provision, "download_file_resumable", side_effect=race_corrupt):
            with self.assertRaises(RuntimeError):
                self.setup.download([row_bad])
        self.assertTrue(provision.known_bad(race_bad))

        # Racing TargetExists with valid file must succeed and remove stale .part
        race_ok = self.setup.models / "race_ok.gguf"
        part_ok = race_ok.with_name(race_ok.name + ".part")

        def race_valid(_url, target, **_kw):
            part_ok.write_bytes(good)
            target.write_bytes(good)
            raise TargetExists("exists")

        row_ok = provision._Download("race_ok.gguf", race_ok, "https://example.invalid/ok", len(good), sha, "test/repo")
        with mock.patch.object(provision, "download_file_resumable", side_effect=race_valid):
            self.setup.download([row_ok])
        self.assertFalse(part_ok.exists())
        self.assertEqual(race_ok.read_bytes(), good)

    def test_download_basalt_pack_rejects_corrupt_existing_and_target_exists(self):
        good = b"valid-basalt-pack"
        bad = b"XXXXX-basalt-pack"
        sha = hashlib.sha256(good).hexdigest()
        pack = {
            "dir": "BasaltTest", "file": "test.basalt",
            "repo": "example/test", "rev": "rev1", "size": len(good), "sha256": sha,
        }
        dest = self.setup.models / "BasaltTest" / "test.basalt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(bad)

        def fake_dl(_url, target, **kw):
            self.assertFalse(kw.get("reuse", True))
            self.assertFalse(target.exists())
            target.write_bytes(good)
            return target

        with mock.patch.object(provision, "download_file_resumable", side_effect=fake_dl):
            provision._download_basalt_pack(self.setup, pack)
        self.assertEqual(dest.read_bytes(), good)
        self.assertTrue(dest.with_name("test.basalt.old").is_file())

        # Racing TargetExists with corrupt pack raises and marks known_bad
        dest.unlink()
        part = dest.with_name(dest.name + ".part")

        def race_corrupt(_url, target, **_kw):
            part.write_bytes(good)
            target.write_bytes(bad)
            raise TargetExists("exists")

        with mock.patch.object(provision, "download_file_resumable", side_effect=race_corrupt):
            with self.assertRaises(RuntimeError):
                provision._download_basalt_pack(self.setup, pack)
        self.assertTrue(provision.known_bad(dest))

        # Racing TargetExists with valid pack succeeds and cleans up .part
        dest.unlink()

        def race_valid(_url, target, **_kw):
            part.write_bytes(good)
            target.write_bytes(good)
            raise TargetExists("exists")

        with mock.patch.object(provision, "download_file_resumable", side_effect=race_valid):
            provision._download_basalt_pack(self.setup, pack)
        self.assertFalse(part.exists())

    def test_setup_manager_disk_zero_free_and_no_pre_mutation_or_failed_persist(self):
        orig_storage = str(self.root / "orig_work")
        orig_models = str(self.root / "orig_models")
        proposed_storage = str(self.root / "new_work")
        proposed_models = str(self.root / "new_models")
        cfg = Config(storage_dir=orig_storage, models_dir=orig_models, scan_dirs=[],
                     config_path=str(self.root / "cfg.json"))
        mgr = setup_mod.SetupManager(cfg)

        # _disk_free_gb returns None on OSError and 0.0 when free space is 0
        with mock.patch.object(setup_mod.shutil, "disk_usage", side_effect=OSError("offline")):
            self.assertIsNone(mgr._disk_free_gb(self.root))

        # 1. 0.0 GB free must fail disk-space check and leave config untouched
        done_calls: list[str] = []
        with (
            mock.patch.object(setup_mod.provision, "check_installation", return_value={"ready": False, "missing_gb": 5.0}),
            mock.patch.object(mgr, "_disk_free_gb", return_value=0.0),
            mock.patch.object(setup_mod, "save_settings") as save_mock,
            mock.patch.object(setup_mod.provision, "provision_model") as prov_mock,
        ):
            ok, _ = mgr.start("qwen4-basalt", "cuda", storage_dir=proposed_storage, models_dir=proposed_models,
                              on_done=done_calls.append)
            self.assertTrue(ok)
            mgr._thread.join(5)
        self.assertEqual(mgr.snapshot()["state"], "failed")
        self.assertIn("Not enough disk space", mgr.snapshot()["error"])
        self.assertEqual((cfg.storage_dir, cfg.models_dir), (orig_storage, orig_models))
        prov_mock.assert_not_called()
        save_mock.assert_not_called()
        self.assertEqual(done_calls, [])

        # 2. Failed provisioning (ready=False) must NOT mutate config, persist, or call on_done
        with (
            mock.patch.object(setup_mod.provision, "check_installation", return_value={"ready": False, "missing_gb": 1.0}),
            mock.patch.object(mgr, "_disk_free_gb", return_value=None),
            mock.patch.object(setup_mod.installer, "install_needed", return_value=False),
            mock.patch.object(setup_mod.provision, "provision_model", return_value={"ready": False, "missing_gb": 1.0}),
            mock.patch.object(setup_mod, "save_settings") as save_mock,
        ):
            ok, _ = mgr.start("qwen4-basalt", "cuda", storage_dir=proposed_storage, models_dir=proposed_models,
                              on_done=done_calls.append)
            self.assertTrue(ok)
            mgr._thread.join(5)
        self.assertEqual(mgr.snapshot()["state"], "failed")
        self.assertEqual((cfg.storage_dir, cfg.models_dir), (orig_storage, orig_models))
        save_mock.assert_not_called()
        self.assertEqual(done_calls, [])

        # 3. Cancelled provisioning must NOT mutate config, persist, or call on_done (BH-049)
        def cancel_during_provision(*_a, cancel_event=None, **_kw):
            cancel_event.set()
            return {"ready": True, "missing_gb": 0.0}

        with (
            mock.patch.object(setup_mod.provision, "check_installation", return_value={"ready": False, "missing_gb": 1.0}),
            mock.patch.object(mgr, "_disk_free_gb", return_value=100.0),
            mock.patch.object(setup_mod.installer, "install_needed", return_value=False),
            mock.patch.object(setup_mod.provision, "provision_model", side_effect=cancel_during_provision),
            mock.patch.object(setup_mod, "save_settings") as save_mock,
        ):
            ok, _ = mgr.start("qwen4-basalt", "cuda", storage_dir=proposed_storage, models_dir=proposed_models,
                              on_done=done_calls.append)
            self.assertTrue(ok)
            mgr._thread.join(5)
        self.assertEqual(mgr.snapshot()["state"], "needed")
        self.assertEqual((cfg.storage_dir, cfg.models_dir), (orig_storage, orig_models))
        save_mock.assert_not_called()
        self.assertEqual(done_calls, [])

        # 4. Successful provisioning commits storage_dir/models_dir, persists, and invokes on_done
        with (
            mock.patch.object(setup_mod.provision, "check_installation", return_value={"ready": False, "missing_gb": 1.0}),
            mock.patch.object(mgr, "_disk_free_gb", return_value=100.0),
            mock.patch.object(setup_mod.installer, "install_needed", return_value=False),
            mock.patch.object(setup_mod.provision, "provision_model", return_value={"ready": True, "missing_gb": 0.0}),
            mock.patch.object(setup_mod, "save_settings") as save_mock,
        ):
            ok, _ = mgr.start("qwen4-basalt", "cuda", storage_dir=proposed_storage, models_dir=proposed_models,
                              on_done=done_calls.append)
            self.assertTrue(ok)
            mgr._thread.join(5)
        self.assertEqual(mgr.snapshot()["state"], "done")
        self.assertEqual((cfg.storage_dir, cfg.models_dir), (proposed_storage, proposed_models))
        save_mock.assert_called_once()
        self.assertEqual(done_calls, ["qwen4-basalt"])


class ConfigAndSettingsRegressionTests(unittest.TestCase):
    def test_api_host_localhost_clears_lan_exposure(self):
        # Config(lan=True) retains 0.0.0.0 bind_host for direct construction
        self.assertEqual(Config(lan=True).bind_host, "0.0.0.0")

        cfg = Config(lan=True, api_host="0.0.0.0", scan_dirs=[])
        settings_mod.apply_settings(cfg, {"api_host": "127.0.0.1"}, persist=False)
        self.assertFalse(cfg.lan)
        self.assertEqual(cfg.api_host, "127.0.0.1")
        self.assertEqual(cfg.bind_host, "127.0.0.1")
        self.assertFalse(cfg.shared)

        # Empty api_host without lan=True normalizes to loopback
        settings_mod.apply_settings(cfg, {"api_host": "10.0.0.5"}, persist=False)
        self.assertTrue(cfg.lan)
        self.assertEqual(cfg.bind_host, "10.0.0.5")
        settings_mod.apply_settings(cfg, {"api_host": ""}, persist=False)
        self.assertEqual(cfg.api_host, "127.0.0.1")
        self.assertFalse(cfg.lan)
        self.assertEqual(cfg.bind_host, "127.0.0.1")

        # Empty api_host with explicit lan=True binds 0.0.0.0
        settings_mod.apply_settings(cfg, {"api_host": "", "lan": True}, persist=False)
        self.assertEqual(cfg.api_host, "0.0.0.0")
        self.assertTrue(cfg.lan)
        self.assertEqual(cfg.bind_host, "0.0.0.0")

        # CLI --api-host 127.0.0.1 overrides lan=True saved in config file
        with isolated_env() as root:
            p = root / "cfg.json"
            p.write_text(json.dumps({"lan": True, "api_host": "0.0.0.0"}), encoding="utf-8")
            loaded = config_mod.load_config(str(p), overrides={"api_host": "127.0.0.1"})
            self.assertFalse(loaded.lan)
            self.assertEqual(loaded.api_host, "127.0.0.1")
            self.assertEqual(loaded.bind_host, "127.0.0.1")

    def test_scan_sibling_assets_reads_portable_app_dir_config(self):
        with isolated_env() as root:
            portable_app = root / "portable_app"
            portable_app.mkdir()
            qwen_dir = root / "migrated_qwen"
            llama_dir = root / "migrated_llama"
            qwen_dir.mkdir()
            llama_dir.mkdir()
            (portable_app / config_mod.CONFIG_NAME).write_text(json.dumps({
                "migrated_qwen_prefixes": [str(qwen_dir)],
                "migrated_llama_bin_roots": [str(llama_dir)],
            }), encoding="utf-8")
            with mock.patch.object(config_mod, "app_dir", return_value=portable_app):
                found = config_mod._scan_sibling_assets()
            self.assertIn(qwen_dir.resolve(), found["qwen_prefixes"])
            self.assertIn(llama_dir.resolve(), found["llama_bin_roots"])

    def test_load_config_sanitizes_bad_fields_and_save_coerces_model_settings(self):
        with isolated_env() as root:
            cfg_path = config_mod.settings_path()
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "model": "qwen4-basalt",
                "api_port": 8005,
                "basalt_loop": "t99_beta_only",
                "idle_unload_minutes": "bad_type",
                "agents": ["t3code", "future_agent"],
                "model_settings": {
                    "qwen4-basalt": {"basalt_kv": "future_kv", "slots": 4},
                },
            }
            cfg_path.write_text(json.dumps(payload), encoding="utf-8")
            with mock.patch.object(config_mod, "app_dir", return_value=root / "empty_app"):
                loaded = config_mod.load_config()
            self.assertEqual(loaded.api_port, 8005)
            self.assertEqual(loaded.basalt_loop, "off")
            self.assertEqual(loaded.idle_unload_minutes, 0)
            self.assertEqual(loaded.agents, ["t3code"])
            self.assertEqual(loaded.for_model("qwen4-basalt").slots, 4)
            self.assertEqual(loaded.for_model("qwen4-basalt").basalt_kv, "auto")

            # Explicit --config remains strict
            with self.assertRaises(ValueError):
                config_mod.load_config(str(cfg_path))

            # save_settings coerces non-dict model_settings to {}
            bad_ms = root / "bad_ms.json"
            bad_ms.write_text(json.dumps({"model": "qwen4-basalt", "model_settings": "corrupt"}), encoding="utf-8")
            config_mod.save_settings({"slots": 2}, path=bad_ms, model_id="qwen4-basalt")
            saved = json.loads(bad_ms.read_text(encoding="utf-8"))
            self.assertEqual(saved["model_settings"], {"qwen4-basalt": {"slots": 2}})

    def test_apply_settings_preserves_concurrent_mutations_and_for_model_thread_safety(self):
        with isolated_env() as root:
            cfg = Config(
                model="a",
                config_path=str(root / "settings.json"),
                scan_dirs=[],
                model_settings={"a": {"extra_args": "--only-a", "slots": 2}, "b": {"extra_args": "--only-b", "slots": 4}},
            )
            cfg.sync_active_model("a")

            def mutate_during_save(*_a, **_kw):
                cfg.vulkan_flat_vram = True
                cfg.preset_tuning["gpu0"] = {"slots": 2}
                cfg.custom_models.append("/extra.gguf")
                cfg.model_settings["other"] = {"slots": 3}

            with mock.patch.object(settings_mod, "save_settings", side_effect=mutate_during_save):
                settings_mod.apply_settings(cfg, {"idle_unload_minutes": 15}, persist=True)
            self.assertEqual(cfg.idle_unload_minutes, 15)
            self.assertTrue(cfg.vulkan_flat_vram)
            self.assertEqual(cfg.preset_tuning, {"gpu0": {"slots": 2}})
            self.assertIn("/extra.gguf", cfg.custom_models)
            self.assertEqual(cfg.model_settings["other"], {"slots": 3})

            # Concurrent sync_active_model + for_model never leaks settings across models
            errors: list[str] = []
            stop = threading.Event()

            def flipper():
                for i in range(150):
                    cfg.sync_active_model("a" if i % 2 == 0 else "b")
                stop.set()

            def reader():
                while not stop.is_set():
                    ca = cfg.for_model("a")
                    cb = cfg.for_model("b")
                    if ca.extra_args != "--only-a" or ca.slots != 2:
                        errors.append(f"a leaked: {ca.extra_args!r}, {ca.slots}")
                        return
                    if cb.extra_args != "--only-b" or cb.slots != 4:
                        errors.append(f"b leaked: {cb.extra_args!r}, {cb.slots}")
                        return

            t1 = threading.Thread(target=flipper)
            t2 = threading.Thread(target=reader)
            t1.start()
            t2.start()
            t1.join(5)
            t2.join(5)
            self.assertEqual(errors, [])

    def test_windows_addresses_sets_utf8_encoding(self):
        done = subprocess.CompletedProcess([], 0, stdout='[{"address":"192.168.1.5","name":"Ethernet"}]', stderr="")
        with mock.patch.object(settings_mod.subprocess, "run", return_value=done) as run:
            rows = settings_mod._windows_addresses()
        self.assertEqual(rows, [{"address": "192.168.1.5", "name": "Ethernet"}])
        self.assertEqual(run.call_args.kwargs.get("encoding"), "utf-8")
        self.assertEqual(run.call_args.kwargs.get("errors"), "replace")
        self.assertIn("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);", run.call_args.args[0][-1])

    def test_apply_settings_active_model_mirror_no_leak_reset_and_switch(self):
        # (a) live.model != active_model_id: updating active_model_id must not leak onto live.model
        cfg_a = Config(model="a", scan_dirs=[])
        settings_mod.apply_settings(cfg_a, {"slots": 4, "extra_args": "--only-b"}, active_model_id="b", persist=False)
        self.assertEqual(cfg_a.model, "b")
        self.assertEqual((cfg_a.slots, cfg_a.extra_args), (4, "--only-b"))
        self.assertEqual((cfg_a.for_model("a").slots, cfg_a.for_model("a").extra_args), (1, ""))
        self.assertEqual((cfg_a.for_model("b").slots, cfg_a.for_model("b").extra_args), (4, "--only-b"))

        # (b) reset_model=True on live.model when active_model_id differs clears live.for_model(live.model)
        cfg_b = Config(model="a", scan_dirs=[], model_settings={"a": {"slots": 4, "extra_args": "--a"}})
        cfg_b.sync_active_model("a")
        settings_mod.apply_settings(cfg_b, {}, model_id="a", active_model_id="b", reset_model=True, persist=False)
        self.assertNotIn("a", cfg_b.model_settings)
        self.assertEqual((cfg_b.slots, cfg_b.extra_args), (1, ""))
        self.assertEqual((cfg_b.for_model("a").slots, cfg_b.for_model("a").extra_args), (1, ""))

        # Clearing the last override back to default on live.model when active_model_id differs also clears mirror
        cfg_b2 = Config(model="a", scan_dirs=[], model_settings={"a": {"slots": 4}})
        cfg_b2.sync_active_model("a")
        settings_mod.apply_settings(cfg_b2, {"slots": 1}, model_id="a", active_model_id="b", persist=False)
        self.assertEqual(cfg_b2.slots, 1)
        self.assertEqual(cfg_b2.for_model("a").slots, 1)

        # (c) global model switch while targeting another model updates live's active mirror cleanly
        cfg_c = Config(
            model="a", scan_dirs=[],
            model_settings={"a": {"slots": 2, "extra_args": "--a"}, "b": {"slots": 3, "extra_args": "--b"}},
        )
        cfg_c.sync_active_model("a")
        settings_mod.apply_settings(cfg_c, {"model": "b", "slots": 5}, model_id="c", persist=False)
        self.assertEqual(cfg_c.model, "b")
        self.assertEqual((cfg_c.slots, cfg_c.extra_args), (3, "--b"))
        self.assertEqual(cfg_c.for_model("c").slots, 5)
        self.assertEqual((cfg_c.for_model("a").slots, cfg_c.for_model("a").extra_args), (2, "--a"))

        # Switching to a model with clean defaults while targeting another model must not carry over old mirror
        cfg_c2 = Config(model="a", scan_dirs=[], model_settings={"a": {"slots": 2, "extra_args": "--a"}})
        cfg_c2.sync_active_model("a")
        settings_mod.apply_settings(cfg_c2, {"model": "b", "slots": 5}, model_id="c", persist=False)
        self.assertEqual(cfg_c2.model, "b")
        self.assertEqual((cfg_c2.slots, cfg_c2.extra_args), (1, ""))
        self.assertEqual((cfg_c2.for_model("b").slots, cfg_c2.for_model("b").extra_args), (1, ""))
        self.assertEqual(cfg_c2.for_model("c").slots, 5)

        # Modelless Config global fallback still updates top-level attributes cleanly
        cfg_none = Config(model="", scan_dirs=[])
        res = settings_mod.apply_settings(cfg_none, {"slots": 3}, persist=False)
        self.assertEqual(res["changed_model"], ["slots"])
        self.assertEqual(cfg_none.slots, 3)

    def test_load_config_invalid_lan_model_and_api_host_lan_symmetry(self):
        with isolated_env() as root:
            cfg_path = config_mod.settings_path()
            cfg_path.parent.mkdir(parents=True, exist_ok=True)

            # Invalid "lan": "false" in non-strict load must stay loopback (never bind 0.0.0.0)
            cfg_path.write_text(json.dumps({"lan": "false"}), encoding="utf-8")
            with mock.patch.object(config_mod, "app_dir", return_value=root / "empty_app"):
                loaded = config_mod.load_config()
            self.assertFalse(loaded.lan)
            self.assertEqual(loaded.api_host, "127.0.0.1")
            self.assertEqual(loaded.bind_host, "127.0.0.1")
            self.assertFalse(loaded.shared)

            # Invalid "model": 123 in non-strict load must keep model_explicit=False and skip bogus model_settings
            cfg_path.write_text(json.dumps({"model": 123, "slots": 4}), encoding="utf-8")
            with mock.patch.object(config_mod, "app_dir", return_value=root / "empty_app"):
                loaded_m = config_mod.load_config()
            self.assertEqual(loaded_m.model, "")
            self.assertFalse(loaded_m.model_explicit)
            self.assertNotIn("123", loaded_m.model_settings)

            # Explicit non-loopback api_host + lan=False normalizes symmetrically across file, CLI overrides, and apply_settings
            explicit = root / "asym.json"
            explicit.write_text(json.dumps({"api_host": "192.168.1.50", "lan": False}), encoding="utf-8")
            loaded_asym = config_mod.load_config(str(explicit))
            self.assertEqual(loaded_asym.api_host, "192.168.1.50")
            self.assertTrue(loaded_asym.lan)
            self.assertEqual(loaded_asym.bind_host, "192.168.1.50")
            self.assertTrue(loaded_asym.shared)

            loaded_ovr = config_mod.load_config(str(explicit), overrides={"api_host": "192.168.1.60", "lan": False})
            self.assertEqual(loaded_ovr.api_host, "192.168.1.60")
            self.assertTrue(loaded_ovr.lan)
            self.assertEqual(loaded_ovr.bind_host, "192.168.1.60")

            loaded_local = config_mod.load_config(str(explicit), overrides={"api_host": "127.0.0.1", "lan": True})
            self.assertEqual(loaded_local.api_host, "127.0.0.1")
            self.assertFalse(loaded_local.lan)
            self.assertEqual(loaded_local.bind_host, "127.0.0.1")

            cfg_set = Config(scan_dirs=[])
            settings_mod.apply_settings(cfg_set, {"api_host": "192.168.1.50", "lan": False}, persist=False)
            self.assertEqual(cfg_set.api_host, "192.168.1.50")
            self.assertTrue(cfg_set.lan)
            self.assertTrue(cfg_set.shared)
            # Turning LAN off via lan=False alone still resets api_host back to loopback
            settings_mod.apply_settings(cfg_set, {"lan": False}, persist=False)
            self.assertEqual(cfg_set.api_host, "127.0.0.1")
            self.assertFalse(cfg_set.lan)
            self.assertFalse(cfg_set.shared)

    def test_setup_manager_start_uses_config_lock_for_deepcopy_and_commit(self):
        with isolated_env() as root:
            cfg = Config(
                model="a",
                storage_dir=str(root / "orig_work"),
                models_dir=str(root / "orig_models"),
                scan_dirs=[],
                config_path=str(root / "cfg.json"),
                model_settings={"a": {"slots": 2}, "b": {"slots": 4}},
            )
            mgr = setup_mod.SetupManager(cfg)
            lock_events: list[str] = []

            class SpyLock:
                def __enter__(self):
                    lock_events.append("enter")
                    config_mod._CONFIG_LOCK.acquire()
                    return self

                def __exit__(self, *exc):
                    lock_events.append("exit")
                    config_mod._CONFIG_LOCK.release()
                    return False

            real_deepcopy = setup_mod.copy.deepcopy
            deepcopy_under_lock: list[bool] = []

            def spy_deepcopy(obj, *args, **kwargs):
                deepcopy_under_lock.append(lock_events.count("enter") > lock_events.count("exit"))
                return real_deepcopy(obj, *args, **kwargs)

            new_storage = str(root / "new_work")
            new_models = str(root / "new_models")
            with (
                mock.patch.object(setup_mod, "_CONFIG_LOCK", SpyLock()),
                mock.patch.object(setup_mod.copy, "deepcopy", side_effect=spy_deepcopy),
                mock.patch.object(setup_mod.provision, "check_installation", return_value={"ready": False, "missing_gb": 1.0}),
                mock.patch.object(mgr, "_disk_free_gb", return_value=100.0),
                mock.patch.object(setup_mod.installer, "install_needed", return_value=False),
                mock.patch.object(setup_mod.provision, "provision_model", return_value={"ready": True, "missing_gb": 0.0}),
                mock.patch.object(setup_mod, "save_settings"),
            ):
                ok, _ = mgr.start("qwen4-basalt", "cuda", storage_dir=new_storage, models_dir=new_models)
                self.assertTrue(ok)
                mgr._thread.join(5)

            self.assertEqual(deepcopy_under_lock, [True])
            # At least two balanced lock acquisitions: one for deepcopy in start(), one for committing storage/models in worker()
            self.assertGreaterEqual(lock_events.count("enter"), 2)
            self.assertEqual(lock_events.count("enter"), lock_events.count("exit"))
            self.assertEqual((cfg.storage_dir, cfg.models_dir), (new_storage, new_models))
