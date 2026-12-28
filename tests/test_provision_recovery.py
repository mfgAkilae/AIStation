"""Local setup regressions using tiny files and a silent Python stub."""

import errno
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from ai_station import converted, provision
from ai_station.config import Config
from ai_station.engines import basalt, basalt_ista, q27, strata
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
