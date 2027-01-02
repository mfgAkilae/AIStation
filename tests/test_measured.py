from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai_station import benchmark as b, measured as m, model_pool as mp
from ai_station.config import Config


def row(**overrides):
    return dict(dict(ok=True, slots=1, context=8192, free=4000, decode=100, latency=3, parallel=None, quality=3,
                     shape={"context": 8192, "slots": 1}, patch={}), **overrides)


def verdict(passed=5, local=6):
    return dict(agent=dict(passed=passed, scored=6), tools=True, local=local, fields=8)


class MeasuredTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = Config(config_path=str(Path(tmp.name) / "station.json"))
        self.card = dict(index=1, name="GPU", vendor="nvidia", uuid="GPU-id", display_active=True)
        self.pool = SimpleNamespace(config=self.cfg, tuner=m.Store(self.cfg), reserve=512, library=None,
                                    closing=threading.Event(), routes={"demo": mp.Route("demo", ())})
        self.opt = SimpleNamespace(cancel=threading.Event(), progress="")

    def test_corrupt_storage_disables_only_measured_tuning(self):
        self.pool.tuner.save(dict(scope={}, time=1, winners={}))
        store = m.Store(self.cfg)
        self.assertFalse(store.enabled)
        self.assertTrue(store.error)
        self.assertEqual(store.results, {})

    def test_candidate_space_respects_limits_and_manual_values(self):
        variants = list(m.candidates(self.cfg, "demo", "basalt", 8, 1048576))
        self.assertEqual({p["slots"] for p in variants if "slots" in p}, {2, 4, 8})
        self.assertIn({"context_size": 1048576}, variants)
        self.assertIn({"spec_enabled": False}, variants)
        self.assertIn({"basalt_kv": "fp8"}, variants)
        self.cfg.model_settings["demo"] = dict(slots=1, context_size=16384, reasoning_budget=512, spec_enabled=False)
        variants = list(m.candidates(self.cfg, "demo", "llama_local", 4, 32768))
        self.assertFalse(any(set(p) & self.cfg.model_settings["demo"].keys() for p in variants))
        for key in ("batch", "ubatch", "offload", "kv_cache"):
            self.assertTrue(any(key in p for p in variants))
        self.cfg.model_settings["demo"]["autotune_mode"] = "custom"
        self.assertEqual(list(m.candidates(self.cfg, "demo", "llama_local", 4, 32768)), [{}])

    def test_restore_keeps_measured_kv_and_preserves_manual_choice(self):
        shape = dict(slots=2, context=16384, kv_label="q4_0/q4_0")
        self.assertEqual(m.restore(self.cfg, shape).kv_cache, "q4_0/q4_0")
        self.assertEqual(self.cfg.kv_cache, "auto")
        self.cfg.kv_cache = "q8_0/q8_0"
        self.assertEqual(m.restore(self.cfg, shape).kv_cache, "q8_0/q8_0")

    def test_only_reduce_buffers_and_gpu_residency(self):
        launch = dict(cmd=["server", "--batch-size", "2048", "--ubatch-size", "512", "--n-gpu-layers", "99"],
                      plan={}, engine="llama_local")
        m.adjust_command(launch, {"batch": 512, "ubatch": 128, "offload": 4},
                         {"local_meta": {"geometry": {"block_count": 32}}})
        self.assertEqual(launch["cmd"][2::2], ["512", "128", "28"])
        with self.assertRaises(ValueError):
            m.adjust_command(launch, {"batch": 1024}, {})
        with self.assertRaises(ValueError):
            m.adjust_command(launch, {"batch": 32}, {})

    def test_profile_selection_never_rewards_failed_trials(self):
        candidates = [row(latency=1), row(quality=4), row(slots=4, parallel=240),
                      row(context=65536), row(free=8000), row(latency=.01, ok=False)]
        for expected, profile in zip(candidates, m.GOALS):
            self.assertEqual(m.select(candidates, profile), expected)
        self.assertIsNone(m.select([row()], "Multi Agent"))
        self.assertEqual(m.goal("coding", 8192, 1, True), "Coding")
        self.assertEqual(m.goal("review", 65536, 1, False), "Long Context")
        self.assertEqual(m.goal("subagent", 100, 1, False), "Multi Agent")
        self.assertEqual(m.goal("fast", 100, 1, True), "Desktop Friendly")

    def test_challengers_must_clear_noise_and_pay_for_a_smaller_context(self):
        base = row(context=131072, latency=1, parallel=100, latency_spread=.02, parallel_spread=.02)

        def wins(profile, **changes):
            other = row(**{**dict(context=131072, latency=1, parallel=100, patch={"a": 1}), **changes})
            return m.select([base, other], profile, base) is other
        self.assertFalse(wins("Interactive", latency=.96))
        self.assertTrue(wins("Interactive", latency=.93))
        self.assertFalse(wins("Interactive", latency=.93, latency_spread=.2))
        self.assertFalse(wins("Coding", latency=.85, context=32768))
        self.assertTrue(wins("Coding", latency=.6, context=32768))
        self.assertTrue(wins("Coding", quality=4, latency=2))
        self.assertFalse(wins("Coding", quality=2, latency=.1))
        self.assertFalse(wins("Multi Agent", parallel=101))
        self.assertTrue(wins("Multi Agent", parallel=120))
        self.assertFalse(wins("Desktop Friendly", free=4900))
        self.assertTrue(wins("Desktop Friendly", free=5100))
        self.assertTrue(wins("Long Context", context=262144, latency=5))
        self.assertFalse(wins("Long Context", context=65536, latency=.1))
        base["ok"] = False
        self.assertTrue(wins("Interactive", latency=.99))

    def test_screen_takes_the_median_of_separate_prompts(self):
        prompts = []

        def probe(worker, cancel, size, number=0):
            prompts.append(number)
            # The cold request right after a load is slow and must not count.
            return dict(visible=50 if number == 99 else [1, 9, 2][number // 100], ttft=1, decode=128, outputs=100)
        slot = SimpleNamespace(worker=None, gpus=(0,))
        with patch.object(m, "probe", side_effect=probe), patch.object(b, "check", return_value=True), \
                patch.object(b, "Sensors") as sensors:
            sensors.return_value.__enter__.return_value.metrics.return_value = {"free": 1}
            result = m.screen(slot, {}, {"context": 8192, "slots": 2}, SimpleNamespace(station=None, cancel=None))
        self.assertEqual((result["latency"], result["samples"]), (3, 3))
        self.assertEqual(result["latency_spread"], round(8/3, 4))
        self.assertEqual(prompts[0], 99)
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue(result["parallel"])

    def test_interrupted_run_continues_with_finished_trials(self):
        measured, resumed = [], []

        @contextmanager
        def trial(name, device, recipe, cancel, seen=None, expected=None):
            shape = {"context": 8192, "slots": 1, "id": str(recipe)}
            fresh = expected is not None or m.digest(shape) not in (seen or ())
            resumed.append(not fresh)
            yield SimpleNamespace(worker=None) if fresh else None, dict(
                model="demo", device="gpu", build="A", desktop=True, revision=self.revision), shape

        def screen(slot, recipe, shape, opt):
            if len(measured) == stop:
                raise b.Cancelled
            measured.append(recipe)
            return row(patch=recipe, shape=shape, decode=100)
        self.pool.tuning_trial = trial
        self.revision = "a"
        options = [{}, {"batch": 512}, {"batch": 1024}]
        with patch.object(m.catalog, "get_model", return_value={}), patch.object(m, "variants", return_value=options), \
                patch.object(m, "screen", side_effect=screen), patch.object(m, "validate", return_value=verdict()), \
                patch.object(m, "probe", return_value={"inputs": 6100}):
            stop = 2
            with self.assertRaises(b.Cancelled):
                m.tune(self.pool, "demo", "gpu", self.opt)
            self.assertFalse(self.pool.tuner.results)
            stop = None
            m.tune(self.pool, "demo", "gpu", self.opt)
            self.assertEqual(measured, options)
            self.assertIn(True, resumed)
            self.assertFalse(self.pool.tuner.partial)
            # Changed settings invalidate the finished trials.
            measured.clear()
            stop = 2
            with self.assertRaises(b.Cancelled):
                m.tune(self.pool, "demo", "gpu", self.opt)
            stop, self.revision = None, "b"
            m.tune(self.pool, "demo", "gpu", self.opt)
            self.assertEqual(measured, options[:2] + options)

    def test_single_sample_results_of_older_versions_no_longer_apply(self):
        self.pool.tuner.save(dict(scope=dict(model="demo", device="gpu", build="A", revision="a", desktop=False),
                                  time=1, winners={}))
        self.assertEqual(len(m.Store(self.cfg).results), 1)
        with patch.object(m, "METHOD", m.METHOD + 1):
            store = m.Store(self.cfg)
        self.assertEqual((store.results, store.error, store.enabled), ({}, "", True))

    def test_probe_answers_as_object_and_probe_failures(self):
        names = ["a", "b", "c", "d"]
        for text in ('[1,2,3,4]', '```json\n{"d":4,"c":3,"b":2,"a":1}\n```', '[{"a":1,"b":2,"c":3,"d":4}]'):
            self.assertEqual(m.answer_fields(text, names), [1, 2, 3, 4])
        self.assertEqual(m.answer_fields("no idea", names), [])
        self.assertEqual(m.answer_fields('{"a":1}'), [])
        store = SimpleNamespace(probes=[dict(prompt="x", expected=[1, 2, 3, 4], fields=names)] * 2)
        budgets = []

        def request(worker, cancel, messages, max_tokens):
            budgets.append(max_tokens)
            if len(budgets) == 1:
                raise TimeoutError
            return {"content": "[1,2,3,4]"}
        with patch.object(m.agentbench, "run", return_value={"tasks": {"tools": {"passed": True, "seconds": 1}}}), \
                patch.object(b, "request", side_effect=request):
            result = m.validate(SimpleNamespace(worker=None, plan={"context": 131072}), store, self.opt, 15)
        self.assertEqual((result["local"], result["fields"]), (4, 8))
        self.assertEqual(budgets, [1800, 1800])

    def test_real_probe_export_format_and_strict_validation(self):
        path = self.cfg.save_path().with_suffix(".tuning-probes.json")
        path.write_text(json.dumps([dict(prompt="demo", expected=[1, 2, "three", [4]])]), encoding="utf-8")
        store = m.Store(self.cfg)
        with patch.object(m.agentbench, "run", return_value={"tasks": {"tools": {"passed": True, "seconds": 1}}}), \
                patch.object(b, "request", return_value={"content": '[true, 2, "three", [4]]'}):
            result = m.validate(SimpleNamespace(worker=None), store, self.opt)
        self.assertEqual((result["local"], result["fields"]), (3, 4))
        self.assertTrue(m.local_match("A B C", ["A", "B", "C"]))
        self.assertTrue(m.local_match("17", 17))
        self.assertFalse(m.local_match(True, 1))
        self.assertFalse(m.acceptable(row(validation=verdict()), dict(verdict(), quality=4)))
        for bad in (verdict(passed=4), verdict(local=4), dict(verdict(), tools=False)):
            self.assertFalse(m.acceptable(row(validation=bad), verdict()))
        self.assertTrue(m.acceptable(row(validation=verdict()), verdict()))

    def test_tournament_rejects_fast_regression_and_commits_atomically(self):
        @contextmanager
        def trial(name, device, recipe, cancel, seen=None, expected=None):
            yield SimpleNamespace(), dict(model="demo", device="gpu", build="A", desktop=True, revision="a"), {"context": 8192, "slots": 1}
        self.pool.tuning_trial = trial
        options = [{}, {"batch": 512}]
        with patch.object(m.catalog, "get_model", return_value={}), patch.object(m, "variants", return_value=options), \
                patch.object(m, "screen", side_effect=[row(), row(patch=options[1], latency=.5), row(),
                                                       row(patch=options[1], latency=.5)]), \
                patch.object(m, "validate", side_effect=[verdict(), verdict(3)]), \
                patch.object(m, "probe", return_value={"inputs": 6100}):
            m.tune(self.pool, "demo", "gpu", self.opt)
        store = m.Store(self.cfg)
        with patch.object(m.catalog, "get_model", return_value={}), patch.object(m, "variants", return_value=[{}]), \
                patch.object(m, "screen", return_value=row(ok=False)), patch.object(m, "validate", return_value=verdict(2)):
            with self.assertRaises(b.Inconclusive):
                m.tune(self.pool, "demo", "gpu", self.opt)
        self.assertEqual(m.Store(self.cfg).summaries(), store.summaries())
        self.assertEqual(store.summaries()[0]["winners"]["Interactive"]["patch"], {})
        self.assertNotIn("Multi Agent", store.summaries()[0]["winners"])
        store.check_updates({"demo": mp.Route("demo", (), build="B")})
        self.assertEqual(store.pending, {"demo": "gpu"})
        self.opt.cancel.set()
        with patch.object(m.catalog, "get_model", return_value={}), patch.object(m, "variants", return_value=options):
            with self.assertRaises(b.Cancelled):
                m.tune(self.pool, "demo", "gpu", self.opt)
        self.assertEqual(m.Store(self.cfg).summaries(), store.summaries())

    def test_one_lucky_or_unlucky_launch_does_not_change_a_profile(self):
        @contextmanager
        def trial(name, device, recipe, cancel, seen=None, expected=None):
            yield SimpleNamespace(worker=None), dict(model="demo", device="gpu", build="A", desktop=True, revision="a"), {"context": 8192, "slots": 1}
        self.pool.tuning_trial = trial
        fast = {"batch": 512}

        def winner(*latencies):
            launches = iter(latencies)
            with patch.object(m.catalog, "get_model", return_value={}), \
                    patch.object(m, "variants", return_value=[{}, fast]), \
                    patch.object(m, "screen", side_effect=lambda slot, recipe, shape, opt: row(
                        patch=recipe, latency=next(launches), parallel_spread=None, latency_spread=.02)), \
                    patch.object(m, "validate", return_value=verdict()), \
                    patch.object(m, "probe", return_value={"inputs": 6100}):
                m.tune(self.pool, "demo", "gpu", self.opt)
            result = m.Store(self.cfg).summaries()[0]
            return result["winners"]["Interactive"]
        # Order: unchanged, variant, unchanged again, variant again.
        self.assertEqual(winner(2, 2)["patch"], {})
        self.assertEqual(winner(3, 2, 2)["patch"], {})
        self.assertEqual(winner(3, 2, 3, 2.95)["patch"], {})
        confirmed = winner(3, 2, 2.9, 2.1)
        self.assertEqual((confirmed["patch"], confirmed["latency"], confirmed["launches"]), (fast, 2.1, 2))

    def test_replay_rechecks_gpu_build_config_capacity_and_actual_launch(self):
        launch = dict(engine="llama_local", engine_label="v1", cmd=["demo"], assets={},
                      plan={"context": 8192, "slots": 1})
        key = m.scope(self.pool, "demo", self.card, launch, self.cfg.backend)
        record = row(shape=m.effective(launch))
        self.pool.tuner.save(dict(scope=key, time=1, winners={"Coding": record}))
        self.pool.tuner = m.Store(self.cfg)

        def replay(card=None, context=7000):
            return m.replay(self.pool, "demo", self.cfg, [card or self.card], launch, "coding", context, 1)
        with patch.object(m.catalog, "get_model", return_value={"engine": "llama_local"}), \
                patch.object(mp, "prepare", return_value=launch) as prepare:
            config, result = replay()
            self.assertEqual(config.context_size, 8192)
            self.assertEqual(result["plan"]["measured_profile"], "Coding")
            self.assertEqual(self.cfg.context_size, 0)
            self.assertIsNone(replay(dict(self.card, uuid="GPU-other")))
            self.assertIsNone(replay(dict(self.card, display_active=False)))
            self.assertIsNone(replay(context=16000))
            prepare.return_value = dict(launch, plan={"slots": 2, "context": 8192})
            self.assertIsNone(replay())
            launch["engine_label"] = "v2"
            self.assertIsNone(replay())
            launch["engine_label"] = "v1"
            self.cfg.model_settings["demo"] = {"slots": 2}
            self.assertIsNone(replay())
            self.assertEqual(prepare.call_count, 2)

    def test_scope_stamps_engine_binaries_shards_sidecars_and_vulkan_flag(self):
        from ai_station.engines import basalt, q27, strata

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py = root / "python"
            py.write_bytes(b"py")

            # Basalt: stamps bin/basalt(.exe), not python in cmd[0]
            basalt_dir = root / "basalt"
            basalt_bin = basalt.binary(basalt_dir)
            basalt_bin.parent.mkdir(parents=True)
            basalt_bin.write_bytes(b"v1")
            w_main = root / "model.basalt"
            w_main.write_bytes(b"main")
            w_draft = root / "drafter.gguf"
            w_draft.write_bytes(b"draft1")
            launch = dict(
                engine="basalt",
                engine_label="Basalt 0.12.0",
                cmd=[str(py), "runner.py"],
                assets={"engine_path": str(basalt_dir), "target_path": str(w_main), "drafter_path": str(w_draft)},
                plan={"context": 8192, "slots": 1},
            )
            s1 = m.scope(self.pool, "demo", self.card, launch, "cuda")
            basalt_bin.write_bytes(b"v2-updated-binary")
            s2 = m.scope(self.pool, "demo", self.card, launch, "cuda")
            self.assertNotEqual(s1["stamp"], s2["stamp"])
            w_draft.write_bytes(b"draft2-updated")
            s3 = m.scope(self.pool, "demo", self.card, launch, "cuda")
            self.assertNotEqual(s2["weights"], s3["weights"])

            # Strata: stamps strata engine binary + ple_path even under direct I/O
            strata_dir = root / "strata"
            strata_dir.mkdir()
            strata_bin = strata_dir / strata.main_engine_exe_name()
            strata_bin.write_bytes(b"s1")
            w_ple = root / "ple.bin"
            w_ple.write_bytes(b"ple1")
            s_launch = dict(
                engine="strata",
                engine_label="Strata 0.1.101",
                cmd=[str(py), "strata_runner.py"],
                assets={
                    "engine_path": str(strata_dir),
                    "target_path": str(w_main),
                    "ple_path": str(w_ple),
                    "strata_route": "main",
                },
                plan={"context": 8192, "slots": 1, "strata_ple_io": "direct"},
            )
            st1 = m.scope(self.pool, "demo", self.card, s_launch, "hip")
            strata_bin.write_bytes(b"s2-updated")
            st2 = m.scope(self.pool, "demo", self.card, s_launch, "hip")
            self.assertNotEqual(st1["stamp"], st2["stamp"])
            w_ple.write_bytes(b"ple2-updated")
            st3 = m.scope(self.pool, "demo", self.card, s_launch, "hip")
            self.assertNotEqual(st2["weights"], st3["weights"])

            # q27: stamps q27 native library + all checkpoint shards
            q27_dir = root / "q27"
            q27_lib = q27.q27_library_path(q27_dir)
            q27_lib.parent.mkdir(parents=True)
            q27_lib.write_bytes(b"lib1")
            ckpt = root / "ckpt"
            ckpt.mkdir()
            shard1 = ckpt / "model-00001-of-00002.safetensors"
            shard2 = ckpt / "model-00002-of-00002.safetensors"
            shard1.write_bytes(b"shard1")
            shard2.write_bytes(b"shard2")
            q_launch = dict(
                engine="q27",
                engine_label="q27 0.18.1",
                cmd=[str(py), "server.py"],
                assets={"engine_path": str(q27_dir), "target_path": str(ckpt)},
                plan={"context": 8192, "slots": 1},
            )
            q1 = m.scope(self.pool, "demo", self.card, q_launch, "cuda")
            q27_lib.write_bytes(b"lib2-updated")
            q2 = m.scope(self.pool, "demo", self.card, q_launch, "cuda")
            self.assertNotEqual(q1["stamp"], q2["stamp"])
            shard2.write_bytes(b"shard2-updated")
            q3 = m.scope(self.pool, "demo", self.card, q_launch, "cuda")
            self.assertNotEqual(q2["weights"], q3["weights"])

            # vulkan_flat_vram flip invalidates revision
            self.cfg.vulkan_flat_vram = False
            rev_off = m.revision(self.pool, "demo")
            self.cfg.vulkan_flat_vram = True
            rev_on = m.revision(self.pool, "demo")
            self.assertNotEqual(rev_off, rev_on)

    def test_tableless_and_zero_byte_tuning_db_keeps_tuning_enabled(self):
        import sqlite3

        db_path = self.cfg.save_path().with_suffix(".tuning.sqlite3")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # 0-byte file after crash during first save
        db_path.write_bytes(b"")
        store = m.Store(self.cfg)
        self.assertTrue(store.enabled)
        self.assertEqual(store.error, "")
        self.assertEqual(store.results, {})

        # Valid SQLite database without the tuning table
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE other(x INTEGER)")
        store2 = m.Store(self.cfg)
        self.assertTrue(store2.enabled)
        self.assertEqual(store2.error, "")
        self.assertEqual(store2.results, {})

        # Saving afterwards works normally
        scope = dict(model="demo", device="gpu", build="A", revision="r", desktop=False)
        store2.save(dict(scope=scope, time=1, winners={}))
        reloaded = m.Store(self.cfg)
        self.assertTrue(reloaded.enabled)
        self.assertEqual(len(reloaded.results), 1)
