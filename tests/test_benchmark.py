from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from ai_station import app, benchmark as b
from ai_station.config import Config
from tests.isolation import isolate, isolated_env


def sample(**changes):
    return dict(dict(model="small", engine="llama/cuda", build="b2", suite=1, config="x",
                     context=8192, slots=1, gpu="gpu", size=4096, decode=100, ttft=1, time=10,
                     checks=dict(stream=True, answer=True, multi_turn=True, json=True, tools=True, no_loop=True)),
                **changes)


class Benchmarks(unittest.TestCase):
    def setUp(self):
        isolate(self)

    def test_optimizer_reports_failed_stage_and_retry_batch(self):
        from ai_station.model_pool import PoolConflictError

        pool = SimpleNamespace(automatic=True, changed=threading.Condition(),
                               routes={"small": SimpleNamespace(model="small")}, live={}, starting=None,
                               library=None, closing=threading.Event())
        station = SimpleNamespace(desktop_pool=SimpleNamespace(pool=pool), current_card=lambda: None,
                                  config=Config())

        def busy(*args, **kwargs):
            raise PoolConflictError("model_loading", "private path")

        pool.lease = busy
        optimizer = b.Optimizer(station)
        with patch.object(b.threading, "Thread") as thread:
            optimizer.start(["small", "small"], False, True)
            thread.call_args.kwargs["target"](*thread.call_args.kwargs["args"])
        with patch.object(b, "history", return_value=[]), patch.object(
                b.catalog, "get_model", return_value=dict(title="Small", engine="llama_local", quant_badge="Q4")):
            data = optimizer.snapshot()
        self.assertEqual(data["batch"], ["small"])
        self.assertEqual(data["suite"], "quality")
        self.assertEqual(data["finished"], 1)
        self.assertFalse(data["running"])
        self.assertEqual(data["catalog"]["small"], dict(title="Small", engine="llama.cpp", quant="Q4", live=False))
        self.assertEqual(data["issues"][0]["stage"], "Load")
        self.assertIn("GPU busy", data["issues"][0]["message"])
        self.assertNotIn("private path", str(data))
        self.assertTrue(optimizer.path.is_relative_to(tempfile.gettempdir()))

    def test_benchmark_errors_are_actionable_and_redacted(self):
        for exc, hint in [(RuntimeError("Plan needs 7288 MiB VRAM"), "VRAM"),
                          (RuntimeError("context too short"), "Context"),
                          (TimeoutError(), "timed out"),
                          (RuntimeError("Server exited with code 1: private path"), "station.log"),
                          (RuntimeError("private path"), "Worker unavailable")]:
            with self.subTest(hint=hint):
                self.assertIn(hint, b.issue_message(exc))
                self.assertNotIn("private path", b.issue_message(exc))

    def test_scoped_history_and_regressions(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bench.db"
            self.assertEqual(b.history(path), [])
            old = sample(build="b1", decode=130)
            b.save(path, old)
            b.save(path, sample(gpu="other", build="b3"))
            b.save(path, sample(config="new", build="b4"))
            rows = b.history(path)
            self.assertEqual(b.changes(sample(), rows)["alerts"], ["decode"])
            self.assertEqual(b.changes(sample(size=32768), rows), {})
            self.assertEqual(b.changes(sample(), rows)["from"], "b1")

    def test_history_keeps_every_model_and_rare_suite_results(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bench.db"
            b.save(path, sample(model="helper", agent={"tasks": {}}))
            for i in range(300):
                b.save(path, sample(model=f"m{i % 5}", time=i))
            for i in range(6):
                b.save(path, sample(model="helper", build=f"b{i}"))
            rows = b.history(path)
            self.assertEqual({r["model"] for r in rows}, {"helper", *(f"m{i}" for i in range(5))})
            self.assertEqual(sum(r["model"] == "m0" for r in rows), 2)
            self.assertEqual([r["build"] for r in rows if r["model"] == "helper"], ["b5", "b4", "b3", "b2"])
            self.assertTrue(any(r.get("agent") for r in rows))
            rows.clear()
            self.assertTrue(b.history(path))

    def test_run_outcome_survives_restart_and_background_checks(self):
        with tempfile.TemporaryDirectory() as root:
            pool = SimpleNamespace(automatic=True, changed=threading.Condition(), live={}, starting=None, library=None,
                                   routes={n: SimpleNamespace(model=n) for n in ("a", "b")}, closing=threading.Event())
            pool.lease = lambda *a, **k: (_ for _ in ()).throw(RuntimeError(r"C:\private\engine crashed"))
            station = SimpleNamespace(desktop_pool=SimpleNamespace(pool=pool), current_card=lambda: None,
                                      config=Config(config_path=str(Path(root) / "station.json")))

            def run(opt, *args, **kwargs):
                with patch.object(b.threading, "Thread") as thread:
                    opt.start(*args, **kwargs)
                    return lambda: thread.call_args.kwargs["target"](*thread.call_args.kwargs["args"])

            with patch.object(b.catalog, "get_model", return_value={}):
                optimizer = b.Optimizer(station)
                with self.assertLogs(b.LOG, "WARNING") as logs:
                    run(optimizer, ["a", "b"], True)()
                self.assertIn("private", logs.output[0])
                data = b.Optimizer(station).snapshot()
                self.assertEqual((data["batch"], data["finished"], data["suite"]), (["a", "b"], 2, "full"))
                self.assertEqual([i["model"] for i in data["issues"]], ["a", "b"])
                self.assertIn("completed", data["progress"])
                self.assertNotIn("private", str(data))
                with self.assertLogs(b.LOG, "WARNING"):
                    run(optimizer, ["b"], False, agent=True, idle=True)()
                self.assertEqual(optimizer.snapshot()["batch"], ["a", "b"])
                # The process ended while a batch was active.
                run(optimizer, ["a", "b"], False)
                data = b.Optimizer(station).snapshot()
                self.assertIn("interrupted", data["progress"])
                self.assertEqual([i["stage"] for i in data["issues"]], ["Not run", "Not run"])

    def test_tuning_reloads_the_model_it_unloaded(self):
        calls = []
        pool = SimpleNamespace(closing=threading.Event())

        @contextmanager
        def lease(name, **options):
            calls.append((name, options))
            yield
        pool.lease = lease
        optimizer = b.Optimizer(SimpleNamespace())
        optimizer.user_cancelled = False
        resident = SimpleNamespace(gpus=(0,), goal=("coding", 9000))
        optimizer.reload(pool, "a", None)
        self.assertFalse(calls)
        optimizer.reload(pool, "a", resident)
        self.assertEqual(calls[0][1]["preferred_gpus"], (0,))
        self.assertEqual((calls[0][1]["role"], calls[0][1]["demand_context"]), ("coding", 9000))
        # A request interrupted the run and needs the GPU itself.
        optimizer.cancel.set()
        optimizer.reload(pool, "a", resident)
        self.assertEqual(len(calls), 1)

    def test_latest_valid_measurement_per_slot_count(self):
        multi = sample(slots=2, parallel_tps=220)
        rows = [sample(checks={}), sample(decode=200), multi]
        self.assertIs(b.best(rows, "gpu", ["small"]), multi)
        self.assertIsNone(b.best(rows, "other", ["small"]))
        self.assertIsNone(b.best(rows, "gpu", []))
        multi["checks"]["tools"] = False
        self.assertIsNone(b.best(rows, "gpu", ["small"], True))

    def test_stream_and_cancel(self):
        worker = SimpleNamespace(config=Config(), api_model_id="test", plan={})
        stop = threading.Event()
        with patch.object(b.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.__iter__.return_value = [
                b'data: {"choices":[{"delta":{"reasoning":"wait"}}]}',
                b'data: {"choices":[{"delta":{"content":"ORBIT"}}]}',
                b'data: {"usage":{"prompt_tokens":12,"completion_tokens":4}}',
                b'data: [DONE]']
            row = b.request(worker, stop, [], stream=True)
            self.assertTrue(row["answer"] and row["stream"])
            self.assertEqual(row["inputs"], 12)
            self.assertNotIn("ORBIT", json.dumps(row))
            stop.set()
            with self.assertRaises(b.Cancelled):
                b.request(worker, stop, [])
        self.assertTrue(b.repeated("I should consider this. " * 8))

    def test_stream_budget_respects_context_and_reasoning(self):
        for ctx, mode, limit in [(16384, "on", 1536), (4096, "auto", 384), (16384, "off", 384)]:
            worker = SimpleNamespace(config=Config(reasoning_mode=mode), plan={"context": ctx})
            with self.subTest(ctx=ctx, mode=mode), patch.object(b, "request") as request, \
                    patch.object(b, "check", return_value=True), patch.object(b, "Sensors") as sensors:
                sensors.metrics.return_value = {}
                request.side_effect = lambda *a, limit=limit, **k: dict(outputs=limit, stream=None, answer=None, no_loop=None,
                                                          ttft=0.1, cached=0)
                row = b.measure(worker, threading.Event(), 4096, False, sensors)
                self.assertEqual([c.kwargs["max_tokens"] for c in request.call_args_list], [limit, limit])
                self.assertEqual(row["stream_limit"], limit)
                self.assertIn(str(limit), row["check_notes"]["stream"])
        self.assertEqual(b.changes(sample(stream_limit=1536), [sample(build="b1")]), {})

    def test_reasoning_exhausting_stream_limit_is_not_a_failed_check(self):
        worker = SimpleNamespace(config=Config(), api_model_id="test", plan={})
        with patch.object(b.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.__iter__.return_value = [
                b'data: {"choices":[{"delta":{"reasoning_content":"wait"},"finish_reason":"length"}]}',
                b'data: [DONE]']
            row = b.request(worker, threading.Event(), [], stream=True)
            self.assertIsNone(row["stream"])
            self.assertIsNone(row["answer"])
            self.assertNotIn("wait", json.dumps(row))

    def test_answer_grading_requires_an_unambiguous_result(self):
        cases = {
            "reasoning": (
                ["dcab", "**DCAB**\n\n- Position 1: D\n- Position 2: C\n- Position 3: A\n- Position 4: B",
                 "Final answer: D → C → A → B.", "The correct order is D, C, A, B", "~~~\nDCAB\n~~~"],
                ["DCBA", "XDCAB", "Not DCAB", "DCAB is wrong", "DCAB\nAnswer: ACDB", "DCAB or ABCD"]),
            "coding": (
                ["[0,15,12]", "\x60\x60\x60json\n[0, 15, 12]\n\x60\x60\x60", "Output: [\n0,\n15,\n12\n]"],
                ["[false,15,12]", "[0.0,15,12]", "[0,15,12,1]", "Not [0,15,12]", "[0,15,12]\n[1,2,3]"]),
            "multi_turn": (
                ["7319", "The number is **7319**.", "Answer: \x607319\x60"],
                ["73190", "17319", "Not 7319", "7319\nAnswer: 8122", "7319.0"]),
            "json": (
                ['{ "ok" : true }'],
                ['{"ok":1}', '{"ok":false,"ok":true}', '{"ok":true,"other":2}', '~~~json\n{"ok":true}\n~~~']),
        }
        for name, (valid, invalid) in cases.items():
            for value in valid + invalid + ["", None]:
                with self.subTest(name=name, value=value):
                    with patch.object(b, "request", return_value={"content": value, "reasoning_content": valid[0]}):
                        self.assertEqual(b.check(None, None, name), value in valid)

    def test_tool_requires_one_call_with_exact_typed_arguments(self):
        def call(args, name="lookup"):
            return {"type": "function", "function": {"name": name, "arguments": args}}

        good = call('{"id":17}')
        for calls in ([good], [call({"id": 17})]):
            self.assertTrue(b.benchmark_checks.correct("tools", {"tool_calls": calls}))
        for calls in ([], [good, good], [call('{"id":17.0}')], [call('{"id":1,"id":17}')],
                      [call({"id": "17"})], [call({"id": 17}, "remove")], [call("{")], [None]):
            self.assertFalse(b.benchmark_checks.correct("tools", {"tool_calls": calls}))

    def test_stream_key_and_loop_are_independent(self):
        for text in ("ORBIT", "**Orbit**\n1 2 3", "The key is ORBIT. 1 2"):
            self.assertTrue(b.benchmark_checks.recalled(text), text)
        for text in ("ORBITAL", "deorbit", "The key is not ORBIT", "ORBIT is wrong", "KEY: OTHER\nORBIT"):
            self.assertFalse(b.benchmark_checks.recalled(text), text)
        self.assertIsNone(b.loop_check("", "thinking", True))
        self.assertIsNone(b.loop_check("ORBIT", "", False))
        self.assertFalse(b.loop_check("", "wait " * 20, True))
        self.assertFalse(b.loop_check("ORBIT " + "again " * 20, "", True))
        self.assertTrue(b.loop_check("ORBIT", "wait " * 20, True))
        self.assertTrue(b.loop_check(" ".join(map(str, range(1, 201))), "", True))

    def test_incomplete_probe_is_unscored_and_does_not_store_response(self):
        worker = SimpleNamespace(config=Config(), api_model_id="test", plan={})
        stop = threading.Event()
        with patch.object(b.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b'{"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}'
            with self.assertRaises(b.Inconclusive):
                b.check(worker, stop, "reasoning")
            response.__iter__.return_value = [b'data: {"choices":[{"delta":{"content":"ORBIT"}}]}']
            row = b.request(worker, stop, [], stream=True)
            self.assertFalse(row["stream"])
            self.assertIsNone(row["answer"])
            self.assertIsNone(row["no_loop"])
        with patch.object(b, "request", return_value=row), patch.object(b, "check", side_effect=OSError("private")), \
                patch.object(b, "Sensors") as mocked:
            mocked.metrics.return_value = {}
            result = b.measure(worker, stop, 4096, False, mocked)
        self.assertIsNone(result["checks"]["reasoning"])
        self.assertNotIn("private", json.dumps(result))

    def test_legacy_failures_are_neutral_without_rewriting_history(self):
        from ai_station import routing
        old = sample(checks={"reasoning": False, "tools": False, "stream": True},
                     comparison={"alerts": ["reasoning", "ttft"]})
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "old.db"
            b.save(path, old)
            before = path.read_bytes()
            row = b.history(path)[0]
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(row["checks"], {"reasoning": None, "tools": None, "stream": True})
            self.assertEqual(row["comparison"]["alerts"], ["ttft"])
            task = routing.workload({"model": "station/reasoning"})
            self.assertEqual(routing.cost(task, {}, row, 0, 1, 0),
                             routing.cost(task, {}, sample(checks={}), 0, 1, 0))
            b.save(path, dict(old, grading=b.GRADING))
            self.assertIs(b.history(path)[0]["checks"]["reasoning"], False)
        base = sample(build="old", grading=b.GRADING)
        for value, expected in ((None, []), (False, ["tools"])):
            current = sample(grading=b.GRADING, checks={"tools": value})
            self.assertEqual(b.changes(current, [base])["alerts"], expected)
            self.assertEqual(b.changes(current, [sample(build="old")])["alerts"], [])

    def test_extended_quality_suite_scoring_and_history(self):
        from ai_station import quality, routing
        messages = []
        for group, key, _, answer in quality.CASES:
            if group == "tools":
                name, args = answer
                messages.append({"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]})
            else:
                messages.append({"content": json.dumps(answer)})
        with patch.object(b, "request", side_effect=messages) as send:
            results = quality.run(None, threading.Event())
            self.assertEqual(send.call_count, 12)
        row = sample(quality=results)
        for group in ("coding", "reasoning", "json", "tools"):
            self.assertEqual(quality.score(row, group), 1)
        self.assertTrue(quality.grade("reasoning", {"content": '{"neither":20}'}, 20))
        self.assertFalse(quality.grade("reasoning", {"content": '{"one":20,"two":21}'}, 20))
        self.assertFalse(quality.grade("json", {"content": '{"a":1}'}, {"a": True}))
        self.assertTrue(quality.grade("coding", {"content": "`[2, 2, 2]`"}, [2, 2, 2]))
        self.assertFalse(quality.grade("coding", {"content": "`[2, 2]` or `[2, 2, 2]`"}, [2, 2, 2]))
        self.assertFalse(quality.grade("json", {"content": '`{"a":true}`'}, {"a": True}))
        task = routing.workload({"model": "station/coding"})
        base = routing.cost(task, {}, sample(), 0, 1, 0)
        self.assertLess(routing.cost(task, {}, row, 0, 1, 0), base)
        self.assertEqual(routing.measured([sample(), row], "small", "gpu", "b2", 1, 4096)["quality"], results)
        self.assertNotIn("quality", routing.measured([sample(config="y"), row], "small", "gpu", "b2", 1, 4096))
        with patch.object(b, "request", side_effect=OSError("private")):
            failed = quality.run(None, threading.Event())
        self.assertIsNone(quality.score(sample(quality=failed), "reasoning"))
        self.assertNotIn("private", json.dumps(failed))
        stop = threading.Event()
        stop.set()
        with self.assertRaises(b.Cancelled):
            quality.run(None, stop)

    def test_measured_preset_keeps_model_settings_and_validates_gpu(self):
        with isolated_env():
            station = app.Station(Config(mock=True, open_window=False, scan_dirs=[]))
            self.addCleanup(station.shutdown)
            gpu = station.gpu_preset("gpu_multi")["gpu"]
            tuning = dict(measured=True, model="gemma4-12b-q8-16g", slots=2, context_size=65536)
            prof = station.save_preset_tuning("gpu_multi", gpu, tuning)
            self.assertEqual(prof["patch"], {"slots": 2, "context_size": 65536})
            with self.assertRaises(ValueError):
                station.optimizer.action({"action": "run", "models": ["unknown"]})
            self.assertFalse(station.optimizer.snapshot()["running"])
