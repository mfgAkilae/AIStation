from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from ai_station import benchmark, measured, metrics, routing
from ai_station.config import Config
from ai_station.model_pool import PoolConflictError


class MeasurementConsistencyTests(unittest.TestCase):
    def test_baseline_confirmation_pins_shape_and_rejects_mismatch(self):
        baseline = {"slots": 1, "context": 131072}
        challenger = {"slots": 1, "context": 32768}
        smaller = {"slots": 1, "context": 8192}
        patch_settings = {"context_size": 32768}
        validation = dict(agent=dict(passed=5, scored=6), tools=True, local=6)
        latencies = {131072: 10, 32768: 6, 8192: 4}

        def screen(slot, patch, shape, opt):
            context = shape["context"]
            return dict(patch=patch, shape=shape, context=context, ok=True, latency=latencies[context],
                        latency_spread=0, decode=100, quality=3)

        for pinned_launch_fits in (True, False):
            with self.subTest(pinned_launch_fits=pinned_launch_fits):
                confirmations = []
                store = SimpleNamespace(save=Mock())
                opt = SimpleNamespace(cancel=threading.Event())
                work = dict(rows=[], seen=set(), scope=None, failed=[], tried=[])

                @contextmanager
                def trial(name, device, patch, cancel, seen=None, expected=None, *,
                          confirmations=confirmations, pinned_launch_fits=pinned_launch_fits):
                    if patch:
                        shape = challenger
                    elif seen is not None:
                        shape = baseline
                    else:
                        confirmations.append(expected)
                        shape = expected if pinned_launch_fits and expected else smaller
                    yield object(), "same scope", shape

                pool = SimpleNamespace(tuner=store, closing=threading.Event(), tuning_trial=trial)
                with patch.object(measured, "GOALS", ("Interactive",)), \
                        patch.object(measured, "screen", side_effect=screen), \
                        patch.object(measured, "validate", return_value=validation):
                    if pinned_launch_fits:
                        measured.compare(pool, "small", "gpu", opt, [{}, patch_settings], work)
                        results = store.save.call_args.args[0]
                        self.assertEqual(results["winners"]["Interactive"]["patch"], patch_settings)
                        self.assertEqual(work["rows"][0]["launches"], 2)
                    else:
                        with self.assertRaisesRegex(ValueError, "Measured settings no longer fit"):
                            measured.compare(pool, "small", "gpu", opt, [{}, patch_settings], work)
                        store.save.assert_not_called()
                        self.assertNotIn("launches", work["rows"][0])
                self.assertEqual(confirmations, [baseline])
                self.assertEqual(work["rows"][0]["shape"], baseline)
                self.assertEqual(work["rows"][0]["latency"], 10)

    def test_truncated_transport_stream_is_unscored(self):
        worker = SimpleNamespace(config=Config(), api_model_id="test", plan={})
        sensors = MagicMock()
        sensors.metrics.return_value = {}
        partial = b'data: {"choices":[{"delta":{"content":"ORBIT"}}]}'
        with patch.object(benchmark.http.client, "HTTPConnection") as conn, \
                patch.object(benchmark, "check", return_value=True):
            response = conn.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.__iter__.return_value = [partial]
            row = benchmark.measure(worker, threading.Event(), benchmark.SIZES[0], False, sensors)
            for check in ("stream", "answer", "no_loop"):
                self.assertIsNone(row["checks"][check])
            self.assertEqual(row["check_notes"]["stream"], "Stream ended before completion")
            self.assertNotIn("ORBIT", json.dumps(row))
            workload = routing.Workload("fast", 4096, False, None, 100)
            cost = routing.cost(workload, {}, row, 0, 1, 0)
            row["checks"]["stream"] = False
            self.assertAlmostEqual(routing.cost(workload, {}, row, 0, 1, 0) - cost, 60)

            for end in (b'data: [DONE]', b'data: {"choices":[{"finish_reason":"stop"}]}'):
                with self.subTest(end=end):
                    response.__iter__.return_value = [partial, end]
                    row = benchmark.request(worker, threading.Event(), [], stream=True)
                    self.assertTrue(row["stream"])
                    self.assertTrue(row["answer"])

    def test_update_recheck_defers_yields_and_preserves_manual_summary(self):
        name, size = "small", benchmark.SIZES[0]
        worker = SimpleNamespace(engine_label="new", state="running")
        slot = SimpleNamespace(worker=worker, active=0)
        pool = SimpleNamespace(automatic=True, changed=threading.Condition(),
                               routes={name: object()}, live={name: slot}, starting=None,
                               closing=threading.Event(), _queue={1: object()},
                               lease=Mock(side_effect=AssertionError("Recheck must borrow a resident")))
        with tempfile.TemporaryDirectory(prefix="ai_station_measurement_") as root:
            config = Config(config_path=str(Path(root) / "station.json"))
            station = SimpleNamespace(desktop_pool=SimpleNamespace(pool=pool), current_card=lambda: None,
                                      config=config)
            optimizer = benchmark.Optimizer(station)
            optimizer.action(dict(action="recheck", enabled=True))
            optimizer.action(dict(action="qualify", enabled=False))
            manual = dict(state="completed", suite="full", models=["manual"], finished=1,
                          issues=[], skipped=[], time=1)
            benchmark.save_batch(optimizer.path, manual)
            benchmark.save(optimizer.path, dict(model=name, build="old", size=size, checks={}))
            optimizer.after_update()

            def finish_run(thread):
                args = thread.call_args.kwargs
                args["target"](*args["args"])
                self.assertEqual(benchmark.last_batch(optimizer.path), manual)
                self.assertEqual((optimizer.batch, optimizer.suite), (["manual"], "full"))

            @contextmanager
            def resident(name, cancel):
                yield worker

            with patch.object(optimizer, "_idle_tune", return_value=False), \
                    patch.object(benchmark.threading, "Thread") as thread, \
                    patch.object(optimizer, "trial") as trial:
                optimizer.check_idle(pool)
                thread.assert_not_called()
                self.assertEqual(optimizer.pending, {name})
                pool._queue.clear()
                optimizer.check_idle(pool)
                self.assertTrue(optimizer.idle_run)
                self.assertEqual(optimizer.pending, set())

                # Foreground work can acquire the pool after the idle check and before the thread runs.
                pool.lease_resident = Mock(side_effect=PoolConflictError("active_generations", "Pool is busy"))
                finish_run(thread)
                trial.assert_not_called()
                self.assertEqual(optimizer.pending, {name})

                pool.lease_resident = Mock(side_effect=resident)
                trial.side_effect = lambda *args: optimizer.cancel.set()
                optimizer.check_idle(pool)
                finish_run(thread)
                self.assertEqual(optimizer.pending, {name})

                trial.side_effect = lambda *args: optimizer.action(dict(action="cancel"))
                optimizer.check_idle(pool)
                finish_run(thread)
                self.assertEqual(optimizer.pending, set())
                pool.lease.assert_not_called()

    def test_engine_request_dedup_tracks_overlapping_windows_with_bounded_memory(self):
        window, total = 80, 10000
        for engine in ("basalt", "strata"):
            with self.subTest(engine=engine):
                tracker = metrics.Tracker()
                ingest = getattr(tracker, f"ingest_{engine}")
                rows = []
                for count in range(window, total + 1, 40):
                    rows = [dict(id=str(n), finish="stop", output_tokens=16, decode_tok_s=500 if n == 40 else 100)
                            for n in range(count, count - window, -1)]
                    ingest("", json_metrics={"totals": {"requests": count}, "requests": rows}, now=count)
                original = tracker.snapshot()
                self.assertEqual([r["id"] for r in original["requests"]],
                                 [str(n) for n in range(total, total - 30, -1)])
                self.assertEqual(original["totals"]["peak_gen_tps"], 500)
                self.assertLessEqual(len(tracker._engine_req_ids), window)

                # The engine can resend an overlapping window, including after a partial poll.
                rows[-1]["decode_tok_s"] = 8000
                for sample in (rows[:8], [], rows):
                    ingest("", json_metrics={"totals": {"requests": total}, "requests": sample}, now=total + 1)
                repeated = tracker.snapshot()
                self.assertEqual(repeated["requests"], original["requests"])
                self.assertEqual(repeated["totals"]["peak_gen_tps"], 500)
                if engine == "strata":
                    self.assertEqual(repeated["totals"]["finish_reasons"], {"stop": total})
