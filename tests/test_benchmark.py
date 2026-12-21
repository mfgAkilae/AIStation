import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from ai_station import app, benchmark as b
from ai_station.config import Config
from tests.isolation import isolated_env


def sample(**changes):
    return dict(dict(model="small", engine="llama/cuda", build="b2", suite=1, config="x",
                     context=8192, slots=1, gpu="gpu", size=4096, decode=100, ttft=1, time=10,
                     checks=dict(stream=True, answer=True, multi_turn=True, json=True, tools=True, no_loop=True)),
                **changes)


class Benchmarks(unittest.TestCase):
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
