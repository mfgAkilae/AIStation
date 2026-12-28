"""Regression coverage for pool admission, retirement and routed completion."""

import http.client
import io
import json
import socket
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

from ai_station import model_pool as mp
from ai_station.config import Config
from tests.isolation import isolate


MODEL = "gemma4-31b-q4xl-32g"


class WorkerLifecycleTests(unittest.TestCase):
    def setUp(self):
        isolate(self)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        profile = {"ram_gib": 1, "models": {
            "a": {"model": MODEL, "gpus": [0], "ram": True},
            "b": {"model": MODEL, "gpus": [0]},
        }}
        self.pool = mp.Pool(Config(storage_dir=str(root)), profile, root)
        self.addCleanup(self.pool.close)

    def resident(self):
        worker = Mock(config=Config(), state="running", api_model_id="backend-id")
        worker.stop.return_value = (True, "")
        return mp.Resident(worker, (), gpus=(0,), plan={"slots": 1, "context": 8192})

    def inference_handler(self, model):
        downstream, client = socket.socketpair()
        self.addCleanup(downstream.close)
        self.addCleanup(client.close)
        handler = object.__new__(mp.handler_for(self.pool))
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Hello"}]}).encode()
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.connection = downstream
        handler.path = "/v1/chat/completions"
        handler.reply = Mock()
        return handler, client

    def test_async_start_rejects_overlap_before_returning(self):
        ready = threading.Event()
        slot = self.resident()

        def start(name, _stopped):
            self.pool.changed.wait_for(ready.is_set, timeout=3)
            self.pool.live[name] = slot
            return slot

        with patch.object(self.pool, "_start", side_effect=start) as launch:
            status, done, errors = self.pool.start_async("a")
            try:
                self.assertEqual(status, "loading")
                self.assertEqual(self.pool.starting, "a")
                with self.assertRaises(mp.PoolConflictError) as conflict:
                    self.pool.start_async("b")
                self.assertEqual(conflict.exception.code, "model_loading")
                self.assertNotIn("b", self.pool.live)
            finally:
                with self.pool.changed:
                    ready.set()
                    self.pool.changed.notify_all()
                self.assertTrue(done.wait(3))
        launch.assert_called_once_with("a", {})
        self.assertEqual(errors, [])
        status, done, errors = self.pool.start_async("a")
        self.assertEqual(status, "already_loaded")
        self.assertTrue(done.is_set())
        self.assertEqual(errors, [])

    def test_park_scheduled_at_retirement_starts_successor(self):
        class EnqueueAfterUnlock(threading.Condition):
            callback = None

            def __exit__(self, *exc):
                result = super().__exit__(*exc)
                if self.callback:
                    callback, self.callback = self.callback, None
                    callback()
                return result

        pool = self.pool
        pool.changed = EnqueueAfterUnlock()
        pool._park_thread = threading.current_thread()
        cache = pool.cache
        pinning = threading.Event()
        release_pin = threading.Event()

        def map_and_pin(*args, **kwargs):
            pinning.set()
            release_pin.wait(3)
            return 7, ExitStack()

        def enqueue():
            with pool.changed:
                pool._schedule_park("a", self.resident())
            self.assertTrue(pinning.wait(3))

        with patch.object(cache, "measure", return_value=(7, ())), \
                patch.object(cache, "make_room"), patch.object(cache, "map_and_pin", side_effect=map_and_pin):
            pool.changed.callback = enqueue
            try:
                pool._park_loop()
                with pool.changed:
                    self.assertEqual(pool._parking_name, "a")
                    self.assertTrue(pool._park_thread.is_alive())
            finally:
                release_pin.set()
                with pool.changed:
                    self.assertTrue(pool.changed.wait_for(lambda: pool._park_thread is None, 3))
        self.assertIn("a", cache.entries)
        self.assertFalse(pool._park_queue)

    def test_disconnected_waiter_releases_ticket_before_resident_is_idle(self):
        pool = self.pool
        active = pool.live["a"] = self.resident()
        active.active = 1
        handler, client = self.inference_handler("b")
        handler.forward = Mock()
        queued = threading.Event()
        check_client = handler._check_client

        def check_queued_client():
            queued.set()
            check_client()

        with patch.object(handler, "_check_client", side_effect=check_queued_client), \
                patch.object(pool, "_start") as start, ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(handler.do_POST)
            try:
                self.assertTrue(queued.wait(3))
                with pool.changed:
                    self.assertEqual(pool.waiting["b"], 1)
                    client.close()
                future.result(timeout=3)
            finally:
                with pool.changed:
                    active.active = 0
                    pool.changed.notify_all()
        start.assert_not_called()
        active.worker.stop.assert_not_called()
        handler.forward.assert_not_called()
        handler.reply.assert_not_called()
        self.assertEqual(pool.waiting["b"], 0)
        self.assertFalse(pool._queue)
        self.assertEqual(set(pool.live), {"a"})

    def test_disconnect_during_placement_does_not_evict_resident(self):
        pool = self.pool
        pool.dynamic = True
        active = pool.live["a"] = self.resident()
        handler, client = self.inference_handler("b")

        def placement(_route, _reserve, rows):
            if rows[0]["mem_free"] < 100:
                raise RuntimeError("Insufficient VRAM")
            client.close()
            return [rows[0]]

        with patch.object(mp, "pool_cards", return_value={0: {"mem_free": 10, "mem_total": 100}}), \
                patch.object(mp, "placement", side_effect=placement), patch.object(mp, "prepare"):
            handler.do_POST()
        active.worker.stop.assert_not_called()
        handler.reply.assert_not_called()
        self.assertEqual(set(pool.live), {"a"})
        self.assertIsNone(pool.starting)
        self.assertFalse(pool._queue)

    def test_disconnect_during_cold_load_never_reaches_forwarding(self):
        pool = self.pool
        handler, client = self.inference_handler("b")
        slot = self.resident()

        def start(name, _stopped, **_kwargs):
            client.close()
            pool.live[name] = slot
            return slot

        with patch.object(pool, "_start", side_effect=start), patch.object(handler, "forward") as forward:
            handler.do_POST()
        forward.assert_not_called()
        handler.reply.assert_not_called()
        self.assertEqual(slot.active, 0)
        self.assertIsNone(pool.starting)
        self.assertFalse(pool._queue)

    def test_disconnect_at_forwarding_does_not_send_upstream_request(self):
        slot = self.pool.live["a"] = self.resident()
        handler, client = self.inference_handler("a")
        upstream = Mock()

        def connect(*_args, **_kwargs):
            client.close()
            return upstream

        with patch.object(http.client, "HTTPConnection", side_effect=connect):
            handler.do_POST()
        upstream.request.assert_not_called()
        upstream.close.assert_called_once()
        handler.reply.assert_not_called()
        self.assertEqual(slot.active, 0)

    def test_routed_stream_tracks_all_requested_choice_indices(self):
        pool = self.pool
        pool.live["a"] = self.resident()
        handler, _client = self.inference_handler("station/auto")
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        first = b'data: {"choices":[{"index":0,"finish_reason":"stop"}]}\n\n'
        second = b'data: {"choices":[{"index":1,"finish_reason":"length"}]}\n\n'
        invalid = b'data: {"choices":[{"index":2,"finish_reason":"stop"}]}\n\n'
        unindexed = b'data: {"choices":[{"finish_reason":"stop"}]}\n\n'

        def rank(*_args, report, **_kwargs):
            report.update(required_gpu=None, priority="normal")
            return [("a", 0)]

        for chunks, success in (
            ([first], False),
            ([first, first], False),
            ([first, invalid, unindexed], False),
            ([second, first], True),
            ([first, b"data: [DONE]\n\n"], True),
        ):
            with self.subTest(chunks=chunks):
                pool.router.sticky.clear()
                handler.wfile = io.BytesIO()
                result = Mock(status=200, length=None)
                result.getheader.return_value = "text/event-stream"
                result.read1.side_effect = [*chunks, b""]
                with patch.object(pool.router, "rank", side_effect=rank), \
                        patch.object(mp.routing, "evidence", return_value=[]), \
                        patch.object(http.client, "HTTPConnection") as connect:
                    conn = connect.return_value
                    conn.getresponse.return_value.__enter__.return_value = result
                    handler.route_virtual(
                        dict(model="station/auto", n=2, prompt_cache_key="session"), handler.path,
                    )
                    conn.request.assert_called_once()
                self.assertEqual(handler.wfile.getvalue(), b"".join(chunks))
                self.assertEqual(pool.router.decisions[0]["outcome"], "HTTP 200" if success else "Interrupted")
                self.assertEqual(pool.router.demand.outcomes[-1][-1], success)
                self.assertEqual(bool(pool.router.sticky), success)
