"""Deterministic lifecycle tests with no real engines, devices or listeners."""

import io
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, Mock, patch

from ai_station import app, supervisor
from ai_station.config import Config
from tests.isolation import isolate


MODEL = "qwen4-basalt"


class LifecycleLoadTests(unittest.TestCase):
    def setUp(self):
        isolate(self)
        config = Config(model=MODEL, scan_dirs=[], register_clients=False, check_updates=False)
        with patch.object(config, "scan_library", return_value=app.gguf_meta.LocalLibrary()), \
                patch.object(app.hardware, "GpuMonitor") as monitor:
            monitor.return_value.configure_mock(latest=None, host={}, all_gpus=[])
            self.station = app.Station(config)
        self.station.setup.check = Mock(return_value={"state": "done"})
        self.station.sync_enabled_agents = Mock()
        self.station.supervisor.start = Mock(side_effect=self.start_single)
        plan = patch.object(app.vram, "plan_fit", return_value={})
        plan.start()
        self.addCleanup(plan.stop)

    def start_single(self, model, *_args, **_kwargs):
        sup = self.station.supervisor
        sup.state, sup.model_id, sup.api_model_id = "starting", model, "test-api"
        return True, "Starting"

    def interrupt_load(self, *, restart):
        station = self.station
        waiting, resume = threading.Event(), threading.Event()

        def pause(_seconds):
            self.assertFalse(waiting.is_set(), "waiter missed interruption")
            waiting.set()
            self.assertTrue(resume.wait(5))

        with patch.object(app, "time", wraps=time) as clock, \
                patch.object(supervisor, "probe_api", return_value=None), ThreadPoolExecutor(1) as executor:
            clock.sleep.side_effect = pause
            load = executor.submit(station.lifecycle_load, model=MODEL, wait=True)
            try:
                self.assertTrue(waiting.wait(2))
                self.assertTrue(station._lifecycle_lock.acquire(timeout=1), "startup blocked stop")
                try:
                    if restart:
                        self.assertEqual(station.lifecycle_unload(force=True)[0], 200)
                        self.assertTrue(station.start_model(MODEL)[0])
                        station.supervisor.state = "running"
                    else:
                        self.assertTrue(station.stop_model()[0])
                finally:
                    station._lifecycle_lock.release()
            finally:
                resume.set()
            code, body = load.result(timeout=2)
        self.assertEqual((code, body["error"]), (500, "load_aborted"))
        self.assertEqual(station.supervisor.state, "running" if restart else "stopped")

    def test_stop_interrupts_waiting_single_load(self):
        self.interrupt_load(restart=False)

    def test_force_unload_then_same_model_restart_cannot_satisfy_old_waiter(self):
        self.interrupt_load(restart=True)

    def test_existing_pool_already_loaded_takes_precedence_over_wait_false(self):
        pool = Mock(automatic=True, routes={MODEL: object()}, changed=threading.Condition())
        pool.request_name.return_value = MODEL
        done = Mock(spec=threading.Event)
        pool.start_async.return_value = ("already_loaded", done, [])
        self.station.desktop_pool.pool = pool
        code, body = self.station.lifecycle_load(model=MODEL, wait=False)
        self.assertEqual((code, body["status"], body["mode"]), (200, "already_loaded", "pool"))
        done.wait.assert_not_called()
        self.station.supervisor.start.assert_not_called()

    def test_first_transparent_pool_load_uses_worker_result(self):
        station = self.station
        station.gpu_monitor.all_gpus = [{"index": 0, "vendor": "nvidia"}]
        for wait, completed, errors, expected_code, expected_status in (
            (True, True, [], 200, "loaded"),
            (True, True, [RuntimeError("worker failed")], 500, "load_failed"),
            (True, False, [], 504, "load_timeout"),
            (False, False, [], 202, "loading"),
        ):
            with self.subTest(status=expected_status):
                station.desktop_pool.pool = None
                done = Mock(spec=threading.Event)
                done.wait.return_value = completed
                pool = Mock(automatic=True, routes={MODEL: object()})
                pool.start_async.return_value = ("loading", done, errors)

                def create_pool(*_args, pool=pool):
                    station.desktop_pool.pool = pool

                with patch.object(station.desktop_pool, "start_transparent", side_effect=create_pool), \
                        patch.object(app, "save_settings") as save:
                    code, body = station.lifecycle_load(model=MODEL, wait=wait, timeout=7, persist=not completed)
                self.assertEqual((code, body.get("status") or body.get("error")), (expected_code, expected_status))
                self.assertEqual(body["mode"], "pool")
                self.assertEqual(save.called, not completed)
                pool.start_async.assert_called_once_with(MODEL, preferred_gpus=None, force_reload=False)
                if wait:
                    done.wait.assert_called_once_with(timeout=7)
                else:
                    done.wait.assert_not_called()
                    self.assertEqual(body["state"], "starting")
                station.supervisor.start.assert_not_called()

    def test_settings_restart_switch_releases_lifecycle_lock_while_waiting(self):
        station = self.station
        station.gpu_monitor.all_gpus = [{"index": 0, "vendor": "nvidia"}]
        other = "gemma4-12b-q8-16g"
        done = threading.Event()
        entered = threading.Event()

        def fake_start_async(mid, **_kw):
            entered.set()
            return "loading", done, []

        pool = Mock(
            automatic=True,
            routes={MODEL: object(), other: object()},
            live={},
            gpu_free_before=Mock(return_value={}),
        )
        pool.start_async.side_effect = fake_start_async
        station.desktop_pool.pool = pool

        httpd = app.make_http_server(station)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_port}/api/settings"

        import urllib.request

        def post_settings():
            req = urllib.request.Request(
                url,
                data=json.dumps({"target_model": other, "slots": 2, "restart": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        with ThreadPoolExecutor(1) as executor:
            fut = executor.submit(post_settings)
            try:
                self.assertTrue(entered.wait(2), "settings switch never started")
                time.sleep(0.05)
                acquired = station._lifecycle_lock.acquire(timeout=1.0)
                self.assertTrue(acquired, "POST /api/settings held _lifecycle_lock across switch_model wait")
                station._lifecycle_lock.release()
            finally:
                done.set()
            status, body = fut.result(timeout=5)
        self.assertEqual(status, 200)
        self.assertTrue(body["restarted"])

    def test_shutdown_holds_lifecycle_lock_and_blocks_late_starts_and_callbacks(self):
        station = self.station
        station.gpu_monitor.all_gpus = [{"index": 0, "vendor": "nvidia"}]
        held_during: dict[str, bool] = {}

        def check_locked(label: str):
            probe: list[bool] = []

            def _try():
                got = station._lifecycle_lock.acquire(blocking=False)
                if got:
                    station._lifecycle_lock.release()
                probe.append(not got)

            th = threading.Thread(target=_try)
            th.start()
            th.join(timeout=2)
            held_during[label] = bool(probe and probe[0])

        with patch.object(station.desktop_pool, "stop", side_effect=lambda **_kw: check_locked("pool")), \
                patch.object(station.setup, "cancel", side_effect=lambda: check_locked("setup")), \
                patch.object(station.supervisor, "stop", side_effect=lambda: (check_locked("supervisor"), (True, "ok"))[1]):
            station.shutdown()

        self.assertEqual(held_during, {"pool": True, "setup": True, "supervisor": True})

        with patch.object(station.desktop_pool, "start_transparent") as start_pool:
            self.assertIsNone(station._ensure_transparent_pool())
            ok, msg = station.start_model(MODEL)
            self.assertFalse(ok)
            self.assertIn("shutting down", msg.lower())
            start_pool.assert_not_called()
        station.supervisor.start.assert_not_called()

        # Late _after_setup_done and _vram_guard_restart callbacks must not resurrect engines after shutdown.
        station.setup.state = "done"
        station.setup.model_id = MODEL
        with patch.object(station, "start_model") as start_spy:
            station._after_setup_done(MODEL)
            ev = {"at": 1.0, "spill_mib": 1400, "action": ""}
            station.vram_guard.event = ev
            station.supervisor.state = "running"
            station._vram_guard_restart(MODEL, ev)
            start_spy.assert_not_called()

    def test_after_setup_done_skips_when_cancelled_or_model_switched(self):
        station = self.station
        station.setup.state = "done"
        station.setup.model_id = MODEL
        with patch.object(station, "start_model") as start_spy:
            # Cancelled setup must not launch even if state reached "done" before cancel raced in.
            station.setup.cancel()
            station._after_setup_done(MODEL)
            start_spy.assert_not_called()

            # Reset cancel event, switch active model away -> stale setup callback must not hijack active model.
            station.setup._cancel = threading.Event()
            station.active_model_id = "gemma4-12b-q8-16g"
            station._after_setup_done(MODEL)
            start_spy.assert_not_called()

            # Matching active model + done + uncancelled launches normally.
            station.active_model_id = MODEL
            station._after_setup_done(MODEL)
            start_spy.assert_called_once_with(MODEL, auto_download=False)


class AdoptedServerTests(unittest.TestCase):
    def setUp(self):
        isolate(self)
        self.sup = supervisor.Supervisor(Config(scan_dirs=[]))
        self.loaded = False

        def response(request, **_kwargs):
            payload = {
                "/health": {"service": "strata", "loaded": self.loaded},
                "/v1/models": {"data": [{"id": "test-api"}]},
                "/props": {},
            }[request.selector]
            resp = io.BytesIO(json.dumps(payload).encode())
            resp.status = 200
            return resp

        for target, name, kwargs in (
            (supervisor.urllib.request, "urlopen", {"side_effect": response}),
            (supervisor, "_listening_pid_on_port", {"return_value": 42}),
            (supervisor, "_process_identity", {"return_value": "original"}),
            (supervisor, "_pid_alive", {"return_value": True}),
            (supervisor.socket, "create_connection", {}),
            (supervisor, "_terminate_pid_tree", {"return_value": True}),
            (supervisor, "_terminate_process_tree", {"return_value": True}),
        ):
            patcher = patch.object(target, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_unmanaged_loading_listener_is_protected_until_ready_then_disappears(self):
        sup = self.sup
        self.assertTrue(sup.adopt_external())
        self.assertTrue(sup.external)
        self.assertEqual((sup.state, sup.ready_at), ("starting", 0))
        self.assertFalse(sup.stop()[0])
        sup.poll_adopted()
        self.assertEqual(sup.state, "starting")
        self.loaded = True
        sup.poll_adopted()
        self.assertEqual(sup.state, "running")
        self.assertGreater(sup.ready_at, 0)
        self.assertEqual(sup.api_model_id, "test-api")
        supervisor.socket.create_connection.side_effect = [
            ConnectionRefusedError, TimeoutError, ConnectionRefusedError, MagicMock(),
            ConnectionRefusedError, ConnectionRefusedError,
        ]
        for _ in range(5):
            sup.poll_adopted()
            self.assertTrue(sup.external)
            self.assertFalse(sup.stop()[0])
        sup.poll_adopted()
        self.assertFalse(sup.external)
        self.assertEqual(sup.state, "stopped")
        self.assertTrue(sup.stop()[0])
        supervisor._terminate_pid_tree.assert_not_called()
        supervisor._terminate_process_tree.assert_not_called()

    def test_standalone_listener_and_stale_launch_records_remain_external(self):
        state = {"pid": 42, "model_id": MODEL, "port": self.sup.config.api_port}
        for saved in (None, state, dict(state, process_identity="previous"),
                      dict(state, pid=99, process_identity="original")):
            with self.subTest(saved=saved), patch.object(supervisor, "_read_engine_state", return_value=saved):
                self.assertTrue(self.sup.adopt_external())
                self.assertTrue(self.sup.external)
                self.assertFalse(self.sup.stop()[0])
        supervisor._terminate_pid_tree.assert_not_called()

    def test_stop_does_not_terminate_reused_pid(self):
        saved = {"pid": 42, "process_identity": "original", "port": self.sup.config.api_port}
        with patch.object(supervisor, "_read_engine_state", return_value=saved):
            self.assertTrue(self.sup.adopt_external())
        self.assertFalse(self.sup.external)
        supervisor._process_identity.return_value = "replacement"
        self.assertTrue(self.sup.stop()[0])
        supervisor._terminate_pid_tree.assert_not_called()

    def test_recovered_loading_engine_keeps_ownership_and_tracks_pid(self):
        sup = self.sup
        saved = {"pid": 42, "model_id": MODEL, "port": sup.config.api_port, "process_identity": "original"}
        with patch.object(supervisor, "_read_engine_state", return_value=saved), \
                patch.object(supervisor, "_write_engine_state"):
            self.assertTrue(sup.adopt_external())
        self.assertEqual((sup.state, sup.snapshot()["pid"], sup.model_id), ("starting", 42, MODEL))
        self.assertFalse(sup.external)
        self.loaded = True
        sup.poll_adopted()
        self.assertEqual((sup.state, sup.snapshot()["pid"]), ("running", 42))
        supervisor._pid_alive.return_value = False
        sup.poll_adopted()
        self.assertEqual((sup.state, sup.snapshot()["pid"]), ("stopped", None))
        supervisor._terminate_pid_tree.assert_not_called()

    def test_late_readiness_probe_cannot_revive_a_stopped_recovered_engine(self):
        sup = self.sup
        saved = {"pid": 42, "model_id": MODEL, "port": sup.config.api_port, "process_identity": "original"}
        with patch.object(supervisor, "_read_engine_state", return_value=saved), \
                patch.object(supervisor, "_write_engine_state"):
            self.assertTrue(sup.adopt_external())

        def finish_after_stop(*_args, **_kwargs):
            self.assertTrue(sup.stop()[0])
            return {"ok": True, "models": ["test-api"]}

        with patch.object(supervisor, "probe_api", side_effect=finish_after_stop):
            sup.poll_adopted()
        supervisor._terminate_pid_tree.assert_called_once_with(42)
        self.assertEqual((sup.state, sup.snapshot()["pid"]), ("stopped", None))
