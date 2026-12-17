import unittest
from unittest.mock import Mock, patch

from ai_station import app, clients, metrics, wddm
from ai_station.config import Config


class StationFeedbackTests(unittest.TestCase):
    @patch("ai_station.settings.primary_address", return_value="192.168.1.34")
    def test_shared_url_for_dashboard_and_agents(self, _):
        cfg = Config(lan=True)
        url = "http://192.168.1.34:8003/v1"
        self.assertEqual(cfg.api_base_url, url)
        provider = clients.apply_opencode({}, cfg, [], {"family": "qwen4"})["provider"]["ai-station"]
        self.assertEqual(provider["options"]["baseURL"], url)
        self.assertEqual(cfg.local_host, "127.0.0.1")
        self.assertEqual(Config().api_base_url, "http://127.0.0.1:8003/v1")
        self.assertEqual(Config(api_host="10.0.0.1").api_base_url, "http://10.0.0.1:8003/v1")

    def test_delayed_dashboard_resume(self):
        station = app.Station.__new__(app.Station)
        station.window_opened_at = station.last_poll = 100
        station.browser_tracked = False
        station.browser = None
        station.bye_at = station._wake_grace_until = 0
        with patch("time.time", return_value=1000):
            station.note_wake()
        with patch("time.time", return_value=1200):
            self.assertFalse(station.window_gone())
            station.note_poll()
            station.note_bye()
        with patch("time.time", return_value=1210):
            self.assertTrue(station.window_gone())

    def test_strata_live_phase_and_counter_rate(self):
        tracker = metrics.Tracker()
        for t, done in [(10, 1000), (12, 3000)]:
            tracker.ingest_strata("", None, now=t, json_metrics={"live": {
                "state": "busy", "phase": "prefill", "prompt_read": done, "prompt_tokens": 5000,
            }})
        live = tracker.snapshot()["live"]
        self.assertEqual(live["activity"], "prefill")
        self.assertEqual(live["prefill_progress"], 0.6)
        self.assertEqual(live["prompt_tps"], 1000)
        self.assertEqual(live["prefill_eta_s"], 2)

    def test_strata_slot_rate(self):
        tracker = metrics.Tracker()
        tracker.ingest_strata("", [{"state": "reading", "prompt_read": 100,
                                    "prompt_tokens": 500, "prefill_tok_s": 200}])
        self.assertEqual(tracker.snapshot()["live"]["prompt_tps"], 200)

    def test_sensor_retry_after_transient_session_loss(self):
        sampler = wddm.WddmSampler()
        for sensor in ("_Kmt", "_Adl"):
            reader = Mock(failures=0)
            reader.read.return_value = {"temp": 54}
            with patch.object(wddm, sensor, side_effect=[OSError(), reader]) as create, patch(
                "time.monotonic", return_value=100
            ) as clock:
                read = (lambda: sampler._kmt_read((0, 1))) if sensor == "_Kmt" else (
                    lambda: sampler._adl_read("AMD", 1, 1)
                )
                self.assertEqual(read(), {})
                self.assertEqual(read(), {})
                self.assertEqual(create.call_count, 1)
                clock.return_value += 61
                self.assertEqual(read(), {"temp": 54})
