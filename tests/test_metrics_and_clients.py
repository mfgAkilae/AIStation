"""Tests for unified multi-engine telemetry tracking and opt-in coding agent registration."""

from __future__ import annotations

import json
import unittest

from ai_station import clients, metrics
from ai_station.config import Config
from tests.isolation import isolated_env


class MetricsAndClientsTests(unittest.TestCase):
    def test_metrics_tracker_llamacpp_basalt_q27_and_logs(self) -> None:
        tr = metrics.Tracker()
        tr.ingest_llamacpp(
            "llamacpp:tokens_predicted_total 120\n"
            "llamacpp:prompt_tokens_total 500\n"
            "llamacpp:speculative_draft_total 100\n"
            "llamacpp:speculative_accept_total 78\n"
            "llamacpp:requests_processing 1\n"
            "llamacpp:kv_cache_tokens 4096\n"
            "llamacpp:n_tokens_max 131072\n"
        )
        tr.ingest_log_line("prompt eval time = 250.00 ms / 500 tokens ( 2000.00 tokens per second)")
        tr.ingest_log_line("eval time = 1000.00 ms / 120 tokens ( 120.00 tokens per second)")
        tr.ingest_log_line("drafted = 100, accepted = 78 (78.0%)")
        snap = tr.snapshot()
        self.assertEqual(snap["totals"]["gen_tokens"], 120)
        self.assertEqual(snap["totals"]["accept_pct"], 78.0)
        self.assertEqual(len(snap["requests"]), 1)
        self.assertEqual(snap["requests"][0]["gen_tps"], 120.0)

        tr.reset()
        tr.ingest_q27(
            "q27_tokens_generated_total 500\nq27_running_requests 1\n",
            {"kv_pool": {"used_tokens": 10000, "total_tokens": 262144}, "spec_per_pos": [0.95, 0.82]},
        )
        snap2 = tr.snapshot()
        self.assertEqual(snap2["totals"]["gen_tokens"], 500)
        self.assertEqual(snap2["per_pos"], [95.0, 82.0])

        tr.reset()
        tr.ingest_basalt(
            "basalt_generation_tokens_total 300\nbasalt_kv_used_tokens 2048\nbasalt_kv_capacity_tokens 1048576\n"
        )
        self.assertEqual(tr.snapshot()["totals"]["gen_tokens"], 300)

    def test_coding_agents_strictly_opt_in_and_per_family_compat(self) -> None:
        with isolated_env() as root:
            # Default agents=[] touches ZERO files
            cfg_empty = Config(agents=[])
            res = clients.sync_agents(cfg_empty, "gemma4-31b-q4xl-32g", 131072)
            self.assertEqual(res, [])
            self.assertFalse((root / ".dsh" / "config.yaml").exists())
            self.assertFalse((root / ".pi" / "agent" / "models.json").exists())

            # Gemma 4 -> Pi gets supportsReasoningEffort=False; DeepSeek untouched unless selected
            cfg_pi = Config(agents=["pi", "opencode"])
            res_g = clients.sync_agents(cfg_pi, "gemma4-31b-q4xl-32g", 131072)
            self.assertTrue(all(r["ok"] for r in res_g))
            self.assertFalse((root / ".dsh" / "config.yaml").exists())
            pi_data = json.loads((root / ".pi" / "agent" / "models.json").read_text(encoding="utf-8"))
            self.assertFalse(pi_data["providers"]["ai-station"]["models"][0]["compat"]["supportsReasoningEffort"])

            # Qwen4 -> OpenCode gets 6-hour headersTimeout
            res_q4 = clients.sync_agents(cfg_pi, "qwen4-basalt", 1_048_576)
            self.assertTrue(all(r["ok"] for r in res_q4))
            oc_data = json.loads((root / "xdg_config" / "opencode" / "opencode.json").read_text(encoding="utf-8"))
            self.assertEqual(oc_data["provider"]["ai-station"]["options"]["headersTimeout"], 21_600_000)


if __name__ == "__main__":
    unittest.main()
