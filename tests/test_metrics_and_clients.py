"""Tests for unified multi-engine telemetry tracking and opt-in coding agent registration."""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from ai_station import clients, hardware, metrics, weight_cache
from ai_station.config import OUTPUT_LIMIT, Config
from ai_station.gguf_meta import LocalLibrary
from tests.dashboard import dashboard_source
from tests.isolation import isolated_env

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

DSH_PATCH = """# Existing DeepSeek Harness patch layer
- id: ui-settings-general
  name: "@deepseek-ai/dsh-client-ui-settings-general"
  config:
    welcomeNoticeVersion: 2026-08-13.1
- id: llm-pi-ai
  name: "@deepseek-ai/dsh-llm-pi-ai"
  config:
    providers:
      lmstudio:
        displayName: LM Studio
        api: openai-completions
        baseURL: http://127.0.0.1:1234/v1
        models:
          - id: other-model
            name: Other Model
- id: agent-default-model
  name: "@deepseek-ai/dsh-agent-default-model"
  config:
    provider: lmstudio
    model: other-model
"""


class MetricsAndClientsTests(unittest.TestCase):
    def test_short_requests_before_first_poll_use_actual_llama_slot(self):
        tracker = metrics.Tracker()
        for slot, tokens in [(2, 36), (1, 50)]:
            tracker.ingest_log_line(
                f"slot print_timing: id {slot} | task 0 | prompt eval time = 24.82 ms / {tokens} tokens "
                "( 0.69 ms per token, 1450.15 tokens per second)"
            )
        tracker.ingest_log_line("slot print_timing: id 2 | task 0 | eval time = 25.34 ms / 9 tokens "
                                "( 3.17 ms per token, 315.77 tokens per second)")
        tracker.ingest_llamacpp("llamacpp:tokens_predicted_total 9\nllamacpp:requests_processing 0\n")
        rows = tracker.snapshot()["requests"]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["slot"], rows[0]["prompt_tokens"], rows[0]["gen_tokens"]), (2, 36, 9))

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

    def test_basalt_full_json_prometheus_slots_and_zero_spikes(self) -> None:
        tr = metrics.Tracker()
        prom_1 = """
basalt_requests_running 1
basalt_requests_waiting 0
basalt_requests_total{finish="stop"} 35
basalt_requests_total{finish="length"} 1
basalt_prompt_tokens_total 120000
basalt_prefix_cache_queries_total 120000
basalt_prefix_cache_hit_tokens_total 96000
basalt_generation_tokens_total 4000
basalt_prompt_seconds_total 6.0
basalt_decode_seconds_total 25.0
basalt_decode_tokens_per_second 162.4
basalt_prefill_tokens_per_second 0
basalt_draft_tokens_total 2000
basalt_draft_tokens_accepted_total 1480
basalt_time_to_first_token_seconds_bucket{le="0.5"} 10
basalt_time_to_first_token_seconds_bucket{le="1.0"} 26
basalt_time_to_first_token_seconds_bucket{le="2.0"} 34
basalt_time_to_first_token_seconds_bucket{le="5.0"} 36
basalt_time_to_first_token_seconds_bucket{le="+Inf"} 36
basalt_time_to_first_token_seconds_sum 36.0
basalt_time_to_first_token_seconds_count 36
basalt_request_duration_seconds_bucket{le="5.0"} 18
basalt_request_duration_seconds_bucket{le="15.0"} 32
basalt_request_duration_seconds_bucket{le="30.0"} 36
basalt_request_duration_seconds_bucket{le="+Inf"} 36
basalt_request_duration_seconds_sum 324.0
basalt_request_duration_seconds_count 36
basalt_time_per_output_token_seconds_sum 24.8
basalt_time_per_output_token_seconds_count 4000
basalt_engine_decode_busy_seconds_total 24.5
basalt_decode_gap_last_ms{slot="0"} 12.4
basalt_decode_gaps_over_bar_total 0
"""
        jmetrics_1 = {
            "engine": {
                "version": "0.6.2",
                "kv": "nvfp4",
                "mtp_max": 3,
                "batch_slots": 2,
                "max_ctx": 1_048_576,
                "expert_slots": 1440,
                "expert_total": 2048,
                "expert_cache_mib": 14336,
                "ram_experts_mib": 22528,
                "pool_workers": 12,
                "vram_free_mib": 3200,
                "preemptions": 0,
            },
            "live": {"state": "generating", "phase": "thinking", "tok_s": 162.4, "prefill_tok_s_mean": 4000.0},
            "best": {"decode": {"tok_s": 171.8}, "prefill": {"tok_s": 4420.0}},
            "totals": {"prompt_ms": 6000, "decode_ms": 25000},
            "hardware": {
                "gpus": [
                    {
                        "sm_clock": 2610,
                        "mem_clock": 14001,
                        "power": 390.0,
                        "power_limit": 575.0,
                        "pcie_gen": 5,
                        "pcie_width": 16,
                        "pcie_rx_mb": 420.5,
                        "pcie_tx_mb": 88.2,
                        "mem_used": 29400 * 1024 * 1024,
                        "mem_total": 32607 * 1024 * 1024,
                        "vram_parts": {
                            "experts": 14 * 1024 ** 3,
                            "kv": 8 * 1024 ** 3,
                            "other": 7 * 1024 ** 3,
                        },
                    }
                ],
                "cpu": 24.0,
                "ram_used": int(38.4 * 1024 ** 3),
                "ram_total": 128 * 1024 ** 3,
                "disk_read_mb": 12.5,
            },
            "requests": [
                {
                    "id": "req_036",
                    "time": 1700000100.0,
                    "slot": 0,
                    "prompt_tokens": 10000,
                    "reused": 8000,
                    "output_tokens": 320,
                    "prompt_ms": 500.0,
                    "ttft_s": 0.62,
                    "decode_tok_s": 164.0,
                    "duration_s": 2.57,
                    "drafts_offered": 120,
                    "drafts_accepted": 90,
                    "draft_len": 2.75,
                    "finish": "stop",
                },
                {
                    "id": "req_035",
                    "time": 1700000050.0,
                    "slot": 1,
                    "prompt_tokens": 4000,
                    "reused": 0,
                    "output_tokens": 180,
                    "prompt_ms": 1000.0,
                    "ttft_s": 1.15,
                    "decode_tok_s": 155.2,
                    "duration_s": 2.31,
                    "drafts_offered": 80,
                    "drafts_accepted": 56,
                    "draft_len": 2.40,
                    "finish": "stop",
                },
            ],
        }
        slots_1 = [
            {
                "id": 0,
                "state": "decode",
                "n_ctx": 524288,
                "ctx_used": 18500,
                "prompt_tokens": 18000,
                "reused": 14000,
                "generated": 500,
                "max_tokens": 8192,
                "tok_s": 162.4,
                "ttft_s": 0.72,
                "draft_len": 2.74,
                "drafts_offered": 200,
                "drafts_accepted": 152,
                "accept_pos": [0.89, 0.74, 0.56],
            },
            {
                "id": 1,
                "state": "idle",
                "n_ctx": 524288,
                "ctx_used": 64000,
                "reused": 64000,
            },
        ]
        tr.ingest_basalt(prom_1, slots_1, None, json_metrics=jmetrics_1, now=1000.0)

        # Simulate a HUGE completion counter flush (+15000 tokens in 0.5s!) while server goes idle:
        # live gen_tps and peak_gen_tps must NOT spike to 30,000 tok/s!
        prom_2 = prom_1.replace("basalt_requests_running 1", "basalt_requests_running 0").replace(
            "basalt_generation_tokens_total 4000", "basalt_generation_tokens_total 19000"
        ).replace("basalt_decode_tokens_per_second 162.4", "basalt_decode_tokens_per_second 0")
        jmetrics_2 = dict(jmetrics_1, live={"state": "idle", "phase": "", "tok_s": 0.0, "prefill_tok_s_mean": 4000.0})
        slots_2 = [
            {"id": 0, "state": "idle", "n_ctx": 524288, "ctx_used": 20000, "reused": 20000},
            {"id": 1, "state": "idle", "n_ctx": 524288, "ctx_used": 64000, "reused": 64000},
        ]
        tr.ingest_basalt(prom_2, slots_2, None, json_metrics=jmetrics_2, now=1000.5)
        snap = tr.snapshot()

        self.assertEqual(snap["engine"], "Basalt")
        self.assertEqual(snap["live"]["activity"], "idle")
        self.assertEqual(snap["live"]["gen_tps"], 0.0)
        # Zero spike! Peak stays at real Basalt best (171.8), NOT 30,000!
        self.assertEqual(snap["totals"]["peak_gen_tps"], 171.8)
        self.assertEqual(snap["totals"]["accept_pct"], 74.0)
        self.assertEqual(snap["totals"]["prefix_hit_rate_pct"], 80.0)
        self.assertEqual(snap["totals"]["cache_saved_s"], 24.0)
        self.assertEqual(snap["totals"]["ttft_avg_s"], 1.0)
        self.assertEqual(snap["totals"]["ttft_p50_s"], 0.75)
        self.assertAlmostEqual(snap["totals"]["ttft_p95_s"], 2.3, places=1)
        self.assertEqual(snap["totals"]["e2e_p50_s"], 5.0)
        self.assertEqual(snap["totals"]["tpot_avg_ms"], 6.2)
        self.assertEqual(snap["totals"]["requests"], 36)
        self.assertEqual(snap["totals"]["finish_reasons"], {"stop": 35, "length": 1})
        self.assertEqual(snap["per_pos"], [89.0, 74.0, 56.0])
        # Requests deduplicated across polls and ordered newest-first
        self.assertEqual([r["id"] for r in snap["requests"]], ["req_036", "req_035"])
        self.assertEqual(snap["requests"][0]["cache_hit_pct"], 80.0)
        # KV warm residency preserved when idle
        self.assertEqual(snap["kv_pool"]["active_tokens"], 0)
        self.assertEqual(snap["kv_pool"]["cache_tokens"], 84000)
        # Engine info & Hardware extended telemetry
        self.assertEqual(snap["engine_info"]["expert_slots"], 1440)
        self.assertEqual(snap["engine_info"]["kv_dtype"], "NVFP4")
        self.assertEqual(snap["hardware_ext"]["gpu"]["sm_clock"], 2610)
        self.assertEqual(snap["hardware_ext"]["gpu"]["vram_parts"]["experts_gib"], 14.0)
        self.assertEqual(snap["hardware_ext"]["host"]["cpu_pct"], 24.0)

    def test_llamacpp_real_spec_decode_slots_sliding_window_and_log_dedup(self) -> None:
        tr = metrics.Tracker()
        base_prom = (
            "llamacpp:prompt_tokens_total 0\n"
            "llamacpp:prompt_tokens_cached_total 0\n"
            "llamacpp:prompt_seconds_total 0\n"
            "llamacpp:tokens_predicted_total 0\n"
            "llamacpp:tokens_predicted_seconds_total 0\n"
            "llamacpp:spec_decode_num_drafts_total 0\n"
            "llamacpp:spec_decode_num_draft_tokens_total 0\n"
            "llamacpp:spec_decode_num_accepted_tokens_total 0\n"
            "llamacpp:requests_processing 1\n"
            "llamacpp:requests_deferred 0\n"
            "llamacpp:n_tokens_max 131072\n"
        )
        # Tick 1: Prefill in progress on slot 0, warm cache on slot 1
        tr.ingest_llamacpp(
            base_prom,
            [
                {"id": 0, "id_task": 7, "is_processing": True, "n_ctx": 65536, "n_prompt_tokens": 2000, "n_prompt_tokens_processed": 1000, "n_prompt_tokens_cache": 4000, "next_token": [{"n_decoded": 0}]},
                {"id": 1, "is_processing": False, "n_ctx": 65536, "n_past": 12000},
            ],
            now=2000.0,
        )
        # Tick 2: Decode starts (n_decoded = 50)
        tr.ingest_llamacpp(
            base_prom,
            [
                {"id": 0, "id_task": 7, "is_processing": True, "n_ctx": 65536, "n_prompt_tokens": 2000, "n_prompt_tokens_processed": 2000, "n_prompt_tokens_cache": 4000, "next_token": [{"n_decoded": 50}]},
                {"id": 1, "is_processing": False, "n_ctx": 65536, "n_past": 12000},
            ],
            now=2001.0,
        )
        # Tick 3: 1s later, n_decoded = 150 -> exact 100.0 tok/s live!
        tr.ingest_llamacpp(
            base_prom,
            [
                {"id": 0, "id_task": 7, "is_processing": True, "n_ctx": 65536, "n_prompt_tokens": 2000, "n_prompt_tokens_processed": 2000, "n_prompt_tokens_cache": 4000, "next_token": [{"n_decoded": 150}]},
                {"id": 1, "is_processing": False, "n_ctx": 65536, "n_past": 12000},
            ],
            now=2002.0,
        )
        live_snap = tr.snapshot()
        self.assertEqual(live_snap["live"]["activity"], "decode")
        self.assertEqual(live_snap["live"]["gen_tps"], 100.0)
        self.assertEqual(live_snap["kv_pool"]["active_tokens"], 6000)
        self.assertEqual(live_snap["kv_pool"]["cache_tokens"], 12000)

        # Tick 4: Request completes and dumps all 500 predicted tokens at once (0.5s tick -> old code spiked to 1000 tok/s!)
        done_prom = (
            "llamacpp:prompt_tokens_total 2000\n"
            "llamacpp:prompt_tokens_cached_total 4000\n"
            "llamacpp:prompt_seconds_total 1.0\n"
            "llamacpp:tokens_predicted_total 500\n"
            "llamacpp:tokens_predicted_seconds_total 5.0\n"
            "llamacpp:spec_decode_num_drafts_total 200\n"
            "llamacpp:spec_decode_num_draft_tokens_total 600\n"
            "llamacpp:spec_decode_num_accepted_tokens_total 300\n"
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 170\n'
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 90\n'
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 40\n'
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="3"} 0\n'
            "llamacpp:requests_processing 0\n"
            "llamacpp:requests_deferred 0\n"
            "llamacpp:n_tokens_max 131072\n"
        )
        tr.ingest_llamacpp(
            done_prom,
            [
                {"id": 0, "is_processing": False, "n_ctx": 65536, "n_past": 6500},
                {"id": 1, "is_processing": False, "n_ctx": 65536, "n_past": 12000},
            ],
            now=2002.5,
        )
        # Engine log line arrives right after -> should enrich/not duplicate!
        tr.ingest_log_line("prompt eval time = 1000.00 ms / 2000 tokens ( 2000.00 tokens per second)", now=2002.6)
        tr.ingest_log_line("eval time = 5000.00 ms / 500 tokens ( 100.00 tokens per second)", now=2002.6)

        snap = tr.snapshot()
        self.assertEqual(snap["live"]["gen_tps"], 0.0)
        self.assertEqual(snap["totals"]["peak_gen_tps"], 100.0)
        self.assertEqual(snap["totals"]["avg_gen_tps"], 100.0)
        self.assertEqual(snap["totals"]["avg_prompt_tps"], 2000.0)
        self.assertEqual(snap["totals"]["accept_pct"], 50.0)
        self.assertEqual(snap["totals"]["mean_accept"], 2.5)
        self.assertEqual(snap["totals"]["prefix_hit_rate_pct"], 66.7)
        self.assertEqual(snap["totals"]["cache_saved_s"], 2.0)
        self.assertEqual(snap["per_pos"], [85.0, 45.0, 20.0])  # trailing 0% trimmed
        self.assertEqual(len(snap["requests"]), 1)
        self.assertEqual(snap["requests"][0]["gen_tokens"], 500)
        self.assertEqual(snap["requests"][0]["cached_tokens"], 4000)

    def test_llamacpp_filters_sub_ms_1_token_million_tps_artifact(self) -> None:
        tr = metrics.Tracker()
        # Tick 1: prompt processing active (1 slot)
        tr.ingest_llamacpp(
            "llamacpp:prompt_tokens_total 0\n"
            "llamacpp:prompt_seconds_total 0\n"
            "llamacpp:tokens_predicted_total 0\n"
            "llamacpp:tokens_predicted_seconds_total 0\n"
            "llamacpp:requests_processing 1\n"
            "llamacpp:requests_deferred 0\n"
            "llamacpp:n_tokens_max 8192\n",
            [{"id": 0, "id_task": 1, "is_processing": True, "n_ctx": 8192, "n_prompt_tokens": 8192, "n_prompt_tokens_processed": 4096, "next_token": [{"n_decoded": 0}]}],
            now=3000.0,
        )
        # Tick 2: request aborts after 1 sampled token -> llama.cpp emits 1e-06 s (1,000,000 tok/s!)
        tr.ingest_llamacpp(
            "llamacpp:prompt_tokens_total 8192\n"
            "llamacpp:prompt_seconds_total 10.0\n"
            "llamacpp:tokens_predicted_total 1\n"
            "llamacpp:tokens_predicted_seconds_total 1e-06\n"
            "llamacpp:predicted_tokens_seconds 1000000\n"
            "llamacpp:requests_processing 0\n"
            "llamacpp:requests_deferred 0\n"
            "llamacpp:n_tokens_max 8192\n",
            [{"id": 0, "is_processing": False, "n_ctx": 8192, "n_past": 0}],
            now=3001.0,
        )
        # Log line for the same 1-token / 0.001 ms artifact must also be filtered
        tr.ingest_log_line("prompt eval time = 10000.00 ms / 8192 tokens ( 819.20 tokens per second)", now=3001.1)
        tr.ingest_log_line("eval time = 0.00 ms / 1 tokens ( 1000000.00 tokens per second)", now=3001.1)

        snap = tr.snapshot()
        self.assertEqual(snap["live"]["gen_tps"], 0.0)
        self.assertIsNone(snap["totals"]["avg_gen_tps"])
        self.assertEqual(snap["totals"]["peak_gen_tps"], 0.0)
        self.assertEqual(snap["totals"]["last_gen_tps"], 0.0)
        self.assertIsNone(snap["totals"]["tpot_avg_ms"])
        self.assertIsNone(snap["totals"]["decode_busy_s"])
        self.assertEqual(snap["totals"]["avg_prompt_tps"], 819.2)
        self.assertEqual(len(snap["requests"]), 1)
        self.assertIsNone(snap["requests"][0]["gen_tps"])
        self.assertIsNone(snap["requests"][0]["tpot_ms"])
        self.assertTrue(all(pt["gen"] == 0.0 for pt in snap["history"]))

        # Subsequent real decode request (200 tokens in 2.5s = 80 tok/s) records normally
        tr.ingest_llamacpp(
            "llamacpp:prompt_tokens_total 9192\n"
            "llamacpp:prompt_seconds_total 11.0\n"
            "llamacpp:tokens_predicted_total 201\n"
            "llamacpp:tokens_predicted_seconds_total 2.500001\n"
            "llamacpp:requests_processing 0\n"
            "llamacpp:requests_deferred 0\n"
            "llamacpp:n_tokens_max 8192\n",
            [{"id": 0, "is_processing": False, "n_ctx": 8192, "n_past": 1200}],
            now=3005.0,
        )
        snap2 = tr.snapshot()
        self.assertAlmostEqual(snap2["totals"]["avg_gen_tps"], 80.4, places=1)
        self.assertEqual(snap2["totals"]["peak_gen_tps"], 80.0)
        self.assertEqual(snap2["requests"][0]["gen_tps"], 80.0)

    def test_q27_colon_prometheus_and_ui_state_and_hardware_tick(self) -> None:
        tr = metrics.Tracker()
        prom_q27_1 = (
            "q27:num_requests_running 1\n"
            "q27:num_requests_waiting 0\n"
            "q27:prompt_tokens_total 8000\n"
            "q27:cached_tokens_total 6000\n"
            "q27:generation_tokens_total 420\n"
            "q27:spec_verify_calls_total 100\n"
            "q27_spec_draft_tokens_total 300\n"
            "q27_spec_accepted_tokens_total 210\n"
            "q27:preemptions_total 1\n"
            'q27:requests_finished_total{reason="stop"} 4\n'
        )
        prom_q27_2 = prom_q27_1.replace("q27:generation_tokens_total 420", "q27:generation_tokens_total 550")
        ui_state_1 = {
            "tick": {
                "cache": {"pool_pages": 4096, "free_pages": 3896, "checkpoint_only_pages": 120, "checkpoints": 6, "evicted": 2},
                "seqs": [{"rid": "req_1", "state": "decode", "role": "agent", "prompt": 8000, "cached": 6000, "fed": 8000, "out": 100, "max_new": 4096}],
                "target_seqs": 4,
                "blocked": None,
            },
            "log": [
                {
                    "kind": "done",
                    "n": 1,
                    "t": 1700000010.0,
                    "rec": {
                        "prompt_tokens": 4000,
                        "cached_tokens": 3000,
                        "computed_tokens": 1000,
                        "completion_tokens": 200,
                        "ttft": 0.45,
                        "prefill_s": 0.40,
                        "decode_s": 1.50,
                        "total": 1.95,
                        "steps": 64,
                        "drafted": 180,
                        "draft_accepted": 136,
                        "reason": "stop",
                    },
                },
            ],
        }
        tr.ingest_q27(prom_q27_1, ui_state_1, now=3000.0)
        ui_state_2 = {
            "tick": {
                "cache": {"pool_pages": 4096, "free_pages": 3894, "checkpoint_only_pages": 120, "checkpoints": 6, "evicted": 2},
                "seqs": [{"rid": "req_1", "state": "decode", "role": "agent", "prompt": 8000, "cached": 6000, "fed": 8000, "out": 230, "max_new": 4096}],
                "target_seqs": 4,
            },
            "log": ui_state_1["log"],
        }
        tr.ingest_q27(prom_q27_2, ui_state_2, now=3001.0)
        snap = tr.snapshot()
        self.assertEqual(snap["engine"], "q27")
        self.assertEqual(snap["live"]["gen_tps"], 130.0)
        self.assertEqual(snap["kv_pool"]["active_tokens"], 82 * 64)
        self.assertEqual(snap["kv_pool"]["cache_tokens"], 120 * 64)
        self.assertEqual(snap["kv_pool"]["total"], 4096 * 64)
        self.assertEqual(snap["kv_pool"]["checkpoints"], 6)
        self.assertEqual(snap["totals"]["accept_pct"], 70.0)
        self.assertEqual(snap["totals"]["mean_accept"], round(200 / 64, 2))
        self.assertEqual(snap["totals"]["prefix_hit_rate_pct"], 75.0)
        self.assertEqual(snap["totals"]["preemptions"], 1)
        self.assertEqual(len(snap["requests"]), 1)
        self.assertEqual(snap["requests"][0]["id"], "q_0001")

        # Hardware tick while stopped keeps GPU/host history alive
        tr.reset()
        tr.record_hardware_tick(
            {"util": 12.0, "temp": 38.0, "power": 42.0, "power_limit": 575.0, "mem_used": 1024.0, "mem_total": 32768.0, "sm_clock": 210, "pcie_gen": 5, "pcie_width": 16},
            {"ram_total_gib": 128.0, "ram_avail_gib": 100.0},
            now=4000.0,
        )
        hw_snap = tr.snapshot()
        self.assertEqual(len(hw_snap["history"]), 1)
        self.assertEqual(hw_snap["history"][0]["util"], 12.0)
        self.assertEqual(hw_snap["hardware_ext"]["gpu"]["pcie_gen"], 5)
        self.assertEqual(hw_snap["hardware_ext"]["host"]["ram_used_gib"], 28.0)

    def test_llamacpp_long_prefill_progress_matches_log_and_zero_1000_tps_spikes(self) -> None:
        """Reproduce real llama-server long-context prefill (b13171):
        - `/slots` `n_prompt_tokens` is `prompt.tokens.size()` (processed + in-flight 2048 batch), NOT total prompt!
        - Batches take ~14-15s each (> 3s sliding window); previously caused 98%<->100% bounce & ~1007 tok/s spikes.
        """
        tr = metrics.Tracker()
        prom = (
            "llamacpp:prompt_tokens_total 0\n"
            "llamacpp:prompt_tokens_cached_total 0\n"
            "llamacpp:prompt_seconds_total 0\n"
            "llamacpp:tokens_predicted_total 0\n"
            "llamacpp:tokens_predicted_seconds_total 0\n"
            "llamacpp:requests_processing 1\n"
            "llamacpp:requests_deferred 0\n"
            "llamacpp:n_tokens_max 131072\n"
        )
        # Exact sequence from real Engine Log (slot 0, task 174, ~90.2K prompt, batch=2048)
        batches = [
            (51464, 0.57, 230.51, 223.26),
            (53512, 0.59, 246.21, 217.34),
            (55560, 0.62, 260.63, 213.17),
            (57608, 0.64, 275.20, 209.33),
            (59656, 0.66, 288.20, 207.00),
            (61704, 0.68, 303.47, 203.33),
        ]
        t_wall = 5000.0
        for idx, (n_tok, prog, t_s, cum_tps) in enumerate(batches):
            if idx > 0:
                dt_batch = t_s - batches[idx - 1][2]
                # Simulate 1-second `/slots` polls during the ~14-15s batch compute while `n_prompt_tokens`
                # is already pushed +2048 ahead of `n_prompt_tokens_processed`!
                prev_n = batches[idx - 1][0]
                for step in range(1, int(dt_batch)):
                    t_wall += 1.0
                    tr.ingest_llamacpp(
                        prom,
                        [{
                            "id": 0, "id_task": 174, "is_processing": True, "n_ctx": 131072,
                            "n_prompt_tokens": prev_n + 2048,
                            "n_prompt_tokens_processed": prev_n,
                            "n_prompt_tokens_cache": 0,
                            "next_token": [{"n_decoded": 0}],
                        }],
                        now=t_wall,
                    )
                    s_mid = tr.snapshot()
                    self.assertEqual(s_mid["live"]["activity"], "prefill")
                    # Progress must match the previous log line — NEVER jump to 97-100%!
                    self.assertAlmostEqual(s_mid["live"]["prefill_progress"], batches[idx - 1][1], places=2)
                    self.assertLess(s_mid["live"]["prompt_tps"], 250.0)
                t_wall += dt_batch - int(dt_batch) + 1.0
            # Batch completes: llama-server logs `slot print_timing` and updates `n_prompt_tokens_processed`
            tr.ingest_log_line(
                f"5.36.357.306 I slot print_timing: id 0 | task 174 | prompt processing, "
                f"n_tokens = {n_tok}, progress = {prog:.2f}, t = {t_s:.2f} s / {cum_tps:.2f} tokens per second",
                now=t_wall,
            )
            # Poll right at batch boundary where n_prompt_tokens == n_prompt_tokens_processed (old code jumped to 100%!)
            tr.ingest_llamacpp(
                prom,
                [{
                    "id": 0, "id_task": 174, "is_processing": True, "n_ctx": 131072,
                    "n_prompt_tokens": n_tok,
                    "n_prompt_tokens_processed": n_tok,
                    "n_prompt_tokens_cache": 0,
                    "next_token": [{"n_decoded": 0}],
                }],
                now=t_wall + 0.1,
            )
            snap = tr.snapshot()
            self.assertEqual(snap["live"]["prefill_progress"], round(prog, 3))
            self.assertEqual(snap["live"]["prefill_done"], n_tok)
            self.assertTrue(snap["live"]["prefill_total_approx"])
            self.assertGreater(snap["live"]["prefill_total"], 88_000)
            self.assertLess(snap["live"]["prefill_total"], 92_000)
            self.assertIsNotNone(snap["live"]["prefill_eta_s"])
            self.assertGreater(snap["live"]["prefill_eta_s"], 50.0)
            self.assertEqual(snap["seqs"][0]["prefill_progress"], round(prog, 3))

        final_pf = tr.snapshot()
        # Every history sample & peak must stay spike-free (real speed ~130-224 tok/s, NEVER ~1007 tok/s!)
        pf_vals = [pt["prompt"] for pt in final_pf["history"] if pt["prompt"] > 0]
        self.assertTrue(pf_vals)
        self.assertLess(max(pf_vals), 250.0)
        self.assertGreater(min(pf_vals), 100.0)
        self.assertLess(final_pf["totals"]["peak_prompt_tps"], 250.0)
        # Latest batch (61704 - 59656 = 2048 in 303.47 - 288.20 = 15.27s) -> ~134.1 tok/s
        self.assertAlmostEqual(final_pf["live"]["prompt_tps"], 134.1, delta=1.0)
        # Interval-refined total converges tightly around ~90,214
        self.assertAlmostEqual(final_pf["live"]["prefill_total"], 90214, delta=300)

        # Transition to decode clears all live prefill progress fields cleanly
        tr.ingest_llamacpp(
            prom,
            [{
                "id": 0, "id_task": 174, "is_processing": True, "n_ctx": 131072,
                "n_prompt_tokens": 90214,
                "n_prompt_tokens_processed": 90214,
                "n_prompt_tokens_cache": 0,
                "next_token": [{"n_decoded": 12}],
            }],
            now=t_wall + 1.1,
        )
        dec_snap = tr.snapshot()
        self.assertEqual(dec_snap["live"]["activity"], "decode")
        self.assertIsNone(dec_snap["live"]["prefill_progress"])
        self.assertIsNone(dec_snap["live"]["prefill_done"])
        self.assertIsNone(dec_snap["live"]["prefill_total"])
        self.assertIsNone(dec_snap["live"]["prefill_eta_s"])

    def test_llamacpp_slow_batch_without_logs_never_spikes_and_never_fakes_98_pct(self) -> None:
        tr = metrics.Tracker()
        prom_idle = "llamacpp:requests_processing 0\nllamacpp:n_tokens_max 131072\n"
        prom_busy = "llamacpp:requests_processing 1\nllamacpp:n_tokens_max 131072\n"
        # Start from idle at t=1000
        tr.ingest_llamacpp(prom_idle, [{"id": 0, "is_processing": False, "n_ctx": 131072}], now=1000.0)
        # Batch 1 runs from t=1001..1014 (processed=0, n_prompt_tokens=2048), finishes at t=1015 (+2048)
        for t in range(1001, 1015):
            tr.ingest_llamacpp(
                prom_busy,
                [{"id": 0, "id_task": 5, "is_processing": True, "n_ctx": 131072,
                  "n_prompt_tokens": 2048, "n_prompt_tokens_processed": 0, "next_token": [{"n_decoded": 0}]}],
                now=float(t),
            )
            self.assertIsNone(tr.snapshot()["live"]["prefill_progress"])
        # Batch 1 completes at t=1015, Batch 2 runs t=1016..1029, completes at t=1030 (+2048 in 15s = 136.5 tok/s)
        for t in range(1015, 1030):
            tr.ingest_llamacpp(
                prom_busy,
                [{"id": 0, "id_task": 5, "is_processing": True, "n_ctx": 131072,
                  "n_prompt_tokens": 4096 if t > 1015 else 2048,
                  "n_prompt_tokens_processed": 2048, "next_token": [{"n_decoded": 0}]}],
                now=float(t),
            )
        tr.ingest_llamacpp(
            prom_busy,
            [{"id": 0, "id_task": 5, "is_processing": True, "n_ctx": 131072,
              "n_prompt_tokens": 4096, "n_prompt_tokens_processed": 4096, "next_token": [{"n_decoded": 0}]}],
            now=1030.0,
        )
        snap = tr.snapshot()
        # Never reports fake 98%/100% progress without real total from logs
        self.assertIsNone(snap["live"]["prefill_progress"])
        self.assertEqual(snap["live"]["prefill_done"], 4096)
        # True batch speed is 2048 / 15s = 136.5 tok/s — zero ~1000 tok/s spikes!
        self.assertAlmostEqual(snap["live"]["prompt_tps"], 136.5, delta=1.0)
        self.assertLess(max(pt["prompt"] for pt in snap["history"]), 160.0)

        # Attaching mid-prefill (fresh tracker, first poll sees 51464 already processed) must NOT spike to 51,464 tok/s!
        tr2 = metrics.Tracker()
        tr2.ingest_llamacpp(
            prom_busy,
            [{"id": 0, "id_task": 9, "is_processing": True, "n_ctx": 131072,
              "n_prompt_tokens": 53512, "n_prompt_tokens_processed": 51464, "next_token": [{"n_decoded": 0}]}],
            now=2000.0,
        )
        self.assertEqual(tr2.snapshot()["live"]["prompt_tps"], 0.0)
        tr2.ingest_llamacpp(
            prom_busy,
            [{"id": 0, "id_task": 9, "is_processing": True, "n_ctx": 131072,
              "n_prompt_tokens": 55560, "n_prompt_tokens_processed": 53512, "next_token": [{"n_decoded": 0}]}],
            now=2015.0,
        )
        self.assertAlmostEqual(tr2.snapshot()["live"]["prompt_tps"], 136.5, delta=1.0)

    def test_llamacpp_prefill_with_prefix_cache_and_slots_fallback(self) -> None:
        tr = metrics.Tracker()
        prom = "llamacpp:requests_processing 1\nllamacpp:n_tokens_max 131072\n"
        # 60K cached + 10K newly processed = 70K / 90K = 0.78 progress
        tr.ingest_log_line(
            "1.00.000.000 I slot print_timing: id 0 | task 42 | prompt processing, "
            "n_tokens = 10000, progress = 0.78, t = 40.00 s / 250.00 tokens per second",
            now=3000.0,
        )
        tr.ingest_llamacpp(
            prom,
            [{"id": 0, "id_task": 42, "is_processing": True, "n_ctx": 131072,
              "n_prompt_tokens": 72048, "n_prompt_tokens_processed": 10000, "n_prompt_tokens_cache": 60000,
              "next_token": [{"n_decoded": 0}]}],
            now=3000.5,
        )
        snap = tr.snapshot()
        self.assertEqual(snap["live"]["prefill_progress"], 0.78)
        self.assertEqual(snap["live"]["prefill_done"], 70000)
        self.assertAlmostEqual(snap["live"]["prefill_total"], 89744, delta=600)
        self.assertAlmostEqual(snap["live"]["prompt_tps"], 250.0, delta=0.5)
        self.assertAlmostEqual(snap["live"]["prefill_eta_s"], 78.5, delta=4.0)

        # Fallback when `/slots` is omitted (None) still exposes log progress & speed
        tr.ingest_llamacpp(prom, None, now=3001.5)
        snap2 = tr.snapshot()
        self.assertEqual(snap2["live"]["activity"], "prefill")
        self.assertEqual(snap2["live"]["prefill_progress"], 0.78)
        self.assertAlmostEqual(snap2["live"]["prompt_tps"], 250.0, delta=0.5)

    def test_basalt_strata_and_q27_prefill_progress_metadata_and_dashboard_elements(self) -> None:
        # 1. Basalt active prefill
        tr = metrics.Tracker()
        tr.ingest_basalt(
            "basalt_requests_running 1\nbasalt_prefill_tokens_per_second 2000\n",
            [{"id": 0, "state": "prefill", "n_ctx": 262144, "prompt_tokens": 80000, "prefill_done": 40000, "reused": 10000, "generated": 0}],
            now=100.0,
        )
        b_snap = tr.snapshot()
        self.assertEqual(b_snap["live"]["activity"], "prefill")
        self.assertEqual(b_snap["live"]["prefill_progress"], 0.5)
        self.assertEqual(b_snap["live"]["prefill_done"], 40000)
        self.assertEqual(b_snap["live"]["prefill_total"], 80000)
        self.assertFalse(b_snap["live"]["prefill_total_approx"])
        self.assertAlmostEqual(b_snap["live"]["prefill_eta_s"], 20.0, delta=0.5)
        self.assertEqual(b_snap["seqs"][0]["prefill_progress"], 0.5)

        # 2. Strata active prefill (reading state fallback without per-slot prompt_read)
        tr.reset()
        tr.ingest_strata(
            "vllm:num_requests_running 1\nstrata:live_prefill_tok_s_mean 1000\n",
            None,
            json_metrics={"live": {"state": "reading", "prompt_tokens": 50000, "prompt_read": 34000, "prefill_tok_s_mean": 1000.0}},
            now=200.0,
        )
        s_snap = tr.snapshot()
        self.assertEqual(s_snap["live"]["activity"], "prefill")
        self.assertEqual(s_snap["live"]["prefill_progress"], 0.68)
        self.assertEqual(s_snap["live"]["prefill_done"], 34000)
        self.assertEqual(s_snap["live"]["prefill_total"], 50000)
        self.assertAlmostEqual(s_snap["live"]["prefill_eta_s"], 16.0, delta=0.5)

        # 3. q27 active prefill from tick.seqs
        tr.reset()
        tr.ingest_q27(
            "q27:num_requests_running 1\nq27:prefill_tokens_total 0\n",
            {"tick": {"seqs": [{"rid": "req_1", "state": "running", "phase": "prefill", "prompt": 20000, "fed": 8000, "out": 0}]}},
            now=300.0,
        )
        tr.ingest_q27(
            "q27:num_requests_running 1\nq27:prefill_tokens_total 4000\n",
            {"tick": {"seqs": [{"rid": "req_1", "state": "running", "phase": "prefill", "prompt": 20000, "fed": 12000, "out": 0}]}},
            now=301.0,
        )
        q_snap = tr.snapshot()
        self.assertEqual(q_snap["live"]["activity"], "prefill")
        self.assertEqual(q_snap["live"]["prefill_progress"], 0.6)
        self.assertEqual(q_snap["live"]["prefill_done"], 12000)
        self.assertEqual(q_snap["live"]["prefill_total"], 20000)
        self.assertAlmostEqual(q_snap["live"]["prompt_tps"], 4000.0, delta=1.0)
        self.assertAlmostEqual(q_snap["live"]["prefill_eta_s"], 2.0, delta=0.2)
        self.assertEqual(q_snap["seqs"][0]["prefill_progress"], 0.6)

        # 4. Dashboard HTML contains dedicated live prefill progress UI elements
        html = dashboard_source()
        for marker in ("id=\"prefillStrip\"", "id=\"kpiPrefillTrack\"", "id=\"kpiPrefillBar\"", "prefill_progress", "prefill_eta_s"):
            self.assertIn(marker, html)

    def _setup_agent_dirs(self, root: Path) -> tuple[Path, Path, Path, Path, Path]:
        t3_dir = root / ".t3"
        t3_dir.mkdir(parents=True, exist_ok=True)
        oc_file = root / "xdg_config" / "opencode" / "opencode.json"
        pi_file = root / ".pi" / "agent" / "models.json"
        pi_file.parent.mkdir(parents=True, exist_ok=True)
        dsh_dir = root / ".dsh"
        (dsh_dir / "profiles" / "desktop").mkdir(parents=True, exist_ok=True)
        (dsh_dir / "profiles" / "desktop" / "cordis.patch.yml").write_text(DSH_PATCH, encoding="utf-8")
        vscode_dir = root / "AppData" / "Code" / "User"
        vscode_dir.mkdir(parents=True, exist_ok=True)
        return t3_dir, oc_file, pi_file, dsh_dir, vscode_dir

    def test_route_registration_in_t3_backends_is_opt_in_and_idempotent(self):
        from ai_station.routing import ALIASES
        with isolated_env() as root:
            t3, oc, pi, _, _ = self._setup_agent_dirs(root)
            aliases = [dict(id=alias, context=65536, reasoning=True, vision=True) for alias in ALIASES]
            kwargs = dict(opencode_file=oc, pi_file=pi, t3_dir=t3, aliases=aliases)
            clients.sync_agents(Config(agents=[]), "qwen4-basalt", 65536, **kwargs)
            self.assertFalse(oc.exists() or pi.exists())
            cfg = Config(agents=["t3code"])
            for _ in range(2):
                result = clients.sync_agents(cfg, "qwen4-basalt", 65536, **kwargs)
                self.assertTrue(result[0]["ok"])
            models = json.loads(oc.read_text())["provider"]["ai-station"]["models"]
            self.assertTrue(set(ALIASES) <= models.keys())
            self.assertNotIn("variants", models["station/coding"])
            self.assertTrue(models["station/vision"]["attachment"])
            entries = json.loads(pi.read_text())["providers"]["ai-station"]["models"]
            self.assertEqual(len(entries), 7)
            self.assertEqual([m["id"] for m in entries[1:]], list(ALIASES))
            self.assertFalse(entries[1]["compat"]["supportsReasoningEffort"])
            self.assertFalse((t3 / "userdata" / "providers.json").exists())

    def test_coding_agents_strictly_opt_in(self) -> None:
        with isolated_env() as root:
            cfg_empty = Config(agents=[])
            res = clients.sync_agents(cfg_empty, "qwen4-basalt", 1_048_576)
            self.assertEqual(res, [])
            self.assertFalse((root / "xdg_config" / "opencode" / "opencode.json").exists())
            self.assertFalse((root / ".pi" / "agent" / "models.json").exists())
            self.assertFalse((root / ".t3" / "userdata" / "providers.json").exists())
            self.assertFalse((root / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml").exists())
            self.assertFalse((root / "AppData" / "Code" / "User" / "chatLanguageModels.json").exists())

    def test_qwen4_basalt_and_gguf_reasoning_levels_across_all_agents(self) -> None:
        with isolated_env() as root:
            t3_dir, oc_file, pi_file, dsh_dir, vscode_dir = self._setup_agent_dirs(root)
            # Pre-seed an unrelated Copilot custom endpoint and a legacy v1.0.1 OpenCode/Pi config
            (vscode_dir / "chatLanguageModels.json").write_text(
                json.dumps([{"name": "llamacpp", "vendor": "customendpoint", "models": [{"id": "x"}]}], indent=2),
                encoding="utf-8",
            )
            oc_file.parent.mkdir(parents=True, exist_ok=True)
            oc_file.write_text(
                json.dumps(
                    {
                        "provider": {
                            "ai-station": {
                                "npm": "@ai-sdk/openai-compatible",
                                "name": "AI Station",
                                "options": {
                                    "baseURL": "http://127.0.0.1:8003/v1",
                                    "apiKey": "local-ai-station",
                                    "headersTimeout": 21_600_000,
                                },
                                "models": {
                                    "qwen4-35b-a3b-basalt": {
                                        "options": {"reasoningEffort": "medium"},
                                        "variants": {
                                            "medium": {"reasoningEffort": "medium"},
                                            "low": {"reasoningEffort": "low", "temperature": 0.6},
                                            "my-custom": {"reasoningEffort": "xhigh"},
                                        },
                                    }
                                },
                            }
                        }
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            pi_file.write_text(
                json.dumps(
                    {
                        "providers": {
                            "ai-station": {
                                "baseUrl": "http://127.0.0.1:8003/v1",
                                "api": "openai-completions",
                                "apiKey": "!AI_STATION_API_KEY",
                                "models": [],
                            }
                        }
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            cfg = Config(agents=["t3code", "opencode", "pi", "deepseek", "copilot"], vision=True)
            res = clients.sync_agents(
                cfg,
                "qwen4-basalt",
                1_048_576,
                opencode_file=oc_file,
                pi_file=pi_file,
                t3_dir=t3_dir,
                deepseek_dir=dsh_dir,
                copilot_folders=[vscode_dir],
            )
            by_id = {r["id"]: r for r in res}
            self.assertTrue(all(r["ok"] for r in res), res)
            self.assertEqual(by_id["t3code"]["detail"], "through OpenCode and Pi")
            # T3 Code never writes a fake providers.json
            self.assertFalse((t3_dir / "userdata" / "providers.json").exists())

            # OpenCode: migrated headerTimeout, dropped local-ai-station, Qwen4 levels (off/low/high/xhigh, NO medium)
            oc = json.loads(oc_file.read_text(encoding="utf-8"))
            oc_opts = oc["provider"]["ai-station"]["options"]
            self.assertEqual(oc_opts["headerTimeout"], 21_600_000)
            self.assertNotIn("headersTimeout", oc_opts)
            self.assertNotIn("apiKey", oc_opts)
            oc_m = oc["provider"]["ai-station"]["models"]["qwen4-35b-a3b-basalt"]
            self.assertTrue(oc_m["reasoning"])
            self.assertTrue(oc_m["attachment"])
            self.assertEqual(oc_m["modalities"], {"input": ["text", "image"], "output": ["text"]})
            self.assertEqual(oc_m["options"]["reasoningEffort"], "high")
            self.assertEqual(list(oc_m["variants"]), ["off", "low", "high", "xhigh", "my-custom"])
            self.assertEqual(oc_m["variants"]["off"], {"reasoningEffort": "none"})
            self.assertEqual(oc_m["variants"]["low"], {"reasoningEffort": "low", "temperature": 0.6})
            self.assertEqual(oc_m["variants"]["high"], {"reasoningEffort": "high"})
            self.assertEqual(oc_m["variants"]["xhigh"], {"reasoningEffort": "xhigh"})
            self.assertNotIn("medium", oc_m["variants"])

            # Pi: exact Qwen4 thinkingLevelMap + provider & model compat + cleaned apiKey
            pi = json.loads(pi_file.read_text(encoding="utf-8"))
            pi_prov = pi["providers"]["ai-station"]
            self.assertEqual(pi_prov["apiKey"], "local")
            self.assertEqual(
                pi_prov["compat"],
                {
                    "supportsReasoningEffort": True,
                    "supportsDeveloperRole": True,
                    "maxTokensField": "max_tokens",
                    "supportsStore": False,
                    "thinkingFormat": "openai",
                },
            )
            pi_m = pi_prov["models"][0]
            self.assertEqual(pi_m["id"], "qwen4-35b-a3b-basalt")
            self.assertEqual(
                pi_m["thinkingLevelMap"],
                {
                    "off": "none",
                    "minimal": None,
                    "low": "low",
                    "medium": None,
                    "high": "high",
                    "xhigh": "xhigh",
                    "max": None,
                },
            )
            self.assertEqual(pi_m["compat"], pi_prov["compat"])

            # Copilot: chatLanguageModels.json preserves existing group & writes exact Qwen4 efforts
            cp = json.loads((vscode_dir / "chatLanguageModels.json").read_text(encoding="utf-8"))
            self.assertEqual(cp[0]["name"], "llamacpp")
            self.assertEqual(cp[1]["name"], "AI Station")
            cp_m = cp[1]["models"][0]
            self.assertEqual(cp_m["id"], "qwen4-35b-a3b-basalt")
            self.assertEqual(cp_m["url"], "http://127.0.0.1:8003/v1/chat/completions")
            self.assertTrue(cp_m["thinking"])
            self.assertEqual(cp_m["supportsReasoningEffort"], ["none", "low", "high", "xhigh"])
            self.assertEqual(cp_m["reasoningEffortFormat"], "chat-completions")

            # DeepSeek Harness: cordis.patch.yml + .env
            dsh_text = (dsh_dir / "profiles" / "desktop" / "cordis.patch.yml").read_text(encoding="utf-8")
            self.assertIn("ai-station:", dsh_text)
            self.assertIn("lmstudio:", dsh_text)
            self.assertIn("reasoning: high", dsh_text)
            self.assertIn('"off": none', dsh_text)
            self.assertNotIn("medium:", dsh_text)
            self.assertEqual((dsh_dir / ".env").read_text(encoding="utf-8"), "AI_STATION_API_KEY=local\n")
            dsh_providers = self._assert_valid_cordis_yaml(
                dsh_text,
                expected_ids=["ui-settings-general", "llm-pi-ai", "agent-default-model"],
                expect_siblings=("lmstudio",),
            )
            self.assertEqual(dsh_providers["ai-station"]["reasoning"], "high")
            if yaml is not None:
                parsed = yaml.safe_load(dsh_text)
                providers = next(e for e in parsed if e["id"] == "llm-pi-ai")["config"]["providers"]
                dsh_own = providers["ai-station"]
                self.assertEqual(dsh_own["reasoning"], "high")
                self.assertEqual(
                    dsh_own["models"][0]["reasoningEfforts"],
                    {"off": "none", "low": "low", "high": "high", "xhigh": "xhigh"},
                )

            # Second sync is strictly idempotent (no 'changed' flag)
            res2 = clients.sync_agents(
                cfg,
                "qwen4-basalt",
                1_048_576,
                opencode_file=oc_file,
                pi_file=pi_file,
                t3_dir=t3_dir,
                deepseek_dir=dsh_dir,
                copilot_folders=[vscode_dir],
            )
            self.assertFalse(any(r.get("changed") for r in res2))

            # Switching to llama.cpp Qwen4 Q4 adds qwen4-35b-a3b with identical Qwen4 levels while keeping Basalt entry
            clients.sync_agents(
                cfg,
                "qwen4-q4",
                1_048_576,
                opencode_file=oc_file,
                pi_file=pi_file,
                t3_dir=t3_dir,
                deepseek_dir=dsh_dir,
                copilot_folders=[vscode_dir],
            )
            oc2 = json.loads(oc_file.read_text(encoding="utf-8"))
            self.assertIn("qwen4-35b-a3b-basalt", oc2["provider"]["ai-station"]["models"])
            self.assertEqual(
                list(oc2["provider"]["ai-station"]["models"]["qwen4-35b-a3b"]["variants"]),
                ["off", "low", "high", "xhigh"],
            )

    def test_qwen38_inkling_gemma4_and_local_gguf_reasoning_levels(self) -> None:
        with isolated_env() as root:
            t3_dir, oc_file, pi_file, dsh_dir, vscode_dir = self._setup_agent_dirs(root)
            kw = dict(
                opencode_file=oc_file,
                pi_file=pi_file,
                t3_dir=t3_dir,
                deepseek_dir=dsh_dir,
                copilot_folders=[vscode_dir],
            )
            cfg = Config(agents=["t3code", "opencode", "pi", "deepseek", "copilot"], reasoning_effort="low")

            # 1. Qwen 3.8 (q27): off/low/medium/xhigh, NO high, supportsDeveloperRole=False, plus subagent
            clients.sync_agents(cfg, "qwen38-gittensor", 262_144, subagent_ctx=65_536, **kw)
            oc = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["ai-station"]["models"]
            self.assertEqual(list(oc["qwen38-gittensor-dflash"]["variants"]), ["off", "low", "medium", "xhigh"])
            self.assertEqual(oc["qwen38-gittensor-dflash"]["options"]["reasoningEffort"], "medium")
            self.assertIn("qwen38-gittensor-dflash-subagent", oc)
            pi = json.loads(pi_file.read_text(encoding="utf-8"))["providers"]["ai-station"]
            self.assertFalse(pi["compat"]["supportsDeveloperRole"])
            q38_pi = next(m for m in pi["models"] if m["id"] == "qwen38-gittensor-dflash")
            self.assertIsNone(q38_pi["thinkingLevelMap"]["high"])
            self.assertEqual(q38_pi["thinkingLevelMap"]["medium"], "medium")
            cp = json.loads((vscode_dir / "chatLanguageModels.json").read_text(encoding="utf-8"))[0]["models"]
            q38_cp = next(m for m in cp if m["id"] == "qwen38-gittensor-dflash")
            self.assertEqual(q38_cp["supportsReasoningEffort"], ["none", "low", "medium", "xhigh"])

            # 2. Inkling 2 Mini: all 7 levels, default from config.reasoning_effort ("low"), supportsDeveloperRole=False
            clients.sync_agents(cfg, "iq3-dflash2", 131_072, **kw)
            oc = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["ai-station"]["models"]
            ink_oc = oc["inkling-2-mini"]
            self.assertEqual(
                list(ink_oc["variants"]),
                ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
            )
            self.assertEqual(ink_oc["options"]["reasoningEffort"], "low")
            pi = json.loads(pi_file.read_text(encoding="utf-8"))["providers"]["ai-station"]
            self.assertFalse(pi["compat"]["supportsDeveloperRole"])
            ink_pi = next(m for m in pi["models"] if m["id"] == "inkling-2-mini")
            self.assertEqual(ink_pi["thinkingLevelMap"]["off"], "none")
            self.assertEqual(ink_pi["thinkingLevelMap"]["minimal"], "minimal")
            self.assertEqual(ink_pi["thinkingLevelMap"]["high"], "high")
            self.assertEqual(ink_pi["thinkingLevelMap"]["max"], "max")
            cp = json.loads((vscode_dir / "chatLanguageModels.json").read_text(encoding="utf-8"))[0]["models"]
            ink_cp = next(m for m in cp if m["id"] == "inkling-2-mini")
            self.assertEqual(
                ink_cp["supportsReasoningEffort"],
                ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
            )

            # 3. Gemma 4: boolean thinking only (supportsReasoningEffort=False, NO variants / thinkingLevelMap)
            clients.sync_agents(cfg, "gemma4-31b-q4xl-32g", 131_072, **kw)
            oc = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["ai-station"]["models"]
            g4_oc = oc["gemma-4"]
            self.assertTrue(g4_oc["reasoning"])
            self.assertNotIn("variants", g4_oc)
            self.assertNotIn("options", g4_oc)
            pi = json.loads(pi_file.read_text(encoding="utf-8"))["providers"]["ai-station"]
            self.assertFalse(pi["compat"]["supportsReasoningEffort"])
            self.assertTrue(pi["compat"]["supportsDeveloperRole"])
            self.assertNotIn("thinkingFormat", pi["compat"])
            g4_pi = next(m for m in pi["models"] if m["id"] == "gemma-4")
            self.assertNotIn("thinkingLevelMap", g4_pi)
            self.assertFalse(g4_pi["compat"]["supportsReasoningEffort"])
            cp = json.loads((vscode_dir / "chatLanguageModels.json").read_text(encoding="utf-8"))[0]["models"]
            g4_cp = next(m for m in cp if m["id"] == "gemma-4")
            self.assertTrue(g4_cp["thinking"])
            self.assertNotIn("supportsReasoningEffort", g4_cp)
            self.assertNotIn("reasoningEffortFormat", g4_cp)
            dsh_text = (dsh_dir / "profiles" / "desktop" / "cordis.patch.yml").read_text(encoding="utf-8")
            self.assertIn("supportsReasoningEffort: false", dsh_text)
            self.assertNotIn("reasoningEfforts:", dsh_text)

            # 4. Local GGUFs: non-reasoning generic GGUF vs local Qwen4 GGUF
            lib = LocalLibrary(
                targets=[
                    {
                        "id": "local:custom-llama",
                        "path": str(root / "custom-llama.gguf"),
                        "filename": "custom-llama.gguf",
                        "name": "Custom Llama 8B",
                        "architecture": "llama",
                        "model_family": "local",
                        "has_enable_thinking": False,
                        "has_reasoning_effort": False,
                        "has_developer_role": False,
                        "bytes": 4_000_000_000,
                        "geometry": {"context_length": 32768},
                    },
                    {
                        "id": "local:custom-qwen4",
                        "path": str(root / "custom-qwen4.gguf"),
                        "filename": "custom-qwen4.gguf",
                        "name": "Custom Qwen4 Fine-tune",
                        "architecture": "qwen4moe",
                        "model_family": "qwen4",
                        "has_enable_thinking": True,
                        "has_reasoning_effort": True,
                        "has_developer_role": True,
                        "bytes": 36_000_000_000,
                        "geometry": {"context_length": 262144},
                    },
                ]
            )
            clients.sync_agents(cfg, "local:custom-llama", 32768, library=lib, **kw)
            oc = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["ai-station"]["models"]
            self.assertFalse(oc["custom-llama"]["reasoning"])
            self.assertNotIn("variants", oc["custom-llama"])

            clients.sync_agents(cfg, "local:custom-qwen4", 262144, library=lib, **kw)
            oc = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["ai-station"]["models"]
            self.assertEqual(list(oc["custom-qwen4"]["variants"]), ["off", "low", "high", "xhigh"])
            self.assertEqual(oc["custom-qwen4"]["options"]["reasoningEffort"], "high")

    def test_t3code_only_does_not_create_missing_pi_and_guards_plaintext_secrets(self) -> None:
        with isolated_env() as root:
            t3_dir = root / ".t3"
            t3_dir.mkdir()
            oc_file = root / "xdg_config" / "opencode" / "opencode.json"
            pi_file = root / "missing_pi" / "models.json"
            cfg = Config(agents=["t3code"])
            res = clients.sync_agents(cfg, "qwen4-basalt", 1_048_576, opencode_file=oc_file, pi_file=pi_file, t3_dir=t3_dir)
            self.assertEqual(len(res), 1)
            self.assertTrue(res[0]["ok"])
            self.assertEqual(res[0]["detail"], "through OpenCode")
            self.assertTrue(oc_file.is_file())
            self.assertFalse(pi_file.exists())

            # Plaintext credential in another OpenCode provider stops rewrite
            secret_doc = json.dumps({"provider": {"cloud": {"options": {"apiKey": "sk-live-secret"}}}})
            oc_file.write_text(secret_doc, encoding="utf-8")
            res2 = clients.sync_agents(Config(agents=["opencode"]), "qwen4-basalt", 1_048_576, opencode_file=oc_file)
            self.assertFalse(res2[0]["ok"])
            self.assertEqual(oc_file.read_text(encoding="utf-8"), secret_doc)

    def test_basalt_dedup_and_peaks_reset_after_engine_restart(self) -> None:
        tr = metrics.Tracker()
        jm1 = {
            "totals": {"requests": 5, "written": 2000, "prompt": 5000, "reused": 1000},
            "best": {"decode": {"tok_s": 210.0}, "prefill": {"tok_s": 4000.0}},
            "requests": [
                {"id": "req_001", "time": 1700000001.0, "slot": 0, "prompt_tokens": 1000, "reused": 0, "output_tokens": 400, "decode_tok_s": 180.0},
            ],
        }
        tr.ingest_basalt("basalt_generation_tokens_total 2000\n", json_metrics=jm1, now=1000.0)
        self.assertEqual(len(tr.snapshot()["requests"]), 1)
        self.assertEqual(tr.snapshot()["totals"]["peak_gen_tps"], 210.0)

        # Simulate external Basalt restart: counters reset and request ID "req_001" is reused
        jm2 = {
            "totals": {"requests": 1, "written": 150, "prompt": 600, "reused": 0},
            "best": {"decode": {"tok_s": 145.0}, "prefill": {"tok_s": 2500.0}},
            "requests": [
                {"id": "req_001", "time": 1700000500.0, "slot": 0, "prompt_tokens": 600, "reused": 0, "output_tokens": 150, "decode_tok_s": 145.0},
            ],
        }
        tr.ingest_basalt("basalt_generation_tokens_total 150\n", json_metrics=jm2, now=1010.0)
        snap = tr.snapshot()
        self.assertEqual(len(snap["requests"]), 2)
        self.assertEqual(snap["requests"][0]["gen_tokens"], 150)
        self.assertEqual(snap["totals"]["peak_gen_tps"], 180.0)  # re-baselined from 210.0 -> max of remaining reqs/best

    def _assert_valid_cordis_yaml(
        self,
        text: str,
        *,
        expected_ids: list[str] | None = None,
        expect_provider: str = "ai-station",
        expect_siblings: tuple[str, ...] = (),
    ) -> dict[str, dict[str, str]]:
        """Stdlib-only structural validator for cordis.patch.yml sequence items & block indentation."""
        lines = text.splitlines()
        self.assertTrue(text.endswith("\n"), "cordis.patch.yml must end with a newline")

        item_starts: list[int] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent == 0:
                self.assertTrue(
                    line == "-" or line.startswith("- "),
                    f"Top-level non-sequence line at {idx + 1}: {line!r}",
                )
                item_starts.append(idx)
            else:
                self.assertTrue(
                    item_starts,
                    f"Indented line before first sequence item at {idx + 1}: {line!r}",
                )

        self.assertTrue(item_starts, "Expected at least one top-level YAML sequence item")

        parsed_items: list[dict] = []
        for pos, start in enumerate(item_starts):
            stop = item_starts[pos + 1] if pos + 1 < len(item_starts) else len(lines)
            top_keys: dict[str, tuple[int, str]] = {}
            for idx in range(start, stop):
                line = lines[idx]
                if not clients._meaningful(line):
                    continue
                found = clients._key_at(line)
                if found and found[0] == 2:
                    key, val = found[1], found[2].strip("'\"")
                    self.assertNotIn(
                        key,
                        top_keys,
                        f"Duplicate key {key!r} in sequence item starting at line {start + 1}:\n{text}",
                    )
                    top_keys[key] = (idx, val)
            parsed_items.append({"start": start, "stop": stop, "keys": top_keys})

        item_ids = [item["keys"]["id"][1] for item in parsed_items if "id" in item["keys"]]
        if expected_ids is not None:
            self.assertEqual(item_ids, expected_ids)
        self.assertEqual(item_ids.count("llm-pi-ai"), 1, f"Expected exactly one llm-pi-ai entry:\n{text}")

        llm_item = next(item for item in parsed_items if item["keys"].get("id", (None, ""))[1] == "llm-pi-ai")
        self.assertIn("config", llm_item["keys"])
        cfg_idx = llm_item["keys"]["config"][0]
        cfg_line = lines[cfg_idx]
        if cfg_idx == llm_item["start"]:
            self.assertTrue(cfg_line.startswith("- config:"), f"Expected '- config:' on item start line, got {cfg_line!r}")
        else:
            self.assertEqual(cfg_line, "  config:")
        cfg_end = clients._block_end(lines, cfg_idx, 2, llm_item["stop"])
        inner = clients._child_indent(lines, cfg_idx, cfg_end, 2)
        self.assertGreater(inner, 2)
        prov_idx = clients._find_key(lines, cfg_idx + 1, cfg_end, inner, "providers")
        self.assertIsNotNone(prov_idx, f"Missing 'providers:' under config:\n{text}")
        prov_end = clients._block_end(lines, prov_idx, inner, llm_item["stop"])
        child = clients._child_indent(lines, prov_idx, prov_end, inner)
        self.assertGreater(child, inner)

        providers_found: dict[str, dict[str, str]] = {}
        for idx in range(prov_idx + 1, prov_end):
            line = lines[idx]
            if not clients._meaningful(line):
                continue
            found = clients._key_at(line)
            if found and found[0] == child:
                pname = found[1]
                p_end = clients._block_end(lines, idx, child, prov_end)
                fields: dict[str, str] = {}
                for sub in range(idx + 1, p_end):
                    if not clients._meaningful(lines[sub]):
                        continue
                    self.assertGreater(
                        clients._indent(lines[sub]),
                        child,
                        f"Under-indented line in provider {pname!r} at {sub + 1}: {lines[sub]!r}",
                    )
                    sf = clients._key_at(lines[sub])
                    if sf and sf[0] == child + 2:
                        fields[sf[1]] = sf[2].strip("'\"")
                providers_found[pname] = fields

        self.assertIn(expect_provider, providers_found, f"Missing provider {expect_provider!r}:\n{text}")
        for sib in expect_siblings:
            self.assertIn(sib, providers_found, f"Lost sibling provider {sib!r}:\n{text}")
        return providers_found

    def test_apply_deepseek_preserves_sequence_marker_on_config_first_and_inline_comments(self) -> None:
        provider = clients.deepseek_provider(
            Config(),
            [{"id": "qwen4-35b-a3b-basalt", "name": "Qwen4 (AI Station)", "context": 131_072, "output": OUTPUT_LIMIT, "vision": False}],
            clients.family_compat("qwen4"),
        )

        # Case 1: `- config:` is the first key on the sequence item line (empty `{}` and populated block)
        for sample, siblings in (
            (
                "- id: ui-settings-general\n"
                "  config:\n"
                "    welcomeNoticeVersion: 2026-08-13.1\n"
                "- config: {}\n"
                "  id: llm-pi-ai\n"
                '  name: "@deepseek-ai/dsh-llm-pi-ai"\n',
                (),
            ),
            (
                "- config:\n"
                "    providers:\n"
                "      lmstudio:\n"
                "        displayName: LM Studio\n"
                "  id: llm-pi-ai\n",
                ("lmstudio",),
            ),
        ):
            updated = clients.apply_deepseek(sample, provider)
            expected_ids = ["ui-settings-general", "llm-pi-ai"] if "ui-settings-general" in sample else ["llm-pi-ai"]
            providers = self._assert_valid_cordis_yaml(
                updated, expected_ids=expected_ids, expect_siblings=siblings,
            )
            self.assertEqual(providers["ai-station"]["displayName"], "AI Station")
            # Idempotent on second apply
            self.assertEqual(clients.apply_deepseek(updated, provider), updated)
            if yaml is not None:
                parsed = yaml.safe_load(updated)
                self.assertEqual([e["id"] for e in parsed], expected_ids)
                llm = next(e for e in parsed if e["id"] == "llm-pi-ai")
                self.assertIn("ai-station", llm["config"]["providers"])

        # Case 2: inline `# comments` on `- id: llm-pi-ai # note` and empty block comments must not duplicate entries
        commented = (
            "- id: llm-pi-ai # user note\n"
            '  name: "@deepseek-ai/dsh-llm-pi-ai" # plugin package\n'
            "  config: {} # empty block\n"
        )
        updated_commented = clients.apply_deepseek(commented, provider)
        self._assert_valid_cordis_yaml(updated_commented, expected_ids=["llm-pi-ai"])
        self.assertIn("- id: llm-pi-ai # user note", updated_commented)
        self.assertEqual(clients.apply_deepseek(updated_commented, provider), updated_commented)
        if yaml is not None:
            parsed = yaml.safe_load(updated_commented)
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["id"], "llm-pi-ai")
            self.assertIn("ai-station", parsed[0]["config"]["providers"])

        # Quoted hash inside string is preserved while trailing unquoted comment is stripped
        self.assertEqual(clients._key_at('  url: "http://example.com/#frag" # trailing'), (2, "url", '"http://example.com/#frag"'))
        self.assertEqual(clients._key_at("  id: llm-pi-ai # inline"), (2, "id", "llm-pi-ai"))
        self.assertEqual(clients._key_at("  tag: foo#bar # trailing"), (2, "tag", "foo#bar"))

    def test_opencode_cleans_stale_strata_fields_when_switching_shared_api_model_id(self) -> None:
        with isolated_env() as root:
            oc_file = root / "xdg_config" / "opencode" / "opencode.json"
            oc_file.parent.mkdir(parents=True, exist_ok=True)
            oc_file.write_text(
                json.dumps({
                    "provider": {
                        "ai-station": {
                            "options": {"baseURL": "http://127.0.0.1:8003/v1"},
                            "models": {
                                "muse-glimmer-1.5": {
                                    "variants": {
                                        "low": {"reasoningEffort": "low", "temperature": 0.6},
                                        "my-custom": {"reasoningEffort": "high", "temperature": 0.4},
                                    }
                                }
                            },
                        }
                    }
                }),
                encoding="utf-8",
            )
            cfg = Config(agents=["opencode"])

            # 1. Sync Strata Muse (shares api_model_id = "muse-glimmer-1.5")
            res_strata = clients.sync_agents(cfg, "muse-glimmer-strata-iq3s", 131_072, opencode_file=oc_file)
            self.assertTrue(res_strata[0]["ok"], res_strata)
            strata_m = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["ai-station"]["models"]["muse-glimmer-1.5"]
            self.assertEqual(strata_m["limit"], {"context": 131_072, "input": 126_976, "output": 16_384})
            self.assertEqual(strata_m["variants"]["budget"], {"reasoning_budget_tokens": 4096})
            self.assertEqual(strata_m["variants"]["low"]["reasoning_budget_tokens"], 2048)
            self.assertEqual(strata_m["variants"]["low"]["temperature"], 0.6)
            self.assertEqual(strata_m["variants"]["my-custom"], {"reasoningEffort": "high", "temperature": 0.4})

            # 2. Switch to llama.cpp Muse (same api_model_id = "muse-glimmer-1.5")
            res_llama = clients.sync_agents(cfg, "muse-glimmer-official-q4", 262_144, opencode_file=oc_file)
            self.assertTrue(res_llama[0]["ok"], res_llama)
            llama_m = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["ai-station"]["models"]["muse-glimmer-1.5"]
            self.assertNotIn("budget", llama_m["variants"])
            self.assertEqual(llama_m["variants"]["my-custom"], {"reasoningEffort": "high", "temperature": 0.4})
            self.assertNotIn("reasoning_budget_tokens", llama_m["variants"]["low"])
            self.assertEqual(llama_m["variants"]["low"]["temperature"], 0.6)
            self.assertNotIn("input", llama_m["limit"])
            self.assertEqual(llama_m["limit"], {"context": 262_144, "output": OUTPUT_LIMIT})

            # 3. User-customized limit.output is preserved across Strata -> llama.cpp switch
            oc_doc = json.loads(oc_file.read_text(encoding="utf-8"))
            oc_doc["provider"]["ai-station"]["models"]["muse-glimmer-1.5"]["limit"]["output"] = 12_345
            oc_file.write_text(json.dumps(oc_doc), encoding="utf-8")
            clients.sync_agents(cfg, "muse-glimmer-strata-iq3s", 131_072, opencode_file=oc_file)
            clients.sync_agents(cfg, "muse-glimmer-official-q4", 262_144, opencode_file=oc_file)
            preserved = json.loads(oc_file.read_text(encoding="utf-8"))["provider"]["ai-station"]["models"]["muse-glimmer-1.5"]
            self.assertNotIn("input", preserved["limit"])
            self.assertEqual(preserved["limit"], {"context": 262_144, "output": 12_345})

    def test_transient_metrics_poll_failure_causes_no_false_restart_spikes_or_duplicates(self) -> None:
        # 1. q27: transient /metrics returning "" while /ui/state succeeds must NOT trigger false restart,
        #         must NOT duplicate request history, and must NOT produce 10,000+ tok/s spikes on recovery.
        tr = metrics.Tracker()
        ui_log = [
            {
                "kind": "done",
                "n": 1,
                "t": 1700000010.0,
                "rec": {
                    "prompt_tokens": 4000,
                    "cached_tokens": 2000,
                    "computed_tokens": 2000,
                    "completion_tokens": 200,
                    "ttft": 0.4,
                    "prefill_s": 0.4,
                    "decode_s": 1.6,
                    "total": 2.0,
                    "steps": 50,
                    "drafted": 150,
                    "draft_accepted": 100,
                    "reason": "stop",
                },
            }
        ]
        ui_state = {
            "tick": {"seqs": [{"rid": "req_2", "state": "decode", "prompt": 4000, "fed": 4000, "out": 100}]},
            "log": ui_log,
        }
        tr.ingest_q27(
            "q27:num_requests_running 1\nq27:generation_tokens_total 50000\n",
            ui_state,
            now=3000.0,
        )
        tr.ingest_q27(
            "q27:num_requests_running 1\nq27:generation_tokens_total 50150\n",
            ui_state,
            now=3001.0,
        )
        # Transient /metrics outage: prom == "", /ui/state still succeeds
        tr.ingest_q27("", ui_state, now=3002.0)
        # Recovery: /metrics returns updated counter (+300 tokens over 2s -> 150 tok/s, NEVER 50,300 tok/s!)
        tr.ingest_q27(
            "q27:num_requests_running 1\nq27:generation_tokens_total 50300\n",
            ui_state,
            now=3003.0,
        )
        snap = tr.snapshot()
        self.assertEqual(len(snap["requests"]), 1)
        self.assertEqual(snap["requests"][0]["id"], "q_0001")
        self.assertAlmostEqual(snap["live"]["gen_tps"], 100.0, delta=0.5)
        self.assertLessEqual(snap["totals"]["peak_gen_tps"], 150.0)
        self.assertTrue(all(pt["gen"] <= 150.0 for pt in snap["history"]))

        # Unclamped anomalous jump (> MAX_DECODE_TPS) is clamped to 0.0 and never poisons peak/history
        tr.ingest_q27(
            "q27:num_requests_running 1\nq27:generation_tokens_total 120000\n",
            ui_state,
            now=3003.5,
        )
        snap_clamped = tr.snapshot()
        self.assertEqual(snap_clamped["live"]["gen_tps"], 0.0)
        self.assertLessEqual(snap_clamped["totals"]["peak_gen_tps"], 150.0)

        # Genuine q27 restart (valid prom with lower counter) resets peaks & ingests new session log n=1 immediately
        new_ui = {
            "tick": {"seqs": []},
            "log": [
                {
                    "kind": "done",
                    "n": 1,
                    "t": 1700000100.0,
                    "rec": {
                        "prompt_tokens": 1000,
                        "cached_tokens": 0,
                        "computed_tokens": 1000,
                        "completion_tokens": 100,
                        "ttft": 0.5,
                        "prefill_s": 0.5,
                        "decode_s": 1.0,
                        "total": 1.5,
                        "steps": 40,
                        "reason": "stop",
                    },
                }
            ],
        }
        tr.ingest_q27(
            "q27:num_requests_running 0\nq27:generation_tokens_total 100\n",
            new_ui,
            now=3010.0,
        )
        snap_restarted = tr.snapshot()
        self.assertEqual(len(snap_restarted["requests"]), 2)
        self.assertEqual(snap_restarted["requests"][0]["gen_tokens"], 100)
        self.assertEqual(snap_restarted["totals"]["peak_gen_tps"], 125.0)  # re-baselined from live 150.0 to max request

        # 2. Basalt: transient /metrics failure (prom="", json_metrics=None) while /slots succeeds
        tr_b = metrics.Tracker()
        jm_b = {
            "totals": {"requests": 5, "written": 2000, "prompt": 5000, "reused": 1000},
            "best": {"decode": {"tok_s": 210.0}, "prefill": {"tok_s": 4000.0}},
            "requests": [
                {"id": "req_001", "time": 1700000001.0, "slot": 0, "prompt_tokens": 1000, "reused": 0, "output_tokens": 400, "decode_tok_s": 180.0},
            ],
        }
        slots_b = [{"id": 0, "state": "decode", "n_ctx": 65536, "ctx_used": 1200, "generated": 20, "tok_s": 175.0}]
        tr_b.ingest_basalt("basalt_generation_tokens_total 2000\n", slots_b, json_metrics=jm_b, now=4000.0)
        # Outage: only /slots succeeded
        tr_b.ingest_basalt("", slots_b, json_metrics=None, now=4001.0)
        # Recovery: same request window must NOT duplicate req_001 and peak stays at 210.0
        tr_b.ingest_basalt("basalt_generation_tokens_total 2000\n", slots_b, json_metrics=jm_b, now=4002.0)
        snap_b = tr_b.snapshot()
        self.assertEqual([r["id"] for r in snap_b["requests"]], ["req_001"])
        self.assertEqual(snap_b["totals"]["peak_gen_tps"], 210.0)
        self.assertEqual(snap_b["totals"]["requests"], 5)

        # 3. Strata: transient /metrics failure (prom="", json_metrics=None) while /slots succeeds
        tr_s = metrics.Tracker()
        jm_s = {
            "totals": {"requests": 2, "output_tokens": 500},
            "best": {"decode": {"tok_s": 95.0}},
            "requests": [
                {"id": "s_1", "output_tokens": 250, "decode_tok_s": 88.0, "finish": "stop"},
                {"id": "s_2", "output_tokens": 250, "decode_tok_s": 91.0, "finish": "length"},
            ],
        }
        slots_s = [{"id": 0, "state": "decoding", "n_ctx": 131_072, "generated": 15, "tok_s": 90.0}]
        tr_s.ingest_strata("", slots_s, json_metrics=jm_s, now=5000.0)
        # Outage: only /slots succeeded
        tr_s.ingest_strata("", slots_s, json_metrics=None, now=5001.0)
        # Recovery: zero duplicate requests, finish_reasons intact, peak preserved
        tr_s.ingest_strata("", slots_s, json_metrics=jm_s, now=5002.0)
        snap_s = tr_s.snapshot()
        self.assertEqual([r["id"] for r in snap_s["requests"]], ["s_1", "s_2"])
        self.assertEqual(snap_s["totals"]["finish_reasons"], {"stop": 1, "length": 1})
        self.assertEqual(snap_s["totals"]["peak_gen_tps"], 95.0)

    def test_weight_cache_pin_buffer_protocol_extra_locked_and_file_edge_cases(self) -> None:
        # 1. _pin() uses PEP 3118 PyObject_GetBuffer / PyBuffer_Release, releases on success/cancel/error,
        #    and checks C return code.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "weights.bin"
            payload = b"A" * 4096
            f.write_bytes(payload)

            locked_calls: list[tuple[int, int]] = []

            def fake_lock(ptr, size):
                locked_calls.append((int(ptr.value), int(size.value)))
                return 1 if os.name == "nt" else 0

            with f.open("rb") as fh:
                view = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                if os.name == "nt":
                    lock_ctx = mock.patch.object(ctypes.windll.kernel32, "VirtualLock", side_effect=fake_lock)
                else:
                    fake_libc = mock.Mock()
                    fake_libc.mlock.side_effect = fake_lock
                    lock_ctx = mock.patch.object(weight_cache.ctypes, "CDLL", return_value=fake_libc)
                with lock_ctx:
                    weight_cache._pin(view)
                self.assertEqual(len(locked_calls), 1)
                self.assertGreater(locked_calls[0][0], 0)
                self.assertEqual(locked_calls[0][1], len(payload))

                # Cancellation inside _pin must still release Py_buffer so view.close() succeeds!
                cancel = threading.Event()
                cancel.set()
                with self.assertRaises(weight_cache.PinCancelled):
                    weight_cache._pin(view, cancel=cancel)

                # Non-zero C return code from PyObject_GetBuffer raises OSError and does not call PyBuffer_Release.
                with mock.patch.object(ctypes.pythonapi, "PyObject_GetBuffer", return_value=-1), \
                        mock.patch.object(ctypes.pythonapi, "PyBuffer_Release") as rel:
                    with self.assertRaises(OSError):
                        weight_cache._pin(view)
                    rel.assert_not_called()

                # Closing mmap fails with BufferError if any Py_buffer was leaked!
                view.close()

            # 2. make_room(..., extra_locked=...) includes extra_locked in budget eviction & limit enforcement
            cache = weight_cache.WeightCache(1)
            self.addCleanup(cache.close)
            cache.budget = 20 * 1024
            f1 = root / "a.bin"
            f2 = root / "b.bin"
            f1.write_bytes(b"1" * (8 * 1024))
            f2.write_bytes(b"2" * (8 * 1024))
            with mock.patch.object(weight_cache, "_pin"), \
                    mock.patch.object(weight_cache, "_working_set"), \
                    mock.patch.object(hardware, "host_memory_gib", return_value=(64.0, 32.0)):
                cache.park("a", (f1,))
                self.assertEqual(cache.used, 8 * 1024)
                # extra_locked (10 KiB) + used (8 KiB) + incoming (8 KiB) = 26 KiB > 20 KiB -> must evict "a"!
                cache.make_room(8 * 1024, extra_locked=10 * 1024)
                self.assertEqual(list(cache.entries), [])
                # extra_locked (14 KiB) + incoming (8 KiB) = 22 KiB > 20 KiB -> must reject over budget!
                with self.assertRaises(OSError):
                    cache.make_room(8 * 1024, extra_locked=14 * 1024)

            # 3. map_and_pin() handles 0-byte files cleanly and catches concurrent shrink (mapped != size) & growth
            empty = root / "empty.bin"
            empty.write_bytes(b"")
            with mock.patch.object(weight_cache, "_pin") as pin_mock:
                with self.assertRaises(ValueError):
                    cache.map_and_pin((empty,), 0)
                # 0-byte sibling skipped cleanly when total size matches non-empty file
                mapped, stack = cache.map_and_pin((f1, empty), 8 * 1024)
                stack.close()
                self.assertEqual(mapped, 8 * 1024)
                self.assertEqual(pin_mock.call_count, 1)

                # Concurrent shrink (mapped < size) raises OSError instead of recording stale signature
                with self.assertRaisesRegex(OSError, "changed during offload"):
                    cache.map_and_pin((f1,), 12 * 1024)
                # Concurrent shrink to 0 bytes raises OSError without mmap ValueError
                with self.assertRaisesRegex(OSError, "changed during offload"):
                    cache.map_and_pin((empty,), 8 * 1024)
                # Concurrent growth (mapped > size) raises OSError before pinning
                pin_mock.reset_mock()
                with self.assertRaisesRegex(OSError, "changed during offload"):
                    cache.map_and_pin((f1,), 4 * 1024)
                pin_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
