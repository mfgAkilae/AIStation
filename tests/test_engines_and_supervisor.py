"""Tests for all 4 engine command builders and Supervisor single-owner cancellation."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ai_station.config import Config
from ai_station.engines import basalt as basalt_engine
from ai_station.engines import llamacpp as llamacpp_engine
from ai_station.engines import q27 as q27_engine
from ai_station.engines import qwen4 as qwen4_engine
from ai_station.supervisor import Supervisor, probe_api


class EngineCommandTests(unittest.TestCase):
    def test_gemma4_command_never_passes_reasoning_effort(self) -> None:
        cfg = Config(model="gemma4-31b-q4xl-32g", slots=2, main_first=True, idle_unload_minutes=15)
        tuning = cfg.resolve_gemma_tuning("gemma4-coding")
        cmd, env = llamacpp_engine.build_gemma_command(
            cfg, Path("/bin/llama-server"),
            target_path=Path("/models/gemma4.gguf"),
            model_id="gemma-4", subagent_model_id="gemma-4-subagent",
            context=131072, kv_k="q8_0", kv_v="nvfp4",
            batch_size=2048, ubatch_size=512, backend="cuda",
            tuning=tuning, spec_type="ngram-mod,draft-mtp",
            drafter_path=Path("/models/mtp.gguf"), draft_max=6, gpu_index=0,
        )
        self.assertNotIn("--reasoning-effort", cmd)
        self.assertIn("--reasoning", cmd)
        self.assertIn("--sleep-idle-seconds", cmd)
        self.assertIn("900", cmd)
        self.assertIn("gemma-4,gemma-4-subagent", cmd)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")

    def test_inkling_command_pins_dflash2_f16_draft_kv_and_reasoning_effort(self) -> None:
        cfg = Config(model="nvfp4-dflash2-32g", reasoning_effort="xhigh")
        cmd, _ = llamacpp_engine.build_inkling_command(
            cfg, Path("/bin/llama-server"),
            target_path=Path("/models/inkling.gguf"),
            model_id="inkling-2-mini", subagent_model_id="inkling-2-mini-subagent",
            context=262144, kv_k="nvfp4", kv_v="nvfp4",
            batch_size=4096, ubatch_size=1024, backend="cuda",
            spec_type="draft-dflash2", drafter_path=Path("/models/dflash2.gguf"),
            draft_max=7, gpu_index=0,
        )
        self.assertIn("--reasoning-effort", cmd)
        self.assertIn("xhigh", cmd)
        k_idx = cmd.index("--spec-draft-type-k")
        v_idx = cmd.index("--spec-draft-type-v")
        self.assertEqual(cmd[k_idx + 1], "f16")
        self.assertEqual(cmd[v_idx + 1], "f16")

    def test_basalt_command_caps_expert_cache_and_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(model="qwen4-basalt", api_key="secret12345678", slots=4, basalt_memory="ram")
            cmd, env = basalt_engine.build_command(
                cfg, root / "rt", root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt", free_mib=18000.0, gpu_index=0,
            )
            self.assertIn("--expert-cache", cmd)
            self.assertIn("--diag-fixed-experts", cmd)
            self.assertEqual(env.get("AI_STATION_BASALT_API_KEY"), "secret12345678")
            # Auto KV selects int8 for multi-slot batching (>1 slot)
            kv_idx = cmd.index("--kv")
            self.assertEqual(cmd[kv_idx + 1], "int8")

            # Auto KV selects nvfp4 for single-slot runs
            cfg_solo = Config(model="qwen4-basalt", slots=1, basalt_kv="auto")
            cmd_solo, _ = basalt_engine.build_command(
                cfg_solo, root / "rt", root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt", free_mib=28000.0, gpu_index=0,
            )
            self.assertEqual(cmd_solo[cmd_solo.index("--kv") + 1], "nvfp4")

            # Explicit nvfp4 override is honored even with 4 slots
            cfg_nvfp4 = Config(model="qwen4-basalt", slots=4, basalt_kv="nvfp4")
            cmd_nvfp4, _ = basalt_engine.build_command(
                cfg_nvfp4, root / "rt", root / "m", root / "boot.py",
                model_id="qwen4-35b-a3b-basalt", free_mib=28000.0, gpu_index=0,
            )
            self.assertEqual(cmd_nvfp4[cmd_nvfp4.index("--kv") + 1], "nvfp4")

    def test_qwen4_llamacpp_command_includes_cpu_moe_and_ple(self) -> None:
        cfg = Config(model="qwen4-nvfp4", qwen4_profile="coding")
        cmd, _ = qwen4_engine.build_command(
            cfg, "qwen4-nvfp4", Path("/bin/llama-server"), Path("/models/q4"),
            free_mib=24000.0, gpu_index=0,
        )
        self.assertIn("--ple", cmd)
        self.assertIn("--n-cpu-moe", cmd)

    def test_q27_command_includes_spec_and_main_first(self) -> None:
        cfg = Config(model="qwen38-gittensor", slots=4, main_first=True, q27_kv="nvfp4")
        cmd, env = q27_engine.build_command(
            cfg, Path("/rt/q27"), Path("/m/w"), Path("/m/spec"),
            context=262144, subagent_context=65536, gpu_index=0,
        )
        self.assertIn("--draft-dir", cmd)
        self.assertIn("--kv-dtype", cmd)
        self.assertIn("nvfp4", cmd)
        self.assertEqual(env["AI_STATION_MAIN_FIRST"], "1")
        self.assertEqual(env["AI_STATION_SUBAGENT_CONTEXT"], "65536")

    def test_supervisor_stop_cancels_cleanly(self) -> None:
        sup = Supervisor(Config())
        sup.stop()
        snap = sup.snapshot()
        self.assertEqual(snap["state"], "stopped")

    def test_probe_api_waits_for_basalt_weight_load_completion(self) -> None:
        state = {"loaded": False, "loading": True}

        class FakeBasaltHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                del format, args

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({
                        "status": "ok",
                        "service": "basalt",
                        "loaded": state["loaded"],
                        "loading": state["loading"],
                    }).encode("utf-8")
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "qwen4-35b-a3b-basalt"}]}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), FakeBasaltHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            cfg = Config(api_host="127.0.0.1", api_port=srv.server_address[1])
            self.assertIsNone(probe_api(cfg, timeout=1.0, require_ready=True))
            state["loaded"] = True
            state["loading"] = False
            res = probe_api(cfg, timeout=1.0, require_ready=True)
            self.assertIsNotNone(res)
            self.assertEqual(res["models"], ["qwen4-35b-a3b-basalt"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
