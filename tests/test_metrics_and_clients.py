"""Tests for unified multi-engine telemetry tracking and opt-in coding agent registration."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ai_station import clients, metrics
from ai_station.config import Config
from ai_station.gguf_meta import LocalLibrary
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


if __name__ == "__main__":
    unittest.main()
