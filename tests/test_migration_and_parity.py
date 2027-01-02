"""Comprehensive tests for QwenStation / InklingStation -> AI Station migration, bridge releases, and feature parity."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import tarfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from ai_station import app, clients, config as config_mod, installer, migrate, updater, vram
from ai_station.config import Config
from ai_station.engines import q27
from tests.isolation import isolated_env

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_req(url: str, body: dict | None = None, headers: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if body is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read().decode("utf-8")
        finally:
            exc.close()


def _legacy_qwen_cfg_path(root: Path) -> Path:
    if os.name == "nt":
        return root / "LocalAppData" / "QwenStation-q27" / "qwen-station.json"
    return root / "xdg_config" / "qwen-station-q27" / "qwen-station.json"


def _legacy_inkling_cfg_path(root: Path) -> Path:
    if os.name == "nt":
        return root / "LocalAppData" / "InklingStation" / "inkling-station.json"
    return root / "xdg_data" / "inkling-station" / "inkling-station.json"


class MigrationEngineTests(unittest.TestCase):
    def test_qwen_gdnfp4_full_migration_and_sibling_discovery(self) -> None:
        with isolated_env() as root:
            custom_prefix = root / "CustomQwenPrefix"
            (custom_prefix / "models").mkdir(parents=True, exist_ok=True)
            custom_models = root / "ExtraQwenModels"
            custom_models.mkdir(parents=True, exist_ok=True)

            qcfg = _legacy_qwen_cfg_path(root)
            qcfg.parent.mkdir(parents=True, exist_ok=True)
            qcfg.write_text(json.dumps({
                "weights": "gdnfp4",
                "preset": "196k",
                "kv_cache": "fp8",
                "spec": "dflash2",
                "slots": 2,
                "main_first": True,
                "subagent_context": 65536,
                "vision": True,
                "fit_context": False,
                "extra_env": "Q27_ACT_A4X2=all",
                "extra_args": "--verbose",
                "lan": True,
                "api_key": "qs-secret-token-12345678",
                "api_port": 8000,       # Qwen default -> should map to AI Station default 8003
                "station_port": 8010,   # Qwen default -> should map to AI Station default 8013
                "gpu_match": "5090",    # Qwen hardcoded default -> should be ignored
                "close_action": "keep",
                "autostart": False,
                "agents": ["t3code", "opencode", "pi", "deepseek", "copilot"],
                "prefix": str(custom_prefix),
                "model_base": str(custom_models),
            }), encoding="utf-8")

            res = migrate.run_migration(migrate_agents=False, cleanup_installs=False)
            self.assertTrue(res["migrated"])
            self.assertEqual(res["primary_source"], "qwen-station")
            self.assertEqual(res["active_model"], "qwen38-gdnfp4")

            cfg = config_mod.load_config()
            self.assertEqual(cfg.model, "qwen38-gdnfp4")
            self.assertEqual(cfg.api_port, 8003)
            self.assertEqual(cfg.station_port, 8013)
            self.assertEqual(cfg.gpu_match, "")
            self.assertTrue(cfg.lan)
            self.assertEqual(cfg.api_host, "0.0.0.0")
            self.assertEqual(cfg.api_key, "qs-secret-token-12345678")
            self.assertEqual(cfg.close_action, "keep")
            self.assertFalse(cfg.autostart)
            self.assertEqual(cfg.agents, ["t3code", "opencode", "pi", "deepseek", "copilot"])

            # Per-model settings properly translated (kv_cache -> q27_kv, NOT llama.cpp kv_cache!)
            mcfg = cfg.for_model("qwen38-gdnfp4")
            self.assertEqual(mcfg.context_size, 196_608)
            self.assertEqual(mcfg.q27_kv, "fp8")
            self.assertEqual(mcfg.kv_cache, "auto")
            self.assertEqual(mcfg.q27_spec, "dflash2")
            self.assertEqual(mcfg.slots, 2)
            self.assertTrue(mcfg.main_first)
            self.assertEqual(mcfg.subagent_context, 65536)
            self.assertTrue(mcfg.vision)
            self.assertFalse(mcfg.fit_context)
            self.assertEqual(mcfg.extra_env, "Q27_ACT_A4X2=all")
            self.assertEqual(mcfg.extra_args, "--verbose")

            # Custom prefix and models dir carried into scan_dirs & sibling discovery
            norm_scan = {Path(p).resolve() for p in cfg.scan_dirs}
            self.assertIn(custom_models.resolve(), norm_scan)
            self.assertIn((custom_prefix / "models").resolve(), norm_scan)

            sibs = config_mod.discover_sibling_assets()
            self.assertIn(custom_prefix.resolve(), {p.resolve() for p in sibs["qwen_prefixes"]})

            # Legacy file untouched
            self.assertTrue(qcfg.is_file())
            # Notice written and dismissible
            notice = migrate.read_migration_notice()
            self.assertIsNotNone(notice)
            self.assertEqual(notice["source_labels"], ["Qwen Station"])
            migrate.dismiss_migration_notice()
            self.assertIsNone(migrate.read_migration_notice())

            # Idempotent: running migration again never clobbers user edits
            config_mod.save_settings({"model": "gemma4-12b-q8-16g"})
            res2 = migrate.run_migration(migrate_agents=False, cleanup_installs=False)
            self.assertFalse(res2["migrated"])
            self.assertEqual(config_mod.load_config().model, "gemma4-12b-q8-16g")

    def test_qwen_basalt_and_custom_ports_migration(self) -> None:
        with isolated_env() as root:
            qcfg = _legacy_qwen_cfg_path(root)
            qcfg.parent.mkdir(parents=True, exist_ok=True)
            qcfg.write_text(json.dumps({
                "weights": "qwen4-basalt",
                "basalt_loop": "t2",
                "basalt_memory": "ssd",
                "api_port": 8088,
                "station_port": 8098,
                "gpu_match": "RTX 4090",
            }), encoding="utf-8")

            res = migrate.run_migration(migrate_agents=False, cleanup_installs=False)
            self.assertTrue(res["migrated"])
            cfg = config_mod.load_config()
            self.assertEqual(cfg.model, "qwen4-basalt")
            self.assertEqual(cfg.api_port, 8088)
            self.assertEqual(cfg.station_port, 8098)
            self.assertEqual(cfg.gpu_match, "RTX 4090")
            mcfg = cfg.for_model("qwen4-basalt")
            self.assertEqual(mcfg.basalt_loop, "t2")
            self.assertEqual(mcfg.basalt_memory, "ssd")

    def test_inkling_full_migration(self) -> None:
        with isolated_env() as root:
            models_dir = root / "MyInklingModels"
            models_dir.mkdir(parents=True, exist_ok=True)
            bin_dir = root / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)

            icfg = _legacy_inkling_cfg_path(root)
            icfg.parent.mkdir(parents=True, exist_ok=True)
            icfg.write_text(json.dumps({
                "preset": "nvfp4-dflash2-32g",
                "context_size": 524288,
                "kv_cache": "nvfp4/nvfp4",
                "reasoning_effort": "high",
                "draft_tokens": 6,
                "draft_sampling": "greedy",
                "ram_cache_gib": 16,
                "fit_context": False,
                "slots": 2,
                "main_first": True,
                "api_port": 8001,       # Inkling default -> 8003
                "station_port": 8011,   # Inkling default -> 8013
                "models_dir": str(models_dir),
                "agents": ["opencode", "copilot"],
            }), encoding="utf-8")

            res = migrate.run_migration(migrate_agents=False, cleanup_installs=False)
            self.assertTrue(res["migrated"])
            self.assertEqual(res["primary_source"], "inkling-station")
            cfg = config_mod.load_config()
            self.assertEqual(cfg.model, "nvfp4-dflash2-32g")
            self.assertEqual(cfg.api_port, 8003)
            self.assertEqual(cfg.station_port, 8013)
            self.assertEqual(cfg.agents, ["opencode", "copilot"])

            mcfg = cfg.for_model("nvfp4-dflash2-32g")
            self.assertEqual(mcfg.context_size, 524288)
            self.assertEqual(mcfg.kv_cache, "nvfp4/nvfp4")
            self.assertEqual(mcfg.reasoning_effort, "high")
            self.assertEqual(mcfg.draft_tokens, 6)
            self.assertEqual(mcfg.draft_sampling, "greedy")
            self.assertEqual(mcfg.ram_cache_gib, 16)
            self.assertFalse(mcfg.fit_context)
            self.assertIn(models_dir.resolve(), {Path(p).resolve() for p in cfg.scan_dirs})

    def test_dual_migration_merges_both_stations_with_explicit_primary(self) -> None:
        with isolated_env() as root:
            qcfg = _legacy_qwen_cfg_path(root)
            qcfg.parent.mkdir(parents=True, exist_ok=True)
            qcfg.write_text(json.dumps({
                "weights": "qwen4-basalt",
                "basalt_loop": "t3",
                "agents": ["deepseek"],
                "api_port": 8070,
            }), encoding="utf-8")

            icfg = _legacy_inkling_cfg_path(root)
            icfg.parent.mkdir(parents=True, exist_ok=True)
            icfg.write_text(json.dumps({
                "preset": "iq3-dflash2",
                "reasoning_effort": "xhigh",
                "agents": ["copilot"],
                "api_port": 8071,
            }), encoding="utf-8")

            # Make QwenStation file newer, but pass explicit_source="inkling-station" -> Inkling must win as primary!
            now = time.time()
            os.utime(icfg, (now - 100, now - 100))
            os.utime(qcfg, (now, now))

            res = migrate.run_migration(
                explicit_source="inkling-station",
                migrate_agents=False,
                cleanup_installs=False,
            )
            self.assertTrue(res["migrated"])
            self.assertEqual(res["primary_source"], "inkling-station")
            self.assertEqual(set(res["sources"]), {"qwen-station", "inkling-station"})

            cfg = config_mod.load_config()
            self.assertEqual(cfg.model, "iq3-dflash2")
            self.assertEqual(cfg.api_port, 8071)
            self.assertIn("deepseek", cfg.agents)
            self.assertIn("copilot", cfg.agents)
            self.assertEqual(cfg.for_model("qwen4-basalt").basalt_loop, "t3")
            self.assertEqual(cfg.for_model("iq3-dflash2").reasoning_effort, "xhigh")

    def test_coding_agent_migration_opencode_pi_deepseek_copilot_and_safety(self) -> None:
        with isolated_env() as root:
            oc_file = root / "opencode.json"
            pi_file = root / "models.json"
            dsh_dir = root / "dsh"
            dsh_file = clients.deepseek_path(dsh_dir)
            cp_dir = root / "Code" / "User"
            cp_file = cp_dir / "chatLanguageModels.json"

            # 1. OpenCode with QwenStation `vllm`, InklingStation `inkling`, AND an unrelated remote `openai`
            oc_file.write_text(json.dumps({
                "model": "vllm/qwen3.5-27b",
                "small_model": "vllm/qwen3.5-27b-subagent",
                "provider": {
                    "vllm": {
                        "name": "Qwen Station q27 RTX 5090",
                        "options": {"baseURL": "http://127.0.0.1:8000/v1"},
                        "models": {"qwen3.5-27b": {"name": "Qwen3.5"}},
                    },
                    "inkling": {
                        "name": "Inkling Station",
                        "options": {"baseURL": "http://127.0.0.1:8001/v1"},
                        "models": {"inkling-2-mini": {"name": "Inkling"}},
                    },
                    "remote-vllm": {
                        "name": "My Cluster",
                        "options": {"baseURL": "https://gpu.example.com/v1"},
                    },
                },
            }, indent=2) + "\n", encoding="utf-8")

            # 2. Pi with legacy `vllm` and `inkling` + user `custom`
            pi_file.write_text(json.dumps({
                "providers": {
                    "vllm": {"name": "Qwen Station q27 RTX 5090", "baseUrl": "http://127.0.0.1:8000/v1", "models": []},
                    "inkling": {"name": "Inkling Station", "baseUrl": "http://localhost:8001/v1", "models": []},
                    "custom": {"name": "Keep Me", "baseUrl": "https://api.example.com/v1", "models": []},
                },
            }, indent=2) + "\n", encoding="utf-8")

            # 3. DeepSeek Harness cordis.patch.yml with legacy providers
            dsh_file.parent.mkdir(parents=True, exist_ok=True)
            dsh_file.write_text(
                "- id: llm-pi-ai\n"
                "  name: '@deepseek-ai/dsh-llm-pi-ai'\n"
                "  config:\n"
                "    providers:\n"
                "      qwen-station:\n"
                "        baseUrl: http://127.0.0.1:8000/v1\n"
                "      inkling-station:\n"
                "        baseUrl: http://127.0.0.1:8001/v1\n"
                "      keep-me:\n"
                "        baseUrl: https://keep.example/v1\n",
                encoding="utf-8",
            )

            # 4. VS Code Copilot chatLanguageModels.json
            cp_dir.mkdir(parents=True, exist_ok=True)
            cp_file.write_text(json.dumps([
                {"vendor": "customendpoint", "name": "Qwen Station", "models": []},
                {"vendor": "customendpoint", "name": "Inkling Station", "models": []},
                {"vendor": "customendpoint", "name": "User Custom Endpoint", "models": []},
            ], indent=2) + "\n", encoding="utf-8")

            cfg = Config(
                model="qwen38-gdnfp4",
                slots=2,
                main_first=True,
                subagent_context=65536,
                agents=["opencode", "pi", "deepseek", "copilot"],
            )
            results = clients.migrate_legacy_agent_configs(
                cfg,
                sources=["qwen-station", "inkling-station"],
                model_id="qwen38-gdnfp4",
                opencode_file=oc_file,
                pi_file=pi_file,
                deepseek_dir=dsh_dir,
                copilot_folders=[cp_dir],
            )
            self.assertTrue(all(r["ok"] for r in results), results)

            # Verify OpenCode
            oc = json.loads(oc_file.read_text(encoding="utf-8"))
            self.assertNotIn("vllm", oc["provider"])
            self.assertNotIn("inkling", oc["provider"])
            self.assertIn("remote-vllm", oc["provider"])
            self.assertIn("ai-station", oc["provider"])
            self.assertEqual(oc["model"], "ai-station/qwen38-gittensor-dflash")
            self.assertEqual(oc["small_model"], "ai-station/qwen38-gittensor-dflash-subagent")
            self.assertIn("qwen38-gittensor-dflash", oc["provider"]["ai-station"]["models"])
            self.assertIn("qwen38-gittensor-dflash-subagent", oc["provider"]["ai-station"]["models"])
            self.assertTrue(list(root.glob("opencode.json.bak-aistation-*")))

            # Verify Pi
            pi = json.loads(pi_file.read_text(encoding="utf-8"))
            self.assertNotIn("vllm", pi["providers"])
            self.assertNotIn("inkling", pi["providers"])
            self.assertIn("custom", pi["providers"])
            self.assertIn("ai-station", pi["providers"])

            # Verify DeepSeek Harness
            dsh_text = dsh_file.read_text(encoding="utf-8")
            self.assertNotIn("qwen-station:", dsh_text)
            self.assertNotIn("inkling-station:", dsh_text)
            self.assertIn("keep-me:", dsh_text)
            self.assertIn("ai-station:", dsh_text)

            # Verify Copilot
            cp = json.loads(cp_file.read_text(encoding="utf-8"))
            cp_names = [item["name"] for item in cp]
            self.assertNotIn("Qwen Station", cp_names)
            self.assertNotIn("Inkling Station", cp_names)
            self.assertIn("User Custom Endpoint", cp_names)
            self.assertIn("AI Station", cp_names)

            # Safety: remote `vllm` provider must NEVER be removed, and plaintext secret blocks edit
            oc_secret = root / "opencode_secret.json"
            secret_data = {
                "provider": {
                    "vllm": {"name": "Qwen Station", "options": {"baseURL": "http://127.0.0.1:8000/v1"}},
                    "openai": {"options": {"apiKey": "sk-live-super-secret-value"}},
                }
            }
            oc_secret.write_text(json.dumps(secret_data), encoding="utf-8")
            clients.migrate_legacy_agent_configs(
                Config(model="qwen4-basalt", agents=["opencode"]),
                sources=["qwen-station"],
                model_id="qwen4-basalt",
                opencode_file=oc_secret,
            )
            self.assertEqual(json.loads(oc_secret.read_text(encoding="utf-8")), secret_data)

    def test_linux_cleanup_replaces_launchers_with_shims_and_keeps_models(self) -> None:
        with isolated_env() as root:
            xdg_data = root / "xdg_data"
            bin_dir = root / ".local" / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            ai_launcher = bin_dir / "ai-station"
            ai_launcher.write_text("#!/bin/sh\necho ai\n", encoding="utf-8")

            for slug in ("qwen-station-q27", "inkling-station"):
                (xdg_data / slug / "app").mkdir(parents=True, exist_ok=True)
                (xdg_data / slug / "app" / "AppRun").write_text("#!/bin/sh\n", encoding="utf-8")
                (xdg_data / slug / "models").mkdir(parents=True, exist_ok=True)
                (xdg_data / slug / "models" / "weights.gguf").write_bytes(b"KEEP_ME")
                (xdg_data / "applications").mkdir(parents=True, exist_ok=True)
                (xdg_data / "applications" / f"{slug}.desktop").write_text("[Desktop Entry]\n", encoding="utf-8")
                (bin_dir / slug).write_text("#!/bin/sh\necho old\n", encoding="utf-8")

            with mock.patch.object(migrate, "IS_WINDOWS", False), mock.patch.object(Path, "home", return_value=root):
                cleaned = migrate.cleanup_legacy_installations(["qwen-station", "inkling-station"], force=True)

            self.assertIn("app:qwen-station-q27", cleaned)
            self.assertIn("app:inkling-station", cleaned)
            self.assertIn("shim:qwen-station-q27", cleaned)
            self.assertIn("shim:inkling-station", cleaned)
            # App folders & desktops removed
            self.assertFalse((xdg_data / "qwen-station-q27" / "app").exists())
            self.assertFalse((xdg_data / "applications" / "inkling-station.desktop").exists())
            # Forwarding shims point to ai-station
            self.assertIn("ai-station", (bin_dir / "qwen-station-q27").read_text(encoding="utf-8"))
            self.assertIn("ai-station", (bin_dir / "inkling-station").read_text(encoding="utf-8"))
            # Downloaded models 100% intact!
            self.assertEqual((xdg_data / "qwen-station-q27" / "models" / "weights.gguf").read_bytes(), b"KEEP_ME")
            self.assertEqual((xdg_data / "inkling-station" / "models" / "weights.gguf").read_bytes(), b"KEEP_ME")

    def test_linux_cleanup_replaces_symlink_atomically_without_clobbering_target(self) -> None:
        with isolated_env() as root:
            bin_dir = root / ".local" / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            ai_launcher = bin_dir / "ai-station"
            ai_launcher.write_text("#!/bin/sh\necho ai\n", encoding="utf-8")

            sentinel = root / "sentinel-target.txt"
            sentinel.write_text("SENTINEL_DO_NOT_TOUCH", encoding="utf-8")
            launcher = bin_dir / "qwen-station-q27"
            try:
                launcher.symlink_to(sentinel)
            except OSError:
                # Unprivileged Windows lacks SeCreateSymbolicLinkPrivilege; hardlink equally detects direct writes.
                os.link(sentinel, launcher)

            replace_calls: list[tuple[Path, Path]] = []
            real_replace = os.replace

            def _track_replace(src, dst):
                replace_calls.append((Path(src), Path(dst)))
                return real_replace(src, dst)

            with (
                mock.patch.object(migrate, "IS_WINDOWS", False),
                mock.patch.object(Path, "home", return_value=root),
                mock.patch.object(migrate.os, "replace", side_effect=_track_replace),
            ):
                cleaned = migrate.cleanup_legacy_installations(["qwen-station"], force=True)

            self.assertIn("shim:qwen-station-q27", cleaned)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "SENTINEL_DO_NOT_TOUCH")
            self.assertFalse(launcher.is_symlink())
            self.assertIn("ai-station", launcher.read_text(encoding="utf-8"))
            self.assertEqual(len(replace_calls), 1)
            src_tmp, dst_path = replace_calls[0]
            self.assertEqual(dst_path, launcher)
            self.assertEqual(src_tmp.parent, bin_dir)
            self.assertNotEqual(src_tmp, launcher)
            self.assertEqual(list(bin_dir.glob("*.tmp")), [])

    def test_auto_migration_skips_when_portable_config_exists(self) -> None:
        for portable_body in ('{"model": "gemma4-12b-q8-16g"}\n', "{}\n"):
            with self.subTest(portable_body=portable_body.strip()):
                with isolated_env() as root:
                    qcfg = _legacy_qwen_cfg_path(root)
                    qcfg.parent.mkdir(parents=True, exist_ok=True)
                    qcfg.write_text(json.dumps({"weights": "qwen4-basalt", "api_port": 8088}), encoding="utf-8")

                    portable_dir = root / "portable-app"
                    portable_dir.mkdir(parents=True, exist_ok=True)
                    portable_cfg = portable_dir / config_mod.CONFIG_NAME
                    portable_cfg.write_text(portable_body, encoding="utf-8")

                    with mock.patch.object(migrate, "app_dir", return_value=portable_dir):
                        res = migrate.run_migration(migrate_agents=False, cleanup_installs=False)

                    self.assertFalse(res["migrated"])
                    self.assertEqual(res["reason"], "already_configured")
                    self.assertEqual(portable_cfg.read_text(encoding="utf-8"), portable_body)
                    self.assertFalse(config_mod.settings_path().exists())

    def test_migration_api_host_localhost_and_invalid_host_do_not_enable_lan(self) -> None:
        for name, fn in (
            ("qwen", migrate.translate_qwen_config),
            ("inkling", migrate.translate_inkling_config),
        ):
            with self.subTest(translator=name):
                tr_local = fn({"api_host": "localhost"})
                self.assertEqual(tr_local["global_patch"].get("api_host"), "127.0.0.1")
                self.assertIs(tr_local["global_patch"].get("lan"), False)

                tr_local_clears = fn({"api_host": "LOCALHOST", "lan": True})
                self.assertEqual(tr_local_clears["global_patch"].get("api_host"), "127.0.0.1")
                self.assertIs(tr_local_clears["global_patch"].get("lan"), False)

                tr_loopback_clears = fn({"api_host": "127.0.0.1", "lan": True})
                self.assertEqual(tr_loopback_clears["global_patch"].get("api_host"), "127.0.0.1")
                self.assertIs(tr_loopback_clears["global_patch"].get("lan"), False)

                for bad_host in ("not-an-ip", "::1", "example.com", "999.0.0.1"):
                    tr_bad = fn({"api_host": bad_host})
                    self.assertNotIn("api_host", tr_bad["global_patch"])
                    self.assertNotIn("lan", tr_bad["global_patch"])

                tr_lan_ip = fn({"api_host": "192.168.1.42"})
                self.assertEqual(tr_lan_ip["global_patch"].get("api_host"), "192.168.1.42")
                self.assertIs(tr_lan_ip["global_patch"].get("lan"), True)

        # End-to-end migration with "localhost" and invalid api_host never exposes LAN
        for source, raw_cfg in (
            ("qwen", {"weights": "qwen4-basalt", "api_host": "localhost"}),
            ("qwen", {"weights": "qwen4-basalt", "api_host": "not-an-ip"}),
            ("inkling", {"preset": "iq3-dflash2", "api_host": "localhost", "lan": True}),
            ("inkling", {"preset": "iq3-dflash2", "api_host": "127.0.0.1", "lan": True}),
            ("inkling", {"preset": "iq3-dflash2", "api_host": "invalid-hostname"}),
        ):
            with self.subTest(e2e_source=source, raw_cfg=raw_cfg):
                with isolated_env() as root:
                    legacy_cfg = _legacy_qwen_cfg_path(root) if source == "qwen" else _legacy_inkling_cfg_path(root)
                    legacy_cfg.parent.mkdir(parents=True, exist_ok=True)
                    legacy_cfg.write_text(json.dumps(raw_cfg), encoding="utf-8")

                    res = migrate.run_migration(migrate_agents=False, cleanup_installs=False)
                    self.assertTrue(res["migrated"])
                    cfg = config_mod.load_config()
                    self.assertFalse(cfg.lan)
                    self.assertEqual(cfg.api_host, "127.0.0.1")
                    self.assertEqual(cfg.bind_host, "127.0.0.1")

    def test_linux_handover_sets_migrate_from_for_bridge_appimage(self) -> None:
        with isolated_env() as root:
            src = root / "mount"
            src.mkdir()
            (src / "AppRun").write_text("#!/bin/sh\n", encoding="utf-8")
            (src / "VERSION").write_text("1.1.12\n", encoding="utf-8")
            (src / "ai-station.png").write_bytes(b"PNG")
            captured: dict = {}

            def _fake_execve(path, argv, env):
                captured["path"] = path
                captured["argv"] = argv
                captured["env"] = env
                raise SystemExit(0)

            with (
                mock.patch.object(installer, "IS_WINDOWS", False),
                mock.patch.object(installer, "image_dir", return_value=src),
                mock.patch.object(Path, "home", return_value=root),
                mock.patch.dict(os.environ, {"APPIMAGE": "/tmp/Qwen-Station-4.1.12-x86_64.AppImage"}, clear=False),
                mock.patch.object(os, "execve", side_effect=_fake_execve),
            ):
                os.environ.pop("AIS_MIGRATE_FROM", None)
                with self.assertRaises(SystemExit):
                    installer.linux_handover([])

            self.assertEqual(captured["env"].get("AIS_MIGRATE_FROM"), "qwen-station")
            self.assertNotIn("APPIMAGE", captured["env"])

    def test_clean_handoff_env_strips_migration_vars(self) -> None:
        cleaned = updater.clean_handoff_env(
            {"AIS_MIGRATE_FROM": "qwen-station", "AIS_MIGRATE_CONFIG": "/tmp/q.json", "KEEP": "1"},
            is_windows=False,
        )
        self.assertEqual(cleaned, {"KEEP": "1"})

    def test_inno_setup_script_and_bridge_release_publisher(self) -> None:
        iss = (REPO_ROOT / "windows" / "ai-station.iss").read_text(encoding="utf-8")
        for needle in (
            "Qwen-Station-q27.exe",
            "Qwen-Station.exe",
            "Inkling-Station.exe",
            "AISMIGFROM",
            "PostInstallParams",
            "--migrate-from",
        ):
            self.assertIn(needle, iss)

        # Load packaging/publish_migration_releases.py and verify staging + checksums
        pub_path = REPO_ROOT / "packaging" / "publish_migration_releases.py"
        spec = importlib.util.spec_from_file_location("publish_migration_releases", pub_path)
        assert spec and spec.loader
        pub = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pub)

        self.assertEqual(pub.legacy_tag_for("1.1.12", "qwen"), "v4.1.12")
        self.assertEqual(pub.legacy_tag_for("v1.1.12", "inkling"), "v1.1.12")

        with isolated_env() as root:
            win = root / "AI-Station-Setup-1.1.12.exe"
            lin = root / "AI-Station-1.1.12-x86_64.AppImage"
            win.write_bytes(b"FAKE-WIN-AI-STATION-INSTALLER")
            lin.write_bytes(b"FAKE-LIN-AI-STATION-APPIMAGE")

            q_tag, q_files = pub.stage_bridge_assets("1.1.12", win, lin, root / "stage", "qwen")
            self.assertEqual(q_tag, "v4.1.12")
            q_names = {f.name for f in q_files}
            self.assertIn("Qwen-Station-Setup-4.1.12.exe", q_names)
            self.assertIn("Qwen-Station-Setup-4.1.12.exe.sha256", q_names)
            self.assertIn("Qwen-Station-4.1.12-x86_64.AppImage", q_names)
            self.assertIn("Qwen-Station-4.1.12-x86_64.AppImage.sha256", q_names)
            # Check SHA-256 matches exact file bytes
            q_win = root / "stage" / "qwen" / "Qwen-Station-Setup-4.1.12.exe"
            q_sha = (root / "stage" / "qwen" / "Qwen-Station-Setup-4.1.12.exe.sha256").read_text(encoding="ascii")
            self.assertIn(hashlib.sha256(win.read_bytes()).hexdigest(), q_sha)
            self.assertEqual(q_win.read_bytes(), win.read_bytes())

            i_tag, i_files = pub.stage_bridge_assets("1.1.12", win, lin, root / "stage", "inkling")
            self.assertEqual(i_tag, "v1.1.12")
            i_names = {f.name for f in i_files}
            self.assertIn("Inkling-Station-Setup-1.1.12.exe", i_names)
            self.assertIn("Inkling-Station-1.1.12-x86_64.AppImage", i_names)


class FeatureParityTests(unittest.TestCase):
    def test_vram_fit_context_false_honors_requested_context(self) -> None:
        gpu_16g = {"name": "NVIDIA RTX 4080", "vendor": "nvidia", "mem_total": 16384, "mem_free": 14500}
        gpu_5090_tight = {"name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607, "mem_free": 20500}

        # 1. llama_inkling
        cfg_ink = Config(model="iq3-dflash2", context_size=131072, fit_context=False)
        plan_ink = vram.plan_fit(cfg_ink, "iq3-dflash2", gpu_16g)
        self.assertEqual(plan_ink["context"], 131072)
        self.assertTrue(any("Auto-fit context is off" in w for w in plan_ink["warnings"]))

        # 2. q27 (Blackwell GPU with tight free VRAM)
        cfg_q27 = Config(model="qwen38-gdnfp4", context_size=262144, fit_context=False)
        plan_q27 = vram.plan_fit(cfg_q27, "qwen38-gdnfp4", gpu_5090_tight)
        self.assertEqual(plan_q27["context"], 262144)
        self.assertTrue(any("Auto-fit context is off" in w for w in plan_q27["warnings"]))

        # 3. llama_gemma
        cfg_g = Config(model="gemma4-12b-q8-16g", context_size=262144, fit_context=False)
        plan_g = vram.plan_fit(cfg_g, "gemma4-12b-q8-16g", gpu_16g)
        self.assertEqual(plan_g["context"], 262144)
        self.assertTrue(any("Auto-fit context is off" in w for w in plan_g["warnings"]))

    def test_linux_q27_oci_layers_and_packaging_support(self) -> None:
        self.assertGreaterEqual(len(q27.Q27_OCI_LAYERS), 10)
        self.assertTrue(all(isinstance(digest, str) and digest.startswith("sha256:") for digest in q27.Q27_OCI_LAYERS))
        apprun = (REPO_ROOT / "packaging" / "AppRun").read_text(encoding="utf-8")
        self.assertIn("q27/lib", apprun)

        build_path = REPO_ROOT / "build-linux.py"
        spec = importlib.util.spec_from_file_location("test_build_linux", build_path)
        assert spec and spec.loader
        build_linux = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_linux)

        self.assertEqual(build_linux.Q27_OCI_REPO, q27.Q27_OCI_REPO)
        self.assertEqual(build_linux.Q27_OCI_LAYERS, q27.Q27_OCI_LAYERS)
        self.assertEqual(build_linux.Q27_VERSION, q27.Q27_VERSION)

        # Verify install_q27_into extracts libs/frontend/site-packages and writes .engine_version
        with isolated_env() as root:
            blob = root / "layer.tar.gz"
            with tarfile.open(blob, "w:gz") as tf:
                for rel, payload in (
                    ("opt/q27/libq27.so", b"ELF_Q27"),
                    ("opt/q27/libqjet_common.so", b"ELF_QJET_COMMON"),
                    ("work/frontend/server.py", b"# q27 server\n"),
                    ("opt/venv/lib/python3.12/site-packages/dummy_pkg.py", b"X = 1\n"),
                ):
                    info = tarfile.TarInfo(rel)
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))

            appdir = root / "AppDir"
            work = root / "work"
            appdir.mkdir()
            work.mkdir()
            with mock.patch.object(build_linux, "fetch_q27_layers", return_value=[blob]):
                build_linux.install_q27_into(appdir, work)

            self.assertEqual(
                (appdir / "q27" / ".engine_version").read_text(encoding="utf-8"),
                f"q27-{q27.Q27_VERSION}\n",
            )
            self.assertEqual((appdir / "q27" / "lib" / "libq27.so").read_bytes(), b"ELF_Q27")
            self.assertEqual((appdir / "q27" / "lib" / "libqjet_common.so").read_bytes(), b"ELF_QJET_COMMON")
            self.assertTrue((appdir / "q27" / "app" / "frontend" / "server.py").is_file())
            self.assertTrue((appdir / "python" / "lib" / "python3.12" / "site-packages" / "dummy_pkg.py").is_file())

            # Verify fill() passes QJET_LIB alongside Q27_LIB in the verification env
            captured_env: dict = {}

            class _FakeTar:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def extractall(self, dest, **kwargs):
                    (Path(dest) / "python" / "bin").mkdir(parents=True, exist_ok=True)

            def _fake_run(cmd, **kwargs):
                captured_env.update(kwargs.get("env") or {})
                return mock.Mock(returncode=0)

            fill_appdir = root / "FillAppDir"
            fill_appdir.mkdir()

            def _fake_install_q27(target_appdir, _work):
                lib_dir = target_appdir / "q27" / "lib"
                lib_dir.mkdir(parents=True, exist_ok=True)
                (lib_dir / "libq27.so").write_bytes(b"ELF_Q27")
                (lib_dir / "libqjet_common.so").write_bytes(b"ELF_QJET_COMMON")

            with (
                mock.patch.object(build_linux, "fetch", return_value=root / "py.tar.gz"),
                mock.patch.object(build_linux.tarfile, "open", return_value=_FakeTar()),
                mock.patch.object(build_linux, "install_q27_into", side_effect=_fake_install_q27),
                mock.patch.object(build_linux, "app_files", return_value=[("station/ai_station/dummy.py", b"", 0o644)]),
                mock.patch.object(Path, "symlink_to", return_value=None),
                mock.patch.object(build_linux.subprocess, "run", side_effect=_fake_run),
            ):
                build_linux.fill(fill_appdir, work, include_q27=True)

            expected_lib = str(fill_appdir / "q27" / "lib" / "libq27.so")
            self.assertEqual(captured_env.get("Q27_LIB"), expected_lib)
            self.assertEqual(captured_env.get("QJET_LIB"), expected_lib)

        build_lin = build_path.read_text(encoding="utf-8")
        self.assertIn("include_q27", build_lin)
        self.assertIn("--no-q27", build_lin)
        lan_ps1 = (REPO_ROOT / "ai_station" / "setup-lan.ps1").read_text(encoding="utf-8")
        for flag in ("-ListenAddress", "-ApiOnly", "-Check", "-Remove", "Managed by setup-lan.ps1; AI Station LAN TCP"):
            self.assertIn(flag, lan_ps1)

    def test_cli_flag_parity_with_qwenstation_and_inklingstation(self) -> None:
        parser = app.build_parser()
        args = parser.parse_args([
            "--weights", "gdnfp4",
            "--console",
            "--no-browser",
            "--no-autostart",
            "--no-fit-context",
            "--no-register-clients",
            "--agents", "opencode,pi",
            "--spec", "dflash2",
            "--subagent-context", "65536",
            "--effort", "high",
            "--draft-tokens", "6",
            "--draft-sampling", "greedy",
            "--ram-cache-gib", "12",
            "--extra-args=--foo",
            "--extra-env", "Q27_ACT_A4X2=all",
            "--location", "/tmp/storage",
            "--models-dir", "/tmp/models",
            "--migrate-from", "qwen-station",
            "--migrate-config", "/tmp/qwen-station.json",
        ])
        self.assertEqual(args.model, "gdnfp4")
        self.assertTrue(args.console)
        self.assertTrue(args.no_window)
        self.assertTrue(args.no_autostart)
        self.assertTrue(args.no_fit_context)
        self.assertTrue(args.no_register_clients)
        self.assertEqual(args.agents, "opencode,pi")
        self.assertEqual(args.q27_spec, "dflash2")
        self.assertEqual(args.subagent_context, 65536)
        self.assertEqual(args.reasoning_effort, "high")
        self.assertEqual(args.draft_tokens, 6)
        self.assertEqual(args.draft_sampling, "greedy")
        self.assertEqual(args.ram_cache_gib, 12)
        self.assertEqual(args.extra_args, "--foo")
        self.assertEqual(args.extra_env, "Q27_ACT_A4X2=all")
        self.assertEqual(args.storage_dir, "/tmp/storage")
        self.assertEqual(args.models_dir, "/tmp/models")
        self.assertEqual(args.migrate_from, "qwen-station")
        self.assertEqual(args.migrate_config, "/tmp/qwen-station.json")

    def test_http_endpoints_setup_check_migration_dismiss_and_lan_metadata(self) -> None:
        with isolated_env():
            migrate._write_migration_notice({
                "sources": ["qwen-station"],
                "source_labels": ["Qwen Station"],
                "active_model": "qwen4-basalt",
                "migrated_agents": ["opencode"],
                "dismissed": False,
            })
            cfg = Config(mock=True, station_port=0, api_port=8003, open_window=False, lan=True, api_host="0.0.0.0", scan_dirs=[])
            station = app.Station(cfg)
            httpd = app.make_http_server(station)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                code, st_raw = _http_req(f"{base}/api/state")
                self.assertEqual(code, 200)
                st = json.loads(st_raw)
                # Mock mode suppresses real user migration notices in /api/state
                self.assertIsNone(st["migration"])
                self.assertIn("network_url", st)
                self.assertIn("lan_script", st)
                self.assertIn("local_addresses", st["settings"]["choices"])

                # Non-mock state payload exposes the migration notice until dismissed via HTTP
                station.config.mock = False
                try:
                    st_live = station.state_payload()
                    self.assertIsNotNone(st_live["migration"])
                    self.assertEqual(st_live["migration"]["source_labels"], ["Qwen Station"])
                finally:
                    station.config.mock = True

                code, chk_raw = _http_req(f"{base}/api/setup/check", {"model": "qwen4-basalt"})
                self.assertEqual(code, 200)
                chk = json.loads(chk_raw)
                self.assertTrue(chk["ok"])
                self.assertIn("setup", chk)

                code, dis_raw = _http_req(f"{base}/api/migration/dismiss", {})
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(dis_raw)["ok"])
                self.assertIsNone(migrate.read_migration_notice())
            finally:
                httpd.shutdown()
                httpd.server_close()
                station.shutdown()


if __name__ == "__main__":
    unittest.main()
